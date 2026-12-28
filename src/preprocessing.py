"""Offset-preserving text normalization and clause segmentation.

All character offsets returned by this module refer directly to positions
inside the *original* input string so evidence highlighting is always exact.

Phase 1 PDF decision: TXT, CSV, and pasted text only (see
``src.constants.PDF_SUPPORT_DECISION``). No PDF parsing is performed in the
serving path.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NormalizedText:
    """Normalized text paired with an exact index map back to the original string.

    ``original_indices[i]`` gives the character offset in ``original`` for
    character ``normalized[i]``. For spans ``[norm_start, norm_end)`` in
    ``normalized``, ``to_original_span`` maps accurately to
    ``[orig_start, orig_end)`` in ``original``.
    """

    original: str
    normalized: str
    original_indices: list[int]

    def to_original_span(self, norm_start: int, norm_end: int) -> tuple[int, int]:
        """Map a half-open span in ``normalized`` back to ``original`` offsets."""
        n = len(self.normalized)
        if n == 0 or norm_end <= norm_start:
            return 0, 0
        clamped_start = max(0, min(norm_start, n - 1))
        clamped_end = max(clamped_start + 1, min(norm_end, n))
        orig_start = self.original_indices[clamped_start]
        orig_end = self.original_indices[clamped_end - 1] + 1
        return orig_start, orig_end


@dataclass(frozen=True)
class Clause:
    """A single segmented contract clause with exact original character offsets."""

    index: int
    heading: str
    text: str
    start: int
    end: int

    def to_dict(self) -> dict[str, object]:
        """Serialize the clause to a JSON-compatible dictionary."""
        return asdict(self)


# Heading detection patterns (applied line-by-line while preserving offsets)
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"(?:ARTICLE|Article|SECTION|Section|CLAUSE|Clause|EXHIBIT|Exhibit|SCHEDULE|Schedule)"
    r"\s+(?:[IVXLCDM]+|\d+(?:\.\d+)*)"
    r"(?:\s*[:.\-\u2013\u2014]\s*.*|\s+[A-Z].*|$)"
    r"|"
    r"\d+(?:\.\d+)*[.)]\s+[A-Za-z\"(].*"
    r"|"
    r"\([a-zA-Z0-9]{1,3}\)\s+[A-Z].*"
    r")$"
)

# Short ALL-CAPS heading line (at least 3 letters, mostly uppercase, <= 90 chars)
_ALL_CAPS_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?([A-Z][A-Z0-9\s,&/\-()'\":]{2,88})\s*:?\s*$"
)

# Reject lines that look like a full sentence or pure numbering noise
_NON_HEADING_LINE_ENDINGS = (".", ";", ",")


def normalize_with_offsets(text: str) -> NormalizedText:
    """Normalize line-break and whitespace artefacts while preserving offsets.

    - Converts CRLF (``\\r\\n``) and lone CR (``\\r``) to ``\\n``.
    - Replaces non-breaking spaces (``\\u00a0``) and tabs with regular spaces.
    - Collapses repeated horizontal spaces/tabs into a single space.
    - Does NOT lowercase, stem, lemmatize, or strip quotes/defined terms.
    - Preserves exact character index mapping back to ``text``.
    """
    if not text:
        return NormalizedText(original=text, normalized="", original_indices=[])

    norm_chars: list[str] = []
    orig_indices: list[int] = []
    i = 0
    length = len(text)
    prev_space = False

    while i < length:
        ch = text[i]

        # Handle CRLF as a single newline mapped to '\r' start index
        if ch == "\r":
            norm_chars.append("\n")
            orig_indices.append(i)
            prev_space = False
            if i + 1 < length and text[i + 1] == "\n":
                i += 2
            else:
                i += 1
            continue

        if ch == "\n":
            norm_chars.append("\n")
            orig_indices.append(i)
            prev_space = False
            i += 1
            continue

        if ch in (" ", "\t", "\u00a0", "\u200b", "\f"):
            if not prev_space:
                norm_chars.append(" ")
                orig_indices.append(i)
                prev_space = True
            i += 1
            continue

        norm_chars.append(ch)
        orig_indices.append(i)
        prev_space = False
        i += 1

    return NormalizedText(
        original=text,
        normalized="".join(norm_chars),
        original_indices=orig_indices,
    )


def _is_all_caps_heading(stripped_line: str) -> bool:
    """Return True if a line is plausibly an ALL-CAPS legal section heading."""
    if not stripped_line or len(stripped_line) < 3 or len(stripped_line) > 95:
        return False
    if stripped_line.endswith(_NON_HEADING_LINE_ENDINGS):
        return False
    match = _ALL_CAPS_HEADING_RE.match(stripped_line)
    if not match:
        return False
    letters = [c for c in stripped_line if c.isalpha()]
    if len(letters) < 3:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    # Require >= 95% uppercase letters and <= 10 words
    return upper_ratio >= 0.95 and len(stripped_line.split()) <= 10


def _is_numbered_heading(stripped_line: str) -> bool:
    """Return True if a line begins a numbered/article/section heading."""
    if not stripped_line:
        return False
    if re.match(
        r"^(?:ARTICLE|Article|SECTION|Section|CLAUSE|Clause|EXHIBIT|Exhibit|SCHEDULE|Schedule)\s+(?:[IVXLCDM]+|\d+(?:\.\d+)*)\b",
        stripped_line,
    ):
        return True
    if re.match(r"^\d+(?:\.\d+)*[.)]?\s+[A-Za-z\"'(]", stripped_line):
        # Require either a punctuation delimiter (1., 1)) or multi-level number (1.1)
        if re.match(r"^(?:\d+(?:\.\d+)+|\d+(?:\.\d+)*[.)])\s+[A-Za-z\"'(]", stripped_line):
            return True
    return False


def _extract_heading_label(first_line: str) -> str:
    """Extract a clean heading label from a clause's opening line."""
    stripped = first_line.strip()
    if not stripped:
        return ""

    # Short line that is an ALL-CAPS heading or Article/Section heading
    if _is_all_caps_heading(stripped):
        return stripped.rstrip(":").strip()

    # Pattern like "9. Indemnification. The Consultant shall..." or "1.1 Exceptions"
    inline_num = re.match(
        r"^((?:\d+(?:\.\d+)+|\d+(?:\.\d+)*[.)])\s+[A-Za-z][A-Za-z0-9\s,&/\-()'\"]{1,60}?)(?:\.\s|\:\s|\s+[\u2014\u2013-]\s|$)",
        stripped,
    )
    if inline_num:
        return inline_num.group(1).strip()

    # Pattern like "Section 5. Termination. Either party..." -> "Section 5. Termination"
    inline_sec = re.match(
        r"^((?:ARTICLE|Article|SECTION|Section|CLAUSE|Clause)\s+(?:[IVXLCDM]+|\d+(?:\.\d+)*)(?:\s*[:.\-\u2013\u2014]\s*[A-Za-z][A-Za-z0-9\s,&/\-()'\"]{1,50}?)?)(?:\.\s|\:\s|\s+[\u2014\u2013-]\s|$)",
        stripped,
    )
    if inline_sec:
        return inline_sec.group(1).strip()

    if len(stripped) <= 80 and (_is_numbered_heading(stripped) or _is_all_caps_heading(stripped)):
        return stripped.rstrip(":").strip()

    return ""


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim leading and trailing whitespace from ``text[start:end]`` preserving offsets."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def segment_contract(text: str) -> list[Clause]:
    """Segment a contract into clauses while preserving exact original offsets.

    Strategy (Section 6.2):
    1. Split on numbered headings (``1.``, ``1.1``, ``Section 5``, ``ARTICLE II``)
       and ALL-CAPS section headings.
    2. If no structural headings are detected, fall back to paragraph boundaries
       (blank-line separated blocks).
    3. If a single block has no blank lines either, return it as one clause.

    Guarantees:
    - For every returned ``Clause``, ``text[clause.start:clause.end] == clause.text``.
    - Empty or whitespace-only input returns an empty list ``[]``.
    - Defined terms in quotes/capitals are never modified or stripped.
    """
    if not text or not text.strip():
        return []

    # Collect line spans directly in the original string so offsets are exact.
    lines: list[tuple[int, int, str]] = []
    pos = 0
    for raw_line in text.splitlines(keepends=True):
        line_start = pos
        line_end = pos + len(raw_line)
        lines.append((line_start, line_end, raw_line))
        pos = line_end

    # Identify heading line indices (lines that start a new section/clause).
    heading_indices: list[int] = []
    for idx, (_ls, _le, raw_line) in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        prev_blank = idx == 0 or not lines[idx - 1][2].strip()
        if _is_all_caps_heading(stripped) and prev_blank:
            heading_indices.append(idx)
        elif _is_numbered_heading(stripped):
            # Avoid splitting inside an obvious bullet list right after a colon
            # unless the bullet starts a full numbered clause.
            heading_indices.append(idx)

    # Merge a standalone heading line immediately followed by its body lines
    # (already naturally grouped when we slice from heading_indices[i] to
    # heading_indices[i+1]). Avoid creating empty heading-only clauses when
    # two headings appear back-to-back? Keep distinct if non-empty.
    raw_spans: list[tuple[int, int, str]] = []

    if heading_indices:
        # Preserve preamble text before the first heading if non-empty
        first_h = heading_indices[0]
        if first_h > 0:
            p_start, p_end = _trim_span(text, lines[0][0], lines[first_h - 1][1])
            if p_end > p_start:
                raw_spans.append((p_start, p_end, "Preamble"))

        for i, h_idx in enumerate(heading_indices):
            next_h_idx = heading_indices[i + 1] if i + 1 < len(heading_indices) else len(lines)
            block_start = lines[h_idx][0]
            block_end = lines[next_h_idx - 1][1]
            c_start, c_end = _trim_span(text, block_start, block_end)
            if c_end <= c_start:
                continue
            heading_label = _extract_heading_label(lines[h_idx][2])
            raw_spans.append((c_start, c_end, heading_label))
    else:
        # Fallback: split on paragraph boundaries (blank lines)
        para_start: int | None = None
        para_end: int = 0
        for ls, le, raw_line in lines:
            if raw_line.strip():
                if para_start is None:
                    para_start = ls
                para_end = le
            else:
                if para_start is not None:
                    c_start, c_end = _trim_span(text, para_start, para_end)
                    if c_end > c_start:
                        raw_spans.append((c_start, c_end, ""))
                    para_start = None
        if para_start is not None:
            c_start, c_end = _trim_span(text, para_start, para_end)
            if c_end > c_start:
                raw_spans.append((c_start, c_end, ""))

    # Merge any standalone ALL-CAPS heading with the next paragraph if it was
    # the only line in its span (e.g., "CONFIDENTIALITY\n\nEach party...")
    merged_spans: list[tuple[int, int, str]] = []
    idx = 0
    while idx < len(raw_spans):
        c_start, c_end, heading = raw_spans[idx]
        chunk = text[c_start:c_end]
        if (
            "\n" not in chunk
            and _is_all_caps_heading(chunk.strip())
            and idx + 1 < len(raw_spans)
            and not raw_spans[idx + 1][2]
        ):
            nxt_start, nxt_end, _ = raw_spans[idx + 1]
            merged_spans.append((c_start, nxt_end, chunk.strip().rstrip(":").strip()))
            idx += 2
            continue
        merged_spans.append((c_start, c_end, heading))
        idx += 1

    clauses: list[Clause] = []
    for out_idx, (c_start, c_end, heading) in enumerate(merged_spans, start=1):
        clauses.append(
            Clause(
                index=out_idx,
                heading=heading if heading else f"Clause {out_idx}",
                text=text[c_start:c_end],
                start=c_start,
                end=c_end,
            )
        )
    return clauses


def preprocess_for_baseline(text: str) -> str:
    """Light normalization for TF-IDF baseline (does not touch serving offsets)."""
    return normalize_with_offsets(text).normalized
