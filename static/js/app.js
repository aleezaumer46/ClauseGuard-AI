/* ClauseGuard frontend logic — 100% offline, zero external CDNs, safe escaping. */

(function () {
  "use strict";

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function riskBadgeHtml(level, points, large) {
    const lvl = (level || "Low").toLowerCase();
    const cls = lvl === "high" ? "badge-high" : lvl === "medium" ? "badge-medium" : "badge-low";
    const size = large ? " badge-lg" : "";
    const ptsText = typeof points === "number" ? ` (${points} pts)` : "";
    return `<span class="badge ${cls}${size}">${escapeHtml(level || "Low")} Risk${escapeHtml(ptsText)}</span>`;
  }

  function setError(el, message, command) {
    if (!el) return;
    if (!message) {
      el.classList.add("hidden");
      el.innerHTML = "";
      return;
    }
    let html = `<strong>Error:</strong> ${escapeHtml(message)}`;
    if (command) {
      html += `<div style="margin-top:6px;">Training command: <code>${escapeHtml(command)}</code></div>`;
    }
    el.innerHTML = html;
    el.classList.remove("hidden");
  }

  function renderHighlightedText(originalText, signals) {
    const text = String(originalText || "");
    const spans = (signals || [])
      .filter((s) => typeof s.start === "number" && typeof s.end === "number" && s.end > s.start && s.end <= text.length)
      .sort((a, b) => a.start - b.start || b.end - a.end);

    if (!spans.length) {
      return escapeHtml(text);
    }

    // Merge overlapping spans so no fired risk phrase is ever silently dropped from highlights
    const merged = [];
    for (const s of spans) {
      const prev = merged[merged.length - 1];
      if (prev && s.start < prev.end) {
        prev.end = Math.max(prev.end, s.end);
        prev.titles.push(`${s.signal} (${s.points > 0 ? "+" : ""}${s.points} pts): ${s.explanation || ""}`);
        if (s.points >= 0) prev.isRisk = true;
      } else {
        merged.push({
          start: s.start,
          end: s.end,
          isRisk: s.points >= 0,
          titles: [`${s.signal} (${s.points > 0 ? "+" : ""}${s.points} pts): ${s.explanation || ""}`],
        });
      }
    }

    let out = "";
    let cursor = 0;
    for (const m of merged) {
      out += escapeHtml(text.slice(cursor, m.start));
      const cls = m.isRisk ? "sig-risk" : "sig-mitigate";
      out += `<mark class="${cls}" title="${escapeHtml(m.titles.join(" | "))}">${escapeHtml(text.slice(m.start, m.end))}</mark>`;
      cursor = m.end;
    }
    out += escapeHtml(text.slice(cursor));
    return out;
  }

  function renderContractSpanExcerpt(originalText, start, end) {
    const text = String(originalText || "");
    if (typeof start !== "number" || typeof end !== "number" || end <= start || end > text.length) {
      return "—";
    }
    const pad = 70;
    const ctxStart = Math.max(0, start - pad);
    const ctxEnd = Math.min(text.length, end + pad);
    const prefix = ctxStart > 0 ? "…" : "";
    const suffix = ctxEnd < text.length ? "…" : "";
    return (
      prefix +
      escapeHtml(text.slice(ctxStart, start)) +
      `<mark class="evidence-span">${escapeHtml(text.slice(start, end))}</mark>` +
      escapeHtml(text.slice(end, ctxEnd)) +
      suffix
    );
  }

  function triggerDownload(url, payload, fallbackFilename) {
    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
      .then((res) => {
        if (!res.ok) throw new Error("Export failed.");
        return res.blob();
      })
      .then((blob) => {
        const a = document.createElement("a");
        const objUrl = URL.createObjectURL(blob);
        a.href = objUrl;
        a.download = fallbackFilename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(objUrl);
      })
      .catch((err) => alert("Export error: " + err.message));
  }

  function renderBarChart(containerId, entries, colorFn) {
    const el = document.getElementById(containerId);
    if (!el) return;
    if (!entries || !entries.length) {
      el.innerHTML = `<p class="muted">No items to display.</p>`;
      return;
    }
    const maxVal = Math.max(1, ...entries.map((e) => e[1]));
    el.innerHTML = entries
      .map(([label, count]) => {
        const pct = Math.max(2, Math.round((count / maxVal) * 100));
        const extraCls = colorFn ? colorFn(label) : "";
        return `
          <div class="chart-bar-row">
            <div class="chart-bar-label" title="${escapeHtml(label)}">${escapeHtml(label)}</div>
            <div class="chart-bar-track">
              <div class="chart-bar-fill ${extraCls}" style="width:${pct}%"></div>
            </div>
            <div style="text-align:right;font-variant-numeric:tabular-nums;"><strong>${escapeHtml(count)}</strong></div>
          </div>`;
      })
      .join("");
  }

  // -------------------------------------------------------------------------
  // Page 2: Analyze Clause
  // -------------------------------------------------------------------------
  function initClausePage() {
    const form = document.getElementById("clause-form");
    if (!form) return;

    const textarea = document.getElementById("clause-text");
    const submitBtn = document.getElementById("clause-submit");
    const clearBtn = document.getElementById("clause-clear");
    const loading = document.getElementById("clause-loading");
    const errorBox = document.getElementById("clause-error");
    const resultsBox = document.getElementById("clause-results");

    document.querySelectorAll(".example-btn[data-example]").forEach((btn) => {
      btn.addEventListener("click", () => {
        textarea.value = btn.getAttribute("data-example") || "";
        textarea.focus();
      });
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        textarea.value = "";
        resultsBox.classList.add("hidden");
        setError(errorBox, null);
      });
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError(errorBox, null);
      const text = textarea.value.trim();
      if (!text) {
        setError(errorBox, "Please paste a clause or pick one of the example clauses above.");
        return;
      }

      submitBtn.disabled = true;
      loading.classList.add("show");
      resultsBox.classList.add("hidden");

      try {
        const res = await fetch("/api/analyze-clause", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: textarea.value }),
        });
        const data = await res.json();
        if (!res.ok) {
          setError(errorBox, data.error || "Analysis failed.", data.training_command);
          return;
        }
        renderClauseResult(data);
        resultsBox.classList.remove("hidden");
      } catch (err) {
        setError(errorBox, "Could not reach the local Flask server.");
      } finally {
        submitBtn.disabled = false;
        loading.classList.remove("show");
      }
    });
  }

  function renderClauseResult(data) {
    document.getElementById("res-clause-type").textContent = data.type;
    document.getElementById("res-clause-model").textContent = data.model_name || data.model_type;
    document.getElementById("res-risk-badge").innerHTML = riskBadgeHtml(
      data.risk.level,
      data.risk.points,
      true
    );

    const confPct = (data.confidence * 100).toFixed(1) + "%";
    document.getElementById("res-clause-confidence").textContent = confPct;

    const noteEl = document.getElementById("res-confidence-note");
    if (data.low_confidence && data.confidence_note) {
      noteEl.textContent = data.confidence_note;
      noteEl.classList.remove("hidden");
    } else {
      noteEl.classList.add("hidden");
    }

    document.getElementById("res-top3").innerHTML = (data.top3 || [])
      .map((item) => {
        const pct = Math.max(1, Math.round(item.confidence * 100));
        return `
          <div class="prob-row">
            <div><strong>${escapeHtml(item.label)}</strong></div>
            <div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>
            <div style="text-align:right;font-variant-numeric:tabular-nums;">${(item.confidence * 100).toFixed(1)}%</div>
          </div>`;
      })
      .join("");

    document.getElementById("res-clause-highlight").innerHTML = renderHighlightedText(
      data.text,
      data.risk.signals
    );
    document.getElementById("res-clause-explanation").textContent = data.explanation;

    document.getElementById("res-base-reason").innerHTML =
      `Base type score: <strong>${escapeHtml(data.risk.base_type)}</strong> (${data.risk.base_points} pts) &bull; Rubric: <code>${escapeHtml(data.risk.rubric_version)}</code>`;

    const signalsBody = document.getElementById("res-signals-body");
    const sigs = data.risk.signals || [];
    if (!sigs.length) {
      signalsBody.innerHTML = `<tr><td colspan="4" class="muted">No additional linguistic risk signals fired. Score reflects base provision type only.</td></tr>`;
    } else {
      signalsBody.innerHTML = sigs
        .map((s) => {
          const ptsCls = s.points < 0 ? "badge-low" : "badge-high";
          const sign = s.points > 0 ? "+" : "";
          return `
            <tr>
              <td><code>${escapeHtml(s.signal)}</code></td>
              <td>"${escapeHtml(s.matched)}"</td>
              <td><span class="badge ${ptsCls}">${sign}${s.points} pts</span></td>
              <td>${escapeHtml(s.explanation)}</td>
            </tr>`;
        })
        .join("");
    }
  }

  // -------------------------------------------------------------------------
  // Page 3: Analyze Contract
  // -------------------------------------------------------------------------
  let lastContractReport = null;

  function initContractPage() {
    const form = document.getElementById("contract-form");
    if (!form) return;

    const textarea = document.getElementById("contract-text");
    const fileInput = document.getElementById("contract-file");
    const sampleBtn = document.getElementById("load-sample-contract");
    const clearBtn = document.getElementById("contract-clear");
    const submitBtn = document.getElementById("contract-submit");
    const loading = document.getElementById("contract-loading");
    const errorBox = document.getElementById("contract-error");
    const resultsBox = document.getElementById("contract-results");

    if (sampleBtn) {
      sampleBtn.addEventListener("click", () => {
        const tmpl = document.getElementById("sample-contract-data");
        if (tmpl) {
          try {
            textarea.value = JSON.parse(tmpl.textContent);
          } catch (_err) {
            textarea.value = tmpl.textContent;
          }
        }
        fileInput.value = "";
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        textarea.value = "";
        fileInput.value = "";
        lastContractReport = null;
        resultsBox.classList.add("hidden");
        setError(errorBox, null);
      });
    }

    document.getElementById("export-json")?.addEventListener("click", () => {
      if (lastContractReport) {
        triggerDownload("/api/export/json", lastContractReport, `${lastContractReport.document_id || "report"}.json`);
      }
    });
    document.getElementById("export-csv")?.addEventListener("click", () => {
      if (lastContractReport) {
        triggerDownload("/api/export/csv", lastContractReport, `${lastContractReport.document_id || "report"}.csv`);
      }
    });
    document.getElementById("export-html")?.addEventListener("click", () => {
      if (lastContractReport) {
        triggerDownload("/api/export/html", lastContractReport, `${lastContractReport.document_id || "report"}.html`);
      }
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError(errorBox, null);

      const hasFile = fileInput.files && fileInput.files.length > 0;
      const text = textarea.value.trim();
      if (!hasFile && !text) {
        setError(errorBox, "Please paste a contract or upload a UTF-8 .txt file.");
        return;
      }

      submitBtn.disabled = true;
      loading.classList.add("show");
      resultsBox.classList.add("hidden");

      try {
        let res;
        if (hasFile) {
          const fd = new FormData();
          fd.append("file", fileInput.files[0]);
          res = await fetch("/api/analyze-contract", { method: "POST", body: fd });
        } else {
          res = await fetch("/api/analyze-contract", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: textarea.value, document_id: "pasted_contract" }),
          });
        }
        const data = await res.json();
        if (!res.ok) {
          setError(errorBox, data.error || "Contract analysis failed.", data.training_command);
          return;
        }
        lastContractReport = data;
        renderContractReport(data);
        resultsBox.classList.remove("hidden");
      } catch (err) {
        setError(errorBox, "Could not reach the local Flask server.");
      } finally {
        submitBtn.disabled = false;
        loading.classList.remove("show");
      }
    });
  }

  function renderContractReport(report) {
    const cr = report.contract_risk;
    const orig = report.original_text || "";

    document.getElementById("c-risk-badge").innerHTML = riskBadgeHtml(cr.level, cr.points, true);
    document.getElementById("c-total-clauses").textContent = report.summary.total_clauses;
    document.getElementById("c-count-high").textContent = cr.counts_by_level.High;
    document.getElementById("c-count-med").textContent = cr.counts_by_level.Medium;
    document.getElementById("c-count-low").textContent = cr.counts_by_level.Low;
    document.getElementById("c-found-cats").textContent = `${report.summary.found_categories} / 12`;

    document.getElementById("c-models-note").textContent =
      `Classifier: ${report.models_used.classifier} | Extraction: ${report.models_used.extraction} | Rubric: ${cr.rubric_version}`;

    document.getElementById("c-top-reasons").innerHTML = (cr.top_reasons || [])
      .map((r) => `<li>${escapeHtml(r)}</li>`)
      .join("");

    // 12-category checklist
    document.getElementById("c-categories-body").innerHTML = (report.categories || [])
      .map((cat) => {
        const statusBadge = cat.found
          ? `<span class="badge badge-medium">Found</span>`
          : `<span class="badge badge-neutral">Not found above threshold</span>`;
        const uncNote = cat.uncertain && cat.uncertainty_note
          ? `<div class="muted" style="color:var(--risk-med-fg);margin-top:3px;">${escapeHtml(cat.uncertainty_note)}</div>`
          : "";
        const spanHtml = cat.found && cat.span
          ? `<div class="highlight-box" style="padding:8px 10px;font-size:0.84rem;">${renderContractSpanExcerpt(orig, cat.span.start, cat.span.end)}</div>
             <div class="muted" style="margin-top:2px;">Offsets: <code>${cat.span.start}–${cat.span.end}</code></div>`
          : `<span class="muted">Not found by the model above the confidence threshold.</span>`;
        return `
          <tr>
            <td><strong>${escapeHtml(cat.category)}</strong></td>
            <td>${statusBadge}${uncNote}</td>
            <td style="font-variant-numeric:tabular-nums;">${(cat.score * 100).toFixed(0)}%</td>
            <td>${spanHtml}</td>
          </tr>`;
      })
      .join("");

    // Clause-by-clause table
    document.getElementById("c-clauses-body").innerHTML = (report.clauses || [])
      .map((cl) => {
        const sigsHtml = (cl.risk.signals || []).length
          ? cl.risk.signals
              .map((s) => {
                const badgeCls = s.points < 0 ? "badge-low" : "badge-high";
                return `<span class="badge ${badgeCls}" style="margin:2px 2px 2px 0;" title="${escapeHtml(s.explanation)}">${escapeHtml(s.signal)} (${s.points > 0 ? "+" : ""}${s.points})</span>`;
              })
              .join("")
          : `<span class="muted">Base type only (${cl.risk.base_points} pts)</span>`;

        const lowConf = cl.low_confidence
          ? `<div class="muted" style="color:var(--risk-med-fg);">Low confidence</div>`
          : "";

        return `
          <tr>
            <td>${cl.index}</td>
            <td><strong>${escapeHtml(cl.heading)}</strong></td>
            <td>${escapeHtml(cl.type)}<div class="muted">${(cl.confidence * 100).toFixed(1)}%</div>${lowConf}</td>
            <td>${riskBadgeHtml(cl.risk.level, cl.risk.points, false)}</td>
            <td>${sigsHtml}</td>
            <td>${escapeHtml(cl.explanation)}</td>
          </tr>`;
      })
      .join("");
  }

  // -------------------------------------------------------------------------
  // Page 4: Bulk Analysis
  // -------------------------------------------------------------------------
  let lastBulkResult = null;

  function initBulkPage() {
    const form = document.getElementById("bulk-form");
    if (!form) return;

    const filesInput = document.getElementById("bulk-files");
    const modeSelect = document.getElementById("bulk-mode");
    const colInput = document.getElementById("bulk-text-col");
    const submitBtn = document.getElementById("bulk-submit");
    const loading = document.getElementById("bulk-loading");
    const errorBox = document.getElementById("bulk-error");
    const resultsBox = document.getElementById("bulk-results");

    document.getElementById("bulk-export-json")?.addEventListener("click", () => {
      if (!lastBulkResult) return;
      const blob = new Blob([JSON.stringify(lastBulkResult, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "clauseguard_bulk_results.json";
      a.click();
    });

    document.getElementById("bulk-export-csv")?.addEventListener("click", () => {
      if (lastBulkResult) {
        triggerDownload("/api/export/bulk-csv", lastBulkResult, "clauseguard_bulk_results.csv");
      }
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError(errorBox, null);
      if (!filesInput.files || !filesInput.files.length) {
        setError(errorBox, "Please select at least one UTF-8 .txt or .csv file.");
        return;
      }

      const fd = new FormData();
      for (const f of filesInput.files) fd.append("files", f);
      fd.append("mode", modeSelect.value);
      if (colInput.value.trim()) fd.append("text_column", colInput.value.trim());

      submitBtn.disabled = true;
      loading.classList.add("show");
      resultsBox.classList.add("hidden");

      try {
        const res = await fetch("/api/bulk", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) {
          setError(errorBox, data.error || "Bulk analysis failed.", data.training_command);
          return;
        }
        lastBulkResult = data;
        renderBulkResults(data);
        resultsBox.classList.remove("hidden");
      } catch (err) {
        setError(errorBox, "Could not reach the local Flask server.");
      } finally {
        submitBtn.disabled = false;
        loading.classList.remove("show");
      }
    });
  }

  function renderBulkResults(data) {
    document.getElementById("b-total").textContent = data.summary.total_items;
    document.getElementById("b-processed").textContent = data.summary.processed;
    document.getElementById("b-skipped").textContent = data.summary.skipped_empty;

    const distEntries = Object.entries(data.charts.risk_distribution || {});
    renderBarChart("chart-risk-dist", distEntries, (lbl) => lbl.toLowerCase());
    renderBarChart("chart-clause-types", data.charts.top_clause_types || []);
    renderBarChart("chart-risk-signals", data.charts.top_risk_signals || [], () => "high");
    renderBarChart("chart-missing-cats", data.charts.missing_categories || [], () => "medium");

    document.getElementById("bulk-items-body").innerHTML = (data.items || [])
      .map((item) => {
        if (item.status === "skipped_empty") {
          return `<tr>
            <td><code>${escapeHtml(item.id)}</code></td>
            <td><span class="badge badge-neutral">skipped_empty</span></td>
            <td>—</td><td>0</td><td>Empty text preserved per spec</td>
          </tr>`;
        }
        const detail = data.mode === "clause"
          ? `${escapeHtml(item.type)} (${((item.confidence || 0) * 100).toFixed(1)}%)`
          : (item.top_reasons || []).slice(0, 2).map(escapeHtml).join("; ");
        return `<tr>
          <td><code>${escapeHtml(item.id)}</code></td>
          <td><span class="badge badge-accent">ok</span></td>
          <td>${riskBadgeHtml(item.risk_level, item.risk_points, false)}</td>
          <td>${escapeHtml(item.total_clauses)}</td>
          <td>${detail}</td>
        </tr>`;
      })
      .join("");
  }

  // -------------------------------------------------------------------------
  // Mobile Sidebar Drawer & Dashboard SVG Charts (100% offline, real data)
  // -------------------------------------------------------------------------
  function initSidebar() {
    const sidebar = document.getElementById("sidebar");
    const openBtn = document.getElementById("menu-toggle");
    const closeBtn = document.getElementById("sidebar-close");
    const backdrop = document.getElementById("sidebar-backdrop");
    if (!sidebar) return;

    function open() {
      sidebar.classList.add("open");
      backdrop?.classList.add("show");
    }
    function close() {
      sidebar.classList.remove("open");
      backdrop?.classList.remove("show");
    }
    openBtn?.addEventListener("click", open);
    closeBtn?.addEventListener("click", close);
    backdrop?.addEventListener("click", close);
  }

  function initDashboardCharts() {
    const dataEl = document.getElementById("dashboard-metrics-json");
    if (!dataEl) return;
    let metrics;
    try {
      metrics = JSON.parse(dataEl.textContent);
    } catch (_err) {
      return;
    }

    // 1. Grouped SVG bar chart: Classification models (real locked test metrics)
    const modelHost = document.getElementById("dash-model-chart");
    if (modelHost && metrics.classification) {
      const entries = Object.values(metrics.classification).sort(
        (a, b) => Number(b.macro_f1 || 0) - Number(a.macro_f1 || 0)
      );
      const metricDefs = [
        { key: "accuracy", label: "Accuracy" },
        { key: "macro_f1", label: "Macro F1 (Primary)" },
        { key: "weighted_f1", label: "Weighted F1" },
      ];
      const colors = ["#0f766e", "#64748b", "#2563eb"];
      const W = 560;
      const H = 225;
      const padL = 42;
      const padR = 16;
      const padT = 32;
      const padB = 40;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const groupW = plotW / metricDefs.length;
      const barW = Math.min(44, (groupW - 34) / Math.max(1, entries.length));

      let gridSvg = "";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
        const y = padT + plotH * (1 - tick);
        gridSvg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
        gridSvg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${Math.round(tick * 100)}%</text>`;
      });

      let barsSvg = "";
      metricDefs.forEach((md, gIdx) => {
        const gx = padL + gIdx * groupW;
        const totalBarsW = entries.length * barW + (entries.length - 1) * 10;
        const startX = gx + (groupW - totalBarsW) / 2;
        entries.forEach((m, mIdx) => {
          const val = Number(m[md.key] || 0);
          const bh = Math.max(2, val * plotH);
          const bx = startX + mIdx * (barW + 10);
          const by = padT + plotH - bh;
          const col = colors[mIdx % colors.length];
          barsSvg += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="4" fill="${col}">
            <title>${escapeHtml(m.name)} — ${escapeHtml(md.label)}: ${(val * 100).toFixed(2)}%</title>
          </rect>`;
          barsSvg += `<text x="${bx + barW / 2}" y="${by - 5}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0f172a">${(val * 100).toFixed(1)}%</text>`;
        });
        barsSvg += `<text x="${gx + groupW / 2}" y="${H - 14}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">${escapeHtml(md.label)}</text>`;
      });

      let legendSvg = "";
      let lx = padL;
      entries.forEach((m, idx) => {
        const shortName = m.name.length > 30 ? m.name.slice(0, 28) + "…" : m.name;
        legendSvg += `<rect x="${lx}" y="8" width="11" height="11" rx="2.5" fill="${colors[idx % colors.length]}"/>`;
        legendSvg += `<text x="${lx + 16}" y="17.5" font-size="11" font-weight="600" fill="#334155">${escapeHtml(shortName)}</text>`;
        lx += shortName.length * 6.4 + 34;
      });

      modelHost.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Classification model comparison bar chart">${legendSvg}${gridSvg}${barsSvg}</svg>`;
    }

    // 2. Crisp SVG Donut Chart: Frozen Risk Rubric Split (real counts)
    const donutHost = document.getElementById("dash-rubric-donut");
    if (donutHost && metrics.risk_rubric && metrics.risk_rubric.per_level) {
      const levels = [
        { key: "Low", color: "#16a34a" },
        { key: "Medium", color: "#d97706" },
        { key: "High", color: "#dc2626" },
      ];
      const total = Math.max(1, Number(metrics.risk_rubric.total_clauses || 0));
      const r = 62;
      const cx = 82;
      const cy = 82;
      const circ = 2 * Math.PI * r;
      let offset = 0;

      let rings = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#f1f5f9" stroke-width="20"/>`;
      levels.forEach((lv) => {
        const count = Number((metrics.risk_rubric.per_level[lv.key] || {}).support || 0);
        const seg = (count / total) * circ;
        rings += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${lv.color}" stroke-width="20"
          stroke-dasharray="${seg.toFixed(2)} ${(circ - seg).toFixed(2)}"
          stroke-dashoffset="${(-offset).toFixed(2)}"
          transform="rotate(-90 ${cx} ${cy})">
          <title>${lv.key} Risk: ${count} clauses (${((count / total) * 100).toFixed(1)}%)</title>
        </circle>`;
        offset += seg;
      });

      const accPct = (Number(metrics.risk_rubric.accuracy || 0) * 100).toFixed(1) + "%";
      donutHost.innerHTML = `<svg viewBox="0 0 164 164" role="img" aria-label="Frozen risk rubric evaluation split">
        ${rings}
        <text x="${cx}" y="${cy - 4}" text-anchor="middle" font-size="22" font-weight="700" fill="#0f172a">${escapeHtml(accPct)}</text>
        <text x="${cx}" y="${cy + 14}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#64748b">Accuracy</text>
      </svg>`;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSidebar();
    initDashboardCharts();
    initClausePage();
    initContractPage();
    initBulkPage();
  });
})();
