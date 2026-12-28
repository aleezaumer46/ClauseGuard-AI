# ClauseGuard — Error Analysis (Real Held-Out Test Outputs)

*Generated: 2026-12-27 08:44 UTC*
*Primary classifier reviewed: TF-IDF + Logistic Regression*
*Extraction model reviewed: Keyword/Regex Retrieval Baseline*
*Rubric version: `1.0.0-frozen` (frozen before evaluation)*

## 1. Error Category Counts (Automated Categorization over Reviewed Errors)

Total real errors categorized: **55**

| Error Category | Count |
|---|---|
| Unusual wording / multi-topic provision | 26 |
| Extraction wrong boundary / partial span | 14 |
| Extraction missed span (unusual phrasing) | 10 |
| Closely related provision types (top-10 confused pair) | 4 |
| Extraction false find (keyword overlap without legal duty) | 1 |

## 2. Top-10 Confused Classification Label Pairs

| True Label | Predicted Label | Count |
|---|---|---|
| Applicable Laws | Governing Laws | 30 |
| Tax Withholdings | Withholdings | 22 |
| Successors | Binding Effects | 21 |
| No Waivers | Waivers | 21 |
| Modifications | Amendments | 19 |
| Integration | Entire Agreements | 18 |
| Defined Terms | Definitions | 17 |
| Waivers | No Waivers | 15 |
| Definitions | Defined Terms | 15 |
| Authorizations | Authority | 15 |

## 3. Sample Classification Errors (Locked LEDGAR Test Set)

| # | True Label | Predicted Label | Length (chars) | Text Context |
|---|---|---|---|---|
| 1 | Interpretations | Definitions | 241 | For purposes of this Amendment, all terms used herein which are not otherwise defined herein, including but not limited to, those terms used in the recitals hereto, shall have the respective meanings assigned thereto in the Credit Agreement… |
| 2 | Binding Effects | Releases | 809 | Employee has been advised, and hereby is advised in writing, to consult with an attorney of his choice regarding the form and content of this Confirming Release, and he represents that he has had a sufficient opportunity (and a full 21 days… |
| 3 | Applicable Laws | Governing Laws | 260 | THIS AMENDMENT AND ANY CLAIMS, CONTROVERSY, DISPUTE OR CAUSES OF ACTION (WHETHER IN CONTRACT OR TORT OR OTHERWISE) BASED UPON, ARISING OUT OF OR RELATING TO THIS AMENDMENT SHALL BE CONSTRUED IN ACCORDANCE WITH AND GOVERNED BY THE LAWS OF TH… |
| 4 | Waivers | No Waivers | 409 | The failure of either party to assert a right hereunder or to insist upon compliance with any term or condition of this Agreement shall not constitute a waiver of that right or excuse a similar subsequent failure to perform any such term or… |
| 5 | Authority | Arbitration | 790 | All disputes involving Arbitrable Claims shall be decided by a single arbitrator. The arbitrator shall be selected by mutual agreement of the parties within 30 days of the effective date of the notice initiating the arbitration. If the part… |
| 6 | Miscellaneous | Amendments | 249 | Sections 20(b) and 20(h) of each of the Partner Agreements is hereby amended by adding the phrase “, Class E-1 Common Units” immediately after the term “Retained P Units” where such latter term appears in such Sections 20(b) and 20(h), resp… |
| 7 | Consents | No Conflicts | 580 | The execution and delivery by Buyer of this Agreement, Buyer’s performance hereunder, and the consummation of the transactions contemplated hereby do not require any Consent under any Contract to which Buyer is a party or by which Buyer’s a… |
| 8 | Terminations | Survival | 883 | Upon consummation of an IPO or a Sale of the Company, this Agreement will be terminated (and replaced, in the case of an IPO, by a suitable replacement stockholders’ agreement as reasonably determined by the Board of Directors immediately p… |
| 9 | Amendments | Modifications | 127 | This Agreement may not be modified or changed except by an instrument or instruments in writing executed by the parties hereto.… |
| 10 | Disclosures | Representations | 938 | A true and correct copy of the rent roll (the “ Closing Rent Roll ”) for the Property as of January 18, 2019 is attached hereto as Schedule  4.7(B) . The Closing Rent Roll constitutes a true, correct, and complete in all material respects l… |
| 11 | General | Vesting | 282 | Except as otherwise provided below or in the Award Document, all Options will become exercisable at the rate of 20% per year on each of the first five anniversaries of the Grant Date and will expire and terminate at 4:00 p.m. Eastern Time o… |
| 12 | General | Vesting | 786 | Subject to the other provisions of this Section 2, the PSUs shall vest as set forth on Schedule 1 to this Agreement, based on the achievement of the performance goal for the performance period set forth on Schedule 1, as certified by the Co… |
| 13 | Taxes | Withholdings | 548 | All payments to be made by the Performance Guarantor hereunder shall be made free and clear of any deduction or withholding. If the Performance Guarantor is required by Law to make any deduction or withholding on account of Tax or otherwise… |
| 14 | Duties | Positions | 187 | Executive shall report exclusively and directly to the Chief Executive Officer of the Parent Company (“ CEO ”), and to the Boards of Directors of the Companies (the “ Companies Boards ”).… |
| 15 | General | Duties | 1510 | Executive shall devote a substantial majority of his business time, attention, skill, and effort to the performance of his duties under this Agreement. Executive may, to the extent such activities do not impair the performance of his duties… |
| 16 | Miscellaneous | Terminations | 1493 | For the avoidance of doubt, the benefits payable pursuant to Sections 8(b) through (c) are mutually exclusive and not cumulative. All lump sum payments provided in this Section 8 shall be made no later than the 60 th day following your term… |
| 17 | Expenses | Taxes | 1499 | Any Property Costs that are not reflected in the adjustments to the Purchase Price following the final adjustment pursuant to Section 9.4(b) shall be treated as follows: (a) all Property Costs for which Seller is responsible under Section 2… |
| 18 | Releases | Effective Dates | 220 | Upon re-execution, the date of such re-execution will be the date on which you sign this Agreement for the purposes of this Agreement, including without limitation, for the purposes of the Release set forth in Section 7.… |
| 19 | Miscellaneous | Enforceability | 631 | Each of the parties hereto agrees that this Commitment Letter is a binding and enforceable agreement (subject to the effects of bankruptcy, insolvency, fraudulent transfer, fraudulent conveyance, reorganization and other similar laws relati… |
| 20 | Interpretations | General | 259 | Any reference in this Agreement to Section 409A of the Code will also include any proposed, temporary or final regulations, or any other guidance, promulgated with respect to such Section by the U.S. Department of the Treasury or the Intern… |

## 4. Sample Extraction Errors (Locked CUAD Test Contracts)

| # | Contract | Category | Error Type | Span F1 | Gold Snippet | Predicted Snippet |
|---|---|---|---|---|---|---|
| 1 | CENTRACKINTERNATIONALINC_10_ | Governing Law | missed_span | 0.0 | This Agreement was entered into in the State of Florida, and its validity, construction, interpretation, and legal effect shall be governed by the laws and judicial decisions of th | (no answer) |
| 2 | CENTRACKINTERNATIONALINC_10_ | Limitation Of Liability | wrong_boundary | 0.057 | i-on will not be liable under any circumstances for any lost profits or other consequential damages, even if i-on has been advised as to the possibility of such damages. i-on's lia | LIMITATION OF LIABILITY |
| 3 | DovaPharmaceuticalsInc_20181 | Governing Law | wrong_boundary | 0.036 | This Agreement and any and all matters arising directly or indirectly herefrom shall be governed by and construed and enforced in accordance with the internal laws of the [***] app | 13.5 Governing Law. |
| 4 | DovaPharmaceuticalsInc_20181 | Non-Compete | wrong_boundary | 0.0 | [***], neither Valeant nor its Affiliates shall, directly or indirectly, [***] in the Territory other than the Product; provided that if the Agreement is terminated by Dova pursuan | 2.3 Non-Competition; Non-Solicitation. |
| 5 | DovaPharmaceuticalsInc_20181 | Exclusivity | wrong_boundary | 0.419 | During the Term, subject to the terms and conditions of this Agreement, Dova hereby grants to Valeant the right, on a co-exclusive basis (solely with Dova and its Affiliates), to D | 2.4.1 Valeant shall have the non-exclusive right to use the Dova Trademarks and Copyrights solely on Product Materials in order to perform the Valeant Activities and solely in acco |
| 6 | DovaPharmaceuticalsInc_20181 | Change Of Control | missed_span | 0.0 | Notwithstanding the foregoing, (a) either Party may, without the other Party's consent, assign this Agreement and its rights and obligations hereunder in whole or in part to an Aff | (no answer) |
| 7 | DovaPharmaceuticalsInc_20181 | Anti-Assignment | missed_span | 0.0 | Any attempted assignment not in accordance with this Section 13.2 shall be void. | (no answer) |
| 8 | DovaPharmaceuticalsInc_20181 | IP Ownership Assignment | missed_span | 0.0 | The ownership, and all goodwill from the use, of any Dova Trademarks and Copyrights shall at all times vest in and inure to the benefit of Dova, and Valeant shall assign, and hereb | (no answer) |
| 9 | DovaPharmaceuticalsInc_20181 | Uncapped Liability | missed_span | 0.0 | THE FOREGOING SENTENCE SHALL NOT LIMIT (1) THE OBLIGATIONS OF EITHER PARTY TO INDEMNIFY THE OTHER PARTY FROM AND AGAINST THIRD PARTY CLAIMS UNDER SECTION 11.1 OR 11.2, AS APPLICABL | (no answer) |
| 10 | DovaPharmaceuticalsInc_20181 | Limitation Of Liability | wrong_boundary | 0.057 | NOTWITHSTANDING ANY OTHER PROVISION CONTAINED HEREIN (OTHER THAN AS SET FORTH IN THE SECOND SENTENCE OF THIS SECTION 11.4), IN NO EVENT SHALL DOVA (OR ITS AFFILIATES) OR VALEANT (O | 11.4 Limitation of Liability. |
| 11 | PACIRA PHARMACEUTICALS, INC. | Renewal Term | wrong_boundary | 0.467 | Thereafter  the term of this Agreement shall automatically renew for consecutive periods of two (2) years each. | The Lease Term shall automatically renew at the end of each calendar quarter of  the Lease Term. |
| 12 | PACIRA PHARMACEUTICALS, INC. | Governing Law | wrong_boundary | 0.374 | This Agreement and the relationship between the Parties shall be governed by, and interpreted in accordance with New  York law without regard to provisions related to conflicts of  | This Note shall be governed by and construed in accordance with the laws of the State of New York, excluding any  conflict-of-laws rule or principle that may refer the governance,  |
| 13 | PACIRA PHARMACEUTICALS, INC. | Non-Compete | wrong_boundary | 0.0 | EKR shall not, during [**], market, distribute or sell a Competing Product in the Territory unless during such time an A/B  rated generic product of the Product(s) is launched in s | 4.16 Non-Compete. |
| 14 | PACIRA PHARMACEUTICALS, INC. | Exclusivity | wrong_boundary | 0.449 | PPI hereby grants EKR the exclusive right and license (with the right to sublicense) to use, market, promote, sell, distribute and warehouse the Products (the "Distribution Rights" | Pursuant to that certain Strategic Licensing, Distribution and Marketing Agreement between EKR and PPI dated as of August 10, 2007  (the "Original Agreement"), PPI granted and EKR  |
| 15 | PACIRA PHARMACEUTICALS, INC. | Change Of Control | wrong_boundary | 0.303 | (iii) upon any Change of Control (as defined in Section 20.4) of PPI, by repayment to EKR in full of the balance of the  Advanced Royalty Payment not previously used for offsets, w | (iii) upon any Change of Control (as defined in Section 20. |
| 16 | PACIRA PHARMACEUTICALS, INC. | IP Ownership Assignment | wrong_boundary | 0.4 | (d) EKR shall assign to PPI free of charge any domain name registrations it has registered pursuant to Section 8.5; | Except as set out in this Agreement, all right, title and interest in the PPI IP or Trademarks shall belong to PPI and EKR shall not have any right, title or interest in the PPI IP |
| 17 | PACIRA PHARMACEUTICALS, INC. | Uncapped Liability | missed_span | 0.0 | however that such limitation shall not apply to the extent that EKR or any EKR Indemnified Party is required to pay in excess of such  amount to a third party in respect of a final | (no answer) |
| 18 | PACIRA PHARMACEUTICALS, INC. | Limitation Of Liability | missed_span | 0.0 | Notwithstanding anything contained in this Agreement or the Transition Services and Inventory Agreement or the  Supply Agreement in no circumstance shall either Party be liable to  | (no answer) |
| 19 | ThriventVariableInsuranceAcc | Anti-Assignment | missed_span | 0.0 | Society membership rights and privileges cannot be transferred or assigned. | (no answer) |
| 20 | HERTZGLOBALHOLDINGS,INC_07_0 | Governing Law | wrong_boundary | 0.0 | This Agreement and all disputes or controversies arising out of or relating to this Agreement or the transactions contemplated hereby shall be governed by, and construed in accorda | Governing Law. |

## 5. Risk Rubric Disagreements (`data/risk_test.csv`)

Overall rubric accuracy: **0.8400** (21 disagreements out of 125 clauses).

| ID | Type | Expected | Predicted (pts) | Expected Signals | Fired Signals | Assessment | Text |
|---|---|---|---|---|---|---|---|
| R005 | Non-Compete | High | Medium (28) | worldwide_restriction | worldwide_restriction | Worldwide non-compete | Employee shall not compete with the Company worldwide for a period of three years following termination. |
| R011 | Payments | High | Medium (29) | liquidated_damages, unlimited_scope | liquidated_damages, unlimited_scope | Penalty plus unlimited scope | In the event of late delivery, Supplier shall pay liquidated damages equal to fifty thousand dollars, without limitation. |
| R014 | Dispute Resolution | High | Medium (21) | waiver_clause, binding_arbitration | binding_arbitration, mutual_balance, waiver_clause | Jury waiver plus binding arbitration | Each party waives all right to a waiver of jury trial and submits exclusively to binding arbitration in a foreign seat. |
| R015 | Payments | High | Medium (25) | high_late_fee, liquidated_damages | high_late_fee, liquidated_damages | High late fee plus liquidated damages | Failure to pay any invoice shall incur a late fee of 3% per month plus liquidated damages of ten percent of the contract value. |
| R020 | Anti-Assignment | High | Medium (24) | sole_discretion | sole_discretion | Asymmetric anti-assignment | Contractor may not assign this Agreement under any circumstances, while Company may assign freely in its sole discretion. |
| R021 | Licenses | High | Medium (28) | perpetual_irrevocable, waiver_clause | perpetual_irrevocable, waiver_clause | Perpetual irrevocable license with waiver | Vendor grants Client a perpetual, irrevocable license and waives all claims regarding future derivative works. |
| R029 | Termination For Convenience | High | Medium (24) | without_cause, waiver_clause | without_cause | One-sided exit waiving termination fees | Termination for convenience may be exercised by Buyer without cause upon zero days notice, and Seller waives termination fees. |
| R033 | Exclusivity | High | High (33) | auto_renewal, long_renewal_term, long_notice_window | long_notice_window, long_renewal_term | Five-year auto-renewing exclusivity | The exclusive supply commitment renews automatically for five-year terms unless canceled with 180 days notice. |
| R047 | Anti-Assignment | Medium | Low (12) | — | — | Balanced anti-assignment with carve-out | Neither party may assign this Agreement without prior written consent, except to an affiliate in connection with a merger. |
| R049 | Payments | Medium | Low (13) | high_late_fee | high_late_fee | Late fee above 1.5%/month threshold | Overdue invoices shall bear a late fee of 2% per month until paid in full. |
| R050 | Term | Medium | Low (14) | long_notice_window | long_notice_window | Long opt-out notice window | To opt out of renewal, Customer must deliver written notice at least 120 days prior to expiration. |
| R051 | Term | Medium | Low (12) | at_any_time | at_any_time | Beta suspension timing | Company may suspend non-essential beta features at any time upon reasonable effort to inform Customer. |
| R058 | Non-Solicitation | Medium | Low (14) | — | — | Standard non-solicitation clause | Developer shall not solicit employees of Client for a period of eighteen months after project completion. |
| R060 | Expenses | Medium | Low (3) | high_late_fee | — | Late fee in expenses clause | Customer shall reimburse pre-approved costs plus a 2.5% monthly late fee on amounts unpaid after sixty days. |
| R070 | Anti-Assignment | Medium | Low (12) | — | — | Reasonableness-qualified assignment | Neither party shall assign its obligations without consent, provided consent shall not be unreasonably withheld. |

## 6. What Would Improve the System Next

The largest accuracy and usefulness gain would come from fine-tuning `nlpaueb/legal-bert-base-uncased` on a GPU (Colab or Kaggle) for both LEDGAR provision classification and CUAD extractive QA — replacing the CPU-only BiLSTM fallback and regex extraction baseline — and calibrating the SQuAD-v2 no-answer threshold per category on validation contracts rather than using one global threshold. Adding multi-label support for hybrid clauses (e.g., sentences combining renewal and termination), improving clause segmentation around long multi-paragraph definitions, and expanding the evaluation set with attorney-reviewed local (non-US) commercial templates would further reduce real-world error rates while preserving full transparency.
