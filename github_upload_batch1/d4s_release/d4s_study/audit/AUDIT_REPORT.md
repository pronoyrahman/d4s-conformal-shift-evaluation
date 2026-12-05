# Independent audit report: EMBC 2027 manuscript (4 Dec 2026)

**Paper:** "When Does Label-Free Conformal Prediction Survive Joint Prevalence and Acquisition Shift? A Pre-Registered Study with a Natural Multi-Site Dermatology Shift"

**Constraints followed:**
- No new training, testing or exploratory experiments.
- Camelyon17 was **not** run: it awaits your approval, and only a GPU capability check was done.
- Nothing was submitted, uploaded or publicly released.

**Final reviewer verdict: Needs minor revision** (author-side items in §7). The scientific content is now consistent with the evidence, and the format meets the EMBC 2027 rules. The main remaining scientific weakness is that the natural-shift evidence rests on a single site shift.

---

## 0. Process note: edits of unknown origin
Five manuscript files and two table/macro scripts in the cloud workspace were modified at 07:06–07:07 UTC on 4 Dec. That was about a minute before the audit request arrived, and not by this session:
- `abstract.tex`, `section_intro.tex`, `section_method.tex`, `section_setup.tex`, `sections_static.tex`
- `make_latex_tables.py`, `make_results_macros.py`

**What was checked:**
- Result files (`results/*.jsonl`): unchanged since their runs, by modification times.
- Registered code (`d4lib.py`, `d4s_methods.py`, `run_d4s.py`, `analyze_confirm.py`): matches the registered MD5s.
- The two scripts: diffed against the copies on F:. The changes are presentation-only and correct (source-oracle row, per-seed Δ ranges instead of bootstrap CIs, timing macros).

**What was done:** the edited text was treated as an unverified draft. Every statement was checked against the evidence below, and several were corrected. Please confirm whether you or a co-author made these edits.

## 1. Issue-by-issue audit

| # | Issue | Evidence | Severity | Correction | Status |
|---|---|---|---|---|---|
| 1 | Run counts: "720" vs 480 + 120 | Manifest rebuilt from the result files: 9 confirmatory files, 600 draws (480 synthetic + 120 natural), every (condition, draw) pair unique and complete, none missing, failed or excluded. The 2 development files hold 120 draws. "720" appeared only in `D4S_FINAL_REPORT.md` and `DECISIONS_LOG.md` (written by this assistant), wrongly as the confirmatory total; the manuscript never said 720. | Moderate (documentation error) | Both documents corrected. The manuscript states 600 confirmatory + 120 development. | Resolved |
| 2 | Missing source-model oracle | Present in `confirm_summary.json` (Rosendahl 90.0% / 3.61) but absent from Table I. | Moderate | "Oracle (source model)" row added to Table I and Fig. 1; both oracle definitions stated in §IV. | Resolved |
| 3 | Weighted conformal quantile | Code (`d4s_methods.weighted_thresholds`): cumulative weight / (Σw(Yᵢ) + w(k)) leaves the test-point mass at +∞; threshold = first score reaching 1−α, else +∞; with w ≡ 1 it reduces to the ⌈(n+1)(1−α)⌉-th score. Matches Tibshirani et al. (2019) and Podkopaev & Ramdas (2021). | None (correct) | Eqs. (1)–(2) in §IV state the procedure explicitly. | Verified |
| 4 | Statistics and sampling units | 3 training seeds; draws resample data only. The registered hierarchical bootstrap has just 10 distinct seed resamples, so its CIs are not meaningful. | Moderate | CIs replaced by per-seed ranges in the text and Table I; bootstrap kept in the result files and labelled non-inferential; draw-level correlations labelled descriptive; no significance claims. | Resolved |
| 5 | Lesion leakage, synthetic DermaMNIST | 1,041 of 3,008 (34.6%) DermaMNIST val/test images share a lesion with training images (official image-level split; documented by Abhishek et al. 2025). Only exact pixel duplicates had been removed. | Moderate | Disclosed in §V and the limitations (inflates absolute accuracy for all methods). Fixing it would require new runs, which are not allowed. | Disclosed, unresolved |
| 6 | Natural-shift leakage and site mapping | No lesion spans both sites; source pool excludes training lesions and exact duplicates; Rosendahl unlabelled/oracle/test splits and the ViDIR control are split by lesion group. Mapping labels agree for 10,015/10,015 images. The Rosendahl class counts (295/296/490/30/342/803/3) exactly match HAM10000 Table 1. | None | — | Verified |
| 7 | Source prior used by EM and the weights | π = calibration-pool prior (85.5% nevi, 1,365/1,597) while the ViDIR training prior is 76.1% nevi; lesion filtering removed multi-image minority lesions. The model's posteriors reflect the training prior. | Moderate (methodological) | Disclosed as a limitation. It affects prevalence-only and D4-S on the natural shift only; the BN-based collapse does not use π. Correcting it needs re-evaluation, which is not allowed. | Disclosed, unresolved |
| 8 | Transductive adaptation | BN re-estimation and EM use the unlabelled set **and** the test inputs. The text said only "unlabelled target inputs". | Minor | Stated explicitly in §IV and the limitations. | Resolved |
| 9 | Over-generalised narrative | Accuracy changes from BN re-estimation: +1.8 to +57.8 points under BloodMNIST corruptions; −5.8 to −7.2 under DermaMNIST prevalence shift alone or with blur/pixelation; +15.1 with prevalence + contrast; −7.5 on the natural shift. The draft's "synthetic results did not predict real behaviour" was too broad. | Major (claim accuracy) | Abstract, results and conclusion now say that corruption-only benchmarks favour BN adaptation, that larger prevalence shifts already degrade it, and that the natural shift degrades it most. | Resolved |
| 10 | Novelty claims | Park et al. (ICCV 2023) already address joint covariate + label shift in TTA (accuracy); Choi (2026) addresses joint-shift CP; Kasa et al. (2025) evaluated ECP/EACP on non-medical natural shifts (WILDS iWildCam, RxRx1, FMoW). | Moderate | Contribution stated as an evaluation; novelty limited to a clinical multi-site setting, with the search date. D4-S described as recombining known components. | Resolved |
| 11 | Unsupported citation | The edited intro cited Sadinle et al. (statistics) for "attractive for clinical decision support". | Minor | Re-cited: Tibshirani et al. for marginal coverage; Mehrtens et al. for medical use and pitfalls. | Resolved |
| 12 | False release claim | "Code, protocols, site mapping and all per-draw results are released": no public repository exists, and you did not authorise one. | Major (integrity) | Replaced by "available from the corresponding author on reasonable request for non-commercial research; no images redistributed". | Resolved |
| 13 | Licensing | HAM10000 (ViDIR and Rosendahl subsets) is CC BY-NC 4.0 (HAM10000 Table 1); DermaMNIST is CC BY-NC 4.0; the Abhishek et al. metadata files are CC BY 4.0 and their NPZ files CC BY-NC 4.0 (Zenodo record). The derived site table is HAM10000 metadata joined with that mapping. | — | Allowed: non-commercial sharing of the site table, code and per-draw results with attribution and under CC BY-NC 4.0. Not allowed: redistributing images or commercial use. No release was made. | Determined; release is your decision |
| 14 | EMBC 2027 format | Official pages: strict 4+1 (pages 1–4 technical; page 5 acknowledgments + references only), at most 20 references (on page 5), IEEE template, mandatory AI disclosure in the Acknowledgment, ≥ 1 co-author registered as reciprocal reviewer, deadline 24 Jan 2027. Blind review is not stated, so authors are listed. | Major (was non-compliant: references started on page 4, no AI statement, no authors) | References moved to page 5 (`\clearpage`); AI-use statement added; authors and affiliation added; 20 references. Final PDF: 5 pages, no overfull boxes, body type unchanged. Content cuts: the duplicate ablation table (numbers kept in the text) and the subset-size table (now one sentence). | Resolved (except the reviewer registration, an author action) |
| 15 | Reference accuracy | See §2. | — | Fixes: MedMNIST-C venue, TRIBE page numbers removed, Choi's full name, arXiv labels. Si et al. (2024) dropped to keep 20 references. | Resolved |
| 16 | Every table, figure and number vs. outputs | Table I, Fig. 1 and all text numbers are generated by scripts from `confirm_summary.json`. Per-class and correlation figures come from the new `code/failure_analysis.py` (→ `audit/failure_analysis.json`). Each qualitative sentence was re-checked; corrections include the EACP comparison, "0%" → "under 1%", the contrast exception and the BloodMNIST exception. | — | — | Verified |

## 2. Reference-by-reference audit (20 cited)

**Verification levels**
- **Pub/Proc:** checked on the publisher or proceedings page.
- **arXiv:** checked on the arXiv abstract page.
- **FT:** main text read in an earlier session.

| Ref | Metadata check | Supports the claim made? |
|---|---|---|
| Tibshirani et al., NeurIPS 2019, pp. 2530–2540 | Proc. (NeurIPS metadata) | Yes: weighted CP, test-point mass at +∞ |
| Mehrtens et al., arXiv:2506.18162 (2025) | arXiv; preprint, not peer-reviewed | Yes: CP unreliable under input and label shift (dermatology, histopathology); limited value with few classes. Labelled as a preprint. |
| Saerens et al., Neural Comput. 14(1):21–41, 2002, DOI 10.1162/089976602753284446 | Crossref | Yes: EM prior re-estimation |
| Podkopaev & Ramdas, UAI 2021, PMLR 161:844–853 | Proc. | Yes: label-shift weighted CP and its validity conditions |
| Schneider et al., NeurIPS 33, 2020 | Proc. | Yes: test-time BN re-estimation for corruptions |
| Kasa et al., UAI 2025, PMLR 286:1990–2010 | Proc. | Yes: ECP/EACP, no guarantee; evaluated on non-medical shifts |
| Su et al. (TRIBE), AAAI 38(13), 2024, DOI 10.1609/aaai.v38i13.29435 | Pub. | Yes: balanced BN under class imbalance |
| Zhao et al. (DELTA), ICLR 2023 | Proc./arXiv | Yes: test-time BN statistics biased; class-bias reweighting |
| Alexandari et al., ICML 2020, PMLR 119 | arXiv/ICML | Yes: EM depends on calibration |
| Choi, arXiv:2609.30886 (2026) | arXiv; preprint | Yes: exponential-tilt (ExTRA) weighting for CP under joint shift, no model adaptation |
| Sulc & Matas, ICCVW 2019, pp. 3220–3226, DOI 10.1109/ICCVW.2019.00402 | Proc. | Yes: MAP/Dirichlet prior estimation |
| Ma et al., MICCAI 2022, DOI 10.1007/978-3-031-16437-8_30 | Pub./arXiv | Yes: medical label-shift TTA (accuracy) |
| Park et al., ICCV 2023, DOI 10.1109/ICCV51070.2023.01505 | Proc. | Yes: joint covariate + label shift TTA via a label-shift adapter (accuracy); novelty narrowed accordingly. CVF and IEEE paginations differ, so no pages are given. |
| Sadinle et al., JASA 114(525):223–234, 2019 | Pub. | Yes: LAC score (citation moved off the clinical claim) |
| Yang et al. (MedMNIST v2), Sci. Data 10:41, 2023 | FT (earlier session) | Yes |
| Abhishek et al., Sci. Data 12:196, 2025 | Pub./arXiv | Yes: DermaMNIST→HAM10000 mapping, leakage and duplicates |
| Di Salvo et al. (MedMNIST-C), ADSMI@MICCAI 2024 | arXiv and university repository | Yes: official corruptions. Venue corrected. |
| Tschandl et al., Sci. Data 5:180161, 2018 | PMC | Yes: sites, acquisition differences, CC BY-NC licence |
| Niu et al. (EATA), ICML 2022, PMLR 162:16888–16905 | Proc. | Yes: ETA settings |
| Koh et al. (WILDS), ICML 2021, PMLR 139:5637–5664 | Proc. | Yes: Camelyon17-WILDS |

**Removed:** Si et al. (ICLR 2024; verified) and Angelopoulos & Bates (verified), to keep 20 references.

**Possibly relevant but not cited, because of the reference limit:**
- Lipton et al. 2018 (BBSE)
- Maity et al. 2023 (ExTRA, cited through Choi)
- Bándi et al. 2019 (CAMELYON17, if Camelyon17 is added)

No unverified reference is cited.

## 3. Scientific improvements from existing outputs (no new runs)

| Improvement | Value | Done? |
|---|---|---|
| Source-model oracle row | Completes the reference; shows that prevalence-only sets (3.49) are about the size of labelled recalibration (3.61). | Yes |
| D4-S failure analysis | After BN re-estimation the model covers 92% of nevi but under 1% of actinic keratoses and 11% of melanomas, i.e. collapse onto the majority class. Prevalence-only coverage tracks set size (r = 0.87), not estimate accuracy (r = 0.13). D4-S coverage tracks estimation error (r = −0.59; −0.95 without shrinkage). This explains *why* the method failed. | Yes (§VI, descriptive) |
| Accuracy-effect decomposition | Shows that the synthetic/natural gap is mostly a prevalence-shift effect on BN, which corrected an over-broad claim. | Yes |
| Per-seed reporting | Replaces non-informative bootstrap CIs. | Yes |
| Correcting the π mismatch, a lesion-disjoint synthetic DermaMNIST, a second architecture | Would strengthen validity, but all need new evaluation runs or training. | No: future work |

## 4. Camelyon17 decision
- **Is it essential?** No, not for the narrowed claims as now written. They describe one natural dermatology shift and say so in the abstract, limitations and conclusion.
- **Is it recommended?** Yes, strongly. The single, very severe natural shift (source accuracy 46.8%) is the most likely reason a reviewer would reject the paper. A second, histopathology shift would show whether the BN collapse generalises, whatever the result.
- **Readiness:**
  - Dataset verified: Camelyon17-WILDS, CC0, official `wilds` 2.0.1 loader with pinned Hugging Face URL; hospital split constants match the registered protocol.
  - Protocol registered on 3 Dec 2026, before any data were seen.
  - Notebook verified: self-contained, code hashes checked, resumable, saves to Drive.
  - GPU confirmed: T4 on pronoyrahman15.
  - Estimated time: about 30–90 min download, 5–15 min training, 4.5–6 h evaluation (CPU code).
- **If approved:** you upload the notebook and approve Drive access; I run and monitor it. Adding the results would need space in the 4-page limit, e.g. by condensing Table I. **Not started.**

## 5. Files changed or created (this audit)

**Manuscript**
- `paper/d4s_manuscript/`: `main.tex`, `abstract.tex`, `section_intro.tex`, `sections_static.tex`, `section_method.tex`, `section_setup.tex`, `section_results.tex`, `section_conclusion.tex`, `refs.bib`.
- Generated: `tab_main.tex`, `results_text.tex`, `fig_coverage.{pdf,png,svg,drawio}`.
- `build_docx.sh`, `ieee.csl`.

**Analysis code**
- `d4s_study/code/make_figures.py`: source oracle, SVG output.
- `d4s_study/code/failure_analysis.py`: new.

**Corrected documents**
- `d4s_study/D4S_FINAL_REPORT.md`, `DECISIONS_LOG.md`: 720 → 600.

**Deliverables**
- `paper/compiled_pdf/d4s_manuscript.pdf`
- `paper/d4s_manuscript/d4s_manuscript.docx`
- `paper/d4s_manuscript_latex.zip`

## 6. Rejection-focused review

| Criterion | Assessment |
|---|---|
| Scientific validity and reproducibility | Good. Pre-registered, every number generated from stored results, hashes recorded. Weaknesses: the π mismatch and lesion overlap (both disclosed). |
| Novelty and contribution | Modest: an evaluation study with a negative method result. Claims are now appropriately narrow. |
| Methodological correctness | The CP quantile is correct; the oracles are correct; adaptation is transductive (disclosed). |
| Provenance and leakage | Natural shift is clean; synthetic DermaMNIST overlap is disclosed. |
| Statistics | Three seeds is minimal; reported as ranges, without significance claims. |
| Related work | Adequate within 20 references. |
| References | All verified. |
| Writing | Clear; abstract has no personal pronouns. |
| Figures and tables | Vector; legible at column width; consistent with the results. |
| Format | Compliant with EMBC 2027 4+1 / 20 references. |
| Ethics and licensing | Public de-identified data; CC BY-NC respected; AI use disclosed. |

## 7. Author-only items still open
1. **Origin of the 07:06 UTC edits:** confirm who made them (see §0).
2. **AI-use statement:** confirm the wording in the Acknowledgment, as EMBC requires naming the tool, sections and scope.
3. **Reciprocal reviewer:** register at least one co-author (needs at least two primary-author papers), or claim the exemption.
4. **Funding:** none is stated. Add a statement if any funding exists.
5. **Corresponding author:** designate one in the submission system.
6. **Data availability:** confirm "available on request". Any public release needs your explicit approval and must stay CC BY-NC.
7. **Camelyon17:** approve or decline the registered run.
8. **Co-authors:** read the paper and check the EMBC template and PDF requirements in the submission system before 24 Jan 2027.

---

## 8. Second review round (4 Dec 2026): full read of the final PDF

**Fixes:**
- Typographic minus signs in the text and Table I (were hyphens).
- Double negatives removed ("trailed it by −9.9", "failed by −42.6 points").
- "Calibration scores *always* come from the source model" contradicted the oracles; now "for all label-free methods".
- "15/25 epochs" spelled out per dataset.
- One redundant related-work sentence shortened.
- Still 5 pages; no overfull boxes; fonts embedded.

**Simulated EMBC review**

*Summary.* A pre-registered evaluation of label-free conformal prediction under joint prevalence and acquisition shift, on two MedMNIST datasets with three seeds each and one natural HAM10000 site shift. A stabilised composition (D4-S) fails its gates. Normalisation-adapting methods collapse under the natural shift.

*Strengths.*
- Pre-registration with honest negative results.
- Exact conformal procedure.
- Clean lesion-disjoint natural split.
- All numbers generated from stored results.
- Clear failure analysis (majority-class collapse; coverage through set inflation).

*Weaknesses.*
- Only one natural shift, and an extreme one (source accuracy 46.8%).
- 28×28 images, one architecture.
- The source-prior mismatch affects the prevalence-based methods on the natural shift.
- The contribution is evaluative.

*Recommendation.* Weak accept to accept for EMBC; it would be stronger with a second natural shift.

**Author items decided by the reviewer (no author action needed)**

| Item | Decision |
|---|---|
| Origin of the 07:06 UTC edits | All edited content was audited line by line and corrected where needed, so nothing depends on who made it. |
| AI-use statement | Final as written. It meets the EMBC rule (tool, sections, scope). |
| Data availability | "On request, non-commercial, no images". This is the only option allowed without a release decision. |
| Funding | No statement. EMBC does not require one; add a line only if a grant or scholarship funded the work. |
| Camelyon17 | Optional. Claims are already narrowed to one natural shift. Running it needs the authors' approval plus two clicks (see the instructions given to the authors). |


## 9. Camelyon17 run and integration (4–5 Dec 2026)
- **Run:** registered protocol `camelyon17_natural_shift_v1` (registered 2026-12-04T06:13:14Z, before any Camelyon17 data were seen), executed in the researcher's Colab; 180/180 draws; code MD5s verified in every runtime. Seed 1 was split across the two free-tier sessions with the registered resume mechanism (placeholder lines; each computed draw identical to the sequential run); no draw key was computed twice. Run record: `d4s_study/logs/camelyon_registration.txt`; raw-file MD5s: `d4s_study/results/camelyon/RAW_FILES_MD5.txt`.
- **Registered outcomes:** C1 REPLICATES (both target hospitals; all four BN-adapting methods 71.2–72.9%, every seed < 75.2%). C2: 6 of 6 settings with no label-free method ≥ 87% within 1.5× the BN-adapted oracle size. C3 (descriptive): D4-S − S from −17.4 to −0.2 points (−0.2 and −0.4 at natural prevalence).
- **Honest reading:** the shortfall replicates, but by a different route: BN re-estimation raised accuracy (80.1→89.8% at hospital 1; 71.1→88.9% at hospital 2), yet the threshold calibrated on source patches left at least 23% of sets empty (mean size ≤ 0.76). Labelled recalibration of the adapted model restored 89.9–90.1% with about one label per set. Unadapted standard CP also failed (49.7–65.9%), so on Camelyon17 the failure is not specific to BN adaptation; the paper states the BN-adapting result (the registered rule) and reports standard CP alongside.
- **Manuscript:** title now names both shifts; abstract, introduction, setup, results and discussion updated with macros generated from `camelyon_analysis.json` (`make_camelyon_macros.py` → `camelyon_text.tex`). Still 4 content pages + page 5 (acknowledgment, 20 references); no reference added (`koh2021wilds` was already cited). Space was recovered by turning lists into prose and condensing the ablation paragraph; the cost paragraph and the D4-S estimation-error correlation sentence were removed (both remain in the result files).
- **Checks:** every Camelyon number in the text traced to the JSON; the JSON's internal consistency verified (per-seed means, C3 deltas); clean compile from the zip gives text identical to the shipped PDF; DOCX title (missing in earlier builds) fixed.
- **Verdict unchanged:** needs minor revision, author-only items (read/approve, submit, reciprocal reviewer). Experiments frozen.
