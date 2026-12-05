# D4-S manuscript, revision v4: rejection-risk review, fixes and remaining issues

Date: 5 December 2026. Manuscript: `paper/d4s_manuscript_v4/` (PDF `paper/compiled_pdf/d4s_manuscript_v4.pdf`).
The v3 and earlier manuscripts, and every registered protocol, log and result file, are unchanged.
New files are listed at the end.

## 1. Venue rules checked (EMBC 2027 author guidelines, embc.embs.org/2027/author-guidelines/)

- **Page limit.** "4+1" pages. Pages 1–4 hold the technical content. Page 5 is strictly for acknowledgments and references; technical content there leads to desk rejection.
  - v4: 5 pages. Page 5 holds references only, so the half-empty page 5 is correct and must stay as it is.
- **References.** At most 20.
  - v4: 20.
- **Template.** The official IEEE conference template, with margins and fonts unaltered.
  - v4: IEEEtran conference, unchanged.
- **Generative AI.** Use must be disclosed in the Acknowledgments, naming the tool, the sections affected and the scope of use. Undisclosed use leads to rejection.
  - v4: **not done; the authors must write this themselves (see §4).**

## 2. Reasons for rejection found in v3, and what v4 does about each

| # | Risk in v3 | v4 status | Evidence |
|---|---|---|---|
| 1 | No AI-use disclosure, which EMBC 2027 rejects | **Open: author action** | §4 |
| 2 | Scoring mismatch: source-calibrated thresholds applied to adapted posteriors, with the consistent-score variant untested ("straw man") | **Tested (secondary).** Consistent scores do not fix transfer. The adapted network misclassifies source calibration patches (55–62% accuracy vs 98%), so its thresholds are loose. Camelyon17 coverage is 88.8–100% with 1.33–1.99 of 2 labels (near-trivial sets); dermatology 55.4%; synthetic DermaMNIST 76.5–95.8% | Table II; Results (iv) |
| 3 | Camelyon17 conclusion depends on the empty-set (LAC) convention; only a bound was given | **Measured exactly.** BN-only with the non-empty rule gives 88.9–89.8% at natural prevalence (seeds 87.4–90.0%), at the oracle's set size. The registered Camelyon17 shortfall at natural prevalence is therefore largely an empty-set effect, and the paper now says so. Skewed prevalence 67.3–83.0%; dermatology 39.8% | Table II; Results (iii); Abstract |
| 4 | Missing standard baselines: BBSE, APS | **Added (secondary).** BBSE: dermatology 85.6%, Camelyon17 no gain. APS: dermatology 68.2%, Camelyon17 64.0–80.4% | Table II; Results (v) |
| 5 | EM started from the wrong prior (calibration prior instead of training prior) in dermatology | **Tested.** The training prior lowers prior error (L1 0.88→0.57) but not coverage (88.3% vs 89.2%) | Results (v) |
| 6 | Framing: "prevalence reweighting reached nominal only by enlarging sets" is unfair | **Corrected.** It nearly matched the source oracle with the same posteriors (89.2% / 3.49 labels vs 90.0% / 3.61) | Results; Discussion |
| 7 | Over-broad claim that label-free CP fails | **Narrowed.** The remedy that works depends on the shift type: label-shift weighting in dermatology, BN plus the non-empty rule on Camelyon17 at balanced prevalence. Each fails in the other setting, and no label-free method exceeds 68.2% in all seven natural-shift settings | Abstract; Results (vi); Discussion |
| 8 | Factual error: "APS never returns empty sets" (randomised APS can) | **Corrected** | Related Work |
| 9 | "Pre-registered" without a public registry | **Wording made exact.** "Registration was internal: protocols, gates and code were MD5-hashed in time-stamped logs before the runs, and every change was logged (available on request)." Limitations also states it | Setup; Limitations |
| 10 | Duplicate audit unresolved | **Resolved with the published full-resolution lists of Abhishek et al.** See the details below this table | Results (viii); `audit/abhishek_pairs_by_role.csv` |
| 11 | Post hoc analyses could be mistaken for registered ones | Every new analysis is labelled "secondary, not registered". Limitations says they were chosen after the registered results were known. Replay check: the replayed registered methods equal the registered per-draw coverage in **every** draw | Setup; Table II; `logs/secondary_analyses_v4.txt` |

Details for risk 10 (duplicate audit):

- None of the 18 confirmed duplicate pairs with different lesion IDs crosses sites.
- 7 put a duplicate of a training image into the 1,597-image calibration pool (0.4%).
- 9 cross DermaMNIST training and evaluation splits.
- Our 5 near-identical 28×28 pairs are not among their 1,000 most similar pairs.

### Replay verification (secondary inference reproduces the registered numbers)

- **Dermatology site shift and no-shift control.** 120 of 120 draws. Standard CP, prevalence-only, BN-only and both oracles have max |difference| 0.
- **Synthetic study.** 480 registered draws were regenerated. The evaluated subset is the joint-shift and no-shift conditions: 240 draws. Standard CP and BN-only have max |difference| 0.
- **Camelyon17.** 180 of 180 draws, re-run on a Colab T4 GPU. Standard CP and BN-only have max |difference| 0. The cell means of standard CP, prevalence-only, BN-only and both oracles equal the registered means.

## 3. Remaining weaknesses that could still lead to rejection

Most to least serious:

1. **AI disclosure missing (blocking, desk-reject risk).** Only the authors can write it.
2. **Scale and realism.**
   - 28×28 and 32×32 images, ResNet-18, three seeds.
   - The dermatology source model reaches only 46.8% accuracy on the target site.
   - Reviewers may doubt that the findings carry over to clinical-resolution models. Fixing this needs new training, which was not done.
3. **Novelty.** This is an evaluation with a negative registered result for D4-S. The secondary findings (shift-type dependence, the empty-set artefact, consistent scoring) strengthen it, but some reviewers will see the conclusion "recalibrate with labels" as expected.
4. **Internal registration.** It is stated honestly, but it is weaker than a public, time-stamped registry.
5. **Not evaluated.**
   - Exponential tilting (Choi 2026), which needs feature-level outputs and method details.
   - The secondary variants for D4-S, class-balanced BN and EACP.
6. **Consistent scores are still not exchangeable.** This is stated in the paper; no method with a guarantee under joint shift was tested.

## 4. What the authors must add before submission (not done by Claude)

- **Acknowledgment with the generative-AI disclosure** on page 5, required by EMBC 2027. It must name:
  - the tool: Claude (Anthropic);
  - which sections and tasks it was used for: in this project it was used for study design, experiment and analysis code, running the analyses, tables and figures, reference checking, and drafting and editing all sections;
  - the scope of use.
  Claude was blocked from writing this declaration on the authors' behalf, which is correct: it is the authors' own statement. Page 5 has room for it.
- **Optional, strengthens risk 9.** Deposit the registration hashes and logs in a public, time-stamped place (for example OSF or Zenodo) and cite it. This is a public release, so it is the authors' decision.
- **Administrative EMBC items:** the reciprocal-reviewer designation and the theme mapping in the submission portal.

## 5. Verdict

- **v3:** needs major revision.
- **v4:** needs minor revision.
  - **The blocking item is administrative.** The AI disclosure must be added by the authors.
  - **Scientifically**, the methodological gaps a reviewer would have raised are now addressed with evidence:
    - the consistent-score variant;
    - the exact empty-set rule;
    - BBSE, APS and EM with the training prior;
    - the full-resolution duplicate lists.
  - **The claims match that evidence.**
  - **What remains** are scope limitations, stated in the paper. They are reasons a reviewer may score the paper lower, not errors.

## 6. New files (v4)

- **Code.** In `d4s_study/code/`:
  - `run_secondary_infer.py`
  - `camelyon_secondary_infer.py`
  - `secondary_analysis.py`
  - `make_v4_tables.py`
  - `make_fig_coverage_domains_v4.py`
- **Per-draw posteriors and replay checks.** In `d4s_study/results/secondary/`:
  - `confirm_*_m*.npz` and `_check.json`
  - `camelyon/camelyon_secondary_seed*.npz` and `_check.json`
  - `secondary_methods_long.csv` and `secondary_methods_summary.csv`
- **Duplicate audit.** In `d4s_study/audit/`:
  - `abhishek_lists/` (published CSVs plus source commit)
  - `abhishek_pairs_by_role.csv`
- **Run record.** `d4s_study/logs/secondary_analyses_v4.txt`
- **Manuscript.** In `paper/`:
  - `d4s_manuscript_v4/` (sources, PDF, DOCX)
  - `d4s_manuscript_v4_latex.zip`
  - `compiled_pdf/d4s_manuscript_v4.pdf`
