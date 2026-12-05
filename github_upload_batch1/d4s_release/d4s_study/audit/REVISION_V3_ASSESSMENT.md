# D4-S manuscript, revision v3: methodological audit and rejection-focused assessment

Date: 5 December 2026. Manuscript: `paper/d4s_manuscript_v3/` (PDF `paper/compiled_pdf/d4s_manuscript_v3.pdf`, 5 pages, 4 of text + 1 of references, 20 references).
The previous version (`paper/d4s_manuscript/`) and every registered result, protocol and log are unchanged. No model was trained, no inference was run, nothing was downloaded, nothing was submitted or released.

All new numbers come from stored per-draw results and are produced by two scripts:
`d4s_study/code/make_secondary_tables.py` (Table II, `secondary_text.tex`, the CSVs below) and
`d4s_study/code/make_fig_coverage_domains.py` (Fig. 1; re-run 5 Dec 2026, r = 0.978 over n = 15, same output as the manuscript figure).
New files in `d4s_study/audit/`: `secondary_long_table.csv`, `secondary_decomposition.csv`, `nonempty_coverage_bounds.csv`, `near_duplicate_pairs_cross_role.csv`, `dermamnist_nn_dist.npy`.
Everything they produce is labelled "secondary" in the manuscript and kept separate from the registered outcomes (G1–G3, N1–N2, C1–C3).

---

## 1. Audit findings

### A. Calibration/test scoring mismatch (the most serious issue)

- **What the code does.** Every label-free method calibrates its LAC threshold on source-model scores of labelled source calibration images. BN-adapting methods then apply that threshold to the posteriors of the adapted model (`d4lib.split_threshold_lac`, `d4s_methods.weighted_thresholds`, `run_d4s.py`).
- **Does it have a conformal interpretation?** No. Split-CP validity needs calibration and test scores from the same score function under exchangeability. Here the score function changes between calibration and test, and the adapted model is fitted on the test batch, so it is transductive. The result is a threshold-transfer heuristic with no coverage guarantee, even with no shift at all.
- **The consistent-score alternative.** Run the adapted network (BN statistics from the target batch) on the source calibration images and calibrate on those scores. Two points:
  - It is mathematically closer to valid but still not exchangeable. The BN statistics come from target data while the calibration images are source images, so calibration and test scores are still not exchangeable under covariate shift.
  - Under pure label shift with a fixed adapted network it would restore the Podkopaev–Ramdas setting for prevalence weighting.
- **Can it be evaluated from stored outputs?** No. That needs adapted-model posteriors on the calibration images, and only per-draw summary metrics were stored (for D4-S and Camelyon17). The only cached posterior arrays (`experiments/evaluation_results/pilot_v2r/*_probs.npz`) are source-model pilot outputs.
- **What the manuscript now does** (Method, "What this procedure is"; Limitations):
  - states the mismatch;
  - calls the procedure a heuristic;
  - claims no guarantee;
  - says that the consistent-score variant was not evaluated.
- **How the mismatch is quantified.** As the threshold-transfer gap: oracle (labelled target recalibration, same posteriors) minus label-free coverage, 17.2–53.7 points across natural-shift settings.

### B. Prior mismatch

- **Training vs calibration-pool prior.** DermaMNIST nevi make up 76.1% of the training prior and 85.5% of the calibration pool; melanoma is 9.9% vs 4.8%. The calibration pool is the Vienna (ViDIR) site subset, so it does not represent the training population.
- **Which prior belongs where:**
  - Saerens EM should start from the prior implicit in the posteriors, which is the training prior.
  - q/π weights for weighted CP need the prior of the calibration sample, π = the calibration-pool prior.
  - The code uses the calibration prior in both places. The weights are therefore correct, and EM is mis-specified under the dermatology shift.
- **What the manuscript says.** It reports both priors and says EM was mis-specified. Its effect on coverage cannot be measured without re-running EM with the training prior, which needs the stored posteriors (not kept).
- **Where the prior is correct.** In BloodMNIST and Camelyon17 the calibration split was drawn from the training distribution, so the two priors agree up to sampling error.

### C. Weighted conformal implementation (rechecked in code)

- **Weighted quantile.** `cdf = cumsum(w(Y_i)) / (Σ w(Y_i) + w(k))` takes the first index with cdf ≥ 1 − α, else the threshold is +∞. The test point therefore carries mass w(k) at +∞, as in Podkopaev & Ramdas (2021). Correct.
- **Weights.** Class weights are q̂/π, with q̂ floored at 1e-6. That floor fixes the infinite-weight bug found on 3 Dec 2026 and is already documented. The D4-S MAP-EM prior is Dirichlet with κ = m.
- **Empty sets.** These are kept and count as misses. This is a convention, not an error. Its effect is now reported (Section 1E).
- **Equations vs code.** Both are now written as aligned two-line equations and match the code.

### D. Other weaknesses found

1. **ECP is identical to standard CP when K = 2**, because binary entropy ≤ ln 2 < 1. Table II merges the two rows and says why. This also settles the 6-versus-7-rows question.
2. **The empty-set bound holds only for single-threshold methods.** An earlier draft of the figure applied it to prevalence-only and D4-S as well, which use a separate threshold per label. That was wrong. It is now restricted, and the CSV marks it with a `bound_valid` column.
3. **The unit of replication.** It is the training seed (3 per dataset). The draws measure split variability only. The paper says this, and Fig. 1 shows the individual seeds.
4. **Unused macro.** `\SecCamEmptyLB` (= 22, the per-draw minimum) is defined but not used. The text uses the registered `\CamNatEmptyMin` (= 23, from mean set size), so the paper does not contradict itself.

### E. Camelyon17 decomposition (secondary, from stored per-draw results)

| Natural prevalence | Hospital 1 | Hospital 2 |
|---|---|---|
| Standard CP coverage | 65.9 | 49.7 |
| BN-only coverage | 72.7 | 72.9 |
| Oracle (source) / (adapted) | 90.3 / 89.9 | 90.3 / 90.1 |
| Accuracy source → BN | 80.1 → 89.8 | 71.1 → 88.9 |
| BN-only mean set size (of 2) | 0.76 | 0.76 |

- **Standard CP fails** because a source threshold does not transfer. The oracle with the same source posteriors reaches about 90%.
- **The BN effect** is +6.8 and +23.2 points at natural prevalence and negative at tumour prevalence 0.2. Across all 15 shifted settings it follows the accuracy change, r = 0.98.
- **Threshold transfer after BN still fails.** The oracle with the adapted posteriors reaches about 90%.
- **Empty sets.** At least 23% of BN-adapted sets are empty. Returning the top label instead would give coverage of at least 87.8–89.8% at natural prevalence. Camelyon17's "failure" at natural prevalence therefore depends on the LAC empty-set convention. At prevalence 0.2 the bound is only 70.1%, so the failure there does not depend on it.

### F. Model quality

- **Without shift, coverage is about 90% whatever the accuracy.** DermaMNIST gives 91.0% at 77.6% accuracy and BloodMNIST 89.8% at 96.9%. Low accuracy alone does not cause the shortfall.
- **Under shift, single-threshold coverage stays at or below accuracy.** The dermatology source model reaches 46.8% accuracy on the target site, so no label-free threshold could reach 90% there. Even returning the top label for empty sets gives at most 54.9%. The dermatology result therefore says as much about the weak model as about the methods, and the paper now says so.

### G. HAM10000 duplicate audit (partial, unresolved)

- **Exact duplicates.** None crossed sites or partitions.
- **Near-identical pairs at 28×28 with different lesion IDs:** 5 in total. Four of them cross roles:
  - target–training: ISIC_0031107/ISIC_0031080 and ISIC_0031583/ISIC_0028045;
  - calibration–training: ISIC_0027515/ISIC_0026464 and ISIC_0026116/ISIC_0030433.
- **Why it is unresolved.** These cannot be confirmed or ruled out at 28×28. Doing so needs the full-resolution HAM10000 images or Abhishek et al.'s duplicate list (not downloaded, per the restrictions). The paper reports the pairs and calls the check incomplete.
- **Lesion overlap.** 35% of synthetic DermaMNIST evaluation images share a lesion ID with training images. This is reported. It does not affect the site-shift split, where no lesion ID occurs at both sites.

### H. Novelty

- **How the paper is positioned.** As an evaluation paper with three contributions:
  1. a pre-registered comparison under joint shift on two natural site shifts;
  2. a decomposition of the coverage loss into threshold transfer vs adaptation;
  3. a negative result for D4-S, which failed its gates, with a best synthetic gain of +1.8 points.
- **What is claimed, and with what qualifier.**
  - No new method is claimed.
  - No guarantee is claimed.
  - "We found no evaluation…" is worded as the result of a search, not as a claim of being first.
- **Literature cited:**
  - Choi (2026, exponential tilt), in Related Work;
  - BBSE (Lipton 2018) and APS (Romano 2020), with their full venues checked.

### I. Internal consistency (checked against stored records)

- **Draw totals.** 600 confirmatory + 120 development + 180 Camelyon17 = 900. Matches the protocol.
- **Gates.** G1 passed (4 of 6). G2, G3, N1 and N2 failed. C1–C3 are as registered. Their values match `results_text.tex` / `camelyon_text.tex`, and those macros come from the analysis scripts.
- **Registration evidence.** Camelyon17 was registered before its data were seen. The paper says so in Table II's caption and in the abstract. The protocol and MD5 records are unchanged.
- **Manuscript.** Every number in v3 is a macro produced by a script, except the prior percentages and the dermatology accuracy, which were taken from the earlier audit records.
- **Clean build.** The v3 LaTeX zip builds to text identical to the delivered PDF. No references are undefined and no lines are overfull.

---

## 2. Answers to the nine questions

1. **Is the scoring methodology defensible?**
   Only as a heuristic, described as such. It is not a conformal procedure: the scores used for calibration and test differ. A reviewer will rightly ask why the consistent-score variant was not run. The paper now admits this openly but does not answer it with data.
2. **Does the calibration/test procedure support the stated interpretation?**
   Yes, for the narrowed interpretation: source-calibrated thresholds do not transfer, and adaptation moves coverage only through accuracy. The oracle comparison with fixed posteriors supports this directly. It does not support "label-free CP cannot work under joint shift", and the paper no longer says that.
3. **Are the prior estimates correctly defined?**
   The weights are correct. EM used the wrong prior (the calibration prior instead of the training prior) under the dermatology shift. The paper discloses this. Its quantitative effect is unknown.
4. **Are the conclusions robust to weak source-model performance?**
   Partly. The threshold-transfer gap appears in the strong models too: BloodMNIST, and Camelyon17, where the adapted model reaches 89.8% accuracy. The dermatology coverage numbers, however, are capped by a 46.8%-accurate model and should not be read as method failures alone. The paper now says this.
5. **Does Camelyon17 genuinely strengthen the central contribution?**
   Yes for threshold transfer and for "adaptation tracks accuracy": it is registered, independent, and replicates both. It is weaker as evidence of label-free failure at natural prevalence, because returning the top label for empty sets would give at least 87.8–89.8%. The paper reports this dependence.
6. **Are the missing baselines a serious weakness?**
   - **Consistent-score calibration:** yes, serious. It is the obvious fix for the paper's own heuristic.
   - **Non-empty set rule:** moderate. Its effect is already bounded.
   - **APS/RAPS and BBSE:** moderate. Reviewers expect them, and BBSE is the standard label-shift estimator.
   - **Exponential tilt [10]:** minor at EMBC scale.
   None was evaluated, and no results are invented.
7. **Is the novelty sufficient for its chosen positioning?**
   For a 4-page EMBC evaluation paper, probably yes, given pre-registration, two natural site shifts and an honest negative result. It would not be sufficient as a methods paper, and the paper no longer presents itself as one.
8. **Are all numerical claims supported by existing evidence?**
   Yes. Every number in v3 traces to stored per-draw results through scripts. Secondary analyses are labelled. One unused macro (22 vs 23) has been noted and does not appear in the text.
9. **What unresolved issues could still cause rejection?**
   - (a) The scoring mismatch, with no consistent-score result.
   - (b) The Camelyon17 natural-prevalence conclusion depends on the empty-set convention.
   - (c) Small images, one architecture, 3 seeds.
   - (d) A weak dermatology model.
   - (e) No BBSE or APS.
   - (f) An incomplete duplicate check.
   - (g) "Recalibrate with labels" may read as an obvious conclusion.

---

## 3. Summary lists

**Resolved methodological issues**
- The weighted-quantile, +∞ mass and weight implementation was verified correct.
- The empty-set bound is restricted to single-threshold methods.
- ECP = standard CP when K = 2 is explained, and the table rows are merged.
- Draw totals, gates and registration evidence are consistent.
- References were checked: 20 cited, venues and pages verified.

**Unresolved methodological issues**
- Scoring mismatch: the consistent-score variant was not evaluated.
- EM prior mis-specification under the dermatology shift: effect not measured.
- Empty-set convention: bounded, not measured exactly.
- Near-duplicate pairs: unresolved at 28×28.

**Improvements supported by evidence (v3)**
- New Table II for Camelyon17: 6 settings, coverage/size, two oracles, source and BN accuracy.
- New Fig. 1: per-seed coverage across 5 shift settings, plus BN-effect vs accuracy, r = 0.98.
- Threshold-transfer decomposition (17.2–53.7 points).
- Empty-set bounds.
- Model-quality analysis.
- Partial duplicate audit.
- Rewritten abstract, introduction, method ("What this procedure is"), discussion and limitations.

**Limitations requiring new experiments** (CPU-only inference on existing checkpoints; each needs explicit approval). Minimum plan:
1. **Consistent-score calibration.** For each seed and draw, run the BN-adapted network on the calibration images and recompute the thresholds. This needs the stored target batches (all of these runs are seeded, so the batches can be regenerated) and is about a 1× repeat of evaluation-only inference. It is the most important addition.
2. **Non-empty rule (return the top label when the set is empty).** Gives exact coverage and size for every method in place of the bound. Free once posteriors are re-generated in item 1.
3. **BBSE prevalence estimates** in place of EM for prevalence-only and D4-S. Uses the source confusion matrix from the calibration posteriors.
4. **EM with the training prior** for dermatology.
5. **APS/RAPS scores** under the same transfer protocol.
6. **Exponential tilt [10]**, if time allows.
7. **Full-resolution duplicate check**, which needs the HAM10000 images or Abhishek et al.'s list (a download, which needs approval).

Items 1–4 re-use the same posteriors and could run together in one evaluation-only pass per dataset. Camelyon17 would need the Colab checkpoints again.

**Claims narrowed or removed in v3**
- "Label-free CP fails under joint shift" became "source-calibrated thresholds did not transfer".
- G1's BloodMNIST failure is described as largely an empty-set effect.
- Camelyon17 natural-prevalence failure is described as dependent on the LAC convention.
- Prevalence reweighting is described as reaching nominal coverage only in dermatology, and only with oracle-size sets.
- "Only remedy" became "In these experiments, … was the only remedy…".
- Any coverage guarantee for adaptive methods is explicitly disclaimed.

---

## 4. Verdict

**Needs major revision.**

The manuscript is now honest and internally consistent, and every number in it is supported by the stored record. It could be submitted without misrepresenting anything. The verdict is still "major" because the central label-free procedure scores calibration and test with different functions, and the natural fix, consistent-score calibration, has not been tested. A careful reviewer can say that the paper evaluates a straw-man transfer rule. On Camelyon17, the headline shortfall at natural prevalence also largely disappears under a common empty-set rule.

Items 1–3 of the experiment plan (consistent-score calibration, exact non-empty rule, BBSE) are evaluation-only inference on existing checkpoints. They would address the two most likely grounds for rejection. If their results are reported whichever way they come out, the paper would plausibly move to "minor revision".
