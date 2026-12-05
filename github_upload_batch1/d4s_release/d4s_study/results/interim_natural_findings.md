# Interim finding: natural site shift (ViDIR Vienna → Rosendahl Queensland)

**Status:** confirmatory natural study complete (3 ViDIR-trained ResNet-18 seeds × 20 draws × 2 conditions); analysed with the registered `code/analyze_confirm.py` (MD5 c3e5fc929d931e9b1222503e609ae170). The synthetic confirmatory study is still running, so the overall gate decision is pending. Written 2026-12-03, session 4.

All numbers below are measured. Mean over 3 training seeds (seed SD in brackets); α = 0.10, target coverage 90%.

## Results

### Rosendahl target (natural acquisition + prevalence shift)
Natural prevalence shift: nevi 85% in the source pool → 36% in the target; akiec 0.2% → 13%; bcc 1.5% → 13%.

| Method | Coverage % | Set size | Accuracy % | Worst class (n ≥ 30) |
|---|---|---|---|---|
| M1 standard CP | 45.3 (0.9) | 0.93 | 46.8 | 6% |
| M2 prevalence-only (EM, source model) | **89.2 (1.5)** | 3.49 | 46.8 | 51% |
| M3 BN-only | 39.0 (0.6) | 0.97 | 39.3 | 0% |
| M4 class-balanced BN | 36.9 (0.8) | 1.00 | 36.7 | 0% |
| M5a ECP | 49.0 (1.8) | 1.05 | 46.8 | 8% |
| M5b EACP | 39.2 (0.6) | 0.98 | 39.5 | 0% |
| M6 oracle (source model, target labels) | 90.0 (0.6) | 3.61 | 46.8 | 56% |
| M9 oracle (adapted model, target labels) | 90.2 (0.6) | 4.87 | 39.3 | 55% |
| **D4S** | 46.6 (0.3) | 1.26 | 39.8 | 4% |
| ablation: no shrinkage | 52.3 (2.2) | 1.64 | 38.8 | 16% |
| ablation: no class-balanced BN | 44.5 (0.5) | 1.18 | 39.3 | 2% |

The gate and union variants are identical to D4S here.

### ViDIR held-out control (no site shift)
- All methods fall between 86.7% and 90.2%, with sets of about 1.0–1.1.
- D4S: 88.5% (0.2).
- Minority-class coverage is low for every method even without a shift (33–56%), because marginal coverage is dominated by nevi.

## Registered gates
- **N1 (natural improvement): FAIL.**
  - D4S − S = −42.6 pts, per seed −41.6 / −42.2 / −44.0; 95% CI [−44.1, −41.2].
  - S = M2 prevalence-only.
- **N2 (natural no-shift control): PASS.** D4S 88.5% ≥ min(87%, M3 − 1 pt).

## Interpretation (descriptive, not yet the Stage-8 decision)
1. **Severity.** Under this genuine multi-site shift, every label-free method that uses test-time normalisation collapses to 37–47% coverage. This includes Kasa et al.'s EACP and D4S.
2. **BN adaptation hurts.** Test-time BN re-estimation lowers accuracy from 46.8% to about 39%. This is the opposite of its effect under the synthetic corruptions in development.
3. **Only plain prevalence reweighting reaches nominal coverage**, and only with sets of about 3.5 of 7 labels. That is about the size the labelled source-model oracle needs (3.61), so the sets are near-uninformative.
4. **M2's coverage does not come from an accurate prevalence estimate.** Its prior L1 error is 0.88; its EM weights inflate the sets.
5. **D4S's shrinkage, chosen in development on moderate synthetic prevalence shifts, prevents the estimate from moving far enough** (prior error 0.85). Removing the shrinkage helps only a little (52%).
6. **The D4-S method claim is not supported on the natural shift.** By the master prompt's rejection criteria, this alone rules out a hospital-generalisation claim for D4-S.
