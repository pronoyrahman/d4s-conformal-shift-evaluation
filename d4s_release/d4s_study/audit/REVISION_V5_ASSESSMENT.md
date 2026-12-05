# Revision v5 assessment (2026-12-05)

Manuscript: `paper/d4s_manuscript_v5/` (PDF `paper/compiled_pdf/d4s_manuscript_v5.pdf`, 5 pages, page 5 references only, 20 references).
Registered protocols, gates and registered numbers are unchanged. Everything new is labelled secondary and post hoc.

## Reviewer problems and what was done
| # | Problem | Status |
|---|---|---|
| 2 | Headline contradicted the secondary results | Fixed. Abstract, Results (ii)/(iv) and Conclusion now state the registered failures and, separately, that some label-free variant met the 87% criterion in 12 of 13 shifted settings (all 6 synthetic), no single variant in more than 7, and G1/C2 depend on the empty-set convention and variant. |
| 6 | Per-class coverage | Fixed. Results (vi): prevalence-only covers 93% of melanomas, 72% of actinic keratoses, 51% of dermatofibromas (source oracle 62%, 56%). |
| 7 | Bootstrap intervals | Fixed. Two-level bootstrap (seeds, then draws), e.g. dermatology prevalence-only 87.7–90.7%, Camelyon17 BN non-empty 89.4–90.1% and 87.5–90.0%. |
| 4 | Label budget | Fixed. n = 25/50/100/200: mean 92.3/90.1/90.1/90.1%, 10th percentile 85.2/84.1/85.9/87.0%. |
| 10/11 | Title, Fig 1f, Table II, wording | Fixed. Shorter title; panel f (coverage vs set size relative to oracle, registered vs secondary); Table II has the secondary block; humanizer pass. |
| 5 | Exponential tilt and domain-classifier weighted CP | Done (partial by nature). Domain-classifier weights: median effective sample 0.9% of calibration set in Camelyon17, 38% in dermatology; coverage 60.2–79.7% and 80.6%. ExTRA (16 PCs, λ = 1): 45.7–71.9% and 80.0%; penalty-sensitive, stated in Limitations. |
| 9 | Fair consistent score | Done. Per-domain BN calibration within 3.5 points of the registered transfer; target-BN calibration reported separately. |
| 3 | Post hoc clarity | Done. Separate "Registered" and "Secondary (not registered)" subsections; secondary table block labelled. |

## Data checks
All round-2 replays reproduce registered or round-1 standard-CP coverage exactly (max |diff| = 0) for 9 MedMNIST runs and 3 Camelyon17 seeds (180 draws). Run record: `d4s_study/logs/secondary_analyses_v5.txt`.

## Left to the authors
- Add the AI-use disclosure to the Acknowledgments (EMBC requirement); a comment in `main.tex` marks the place.
- The secondary weightings use untuned features and penalties; a reviewer may ask for sensitivity runs.

## Addendum: second reviewer round (2026-12-05)
- Abstract and Results (ii): "12 of 13" now reported with 9 of 13 without near-trivial sets, as a best-of-16 count without multiplicity correction; the same count is 12 with the source-oracle size and 9 with an oracle-free cap of half the label set.
- The "64.0% in all natural settings" summary was removed; Results (iv) now names which variant worked under which shift.
- Sensitivity sweep (`sens_secondary2.py`): domain-classifier C from 1e-3 to 10 leaves the best coverage at 69.2-80.6% (Camelyon17) and 80.8% (dermatology). Exponential tilt depends strongly on its penalty: lambda=10 gives 89.7% (3.69 labels) in dermatology but 38.0-70.0% in Camelyon17; lambda=0.1 gives 63.3-86.4%; lambda=0.01 gives at least 98.3% only with at least 1.88 of 2 labels. No variant was selected from these grids.
- Abstract now reports the label-budget 10th percentile (84.1%) next to the mean.
- Title: "Pre-Registered" replaced by "Pre-Specified"; Abstract says the protocol was internally registered. Authors may change this wording.
