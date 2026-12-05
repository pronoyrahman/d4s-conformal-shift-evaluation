# Reproducibility package: "When Does Label-Free Conformal Prediction Survive Joint Prevalence and Acquisition Shift?"

Every number in the manuscript is generated from per-draw result files by scripts. None is typed by hand.

## 1. What is where (paths relative to `F:\research` / the project root)
| Item | Path |
|---|---|
| Manuscript sources (IEEEtran conference, EMBC 4+1 pages) | `paper/d4s_manuscript/` (`main.tex`, section files, `refs.bib`) |
| Generated tables, number macros and figure | `paper/d4s_manuscript/tab_*.tex`, `results_text.tex`, `camelyon_text.tex`, `fig_coverage.pdf` |
| Compiled PDF | `paper/compiled_pdf/d4s_manuscript.pdf` |
| Experiment code | `d4s_study/code/` (see `d4s_study/README.md`) |
| Pre-registered protocols and registration hashes | `d4s_study/protocols/`, `d4s_study/logs/*registration*.txt` |
| Deviations log | `d4s_study/logs/deviations.txt` |
| Per-draw results (one JSON line per draw × condition × model) | `d4s_study/results/confirm_*.jsonl`, `dev_*.jsonl` |
| Gate summary and tables | `d4s_study/results/confirm_summary.json`, `confirm_tables.md` |
| Training configs and logs | `experiments/configurations/*.json`, `experiments/experiment_logs/` |
| Checkpoints (ResNet-18, FP32) | `experiments/checkpoints/{pilot_v1,d4s_seed1,d4s_seed2,natshift_vidir_seed0..2}/` |
| Datasets and checksums | `datasets/original/*.npz`, `datasets/dataset_checksums.txt`, `datasets/processed/dermamnist_sites.csv` |
| Camelyon17-WILDS procedure and results (run 2026-12-04 in the researcher's Colab; 180/180 draws) | `colab/camelyon17_d4s_colab.ipynb`, `d4s_study/code/camelyon_d4s.py`, `d4s_study/code/analyze_camelyon.py`, `d4s_study/results/camelyon/` (analysis JSON/MD, raw-file MD5s), run record in `d4s_study/logs/camelyon_registration.txt` |

## 2. Environment
- Python 3.13, torch 2.15.0 (run on CPU), torchvision 0.29.2, NumPy 2.5.3, SciPy 1.18.1, pandas, OpenCV, scikit-image, Wand + ImageMagick 6 (MedMNIST-C), matplotlib.
- Hardware used: 2 vCPU, 7.8 GiB RAM, no GPU.
- LaTeX: TeX Live with IEEEtran.cls V1.8b and IEEEtran.bst 1.14 (copies in `paper/template/`).

## 3. Data
| Data | Details |
|---|---|
| BloodMNIST 28×28 | MD5 7053d0359d879ad8a5505303e11de1dc; CC BY 4.0 |
| DermaMNIST 28×28 | MD5 0744692d530f8e62ec473284d019b0c7; CC BY-NC 4.0 (non-commercial) |
| Site mapping | `datasets/processed/dermamnist_sites.csv` (MD5 17c9086b3177d50a67afb0945846de45), built from the DermaMNIST→ISIC mapping of Abhishek et al. (Sci. Data 2025) and the HAM10000 metadata. Labels agree for 10,015/10,015 images. |

## 4. Re-running everything (Linux shell, from the project root `R`)
```bash
R=/path/to/research
# 1) training (about 30–60 min per model on 2 vCPU)
cd $R/source_code/training
for s in 1 2; do python -I train.py d4s_seed$s bloodmnist; python -I train.py d4s_seed$s dermamnist; done
for s in 0 1 2; do python -I train.py natshift_vidir_seed$s dermamnist; done
# 2) development stage and configuration choice
cd $R/d4s_study
python -I code/run_d4s.py $R protocols/dev_protocol.json bloodmnist 0 dev
python -I code/run_d4s.py $R protocols/dev_protocol.json dermamnist 0 dev
python -I code/analyze_dev.py $R/d4s_study
python -I code/make_confirm_protocols.py $R/d4s_study
# 3) confirmatory studies (about 15 CPU-hours in total)
for m in 0 1 2; do python -I code/run_d4s.py $R protocols/confirm_natural.json dermamnist $m confirm_natural; done
for m in 0 1 2; do for ds in dermamnist bloodmnist; do python -I code/run_d4s.py $R protocols/confirm_synth.json $ds $m confirm_synth; done; done
# 4) analysis, tables, number macros, figure
python -I code/analyze_confirm.py $R/d4s_study
python -I code/make_latex_tables.py $R/d4s_study $R/paper/d4s_manuscript
python -I code/make_results_macros.py $R/d4s_study $R/paper/d4s_manuscript/results_text.tex
python -I code/make_camelyon_macros.py $R   # writes paper/d4s_manuscript/camelyon_text.tex from results/camelyon/camelyon_analysis.json
python -I code/make_figures.py $R/d4s_study $R/paper/d4s_manuscript
# 5) manuscript
cd $R/paper/d4s_manuscript && cp ../template/IEEEtran.* . && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
- All runs are resumable: re-running a command skips finished checkpoints and draws.
- Results are deterministic given the seeds in the protocols, up to floating-point differences across CPU types.

## 5. Integrity notes
- Target labels are used only by the oracle references and for scoring.
- The natural site shift was never used for any design decision.
- Gates and the analysis script were registered before any confirmatory run. Their MD5s are in `d4s_study/logs/confirm_registration.txt`.
- The scripts `make_latex_tables.py`, `make_results_macros.py` and `make_figures.py` only format registered outputs. They were written or changed after the registration, and they compute no new statistic.
- No coverage guarantee is claimed for any adaptive method under joint shift.

## v4 secondary analyses (not registered; 2026-12-05)
Run record: `d4s_study/logs/secondary_analyses_v4.txt`.
```bash
# evaluation-only re-inference on the registered draws (CPU), writes d4s_study/results/secondary/*.npz + *_check.json
for m in 0 1 2; do python -I d4s_study/code/run_secondary_infer.py $R d4s_study/protocols/confirm_natural.json dermamnist $m confirm_natural; done
export CONDS="none,prevalence+defocus_blur,prevalence+contrast_down,prevalence+pixelate"
for d in dermamnist bloodmnist; do for m in 0 1 2; do python -I d4s_study/code/run_secondary_infer.py $R d4s_study/protocols/confirm_synth.json $d $m confirm_synth; done; done
# Camelyon17 (Colab, registered checkpoints and npz): python -I camelyon_secondary_infer.py <OUT_DIR> <seed> <results dirs...>
python -I d4s_study/code/secondary_analysis.py $R d4s_study/results/secondary
python -I d4s_study/code/make_v4_tables.py d4s_study/results/secondary/secondary_methods_summary.csv d4s_study/results/secondary/secondary_methods_long.csv paper/d4s_manuscript_v3 paper/d4s_manuscript_v4
python -I d4s_study/code/make_fig_coverage_domains_v4.py $R paper/d4s_manuscript_v4 d4s_study/results/secondary/secondary_methods_long.csv
```
Replay check: replayed standard CP, prevalence-only, BN-only and oracle coverages equal the registered per-draw values in every draw.

## 6. Secondary analyses for manuscript v5 (post hoc, not registered)
Round 2 replays every registered draw from the same random stream and stores, per draw, calibration posteriors with BN statistics re-estimated on the calibration batch and 32 principal components of the source model's penultimate features. Every replay reproduces the registered standard-CP coverage exactly (`*_check.json`, max |diff| = 0).
```bash
cd $R
for m in 0 1 2; do python -I d4s_study/code/run_secondary2_infer.py $R d4s_study/protocols/confirm_natural.json dermamnist $m confirm_natural; done
export CONDS="none,prevalence+defocus_blur,prevalence+contrast_down,prevalence+pixelate"
for d in dermamnist bloodmnist; do for m in 0 1 2; do python -I d4s_study/code/run_secondary2_infer.py $R d4s_study/protocols/confirm_synth.json $d $m confirm_synth; done; done
# Camelyon17 (needs camelyon_32.npz and the three checkpoints in <cam_dir>; outputs to <cam_dir>/secondary2, copy into d4s_study/results/secondary2)
for s in 0 1 2; do python -I d4s_study/code/camelyon_secondary2_infer.py <cam_dir> $s; done
python -I d4s_study/code/secondary2_analysis.py $R d4s_study/results/secondary2
python -I d4s_study/code/make_v5_assets.py $R d4s_study/results/secondary2 paper/d4s_manuscript_v4 paper/d4s_manuscript_v5
python -I d4s_study/code/make_fig_v5.py $R paper/d4s_manuscript_v5 d4s_study/results/secondary/secondary_methods_long.csv paper/d4s_manuscript_v5/v5_cov_vs_size_natural.csv
```
- Round 1 (`results/secondary`, scripts `run_secondary_infer.py`, `camelyon_secondary_infer.py`, `secondary_analysis.py`) supplies the APS and EM-from-training-prior rows.
- Domain-classifier weights: logistic regression (C = 1) on the 32 components. Exponential tilt: Maity et al. (2023), Lemma 3.1 objective, 16 standardised components, L2 penalty 1.0; results depend on this penalty.
- Bootstrap intervals resample training seeds, then draws within seed (4,000 replicates). The label budget uses 20 random labelled subsets per draw.
- Sensitivity of the weighted variants (post hoc, no variant selected from it): `python -I d4s_study/code/sens_secondary2.py $R d4s_study/results/secondary2` (domain classifier C in {1e-3,...,10}; exponential-tilt penalty in {0.01,...,100}); writes `v5_sensitivity_long.csv` and `v5_sensitivity_summary.csv`, read by `make_v5_assets.py`.
- `make_v5_assets.py` also reports the criterion count without near-trivial sets, with the source-oracle size, and with an oracle-free cap of half the label set.
