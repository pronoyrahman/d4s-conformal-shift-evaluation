# Code, protocols and per-draw results for the D4-S / label-free conformal prediction study

Prepared for upload to a public repository (for example Zenodo or GitHub). Not yet published.

- `d4s_study/code/`: training, inference, analysis and figure scripts. `d4s_study/code/third_party/` keeps third-party code under its own licence.
- `d4s_study/protocols/`: development and confirmatory protocols (registered internally; MD5 hashes in `d4s_study/logs/confirm_registration.txt`).
- `d4s_study/results/`: per-draw registered results (`*.jsonl`), summaries, Camelyon17 results, secondary analyses (`secondary/`, `secondary2/` CSV files and replay checks).
- `d4s_study/audit/`: duplicate audit against published lists and other audit records.
- `REPRODUCIBILITY.md`: the commands that reproduce every table, number and figure.

Model checkpoints and the stored per-draw posterior arrays (`*.npz`) are not included for size; they can be regenerated with the commands in `REPRODUCIBILITY.md` (about 15 CPU-hours plus Camelyon17 on a GPU).
Datasets (HAM10000 and DermaMNIST CC BY-NC 4.0, Camelyon17-WILDS CC0) must be downloaded from their sources.
