# Experiments for "What a Single Run Hides"

Scripts and result files behind the paper's tables and figures. The datasets (CICAPT-IIoT, DAPT2020) are public and are not redistributed here.

- `cicapt_runner_v4.py`, `dapt_experiment_v4.py`: leakage-ladder runs on CICAPT-IIoT and DAPT2020 (use the `aptevalkit` package in this repository).
- `control_shuffle.py`, `redundancy_test.py`, `dapt_redundancy_test.py`: port and feature shuffles, retraining without top features.
- `patch_mimic.py` (writes `cicapt_runner_mimic.py`), `mimic_primary.py`: rate-replacement test on CICAPT-IIoT.
- `dapt_dilation_test.py`: slowing test on DAPT2020.
- `rank_stability.py`, `alarm_workload.py`, `stage_recall.py`, `selection_regret.py`, `robust_selection.py`: analyses of saved runs.
- `verify_refs.py`: checks the reference list against Crossref.
- `results/`: per-run JSON files (one folder per rung or test), the text summaries printed by the analysis scripts, and `results_workbook.xlsx`.

Each run folder holds one JSON file per seed with the metrics at every threshold rule. Paths inside the scripts point to the author's machine and need editing.
