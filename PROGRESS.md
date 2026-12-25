# Progress Log

| Stage | Status | Outputs | Check |
| :--- | :--- | :--- | :--- |
| 0 · Audit & pilot | Done | `runs/pilot/{audit,burst,comparison}.json` | Exact SHA-256 and pilot match (`0` diff) |
| 1 · Core package & tests | Done | `src/twenty/*.py`, `tests/test_*.py` | `42 / 42` tests pass; `MotionCache` bit-exact parity verified |
| 2 · Shared tracker dev gate | Done | `runs/dev/{tracker_dev.json,q4_gate_tracks.npz,dev_calibration.pkl}` | Q4 `dense_fusion_L20`: `1.79 m` P95 vs. `27.80 m` inertial / `6.44 m` radio; `xyzw` quat, `20°` gyro guard, zero-filled bank locked |
| 3 · Equal-budget baselines | Done | `runs/dev/baselines_dev.json` | Q4 strongest baseline: `periodic_2x10` (`3.35 m` P95) |
| 4a · Counterfactual training | Done | `runs/dev/{branch_fold_0..2.csv.gz,branch_dataset.csv.gz,learned_dev.json}` | `52,220` rows (`13,055` states), 3 purged Q1–Q3 folds, `λ = 0.0214` |
| 4b · Freeze manifest | Done | `runs/locked/{manifest.json,frozen_bundle.pkl}` | `frozen_bundle_sha256=aa4db356...`, `test_outcomes_inspected_before_freeze: false` |
| 4c · Locked evaluation | Done | `runs/locked/results/{metrics.csv,paired.csv,actions.csv.gz,tracks.csv.gz,references.csv.gz,summary.json}` | `periodic_2x10` `4.90 m` → `learned_full` `3.85 m` (`+21.34%`, CI `[-7.7%, +54.8%]`); `T1 -4.11%`, `T2 +36.14%`, `T3 +1.43%` |
| 5 · Figures, video & audit | Done | `docs/figures/*.png`, `docs/video/{preview.gif,fallback.png,replay.mp4}`, `README.md`, `docs/*.md` | NIS (`1.43–1.87`), Pareto frontier, prior-only baseline, front-loading audit, `fig3–fig6` fixes |
