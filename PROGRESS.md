# Progress Log

| Stage | Status | Key Outputs | Verification |
| :--- | :--- | :--- | :--- |
| 0 · Data audit & pilot | Complete | `data/*.h5` (gitignored), `runs/pilot/{audit,burst,comparison}.json` | Exact SHA-256 & pilot reproduction (`audit_match: true`, `burst_match: true`) |
| 1 · Core package & tests | Complete | `src/twenty/*.py`, `tests/test_*.py` | `38 / 38` unittest cases passing; `MotionCache` bit-exact parity verified |
| 2 · Shared tracker dev gate | Complete | `runs/dev/{tracker_dev.json,q4_gate_tracks.npz,dev_calibration.pkl}` | Q4 `dense_fusion_unmasked_L20`: `1.79 m` P95 vs. `27.80 m` inertial / `6.44 m` radio; `xyzw` quat + `20°` gyro guard + pre-lock zero-filled deviation recorded |
| 3 · Equal-budget baselines | Complete | `runs/dev/baselines_dev.json` | Q4 strongest baseline: `periodic_2x10` (`3.35 m` P95) |
| 4a · Counterfactual training | Complete | `runs/dev/{branch_fold_0..2.csv.gz,branch_dataset.csv.gz,learned_dev.json}` | `52,220` rows (`13,055` unique states) across 3 purged Q1–Q3 folds; `selected_lambda=0.0214` |
| 4b · Freeze manifest | Complete | `runs/locked/{manifest.json,frozen_bundle.pkl}` | `frozen_bundle_sha256=aa4db356...`, `test_outcomes_inspected_before_freeze: false` |
| 4c · Locked trial evaluation | Complete | `runs/locked/results/{metrics.csv,paired.csv,actions.csv.gz,tracks.csv.gz,references.csv.gz,summary.json}` | `periodic_2x10` `4.90 m` → `learned_full` `3.85 m` (`+21.34%`, CI `[-7.7%, +54.8%]`); `test_1` `-4.11%`, `test_2` `+36.14%`, `test_3` `+1.43%`; `target_10pct_reached: false` |
| 5 · Figures & docs | Complete | `docs/figures/{showcase_01..06,fig1..fig6}.png`, `docs/{methods,limitations}.md`, `README.md`, `REPRODUCE.md` | Visual inspection completed; `showcase_01` background & `showcase_02` arrows/label fixed |
| 6 · Video replay & package | Complete | `docs/video/{replay.mp4,preview.gif,fallback.png}`, `SHA256SUMS`, `Twenty-Snapshots-Project.zip`, `Twenty-Snapshots-Replay.mp4` | `60.0 s` `1920×1080` H.264 silent MP4 (`0.80 MB`), `0.72 MB` GIF, `42/42` tests, manifest & link checks passed |

Test outcomes inspected before freeze: **No.**
Clean local milestone commit completed; no remote created or uploaded.
