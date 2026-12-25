# Twenty Snapshots (`twenty-snapshots`)

**With twenty 5G channel snapshots every five seconds, can a walking phone track its position more accurately by choosing when to collect a burst and how long it should be?**

![Twenty Snapshots overview](docs/figures/showcase_01_flagship_cover_1080p.png)

> **Executive Summary:** On **Fraunhofer IIS IPIN 2025 Track 7** indoor warehouse recordings (`3.75 GHz`, `100 MHz`, `4 Rx × 43` delay taps, `490,884` rows), averaging longer bursts monotonically lowers static fingerprint error (`3.83 m → 1.80 m` median for `L = 1 → 20`). Under an equal snapshot budget (`20` per `5 s` block, exact DP feasibility across `20 × 250 ms` slots), **no single fixed periodic schedule dominates both primary walks**: on `test_1` (`inertial_only` P95 `7.20 m`), `1×20` beats `20×1` (`3.22 m` vs. `5.19 m`); on `test_2` (`inertial_only` P95 `30.86 m`), the order reverses (`20×1` at `4.36 m` vs. `1×20` at `8.83 m`). Frozen prior to opening any trial file, the causal `HistGBR` scheduler (`learned_full`) cuts primary mean P95 from **`4.90 m` (`periodic_2x10`) to `3.85 m` (`+21.34%`, 95% CI `[-7.7%, +54.8%]`)**, finishes first among all primary schedules, lowers mean time above `3 m` (`11.2% → 10.6%`), and edges out `periodic_2x10` on the separate `test_3` walk (`2.37 m → 2.33 m`). The `10%` target required improvement on both primary walks simultaneously, so it was not met (`test_1`: `3.60 m → 3.75 m`, `-4.11%`).

---

## Summary of Results

| Split / Check | Metric | Result | Notes |
| :--- | :--- | :--- | :--- |
| Data audit | `training`, `test_1..3` | `490,884` rows | Verified SHA-256 and pilot match (`0` diff) |
| Training pilot | Unconstrained kNN (`L = 1 → 20`) | `3.83 → 1.80 m` med (`10.28 → 7.01 m` P95) | `3,632` queries; `20×` more samples per fix |
| Prior-only baseline | Training-centroid predictor | `12.26 m` / `12.21 m` / `12.06 m` P95 | `test_1` / `test_2` / `test_3` (`91–95% > 3 m`) |
| Orientation audit | Heading MAD (`0–20 min`, `150 s` bins) | `40–94° → 4.0–6.1°` | `xyzw` quaternions + `20°` SO(3) gyro guard |
| Q4 dev gate | `dense_fusion_L20` vs. controls | `1.79 m` vs. `27.80 m` / `6.44 m` P95 | Zero-filled bank (`masked=false`); `0.4% > 3 m` |
| Locked baseline | Dev-selected `periodic_2x10` | `4.90 m` primary mean P95 | Phase-averaged (`T1`: `3.60 m`, `T2`: `6.19 m`) |
| `learned_full` | Primary mean P95 (`T1` & `T2`) | **`3.85 m` (`+21.34%`)** | CI `[-7.7%, +54.8%]`; `T1: -4.1%`, `T2: +36.1%` |
| Best heuristic | `learned_full` vs. `cov_trigger_p50` | `3.85 m` vs. `4.25 m` (`+9.40%`) | `T1: +3.9%`, `T2: +14.1%`, `T3: +20.2%` |
| `test_3` (separate) | `learned_full` vs. `periodic_2x10` | `2.33 m` vs. `2.37 m` (`+1.43%`) | Lowest P95 among all `B=20` schedules |
| Ablations | `learned_no_motion` / `learned_no_radio` | `3.63 m` (`+25.8%`) / `3.46 m` (`+29.4%`) | Both improve on `T1` and `T2` (CIs `> 0%`) |
| Filter calibration | Mean 2D NIS (`E[χ²₂] = 2.0`) | `1.43–1.87` | Rejection rate `1.8–3.6%` at `χ² = 9.21` |
| Pareto frontier | Nondominated points (`T1` & `T2`) | `b10_periodic_10x1`, `learned_full`, `unrestricted_L20` | `learned_full` (`20/5 s`) dominates all `B=40` runs |
| Tests | Unit, budget, causality, leakage, scoring | `42 / 42` pass | `4` starter + `38` suite |

---

## Architecture

![System architecture and causality boundary](docs/figures/showcase_02_system_architecture.png)

## Replay

![Replay preview](docs/video/preview.gif)

---

## Burst-Length Trade-Off

![Burst-length trade-off](docs/figures/showcase_03_burst_length_tradeoff.png)

| Method (`B = 20 / 5 s`) | `test_1` P95 (med) | `test_2` P95 (med) | Mean P95 | `test_3` P95 *(sep.)* | Mean `> 3 m` | Turn P90 rec. (`T1`/`T2`) | Harmful fixes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prior_centroid` *(ref.)* | `12.26 m` (`7.94 m`) | `12.21 m` (`7.20 m`) | `12.24 m` | `12.06 m` (`7.07 m`) | `92.8%` | — | — |
| `inertial_only` *(ref.)* | `7.20 m` (`3.71 m`) | `30.86 m` (`16.90 m`) | `19.03 m` | `19.82 m` (`10.24 m`) | `81.0%` | `4.82 s` / `27.87 s` | `0.0%` |
| `periodic_20x1` | `5.19 m` (`2.23 m`) | `4.36 m` (`2.07 m`) | `4.77 m` | `3.33 m` (`1.74 m`) | `27.0%` | `1.63 s` / `3.41 s` | `49.5%` |
| `periodic_4x5` | `4.17 m` (`1.57 m`) | `5.07 m` (`1.58 m`) | `4.62 m` | `2.75 m` (`1.27 m`) | `14.0%` | `0.17 s` / `1.06 s` | `44.0%` |
| **`periodic_2x10` *(base)*** | **`3.60 m` (`1.29 m`)** | **`6.19 m` (`1.34 m`)** | **`4.90 m`** | **`2.37 m` (`1.01 m`)** | **`11.2%`** | **`0.18 s` / `1.00 s`** | **`38.8%`** |
| `periodic_1x20` | `3.22 m` (`1.12 m`) | `8.83 m` (`1.20 m`) | `6.03 m` | `2.78 m` (`0.94 m`) | `10.4%` | `0.06 s` / `0.72 s` | `32.2%` |
| `random_4x5` *(30 seeds)* | `4.31 m` (`1.59 m`) | `5.56 m` (`1.61 m`) | `4.93 m` | `2.91 m` (`1.30 m`) | `15.4%` | — | `44.1%` |
| `motion_trigger_p75` | `4.99 m` (`1.73 m`) | `5.58 m` (`1.79 m`) | `5.29 m` | `4.44 m` (`1.46 m`) | `19.5%` | — | `45.4%` |
| `cov_trigger_p50` | `3.90 m` (`1.57 m`) | `4.60 m` (`1.63 m`) | `4.25 m` | `2.92 m` (`1.49 m`) | `15.3%` | — | `44.7%` |
| **`learned_full`** | **`3.75 m` (`1.27 m`)** | **`3.95 m` (`1.23 m`)** | **`3.85 m`** | **`2.33 m` (`0.97 m`)** | **`10.6%`** | **`0.05 s` / `0.57 s`** | **`44.8%`** |
| `learned_timing_only` | `3.87 m` (`1.55 m`) | `4.23 m` (`1.66 m`) | `4.05 m` | `3.18 m` (`1.39 m`) | `13.7%` | — | `44.8%` |
| `learned_length_only` | `5.12 m` (`2.11 m`) | `4.37 m` (`2.09 m`) | `4.75 m` | `3.12 m` (`1.64 m`) | `25.8%` | — | `48.1%` |
| `learned_no_motion` | `3.45 m` (`1.23 m`) | `3.81 m` (`1.09 m`) | `3.63 m` | `2.55 m` (`1.02 m`) | `9.0%` | — | `43.5%` |
| `learned_no_radio` | `3.19 m` (`1.14 m`) | `3.73 m` (`1.16 m`) | `3.46 m` | `2.67 m` (`1.05 m`) | `8.1%` | — | `39.9%` |
| `unrestricted_L20` *(ref.)* | `1.86 m` (`0.66 m`) | `2.00 m` (`0.70 m`) | `1.93 m` | `1.10 m` (`0.51 m`) | `0.9%` | — | `44.2%` |

Every budget-constrained policy spent the exact same snapshot total (`test_1`: `4,860 + 20` init; `test_2`: `5,140 + 20` init; `test_3`: `2,380 + 20` init). Turn P90 recovery is right-censored at the next turn or walk end (`inertial_only` had `29/61` and `86/99` censored turns; `learned_full` had `0/61` and `4/99`).

---

## Orientation Audit

![Heading and motion audit](docs/figures/showcase_04_heading_and_motion_audit.png)

In the HDF5 files, `quat` is stored as `(x, y, z, w)` rather than `(w, x, y, z)`. Reordering to `(w, x, y, z)` aligns mean `R @ acc` with world `+Z` across all four recordings (`training`: `[0.05, -0.06, 9.77]`, `test_1`: `[0.03, -0.04, 9.77]`, `test_2`: `[0.00, -0.02, 9.80]`, `test_3`: `[0.01, 0.02, 9.69]` m/s²) and matches gyroscope derivatives (`0.095 rad/s` median error vs. `1.478 rad/s` negated). The recordings also contain abrupt single-sample quaternion resets (`> 20°` jumps: `30` in `training`, `13` in `test_1`, `26` in `test_2`, `0` in `test_3`). Bridging resets via Rodrigues SO(3) gyro integration cut within-bin circular MAD on training from `40–94°` to `4.0–6.1°` over the first 20 minutes.

## Results & Sensitivity

![Locked trial results](docs/figures/showcase_05_locked_trial_results.png)

![Ablations and sensitivities](docs/figures/showcase_06_leakage_and_ablations.png)

- **Block-offset sensitivity:** `learned_full` beats `periodic_2x10` at all four offsets (`0.00 s`: `+21.3%`, `1.25 s`: `+15.8%`, `2.50 s`: `+20.5%`, `3.75 s`: `+13.9%`).
- **Delivery lag (`+100 ms`):** `4.93 m → 4.01 m` (`+18.7%`).
- **Fixed-gain `0.30`:** all schedules degrade to `6.72–10.04 m`, confirming that calibrated covariance weighting drives accuracy.
- **Budget scaling:** at `B = 10`, `10×1` (`4.81 m`) beats `learned_full` (`5.01 m`); at `B = 20`, `learned_full` (`3.85 m`) wins outright and Pareto-dominates every `B = 40` run (`4×10`: `3.86 m`, `b40_learned_full`: `3.87 m`, `2×20`: `4.74 m`).
- **Scheduler behavior & ablations:** `learned_full` mixes all four burst lengths (`L=1: 290`, `L=5: 452`, `L=10: 311`, `L=20: 217` across `T1` and `T2`), but front-loads `70.6%` of bursts into slots `0–3` (`79.3%` forced skips) because greedy myopic scoring has no dynamic value for remaining block time. `learned_no_radio` (`3.46 m`) and `learned_no_motion` (`3.63 m`) both beat `periodic_2x10` on both primary walks with positive bootstrap CIs; they are reported alongside `learned_full` as ablations.
- **Why ~40–49% of accepted fixes increase instantaneous error:** mean 2D NIS sits at `1.43–1.87` (theoretical `E[χ²₂] = 2.0`), so the filter is slightly conservative rather than overconfident. When the current EKF error (~`1.2 m`) is already smaller than single-burst radio noise (`1.7–3.8 m`), an unbiased correction steps slightly farther from truth on roughly 40% of updates while still reducing drift and tail error over the walk.

---

## Figures

| | |
| :---: | :---: |
| ![Pilot and heading audit](docs/figures/fig1_pilot_and_heading_audit.png) | ![Equal-budget P95](docs/figures/fig2_equal_budget_p95_comparison.png) |
| ![Error CDFs](docs/figures/fig3_error_cdf_and_excursion.png) | ![Harmful fixes and turn recovery P90](docs/figures/fig4_turn_recovery_and_harmful_fixes.png) |
| ![Action timeline and budget](docs/figures/fig5_action_timeline_and_budget.png) | ![Paired bootstrap CIs](docs/figures/fig6_ablations_and_sensitivities.png) |

---

## Repository Layout & Quickstart

```text
twenty-snapshots/
├── src/twenty/
│   ├── budget.py              # DP reachability table, feasible(), periodic(), random_burst_plan()
│   ├── io.py                  # SHA-256 audit, read-only MotionEvent, MeteredRadioReader, TruthTable
│   ├── radio.py               # Burst profiles, zero-filled/masked kNN, OOF R(L, spread) calibrator
│   ├── motion.py              # xyzw quat guard, Rodrigues gyro fallback, DF2T causal biquad steps
│   ├── filter.py              # Planar EKF [x, y, b, s], Joseph update, chi2=9.21 gate
│   ├── policies.py            # Periodic, random, triggers, controls, HistGBR scheduler
│   ├── replay.py              # Microsecond event loop, MotionCache, isolated branch rollout
│   ├── learn.py               # Purged 3-fold Q1-Q3 counterfactual dataset and HistGBR training
│   └── evaluate.py            # Offline scoring, turn recovery, 30 s block bootstrap
├── 01_audit_pilot/            # HDF5 integrity check and pilot reproduction
├── 02_shared_tracker/         # Q1-Q3 calibration and Q4 dev gate
├── 03_equal_budget_replay/    # Q4 equal-budget baselines and trigger thresholds
├── 04_learned_scheduler/      # Parallel 3-fold training, manifest freeze, locked eval
├── 05_figures_audit/          # Figure generator and archive packager
├── 06_media_replay/           # 60 s replay renderer and preview GIF
├── configs/default.yaml       # Experiment configuration and pre-lock deviation note
├── tests/                     # 38 unit, budget, causality, leakage, PSD, and scoring tests
├── pilot/ & starter/          # Reference pilot and budget files
├── docs/                      # methods.md, limitations.md, figures/, video/
├── runs/locked/               # Frozen manifest.json and locked CSV/JSON outputs
├── Makefile                   # audit, pilot, test, develop, freeze, evaluate, report, demo
├── pyproject.toml             # Editable Python 3.12 package (Apache-2.0)
├── REPRODUCE.md               # Dataset URLs, checksums, and rerun commands
├── PROGRESS.md                # Checkpoint status log
└── SHA256SUMS                 # Artifact checksums
```

```sh
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r pilot/requirements.txt scipy matplotlib pandas pillow pyyaml
python -m pip install --no-build-isolation -e . --no-deps
make pilot && make test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 make develop
make freeze
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 make evaluate
make report && make demo
```

See [`REPRODUCE.md`](REPRODUCE.md) for dataset download URLs and SHA-256 verification.

## Scope & Limitations

- Single ~1,200 m² warehouse using network-side 5G CIR recordings; two primary walks cannot establish population-level generalization, and offline replay does not measure battery draw, airtime contention, or on-device latency.
- Masked receiver normalization admitted `<4`-Rx dropped-receiver entries into `61%` of clean `4`-Rx queries on Q1–Q3 OOF (`L=5` Q4 closed-loop P95: `4.93 m` masked vs. `3.19 m` zero-filled). Switching to zero-filled (`masked=false`) was locked before opening any trial file. See [`docs/methods.md`](docs/methods.md).
- On `test_2`, `periodic_1x20` drifted for up to `48.8 s` continuously above `3 m` (`learned_full`: `19.9 s`). On `test_1`, greedy front-loading and occasional `L=1/5` bursts produced `45.8%` harmful accepted updates (vs. `38.4%` for `periodic_2x10`). See [`docs/limitations.md`](docs/limitations.md).

## Credits & License

- **Author:** Mohamed Abuain, University of Edinburgh.
- **Dataset:** A. Eidloth, J. Pirkl, M. Stahlke, J. N. Bauer, P. Karbownik and C. Mutschler, *IPIN2025 Challenge Track 7: Channel Impulse Responses*, Fraunhofer IIS, 2025 ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). Raw recordings remain with Fraunhofer IIS and are excluded from this repository.
- **License:** Code under [Apache-2.0](LICENSE); derived statistics and figures under CC BY-SA 4.0.
