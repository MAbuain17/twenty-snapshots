# Twenty Snapshots (`twenty-snapshots`)

**With twenty 5G channel snapshots every five seconds, can a walking phone track its position more accurately by choosing when to collect a burst and how long it should be?**

![Twenty Snapshots Flagship Cover](docs/figures/showcase_01_flagship_cover_1080p.png)

> **Executive Summary:** On real **Fraunhofer IIS IPIN 2025 Track 7** indoor warehouse recordings (`3.75 GHz`, `100 MHz`, `4 Rx × 43 delay taps`, `490,884` verified events), static fingerprint quality improves monotonically with burst length (`L = 1 → 20` halves median error from `3.83 m` to `1.80 m`). Under a strict equal-snapshot budget (`20` raw snapshots per `5 s` block, `20 × 250 ms` slots, dynamic-programming exact spend), **no single fixed periodic schedule dominates across walks**: when gyro-bridged dead reckoning holds (`test_1`, `inertial_only` P95 `7.20 m`), `1×20` wins (`3.22 m` vs. `5.19 m` for `20×1`); when heading drifts sharply (`test_2`, `inertial_only` P95 `30.86 m`), the ranking flips completely (`20×1` gets `4.36 m` vs. `8.83 m` for `1×20`). Frozen before opening any trial file, the causal **`HistGBR` scheduler (`learned_full`)** reduces equal-trial primary mean P95 by **`+21.34%`** over the strongest locked baseline (`periodic_2x10`: **`4.90 m → 3.85 m`**, descriptive 30 s block-bootstrap 95% CI **`[-7.7%, +54.8%]`**), ranks **#1 among all 8 primary candidates**, lowers mean time above `3 m` (`11.19% → 10.60%`), and edges out `periodic_2x10` on the separate experimental trial (`test_3`: **`2.37 m → 2.33 m`**). Because `test_1` regressed slightly (`3.60 m → 3.75 m`, `-4.11%`), the pre-registered three-part `10%` target (**mean `≥ 10%` AND improvement on both primary trials AND no `> 3 m` increase**) is recorded strictly as **not met**.

---

## Key Results (Separated by Split & Evidence Type)

| Engineering Stage | Metric | Result | Evidence / Qualification |
| :--- | :--- | :--- | :--- |
| **Stage 1: Data & Pilot Audit** | Verified HDF5 recordings (`training`, `test_1..3`) | **`490,884` rows** | Exact SHA-256 & `pilot/*.json` reproduction (`0` diff) |
| **Stage 1: Training Pilot** | Unconstrained kNN (`L = 1 → 20`, `3,632` queries) | **`3.83 → 1.80 m` med** (`10.28 → 7.01 m` P95) | Training-only offline diagnostic; `20×` more observations per fix |
| **Stage 2: Orientation Audit** | Heading residual MAD (`0–20 min`, `150 s` bins) | **`40–94° → 4.0–6.1°`** | Real `xyzw` quaternion + `20°` causal SO(3) gyro jump-guard |
| **Stage 2: Q4 Dev Gate** | `dense_fusion_L20` vs. `inertial_only` / `radio_only` | **`1.79 m` vs. `27.80 m` / `6.44 m` P95** | Zero-filled bank (`masked=false`); `0.73 m` med, `0.4% > 3 m` |
| **Stage 3: Locked Baseline** | Strongest dev-selected schedule (`B = 20 / 5 s`) | **`periodic_2x10` (`4.90 m` primary mean)** | Phase-averaged (`test_1`: `3.60 m`, `test_2`: `6.19 m`) |
| **Stage 4: Learned Full** | Primary mean P95 (`test_1` & `test_2`, `B = 20 / 5 s`) | **`3.85 m` (`+21.34%` vs. `periodic_2x10`)** | 95% CI `[-7.7%, +54.8%]`; `test_1` `-4.1%`, `test_2` `+36.1%` |
| **Stage 4: Best Heuristic** | `learned_full` vs. `cov_trigger_p50` | **`3.85 m` vs. `4.25 m` (`+9.40%`)** | Improves on all 3 walks (`T1: +3.9%`, `T2: +14.1%`, `T3: +20.2%`) |
| **Stage 4: Experimental Walk** | `test_3` (reported separately, `9 min 57 s`) | **`2.33 m` vs. `2.37 m` (`+1.43%`)** | `learned_full` beats all fixed schedules (`2.37–3.33 m`) |
| **Stage 4: Feature Ablations** | `learned_no_motion` / `learned_no_radio` | **`3.63 m` (`+25.8%`) / `3.46 m` (`+29.4%`)** | Both beat `periodic_2x10` on both primary walks (CIs `> 0%`) |
| **Verification Suite** | Unit, budget, causality, leakage & scoring tests | **`38 / 38 PASS`** | Adversarial hidden-CIR, future-IMU, ref-isolation, PSD, bootstrap |

---

## Complete System Architecture

![System Architecture and Causality Boundary](docs/figures/showcase_02_system_architecture.png)

## 60-Second Replay Preview (`1920×1080`, Silent)

![Replay Preview GIF](docs/video/preview.gif)

- **Full 60 s `1920×1080` MP4 replay:** generated locally at `docs/video/replay.mp4` (`make demo`) and packaged separately as `Twenty-Snapshots-Replay.mp4`.
- **Static fallback frame:** [`docs/video/fallback.png`](docs/video/fallback.png).
- **Storyboard:** `0–8 s` question & protocol · `8–33 s` synchronized median-diff `test_1` segment · `33–45 s` locked results · `45–54 s` worst P95 failure window · `54–60 s` summary & credits.

---

## Burst-Length Trade-Off & Regime Flip Across Walks

![Burst-Length Trade-Off](docs/figures/showcase_03_burst_length_tradeoff.png)

| Method (`B = 20 / 5 s`) | `test_1` P95 (med) | `test_2` P95 (med) | Primary Mean P95 | `test_3` P95 *(sep.)* | Mean `> 3 m` | Mean Harmful Fixes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `inertial_only` *(ref.)* | `7.20 m` (`3.71 m`) | `30.86 m` (`16.90 m`) | `19.03 m` | `19.82 m` (`10.24 m`) | `81.0%` | `0.0%` |
| `periodic_20x1` | `5.19 m` (`2.23 m`) | `4.36 m` (`2.07 m`) | `4.77 m` | `3.33 m` (`1.74 m`) | `27.0%` | `49.5%` |
| `periodic_4x5` | `4.17 m` (`1.57 m`) | `5.07 m` (`1.58 m`) | `4.62 m` | `2.75 m` (`1.27 m`) | `14.0%` | `44.0%` |
| **`periodic_2x10` *(locked base)*** | **`3.60 m` (`1.29 m`)** | **`6.19 m` (`1.34 m`)** | **`4.90 m`** | **`2.37 m` (`1.01 m`)** | **`11.2%`** | **`38.8%`** |
| `periodic_1x20` | `3.22 m` (`1.12 m`) | `8.83 m` (`1.20 m`) | `6.03 m` | `2.78 m` (`0.94 m`) | `10.4%` | `32.2%` |
| `random_4x5` *(30 seeds)* | `4.31 m` (`1.59 m`) | `5.56 m` (`1.61 m`) | `4.93 m` | `2.91 m` (`1.30 m`) | `15.4%` | `44.1%` |
| `motion_trigger_p75` | `4.99 m` (`1.73 m`) | `5.58 m` (`1.79 m`) | `5.29 m` | `4.44 m` (`1.46 m`) | `19.5%` | `45.4%` |
| `cov_trigger_p50` | `3.90 m` (`1.57 m`) | `4.60 m` (`1.63 m`) | `4.25 m` | `2.92 m` (`1.49 m`) | `15.3%` | `44.7%` |
| **`learned_full` *(primary)*** | **`3.75 m` (`1.27 m`)** | **`3.95 m` (`1.23 m`)** | **`3.85 m`** | **`2.33 m` (`0.97 m`)** | **`10.6%`** | **`44.8%`** |
| `learned_timing_only` `{0,5}` | `3.87 m` (`1.55 m`) | `4.23 m` (`1.66 m`) | `4.05 m` | `3.18 m` (`1.39 m`) | `13.7%` | `44.8%` |
| `learned_length_only` | `5.12 m` (`2.11 m`) | `4.37 m` (`2.09 m`) | `4.75 m` | `3.12 m` (`1.64 m`) | `25.8%` | `48.1%` |
| `learned_no_motion` *(ablation)* | `3.45 m` (`1.23 m`) | `3.81 m` (`1.09 m`) | `3.63 m` | `2.55 m` (`1.02 m`) | `9.0%` | `43.5%` |
| `learned_no_radio` *(ablation)* | `3.19 m` (`1.14 m`) | `3.73 m` (`1.16 m`) | `3.46 m` | `2.67 m` (`1.05 m`) | `8.1%` | `39.9%` |
| `unrestricted_L20` *(ref.)* | `1.86 m` (`0.66 m`) | `2.00 m` (`0.70 m`) | `1.93 m` | `1.10 m` (`0.51 m`) | `0.9%` | `44.2%` |

Every budget-constrained policy spent the exact same snapshot total per walk (`test_1`: `4,860 + 20` init; `test_2`: `5,140 + 20` init; `test_3`: `2,380 + 20` init).

---

## Orientation Audit: Quaternion Resets vs. SO(3) Gyro Jump-Guard

![Heading and Motion Audit](docs/figures/showcase_04_heading_and_motion_audit.png)

Inspection of `training.h5` prior to locking trials uncovered two critical dataset properties: (1) `quat` is stored as `(x, y, z, w)`, not `(w, x, y, z)` (verified by world `+Z` gravity alignment `[0.009, 0.005, 9.763]` m/s² and SO(3) gyro consistency `0.095 rad/s` vs. `1.478 rad/s`), and (2) `55` sudden `> 10°` single-sample orientation resets occur within `10 ms` (up to `179.5°`). Bridging resets via a causal `20°` geodesic step guard and Rodrigues gyroscope propagation cut within-bin circular MAD from `40°–94°` to `4.0°–6.1°` across the first 20 minutes.

## Locked Trial Scorecard & Sensitivity Checks

![Locked Trial Results](docs/figures/showcase_05_locked_trial_results.png)

![Ablations and Sensitivities](docs/figures/showcase_06_leakage_and_ablations.png)

- **Block-offset invariance (`test_1` & `test_2` mean P95):** `learned_full` beats `periodic_2x10` at every offset (`0.00 s`: `+21.3%`, `1.25 s`: `+15.8%`, `2.50 s`: `+20.5%`, `3.75 s`: `+13.9%`).
- **Transport lag (`+100 ms` delivery delay):** `4.93 m → 4.01 m` (`+18.7%`).
- **Fixed-gain `0.30` sensitivity:** all schedules degrade to `6.72–10.04 m` (vs. `3.85–6.03 m` under the calibrated Joseph EKF), confirming that covariance weighting drives the absolute accuracy level.
- **Budget scaling:** at `B = 10`, `10×1` (`4.81 m`) edges out `learned_full` (`5.01 m`); at `B = 20`, `learned_full` (`3.85 m`) wins outright; at `B = 40`, `4×10` (`3.86 m`) and `learned_full` (`3.87 m`) tie.
- **Why ablations beat `learned_full`:** `learned_full` uses noisy short-horizon features (`rms_yaw_rate_0p5s`, `last_accepted_residual_m`) that occasionally spend small `L=1/5` bursts (`harm = 45.8%` on `test_1`), whereas `learned_no_radio` and `learned_no_motion` commit more cleanly to `L=20` when uncertainty is low and avoid wasting budget on noisy fixes. Note these ablations are diagnostic findings, not post-hoc replacements for the pre-declared primary model.

---

## 300-DPI Technical Figure Suite

| | |
| :---: | :---: |
| ![Fig 1](docs/figures/fig1_pilot_and_heading_audit.png) | ![Fig 2](docs/figures/fig2_equal_budget_p95_comparison.png) |
| ![Fig 3](docs/figures/fig3_error_cdf_and_excursion.png) | ![Fig 4](docs/figures/fig4_turn_recovery_and_harmful_fixes.png) |
| ![Fig 5](docs/figures/fig5_action_timeline_and_budget.png) | ![Fig 6](docs/figures/fig6_ablations_and_sensitivities.png) |

---

## Repository Structure & Reproduction

```text
twenty-snapshots/
├── src/twenty/
│   ├── budget.py              # Exact DP reachability table, feasible(), periodic(), random_burst_plan()
│   ├── io.py                  # SHA-256 audit, read-only MotionEvent, MeteredRadioReader, isolated TruthTable
│   ├── radio.py               # Forward burst profiles, zero-filled/masked kNN, OOF R(L, spread) calibrator
│   ├── motion.py              # xyzw quat guard, Rodrigues gyro fallback, DF2T causal biquad step detector
│   ├── filter.py              # Planar EKF [x, y, b, s], Joseph update, chi2=9.21 gate, fixed-gain option
│   ├── policies.py            # Periodic, random, motion/cov triggers, controls, HistGBR scheduler
│   ├── replay.py              # Microsecond chronological event loop, MotionCache, isolated branch rollout
│   ├── learn.py               # Purged 3-fold Q1-Q3 counterfactual dataset, HistGBR fit, lambda grid
│   └── evaluate.py            # Offline-only scoring, turn recovery, 2,000-draw 30 s block bootstrap
├── 01_audit_pilot/            # Data integrity check & pilot reproduction vs pilot/*.json
├── 02_shared_tracker/         # Q1-Q3 motion/radio calibration & Q4 development gate
├── 03_equal_budget_replay/    # Q4 equal-budget baselines & Q1-Q3 trigger thresholds
├── 04_learned_scheduler/      # Parallel 3-fold branch training, freeze_manifest.py, locked eval
├── 05_figures_audit/          # 6 showcase PNGs + 6 IEEE 300-DPI figures + ZIP packager
├── 06_media_replay/           # Silent 60 s 1080p MP4 replay, preview GIF, static fallback
├── configs/default.yaml       # Experiment defaults with pre-lock deviation note
├── tests/                     # 38 unit, budget, causality, leakage, PSD, and scoring tests
├── pilot/ & starter/          # Untouched extracted reference files from implementation brief
├── docs/                      # methods.md, limitations.md, figures/, video/
├── runs/locked/               # Frozen manifest.json (SHA-256) and results CSVs/summary.json
├── Makefile                   # audit, pilot, test, develop, freeze, evaluate, report, demo, reproduce
├── pyproject.toml             # Editable Python 3.12 package (Apache-2.0)
├── REPRODUCE.md               # Dataset URLs, SHA-256 checksums, clean rerun instructions
├── PROGRESS.md                # Checkpoint verification log
└── SHA256SUMS                 # Release artifact checksums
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

See [`REPRODUCE.md`](REPRODUCE.md) for dataset retrieval URLs and SHA-256 verification.

## Scientific Qualifications & Scope

1. **Offline replay in one warehouse.** Recordings cover a single ~1,200 m² indoor warehouse with network-side 5G CIR. Results do not measure phone battery consumption, uplink airtime contention, scheduler signaling overhead, or on-device latency.
2. **Pre-lock zero-filled radio deviation.** Masked receiver normalization admitted `<4`-Rx dropped-receiver entries into `61%` of clean `4`-Rx queries on `training.h5` Q1–Q3 OOF, raising `L=5` Q4 closed-loop P95 from `3.19 m` to `4.93 m`. Switching to the pilot's zero-filled rule (`masked=false`) was locked prior to touching any trial file. See [`docs/methods.md`](docs/methods.md).
3. **Failure analysis.** On `test_1`, `learned_full` had a worst `25–35 s` window driven by delayed corrections during a straight-to-turn segment where `L=1` and `L=5` bursts caused noisy intermediate updates (`45.8%` harmful accepted fixes vs. `38.4%` for `periodic_2x10`). On `test_2`, `periodic_1x20` suffered up to `48.8 s` continuous excursion `> 3 m` during heading drift (`learned_full`: `19.9 s`). See [`docs/limitations.md`](docs/limitations.md).
4. **Statistical interpretation.** Two primary walks cannot establish population-level generalization; `30 s` block-bootstrap intervals quantify within-walk temporal uncertainty only.

## Credits & License

- **Author:** Mohamed Abuain, University of Edinburgh.
- **Dataset:** A. Eidloth, J. Pirkl, M. Stahlke, J. N. Bauer, P. Karbownik and C. Mutschler, *IPIN2025 Challenge Track 7: Channel Impulse Responses*, Fraunhofer IIS, 2025 ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). Raw recordings remain with Fraunhofer IIS and are excluded from this repository.
- **License:** Source code under [Apache-2.0](LICENSE); derived statistics and figures under CC BY-SA 4.0.
