# Methods & Experimental Protocol

This document specifies the sensor conventions, clock semantics, filtering equations, cross-fitting splits, and pre-lock deviations used in **Twenty Snapshots**.

## 1. Dataset & Verified Sensor Conventions

Source: **Fraunhofer IIS IPIN 2025 Challenge Track 7** (`training`, `test_1`, `test_2`, `test_3`), recorded in a roughly 1,200 m² warehouse at 3.75 GHz with 100 MHz bandwidth (`43` complex delay taps × `4` receivers per snapshot). All four HDF5 files (`ds` dataset) passed SHA-256 verification against `pilot/sha256.json`, finiteness checks, and strictly monotonic timestamp checks (`median dt = 10 ms`, max gap `30 ms` in training and `10 ms` in trials).

Two orientation findings were verified on `training.h5` prior to opening any trial:

1. **Quaternion layout is `(x, y, z, w)`, not `(w, x, y, z)`.** Reordering to `(w, x, y, z)` yields a device-to-world rotation matrix `R` with mean `R @ acc = [0.009, 0.005, 9.763]` m/s² (`std = [1.40, 1.40, 2.64]`), aligning gravity along world `+Z`. The SO(3) derivative check `R₀ᵀ (R₁ - R₀) / Δt` matches raw gyroscope `rot` with median error `0.095 rad/s` versus `1.478 rad/s` negated (signal norm `0.745 rad/s`).
2. **Discontinuous vendor orientation resets.** Sample-to-sample quaternion step angles have `p50 = 0.53°` and `p99.9 = 2.41°`, yet `training.h5` contains `55` jumps exceeding `10°` in a single `10 ms` step (up to `179.5°`). Applying a causal geodesic jump guard (`max_quat_step_deg = 20.0°`) that bridges resets via Rodrigues SO(3) gyroscope integration reduces within-bin circular MAD from `40°–94°` (raw quaternion) down to `4.0°–6.1°` across the first 20 minutes of training, while retaining smooth heading-bias observability for real pose shifts (~`+45°` around `t = 1200 s`).

## 2. Clock Contract & Causality

- Replay time zero (`t = 0`) is anchored to each walk's first raw timestamp; relative times are stored in integer microseconds (`int64`) to preserve irregular intervals without assuming constant `10 ms` spacing.
- The first `20` rows supply a common initial 20-snapshot radio fix (charged separately and included in reported totals). On initial failure, the tracker falls back to the training-only reference centroid with covariance `25.0 · I₂`.
- Decision accounting runs over complete `5.0 s` blocks containing `20` slots of `250 ms` each (`t = start_s + block_offset_s + 0.25·k`).
- A request of length `L ∈ {0, 1, 5, 10, 20}` at time `t` buys the first `L` rows strictly inside `[t, t + 0.25 s)`. It arrives only at the timestamp of its final sample (plus optional `delivery_delay_s`). Short windows charge the full `L` and log `failed_acquisition`.
- At identical timestamps, events execute in fixed order:
  1. Inertial propagation (`MotionEvent`)
  2. Completion of prior radio arrivals with `delivered_t_us <= t_us`
  3. New policy decision on a frozen past-only `PolicySnapshot`
  4. Immediate single-sample arrival (if `delivered_t_us == t_us` and zero delay)
  5. `10 Hz` scoring output
- Policies never receive raw CIR arrays, unpurchased rows, or the isolated `TruthTable`.

## 3. Shared Positioning Stack

### Radio Fingerprinting & Covariance Calibration

For a burst of `L` complex channel snapshots (`shape (L, 2, 4, 43)`), power per receiver and delay tap is averaged over the burst, square-rooted, and flattened to `172` features. Matching uses `k = 5` inverse-distance Euclidean neighbors with deterministic `mergesort` tie-breaking; exact zero distances average exact matches exclusively.

Banks are built with the exact **forward acquisition convention** `[t, t + 0.25 s)` and labeled by the final delivered row. Out-of-fold `2 × 2` measurement covariance matrices `R(L, s)` are estimated on three contiguous inner blocks of training quarters 1–3 (`10 s` purge on both sides), stratified by burst length `L` and neighbor spatial-spread tertile `s`, shrunk toward the pooled covariance for the same `L` with `50` pseudo-observations, symmetrized, and eigenvalue-floored at `0.04 m²`.

> **Pre-lock deviation — Zero-filled vs. masked receiver normalization.** The protocol proposed masking all-zero receiver rows and normalizing squared distance by contributing taps (`n_common_rx · 43`). On `training.h5` Q1–Q3 out-of-fold residuals, masked normalization allowed `<4`-Rx dropped-receiver bank entries into `61%` of clean `4`-Rx queries because dividing by fewer receivers lowered cross-receiver mismatch variance. Switching to the pilot's zero-filled convention (`masked = false`) reduced `L = 5` OOF P95 from `10.09 m` to `9.07 m` and Q4 closed-loop dense fusion P95 from `4.93 m` to `3.19 m` (`-35.3%`). The zero-filled rule was frozen prior to evaluating any trial walk.

### Causal Motion Preprocessor

- Orientation: `quat` reordered `xyzw → wxyz`, sign-continuity enforced, norm tolerance `|‖q‖ - 1| ≤ 0.05`, geodesic step guard `20.0°` with SO(3) Rodrigues gyroscope fallback (`R_{k} = R_{k-1} exp([ω·Δt]×)`).
- Step detection: gravity-removed acceleration magnitude (`‖acc‖ - 9.80665`) passed through a strictly causal 2nd-order Butterworth `0.7–3.0 Hz` bandpass implemented as an exact direct-form-II transposed biquad cascade. Steps require `peak_confirm_samples = 2` decreasing samples after a peak above `0.85 m/s²` and a `0.30 s` refractory window, timestamped at confirmation time `t_s` (no zero-phase filtering, no centered windows).
- Heading convention and linear stride model (`stride = a + b · cadence_hz + c · acc_amp`, clipped to `[0.35, 1.35] m`) are fit strictly on training Q1–Q3 straight walking segments (`axis = (-1, 0, 0)`, `yaw_sign = +1.0`, `offset = +0.48°`, `stride_rmse = 0.0858 m` across `2,420` steps).

### Planar Extended Kalman Filter

State vector `x = [p_x, p_y, b, s]ᵀ` (position, heading bias, stride multiplier), initialized to `[z₀, 0, 1]` with `σ_b = 20°`, `σ_s = 0.15`, and calibrated initial radio covariance `R₀`. On each confirmed step of length `d` and heading `h`, let `u = h + b`:

- `p_x ← p_x + s·d·cos(u)`, `p_y ← p_y + s·d·sin(u)`
- Transition Jacobian `F = I₄` plus `∂p/∂b = s·d·[-sin u, cos u]ᵀ` and `∂p/∂s = d·[cos u, sin u]ᵀ`
- Covariance propagate `P ← F P Fᵀ + Q(Δt)` with positive diagonal process noise (`q_pos = 0.02/s`, `q_bias = 0.0025/s + 0.0004/step`, `q_stride = 0.001/s + 0.0002/step`).

Radio updates solve `S = H P Hᵀ + R` via `np.linalg.solve` (no explicit inverse), apply a `χ² = 9.21` Mahalanobis gate (`df = 2`), and update covariance in Joseph form `P = (I - KH) P (I - KH)ᵀ + K R Kᵀ`, symmetrized and floored at `10⁻⁹`.

## 4. Budget Feasibility, Controls & Learned Scheduler

A dynamic-programming table `reachable(slots, actions)` enforces that every completed `5 s` block spends **exactly** `B` snapshots (`B = 20` primary; `10` and `40` sensitivity). Periodic schedules are phase-averaged over every distinct integer offset; random `4 × 5` timing averages `30` fixed seeds (`101–130`). Trigger thresholds (`p50, p75, p90`) are computed strictly from training Q1–Q3 distributions and selected on Q4 dev.

For the learned scheduler:
- Training Q1–Q3 is split into three contiguous folds (`10 s` purge on both sides). Within each fold, mixed history policies (`periodic 4×5, 2×10, 20×1`, `random 4×5`, `motion_trigger_p75`) generate pre-decision snapshots.
- From each cloned pre-decision state, isolated branches try `skip (0)` and each `L ∈ {1, 5, 10, 20}` over a shared `2.0 s` future motion horizon with no additional radio requests. Label `gain = loss_skip - loss_action` (integrated `10 Hz` Euclidean error in `m·s`).
- A histogram gradient-boosted regressor (`max_depth = 3`, `learning_rate = 0.05`, `max_iter = 100`, `min_samples_leaf = 30`, `early_stopping = False`, `seed = 42`) predicts `gain` from `12` strictly past-only features (`rms_yaw_rate_0p5s`, `step_regularity`, `time_since_last_fix_s`, `pos_cov_trace`, `last_accepted_residual_m`, `last_accepted_length`, `last_accepted_spread_m`, `last_fix_rejected`, `speed_est`, `remaining_budget`, `slots_left`, `length`).
- At decision time, the policy maximizes `pred_gain(snap, L) - λ · L` over feasible actions (skip value fixed at `0`), breaking ties toward lower cost. `λ` is tuned in closed loop on Q4 dev from `{0}` and positive percentiles `{25, 50, 75, 90}` of training `pred_gain / L`.
- The frozen stack (`runs/locked/manifest.json` + SHA-256 hashes of all code, config, and frozen bundle) uses only Q1–Q3 for banks, calibration, and fitting before touching any trial walk.

## 5. Evaluation & Statistical Reporting

Scores are computed offline on a `10 Hz` causal grid against linearly interpolated reference positions (no extrapolation; bracketing gaps `> 50 ms` flagged). Metrics include time-weighted P95, median, mean, time and fraction above `3 m`, longest continuous excursion above `3 m`, harmful accepted updates (fixes immediately increasing Euclidean error), forced decisions, and right-censored post-turn recovery (first sustained `1.0 s` within `3 m` after a reference heading change `> 45°` over `2 s` with `>= 0.5 m` displacement on each side). Primary-pair (`test_1`, `test_2`) uncertainty uses `2,000` paired `30 s` moving-block bootstrap draws preserving policy and phase pairing inside each walk. `test_3` is reported separately throughout.

## 6. Post-Lock Diagnostics

### Filter Calibration (2D Normalized Innovation Squared)

For a well-calibrated 2D Kalman filter, `E[vᵀ S⁻¹ v] = 2.0` and `P(χ²₂ > 9.21) = 1.0%`. Across `test_1` and `test_2`:

| Policy | Updates (`n`) | Mean NIS | Median NIS | P95 NIS | Gate Reject Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `periodic_20x1` | `10,000` | `1.43` | `0.69` | `5.22` | `1.82%` |
| `periodic_4x5` | `2,000` | `1.86` | `0.80` | `6.40` | `3.15%` |
| `periodic_2x10` | `1,000` | `1.72` | `0.82` | `5.60` | `2.60%` |
| `periodic_1x20` | `500` | `1.87` | `0.76` | `6.52` | `3.60%` |
| `learned_full` | `1,270` | `1.68` | `0.78` | `6.05` | `2.52%` |
| `unrestricted_L20` | `10,000` | `1.57` | `0.60` | `5.27` | `2.12%` |

The filter is slightly conservative (`1.43–1.87 < 2.0`) with heavier tails than a pure Gaussian (`1.8–3.6%` gate rejections vs. `1.0%` nominal).

### Cross-Recording Orientation Verification

| Recording | Mean `R @ acc` (m/s²) | Initial Heading Offset | Jumps `> 20°` |
| :--- | :--- | ---: | ---: |
| `training` | `[0.05, -0.06, 9.77]` | `-78.9°` (`n = 56`) | `30` |
| `test_1` | `[0.03, -0.04, 9.77]` | `+12.6°` (`n = 45`) | `13` |
| `test_2` | `[0.00, -0.02, 9.80]` | `-12.2°` (`n = 26`) | `26` |
| `test_3` | `[0.01, 0.02, 9.69]` | `-79.1°` (`n = 57`) | `0` |

### Pareto Frontier & Scheduler Diagnostics

- **Descriptive Pareto check (`test_1` & `test_2` mean P95 vs. snapshots / `5 s`):** out of `15` evaluated operating points across `B ∈ {10, 20, 40}` and `unrestricted_L20`, only three are nondominated: `b10_periodic_10x1` (`4.81 m` @ `10`), `learned_full` (`3.85 m` @ `20`), and `unrestricted_L20` (`1.93 m` @ `400`). Every `B = 40` run (`4×10`: `3.86 m`, `b40_learned_full`: `3.87 m`, `2×20`: `4.74 m`) is dominated by `learned_full` at half the snapshot cost.
- **Prior-only sanity baseline:** predicting the constant training Q1–Q3 reference centroid yields `12.26 m` / `12.21 m` / `12.06 m` P95 on `test_1` / `test_2` / `test_3` (`91.0–94.6% > 3 m`).
- **Turn recovery grid offset:** because the `10 Hz` scoring grid starts at `0.25 s`, turns already within `3.0 m` at the event center report `0.05 s` (half-grid spacing) for `turn_median_recovery_s`. `turn_p90_recovery_s` cleanly separates the tail behavior across schedules (`fig4_turn_recovery_and_harmful_fixes.png`).
- **Greedy front-loading:** across `test_1` and `test_2`, `learned_full` selects `L = {1: 290, 5: 452, 10: 311, 20: 217}`, placing `70.6%` of non-zero bursts in slots `0–3` (`mean slot = 3.1`, `79.3%` forced skips). Replacing myopic single-step scoring with a finite-horizon value function over `(remaining_budget, slots_left)` is the clearest follow-on improvement.
