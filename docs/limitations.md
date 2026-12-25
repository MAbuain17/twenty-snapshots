# Scope, Limitations & Attribution

## 1. Measurement & Evaluation Boundaries

- **Single warehouse environment.** All recordings (`training`, `test_1`, `test_2`, `test_3`) come from one roughly 1,200 m² indoor warehouse. Two primary test walks (`test_1`, `test_2`) cannot establish population-level generalization across venues, users, or handset models; `test_3` is reported separately as an experimental trial.
- **Offline causal replay, not a deployed radio stack.** The experiment meters network-side 5G CIR snapshots from prerecorded files. It does not measure phone battery consumption, uplink airtime contention, scheduler signaling overhead, or on-device neural/EKF runtime latency.
- **Compute and network latency.** Primary replays assume zero processing and network transfer delay beyond the physical burst acquisition window (`t_last - t_first ≈ 190 ms` for `L = 20`). A `100 ms` delivery-delay sensitivity is reported separately to bound transport lag effects.
- **Vendor orientation preprocessing.** Smartphone quaternion outputs (`quat`, stored `xyzw`) come from undocumented handset sensor fusion and exhibit abrupt resets (`55` jumps `> 10°` in `10 ms` during training). The causal `20°` geodesic jump guard bridges these resets with gyroscope integration, but real carrying-pose shifts (e.g., around `t ≈ 1200 s` in training) remain true heading-bias events that require radio updates to correct.
- **Radio bank scope.** Following the protocol's no-unvalidated-refit rule, the locked bank and calibrator use only training quarters 1–3 (`1,352 s`, `5,407` entries per burst length), leaving the last quarter reserved for development selection. Zero-filled receiver profiles (`masked = false`) outperformed masked per-tap normalization on Q1–Q3 out-of-fold and Q4 closed-loop dev checks because receiver dropout carries spatial shadowing information and masking artificially lowers distances to `<4`-Rx bank entries.
- **Short-horizon counterfactual labeling.** The learned scheduler trains on a `2.0 s` open-loop gain proxy (`loss_skip - loss_action`) rather than full-block optimal control. A fixed per-snapshot penalty `λ` shapes greedy timing within a block even though every completed block spends the exact same total budget `B`.
- **Bootstrap interpretation.** Paired `30 s` moving-block bootstrap intervals capture within-walk temporal uncertainty on `test_1` and `test_2`; they are descriptive summaries and should not be read as population confidence intervals over unseen buildings or walkers.

## 2. Dataset Attribution & Licensing

Source dataset credit:

> A. Eidloth, J. Pirkl, M. Stahlke, J. N. Bauer, P. Karbownik and C. Mutschler, *IPIN2025 Challenge Track 7: Channel Impulse Responses*, Fraunhofer IIS, 2025. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- Original HDF5 recordings remain with Fraunhofer IIS and are excluded from version control and deliverable archives (`data/` is gitignored and stripped by `package_project.py`).
- Derived statistics, metrics tables, and figures in this repository are shared under CC BY-SA 4.0 in accordance with the dataset license.
- Original project source code is licensed under Apache-2.0 (`LICENSE`).
