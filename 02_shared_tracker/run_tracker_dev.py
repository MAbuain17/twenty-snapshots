"""Stage 02: calibrate motion/radio on training Q1-Q3 and run the Q4 development gate.

Never opens test_1.h5, test_2.h5, or test_3.h5.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from twenty.evaluate import detect_turn_events, score_replay
from twenty.filter import FilterParams
from twenty.io import MotionEvent, TruthTable, load_dataset
from twenty.motion import (
    MotionParams,
    MotionPreprocessor,
    fit_motion_calibration,
    gyro_step_rotmat,
    normalize_quat,
    quat_to_rotmat,
    wrap_angle,
)
from twenty.radio import RadioBank, RadioCalibrator
from twenty.replay import run_dense_replay


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_pickle(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _slice_events_by_time(events: list[MotionEvent], start_s: float, end_s: float) -> tuple[list[MotionEvent], int]:
    t_arr = np.array([e.t_s for e in events], dtype=np.float64)
    i0 = int(np.searchsorted(t_arr, start_s, side="left"))
    i1 = int(np.searchsorted(t_arr, end_s, side="left"))
    return events[i0:i1], i0


def _compute_heading_drift_bins(events: list[MotionEvent], truth: TruthTable, forward_axis: tuple[float, float, float]) -> list[dict[str, Any]]:
    """Measure heading stability across 150 s bins: raw quaternion vs SO(3) gyro-bridged."""
    n = len(events)
    fwd = np.asarray(forward_axis, dtype=np.float64)
    yaw_gyro = np.zeros(n, dtype=np.float64)
    yaw_quat = np.zeros(n, dtype=np.float64)

    q0 = events[0].quat
    q0_wxyz, _ = normalize_quat(np.array([q0[3], q0[0], q0[1], q0[2]], dtype=np.float64))
    R_g = quat_to_rotmat(q0_wxyz)
    v = R_g @ fwd
    yaw_gyro[0] = math.atan2(float(v[1]), float(v[0]))
    yaw_quat[0] = yaw_gyro[0]

    for i in range(1, n):
        ev = events[i]
        dt = max(0.0, ev.t_s - events[i - 1].t_s)
        R_g = gyro_step_rotmat(R_g, ev.rot, dt)
        vg = R_g @ fwd
        yaw_gyro[i] = math.atan2(float(vg[1]), float(vg[0]))

        qw = np.array([ev.quat[3], ev.quat[0], ev.quat[1], ev.quat[2]], dtype=np.float64)
        qu, qn = normalize_quat(qw)
        if abs(qn - 1.0) <= 0.05 and qn > 1e-6:
            Rq = quat_to_rotmat(qu)
            vq = Rq @ fwd
            yaw_quat[i] = math.atan2(float(vq[1]), float(vq[0]))
        else:
            yaw_quat[i] = yaw_quat[i - 1]

    bins: list[dict[str, Any]] = []
    t_s = np.array([e.t_s for e in events], dtype=np.float64)
    xy = truth.xy
    bin_w = 150.0
    t_start = 0.0
    while t_start < t_s[-1]:
        t_end = min(t_start + bin_w, float(t_s[-1]))
        dg: list[float] = []
        dq: list[float] = []
        tc = t_start
        while tc + 2.0 <= t_end:
            i0 = int(np.searchsorted(t_s, tc, side="left"))
            i1 = int(np.searchsorted(t_s, tc + 2.0, side="left"))
            im = int(np.searchsorted(t_s, tc + 1.0, side="left"))
            if i1 < n and im < n:
                dx = float(xy[i1, 0] - xy[i0, 0])
                dy = float(xy[i1, 1] - xy[i0, 1])
                if math.hypot(dx, dy) >= 1.5:
                    th = math.atan2(dy, dx)
                    dg.append(wrap_angle(th - float(yaw_gyro[im])))
                    dq.append(wrap_angle(th - float(yaw_quat[im])))
            tc += 1.0
        if dg:
            ag = np.asarray(dg)
            aq = np.asarray(dq)
            mg = math.atan2(float(np.mean(np.sin(ag))), float(np.mean(np.cos(ag))))
            mq = math.atan2(float(np.mean(np.sin(aq))), float(np.mean(np.cos(aq))))
            madg = float(np.median(np.abs(np.angle(np.exp(1j * (ag - mg))))))
            madq = float(np.median(np.abs(np.angle(np.exp(1j * (aq - mq))))))
            bins.append(
                {
                    "t_start_s": round(t_start, 1),
                    "t_end_s": round(t_end, 1),
                    "n_segments": len(dg),
                    "gyro_offset_deg": round(math.degrees(mg), 2),
                    "gyro_mad_deg": round(math.degrees(madg), 2),
                    "quat_offset_deg": round(math.degrees(mq), 2),
                    "quat_mad_deg": round(math.degrees(madq), 2),
                }
            )
        t_start += bin_w
    return bins


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path, default=Path("runs/dev"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    purge_s = float(cfg["radio"]["purge_s"])
    min_common_rx = int(cfg["radio"]["min_common_rx"])
    n_neighbors = int(cfg["radio"]["n_neighbors"])
    n_spread_bins = int(cfg["radio"]["n_spread_bins"])
    shrinkage = float(cfg["radio"]["shrinkage_pseudo_obs"])
    min_cov_eig = float(cfg["radio"]["min_cov_eig"])
    lengths = [1, 5, 10, 20]

    print("[Stage 02] Loading training.h5 ONLY (test files untouched)...")
    ds = load_dataset(args.data / "training.h5", "training")
    events_all = ds.make_motion_events()
    truth_all = ds.make_truth_table()
    arrs = ds.extract_training_arrays()

    dur_s = float(ds.t_s[-1])
    q4_start_s = 0.75 * dur_s
    q13_end_s = q4_start_s - purge_s
    print(f"[Stage 02] Training duration={dur_s:.2f}s | Q1-Q3 fit=[0, {q13_end_s:.2f}]s | Q4 dev=[{q4_start_s:.2f}, {dur_s:.2f}]s (purge={purge_s}s)")

    # Training-only reference centroid for initial failure fallback
    q13_mask = truth_all.t_s <= q13_end_s
    train_centroid = np.mean(truth_all.xy[q13_mask], axis=0).astype(np.float64)

    # Calibrate motion parameters on Q1..Q3 only
    events_q13, _ = _slice_events_by_time(events_all, 0.0, q13_end_s)
    truth_q13_t = truth_all.t_s[q13_mask]
    truth_q13_xy = truth_all.xy[q13_mask]

    print("[Stage 02] Calibrating motion (quat_order=xyzw, max_quat_step_deg=20.0) on Q1-Q3...")
    base_guarded = MotionParams(
        nominal_fs_hz=float(cfg["motion"]["nominal_fs_hz"]),
        bandpass_hz=tuple(cfg["motion"]["bandpass_hz"]),
        min_step_interval_s=float(cfg["motion"]["min_step_interval_s"]),
        quat_norm_tol=float(cfg["motion"]["quat_norm_tol"]),
        yaw_rate_window_s=float(cfg["motion"]["yaw_rate_window_s"]),
        quat_order="xyzw",
        max_quat_step_deg=20.0,
    )
    motion_params, motion_diag = fit_motion_calibration(events_q13, truth_q13_t, truth_q13_xy, base_guarded)
    print(
        f"  axis={motion_params.forward_axis} sign={motion_params.yaw_sign} "
        f"offset={math.degrees(motion_params.heading_offset_rad):+.2f}deg "
        f"steps={motion_diag['step_count']} stride_rmse={motion_diag['stride_rmse_m']:.4f}m "
        f"jumps={motion_diag['quat_jump_count']}"
    )

    print("[Stage 02] Calibrating unguarded raw-quat variant for comparison on Q4...")
    base_raw = MotionParams(**{**base_guarded.to_dict(), "max_quat_step_deg": None})
    motion_raw_params, motion_raw_diag = fit_motion_calibration(events_q13, truth_q13_t, truth_q13_xy, base_raw)

    print("[Stage 02] Computing heading drift diagnostic bins (raw quat vs gyro-bridged)...")
    drift_bins = _compute_heading_drift_bins(events_all, truth_all, motion_params.forward_axis)

    # Build forward-acquired RadioBanks strictly on Q1..Q3 (excluding [q4_start_s - purge_s, end])
    print("[Stage 02] Building forward-acquired RadioBanks on Q1-Q3 (masked=True)...")
    q_times_q13 = np.arange(0.25, q13_end_s - 0.25, 0.25, dtype=np.float64)
    banks_masked: dict[int, RadioBank] = {}
    for L in lengths:
        banks_masked[L] = RadioBank.from_training_arrays(
            t_us=arrs["t_us"],
            t_s=arrs["t_s"],
            cir=arrs["cir"],
            xy=arrs["reference"],
            length=L,
            query_times_s=q_times_q13,
            window_us=250_000,
            masked=True,
            min_valid_rx=min_common_rx,
        )
        print(f"  L={L:2d}: {len(banks_masked[L].t_s)} bank entries")

    print("[Stage 02] Fitting OOF RadioCalibrator on Q1-Q3 (3 inner blocks, 10s purge)...")
    cal_masked = RadioCalibrator.fit_oof(
        banks_masked,
        n_blocks=3,
        purge_s=purge_s,
        n_neighbors=n_neighbors,
        min_common_rx=min_common_rx,
        n_spread_bins=n_spread_bins,
        shrinkage=shrinkage,
        min_eig=min_cov_eig,
    )
    for L in lengths:
        evals = [float(np.linalg.eigvalsh(c).min()) for c in cal_masked.cov_by_bin[L]]
        errs = np.linalg.norm(cal_masked.oof_residuals[L], axis=1)
        print(
            f"  L={L:2d}: OOF med={np.median(errs):.2f}m p95={np.quantile(errs, 0.95):.2f}m "
            f"counts={cal_masked.support_counts[L]} min_eig={min(evals):.3f}"
        )

    # Also build unmasked (zero-filled pilot rule) sensitivity bank for L=5, 20
    banks_unmasked: dict[int, RadioBank] = {}
    for L in (5, 20):
        banks_unmasked[L] = RadioBank.from_training_arrays(
            t_us=arrs["t_us"],
            t_s=arrs["t_s"],
            cir=arrs["cir"],
            xy=arrs["reference"],
            length=L,
            query_times_s=q_times_q13,
            window_us=250_000,
            masked=False,
            min_valid_rx=1,
        )
    cal_unmasked = RadioCalibrator.fit_oof(
        banks_unmasked, n_blocks=3, purge_s=purge_s, n_neighbors=n_neighbors, min_common_rx=1, n_spread_bins=n_spread_bins, shrinkage=shrinkage, min_eig=min_cov_eig
    )

    # Slice Q4 development walk cleanly (fresh clock, fresh radio reader, zero state carryover)
    events_q4, q4_idx0 = _slice_events_by_time(events_all, q4_start_s, dur_s + 1.0)
    t_s_q4_abs = ds.t_s[q4_idx0:]
    t_s_q4_rel = t_s_q4_abs - t_s_q4_abs[0]
    t_us_q4_rel = np.rint(t_s_q4_rel * 1_000_000.0).astype(np.int64)
    events_q4_rel = [
        MotionEvent(idx=k, t_us=int(t_us_q4_rel[k]), t_s=float(t_s_q4_rel[k]), acc=e.acc, rot=e.rot, mag=e.mag, quat=e.quat)
        for k, e in enumerate(events_q4)
    ]
    from twenty.io import MeteredRadioReader
    cir_q4 = arrs["cir"][q4_idx0:]
    truth_q4 = TruthTable(t_us_q4_rel, t_s_q4_rel, arrs["reference"][q4_idx0:])
    turns_q4 = detect_turn_events(truth_q4)

    fcfg = cfg["filter"]
    base_filter = FilterParams(
        init_heading_std_deg=float(fcfg["init_heading_std_deg"]),
        init_stride_std=float(fcfg["init_stride_std"]),
        mahalanobis_gate_chi2=float(fcfg["mahalanobis_gate_chi2"]),
        fixed_gain=float(fcfg["fixed_gain"]),
        q_pos_per_s=float(fcfg["q_pos_per_s"]),
        q_bias_per_s=float(fcfg["q_bias_per_s"]),
        q_stride_per_s=float(fcfg["q_stride_per_s"]),
        q_bias_per_step=float(fcfg["q_bias_per_step"]),
        q_stride_per_step=float(fcfg["q_stride_per_step"]),
        recovery_max_rejects=0,
        recovery_pos_infl_m2=0.0,
    )

    # Run Development Gate on Q4
    print("\n[Stage 02] Running Q4 Development Gate (inertial vs radio-only vs dense fusion)...")
    gate_results: dict[str, dict[str, Any]] = {}
    gate_tracks: dict[str, np.ndarray] = {}

    def eval_dense(label: str, mode: str, L: int, mp: MotionParams, fp: FilterParams, banks_d: dict[int, RadioBank], cal_d: RadioCalibrator) -> dict[str, Any]:
        rr = MeteredRadioReader(t_us_q4_rel, t_s_q4_rel, cir_q4)
        res = run_dense_replay(
            walk="train_q4_dev",
            events=events_q4_rel,
            radio_reader=rr,
            banks=banks_d,
            calibrator=cal_d,
            motion_params=mp,
            filter_params=fp,
            mode=mode,
            burst_length=L,
            fallback_init_xy=train_centroid,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx if banks_d[L].masked else 1,
        )
        metrics, errs, ref_xy, valid = score_replay(res, truth_q4, turn_events=turns_q4)
        metrics["label"] = label
        metrics["mode"] = mode
        metrics["burst_length"] = L
        gate_results[label] = metrics
        gate_tracks[f"{label}_t"] = res.track_log["t_s"]
        gate_tracks[f"{label}_xy"] = np.column_stack([res.track_log["x"], res.track_log["y"]])
        gate_tracks[f"{label}_err"] = errs
        if "ref_xy" not in gate_tracks:
            gate_tracks["ref_xy"] = ref_xy
            gate_tracks["ref_valid"] = valid
            gate_tracks["ref_t"] = res.track_log["t_s"]
        print(
            f"  {label:28s} | med={metrics['median_m']:5.2f}m p95={metrics['p95_m']:5.2f}m "
            f">3m={metrics['pct_over_3m']:5.1f}% acc={metrics['n_fixes_accepted']:4d} "
            f"rej={metrics['n_fixes_rejected']:4d} harm={metrics['n_harmful_updates']:3d}"
        )
        return metrics

    eval_dense("inertial_only_gyro", "inertial_only", 20, motion_params, base_filter, banks_masked, cal_masked)
    eval_dense("inertial_only_rawquat", "inertial_only", 20, motion_raw_params, base_filter, banks_masked, cal_masked)
    for L in (1, 5, 20):
        eval_dense(f"radio_only_L{L}", "radio_only", L, motion_params, base_filter, banks_masked, cal_masked)
        eval_dense(f"dense_fusion_gyro_L{L}", "dense_fusion", L, motion_params, base_filter, banks_masked, cal_masked)
    eval_dense("dense_fusion_rawquat_L5", "dense_fusion", 5, motion_raw_params, base_filter, banks_masked, cal_masked)
    eval_dense("dense_fusion_unmasked_L5", "dense_fusion", 5, motion_params, base_filter, banks_unmasked, cal_unmasked)

    # Check recovery hook (sustained gate rejection) on gyro L=5
    rec_filter = FilterParams(**{**base_filter.to_dict(), "recovery_max_rejects": 5, "recovery_pos_infl_m2": 16.0})
    eval_dense("dense_fusion_gyro_L5_rec5", "dense_fusion", 5, motion_params, rec_filter, banks_masked, cal_masked)

    # Decide best shared tracker config strictly from Q4 dev gate
    best_gyro_p95 = gate_results["dense_fusion_gyro_L5"]["p95_m"]
    best_raw_p95 = gate_results["dense_fusion_rawquat_L5"]["p95_m"]
    rec_p95 = gate_results["dense_fusion_gyro_L5_rec5"]["p95_m"]
    inertial_p95 = min(gate_results["inertial_only_gyro"]["p95_m"], gate_results["inertial_only_rawquat"]["p95_m"])
    radio_p95 = gate_results["radio_only_L5"]["p95_m"]

    chosen_motion = motion_params if best_gyro_p95 <= best_raw_p95 else motion_raw_params
    chosen_filter = rec_filter if rec_p95 < best_gyro_p95 - 0.1 else base_filter
    gate_passed = gate_results["dense_fusion_gyro_L5"]["p95_m"] < min(inertial_p95, radio_p95) or rec_p95 < min(inertial_p95, radio_p95)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "training_duration_s": round(dur_s, 2),
        "q13_end_s": round(q13_end_s, 2),
        "q4_start_s": round(q4_start_s, 2),
        "purge_s": purge_s,
        "train_centroid": train_centroid.tolist(),
        "motion_params_gyro": motion_params.to_dict(),
        "motion_diag_gyro": motion_diag,
        "motion_params_rawquat": motion_raw_params.to_dict(),
        "motion_diag_rawquat": motion_raw_diag,
        "chosen_motion_params": chosen_motion.to_dict(),
        "chosen_filter_params": chosen_filter.to_dict(),
        "heading_drift_bins": drift_bins,
        "radio_oof_summary": {
            str(L): {
                "n_bank": int(len(banks_masked[L].t_s)),
                "oof_median_m": float(np.median(np.linalg.norm(cal_masked.oof_residuals[L], axis=1))),
                "oof_p95_m": float(np.quantile(np.linalg.norm(cal_masked.oof_residuals[L], axis=1), 0.95)),
                "bin_edges": cal_masked.bin_edges[L],
                "support_counts": cal_masked.support_counts[L],
            }
            for L in lengths
        },
        "q4_gate": gate_results,
        "dev_gate_passed": bool(gate_passed),
    }

    _atomic_json(out_dir / "tracker_dev.json", summary)
    np.savez_compressed(out_dir / "q4_gate_tracks.npz", **gate_tracks)
    _atomic_pickle(
        out_dir / "dev_calibration.pkl",
        {
            "train_centroid": train_centroid,
            "motion_params": chosen_motion,
            "filter_params": chosen_filter,
            "banks_masked": banks_masked,
            "calibrator_masked": cal_masked,
            "banks_unmasked": banks_unmasked,
            "calibrator_unmasked": cal_unmasked,
            "q13_end_s": q13_end_s,
            "q4_start_s": q4_start_s,
            "purge_s": purge_s,
        },
    )
    print(f"\n[Stage 02] DONE in {summary['elapsed_s']:.1f}s | dev_gate_passed={gate_passed}")
    print(f"  Saved {out_dir / 'tracker_dev.json'} and {out_dir / 'dev_calibration.pkl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
