"""Stage 03: equal-budget periodic, random, and trigger baselines on training Q4 dev.

Trigger thresholds are derived strictly from training Q1-Q3 history percentiles.
Never opens test_1.h5, test_2.h5, or test_3.h5.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from twenty.budget import periodic_phases
from twenty.evaluate import detect_turn_events, phase_average_metrics, score_replay
from twenty.io import MeteredRadioReader, MotionEvent, TruthTable, load_dataset
from twenty.policies import (
    CovarianceTriggerPolicy,
    InertialOnlyPolicy,
    MotionTriggerPolicy,
    PeriodicPolicy,
    RandomBurstPolicy,
    UnrestrictedRadioPolicy,
)
from twenty.replay import precompute_motion, run_replay


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _slice_walk(arrs: dict, events_all: list[MotionEvent], start_s: float, end_s: float):
    t_all = arrs["t_s"]
    i0 = int(np.searchsorted(t_all, start_s, side="left"))
    i1 = int(np.searchsorted(t_all, end_s, side="left"))
    t_s_rel = t_all[i0:i1] - t_all[i0]
    t_us_rel = np.rint(t_s_rel * 1_000_000.0).astype(np.int64)
    events_rel = [
        MotionEvent(idx=k, t_us=int(t_us_rel[k]), t_s=float(t_s_rel[k]), acc=e.acc, rot=e.rot, mag=e.mag, quat=e.quat)
        for k, e in enumerate(events_all[i0:i1])
    ]
    cir_sub = arrs["cir"][i0:i1]
    truth_sub = TruthTable(t_us_rel, t_s_rel, arrs["reference"][i0:i1])
    return events_rel, t_us_rel, t_s_rel, cir_sub, truth_sub


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--dev-dir", type=Path, default=Path("runs/dev"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cal_blob = pickle.loads((args.dev_dir / "dev_calibration.pkl").read_bytes())

    motion_params = cal_blob["motion_params"]
    filter_params = cal_blob["filter_params"]
    radio_masked = bool(cfg["radio"]["masked"])
    banks = cal_blob.get("banks_primary", cal_blob["banks_masked"] if radio_masked else cal_blob["banks_unmasked"])
    calibrator = cal_blob.get("calibrator_primary", cal_blob["calibrator_masked"] if radio_masked else cal_blob["calibrator_unmasked"])
    centroid = cal_blob["train_centroid"]
    q13_end_s = float(cal_blob["q13_end_s"])
    q4_start_s = float(cal_blob["q4_start_s"])

    ds = load_dataset(args.data / "training.h5", "training")
    events_all = ds.make_motion_events()
    arrs = ds.extract_training_arrays()

    ev_q13, tus_q13, ts_q13, cir_q13, _ = _slice_walk(arrs, events_all, 0.0, q13_end_s)
    ev_q4, tus_q4, ts_q4, cir_q4, truth_q4 = _slice_walk(arrs, events_all, q4_start_s, float(ds.t_s[-1]) + 1.0)
    turns_q4 = detect_turn_events(truth_q4)

    print("[Stage 03] Precomputing strictly causal motion caches (Q1-Q3 and Q4)...", flush=True)
    mc_q13 = precompute_motion(ev_q13, motion_params)
    mc_q4 = precompute_motion(ev_q4, motion_params)

    B = int(cfg["budgets"]["primary"])
    pcts = list(cfg["learning"]["trigger_percentiles"])
    seeds = list(cfg["random_policy_seeds"])
    n_neighbors = int(cfg["radio"]["n_neighbors"])
    min_common_rx = int(cfg["radio"]["min_common_rx"]) if radio_masked else 1
    fixed_gain = float(cfg["filter"]["fixed_gain"])

    # Compute trigger thresholds strictly from Q1..Q3 periodic history distributions
    print("[Stage 03] Sampling Q1-Q3 history distributions for motion/covariance trigger thresholds...", flush=True)
    yr_vals: list[float] = []
    cov_vals: list[float] = []
    for length in (5, 10):
        rr = MeteredRadioReader(tus_q13, ts_q13, cir_q13)
        res = run_replay(
            walk="train_q13_hist",
            events=ev_q13,
            radio_reader=rr,
            banks=banks,
            calibrator=calibrator,
            motion_params=motion_params,
            filter_params=filter_params,
            policy=PeriodicPolicy(B, length, phase=0),
            budget=B,
            fallback_init_xy=centroid,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx,
            motion_cache=mc_q13,
        )
        dec_ts = np.array([a["t_s"] for a in res.action_log], dtype=np.float64)
        cov_tr = np.interp(dec_ts, res.track_log["t_s"], res.track_log["p_trace"])
        cov_vals.extend(cov_tr.tolist())

    next_t = 0.25
    for ev, m_out in zip(ev_q13, mc_q13.outputs):
        if ev.t_s >= next_t:
            yr_vals.append(float(m_out.rms_yaw_rate_0p5s))
            next_t += 0.25

    motion_thresholds = {int(p): float(np.percentile(yr_vals, p)) for p in pcts}
    cov_thresholds = {int(p): float(np.percentile(cov_vals, p)) for p in pcts}
    print(f"  Motion thresholds (rad/s): { {k: round(v, 4) for k, v in motion_thresholds.items()} }", flush=True)
    print(f"  Cov trace thresholds (m2): { {k: round(v, 4) for k, v in cov_thresholds.items()} }", flush=True)

    def run_policy_q4(policy, fg: float | None = None, seed: int = 0) -> dict[str, Any]:
        rr = MeteredRadioReader(tus_q4, ts_q4, cir_q4)
        res = run_replay(
            walk="train_q4_dev",
            events=ev_q4,
            radio_reader=rr,
            banks=banks,
            calibrator=calibrator,
            motion_params=motion_params,
            filter_params=filter_params,
            policy=policy,
            budget=B,
            fallback_init_xy=centroid,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx,
            fixed_gain=fg,
            seed=seed,
            motion_cache=mc_q4,
        )
        m, _, _, _ = score_replay(res, truth_q4, turn_events=turns_q4)
        return m

    summary: dict[str, Any] = {}
    print(f"\n[Stage 03] Evaluating B={B} controls on Q4 development walk...")

    # Contextual references
    for name, pol in [("inertial_only", InertialOnlyPolicy()), ("unrestricted_L20", UnrestrictedRadioPolicy(20))]:
        m = run_policy_q4(pol)
        summary[name] = m
        print(f"  {name:28s} | p95={m['p95_m']:5.2f}m med={m['median_m']:5.2f}m >3m={m['pct_over_3m']:5.1f}% snap={m['charged_snapshots']}")

    # Phase-averaged periodic schedules
    periodic_scores: dict[str, dict[str, Any]] = {}
    for L in (1, 5, 10, 20):
        phases = periodic_phases(B, L)
        rows = [run_policy_q4(PeriodicPolicy(B, L, phase=ph)) for ph in phases]
        avg = phase_average_metrics(rows)
        key = f"periodic_{B // L}x{L}"
        summary[key] = avg
        periodic_scores[key] = avg
        print(f"  {key:28s} | p95={avg['p95_m']:5.2f}m med={avg['median_m']:5.2f}m >3m={avg['pct_over_3m']:5.1f}% phases={len(phases)} harm={avg['n_harmful_updates']:.1f}")

    # Random feasible timing (30 seeds, 4x5)
    rand_rows = [run_policy_q4(RandomBurstPolicy(B, 5, seed=s), seed=s) for s in seeds]
    summary["random_4x5"] = phase_average_metrics(rand_rows)
    print(f"  {'random_4x5':28s} | p95={summary['random_4x5']['p95_m']:5.2f}m med={summary['random_4x5']['median_m']:5.2f}m >3m={summary['random_4x5']['pct_over_3m']:5.1f}% seeds={len(seeds)}")

    # Motion trigger thresholds
    motion_scores: dict[int, dict[str, Any]] = {}
    for p, thr in motion_thresholds.items():
        m = run_policy_q4(MotionTriggerPolicy(thr, burst_length=5, actions=(0, 5)))
        key = f"motion_trigger_p{p}"
        summary[key] = m
        motion_scores[p] = m
        print(f"  {key:28s} | p95={m['p95_m']:5.2f}m med={m['median_m']:5.2f}m >3m={m['pct_over_3m']:5.1f}% forced={m['n_forced']}")

    # Covariance trigger thresholds
    cov_scores: dict[int, dict[str, Any]] = {}
    for p, thr in cov_thresholds.items():
        m = run_policy_q4(CovarianceTriggerPolicy(thr, burst_length=5, actions=(0, 5)))
        key = f"cov_trigger_p{p}"
        summary[key] = m
        cov_scores[p] = m
        print(f"  {key:28s} | p95={m['p95_m']:5.2f}m med={m['median_m']:5.2f}m >3m={m['pct_over_3m']:5.1f}% forced={m['n_forced']}")

    # Fixed-gain sensitivity (0.30) on periodic schedules
    fg_scores: dict[str, dict[str, Any]] = {}
    for L in (1, 5, 10, 20):
        phases = periodic_phases(B, L)
        rows = [run_policy_q4(PeriodicPolicy(B, L, phase=ph), fg=fixed_gain) for ph in phases]
        key = f"fixed_gain_periodic_{B // L}x{L}"
        fg_scores[key] = phase_average_metrics(rows)
    print(f"  Fixed-gain ({fixed_gain:.2f}) best periodic: {min((v['p95_m'], k) for k, v in fg_scores.items())}")

    best_periodic_key = min(periodic_scores, key=lambda k: periodic_scores[k]["p95_m"])
    best_motion_p = min(motion_scores, key=lambda k: motion_scores[k]["p95_m"])
    best_cov_p = min(cov_scores, key=lambda k: cov_scores[k]["p95_m"])
    heuristic_candidates = {
        f"motion_trigger_p{best_motion_p}": motion_scores[best_motion_p]["p95_m"],
        f"cov_trigger_p{best_cov_p}": cov_scores[best_cov_p]["p95_m"],
    }
    best_heuristic_key = min(heuristic_candidates, key=heuristic_candidates.get)
    strongest_baseline_key = (
        best_periodic_key
        if periodic_scores[best_periodic_key]["p95_m"] <= heuristic_candidates[best_heuristic_key]
        else best_heuristic_key
    )

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "budget": B,
        "motion_thresholds": motion_thresholds,
        "cov_thresholds": cov_thresholds,
        "best_periodic": best_periodic_key,
        "best_motion_percentile": best_motion_p,
        "best_cov_percentile": best_cov_p,
        "best_heuristic": best_heuristic_key,
        "strongest_baseline": strongest_baseline_key,
        "metrics_q4": summary,
        "fixed_gain_q4": fg_scores,
    }
    _atomic_json(args.dev_dir / "baselines_dev.json", out)
    print(f"\n[Stage 03] DONE in {out['elapsed_s']:.1f}s | strongest_baseline={strongest_baseline_key} (p95={summary[strongest_baseline_key]['p95_m']:.2f}m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
