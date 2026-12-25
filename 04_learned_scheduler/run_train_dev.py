"""Stage 04a: generate blocked Q1-Q3 counterfactual branch labels, fit HistGBR, tune lambda on Q4 dev.

Runs the three blocked training folds in parallel across worker processes and caches
each fold under runs/dev/branch_fold_*.csv.gz. Never opens test_1.h5, test_2.h5, or test_3.h5.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from twenty.evaluate import detect_turn_events, score_replay
from twenty.io import MeteredRadioReader, MotionEvent, TruthTable, load_dataset
from twenty.learn import (
    candidate_lambdas,
    fit_gain_model,
    generate_branch_dataset,
)
from twenty.motion import MotionParams, fit_motion_calibration
from twenty.policies import (
    LearnedSchedulerPolicy,
    LengthOnlyPolicy,
    MotionTriggerPolicy,
    PeriodicPolicy,
    RandomBurstPolicy,
)
from twenty.radio import RadioBank, RadioCalibrator
from twenty.replay import precompute_motion, run_replay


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
    return events_rel, t_us_rel, t_s_rel, cir_sub, truth_sub, i0, i1


def _run_one_fold(args_tuple: tuple) -> tuple[int, str, int, int, float]:
    (
        fold_idx, f_start, f_end, q13_end_s, purge_s, data_path_str, dev_dir_str,
        motion_params_dict, filter_params_dict, cfg, hist_motion_thr,
    ) = args_tuple
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    out_csv = Path(dev_dir_str) / f"branch_fold_{fold_idx}.csv.gz"
    if out_csv.exists():
        df_cached = pd.read_csv(out_csv)
        return fold_idx, str(out_csv), len(df_cached), int(df_cached["state_id"].nunique()), float(df_cached["gain"].mean())

    from twenty.filter import FilterParams
    motion_params_full = MotionParams.from_dict(motion_params_dict)
    filter_params = FilterParams.from_dict(filter_params_dict)
    radio_masked = bool(cfg["radio"]["masked"])
    n_neighbors = int(cfg["radio"]["n_neighbors"])
    min_common_rx = int(cfg["radio"]["min_common_rx"]) if radio_masked else 1
    n_spread_bins = int(cfg["radio"]["n_spread_bins"])
    shrinkage = float(cfg["radio"]["shrinkage_pseudo_obs"])
    min_cov_eig = float(cfg["radio"]["min_cov_eig"])
    B = int(cfg["budgets"]["primary"])
    lcfg = cfg["learning"]
    lengths = (1, 5, 10, 20)

    ds = load_dataset(Path(data_path_str), "training")
    events_all = ds.make_motion_events()
    arrs = ds.extract_training_arrays()
    truth_all = ds.make_truth_table()

    def _exclude_fn(end_t_s: np.ndarray) -> np.ndarray:
        return ((end_t_s >= f_start - purge_s) & (end_t_s <= f_end + purge_s)) | (end_t_s > q13_end_s)

    q_times = np.arange(0.25, q13_end_s - 0.25, 0.25, dtype=np.float64)
    fold_banks: dict[int, RadioBank] = {}
    for L in lengths:
        fold_banks[L] = RadioBank.from_training_arrays(
            t_us=arrs["t_us"],
            t_s=arrs["t_s"],
            cir=arrs["cir"],
            xy=arrs["reference"],
            length=L,
            query_times_s=q_times,
            window_us=250_000,
            masked=radio_masked,
            min_valid_rx=min_common_rx,
            exclude_mask_fn=_exclude_fn,
        )
    fold_cal = RadioCalibrator.fit_oof(
        fold_banks,
        n_blocks=2,
        purge_s=purge_s,
        n_neighbors=n_neighbors,
        min_common_rx=min_common_rx,
        n_spread_bins=n_spread_bins,
        shrinkage=shrinkage,
        min_eig=min_cov_eig,
    )

    fit_mask = ((truth_all.t_s < f_start - purge_s) | (truth_all.t_s > f_end + purge_s)) & (truth_all.t_s <= q13_end_s)
    ev_fit = [e for e, ok in zip(events_all, fit_mask) if ok]
    base_mp = MotionParams(**{**motion_params_full.to_dict(), "heading_offset_rad": 0.0})
    fold_mp, _ = fit_motion_calibration(
        ev_fit,
        truth_all.t_s[fit_mask],
        truth_all.xy[fit_mask],
        base_mp,
        heading_candidates=[(motion_params_full.forward_axis, motion_params_full.yaw_sign)],
    )
    fold_centroid = np.mean(truth_all.xy[fit_mask], axis=0).astype(np.float64)

    v_start = f_start + (purge_s if fold_idx > 0 else 0.0)
    v_end = f_end - (purge_s if fold_idx < 2 else 0.0)
    ev_val, tus_val, ts_val, cir_val, truth_val, _, _ = _slice_walk(arrs, events_all, v_start, v_end)
    rr_val = MeteredRadioReader(tus_val, ts_val, cir_val)
    mc_val = precompute_motion(ev_val, fold_mp)

    hist_policies = [
        PeriodicPolicy(B, 5, phase=0),
        PeriodicPolicy(B, 10, phase=0),
        PeriodicPolicy(B, 1, phase=0),
        RandomBurstPolicy(B, 5, seed=200 + fold_idx),
        MotionTriggerPolicy(hist_motion_thr, burst_length=5, actions=(0, 5)),
    ]
    df_fold = generate_branch_dataset(
        fold_specs=[
            {
                "fold": fold_idx,
                "events": ev_val,
                "radio_reader": rr_val,
                "truth": truth_val,
                "banks": fold_banks,
                "calibrator": fold_cal,
                "motion_params": fold_mp,
                "filter_params": filter_params,
                "fallback_init_xy": fold_centroid,
                "val_start_s": 0.25,
                "val_end_s": float(ts_val[-1]),
                "motion_cache": mc_val,
            }
        ],
        candidate_actions=tuple(lengths),
        budget=B,
        horizon_s=float(lcfg["branch_horizon_s"]),
        sample_step_slots=int(lcfg["sample_step_slots"]),
        n_neighbors=n_neighbors,
        min_common_rx=min_common_rx,
        history_policies=hist_policies,
        seed=int(cfg["seed"]),
    )
    # Offset state_id per fold so combined dataset has globally unique state_id
    df_fold["state_id"] = df_fold["state_id"].astype(np.int64) + fold_idx * 100_000
    tmp = out_csv.with_suffix(".gz.tmp")
    df_fold.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(out_csv)
    return fold_idx, str(out_csv), len(df_fold), int(df_fold["state_id"].nunique()), float(df_fold["gain"].mean())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--dev-dir", type=Path, default=Path("runs/dev"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cal_blob = pickle.loads((args.dev_dir / "dev_calibration.pkl").read_bytes())
    base_dev = json.loads((args.dev_dir / "baselines_dev.json").read_text(encoding="utf-8"))

    motion_params_full = cal_blob["motion_params"]
    filter_params = cal_blob["filter_params"]
    radio_masked = bool(cfg["radio"]["masked"])
    banks_q13 = cal_blob.get("banks_primary", cal_blob["banks_masked"] if radio_masked else cal_blob["banks_unmasked"])
    cal_q13 = cal_blob.get("calibrator_primary", cal_blob["calibrator_masked"] if radio_masked else cal_blob["calibrator_unmasked"])
    centroid = cal_blob["train_centroid"]
    q13_end_s = float(cal_blob["q13_end_s"])
    q4_start_s = float(cal_blob["q4_start_s"])
    purge_s = float(cfg["radio"]["purge_s"])
    n_neighbors = int(cfg["radio"]["n_neighbors"])
    min_common_rx = int(cfg["radio"]["min_common_rx"]) if radio_masked else 1
    B = int(cfg["budgets"]["primary"])
    lcfg = cfg["learning"]
    lengths = (1, 5, 10, 20)
    hist_motion_thr = float(base_dev["motion_thresholds"]["75"])
    fold_bounds = np.linspace(0.0, q13_end_s, 4)

    print(f"[Stage 04a] Running 3 blocked Q1-Q3 folds in parallel (purge={purge_s}s)...", flush=True)
    jobs = [
        (
            fold_idx, float(fold_bounds[fold_idx]), float(fold_bounds[fold_idx + 1]),
            q13_end_s, purge_s, str(args.data / "training.h5"), str(args.dev_dir),
            motion_params_full.to_dict(), filter_params.to_dict(), cfg, hist_motion_thr,
        )
        for fold_idx in range(3)
    ]
    fold_paths: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for fold_idx, path_str, n_rows, n_states, mean_gain in sorted(ex.map(_run_one_fold, jobs)):
            print(f"  Fold {fold_idx}: {n_rows} rows ({n_states} unique states), gain mean={mean_gain:.3f} m·s -> {path_str}", flush=True)
            fold_paths.append(path_str)

    df = pd.concat([pd.read_csv(p) for p in fold_paths], ignore_index=True)
    df.to_csv(args.dev_dir / "branch_dataset.csv.gz", index=False, compression="gzip")
    print(f"[Stage 04a] Combined branch dataset: {len(df)} rows, {df['state_id'].nunique()} unique states", flush=True)

    # Fit HistGBR models for full, no_motion, and no_radio
    models: dict[str, Any] = {}
    for mode in ("full", "no_motion", "no_radio"):
        models[mode] = fit_gain_model(
            df,
            feature_mode=mode,
            max_depth=int(lcfg["max_depth"]),
            learning_rate=float(lcfg["learning_rate"]),
            max_iter=int(lcfg["max_iter"]),
            min_samples_leaf=int(lcfg["min_samples_leaf"]),
            early_stopping=bool(lcfg["early_stopping"]),
            random_state=int(cfg["seed"]),
        )
        print(f"  Fitted HistGBR [{mode}]", flush=True)

    lambdas = candidate_lambdas(df, models["full"], feature_mode="full")
    print(f"[Stage 04a] Candidate lambdas (m·s/snapshot): {[round(x, 4) for x in lambdas]}", flush=True)

    # Closed-loop Q4 development evaluation
    ds = load_dataset(args.data / "training.h5", "training")
    events_all = ds.make_motion_events()
    arrs = ds.extract_training_arrays()
    ev_q4, tus_q4, ts_q4, cir_q4, truth_q4, _, _ = _slice_walk(arrs, events_all, q4_start_s, float(ds.t_s[-1]) + 1.0)
    turns_q4 = detect_turn_events(truth_q4)
    mc_q4 = precompute_motion(ev_q4, motion_params_full)

    def eval_q4(policy) -> dict[str, Any]:
        rr = MeteredRadioReader(tus_q4, ts_q4, cir_q4)
        res = run_replay(
            walk="train_q4_dev",
            events=ev_q4,
            radio_reader=rr,
            banks=banks_q13,
            calibrator=cal_q13,
            motion_params=motion_params_full,
            filter_params=filter_params,
            policy=policy,
            budget=B,
            fallback_init_xy=centroid,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx,
            motion_cache=mc_q4,
        )
        m, _, _, _ = score_replay(res, truth_q4, turn_events=turns_q4)
        return m

    lambda_results: list[dict[str, Any]] = []
    print("\n[Stage 04a] Closed-loop Q4 lambda sweep (full model):", flush=True)
    for lam in lambdas:
        pol = LearnedSchedulerPolicy(models["full"], lam=lam, actions=(0, 1, 5, 10, 20), feature_mode="full", name=f"learned_lam_{lam:.4f}")
        m = eval_q4(pol)
        lambda_results.append({"lambda": float(lam), **m})
        print(f"  lam={lam:7.4f} | p95={m['p95_m']:5.2f}m med={m['median_m']:5.2f}m >3m={m['pct_over_3m']:5.1f}% forced={m['n_forced']} harm={m['n_harmful_updates']}", flush=True)

    best_entry = min(lambda_results, key=lambda r: r["p95_m"])
    best_lam = float(best_entry["lambda"])

    print(f"\n[Stage 04a] Ablations & controls on Q4 at selected lambda={best_lam:.4f}:", flush=True)
    ablations: dict[str, dict[str, Any]] = {}
    for label, pol in [
        ("learned_full", LearnedSchedulerPolicy(models["full"], lam=best_lam, actions=(0, 1, 5, 10, 20), feature_mode="full", name="learned_full")),
        ("learned_timing_only", LearnedSchedulerPolicy(models["full"], lam=best_lam, actions=(0, 5), feature_mode="full", name="learned_timing_only")),
        ("learned_length_only", LengthOnlyPolicy(models["full"], total=B, lam=best_lam, feature_mode="full")),
        ("learned_no_motion", LearnedSchedulerPolicy(models["no_motion"], lam=best_lam, actions=(0, 1, 5, 10, 20), feature_mode="no_motion", name="learned_no_motion")),
        ("learned_no_radio", LearnedSchedulerPolicy(models["no_radio"], lam=best_lam, actions=(0, 1, 5, 10, 20), feature_mode="no_radio", name="learned_no_radio")),
    ]:
        m = eval_q4(pol)
        ablations[label] = m
        print(f"  {label:24s} | p95={m['p95_m']:5.2f}m med={m['median_m']:5.2f}m >3m={m['pct_over_3m']:5.1f}% forced={m['n_forced']}", flush=True)

    pos_gain_pct = float(100.0 * (df["gain"] > 0).mean())
    neg_gain_pct = float(100.0 * (df["gain"] < 0).mean())
    by_L = {
        str(L): {
            "count": int((df["action"] == L).sum()),
            "mean_gain": float(df.loc[df["action"] == L, "gain"].mean()),
            "median_gain": float(df.loc[df["action"] == L, "gain"].median()),
            "pct_negative": float(100.0 * (df.loc[df["action"] == L, "gain"] < 0).mean()),
        }
        for L in lengths
    }

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "branch_rows": int(len(df)),
        "unique_states": int(df["state_id"].nunique()),
        "positive_gain_pct": round(pos_gain_pct, 2),
        "negative_gain_pct": round(neg_gain_pct, 2),
        "gain_by_length": by_L,
        "candidate_lambdas": [float(x) for x in lambdas],
        "selected_lambda": best_lam,
        "lambda_sweep_q4": lambda_results,
        "ablations_q4": ablations,
        "strongest_baseline_q4": base_dev["strongest_baseline"],
        "strongest_baseline_q4_p95": base_dev["metrics_q4"][base_dev["strongest_baseline"]]["p95_m"],
    }
    _atomic_pickle(args.dev_dir / "learned_models.pkl", {"models": models, "selected_lambda": best_lam, "lambdas": lambdas})
    _atomic_json(args.dev_dir / "learned_dev.json", summary)
    print(f"\n[Stage 04a] DONE in {summary['elapsed_s']:.1f}s | selected_lambda={best_lam:.4f} | learned_full Q4 p95={ablations['learned_full']['p95_m']:.2f}m vs baseline {summary['strongest_baseline_q4_p95']:.2f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
