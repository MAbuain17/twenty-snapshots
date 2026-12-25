"""Stage 04c: locked evaluation on test_1, test_2 (primary pair), and test_3 (separate).

Refuses to run if any frozen artefact or source file hash disagrees with manifest.json.
Uses 4 worker processes across independent replay jobs for fast deterministic execution.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from twenty.budget import periodic_phases
from twenty.evaluate import (
    detect_turn_events,
    phase_average_metrics,
    score_replay,
)
from twenty.paired_inputs import checked_bootstrap
from twenty.io import load_dataset
from twenty.policies import (
    CovarianceTriggerPolicy,
    InertialOnlyPolicy,
    LearnedSchedulerPolicy,
    LengthOnlyPolicy,
    MotionTriggerPolicy,
    PeriodicPolicy,
    RandomBurstPolicy,
    UnrestrictedRadioPolicy,
)
from twenty.replay import precompute_motion, run_replay


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(locked_dir: Path, config_path: Path) -> dict[str, Any]:
    manifest = json.loads((locked_dir / "manifest.json").read_text(encoding="utf-8"))
    bundle_path = locked_dir / "frozen_bundle.pkl"
    if _sha256(bundle_path) != manifest["frozen_bundle_sha256"]:
        raise RuntimeError("frozen_bundle.pkl SHA-256 mismatch against manifest.json")
    if config_path.exists() and _sha256(config_path) != manifest["config_sha256"]:
        raise RuntimeError("Config file SHA-256 mismatch against manifest.json")
    for src_path_str, exp_hex in manifest["source_sha256"].items():
        p = Path(src_path_str)
        if not p.exists() or _sha256(p) != exp_hex:
            raise RuntimeError(f"Source file hash mismatch for {p}")
    return manifest


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# Per-worker shared read-only state (avoids re-pickling large arrays per job)
_WORKER_CTX: dict[str, Any] = {}


def _init_worker(data_dir_str: str, walk: str, bundle_path_str: str) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    bundle = pickle.loads(Path(bundle_path_str).read_bytes())
    ds = load_dataset(Path(data_dir_str) / f"{walk}.h5", walk)
    events = ds.make_motion_events()
    truth = ds.make_truth_table()
    turns = detect_turn_events(truth)
    mc = precompute_motion(events, bundle["motion_params"])
    _WORKER_CTX.clear()
    _WORKER_CTX.update(bundle=bundle, ds=ds, events=events, truth=truth, turns=turns, mc=mc)


def _build_policy(kind: str, bundle: dict, budget: int, param: Any = None):
    cfg = bundle["config"]
    models = bundle["models"]
    lam = float(bundle["selected_lambda"])
    motion_thr = float(bundle["motion_thresholds"][int(bundle["best_motion_percentile"])])
    cov_thr = float(bundle["cov_thresholds"][int(bundle["best_cov_percentile"])])
    if kind == "inertial":
        return InertialOnlyPolicy()
    if kind == "unrestricted":
        return UnrestrictedRadioPolicy(int(param))
    if kind == "periodic":
        L_val, ph = param
        return PeriodicPolicy(budget, int(L_val), phase=int(ph))
    if kind == "random":
        L_val, seed = param
        return RandomBurstPolicy(budget, int(L_val), seed=int(seed))
    if kind == "motion_trigger":
        trig_L = int(param)
        return MotionTriggerPolicy(motion_thr, burst_length=trig_L, actions=(0, trig_L))
    if kind == "cov_trigger":
        trig_L = int(param)
        return CovarianceTriggerPolicy(cov_thr, burst_length=trig_L, actions=(0, trig_L))
    if kind == "learned":
        mode, actions, name = param
        return LearnedSchedulerPolicy(models[mode], lam=lam, actions=tuple(actions), feature_mode=mode, name=name)
    if kind == "length_only":
        return LengthOnlyPolicy(models["full"], total=budget, lam=lam, feature_mode="full")
    raise ValueError(f"Unknown policy kind: {kind}")


def _exec_job(job: dict[str, Any]) -> dict[str, Any]:
    bundle = _WORKER_CTX["bundle"]
    ds = _WORKER_CTX["ds"]
    events = _WORKER_CTX["events"]
    truth = _WORKER_CTX["truth"]
    turns = _WORKER_CTX["turns"]
    mc = _WORKER_CTX["mc"]
    cfg = bundle["config"]
    radio_masked = bool(bundle.get("radio_masked", cfg["radio"]["masked"]))
    banks = bundle.get("banks_primary", bundle.get("banks_masked"))
    calibrator = bundle.get("calibrator_primary", bundle.get("calibrator_masked"))
    min_common_rx = int(cfg["radio"]["min_common_rx"]) if radio_masked else 1

    policy = _build_policy(job["kind"], bundle, int(job["budget"]), job.get("param"))
    rr = ds.make_radio_reader()
    res = run_replay(
        walk=ds.name,
        events=events,
        radio_reader=rr,
        banks=banks,
        calibrator=calibrator,
        motion_params=bundle["motion_params"],
        filter_params=bundle["filter_params"],
        policy=policy,
        budget=int(job["budget"]),
        fallback_init_xy=bundle["train_centroid"],
        n_neighbors=int(cfg["radio"]["n_neighbors"]),
        min_common_rx=min_common_rx,
        block_offset_s=float(job["block_offset_s"]),
        delivery_delay_s=float(job["delivery_delay_s"]),
        fixed_gain=job["fg"],
        phase=int(job["phase"]),
        seed=int(job["seed"]),
        motion_cache=mc,
    )
    for row in res.action_log:
        row["method"] = job["method"]
    metrics, errs, _ref_xy, valid = score_replay(res, truth, turn_events=turns)
    metrics.update(
        walk=ds.name,
        method=job["method"],
        phase=int(job["phase"]),
        seed=int(job["seed"]),
        budget=int(job["budget"]),
        block_offset_s=float(job["block_offset_s"]),
        delivery_delay_s=float(job["delivery_delay_s"]),
        fixed_gain=-1.0 if job["fg"] is None else float(job["fg"]),
    )
    out: dict[str, Any] = {
        "group_key": job["group_key"],
        "method": job["method"],
        "budget": int(job["budget"]),
        "block_offset_s": float(job["block_offset_s"]),
        "delivery_delay_s": float(job["delivery_delay_s"]),
        "fg": -1.0 if job["fg"] is None else float(job["fg"]),
        "is_avg_group": bool(job["is_avg_group"]),
        "store_primary_err": bool(job["store_primary_err"]),
        "metrics": metrics,
        "errs": errs if job["store_primary_err"] else None,
        "valid": valid if job["store_primary_err"] and job["method"] == "inertial_only" else None,
        "action_log": res.action_log if job["store_full_logs"] else None,
        "track_log": res.track_log if job["store_full_logs"] else None,
    }
    return out


def _build_jobs_for_walk(walk: str, bundle: dict) -> list[dict[str, Any]]:
    cfg = bundle["config"]
    B = int(cfg["budgets"]["primary"])
    seeds = list(cfg["random_policy_seeds"])
    fixed_gain = float(cfg["filter"]["fixed_gain"])
    strongest_baseline = str(bundle["strongest_baseline"])
    mpct = int(bundle["best_motion_percentile"])
    cpct = int(bundle["best_cov_percentile"])
    jobs: list[dict[str, Any]] = []

    def add(group_key, method, kind, param, budget=B, phase=0, seed=0, off=0.0, delay=0.0, fg=None, avg=False, store_err=False, store_logs=False):
        jobs.append({
            "group_key": group_key, "method": method, "kind": kind, "param": param,
            "budget": budget, "phase": phase, "seed": seed, "block_offset_s": off,
            "delivery_delay_s": delay, "fg": fg, "is_avg_group": avg,
            "store_primary_err": store_err, "store_full_logs": store_logs,
        })

    # Contextual references
    add("inertial_only", "inertial_only", "inertial", None, store_err=True, store_logs=True)
    add("unrestricted_L20", "unrestricted_L20", "unrestricted", 20, store_err=True, store_logs=True)

    # Periodic phase-averaged (B=20)
    for L in (1, 5, 10, 20):
        m = f"periodic_{B // L}x{L}"
        for ph in periodic_phases(B, L):
            add(m, m, "periodic", (L, ph), phase=ph, avg=True, store_err=True, store_logs=(ph == 0))

    # Random 4x5 (30 seeds)
    for s in seeds:
        add("random_4x5", "random_4x5", "random", (5, s), seed=s, avg=True, store_err=True, store_logs=(s == seeds[0]))

    # Triggers, learned scheduler, controls, ablations
    add(f"motion_trigger_p{mpct}", f"motion_trigger_p{mpct}", "motion_trigger", 5, store_err=True, store_logs=True)
    add(f"cov_trigger_p{cpct}", f"cov_trigger_p{cpct}", "cov_trigger", 5, store_err=True, store_logs=True)
    add("learned_full", "learned_full", "learned", ("full", (0, 1, 5, 10, 20), "learned_full"), store_err=True, store_logs=True)
    add("learned_timing_only", "learned_timing_only", "learned", ("full", (0, 5), "learned_timing_only"), store_err=True, store_logs=True)
    add("learned_length_only", "learned_length_only", "length_only", None, store_err=True, store_logs=True)
    add("learned_no_motion", "learned_no_motion", "learned", ("no_motion", (0, 1, 5, 10, 20), "learned_no_motion"), store_err=True, store_logs=True)
    add("learned_no_radio", "learned_no_radio", "learned", ("no_radio", (0, 1, 5, 10, 20), "learned_no_radio"), store_err=True, store_logs=True)

    # Fixed-gain (0.30) sensitivity
    for L in (1, 5, 10, 20):
        m = f"fg_periodic_{B // L}x{L}"
        for ph in periodic_phases(B, L):
            add(m, m, "periodic", (L, ph), phase=ph, fg=fixed_gain, avg=True)
    add("fg_learned_full", "fg_learned_full", "learned", ("full", (0, 1, 5, 10, 20), "fg_learned_full"), fg=fixed_gain)

    # 100 ms delivery delay sensitivity
    if strongest_baseline.startswith("periodic_"):
        L_sb = int(strongest_baseline.split("x")[1])
        for ph in periodic_phases(B, L_sb):
            add(f"delay100ms_{strongest_baseline}", f"delay100ms_{strongest_baseline}", "periodic", (L_sb, ph), phase=ph, delay=0.10, avg=True)
    elif strongest_baseline.startswith("motion_trigger"):
        add(f"delay100ms_{strongest_baseline}", f"delay100ms_{strongest_baseline}", "motion_trigger", 5, delay=0.10)
    else:
        add(f"delay100ms_{strongest_baseline}", f"delay100ms_{strongest_baseline}", "cov_trigger", 5, delay=0.10)
    add("delay100ms_learned_full", "delay100ms_learned_full", "learned", ("full", (0, 1, 5, 10, 20), "delay100ms_learned_full"), delay=0.10)

    # Block offset sensitivity (primary pair only)
    if walk in ("test_1", "test_2"):
        for off_s in (1.25, 2.5, 3.75):
            if strongest_baseline.startswith("periodic_"):
                L_sb = int(strongest_baseline.split("x")[1])
                for ph in periodic_phases(B, L_sb):
                    add(f"offset_{off_s}_{strongest_baseline}", f"offset_{strongest_baseline}", "periodic", (L_sb, ph), phase=ph, off=off_s, avg=True)
            elif strongest_baseline.startswith("motion_trigger"):
                add(f"offset_{off_s}_{strongest_baseline}", f"offset_{strongest_baseline}", "motion_trigger", 5, off=off_s)
            else:
                add(f"offset_{off_s}_{strongest_baseline}", f"offset_{strongest_baseline}", "cov_trigger", 5, off=off_s)
            add(f"offset_{off_s}_learned_full", "offset_learned_full", "learned", ("full", (0, 1, 5, 10, 20), "offset_learned_full"), off=off_s)

    # Budget sensitivity B=10 and B=40
    for b_sens, p_lens, t_len in [(10, (1, 5, 10), 5), (40, (10, 20), 10)]:
        for L in p_lens:
            m = f"b{b_sens}_periodic_{b_sens // L}x{L}"
            for ph in periodic_phases(b_sens, L):
                add(m, m, "periodic", (L, ph), budget=b_sens, phase=ph, avg=True)
        add(f"b{b_sens}_motion_trigger", f"b{b_sens}_motion_trigger", "motion_trigger", t_len, budget=b_sens)
        add(f"b{b_sens}_cov_trigger", f"b{b_sens}_cov_trigger", "cov_trigger", t_len, budget=b_sens)
        acts = (0, 1, 5, 10) if b_sens == 10 else (0, 1, 5, 10, 20)
        add(f"b{b_sens}_learned_full", f"b{b_sens}_learned_full", "learned", ("full", acts, f"b{b_sens}_learned_full"), budget=b_sens)

    return jobs


def _run_walk(walk: str, data_dir: Path, locked_dir: Path, bundle: dict, workers: int) -> None:
    t0 = time.perf_counter()
    res_dir = locked_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    part_path = res_dir / f"part_{walk}.pkl"
    jobs = _build_jobs_for_walk(walk, bundle)
    print(f"\n[Locked Eval] === {walk}: {len(jobs)} replay jobs on {workers} workers ===", flush=True)

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(data_dir), walk, str(locked_dir / "frozen_bundle.pkl")),
    ) as ex:
        results = list(ex.map(_exec_job, jobs))

    # Aggregate groups cleanly
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        grouped.setdefault(r["group_key"], []).append(r)

    metric_rows: list[dict[str, Any]] = []
    phase_errors: dict[str, list[np.ndarray]] = {}
    valid_mask: np.ndarray | None = None
    action_records: list[dict[str, Any]] = []
    track_records: list[pd.DataFrame] = []

    for gkey, items in grouped.items():
        first = items[0]
        if first["is_avg_group"]:
            avg = phase_average_metrics([it["metrics"] for it in items])
            avg.update(
                walk=walk, method=first["method"], budget=first["budget"],
                block_offset_s=first["block_offset_s"], delivery_delay_s=first["delivery_delay_s"],
                fixed_gain=first["fg"], phase=-1, seed=-1,
            )
            metric_rows.append(avg)
        else:
            metric_rows.append(first["metrics"])

        if first["store_primary_err"]:
            phase_errors[first["method"]] = [it["errs"] for it in items if it["errs"] is not None]
        for it in items:
            if it["valid"] is not None:
                valid_mask = it["valid"]
            if it["action_log"] is not None:
                action_records.extend(it["action_log"])
            if it["track_log"] is not None:
                tl = it["track_log"]
                track_records.append(
                    pd.DataFrame(
                        {
                            "walk": walk, "method": it["method"],
                            "phase": it["metrics"]["phase"], "seed": it["metrics"]["seed"],
                            "t_s": tl["t_s"], "x": tl["x"], "y": tl["y"],
                            "p_xx": tl["p_xx"], "p_yy": tl["p_yy"], "p_xy": tl["p_xy"],
                            "p_trace": tl["p_trace"], "last_fix_age_s": tl["last_fix_age_s"],
                            "action_key": tl["action_key"],
                        }
                    )
                )

    # Save isolated scoring reference table for this walk
    ds = load_dataset(data_dir / f"{walk}.h5", walk)
    truth = ds.make_truth_table()
    n_len = len(phase_errors["inertial_only"][0])
    t_grid = np.arange(0.25, 0.25 + n_len * 0.1, 0.1)[:n_len]
    ref_xy, ref_ok = truth.interpolate(t_grid)
    ref_df = pd.DataFrame({
        "walk": walk, "t_s": t_grid,
        "ref_x": ref_xy[:, 0], "ref_y": ref_xy[:, 1], "ref_valid": ref_ok,
    })

    # Print summary for primary B=20 methods
    for r in metric_rows:
        if r["budget"] == int(bundle["config"]["budgets"]["primary"]) and r["block_offset_s"] == 0.0 and r["delivery_delay_s"] == 0.0 and r["fixed_gain"] < 0:
            print(f"  {r['method']:26s} | p95={r['p95_m']:5.2f}m med={r['median_m']:5.2f}m >3m={r['pct_over_3m']:5.1f}% harm={r['n_harmful_updates']:5.1f} forced={r['n_forced']:5.1f}", flush=True)

    tmp = part_path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as fh:
        pickle.dump(
            {
                "walk": walk, "metric_rows": metric_rows, "phase_errors": phase_errors,
                "valid_mask": valid_mask, "action_records": action_records,
                "track_records": track_records, "ref_df": ref_df,
            },
            fh, protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp.replace(part_path)
    print(f"[Locked Eval] Saved {part_path} in {time.perf_counter()-t0:.1f}s", flush=True)


def _merge_parts(locked_dir: Path, manifest: dict, bundle: dict) -> None:
    res_dir = locked_dir / "results"
    primary_walks = ("test_1", "test_2")
    all_walks = ("test_1", "test_2", "test_3")
    cfg = bundle["config"]
    B = int(cfg["budgets"]["primary"])
    strongest_baseline = str(bundle["strongest_baseline"])
    best_periodic = str(bundle["best_periodic"])
    best_heuristic = str(bundle["best_heuristic"])
    lam = float(bundle["selected_lambda"])

    metric_rows: list[dict[str, Any]] = []
    phase_errors: dict[str, dict[str, list[np.ndarray]]] = {}
    valid_masks: dict[str, np.ndarray] = {}
    action_records: list[dict[str, Any]] = []
    track_records: list[pd.DataFrame] = []
    ref_records: list[pd.DataFrame] = []

    for w in all_walks:
        part = pickle.loads((res_dir / f"part_{w}.pkl").read_bytes())
        metric_rows.extend(part["metric_rows"])
        phase_errors[w] = part["phase_errors"]
        valid_masks[w] = part["valid_mask"]
        action_records.extend(part["action_records"])
        track_records.extend(part["track_records"])
        ref_records.append(part["ref_df"])

    comparisons = [
        (strongest_baseline, "learned_full"),
        (best_periodic, "learned_full"),
        (best_heuristic, "learned_full"),
        (strongest_baseline, "learned_timing_only"),
        (strongest_baseline, "learned_length_only"),
        (strongest_baseline, "learned_no_motion"),
        (strongest_baseline, "learned_no_radio"),
        (best_periodic, best_heuristic),
        ("periodic_20x1", "periodic_4x5"),
        ("periodic_20x1", "periodic_2x10"),
        ("periodic_20x1", "periodic_1x20"),
    ]
    seen, uniq = set(), []
    for a, b in comparisons:
        if a != b and (a, b) not in seen:
            seen.add((a, b))
            uniq.append((a, b))

    paired_rows: list[dict[str, Any]] = []
    for base_m, cand_m in uniq:
        bs_res = checked_bootstrap(
            {w: phase_errors[w][base_m] for w in primary_walks},
            {w: phase_errors[w][cand_m] for w in primary_walks},
            {w: valid_masks[w] for w in primary_walks},
            block_s=float(cfg["bootstrap_block_s"]),
            dt_s=0.1,
            n_draws=int(cfg["bootstrap_draws"]),
            seed=int(cfg["bootstrap_seed"]),
        )
        w_stats = {}
        for w in all_walks:
            bw = float(np.mean([float(np.quantile(e[valid_masks[w]], 0.95)) for e in phase_errors[w][base_m]]))
            cw = float(np.mean([float(np.quantile(e[valid_masks[w]], 0.95)) for e in phase_errors[w][cand_m]]))
            w_stats[f"{w}_baseline_p95"] = bw
            w_stats[f"{w}_candidate_p95"] = cw
            w_stats[f"{w}_pct_imp"] = 100.0 * (bw - cw) / max(bw, 1e-12)
        paired_rows.append({
            "baseline": base_m, "candidate": cand_m,
            "baseline_mean_p95_m": bs_res["baseline_mean_p95"],
            "candidate_mean_p95_m": bs_res["candidate_mean_p95"],
            "diff_m": bs_res["diff_m"],
            "pct_improvement": bs_res["pct_improvement"],
            "ci95_low_m": bs_res["ci95_low_m"], "ci95_high_m": bs_res["ci95_high_m"],
            "ci95_low_pct": bs_res["ci95_low_pct"], "ci95_high_pct": bs_res["ci95_high_pct"],
            **w_stats,
        })

    pd.DataFrame(metric_rows).to_csv(res_dir / "metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(res_dir / "paired.csv", index=False)
    pd.DataFrame(action_records).to_csv(res_dir / "actions.csv.gz", index=False, compression="gzip")
    pd.concat(track_records, ignore_index=True).to_csv(res_dir / "tracks.csv.gz", index=False, compression="gzip")
    pd.concat(ref_records, ignore_index=True).to_csv(res_dir / "references.csv.gz", index=False, compression="gzip")

    def _find(walk, method):
        return next(r for r in metric_rows if r["walk"] == walk and r["method"] == method and r["budget"] == B and r["block_offset_s"] == 0.0 and r["delivery_delay_s"] == 0.0 and r["fixed_gain"] < 0)

    primary_pair = next(r for r in paired_rows if r["baseline"] == strongest_baseline and r["candidate"] == "learned_full")
    t1_b, t2_b = _find("test_1", strongest_baseline), _find("test_2", strongest_baseline)
    t1_l, t2_l = _find("test_1", "learned_full"), _find("test_2", "learned_full")
    both_improved = (t1_l["p95_m"] < t1_b["p95_m"]) and (t2_l["p95_m"] < t2_b["p95_m"])
    mean_over3_b = 0.5 * (t1_b["pct_over_3m"] + t2_b["pct_over_3m"])
    mean_over3_l = 0.5 * (t1_l["pct_over_3m"] + t2_l["pct_over_3m"])
    no_over3_increase = mean_over3_l <= mean_over3_b
    target_reached = (primary_pair["pct_improvement"] >= 10.0) and both_improved and no_over3_increase

    primary_candidates = [
        "periodic_20x1", "periodic_4x5", "periodic_2x10", "periodic_1x20", "random_4x5",
        f"motion_trigger_p{bundle['best_motion_percentile']}", f"cov_trigger_p{bundle['best_cov_percentile']}", "learned_full",
    ]
    hindsight_means = {m: 0.5 * (_find("test_1", m)["p95_m"] + _find("test_2", m)["p95_m"]) for m in primary_candidates}
    hindsight_winner = min(hindsight_means, key=hindsight_means.get)

    summary = {
        "strongest_locked_baseline": strongest_baseline,
        "best_periodic": best_periodic,
        "best_heuristic": best_heuristic,
        "hindsight_winner_primary_mean": hindsight_winner,
        "hindsight_means_primary_p95": hindsight_means,
        "selected_lambda": lam,
        "primary_comparison": primary_pair,
        "both_primary_trials_improved": bool(both_improved),
        "baseline_mean_pct_over_3m": round(mean_over3_b, 3),
        "learned_mean_pct_over_3m": round(mean_over3_l, 3),
        "no_over3_increase": bool(no_over3_increase),
        "target_10pct_reached": bool(target_reached),
        "manifest_bundle_sha256": manifest["frozen_bundle_sha256"],
    }
    _atomic_json(res_dir / "summary.json", summary)

    print("\n================ LOCKED EVALUATION SUMMARY ================", flush=True)
    print(f"Strongest locked baseline : {strongest_baseline} (mean P95 = {primary_pair['baseline_mean_p95_m']:.2f} m)", flush=True)
    print(f"Learned full scheduler    : learned_full (mean P95 = {primary_pair['candidate_mean_p95_m']:.2f} m)", flush=True)
    print(f"Mean P95 improvement      : {primary_pair['pct_improvement']:+.2f}% [95% CI: {primary_pair['ci95_low_pct']:+.2f}%, {primary_pair['ci95_high_pct']:+.2f}%]", flush=True)
    print(f"Test 1 / Test 2 improved  : {primary_pair['test_1_pct_imp']:+.2f}% / {primary_pair['test_2_pct_imp']:+.2f}% (both={both_improved})", flush=True)
    print(f"Test 3 (separate)         : {primary_pair['test_3_baseline_p95']:.2f} m -> {primary_pair['test_3_candidate_p95']:.2f} m ({primary_pair['test_3_pct_imp']:+.2f}%)", flush=True)
    print(f"Mean % > 3m               : {mean_over3_b:.2f}% -> {mean_over3_l:.2f}%", flush=True)
    print(f"Hindsight winner (primary): {hindsight_winner} ({hindsight_means[hindsight_winner]:.2f} m)", flush=True)
    print(f"10% target reached        : {target_reached}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--locked", type=Path, default=Path("runs/locked"))
    parser.add_argument("--walk", choices=("test_1", "test_2", "test_3"), default=None)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    manifest = verify_manifest(args.locked, args.config)
    bundle = pickle.loads((args.locked / "frozen_bundle.pkl").read_bytes())
    print("[Locked Eval] Manifest SHA-256 verification PASSED.", flush=True)

    if args.merge_only:
        _merge_parts(args.locked, manifest, bundle)
        return 0
    if args.walk is not None:
        _run_walk(args.walk, args.data, args.locked, bundle, args.workers)
        return 0
    for w in ("test_1", "test_2", "test_3"):
        _run_walk(w, args.data, args.locked, bundle, args.workers)
    _merge_parts(args.locked, manifest, bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
