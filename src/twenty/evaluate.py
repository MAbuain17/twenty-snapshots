"""Offline accuracy, excursion, turn-recovery, and bootstrap evaluation.

This module is strictly for post-hoc scoring against ground truth and must
never be imported by ``policies.py`` or ``replay.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .io import TruthTable
    from .replay import ReplayResult

_ACCEPTED_OUTCOMES = frozenset({"accepted", "accepted_fixed_gain", "accepted_recovered"})
_FAILED_OUTCOMES = frozenset({"failed_acquisition", "failed_radio"})
_META_KEYS = frozenset({"walk", "method", "budget", "block_offset_s", "n_blocks", "excluded_tail_s"})


def _longest_true_run(mask: np.ndarray) -> int:
    """Return length of the longest contiguous run of True values in ``mask``."""
    if mask.size == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return int(np.max(ends - starts))


def detect_turn_events(
    truth: TruthTable,
    min_angle_deg: float = 45.0,
    half_window_s: float = 1.0,
    min_disp_m: float = 0.5,
    t_bounds_s: tuple[float, float] | None = None,
    step_s: float = 0.1,
    max_gap_s: float = 0.05,
) -> list[dict]:
    """Detect discrete heading changes from interpolated ground-truth displacements.

    Compares ``[t - half_window_s, t]`` against ``[t, t + half_window_s]`` and
    merges overlapping candidate windows, keeping the peak angle per cluster.
    """
    if t_bounds_s is not None:
        t_start, t_end = float(t_bounds_s[0]), float(t_bounds_s[1])
    elif hasattr(truth, "t_s") and len(truth.t_s) > 0:
        t_start, t_end = float(truth.t_s[0]), float(truth.t_s[-1])
    else:
        return []

    first_t = t_start + half_window_s
    last_t = t_end - half_window_s
    if last_t < first_t:
        return []

    n_pts = int(np.floor((last_t - first_t) / step_s + 1e-9)) + 1
    query_t = first_t + np.arange(n_pts, dtype=np.float64) * step_s
    prev_t = query_t - half_window_s
    next_t = query_t + half_window_s

    xy_prev, ok_prev = truth.interpolate(prev_t, max_gap_s=max_gap_s)
    xy_curr, ok_curr = truth.interpolate(query_t, max_gap_s=max_gap_s)
    xy_next, ok_next = truth.interpolate(next_t, max_gap_s=max_gap_s)

    v1 = xy_curr - xy_prev
    v2 = xy_next - xy_curr
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)

    valid = ok_prev & ok_curr & ok_next & (n1 >= min_disp_m) & (n2 >= min_disp_m)
    candidates: list[dict] = []
    if np.any(valid):
        idx = np.flatnonzero(valid)
        cos_theta = np.sum(v1[idx] * v2[idx], axis=1) / (n1[idx] * n2[idx])
        angles = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
        for k, ang in zip(idx, angles):
            if ang >= min_angle_deg:
                candidates.append(
                    {
                        "t_s": float(query_t[k]),
                        "angle_deg": float(ang),
                        "xy": [float(xy_curr[k, 0]), float(xy_curr[k, 1])],
                    }
                )

    if not candidates:
        return []

    # Merge candidates whose [t - half_window_s, t + half_window_s] windows overlap.
    merge_gap = 2.0 * half_window_s
    clusters: list[list[dict]] = [[candidates[0]]]
    for cand in candidates[1:]:
        if cand["t_s"] - clusters[-1][-1]["t_s"] <= merge_gap + 1e-9:
            clusters[-1].append(cand)
        else:
            clusters.append([cand])

    events: list[dict] = []
    for cluster in clusters:
        peak = max(cluster, key=lambda c: c["angle_deg"])
        events.append(
            {
                "t_s": peak["t_s"],
                "angle_deg": peak["angle_deg"],
                "start_t_s": cluster[0]["t_s"],
                "end_t_s": cluster[-1]["t_s"],
                "xy": peak["xy"],
            }
        )
    return events


def _score_turn_recovery(
    t_s: np.ndarray,
    errors: np.ndarray,
    valid_mask: np.ndarray,
    turn_events: list[dict],
    threshold_m: float = 3.0,
    sustain_s: float = 1.0,
    dt_s: float = 0.1,
) -> dict:
    """Compute time until error stays <= threshold_m continuously for sustain_s."""
    req_samples = max(1, int(round(sustain_s / dt_s)))
    if not turn_events or t_s.size == 0:
        return {
            "turn_count": len(turn_events),
            "turn_resolved_count": 0,
            "turn_censored_count": len(turn_events),
            "turn_median_recovery_s": float("nan"),
            "turn_p90_recovery_s": float("nan"),
        }

    ok_sample = valid_mask & np.isfinite(errors) & (errors <= threshold_m)
    resolved: list[float] = []
    for i, ev in enumerate(turn_events):
        ev_t = float(ev["t_s"])
        censor_t = float(turn_events[i + 1]["t_s"]) if i + 1 < len(turn_events) else float(t_s[-1])
        start_idx = int(np.searchsorted(t_s, ev_t, side="left"))
        end_idx = int(np.searchsorted(t_s, censor_t, side="right")) - 1
        if start_idx >= t_s.size or end_idx - start_idx + 1 < req_samples:
            continue
        found_t: float | None = None
        for k in range(start_idx, end_idx - req_samples + 2):
            if np.all(ok_sample[k : k + req_samples]):
                found_t = max(0.0, float(t_s[k] - ev_t))
                break
        if found_t is not None:
            resolved.append(found_t)

    n_total = len(turn_events)
    n_res = len(resolved)
    return {
        "turn_count": n_total,
        "turn_resolved_count": n_res,
        "turn_censored_count": n_total - n_res,
        "turn_median_recovery_s": float(np.median(resolved)) if resolved else float("nan"),
        "turn_p90_recovery_s": float(np.percentile(resolved, 90)) if resolved else float("nan"),
    }


def score_replay(
    res: ReplayResult,
    truth: TruthTable,
    max_gap_s: float = 0.05,
    turn_events: list[dict] | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Score a completed replay trace against ground truth offline."""
    t_s = np.asarray(res.track_log["t_s"], dtype=np.float64)
    est_xy = np.column_stack(
        [
            np.asarray(res.track_log["x"], dtype=np.float64),
            np.asarray(res.track_log["y"], dtype=np.float64),
        ]
    )
    dt_s = float(np.median(np.diff(t_s))) if t_s.size >= 2 else 0.1

    ref_xy, valid_mask = truth.interpolate(t_s, max_gap_s=max_gap_s)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    errors = np.full(t_s.shape, np.nan, dtype=np.float64)
    if np.any(valid_mask):
        errors[valid_mask] = np.linalg.norm(est_xy[valid_mask] - ref_xy[valid_mask], axis=1)

    valid_errors = errors[valid_mask]
    n_total = int(t_s.size)
    n_valid = int(np.sum(valid_mask))
    excluded_gap_s = float((n_total - n_valid) * dt_s)

    if n_valid > 0:
        mean_m = float(np.mean(valid_errors))
        median_m = float(np.median(valid_errors))
        p95_m = float(np.percentile(valid_errors, 95))
        over_3m_mask = valid_mask & (errors > 3.0)
        n_over_3m = int(np.sum(over_3m_mask))
        sec_over_3m = float(n_over_3m * dt_s)
        pct_over_3m = float(100.0 * n_over_3m / n_valid)
        max_excursion_s = float(_longest_true_run(over_3m_mask) * dt_s)
    else:
        mean_m = median_m = p95_m = float("nan")
        sec_over_3m = pct_over_3m = max_excursion_s = float("nan")

    n_fixes_attempted = 0
    n_fixes_accepted = 0
    n_fixes_rejected = 0
    n_fixes_failed = 0
    n_forced = 0
    for row in res.action_log:
        outcome = row["outcome"]
        if outcome != "skip":
            n_fixes_attempted += 1
        if outcome in _ACCEPTED_OUTCOMES:
            n_fixes_accepted += 1
        elif outcome == "rejected_gate":
            n_fixes_rejected += 1
        elif outcome in _FAILED_OUTCOMES:
            n_fixes_failed += 1
        if row.get("forced", False):
            n_forced += 1

    # Harmful updates are accepted fixes that move the estimate farther from truth.
    n_harmful_updates = 0
    n_harmful_eval_valid = 0
    if res.update_events:
        upd_t = np.array([float(u["t_s"]) for u in res.update_events], dtype=np.float64)
        upd_ref, upd_ok = truth.interpolate(upd_t, max_gap_s=max_gap_s)
        for idx_u, u in enumerate(res.update_events):
            if not bool(upd_ok[idx_u]):
                continue
            n_harmful_eval_valid += 1
            pre_xy = np.asarray(u["pre_xy"], dtype=np.float64)
            post_xy = np.asarray(u["post_xy"], dtype=np.float64)
            ref = upd_ref[idx_u]
            if float(np.linalg.norm(post_xy - ref)) > float(np.linalg.norm(pre_xy - ref)):
                n_harmful_updates += 1
    harmful_pct = float(100.0 * n_harmful_updates / n_harmful_eval_valid) if n_harmful_eval_valid > 0 else 0.0

    if turn_events is None and n_total > 0:
        turn_events = detect_turn_events(
            truth,
            t_bounds_s=(float(t_s[0]), float(t_s[-1])),
            step_s=dt_s,
            max_gap_s=max_gap_s,
        )
    turn_metrics = _score_turn_recovery(
        t_s=t_s,
        errors=errors,
        valid_mask=valid_mask,
        turn_events=turn_events or [],
        threshold_m=3.0,
        sustain_s=1.0,
        dt_s=dt_s,
    )

    metrics: dict = {
        "walk": res.walk,
        "method": res.method,
        "phase": res.phase,
        "seed": res.seed,
        "budget": res.budget,
        "block_offset_s": res.block_offset_s,
        "n_blocks": res.n_blocks,
        "excluded_tail_s": res.excluded_tail_s,
        "n_total": n_total,
        "n_valid": n_valid,
        "excluded_gap_s": excluded_gap_s,
        "mean_m": mean_m,
        "median_m": median_m,
        "p50_m": median_m,
        "p95_m": p95_m,
        "sec_over_3m": sec_over_3m,
        "pct_over_3m": pct_over_3m,
        "max_excursion_s": max_excursion_s,
        "n_fixes_attempted": n_fixes_attempted,
        "n_fixes_accepted": n_fixes_accepted,
        "n_fixes_rejected": n_fixes_rejected,
        "n_fixes_failed": n_fixes_failed,
        "n_harmful_updates": n_harmful_updates,
        "n_harmful_eval_valid": n_harmful_eval_valid,
        "harmful_pct": harmful_pct,
        "n_forced": n_forced,
        "charged_snapshots": res.charged_snapshots,
        "delivered_snapshots": res.delivered_snapshots,
        "init_charged": res.init_charged,
        "elapsed_s": res.elapsed_s,
        "fallback_count": res.fallback_count,
    }
    metrics.update(turn_metrics)
    return metrics, errors, ref_xy, valid_mask


def phase_average_metrics(metric_rows: list[dict]) -> dict:
    """Average numeric metrics across phase offsets or random seeds for one (walk, method)."""
    if not metric_rows:
        raise ValueError("metric_rows must be non-empty")

    out: dict = {"n_runs": len(metric_rows)}
    keys = metric_rows[0].keys()
    for key in keys:
        if key in ("phase", "seed"):
            continue
        vals = [row[key] for row in metric_rows if key in row]
        if key in _META_KEYS or isinstance(vals[0], str):
            out[key] = vals[0]
            continue
        if isinstance(vals[0], (int, float, np.integer, np.floating)):
            arr = np.asarray(vals, dtype=np.float64)
            if np.all(np.isnan(arr)):
                out[key] = float("nan")
            else:
                out[key] = float(np.nanmean(arr))
        else:
            out[key] = vals[0]
    return out


def _phase_avg_p95(err_list: list[np.ndarray], valid_mask: np.ndarray) -> float:
    p95s = []
    for arr in err_list:
        vals = arr[valid_mask]
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            p95s.append(float(np.percentile(vals, 95)))
    return float(np.mean(p95s)) if p95s else float("nan")


def paired_block_bootstrap(
    err_by_walk_baseline: dict[str, list[np.ndarray]],
    err_by_walk_candidate: dict[str, list[np.ndarray]],
    valid_by_walk: dict[str, np.ndarray],
    block_s: float = 30.0,
    dt_s: float = 0.1,
    n_draws: int = 2000,
    seed: int = 20261224,
) -> dict:
    """Paired moving-block bootstrap of equal-walk phase-averaged P95 error.

    The same contiguous block indices are applied to both methods and all phases
    within each walk to preserve temporal autocorrelation and pairing.
    """
    walks = sorted(err_by_walk_baseline)
    if set(walks) != set(err_by_walk_candidate) or not set(walks).issubset(valid_by_walk):
        raise ValueError("Paired comparisons require identical walks and a mask for each")
    if not (np.isfinite(block_s) and np.isfinite(dt_s) and block_s > 0 and dt_s > 0):
        raise ValueError("Block length and sample interval must be finite and positive")
    if not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
        raise ValueError("Expected a positive number of bootstrap draws")
    if not walks:
        raise ValueError("No common walks provided to paired_block_bootstrap")

    block_len = max(1, int(round(block_s / dt_s)))
    rng = np.random.default_rng(seed)

    base_walk_p95 = []
    cand_walk_p95 = []
    walk_data: list[tuple[int, int, int, np.ndarray, list[np.ndarray], list[np.ndarray]]] = []
    for w in walks:
        valid = np.asarray(valid_by_walk[w], dtype=bool)
        b_list = [np.asarray(e, dtype=np.float64) for e in err_by_walk_baseline[w]]
        c_list = [np.asarray(e, dtype=np.float64) for e in err_by_walk_candidate[w]]
        n = valid.size
        if valid.ndim != 1 or not valid.any() or not b_list or not c_list:
            raise ValueError(f"{w}: need a valid time grid and runs from both methods")
        for errors in b_list + c_list:
            if errors.shape != valid.shape or not np.isfinite(errors[valid]).all():
                raise ValueError(f"{w}: every run needs finite errors on the same valid grid")
        base_walk_p95.append(_phase_avg_p95(b_list, valid))
        cand_walk_p95.append(_phase_avg_p95(c_list, valid))
        n_blocks = int(np.ceil(n / block_len))
        max_start = max(1, n - block_len + 1)
        walk_data.append((n, n_blocks, max_start, valid, b_list, c_list))

    if not walk_data:
        raise ValueError("No non-empty walks available for bootstrap")

    baseline_mean_p95 = float(np.mean(base_walk_p95))
    candidate_mean_p95 = float(np.mean(cand_walk_p95))
    diff_m = baseline_mean_p95 - candidate_mean_p95
    pct_improvement = float(100.0 * diff_m / baseline_mean_p95) if baseline_mean_p95 > 0 else float("nan")

    offsets = np.arange(block_len, dtype=np.int64)
    draws_diff = np.empty(n_draws, dtype=np.float64)
    draws_pct = np.empty(n_draws, dtype=np.float64)

    for d in range(n_draws):
        b_p95s: list[float] = []
        c_p95s: list[float] = []
        for n, n_blocks, max_start, valid, b_list, c_list in walk_data:
            starts = rng.integers(0, max_start, size=n_blocks)
            idx = (starts[:, None] + offsets[None, :]).ravel()[:n]
            v = valid[idx]
            b_draw = _phase_avg_p95([arr[idx] for arr in b_list], v)
            c_draw = _phase_avg_p95([arr[idx] for arr in c_list], v)
            b_p95s.append(b_draw)
            c_p95s.append(c_draw)
        b_mean = float(np.mean(b_p95s))
        c_mean = float(np.mean(c_p95s))
        draws_diff[d] = b_mean - c_mean
        draws_pct[d] = 100.0 * (b_mean - c_mean) / b_mean if b_mean > 0 else float("nan")

    ci_low_m, ci_high_m = np.nanpercentile(draws_diff, [2.5, 97.5])
    ci_low_pct, ci_high_pct = np.nanpercentile(draws_pct, [2.5, 97.5])

    return {
        "baseline_mean_p95": baseline_mean_p95,
        "candidate_mean_p95": candidate_mean_p95,
        "diff_m": float(diff_m),
        "pct_improvement": float(pct_improvement),
        "ci95_low_m": float(ci_low_m),
        "ci95_high_m": float(ci_high_m),
        "ci95_low_pct": float(ci_low_pct),
        "ci95_high_pct": float(ci_high_pct),
        "draws_pct": draws_pct,
    }
