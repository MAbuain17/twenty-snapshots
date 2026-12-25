"""Counterfactual branch dataset generation and gain-model training."""

from __future__ import annotations

import heapq
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .budget import (
    BLOCK_US,
    SLOTS_PER_BLOCK,
    SLOT_US,
    feasible as budget_feasible,
)
from .io import AcquisitionResult, TruthTable
from .motion import MotionPreprocessor
from .policies import (
    ACTIONS,
    FEATURE_NAMES,
    BasePolicy,
    MotionTriggerPolicy,
    PeriodicPolicy,
    PolicySnapshot,
    RandomBurstPolicy,
    feature_indices,
    snapshot_feature_vector,
)
from .replay import (
    ReplayState,
    _MotionCacheCursor,
    _apply_motion_event,
    _process_radio_arrival,
    _select_bank,
    build_snapshot,
    precompute_motion,
    rollout_branch,
)
from .filter import PlanarEKF

_SNAPSHOT_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES[:-1]


def build_feature_row(
    snap: PolicySnapshot,
    action: int,
    feature_mode: str = "full",
) -> np.ndarray:
    """Return the feature vector for ``(snap, action)`` with ablated columns dropped."""
    return snapshot_feature_vector(snap, action, feature_mode=feature_mode)


def _dataframe_features(df: pd.DataFrame, feature_mode: str = "full") -> np.ndarray:
    """Build a 2-D float64 design matrix matching ``feature_indices(feature_mode)``."""
    idx = feature_indices(feature_mode)
    cols: list[np.ndarray] = []
    for i in idx:
        name = FEATURE_NAMES[i]
        src = "action" if name == "length" and "length" not in df.columns else name
        cols.append(df[src].to_numpy(dtype=np.float64))
    return np.column_stack(cols)


def default_history_policies(
    budget: int = 20,
    seed: int = 42,
    motion_threshold: float = 0.35,
) -> list[BasePolicy]:
    """Construct the mixed history-generating policy suite for a given budget."""
    policies: list[BasePolicy] = []
    uniform_lengths = [
        L for L in (5, 10, 1, 20)
        if budget > 0 and budget % L == 0 and 1 <= (budget // L) <= SLOTS_PER_BLOCK and SLOTS_PER_BLOCK % (budget // L) == 0
    ]
    for L in uniform_lengths[:3]:
        policies.append(PeriodicPolicy(budget, L, phase=0, name=f"hist_periodic_L{L}"))
    if 5 in uniform_lengths:
        rand_L = 5
    elif uniform_lengths:
        rand_L = uniform_lengths[0]
    else:
        raise ValueError(f"No uniform periodic plans exist for budget={budget}")
    policies.append(RandomBurstPolicy(budget, rand_L, seed=seed, name=f"hist_random_L{rand_L}"))
    trig_actions = (0, rand_L) if rand_L != 0 else (0, 5)
    policies.append(
        MotionTriggerPolicy(
            threshold=motion_threshold,
            burst_length=rand_L,
            actions=trig_actions,
            name=f"hist_motion_L{rand_L}",
        )
    )
    return policies


def _init_quarter_filter(
    reader,
    banks,
    calibrator,
    filter_params,
    t0_us: int,
    q_start_us: int,
    init_rows: int,
    fallback_init_xy: np.ndarray,
    fallback_init_cov: np.ndarray,
    n_neighbors: int,
    min_common_rx: int,
) -> tuple[PlanarEKF, float, float, int, float, int]:
    """Initialize a fresh filter at the start of a held-out training quarter."""
    if q_start_us <= t0_us + 1000:
        acq = reader.acquire_initial(init_rows)
    else:
        # Keep the init acquisition strictly inside [q_start_us, q_start_us + SLOT_US) so slot 0 never overlaps.
        acq = reader.acquire(q_start_us, init_rows, window_us=SLOT_US)

    fix = None
    if acq.ok and acq.cir_burst is not None and acq.delivered_rows > 0:
        bank = _select_bank(banks, init_rows)
        fix = bank.query(acq.cir_burst, n_neighbors=n_neighbors, min_common_rx=min_common_rx)

    ekf = PlanarEKF(filter_params)
    if fix is not None and fix.ok and fix.xy is not None:
        ekf.init(fix.xy, calibrator.covariance(init_rows, fix.spread))
        deliv_us = acq.delivered_t_us if acq.delivered_t_us is not None else q_start_us
        return ekf, max(0.0, float((int(deliv_us) - t0_us) * 1e-6)), 0.0, int(init_rows), float(fix.spread), 0

    ekf.init(fallback_init_xy, fallback_init_cov)
    return ekf, max(0.0, float((q_start_us - t0_us) * 1e-6)), 0.0, 0, 0.0, 1


def generate_branch_dataset(
    fold_specs: list[dict],
    candidate_actions: tuple[int, ...] = (1, 5, 10, 20),
    budget: int = 20,
    horizon_s: float = 2.0,
    eval_dt_s: float = 0.1,
    sample_step_slots: int = 2,
    start_s: float = 0.25,
    init_rows: int = 20,
    delivery_delay_s: float = 0.0,
    fixed_gain: float | None = None,
    n_neighbors: int = 5,
    min_common_rx: int = 2,
    history_policies: list[BasePolicy] | None = None,
    fallback_init_cov: np.ndarray | None = None,
    max_gap_s: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Collect isolated counterfactual ``gain = loss_skip - loss_action`` labels.

    Each entry in ``fold_specs`` must represent one held-out training quarter
    whose ``banks``, ``calibrator``, and ``motion_params`` were fitted on the
    remaining quarters with a purge margin excluded on both sides. Ground truth
    ``truth`` is used exclusively after rollout to score the 2 s integral error.
    """
    fb_cov = (
        25.0 * np.eye(2, dtype=np.float64)
        if fallback_init_cov is None
        else np.asarray(fallback_init_cov, dtype=np.float64).reshape(2, 2)
    )
    delivery_delay_us = int(round(float(delivery_delay_s) * 1e6))
    eval_dt_us = int(round(float(eval_dt_s) * 1e6))
    n_steps = max(1, int(round(float(horizon_s) / float(eval_dt_s))))
    horizon_us = n_steps * eval_dt_us

    rows: list[dict] = []
    state_id = 0
    _INF = 1 << 62

    for spec in fold_specs:
        fold_id = int(spec["fold"])
        events = spec["events"]
        if not events:
            continue
        radio_reader = spec["radio_reader"]
        banks = spec["banks"]
        calibrator = spec["calibrator"]
        motion_params = spec["motion_params"]
        filter_params = spec["filter_params"]
        truth: TruthTable = spec["truth"]
        fb_xy = np.asarray(spec.get("fallback_init_xy", (0.0, 0.0)), dtype=np.float64).reshape(2)

        # Recover walk-level time zero so truth.interpolate aligns even for pre-sliced quarters.
        t0_us = int(round(events[0].t_us - events[0].t_s * 1e6))
        ev_start_us = int(events[0].t_us)
        ev_end_us = int(events[-1].t_us)

        if "val_start_s" in spec and spec["val_start_s"] is not None:
            q_start_us = max(ev_start_us, t0_us + int(round(float(spec["val_start_s"]) * 1e6)))
        else:
            q_start_us = max(ev_start_us, t0_us + int(round(float(start_s) * 1e6)))
        if "val_end_s" in spec and spec["val_end_s"] is not None:
            q_end_us = min(ev_end_us, t0_us + int(round(float(spec["val_end_s"]) * 1e6)))
        else:
            q_end_us = ev_end_us

        # Advance slot 0 past init_rows window when starting mid-walk so init and slot 0 stay disjoint.
        if q_start_us <= t0_us + SLOT_US:
            use_acquire_initial = True
            slot0_us = q_start_us
        else:
            use_acquire_initial = False
            slot0_us = q_start_us + SLOT_US

        available_us = max(0, q_end_us - slot0_us)
        n_blocks = int(available_us // BLOCK_US)
        if n_blocks <= 0:
            continue
        blocks_end_us = slot0_us + n_blocks * BLOCK_US
        total_slots = n_blocks * SLOTS_PER_BLOCK

        policies_for_fold = (
            history_policies
            if history_policies is not None
            else default_history_policies(budget=budget, seed=seed + fold_id * 17)
        )

        # Locate first motion event at or after slot0_us so histories never cross boundaries.
        m_start = 0
        n_events = len(events)
        while m_start < n_events and int(events[m_start].t_us) < slot0_us:
            m_start += 1

        motion_cache = spec.get("motion_cache")
        if motion_cache is None:
            motion_cache = precompute_motion(events, motion_params)

        for h_pol in policies_for_fold:
            h_pol.reset()
            hist_reader = radio_reader.make_branch_reader()
            (
                ekf,
                last_accepted_t_s,
                last_accepted_residual_m,
                last_accepted_length,
                last_accepted_spread_m,
                last_fix_rejected,
            ) = _init_quarter_filter(
                reader=hist_reader,
                banks=banks,
                calibrator=calibrator,
                filter_params=filter_params,
                t0_us=t0_us,
                q_start_us=t0_us if use_acquire_initial else q_start_us,
                init_rows=init_rows,
                fallback_init_xy=fb_xy,
                fallback_init_cov=fb_cov,
                n_neighbors=n_neighbors,
                min_common_rx=min_common_rx,
            )
            motion = _MotionCacheCursor(motion_cache)
            last_rms_yaw_rate_0p5s = 0.0
            pending: list[tuple[int, int, int, AcquisitionResult]] = []
            seq_ctr = 0
            remaining_budget = int(budget)
            last_action_key = -1
            m_idx = m_start
            slot_global = 0

            while slot_global < total_slots:
                next_m_us = int(events[m_idx].t_us) if m_idx < n_events and int(events[m_idx].t_us) <= blocks_end_us else _INF
                next_a_us = pending[0][0] if pending and pending[0][0] <= blocks_end_us else _INF
                next_s_us = slot0_us + slot_global * SLOT_US

                t_us = min(next_m_us, next_a_us, next_s_us)
                rel_t_s = float((t_us - t0_us) * 1e-6)

                while m_idx < n_events and int(events[m_idx].t_us) == t_us:
                    last_rms_yaw_rate_0p5s = motion.advance_to(m_idx, ekf)
                    m_idx += 1

                while pending and pending[0][0] <= t_us:
                    arr_us, _seq, req_L, acq = heapq.heappop(pending)
                    res = _process_radio_arrival(
                        ekf, banks, calibrator, req_L, acq, arr_us, t0_us,
                        n_neighbors, min_common_rx, fixed_gain,
                    )
                    if res["outcome"] in ("accepted", "accepted_fixed_gain", "accepted_recovered"):
                        last_accepted_t_s = res["delivery_t_s"]
                        last_accepted_residual_m = res["residual_m"]
                        last_accepted_length = int(req_L)
                        last_accepted_spread_m = res["spread"]
                        last_fix_rejected = 0
                    else:
                        last_fix_rejected = 1

                if (slot0_us + slot_global * SLOT_US) == t_us:
                    block_idx = slot_global // SLOTS_PER_BLOCK
                    slot_in_block = slot_global % SLOTS_PER_BLOCK
                    if slot_in_block == 0:
                        remaining_budget = int(budget)
                    slots_left = SLOTS_PER_BLOCK - slot_in_block

                    snap = build_snapshot(
                        motion=motion,
                        ekf=ekf,
                        rel_t_s=rel_t_s,
                        block_idx=block_idx,
                        slot_idx_in_block=slot_in_block,
                        remaining_budget=remaining_budget,
                        slots_left=slots_left,
                        last_accepted_t_s=last_accepted_t_s,
                        last_accepted_residual_m=last_accepted_residual_m,
                        last_accepted_length=last_accepted_length,
                        last_accepted_spread_m=last_accepted_spread_m,
                        last_fix_rejected=last_fix_rejected,
                        rms_yaw_rate_0p5s=last_rms_yaw_rate_0p5s,
                    )

                    # Branch from the exact pre-decision state while keeping full horizon inside the quarter.
                    if (
                        sample_step_slots > 0
                        and (slot_in_block % sample_step_slots == 0)
                        and (t_us + horizon_us <= q_end_us)
                    ):
                        branch_state = ReplayState(
                            t_us=t_us,
                            t0_us=t0_us,
                            ekf=ekf.clone(),
                            motion=motion.clone(),
                            last_accepted_t_s=last_accepted_t_s,
                            last_accepted_residual_m=last_accepted_residual_m,
                            last_accepted_length=last_accepted_length,
                            last_accepted_spread_m=last_accepted_spread_m,
                            last_fix_rejected=last_fix_rejected,
                            last_action_key=last_action_key,
                            pending_arrivals=list(pending),
                            next_seq=seq_ctr,
                            last_rms_yaw_rate_0p5s=last_rms_yaw_rate_0p5s,
                            snap=snap,
                        )
                        grid_t_s, xy_skip, _info_skip = rollout_branch(
                            state=branch_state,
                            events=events,
                            motion_idx=m_idx,
                            radio_reader=hist_reader,
                            banks=banks,
                            calibrator=calibrator,
                            action=0,
                            horizon_s=horizon_s,
                            eval_dt_s=eval_dt_s,
                            delivery_delay_us=delivery_delay_us,
                            n_neighbors=n_neighbors,
                            min_common_rx=min_common_rx,
                            fixed_gain=fixed_gain,
                            motion_cache=motion_cache,
                        )
                        ref_xy, valid_mask = truth.interpolate(grid_t_s, max_gap_s=max_gap_s)
                        if bool(np.all(valid_mask)):
                            loss_skip = float(np.sum(np.linalg.norm(xy_skip - ref_xy, axis=1)) * eval_dt_s)
                            base_row = {
                                "fold": fold_id,
                                "state_id": state_id,
                                "history_policy": h_pol.name,
                                "t_s": rel_t_s,
                                "block": block_idx,
                                "slot": slot_in_block,
                                "loss_skip": loss_skip,
                                "rms_yaw_rate_0p5s": float(snap.rms_yaw_rate_0p5s),
                                "step_regularity": float(snap.step_regularity),
                                "time_since_last_fix_s": float(snap.time_since_last_fix_s),
                                "pos_cov_trace": float(snap.pos_cov_trace),
                                "last_accepted_residual_m": float(snap.last_accepted_residual_m),
                                "last_accepted_length": int(snap.last_accepted_length),
                                "last_accepted_spread_m": float(snap.last_accepted_spread_m),
                                "last_fix_rejected": int(snap.last_fix_rejected),
                                "speed_est": float(snap.speed_est),
                                "remaining_budget": int(snap.remaining_budget),
                                "slots_left": int(snap.slots_left),
                            }
                            for act in candidate_actions:
                                _gt, xy_act, info_act = rollout_branch(
                                    state=branch_state,
                                    events=events,
                                    motion_idx=m_idx,
                                    radio_reader=hist_reader,
                                    banks=banks,
                                    calibrator=calibrator,
                                    action=int(act),
                                    horizon_s=horizon_s,
                                    eval_dt_s=eval_dt_s,
                                    delivery_delay_us=delivery_delay_us,
                                    n_neighbors=n_neighbors,
                                    min_common_rx=min_common_rx,
                                    fixed_gain=fixed_gain,
                                    motion_cache=motion_cache,
                                )
                                loss_act = float(np.sum(np.linalg.norm(xy_act - ref_xy, axis=1)) * eval_dt_s)
                                row = dict(base_row)
                                row["action"] = int(act)
                                row["loss_action"] = loss_act
                                row["gain"] = float(loss_skip - loss_act)
                                row["fix_ok"] = bool(info_act["fix_ok"])
                                row["fix_accepted"] = bool(info_act["fix_accepted"])
                                rows.append(row)
                            state_id += 1

                    # Advance the history trajectory itself using h_pol.
                    allowed = budget_feasible(remaining_budget, slots_left, h_pol.actions)
                    h_action, _forced = h_pol.choose(snap, allowed, remaining_budget, slots_left)
                    if h_action not in allowed:
                        h_action = allowed[0]
                    remaining_budget -= int(h_action)
                    last_action_key = int(h_action)

                    if h_action > 0:
                        acq = hist_reader.acquire(t_us, int(h_action), window_us=SLOT_US)
                        if acq.ok and acq.delivered_t_us is not None:
                            arr_us = max(t_us, int(acq.delivered_t_us) + delivery_delay_us)
                            if arr_us == t_us and delivery_delay_us == 0:
                                res = _process_radio_arrival(
                                    ekf, banks, calibrator, int(h_action), acq, arr_us, t0_us,
                                    n_neighbors, min_common_rx, fixed_gain,
                                )
                                if res["outcome"] in ("accepted", "accepted_fixed_gain", "accepted_recovered"):
                                    last_accepted_t_s = res["delivery_t_s"]
                                    last_accepted_residual_m = res["residual_m"]
                                    last_accepted_length = int(h_action)
                                    last_accepted_spread_m = res["spread"]
                                    last_fix_rejected = 0
                                else:
                                    last_fix_rejected = 1
                            else:
                                heapq.heappush(pending, (arr_us, seq_ctr, int(h_action), acq))
                                seq_ctr += 1
                        else:
                            last_fix_rejected = 1

                    slot_global += 1

    columns = [
        "fold",
        "state_id",
        "history_policy",
        "t_s",
        "block",
        "slot",
        "action",
        "gain",
        "loss_skip",
        "loss_action",
        "fix_ok",
        "fix_accepted",
        *_SNAPSHOT_FEATURE_NAMES,
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def fit_gain_model(
    df: pd.DataFrame,
    feature_mode: str = "full",
    max_depth: int = 3,
    learning_rate: float = 0.05,
    max_iter: int = 100,
    min_samples_leaf: int = 30,
    early_stopping: bool = False,
    random_state: int = 42,
) -> HistGradientBoostingRegressor:
    """Fit a gradient-boosted regressor predicting per-burst error-integral gain."""
    sub = df[df["action"] > 0]
    if sub.empty:
        raise ValueError("No nonzero action rows available to fit gain model")

    X = _dataframe_features(sub, feature_mode=feature_mode)
    y = sub["gain"].to_numpy(dtype=np.float64)
    model = HistGradientBoostingRegressor(
        max_depth=max_depth,
        learning_rate=learning_rate,
        max_iter=max_iter,
        min_samples_leaf=min_samples_leaf,
        early_stopping=early_stopping,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


def candidate_lambdas(
    df: pd.DataFrame,
    model: object,
    feature_mode: str = "full",
) -> list[float]:
    """Return ``[0.0]`` plus positive 25/50/75/90th percentiles of ``pred_gain / action``."""
    sub = df[df["action"] > 0]
    if sub.empty:
        return [0.0]
    X = _dataframe_features(sub, feature_mode=feature_mode)
    pred = np.asarray(model.predict(X), dtype=np.float64)
    actions = sub["action"].to_numpy(dtype=np.float64)
    ratio = pred / actions
    pos = ratio[ratio > 0.0]
    vals = [0.0]
    if pos.size > 0:
        for p in np.percentile(pos, [25, 50, 75, 90]):
            vals.append(float(p))
    return sorted(set(vals))
