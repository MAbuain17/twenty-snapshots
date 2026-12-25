"""Chronological microsecond event-loop replay and isolated counterfactual rollouts.

No ground-truth table is ever accepted by this module, and policies receive
only past-only ``PolicySnapshot`` summaries prior to radio acquisition.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import heapq
import numpy as np

from .budget import (
    BLOCK_US,
    SLOTS_PER_BLOCK,
    SLOT_US,
    feasible as budget_feasible,
)
from .filter import FilterParams, PlanarEKF
from .io import AcquisitionResult, MeteredRadioReader, MotionEvent
from .motion import MotionParams, MotionPreprocessor
from .policies import (
    BasePolicy,
    InertialOnlyPolicy,
    PolicySnapshot,
    UnrestrictedRadioPolicy,
)
from .radio import RadioBank, RadioCalibrator


def _select_bank(banks: RadioBank | Mapping[int, RadioBank], length: int) -> RadioBank:
    """Resolve either a single ``RadioBank`` or a length-keyed bank mapping."""
    if isinstance(banks, Mapping):
        if length in banks:
            return banks[length]
        # Fall back to the closest available length only if an exact key is absent (e.g. init_rows).
        nearest = min(banks.keys(), key=lambda k: (abs(k - length), -k))
        return banks[nearest]
    return banks


@dataclass
class ReplayResult:
    """Complete output logs and budget accounting for one replay run."""

    walk: str
    method: str
    phase: int
    seed: int
    budget: int
    block_offset_s: float
    elapsed_s: float
    charged_snapshots: int
    delivered_snapshots: int
    init_charged: int
    n_blocks: int
    excluded_tail_s: float
    action_log: list[dict]
    track_log: dict[str, np.ndarray]
    update_events: list[dict]
    fallback_count: int


@dataclass
class ReplayState:
    """Cloneable pre-decision replay state for isolated counterfactual branching."""

    t_us: int
    t0_us: int
    ekf: PlanarEKF
    motion: MotionPreprocessor
    last_accepted_t_s: float
    last_accepted_residual_m: float
    last_accepted_length: int
    last_accepted_spread_m: float
    last_fix_rejected: int
    last_action_key: int
    pending_arrivals: list[tuple[int, int, int, AcquisitionResult]]
    next_seq: int
    last_rms_yaw_rate_0p5s: float = 0.0
    snap: PolicySnapshot | None = None


def clone_state(state: ReplayState) -> ReplayState:
    """Deep-copy filter, motion preprocessor, and pending arrivals for branching."""
    return ReplayState(
        t_us=int(state.t_us),
        t0_us=int(state.t0_us),
        ekf=state.ekf.clone(),
        motion=state.motion.clone(),
        last_accepted_t_s=float(state.last_accepted_t_s),
        last_accepted_residual_m=float(state.last_accepted_residual_m),
        last_accepted_length=int(state.last_accepted_length),
        last_accepted_spread_m=float(state.last_accepted_spread_m),
        last_fix_rejected=int(state.last_fix_rejected),
        last_action_key=int(state.last_action_key),
        pending_arrivals=list(state.pending_arrivals),
        next_seq=int(state.next_seq),
        last_rms_yaw_rate_0p5s=float(state.last_rms_yaw_rate_0p5s),
        snap=state.snap,
    )


def build_snapshot(
    motion: MotionPreprocessor,
    ekf: PlanarEKF,
    rel_t_s: float,
    block_idx: int,
    slot_idx_in_block: int,
    remaining_budget: int,
    slots_left: int,
    last_accepted_t_s: float,
    last_accepted_residual_m: float,
    last_accepted_length: int,
    last_accepted_spread_m: float,
    last_fix_rejected: int,
    rms_yaw_rate_0p5s: float = 0.0,
) -> PolicySnapshot:
    """Construct a past-only ``PolicySnapshot`` from current causal state."""
    return PolicySnapshot(
        slot_idx_in_block=int(slot_idx_in_block),
        block_idx=int(block_idx),
        t_s=float(rel_t_s),
        rms_yaw_rate_0p5s=float(rms_yaw_rate_0p5s),
        step_regularity=float(motion.step_regularity),
        time_since_last_fix_s=max(0.0, float(rel_t_s - last_accepted_t_s)),
        pos_cov_trace=float(ekf.pos_trace),
        last_accepted_residual_m=float(last_accepted_residual_m),
        last_accepted_length=int(last_accepted_length),
        last_accepted_spread_m=float(last_accepted_spread_m),
        last_fix_rejected=int(last_fix_rejected),
        speed_est=float(motion.speed_est),
        remaining_budget=int(remaining_budget),
        slots_left=int(slots_left),
    )


def _apply_motion_event(
    motion: MotionPreprocessor,
    ekf: PlanarEKF,
    ev: MotionEvent,
) -> float:
    """Feed one inertial sample to the preprocessor, propagate EKF, return RMS yaw rate."""
    m_out = motion.process(ev)
    if m_out.step is not None:
        # Use m_out.dt_s rather than inter-step dt so continuous process noise is not double-counted.
        ekf.propagate_step(m_out.step.stride_m, m_out.step.heading_rad, m_out.dt_s)
    else:
        ekf.propagate_time(m_out.dt_s)
    return float(m_out.rms_yaw_rate_0p5s)


@dataclass(frozen=True)
class MotionCache:
    """Precomputed strictly causal IMU outputs for repeated replays over one recording.

    Each entry k depends solely on events[0..k] and never on CIR, reference, or policy.
    """

    outputs: list
    step_regularities: list[float]
    speed_ests: list[float]
    fallback_counts: list[int]


class _MotionCacheCursor:
    """Duck-typed read-only cursor presenting MotionPreprocessor properties from a MotionCache."""

    def __init__(self, cache: MotionCache) -> None:
        self._cache = cache
        self._last_idx = -1
        self.step_regularity = 0.0
        self.speed_est = 0.0
        self.fallback_count = 0

    def advance_to(self, idx: int, ekf: PlanarEKF) -> float:
        m_out = self._cache.outputs[idx]
        if m_out.step is not None:
            ekf.propagate_step(m_out.step.stride_m, m_out.step.heading_rad, m_out.dt_s)
        else:
            ekf.propagate_time(m_out.dt_s)
        self._last_idx = idx
        self.step_regularity = self._cache.step_regularities[idx]
        self.speed_est = self._cache.speed_ests[idx]
        self.fallback_count = self._cache.fallback_counts[idx]
        return float(m_out.rms_yaw_rate_0p5s)

    def clone(self) -> _MotionCacheCursor:
        dup = _MotionCacheCursor(self._cache)
        dup._last_idx = self._last_idx
        dup.step_regularity = self.step_regularity
        dup.speed_est = self.speed_est
        dup.fallback_count = self.fallback_count
        return dup


def precompute_motion(
    events: list[MotionEvent] | tuple[MotionEvent, ...],
    motion_params: MotionParams,
) -> MotionCache:
    """Run causal ``MotionPreprocessor`` once over ``events`` and cache outputs."""
    proc = MotionPreprocessor(motion_params)
    outputs = []
    regs: list[float] = []
    speeds: list[float] = []
    fbs: list[int] = []
    for ev in events:
        outputs.append(proc.process(ev))
        regs.append(float(proc.step_regularity))
        speeds.append(float(proc.speed_est))
        fbs.append(int(proc.fallback_count))
    return MotionCache(outputs=outputs, step_regularities=regs, speed_ests=speeds, fallback_counts=fbs)


def _process_radio_arrival(
    ekf: PlanarEKF,
    banks: RadioBank | Mapping[int, RadioBank],
    calibrator: RadioCalibrator,
    req_L: int,
    acq: AcquisitionResult,
    arrival_t_us: int,
    t0_us: int,
    n_neighbors: int,
    min_common_rx: int,
    fixed_gain: float | None,
) -> dict:
    """Resolve one delivered radio burst against bank, calibrator, and EKF."""
    delivery_t_s = float((arrival_t_us - t0_us) * 1e-6)
    if acq.cir_burst is None or acq.delivered_rows <= 0:
        return {
            "delivery_t_s": delivery_t_s,
            "delivered_rows": int(acq.delivered_rows),
            "outcome": "failed_acquisition",
            "mahalanobis_sq": float("nan"),
            "nn_dist": float("nan"),
            "spread": float("nan"),
            "n_common_rx": 0,
            "recovered": False,
            "pre_xy": None,
            "post_xy": None,
            "residual_m": float("nan"),
        }

    bank = _select_bank(banks, req_L)
    fix = bank.query(
        acq.cir_burst,
        n_neighbors=n_neighbors,
        min_common_rx=min_common_rx,
    )
    if not fix.ok or fix.xy is None:
        return {
            "delivery_t_s": delivery_t_s,
            "delivered_rows": int(acq.delivered_rows),
            "outcome": "failed_radio",
            "mahalanobis_sq": float("nan"),
            "nn_dist": float(fix.nn_dist),
            "spread": float(fix.spread),
            "n_common_rx": int(fix.n_common_rx),
            "recovered": False,
            "pre_xy": None,
            "post_xy": None,
            "residual_m": float("nan"),
        }

    cov = calibrator.covariance(req_L, fix.spread)
    upd = ekf.update_radio(fix.xy, cov, fixed_gain=fixed_gain)
    if upd.accepted:
        if fixed_gain is not None:
            outcome = "accepted_fixed_gain"
        elif upd.recovered:
            outcome = "accepted_recovered"
        else:
            outcome = "accepted"
        residual_m = float(np.linalg.norm(upd.innovation))
    else:
        outcome = "rejected_gate"
        residual_m = float("nan")

    return {
        "delivery_t_s": delivery_t_s,
        "delivered_rows": int(acq.delivered_rows),
        "outcome": outcome,
        "mahalanobis_sq": float(upd.mahalanobis_sq),
        "nn_dist": float(fix.nn_dist),
        "spread": float(fix.spread),
        "n_common_rx": int(fix.n_common_rx),
        "recovered": bool(upd.recovered),
        "pre_xy": np.asarray(upd.pre_xy, dtype=np.float64),
        "post_xy": np.asarray(upd.post_xy, dtype=np.float64),
        "residual_m": residual_m,
    }


def _apply_arrival_to_log(
    log_row: dict,
    res: dict,
) -> None:
    log_row["delivery_t_s"] = res["delivery_t_s"]
    log_row["delivered_rows"] = res["delivered_rows"]
    log_row["outcome"] = res["outcome"]
    log_row["mahalanobis_sq"] = res["mahalanobis_sq"]
    log_row["nn_dist"] = res["nn_dist"]
    log_row["spread"] = res["spread"]
    log_row["n_common_rx"] = res["n_common_rx"]
    log_row["recovered"] = res["recovered"]
    if res["pre_xy"] is not None:
        log_row["pre_xy_x"] = float(res["pre_xy"][0])
        log_row["pre_xy_y"] = float(res["pre_xy"][1])
    if res["post_xy"] is not None:
        log_row["post_xy_x"] = float(res["post_xy"][0])
        log_row["post_xy_y"] = float(res["post_xy"][1])


def initialize_replay_filter(
    radio_reader: MeteredRadioReader,
    banks: RadioBank | Mapping[int, RadioBank],
    calibrator: RadioCalibrator,
    filter_params: FilterParams,
    t0_us: int,
    init_rows: int = 20,
    fallback_init_xy: tuple[float, float] | np.ndarray = (0.0, 0.0),
    fallback_init_cov: np.ndarray | None = None,
    n_neighbors: int = 5,
    min_common_rx: int = 2,
) -> tuple[PlanarEKF, int, int, float, int, float, int]:
    """Acquire the shared initial fix and initialize a ``PlanarEKF``.

    On initial failure, uses the caller-supplied training centroid and inflated
    covariance (``25.0 * I_2`` by default) without consulting ground truth.
    """
    if fallback_init_cov is None:
        fb_cov = 25.0 * np.eye(2, dtype=np.float64)
    else:
        fb_cov = np.asarray(fallback_init_cov, dtype=np.float64).reshape(2, 2)
    fb_xy = np.asarray(fallback_init_xy, dtype=np.float64).reshape(2)

    init_acq = radio_reader.acquire_initial(init_rows)
    init_charged = int(radio_reader.charged_snapshots)
    init_delivered = int(radio_reader.delivered_snapshots)

    init_fix = None
    if init_acq.ok and init_acq.cir_burst is not None and init_acq.delivered_rows > 0:
        bank = _select_bank(banks, init_rows)
        init_fix = bank.query(
            init_acq.cir_burst,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx,
        )

    ekf = PlanarEKF(filter_params)
    if init_fix is not None and init_fix.ok and init_fix.xy is not None:
        init_cov = calibrator.covariance(init_rows, init_fix.spread)
        ekf.init(init_fix.xy, init_cov)
        deliv_us = init_acq.delivered_t_us if init_acq.delivered_t_us is not None else t0_us
        last_accepted_t_s = max(0.0, float((int(deliv_us) - t0_us) * 1e-6))
        last_accepted_length = int(init_rows)
        last_accepted_spread_m = float(init_fix.spread)
        last_fix_rejected = 0
    else:
        ekf.init(fb_xy, fb_cov)
        last_accepted_t_s = 0.0
        last_accepted_length = 0
        last_accepted_spread_m = 0.0
        last_fix_rejected = 1

    return (
        ekf,
        init_charged,
        init_delivered,
        last_accepted_t_s,
        last_accepted_length,
        last_accepted_spread_m,
        last_fix_rejected,
    )


def _empty_track_log(n_score: int) -> dict[str, np.ndarray]:
    return {
        "t_s": np.empty(n_score, dtype=np.float64),
        "x": np.empty(n_score, dtype=np.float64),
        "y": np.empty(n_score, dtype=np.float64),
        "p_xx": np.empty(n_score, dtype=np.float64),
        "p_yy": np.empty(n_score, dtype=np.float64),
        "p_xy": np.empty(n_score, dtype=np.float64),
        "p_trace": np.empty(n_score, dtype=np.float64),
        "bias": np.empty(n_score, dtype=np.float64),
        "stride_scale": np.empty(n_score, dtype=np.float64),
        "last_fix_age_s": np.empty(n_score, dtype=np.float64),
        "action_key": np.empty(n_score, dtype=np.int64),
    }


def rollout_branch(
    state: ReplayState,
    events: list[MotionEvent] | tuple[MotionEvent, ...],
    motion_idx: int,
    radio_reader: MeteredRadioReader,
    banks: RadioBank | Mapping[int, RadioBank],
    calibrator: RadioCalibrator,
    action: int,
    horizon_s: float = 2.0,
    eval_dt_s: float = 0.1,
    delivery_delay_us: int = 0,
    n_neighbors: int = 5,
    min_common_rx: int = 2,
    fixed_gain: float | None = None,
    motion_cache: MotionCache | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Roll one isolated counterfactual action forward with no further radio requests.

    Returns ``(grid_t_s, xy_traj, info)`` on the ``eval_dt_s`` grid over
    ``(t_us, t_us + horizon_s]``.
    """
    st = clone_state(state)
    branch_reader = radio_reader.make_branch_reader()
    t0_us = st.t0_us
    branch_start_us = st.t_us
    eval_dt_us = int(round(eval_dt_s * 1e6))
    n_steps = max(1, int(round(horizon_s / eval_dt_s)))
    horizon_us = n_steps * eval_dt_us
    end_us = branch_start_us + horizon_us

    grid_t_us = [branch_start_us + (k + 1) * eval_dt_us for k in range(n_steps)]
    grid_t_s = np.array([(tu - t0_us) * 1e-6 for tu in grid_t_us], dtype=np.float64)
    xy_traj = np.empty((n_steps, 2), dtype=np.float64)

    pending: list[tuple[int, int, int, AcquisitionResult, bool]] = []
    for arr_us, seq, req_L, acq in st.pending_arrivals:
        heapq.heappush(pending, (arr_us, seq, req_L, acq, False))
    seq_ctr = st.next_seq

    info: dict = {
        "fix_ok": False,
        "fix_accepted": False,
        "delivered_t_s": float("nan"),
        "requested_L": int(action),
        "outcome": "skip" if action == 0 else "failed_acquisition",
        "spread": float("nan"),
        "nn_dist": float("nan"),
    }

    if action > 0:
        acq = branch_reader.acquire(branch_start_us, int(action), window_us=SLOT_US)
        if acq.ok and acq.delivered_t_us is not None:
            arr_us = max(branch_start_us, int(acq.delivered_t_us) + int(delivery_delay_us))
            info["delivered_t_s"] = float((arr_us - t0_us) * 1e-6)
            if arr_us == branch_start_us and delivery_delay_us == 0:
                res = _process_radio_arrival(
                    st.ekf, banks, calibrator, int(action), acq, arr_us, t0_us,
                    n_neighbors, min_common_rx, fixed_gain,
                )
                info["fix_ok"] = res["outcome"] != "failed_radio" and res["outcome"] != "failed_acquisition"
                info["fix_accepted"] = res["outcome"] in ("accepted", "accepted_fixed_gain", "accepted_recovered")
                info["outcome"] = res["outcome"]
                info["spread"] = res["spread"]
                info["nn_dist"] = res["nn_dist"]
            else:
                heapq.heappush(pending, (arr_us, seq_ctr, int(action), acq, True))
                seq_ctr += 1

    m_idx = int(motion_idx)
    n_events = len(events)
    g_idx = 0
    _INF = 1 << 62

    while g_idx < n_steps:
        next_m_us = int(events[m_idx].t_us) if m_idx < n_events and int(events[m_idx].t_us) <= end_us else _INF
        next_a_us = pending[0][0] if pending and pending[0][0] <= end_us else _INF
        next_g_us = grid_t_us[g_idx]

        t_us = min(next_m_us, next_a_us, next_g_us)

        while m_idx < n_events and int(events[m_idx].t_us) == t_us:
            if motion_cache is not None:
                m_out = motion_cache.outputs[m_idx]
                if m_out.step is not None:
                    st.ekf.propagate_step(m_out.step.stride_m, m_out.step.heading_rad, m_out.dt_s)
                else:
                    st.ekf.propagate_time(m_out.dt_s)
            else:
                _apply_motion_event(st.motion, st.ekf, events[m_idx])
            m_idx += 1

        while pending and pending[0][0] <= t_us:
            arr_us, _seq, req_L, acq, is_branch_action = heapq.heappop(pending)
            res = _process_radio_arrival(
                st.ekf, banks, calibrator, req_L, acq, arr_us, t0_us,
                n_neighbors, min_common_rx, fixed_gain,
            )
            if is_branch_action:
                info["fix_ok"] = res["outcome"] != "failed_radio" and res["outcome"] != "failed_acquisition"
                info["fix_accepted"] = res["outcome"] in ("accepted", "accepted_fixed_gain", "accepted_recovered")
                info["outcome"] = res["outcome"]
                info["spread"] = res["spread"]
                info["nn_dist"] = res["nn_dist"]

        if g_idx < n_steps and grid_t_us[g_idx] == t_us:
            xy_traj[g_idx] = st.ekf.xy
            g_idx += 1

    return grid_t_s, xy_traj, info


def run_replay(
    walk: str,
    events: list[MotionEvent] | tuple[MotionEvent, ...],
    radio_reader: MeteredRadioReader,
    banks: RadioBank | Mapping[int, RadioBank],
    calibrator: RadioCalibrator,
    motion_params: MotionParams,
    filter_params: FilterParams,
    policy: BasePolicy,
    budget: int = 20,
    start_s: float = 0.25,
    block_offset_s: float = 0.0,
    init_rows: int = 20,
    fallback_init_xy: tuple[float, float] | np.ndarray = (0.0, 0.0),
    fallback_init_cov: np.ndarray | None = None,
    score_dt_s: float = 0.10,
    delivery_delay_s: float = 0.0,
    fixed_gain: float | None = None,
    n_neighbors: int = 5,
    min_common_rx: int = 2,
    phase: int = 0,
    seed: int = 0,
    motion_cache: MotionCache | None = None,
) -> ReplayResult:
    """Execute one causal chronological replay over complete 5-second blocks."""
    if not events:
        raise ValueError("events must be non-empty")

    policy.reset()
    t0_us = int(events[0].t_us)
    start_us = t0_us + int(round((float(start_s) + float(block_offset_s)) * 1e6))
    walk_end_us = int(events[-1].t_us)
    delivery_delay_us = int(round(float(delivery_delay_s) * 1e6))
    score_dt_us = int(round(float(score_dt_s) * 1e6))

    available_us = max(0, walk_end_us - start_us)
    n_blocks = int(available_us // BLOCK_US)
    blocks_end_us = start_us + n_blocks * BLOCK_US
    excluded_tail_s = float((walk_end_us - blocks_end_us) * 1e-6)
    elapsed_s = float((blocks_end_us - start_us) * 1e-6)

    (
        ekf,
        init_charged,
        init_delivered,
        last_accepted_t_s,
        last_accepted_length,
        last_accepted_spread_m,
        last_fix_rejected,
    ) = initialize_replay_filter(
        radio_reader=radio_reader,
        banks=banks,
        calibrator=calibrator,
        filter_params=filter_params,
        t0_us=t0_us,
        init_rows=init_rows,
        fallback_init_xy=fallback_init_xy,
        fallback_init_cov=fallback_init_cov,
        n_neighbors=n_neighbors,
        min_common_rx=min_common_rx,
    )

    motion: MotionPreprocessor | _MotionCacheCursor = (
        _MotionCacheCursor(motion_cache) if motion_cache is not None else MotionPreprocessor(motion_params)
    )
    last_rms_yaw_rate_0p5s = 0.0
    last_accepted_residual_m = 0.0
    last_action_key = -1
    remaining_budget = int(budget)

    total_slots = n_blocks * SLOTS_PER_BLOCK
    n_score = (int((blocks_end_us - start_us) // score_dt_us) + 1) if n_blocks > 0 else 0
    track_log = _empty_track_log(n_score)
    action_log: list[dict] = []
    update_events: list[dict] = []

    pending: list[tuple[int, int, int, AcquisitionResult, dict]] = []
    seq_ctr = 0
    m_idx = 0
    n_events = len(events)
    slot_global = 0
    score_idx = 0
    _INF = 1 << 62

    def _record_arrival(arr_us: int, req_L: int, acq: AcquisitionResult, log_row: dict) -> None:
        nonlocal last_accepted_t_s, last_accepted_residual_m, last_accepted_length
        nonlocal last_accepted_spread_m, last_fix_rejected
        res = _process_radio_arrival(
            ekf, banks, calibrator, req_L, acq, arr_us, t0_us,
            n_neighbors, min_common_rx, fixed_gain,
        )
        _apply_arrival_to_log(log_row, res)
        if res["outcome"] in ("accepted", "accepted_fixed_gain", "accepted_recovered"):
            last_accepted_t_s = res["delivery_t_s"]
            last_accepted_residual_m = res["residual_m"]
            last_accepted_length = int(req_L)
            last_accepted_spread_m = res["spread"]
            last_fix_rejected = 0
            update_events.append(
                {
                    "t_s": res["delivery_t_s"],
                    "pre_xy": res["pre_xy"].tolist(),
                    "post_xy": res["post_xy"].tolist(),
                    "requested_L": int(req_L),
                }
            )
        else:
            last_fix_rejected = 1

    while True:
        next_m_us = int(events[m_idx].t_us) if m_idx < n_events and int(events[m_idx].t_us) <= blocks_end_us else _INF
        next_a_us = pending[0][0] if pending and pending[0][0] <= blocks_end_us else _INF
        next_s_us = (start_us + slot_global * SLOT_US) if slot_global < total_slots else _INF
        next_g_us = (start_us + score_idx * score_dt_us) if score_idx < n_score else _INF

        t_us = min(next_m_us, next_a_us, next_s_us, next_g_us)
        if t_us == _INF:
            break
        rel_t_s = float((t_us - t0_us) * 1e-6)

        # 1. Inertial propagation up to and including t_us.
        while m_idx < n_events and int(events[m_idx].t_us) == t_us:
            if isinstance(motion, _MotionCacheCursor):
                last_rms_yaw_rate_0p5s = motion.advance_to(m_idx, ekf)
            else:
                last_rms_yaw_rate_0p5s = _apply_motion_event(motion, ekf, events[m_idx])
            m_idx += 1

        # 2. Completion of prior scheduled radio requests with arrival <= t_us.
        while pending and pending[0][0] <= t_us:
            arr_us, _seq, req_L, acq, log_row = heapq.heappop(pending)
            _record_arrival(arr_us, req_L, acq, log_row)

        # 3. New policy decision at slot timestamp t_us.
        immediate_item: tuple[int, int, AcquisitionResult, dict] | None = None
        if slot_global < total_slots and (start_us + slot_global * SLOT_US) == t_us:
            block_idx = slot_global // SLOTS_PER_BLOCK
            slot_in_block = slot_global % SLOTS_PER_BLOCK
            if slot_in_block == 0:
                remaining_budget = int(budget)
            slots_left = SLOTS_PER_BLOCK - slot_in_block

            if policy.enforces_budget:
                allowed = budget_feasible(remaining_budget, slots_left, policy.actions)
            else:
                allowed = policy.actions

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
            action, forced = policy.choose(snap, allowed, remaining_budget, slots_left)
            if policy.enforces_budget:
                if action not in allowed:
                    raise ValueError(
                        f"Policy {policy.name} chose infeasible action={action} "
                        f"at block={block_idx}, slot={slot_in_block}, allowed={allowed}"
                    )
                balance_before = remaining_budget
                balance_after = remaining_budget - int(action)
                remaining_budget = balance_after
            else:
                balance_before = remaining_budget
                balance_after = remaining_budget

            last_action_key = int(action)
            log_row: dict = {
                "walk": walk,
                "method": policy.name,
                "phase": int(phase),
                "seed": int(seed),
                "block": int(block_idx),
                "slot": int(slot_in_block),
                "t_s": rel_t_s,
                "requested_L": int(action),
                "balance_before": int(balance_before),
                "balance_after": int(balance_after),
                "delivery_t_s": float("nan"),
                "delivered_rows": 0,
                "outcome": "skip" if action == 0 else "failed_acquisition",
                "forced": bool(forced),
                "mahalanobis_sq": float("nan"),
                "nn_dist": float("nan"),
                "spread": float("nan"),
                "n_common_rx": 0,
                "recovered": False,
                "pre_xy_x": float("nan"),
                "pre_xy_y": float("nan"),
                "post_xy_x": float("nan"),
                "post_xy_y": float("nan"),
            }
            action_log.append(log_row)

            if action > 0:
                acq = radio_reader.acquire(t_us, int(action), window_us=SLOT_US)
                if acq.ok and acq.delivered_t_us is not None:
                    arr_us = max(t_us, int(acq.delivered_t_us) + delivery_delay_us)
                    if arr_us == t_us and delivery_delay_us == 0:
                        immediate_item = (arr_us, int(action), acq, log_row)
                    else:
                        heapq.heappush(pending, (arr_us, seq_ctr, int(action), acq, log_row))
                        seq_ctr += 1
                else:
                    log_row["delivered_rows"] = int(acq.delivered_rows)
                    log_row["outcome"] = "failed_acquisition"
                    last_fix_rejected = 1

            slot_global += 1

        # 4. Immediate availability check for zero-delay arrivals at t_us.
        if immediate_item is not None:
            arr_us, req_L, acq, log_row = immediate_item
            _record_arrival(arr_us, req_L, acq, log_row)

        # 5. Record output on the 10 Hz scoring clock.
        if score_idx < n_score and (start_us + score_idx * score_dt_us) == t_us:
            xy = ekf.xy
            cov = ekf.pos_cov
            track_log["t_s"][score_idx] = rel_t_s
            track_log["x"][score_idx] = float(xy[0])
            track_log["y"][score_idx] = float(xy[1])
            track_log["p_xx"][score_idx] = float(cov[0, 0])
            track_log["p_yy"][score_idx] = float(cov[1, 1])
            track_log["p_xy"][score_idx] = float(cov[0, 1])
            track_log["p_trace"][score_idx] = float(cov[0, 0] + cov[1, 1])
            track_log["bias"][score_idx] = float(ekf.bias)
            track_log["stride_scale"][score_idx] = float(ekf.stride_scale)
            track_log["last_fix_age_s"][score_idx] = max(0.0, float(rel_t_s - last_accepted_t_s))
            track_log["action_key"][score_idx] = int(last_action_key)
            score_idx += 1

    # Any arrivals pushed past blocks_end_us (e.g. by delivery_delay_s) remain failed_acquisition.
    for _arr_us, _seq, _req_L, acq, log_row in pending:
        log_row["delivered_rows"] = int(acq.delivered_rows)
        log_row["outcome"] = "failed_acquisition"

    return ReplayResult(
        walk=walk,
        method=policy.name,
        phase=int(phase),
        seed=int(seed),
        budget=int(budget),
        block_offset_s=float(block_offset_s),
        elapsed_s=elapsed_s,
        charged_snapshots=int(radio_reader.charged_snapshots) - init_charged,
        delivered_snapshots=int(radio_reader.delivered_snapshots) - init_delivered,
        init_charged=init_charged,
        n_blocks=n_blocks,
        excluded_tail_s=excluded_tail_s,
        action_log=action_log,
        track_log=track_log,
        update_events=update_events,
        fallback_count=int(motion.fallback_count),
    )


def run_dense_replay(
    mode: str,
    walk: str,
    events: list[MotionEvent] | tuple[MotionEvent, ...],
    radio_reader: MeteredRadioReader,
    banks: RadioBank | Mapping[int, RadioBank],
    calibrator: RadioCalibrator,
    motion_params: MotionParams,
    filter_params: FilterParams,
    burst_length: int = 20,
    start_s: float = 0.25,
    block_offset_s: float = 0.0,
    init_rows: int = 20,
    fallback_init_xy: tuple[float, float] | np.ndarray = (0.0, 0.0),
    fallback_init_cov: np.ndarray | None = None,
    score_dt_s: float = 0.10,
    delivery_delay_s: float = 0.0,
    fixed_gain: float | None = None,
    n_neighbors: int = 5,
    min_common_rx: int = 2,
) -> ReplayResult:
    """Run Stage 02 diagnostic replays: ``inertial_only``, ``radio_only``, or ``dense_fusion``."""
    if mode == "inertial_only":
        return run_replay(
            walk=walk,
            events=events,
            radio_reader=radio_reader,
            banks=banks,
            calibrator=calibrator,
            motion_params=motion_params,
            filter_params=filter_params,
            policy=InertialOnlyPolicy(name="inertial_only"),
            budget=0,
            start_s=start_s,
            block_offset_s=block_offset_s,
            init_rows=init_rows,
            fallback_init_xy=fallback_init_xy,
            fallback_init_cov=fallback_init_cov,
            score_dt_s=score_dt_s,
            delivery_delay_s=delivery_delay_s,
            fixed_gain=fixed_gain,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx,
        )

    if mode == "dense_fusion":
        return run_replay(
            walk=walk,
            events=events,
            radio_reader=radio_reader,
            banks=banks,
            calibrator=calibrator,
            motion_params=motion_params,
            filter_params=filter_params,
            policy=UnrestrictedRadioPolicy(length=burst_length, name=f"dense_fusion_L{burst_length}"),
            budget=burst_length * SLOTS_PER_BLOCK,
            start_s=start_s,
            block_offset_s=block_offset_s,
            init_rows=init_rows,
            fallback_init_xy=fallback_init_xy,
            fallback_init_cov=fallback_init_cov,
            score_dt_s=score_dt_s,
            delivery_delay_s=delivery_delay_s,
            fixed_gain=fixed_gain,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx,
        )

    if mode != "radio_only":
        raise ValueError(f"Unknown dense replay mode={mode!r}")

    if not events:
        raise ValueError("events must be non-empty")

    t0_us = int(events[0].t_us)
    start_us = t0_us + int(round((float(start_s) + float(block_offset_s)) * 1e6))
    walk_end_us = int(events[-1].t_us)
    delivery_delay_us = int(round(float(delivery_delay_s) * 1e6))
    score_dt_us = int(round(float(score_dt_s) * 1e6))

    available_us = max(0, walk_end_us - start_us)
    n_blocks = int(available_us // BLOCK_US)
    blocks_end_us = start_us + n_blocks * BLOCK_US
    excluded_tail_s = float((walk_end_us - blocks_end_us) * 1e-6)
    elapsed_s = float((blocks_end_us - start_us) * 1e-6)

    (
        ekf,
        init_charged,
        init_delivered,
        last_accepted_t_s,
        _last_accepted_length,
        _last_accepted_spread_m,
        _last_fix_rejected,
    ) = initialize_replay_filter(
        radio_reader=radio_reader,
        banks=banks,
        calibrator=calibrator,
        filter_params=filter_params,
        t0_us=t0_us,
        init_rows=init_rows,
        fallback_init_xy=fallback_init_xy,
        fallback_init_cov=fallback_init_cov,
        n_neighbors=n_neighbors,
        min_common_rx=min_common_rx,
    )
    held_xy = ekf.xy.copy()
    held_cov = calibrator.covariance(init_rows, _last_accepted_spread_m) if _last_accepted_length > 0 else (25.0 * np.eye(2))

    total_slots = n_blocks * SLOTS_PER_BLOCK
    n_score = (int((blocks_end_us - start_us) // score_dt_us) + 1) if n_blocks > 0 else 0
    track_log = _empty_track_log(n_score)
    action_log: list[dict] = []
    update_events: list[dict] = []
    pending: list[tuple[int, int, AcquisitionResult, dict]] = []
    seq_ctr = 0
    slot_global = 0
    score_idx = 0
    method_name = f"radio_only_L{burst_length}"
    _INF = 1 << 62

    def _apply_hold(arr_us: int, acq: AcquisitionResult, log_row: dict) -> None:
        nonlocal held_xy, held_cov, last_accepted_t_s
        delivery_t_s = float((arr_us - t0_us) * 1e-6)
        log_row["delivery_t_s"] = delivery_t_s
        log_row["delivered_rows"] = int(acq.delivered_rows)
        if acq.cir_burst is None or acq.delivered_rows <= 0:
            log_row["outcome"] = "failed_acquisition"
            return
        bank = _select_bank(banks, burst_length)
        fix = bank.query(acq.cir_burst, n_neighbors=n_neighbors, min_common_rx=min_common_rx)
        log_row["nn_dist"] = float(fix.nn_dist)
        log_row["spread"] = float(fix.spread)
        log_row["n_common_rx"] = int(fix.n_common_rx)
        if not fix.ok or fix.xy is None:
            log_row["outcome"] = "failed_radio"
            return
        pre_xy = held_xy.copy()
        held_xy = np.asarray(fix.xy, dtype=np.float64).reshape(2)
        held_cov = calibrator.covariance(burst_length, fix.spread)
        last_accepted_t_s = delivery_t_s
        log_row["outcome"] = "accepted"
        log_row["pre_xy_x"] = float(pre_xy[0])
        log_row["pre_xy_y"] = float(pre_xy[1])
        log_row["post_xy_x"] = float(held_xy[0])
        log_row["post_xy_y"] = float(held_xy[1])
        update_events.append(
            {
                "t_s": delivery_t_s,
                "pre_xy": pre_xy.tolist(),
                "post_xy": held_xy.tolist(),
                "requested_L": int(burst_length),
            }
        )

    while True:
        next_a_us = pending[0][0] if pending and pending[0][0] <= blocks_end_us else _INF
        next_s_us = (start_us + slot_global * SLOT_US) if slot_global < total_slots else _INF
        next_g_us = (start_us + score_idx * score_dt_us) if score_idx < n_score else _INF
        t_us = min(next_a_us, next_s_us, next_g_us)
        if t_us == _INF:
            break
        rel_t_s = float((t_us - t0_us) * 1e-6)

        while pending and pending[0][0] <= t_us:
            arr_us, _seq, acq, log_row = heapq.heappop(pending)
            _apply_hold(arr_us, acq, log_row)

        immediate_hold: tuple[int, AcquisitionResult, dict] | None = None
        if slot_global < total_slots and (start_us + slot_global * SLOT_US) == t_us:
            log_row = {
                "walk": walk,
                "method": method_name,
                "phase": 0,
                "seed": 0,
                "block": int(slot_global // SLOTS_PER_BLOCK),
                "slot": int(slot_global % SLOTS_PER_BLOCK),
                "t_s": rel_t_s,
                "requested_L": int(burst_length),
                "balance_before": 0,
                "balance_after": 0,
                "delivery_t_s": float("nan"),
                "delivered_rows": 0,
                "outcome": "failed_acquisition",
                "forced": False,
                "mahalanobis_sq": float("nan"),
                "nn_dist": float("nan"),
                "spread": float("nan"),
                "n_common_rx": 0,
                "recovered": False,
                "pre_xy_x": float("nan"),
                "pre_xy_y": float("nan"),
                "post_xy_x": float("nan"),
                "post_xy_y": float("nan"),
            }
            action_log.append(log_row)
            acq = radio_reader.acquire(t_us, int(burst_length), window_us=SLOT_US)
            if acq.ok and acq.delivered_t_us is not None:
                arr_us = max(t_us, int(acq.delivered_t_us) + delivery_delay_us)
                if arr_us == t_us and delivery_delay_us == 0:
                    immediate_hold = (arr_us, acq, log_row)
                else:
                    heapq.heappush(pending, (arr_us, seq_ctr, acq, log_row))
                    seq_ctr += 1
            else:
                log_row["delivered_rows"] = int(acq.delivered_rows)
            slot_global += 1

        if immediate_hold is not None:
            _apply_hold(*immediate_hold)

        if score_idx < n_score and (start_us + score_idx * score_dt_us) == t_us:
            track_log["t_s"][score_idx] = rel_t_s
            track_log["x"][score_idx] = float(held_xy[0])
            track_log["y"][score_idx] = float(held_xy[1])
            track_log["p_xx"][score_idx] = float(held_cov[0, 0])
            track_log["p_yy"][score_idx] = float(held_cov[1, 1])
            track_log["p_xy"][score_idx] = float(held_cov[0, 1])
            track_log["p_trace"][score_idx] = float(held_cov[0, 0] + held_cov[1, 1])
            track_log["bias"][score_idx] = 0.0
            track_log["stride_scale"][score_idx] = 1.0
            track_log["last_fix_age_s"][score_idx] = max(0.0, float(rel_t_s - last_accepted_t_s))
            track_log["action_key"][score_idx] = int(burst_length)
            score_idx += 1

    return ReplayResult(
        walk=walk,
        method=method_name,
        phase=0,
        seed=0,
        budget=int(burst_length * SLOTS_PER_BLOCK),
        block_offset_s=float(block_offset_s),
        elapsed_s=elapsed_s,
        charged_snapshots=int(radio_reader.charged_snapshots) - init_charged,
        delivered_snapshots=int(radio_reader.delivered_snapshots) - init_delivered,
        init_charged=init_charged,
        n_blocks=n_blocks,
        excluded_tail_s=excluded_tail_s,
        action_log=action_log,
        track_log=track_log,
        update_events=update_events,
        fallback_count=0,
    )
