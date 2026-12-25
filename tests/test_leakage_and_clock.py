"""Leakage, causality, budget accounting, clock, and isolation tests."""

from __future__ import annotations

import math
import unittest
import numpy as np

from twenty.budget import SLOTS_PER_BLOCK, SLOT_US
from twenty.evaluate import score_replay
from twenty.filter import FilterParams, PlanarEKF
from twenty.io import RawDataset
from twenty.motion import G0, MotionParams, MotionPreprocessor
from twenty.policies import (
    CovarianceTriggerPolicy,
    InertialOnlyPolicy,
    LearnedSchedulerPolicy,
    MotionTriggerPolicy,
    PeriodicPolicy,
    PolicySnapshot,
    RandomBurstPolicy,
)
from twenty.radio import RadioBank, RadioCalibrator
from twenty.replay import (
    ReplayState,
    initialize_replay_filter,
    rollout_branch,
    run_replay,
)


def _yaw_to_quat_xyzw(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)


def _make_synthetic_walk(
    duration_s: float = 15.5,
    fs_hz: float = 100.0,
    turn_start_s: float = 2.0,
    turn_duration_s: float = 2.0,
    turn_angle_rad: float = 0.5 * math.pi,
    seed: int = 123,
) -> RawDataset:
    """Build a synthetic walking dataset with steps, a smooth turn, and smooth CIR."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs_hz
    n = int(round(duration_s * fs_hz)) + 1
    t_s = np.arange(n, dtype=np.float64) * dt
    timestamp = 1_000.0 + t_s

    yaw_rate = np.zeros(n, dtype=np.float64)
    in_turn = (t_s >= turn_start_s) & (t_s < turn_start_s + turn_duration_s)
    yaw_rate[in_turn] = turn_angle_rad / turn_duration_s
    yaw = np.cumsum(yaw_rate) * dt

    speed = 1.2
    vx = speed * np.cos(yaw)
    vy = speed * np.sin(yaw)
    px = np.cumsum(vx) * dt
    py = np.cumsum(vy) * dt
    reference = np.column_stack([px, py])

    # 1.8 Hz walking oscillation cleanly above default step threshold.
    step_wave = 2.5 * np.sin(2.0 * math.pi * 1.8 * t_s)
    acc = np.column_stack([np.zeros(n), np.zeros(n), G0 + step_wave])
    rot = np.column_stack([np.zeros(n), np.zeros(n), yaw_rate])
    mag = np.tile(np.array([20.0, 0.0, -40.0], dtype=np.float64), (n, 1))
    quat = np.vstack([_yaw_to_quat_xyzw(float(y)) for y in yaw])

    # Smooth position-dependent CIR across all 4 receivers so radio queries stay informative.
    taps = np.linspace(0.0, 1.0, 43, dtype=np.float64)
    cir = np.zeros((n, 2, 4, 43), dtype=np.float64)
    anchors = np.array([[0.0, 0.0], [15.0, 0.0], [15.0, 15.0], [0.0, 15.0]], dtype=np.float64)
    for r in range(4):
        dist = np.hypot(px - anchors[r, 0], py - anchors[r, 1])
        center = 0.15 + 0.03 * np.clip(dist, 0.0, 20.0)
        amp = 1.0 / (1.0 + 0.05 * dist)
        env = amp[:, None] * np.exp(-0.5 * ((taps[None, :] - center[:, None]) / 0.08) ** 2)
        cir[:, 0, r, :] = env
        cir[:, 1, r, :] = 0.25 * env
    cir += rng.normal(0.0, 0.002, size=cir.shape)

    return RawDataset.from_arrays(
        name="synthetic_walk",
        timestamp=timestamp,
        cir=cir,
        acc=acc,
        rot=rot,
        mag=mag,
        quat=quat,
        reference=reference,
    )


def _build_banks_and_calibrator(
    ds: RawDataset,
    lengths: tuple[int, ...] = (1, 5, 10, 20),
    step_s: float = 0.25,
) -> tuple[dict[int, RadioBank], RadioCalibrator]:
    arrays = ds.extract_training_arrays()
    banks: dict[int, RadioBank] = {}
    for length in lengths:
        banks[length] = RadioBank.from_training_arrays(
            t_us=arrays["t_us"],
            t_s=arrays["t_s"],
            cir=arrays["cir"],
            xy=arrays["xy"],
            length=length,
            step_s=step_s,
            masked=True,
            min_valid_rx=2,
        )
    calibrator = RadioCalibrator.fit_oof(
        banks=banks,
        n_blocks=3,
        purge_s=0.5,
        n_neighbors=5,
        min_common_rx=2,
        n_spread_bins=3,
        shrinkage=10.0,
        min_eig=0.04,
    )
    return banks, calibrator


def _default_motion_params() -> MotionParams:
    # _yaw_to_quat_xyzw aligns device +X axis with world heading.
    return MotionParams(
        forward_axis=(1.0, 0.0, 0.0),
        yaw_sign=1.0,
        heading_offset_rad=0.0,
        quat_order="xyzw",
    )


class _LinearDummyModel:
    """Simple linear scorer that records every feature matrix passed to predict."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.calls: list[np.ndarray] = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        self.calls.append(arr.copy())
        return arr @ self.weights


class TestLeakageAndClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = _make_synthetic_walk(duration_s=15.5, turn_start_s=2.0, turn_duration_s=2.0)
        cls.banks, cls.calibrator = _build_banks_and_calibrator(cls.ds)
        cls.motion_params = _default_motion_params()
        cls.filter_params = FilterParams()

    def _assert_action_row_equal(self, a: dict, b: dict) -> None:
        self.assertEqual(set(a.keys()), set(b.keys()))
        for key in a:
            va, vb = a[key], b[key]
            if isinstance(va, float) and math.isnan(va):
                self.assertTrue(isinstance(vb, float) and math.isnan(vb), f"key={key}: {va} != {vb}")
            else:
                self.assertEqual(va, vb, f"key={key}: {va!r} != {vb!r}")

    def test_adversarial_hidden_cir_has_zero_effect(self) -> None:
        policy_a = PeriodicPolicy(20, 5, phase=0)
        reader_a = self.ds.make_radio_reader()
        res_a = run_replay(
            walk=self.ds.name,
            events=self.ds.make_motion_events(),
            radio_reader=reader_a,
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=policy_a,
            budget=20,
        )
        purchased = set(reader_a.unique_charged_rows)
        self.assertGreater(len(purchased), 0)
        self.assertLess(len(purchased), len(self.ds.cir))

        rng = np.random.default_rng(999)
        cir_adv = self.ds.cir.copy()
        unpurchased = np.ones(len(cir_adv), dtype=bool)
        unpurchased[list(purchased)] = False
        cir_adv[unpurchased] = rng.uniform(-1e8, 1e8, size=cir_adv[unpurchased].shape)

        ds_adv = RawDataset.from_arrays(
            name=self.ds.name,
            timestamp=self.ds.timestamp.copy(),
            cir=cir_adv,
            acc=self.ds.acc.copy(),
            rot=self.ds.rot.copy(),
            mag=self.ds.mag.copy(),
            quat=self.ds.quat.copy(),
            reference=self.ds.reference.copy(),
        )
        reader_b = ds_adv.make_radio_reader()
        res_b = run_replay(
            walk=ds_adv.name,
            events=ds_adv.make_motion_events(),
            radio_reader=reader_b,
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=PeriodicPolicy(20, 5, phase=0),
            budget=20,
        )

        self.assertEqual(reader_a.unique_charged_rows, reader_b.unique_charged_rows)
        self.assertEqual(len(res_a.action_log), len(res_b.action_log))
        for ra, rb in zip(res_a.action_log, res_b.action_log):
            self._assert_action_row_equal(ra, rb)
        for col in res_a.track_log:
            np.testing.assert_array_equal(res_a.track_log[col], res_b.track_log[col])
        self.assertEqual(res_a.update_events, res_b.update_events)

    def test_future_inertial_causality(self) -> None:
        cutoff_s = 5.0
        rng = np.random.default_rng(321)
        future_mask = self.ds.t_s > cutoff_s
        self.assertTrue(np.any(future_mask))

        acc_mut = self.ds.acc.copy()
        rot_mut = self.ds.rot.copy()
        mag_mut = self.ds.mag.copy()
        quat_mut = self.ds.quat.copy()
        acc_mut[future_mask] = rng.uniform(-1e4, 1e4, size=acc_mut[future_mask].shape)
        rot_mut[future_mask] = rng.uniform(-1e3, 1e3, size=rot_mut[future_mask].shape)
        mag_mut[future_mask] = rng.uniform(-1e4, 1e4, size=mag_mut[future_mask].shape)
        quat_mut[future_mask] = rng.uniform(-50.0, 50.0, size=quat_mut[future_mask].shape)

        ds_mut = RawDataset.from_arrays(
            name=self.ds.name,
            timestamp=self.ds.timestamp.copy(),
            cir=self.ds.cir.copy(),
            acc=acc_mut,
            rot=rot_mut,
            mag=mag_mut,
            quat=quat_mut,
            reference=self.ds.reference.copy(),
        )

        policies = [
            lambda: MotionTriggerPolicy(threshold=0.25, burst_length=5, actions=(0, 5)),
            lambda: CovarianceTriggerPolicy(threshold=0.5, burst_length=5, actions=(0, 5)),
        ]
        for make_policy in policies:
            pol_name = make_policy().name
            with self.subTest(policy=pol_name):
                res_orig = run_replay(
                    walk=self.ds.name,
                    events=self.ds.make_motion_events(),
                    radio_reader=self.ds.make_radio_reader(),
                    banks=self.banks,
                    calibrator=self.calibrator,
                    motion_params=self.motion_params,
                    filter_params=self.filter_params,
                    policy=make_policy(),
                    budget=20,
                )
                res_mut = run_replay(
                    walk=ds_mut.name,
                    events=ds_mut.make_motion_events(),
                    radio_reader=ds_mut.make_radio_reader(),
                    banks=self.banks,
                    calibrator=self.calibrator,
                    motion_params=self.motion_params,
                    filter_params=self.filter_params,
                    policy=make_policy(),
                    budget=20,
                )

                # Every decision taken at t <= 5.0 s must match exactly.
                act_orig = [r for r in res_orig.action_log if r["t_s"] <= cutoff_s]
                act_mut = [r for r in res_mut.action_log if r["t_s"] <= cutoff_s]
                self.assertEqual(len(act_orig), len(act_mut))
                self.assertGreater(len(act_orig), 0)
                for ra, rb in zip(act_orig, act_mut):
                    for key in ("t_s", "block", "slot", "requested_L", "balance_before", "balance_after", "forced"):
                        self.assertEqual(ra[key], rb[key], f"{pol_name} key={key} at t={ra['t_s']}")
                    if not math.isnan(ra["delivery_t_s"]) and ra["delivery_t_s"] <= cutoff_s:
                        self._assert_action_row_equal(ra, rb)

                # Every track sample at t <= 5.0 s must be bit-for-bit identical.
                t_mask = res_orig.track_log["t_s"] <= cutoff_s
                self.assertTrue(np.any(t_mask))
                for col in res_orig.track_log:
                    np.testing.assert_array_equal(
                        res_orig.track_log[col][t_mask],
                        res_mut.track_log[col][t_mask],
                    )

    def test_reference_isolation(self) -> None:
        rng = np.random.default_rng(77)
        ref_pert = self.ds.reference + 1000.0 + rng.normal(0.0, 2.0, size=self.ds.reference.shape)
        ds_pert = RawDataset.from_arrays(
            name=self.ds.name,
            timestamp=self.ds.timestamp.copy(),
            cir=self.ds.cir.copy(),
            acc=self.ds.acc.copy(),
            rot=self.ds.rot.copy(),
            mag=self.ds.mag.copy(),
            quat=self.ds.quat.copy(),
            reference=ref_pert,
        )

        res_a = run_replay(
            walk=self.ds.name,
            events=self.ds.make_motion_events(),
            radio_reader=self.ds.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=MotionTriggerPolicy(threshold=0.25, burst_length=5, actions=(0, 5)),
            budget=20,
        )
        res_b = run_replay(
            walk=ds_pert.name,
            events=ds_pert.make_motion_events(),
            radio_reader=ds_pert.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=MotionTriggerPolicy(threshold=0.25, burst_length=5, actions=(0, 5)),
            budget=20,
        )

        self.assertEqual(len(res_a.action_log), len(res_b.action_log))
        for ra, rb in zip(res_a.action_log, res_b.action_log):
            self._assert_action_row_equal(ra, rb)
        for col in res_a.track_log:
            np.testing.assert_array_equal(res_a.track_log[col], res_b.track_log[col])
        self.assertEqual(res_a.update_events, res_b.update_events)

        score_a, _, _, _ = score_replay(res_a, self.ds.make_truth_table())
        score_b, _, _, _ = score_replay(res_b, ds_pert.make_truth_table())
        self.assertGreater(score_b["mean_m"] - score_a["mean_m"], 900.0)
        self.assertGreater(score_b["p95_m"] - score_a["p95_m"], 900.0)

    def test_exact_budget_unique_rows_monotonic_clock_and_common_init(self) -> None:
        budget = 20
        init_rows = 20
        policies = [
            PeriodicPolicy(budget, 5, phase=0),
            RandomBurstPolicy(budget, 5, seed=11),
            MotionTriggerPolicy(threshold=0.25, burst_length=5, actions=(0, 5)),
            CovarianceTriggerPolicy(threshold=0.5, burst_length=5, actions=(0, 5)),
        ]
        # Verify common initialization directly from fresh readers.
        ref_reader = self.ds.make_radio_reader()
        ref_init = initialize_replay_filter(
            radio_reader=ref_reader,
            banks=self.banks,
            calibrator=self.calibrator,
            filter_params=self.filter_params,
            t0_us=int(self.ds.t_us[0]),
            init_rows=init_rows,
        )
        ref_xy = ref_init[0].xy
        ref_p = ref_init[0].P

        init_tracks: list[tuple[float, ...]] = []
        for pol in policies:
            with self.subTest(policy=pol.name):
                reader = self.ds.make_radio_reader()
                res = run_replay(
                    walk=self.ds.name,
                    events=self.ds.make_motion_events(),
                    radio_reader=reader,
                    banks=self.banks,
                    calibrator=self.calibrator,
                    motion_params=self.motion_params,
                    filter_params=self.filter_params,
                    policy=pol,
                    budget=budget,
                    init_rows=init_rows,
                )
                self.assertEqual(res.init_charged, init_rows)
                self.assertEqual(res.n_blocks, 3)
                self.assertEqual(res.charged_snapshots, res.n_blocks * budget)
                self.assertEqual(reader.charged_snapshots, init_rows + res.n_blocks * budget)
                self.assertEqual(len(reader.unique_charged_rows), init_rows + res.n_blocks * budget)

                # Every completed block spends exactly B and ends at balance 0.
                for b in range(res.n_blocks):
                    block_rows = [r for r in res.action_log if r["block"] == b]
                    self.assertEqual(len(block_rows), SLOTS_PER_BLOCK)
                    self.assertEqual(sum(r["requested_L"] for r in block_rows), budget)
                    self.assertEqual(block_rows[0]["balance_before"], budget)
                    self.assertEqual(block_rows[-1]["balance_after"], 0)

                # Timestamps are strictly monotonic.
                action_ts = np.array([r["t_s"] for r in res.action_log], dtype=np.float64)
                self.assertTrue(np.all(np.diff(action_ts) > 0.0))
                track_ts = res.track_log["t_s"]
                self.assertTrue(np.all(np.diff(track_ts) > 0.0))

                init_tracks.append(
                    (
                        float(res.track_log["x"][0]),
                        float(res.track_log["y"][0]),
                        float(res.track_log["p_xx"][0]),
                        float(res.track_log["p_yy"][0]),
                        float(res.track_log["p_xy"][0]),
                        float(res.track_log["bias"][0]),
                        float(res.track_log["stride_scale"][0]),
                    )
                )

        # Common initialization matches identically across all four policies.
        for snap in init_tracks[1:]:
            self.assertEqual(init_tracks[0], snap)
        # Sanity check direct initialize_replay_filter output stays deterministic.
        check_init = initialize_replay_filter(
            radio_reader=self.ds.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            filter_params=self.filter_params,
            t0_us=int(self.ds.t_us[0]),
            init_rows=init_rows,
        )
        np.testing.assert_array_equal(ref_xy, check_init[0].xy)
        np.testing.assert_array_equal(ref_p, check_init[0].P)

    def test_delayed_delivery_and_shift(self) -> None:
        events = self.ds.make_motion_events()
        res_inertial = run_replay(
            walk=self.ds.name,
            events=events,
            radio_reader=self.ds.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=InertialOnlyPolicy(),
            budget=0,
        )
        res_0 = run_replay(
            walk=self.ds.name,
            events=events,
            radio_reader=self.ds.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=PeriodicPolicy(20, 20, phase=0),
            budget=20,
            delivery_delay_s=0.0,
        )
        res_delay = run_replay(
            walk=self.ds.name,
            events=events,
            radio_reader=self.ds.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=PeriodicPolicy(20, 20, phase=0),
            budget=20,
            delivery_delay_s=0.10,
        )

        buys_0 = [r for r in res_0.action_log if r["requested_L"] == 20]
        buys_delay = [r for r in res_delay.action_log if r["requested_L"] == 20]
        self.assertEqual(len(buys_0), res_0.n_blocks)
        self.assertEqual(len(buys_delay), res_delay.n_blocks)

        for r0, rd in zip(buys_0, buys_delay):
            self.assertGreaterEqual(r0["delivery_t_s"] - r0["t_s"], 0.19 - 1e-9)
            self.assertAlmostEqual(rd["delivery_t_s"] - r0["delivery_t_s"], 0.10, places=9)

        # First burst is issued at t = 0.25 s and delivers at t = 0.44 s;
        # track at t <= 0.40 s must match inertial-only replay identically.
        first_buy = buys_0[0]
        early_mask = res_0.track_log["t_s"] < first_buy["delivery_t_s"] - 1e-9
        self.assertTrue(np.any(early_mask))
        np.testing.assert_array_equal(res_0.track_log["x"][early_mask], res_inertial.track_log["x"][early_mask])
        np.testing.assert_array_equal(res_0.track_log["y"][early_mask], res_inertial.track_log["y"][early_mask])

    def test_branch_isolation(self) -> None:
        events = self.ds.make_motion_events()
        reader = self.ds.make_radio_reader()
        ekf, _, _, last_t_s, last_len, last_spread, last_rej = initialize_replay_filter(
            radio_reader=reader,
            banks=self.banks,
            calibrator=self.calibrator,
            filter_params=self.filter_params,
            t0_us=int(self.ds.t_us[0]),
            init_rows=20,
        )
        motion = MotionPreprocessor(self.motion_params)
        target_us = int(self.ds.t_us[0]) + 10 * SLOT_US
        m_idx = 0
        while m_idx < len(events) and events[m_idx].t_us <= target_us:
            out = motion.process(events[m_idx])
            if out.step is not None:
                ekf.propagate_step(out.step.stride_m, out.step.heading_rad, out.dt_s)
            else:
                ekf.propagate_time(out.dt_s)
            m_idx += 1

        # Include a pending arrival to ensure pending list is never mutated.
        pending_acq = reader.acquire(target_us - SLOT_US, 5, window_us=SLOT_US)
        state = ReplayState(
            t_us=target_us,
            t0_us=int(self.ds.t_us[0]),
            ekf=ekf,
            motion=motion,
            last_accepted_t_s=last_t_s,
            last_accepted_residual_m=0.0,
            last_accepted_length=last_len,
            last_accepted_spread_m=last_spread,
            last_fix_rejected=last_rej,
            last_action_key=0,
            pending_arrivals=[(target_us + 20_000, 0, 5, pending_acq)],
            next_seq=1,
        )

        orig_xy = state.ekf.xy.copy()
        orig_P = state.ekf.P.copy()
        orig_steps = state.motion.total_steps
        orig_charged = reader.charged_snapshots
        orig_unique = set(reader.unique_charged_rows)
        orig_pending_len = len(state.pending_arrivals)

        for action in (0, 1, 5, 10, 20):
            grid_t, xy_traj, info = rollout_branch(
                state=state,
                events=events,
                motion_idx=m_idx,
                radio_reader=reader,
                banks=self.banks,
                calibrator=self.calibrator,
                action=action,
                horizon_s=2.0,
                eval_dt_s=0.1,
            )
            self.assertEqual(grid_t.shape, (20,))
            self.assertEqual(xy_traj.shape, (20, 2))
            self.assertEqual(info["requested_L"], action)

            np.testing.assert_array_equal(state.ekf.xy, orig_xy)
            np.testing.assert_array_equal(state.ekf.P, orig_P)
            self.assertEqual(state.motion.total_steps, orig_steps)
            self.assertEqual(reader.charged_snapshots, orig_charged)
            self.assertEqual(reader.unique_charged_rows, orig_unique)
            self.assertEqual(len(state.pending_arrivals), orig_pending_len)

    def test_deterministic_random_burst_replay(self) -> None:
        events = self.ds.make_motion_events()
        res_1 = run_replay(
            walk=self.ds.name,
            events=events,
            radio_reader=self.ds.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=RandomBurstPolicy(20, 5, seed=2026),
            budget=20,
            seed=2026,
        )
        res_2 = run_replay(
            walk=self.ds.name,
            events=events,
            radio_reader=self.ds.make_radio_reader(),
            banks=self.banks,
            calibrator=self.calibrator,
            motion_params=self.motion_params,
            filter_params=self.filter_params,
            policy=RandomBurstPolicy(20, 5, seed=2026),
            budget=20,
            seed=2026,
        )
        for ra, rb in zip(res_1.action_log, res_2.action_log):
            self._assert_action_row_equal(ra, rb)
        for col in res_1.track_log:
            np.testing.assert_array_equal(res_1.track_log[col], res_2.track_log[col])

    def test_learned_scheduler_ablation_ignores_dropped_features(self) -> None:
        base_snap = PolicySnapshot(
            slot_idx_in_block=2,
            block_idx=0,
            t_s=1.0,
            rms_yaw_rate_0p5s=0.4,
            step_regularity=0.1,
            time_since_last_fix_s=1.5,
            pos_cov_trace=2.0,
            last_accepted_residual_m=0.8,
            last_accepted_length=5,
            last_accepted_spread_m=1.2,
            last_fix_rejected=0,
            speed_est=1.1,
            remaining_budget=15,
            slots_left=18,
        )
        motion_perturbed = PolicySnapshot(
            slot_idx_in_block=2,
            block_idx=0,
            t_s=1.0,
            rms_yaw_rate_0p5s=999.0,
            step_regularity=500.0,
            time_since_last_fix_s=1.5,
            pos_cov_trace=2.0,
            last_accepted_residual_m=0.8,
            last_accepted_length=5,
            last_accepted_spread_m=1.2,
            last_fix_rejected=0,
            speed_est=123.0,
            remaining_budget=15,
            slots_left=18,
        )
        radio_perturbed = PolicySnapshot(
            slot_idx_in_block=2,
            block_idx=0,
            t_s=1.0,
            rms_yaw_rate_0p5s=0.4,
            step_regularity=0.1,
            time_since_last_fix_s=999.0,
            pos_cov_trace=2.0,
            last_accepted_residual_m=500.0,
            last_accepted_length=20,
            last_accepted_spread_m=300.0,
            last_fix_rejected=1,
            speed_est=1.1,
            remaining_budget=15,
            slots_left=18,
        )
        allowed = (0, 1, 5, 10)

        # no_motion ignores motion perturbations (9 columns = 12 - 3).
        m_no_motion = _LinearDummyModel(np.linspace(0.5, 2.0, 9))
        p_no_motion = LearnedSchedulerPolicy(m_no_motion, lam=0.01, feature_mode="no_motion")
        a1 = p_no_motion.choose(base_snap, allowed, 15, 18)
        a2 = p_no_motion.choose(motion_perturbed, allowed, 15, 18)
        self.assertEqual(a1, a2)
        np.testing.assert_array_equal(m_no_motion.calls[0], m_no_motion.calls[1])

        # no_radio ignores radio perturbations (7 columns = 12 - 5).
        m_no_radio = _LinearDummyModel(np.linspace(0.5, 2.0, 7))
        p_no_radio = LearnedSchedulerPolicy(m_no_radio, lam=0.01, feature_mode="no_radio")
        b1 = p_no_radio.choose(base_snap, allowed, 15, 18)
        b2 = p_no_radio.choose(radio_perturbed, allowed, 15, 18)
        self.assertEqual(b1, b2)
        np.testing.assert_array_equal(m_no_radio.calls[0], m_no_radio.calls[1])

        # Sanity check: full mode DOES see both perturbations.
        m_full = _LinearDummyModel(np.linspace(0.5, 2.0, 12))
        p_full = LearnedSchedulerPolicy(m_full, lam=0.01, feature_mode="full")
        p_full.choose(base_snap, allowed, 15, 18)
        p_full.choose(motion_perturbed, allowed, 15, 18)
        p_full.choose(radio_perturbed, allowed, 15, 18)
        self.assertFalse(np.array_equal(m_full.calls[0], m_full.calls[1]))
        self.assertFalse(np.array_equal(m_full.calls[0], m_full.calls[2]))

    def test_training_val_purge_excludes_margin(self) -> None:
        ds_long = _make_synthetic_walk(duration_s=60.0, turn_start_s=25.0, turn_duration_s=2.0, seed=55)
        arrays = ds_long.extract_training_arrays()
        val_start = 20.0
        val_end = 30.0
        purge = 10.0

        bank = RadioBank.from_training_arrays(
            t_us=arrays["t_us"],
            t_s=arrays["t_s"],
            cir=arrays["cir"],
            xy=arrays["xy"],
            length=5,
            step_s=0.5,
            masked=True,
            exclude_mask_fn=lambda t: (t >= val_start - purge) & (t <= val_end + purge),
        )
        self.assertGreater(len(bank), 0)
        inside = (bank.t_s >= val_start - purge) & (bank.t_s <= val_end + purge)
        self.assertEqual(int(inside.sum()), 0)
        # Entries must exist on both sides of the purged window.
        self.assertTrue(np.any(bank.t_s < val_start - purge))
        self.assertTrue(np.any(bank.t_s > val_end + purge))


if __name__ == "__main__":
    unittest.main()
