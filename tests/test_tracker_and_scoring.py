"""Unit tests for radio profiling/kNN, I/O gaps, motion, EKF, calibrator, scoring, and bootstrap."""

from __future__ import annotations

import json
import math
import unittest
from types import SimpleNamespace
import numpy as np

from twenty.evaluate import detect_turn_events, paired_block_bootstrap, score_replay
from twenty.filter import FilterParams, PlanarEKF
from twenty.io import MeteredRadioReader, TruthTable
from twenty.motion import (
    G0,
    MotionParams,
    MotionPreprocessor,
    quat_to_rotmat,
    rotmat_to_yaw,
    wrap_angle,
)
from twenty.radio import N_RX, N_TAPS, RadioBank, RadioCalibrator, burst_profile
from twenty.replay import ReplayResult


def _yaw_to_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _yaw_to_quat_xyzw(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)


def _make_ev(
    t_s: float,
    acc: tuple[float, float, float] | np.ndarray,
    rot: tuple[float, float, float] | np.ndarray,
    quat: np.ndarray,
) -> SimpleNamespace:
    return SimpleNamespace(
        t_s=float(t_s),
        acc=np.asarray(acc, dtype=np.float64),
        rot=np.asarray(rot, dtype=np.float64),
        quat=np.asarray(quat, dtype=np.float64),
    )


class TestRadioProfilingAndBank(unittest.TestCase):
    def test_zero_receiver_masked_vs_unmasked(self) -> None:
        burst = np.zeros((4, 2, N_RX, N_TAPS), dtype=np.float64)
        # Receivers 0 and 1 active on all 4 rows with amplitude 3+4i (power 25 -> sqrt 5).
        burst[:, 0, 0, :] = 3.0
        burst[:, 1, 0, :] = 4.0
        burst[:, 0, 1, :] = 3.0
        burst[:, 1, 1, :] = 4.0
        # Receiver 2 completely zero across all rows.
        # Receiver 3 active on only 2 of 4 rows with amplitude 6+8i (power 100 -> sqrt 10).
        burst[:2, 0, 3, :] = 6.0
        burst[:2, 1, 3, :] = 8.0

        feat_m, mask_m = burst_profile(burst, masked=True)
        np.testing.assert_array_equal(mask_m, np.array([True, True, False, True]))
        np.testing.assert_allclose(feat_m[0], 5.0)
        np.testing.assert_allclose(feat_m[1], 5.0)
        np.testing.assert_allclose(feat_m[2], 0.0)
        np.testing.assert_allclose(feat_m[3], 10.0)

        feat_u, mask_u = burst_profile(burst, masked=False)
        np.testing.assert_array_equal(mask_u, np.array([True, True, True, True]))
        np.testing.assert_allclose(feat_u[0], 5.0)
        np.testing.assert_allclose(feat_u[2], 0.0)
        # Half-zero rows bias unmasked RMS down by 1 / sqrt(2).
        np.testing.assert_allclose(feat_u[3], 10.0 / math.sqrt(2.0))

    def test_all_zero_burst_returns_not_ok_with_reason(self) -> None:
        feats = np.ones((2, N_RX, N_TAPS), dtype=np.float64)
        vmask = np.ones((2, N_RX), dtype=bool)
        xy = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
        t_s = np.array([0.0, 1.0], dtype=np.float64)
        bank = RadioBank(feats, vmask, xy, t_s, length=5, masked=True)

        zero_burst = np.zeros((5, 2, N_RX, N_TAPS), dtype=np.float64)
        fix = bank.query(zero_burst, n_neighbors=5, min_common_rx=2)
        self.assertFalse(fix.ok)
        self.assertIsNone(fix.xy)
        self.assertEqual(fix.reason, "insufficient_valid_rx")

        empty_bank = RadioBank(
            np.empty((0, N_RX, N_TAPS)),
            np.empty((0, N_RX), dtype=bool),
            np.empty((0, 2)),
            np.empty(0),
            length=5,
            masked=True,
        )
        nonzero_burst = np.ones((5, 2, N_RX, N_TAPS), dtype=np.float64)
        fix_empty = empty_bank.query(nonzero_burst)
        self.assertFalse(fix_empty.ok)
        self.assertEqual(fix_empty.reason, "empty_bank")

    def test_exact_fingerprint_match_ignores_nonzero_neighbors(self) -> None:
        f_exact = np.full((N_RX, N_TAPS), 2.5, dtype=np.float64)
        f_near = f_exact + 1e-3
        feats = np.stack([f_exact, f_exact, f_near, f_near, f_near], axis=0)
        vmask = np.ones((5, N_RX), dtype=bool)
        xy = np.array(
            [
                [0.0, 0.0],
                [2.0, 4.0],
                [100.0, 100.0],
                [200.0, 200.0],
                [300.0, 300.0],
            ],
            dtype=np.float64,
        )
        t_s = np.arange(5, dtype=np.float64)
        bank = RadioBank(feats, vmask, xy, t_s, length=5, masked=True)

        fix = bank.query_profile(f_exact, np.ones(N_RX, dtype=bool), n_neighbors=5, min_common_rx=2)
        self.assertTrue(fix.ok)
        self.assertEqual(fix.nn_dist, 0.0)
        np.testing.assert_allclose(fix.xy, np.array([1.0, 2.0]), atol=1e-12)
        self.assertAlmostEqual(fix.spread, math.sqrt(5.0), places=12)


class TestTimeGapAndReader(unittest.TestCase):
    def test_metered_reader_short_window_and_duplicate_charge(self) -> None:
        # Only 3 rows inside [0, 250_000).
        t_us = np.array([0, 10_000, 20_000, 300_000, 310_000], dtype=np.int64)
        t_s = t_us * 1e-6
        cir = np.ones((len(t_us), 2, N_RX, N_TAPS), dtype=np.float64)
        reader = MeteredRadioReader(t_us, t_s, cir)

        acq = reader.acquire(0, length=5, window_us=250_000)
        self.assertFalse(acq.ok)
        self.assertEqual(acq.requested, 5)
        self.assertEqual(acq.delivered_rows, 3)
        self.assertEqual(acq.delivered_t_us, 250_000)
        self.assertIsNone(acq.cir_burst)
        self.assertEqual(acq.reason, "insufficient_rows")
        self.assertEqual(reader.charged_snapshots, 5)
        self.assertEqual(reader.failed_count, 1)

        with self.assertRaises(RuntimeError):
            reader.acquire(0, length=1, window_us=250_000)

    def test_truth_table_interpolate_flags_gap_over_50ms(self) -> None:
        t_s = np.array([0.0, 0.02, 0.05, 0.15, 0.18], dtype=np.float64)
        t_us = np.rint(t_s * 1e6).astype(np.int64)
        xy = np.column_stack([10.0 * t_s, 20.0 * t_s])
        truth = TruthTable(t_us, t_s, xy)

        q = np.array([-0.01, 0.01, 0.05, 0.10, 0.165, 0.25], dtype=np.float64)
        out_xy, valid = truth.interpolate(q, max_gap_s=0.05)

        np.testing.assert_array_equal(valid, np.array([False, True, True, False, True, False]))
        self.assertTrue(np.all(np.isnan(out_xy[0])))
        self.assertTrue(np.all(np.isnan(out_xy[3])))
        self.assertTrue(np.all(np.isnan(out_xy[5])))
        np.testing.assert_allclose(out_xy[1], np.array([0.1, 0.2]), atol=1e-12)
        np.testing.assert_allclose(out_xy[2], np.array([0.5, 1.0]), atol=1e-12)
        np.testing.assert_allclose(out_xy[4], np.array([1.65, 3.3]), atol=1e-12)


class TestMotionPreprocessor(unittest.TestCase):
    def test_quaternion_sign_flip_invariance(self) -> None:
        q = np.array([0.7, -0.2, 0.3, 0.6], dtype=np.float64)
        R_pos = quat_to_rotmat(q)
        R_neg = quat_to_rotmat(-q)
        np.testing.assert_allclose(R_pos, R_neg, atol=1e-14)
        self.assertAlmostEqual(rotmat_to_yaw(R_pos), rotmat_to_yaw(R_neg), places=14)

    def test_quat_norm_deviation_and_jump_trigger_gyro_fallback(self) -> None:
        params = MotionParams(forward_axis=(1.0, 0.0, 0.0), quat_order="wxyz", max_quat_step_deg=20.0)
        mp = MotionPreprocessor(params)

        o0 = mp.process(_make_ev(0.00, (0, 0, G0), (0, 0, 0), _yaw_to_quat_wxyz(0.0)))
        self.assertFalse(o0.quat_fallback)

        # Norm deviation > 0.05 (norm == 1.2) -> fallback using gyro (0 rate holds yaw=0).
        o1 = mp.process(_make_ev(0.01, (0, 0, G0), (0, 0, 0), 1.2 * _yaw_to_quat_wxyz(0.9)))
        self.assertTrue(o1.quat_fallback)
        self.assertAlmostEqual(o1.yaw_rad, 0.0, places=6)
        self.assertEqual(mp.fallback_count, 1)

        # Single-step jump of 45 deg (> 20 deg) -> fallback using gyro cleanly without jump.
        o2 = mp.process(_make_ev(0.02, (0, 0, G0), (0, 0, 0.1), _yaw_to_quat_wxyz(math.radians(45.0))))
        self.assertTrue(o2.quat_fallback)
        self.assertEqual(mp.quat_jump_count, 1)
        self.assertAlmostEqual(o2.yaw_rad, 0.001, places=4)

        # Sign-flipped valid quaternion at 0.002 rad should NOT trigger fallback.
        o3 = mp.process(_make_ev(0.03, (0, 0, G0), (0, 0, 0.0), -_yaw_to_quat_wxyz(0.002)))
        self.assertFalse(o3.quat_fallback)
        self.assertAlmostEqual(o3.yaw_rad, 0.002, places=6)

    def test_xyzw_matches_wxyz_when_reordered(self) -> None:
        mp_xyzw = MotionPreprocessor(MotionParams(forward_axis=(1.0, 0.0, 0.0), quat_order="xyzw"))
        mp_wxyz = MotionPreprocessor(MotionParams(forward_axis=(1.0, 0.0, 0.0), quat_order="wxyz"))
        for k in range(20):
            yaw = 0.05 * k
            t_s = 0.01 * k
            o_xyzw = mp_xyzw.process(_make_ev(t_s, (0, 0, G0), (0, 0, 0.5), _yaw_to_quat_xyzw(yaw)))
            o_wxyz = mp_wxyz.process(_make_ev(t_s, (0, 0, G0), (0, 0, 0.5), _yaw_to_quat_wxyz(yaw)))
            self.assertAlmostEqual(o_xyzw.yaw_rad, o_wxyz.yaw_rad, places=12)
            np.testing.assert_allclose(mp_xyzw.R, mp_wxyz.R, atol=1e-12)

    def test_stationary_walking_and_90_deg_turn(self) -> None:
        params = MotionParams(forward_axis=(1.0, 0.0, 0.0), quat_order="xyzw")

        # Stationary: 0 steps over 5 s.
        mp_stat = MotionPreprocessor(params)
        for k in range(501):
            mp_stat.process(_make_ev(0.01 * k, (0, 0, G0), (0, 0, 0), _yaw_to_quat_xyzw(0.0)))
        self.assertEqual(mp_stat.total_steps, 0)

        # Straight walk: steady steps (~1.8 Hz * 6 s => ~10-11 steps).
        mp_walk = MotionPreprocessor(params)
        for k in range(601):
            t_s = 0.01 * k
            acc_z = G0 + 2.5 * math.sin(2.0 * math.pi * 1.8 * t_s)
            mp_walk.process(_make_ev(t_s, (0, 0, acc_z), (0, 0, 0), _yaw_to_quat_xyzw(0.0)))
        self.assertGreaterEqual(mp_walk.total_steps, 9)
        self.assertLessEqual(mp_walk.total_steps, 12)

        # Smooth 90-degree turn over 5 s (max step ~0.18 deg << 20 deg).
        mp_turn = MotionPreprocessor(params)
        yaw_start = None
        yaw_end = 0.0
        n_steps = 500
        for k in range(n_steps + 1):
            t_s = 0.01 * k
            yaw = (0.5 * math.pi) * (k / n_steps)
            omega_z = (0.5 * math.pi) / 5.0
            out = mp_turn.process(_make_ev(t_s, (0, 0, G0), (0, 0, omega_z), _yaw_to_quat_xyzw(yaw)))
            if yaw_start is None:
                yaw_start = out.yaw_rad
            yaw_end = out.yaw_rad
        self.assertEqual(mp_turn.fallback_count, 0)
        self.assertAlmostEqual(wrap_angle(yaw_end - yaw_start), 0.5 * math.pi, places=4)


class TestPlanarEKF(unittest.TestCase):
    def _assert_sym_psd(self, mat: np.ndarray, min_eig: float) -> None:
        np.testing.assert_allclose(mat, mat.T, atol=1e-12)
        eigs = np.linalg.eigvalsh(0.5 * (mat + mat.T))
        self.assertGreaterEqual(float(eigs[0]), min_eig - 1e-12)

    def test_mahalanobis_rejection_fixed_gain_and_psd(self) -> None:
        params = FilterParams(mahalanobis_gate_chi2=9.21, min_eig=1e-9)
        ekf = PlanarEKF(params)
        ekf.init(np.array([0.0, 0.0]), np.diag([1.0, 1.0]))

        # Huge outlier must be rejected without modifying state or covariance.
        x_before = ekf.x.copy()
        p_before = ekf.P.copy()
        rej = ekf.update_radio(np.array([50.0, 0.0]), np.diag([1.0, 1.0]))
        self.assertFalse(rej.accepted)
        self.assertEqual(rej.reason, "mahalanobis_gate")
        self.assertGreater(rej.mahalanobis_sq, 9.21)
        np.testing.assert_array_equal(ekf.x, x_before)
        np.testing.assert_array_equal(ekf.P, p_before)
        self._assert_sym_psd(ekf.P, params.min_eig)

        # Accepted update with very small measurement variance stays sym PSD.
        acc = ekf.update_radio(np.array([0.5, -0.2]), np.diag([1e-6, 1e-6]))
        self.assertTrue(acc.accepted)
        self.assertEqual(acc.reason, "accepted")
        self._assert_sym_psd(ekf.P, params.min_eig)

        # Fixed-gain update moves xy by 0.30 * innovation and leaves bias/stride unchanged.
        bias_before = ekf.bias
        stride_before = ekf.stride_scale
        xy_before = ekf.xy
        target = xy_before + np.array([10.0, -5.0])
        fg = ekf.update_radio(target, np.diag([1e-4, 1e-4]), fixed_gain=0.30)
        self.assertTrue(fg.accepted)
        self.assertEqual(fg.reason, "fixed_gain")
        np.testing.assert_allclose(ekf.xy, xy_before + 0.30 * np.array([10.0, -5.0]), atol=1e-12)
        self.assertEqual(ekf.bias, bias_before)
        self.assertEqual(ekf.stride_scale, stride_before)
        self._assert_sym_psd(ekf.P, params.min_eig)

    def test_recovery_rule_inflates_covariance_after_max_rejects(self) -> None:
        params = FilterParams(
            mahalanobis_gate_chi2=9.21,
            recovery_max_rejects=3,
            recovery_pos_infl_m2=100.0,
            min_eig=1e-9,
        )
        ekf = PlanarEKF(params)
        ekf.init(np.array([0.0, 0.0]), np.diag([1.0, 1.0]))
        z_far = np.array([15.0, 0.0])
        R = np.diag([1.0, 1.0])

        r1 = ekf.update_radio(z_far, R)
        r2 = ekf.update_radio(z_far, R)
        self.assertFalse(r1.accepted)
        self.assertFalse(r2.accepted)
        self.assertEqual(ekf.consecutive_rejects, 2)

        # Third rejection triggers inflation (1 + 100 + 1 = 102 -> m2 = 225/102 < 9.21) -> recovered.
        r3 = ekf.update_radio(z_far, R)
        self.assertTrue(r3.accepted)
        self.assertTrue(r3.recovered)
        self.assertEqual(r3.reason, "recovered")
        self.assertEqual(ekf.consecutive_rejects, 0)
        self._assert_sym_psd(ekf.P, params.min_eig)


class TestRadioCalibrator(unittest.TestCase):
    def test_fit_oof_psd_and_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        n = 40
        t_s = np.arange(n, dtype=np.float64) * 1.0
        xy = np.column_stack([t_s, np.sin(0.2 * t_s)])
        feats = rng.normal(0.0, 1.0, size=(n, N_RX, N_TAPS))
        vmask = np.ones((n, N_RX), dtype=bool)
        bank = RadioBank(feats, vmask, xy, t_s, length=5, masked=True)

        min_eig = 0.04
        cal = RadioCalibrator.fit_oof(
            banks={5: bank},
            n_blocks=4,
            purge_s=2.0,
            n_neighbors=3,
            min_common_rx=2,
            n_spread_bins=3,
            shrinkage=20.0,
            min_eig=min_eig,
        )

        # Verify PSD and symmetry on pooled and all binned covariances.
        for mat in [cal.pooled_covariance(5), *cal.cov_by_bin[5]]:
            np.testing.assert_allclose(mat, mat.T, atol=1e-12)
            self.assertGreaterEqual(float(np.linalg.eigvalsh(mat)[0]), min_eig - 1e-12)

        # Full JSON round-trip.
        payload = json.loads(json.dumps(cal.to_dict()))
        cal2 = RadioCalibrator.from_dict(payload)
        self.assertEqual(cal.min_eig, cal2.min_eig)
        self.assertEqual(cal.shrinkage, cal2.shrinkage)
        self.assertEqual(cal.bin_edges, cal2.bin_edges)
        self.assertEqual(cal.support_counts, cal2.support_counts)
        np.testing.assert_allclose(cal.pooled_covariance(5), cal2.pooled_covariance(5), atol=1e-12)
        np.testing.assert_allclose(cal.oof_residuals[5], cal2.oof_residuals[5], atol=1e-12)
        np.testing.assert_allclose(cal.oof_spreads[5], cal2.oof_spreads[5], atol=1e-12)
        for s in (0.0, 0.5, 5.0, float("nan")):
            np.testing.assert_allclose(cal.covariance(5, s), cal2.covariance(5, s), atol=1e-12)


class TestScoringAndBootstrap(unittest.TestCase):
    def test_detect_turn_events_straight_vs_90_deg(self) -> None:
        dt = 0.01
        t_s = np.arange(0, 1201, dtype=np.float64) * dt
        t_us = np.rint(t_s * 1e6).astype(np.int64)

        # Straight walk: no turns detected.
        xy_straight = np.column_stack([1.2 * t_s, np.zeros_like(t_s)])
        events_straight = detect_turn_events(TruthTable(t_us, t_s, xy_straight))
        self.assertEqual(events_straight, [])

        # Clean 90-degree turn at t = 6.0 s.
        xy_turn = np.zeros((len(t_s), 2), dtype=np.float64)
        for i, t in enumerate(t_s):
            if t <= 6.0:
                xy_turn[i] = [1.2 * t, 0.0]
            else:
                xy_turn[i] = [1.2 * 6.0, 1.2 * (t - 6.0)]
        events_turn = detect_turn_events(TruthTable(t_us, t_s, xy_turn))
        self.assertEqual(len(events_turn), 1)
        self.assertAlmostEqual(events_turn[0]["t_s"], 6.0, delta=0.2)
        self.assertAlmostEqual(events_turn[0]["angle_deg"], 90.0, delta=2.0)

    def test_score_replay_harmful_updates_excursion_and_censored_turn(self) -> None:
        t_s = np.arange(0, 101, dtype=np.float64) * 0.1  # 0.0 .. 10.0 s at 10 Hz
        t_us = np.rint(t_s * 1e6).astype(np.int64)
        # Straight truth moving along +x at 1.0 m/s.
        ref_xy = np.column_stack([t_s, np.zeros_like(t_s)])
        truth = TruthTable(t_us, t_s, ref_xy)

        # Error > 3 m from t=4.0 to t=5.4 inclusive (15 samples -> 1.5 s max excursion).
        est_x = t_s.copy()
        est_y = np.zeros_like(t_s)
        est_y[(t_s >= 4.0) & (t_s <= 5.4)] = 5.0
        # Also keep error > 3 m from t=8.0 to end (for censored turn event at t=8.0).
        est_y[t_s >= 8.0] = 4.0

        res = ReplayResult(
            walk="synthetic",
            method="dummy",
            phase=0,
            seed=0,
            budget=20,
            block_offset_s=0.0,
            elapsed_s=10.0,
            charged_snapshots=40,
            delivered_snapshots=40,
            init_charged=20,
            n_blocks=2,
            excluded_tail_s=0.0,
            action_log=[
                {"outcome": "accepted", "forced": False},
                {"outcome": "accepted", "forced": False},
                {"outcome": "accepted", "forced": False},
                {"outcome": "rejected_gate", "forced": False},
                {"outcome": "skip", "forced": True},
            ],
            track_log={
                "t_s": t_s,
                "x": est_x,
                "y": est_y,
            },
            update_events=[
                # Helpful: error goes 2.0 -> 0.5
                {"t_s": 1.0, "pre_xy": [1.0, 2.0], "post_xy": [1.0, 0.5], "requested_L": 5},
                # Harmful: error goes 0.5 -> 2.5
                {"t_s": 2.0, "pre_xy": [2.0, 0.5], "post_xy": [2.0, 2.5], "requested_L": 5},
                # Harmful: error goes 0.0 -> 1.0
                {"t_s": 3.0, "pre_xy": [3.0, 0.0], "post_xy": [3.0, 1.0], "requested_L": 5},
            ],
            fallback_count=0,
        )

        # Pass one censored turn at t=8.0 (never drops <= 3 m before end).
        metrics, _, _, _ = score_replay(res, truth, turn_events=[{"t_s": 8.0, "angle_deg": 90.0}])
        self.assertEqual(metrics["n_harmful_updates"], 2)
        self.assertEqual(metrics["n_harmful_eval_valid"], 3)
        self.assertAlmostEqual(metrics["harmful_pct"], 200.0 / 3.0, places=9)
        # First excursion: t=4.0..5.4 (15 samples = 1.5 s); tail excursion: t=8.0..10.0 (21 samples = 2.1 s).
        self.assertAlmostEqual(metrics["max_excursion_s"], 2.1, places=9)
        self.assertAlmostEqual(metrics["sec_over_3m"], 3.6, places=9)
        self.assertEqual(metrics["n_fixes_attempted"], 4)
        self.assertEqual(metrics["n_fixes_accepted"], 3)
        self.assertEqual(metrics["n_fixes_rejected"], 1)
        self.assertEqual(metrics["n_forced"], 1)
        self.assertEqual(metrics["turn_count"], 1)
        self.assertEqual(metrics["turn_resolved_count"], 0)
        self.assertEqual(metrics["turn_censored_count"], 1)
        self.assertTrue(math.isnan(metrics["turn_median_recovery_s"]))

        # Pass one resolved turn at t=4.0 (recovers at t=5.5, stays <= 3 m for >= 1.0 s).
        metrics_res, _, _, _ = score_replay(res, truth, turn_events=[{"t_s": 4.0, "angle_deg": 90.0}])
        self.assertEqual(metrics_res["turn_resolved_count"], 1)
        self.assertEqual(metrics_res["turn_censored_count"], 0)
        self.assertAlmostEqual(metrics_res["turn_median_recovery_s"], 1.5, places=9)

    def test_paired_block_bootstrap_self_comparison_is_zero(self) -> None:
        rng = np.random.default_rng(7)
        err_w1 = rng.uniform(0.2, 4.0, size=600)
        err_w2 = rng.uniform(0.5, 5.0, size=600)
        errs = {"walk1": [err_w1], "walk2": [err_w2]}
        valid = {"walk1": np.ones(600, dtype=bool), "walk2": np.ones(600, dtype=bool)}

        out = paired_block_bootstrap(errs, errs, valid, block_s=10.0, dt_s=0.1, n_draws=200, seed=99)
        self.assertEqual(out["baseline_mean_p95"], out["candidate_mean_p95"])
        self.assertEqual(out["diff_m"], 0.0)
        self.assertEqual(out["pct_improvement"], 0.0)
        self.assertEqual(out["ci95_low_m"], 0.0)
        self.assertEqual(out["ci95_high_m"], 0.0)
        self.assertEqual(out["ci95_low_pct"], 0.0)
        self.assertEqual(out["ci95_high_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
