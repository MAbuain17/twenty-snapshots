"""Causal inertial motion preprocessing and training-only calibration."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

G0: float = 9.80665

_DEFAULT_HEADING_CANDIDATES: tuple[tuple[tuple[float, float, float], float], ...] = (
    ((1.0, 0.0, 0.0), 1.0),
    ((1.0, 0.0, 0.0), -1.0),
    ((-1.0, 0.0, 0.0), 1.0),
    ((-1.0, 0.0, 0.0), -1.0),
    ((0.0, 1.0, 0.0), 1.0),
    ((0.0, 1.0, 0.0), -1.0),
    ((0.0, -1.0, 0.0), 1.0),
    ((0.0, -1.0, 0.0), -1.0),
)


def wrap_angle(a: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    wrapped = (float(a) + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        wrapped += 2.0 * math.pi
    return wrapped


def normalize_quat(q: np.ndarray) -> tuple[np.ndarray, float]:
    """Normalize a (w, x, y, z) quaternion and return (q_unit, raw_norm)."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    raw_norm = float(np.linalg.norm(arr))
    if not math.isfinite(raw_norm) or raw_norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), raw_norm
    return arr / raw_norm, raw_norm


def _to_wxyz(q: np.ndarray, quat_order: str) -> np.ndarray:
    """Reorder a raw quaternion into internal (w, x, y, z) layout."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    if quat_order == "wxyz":
        return arr
    if quat_order == "xyzw":
        return np.array([arr[3], arr[0], arr[1], arr[2]], dtype=np.float64)
    raise ValueError(f"Unsupported quat_order={quat_order!r}; expected 'xyzw' or 'wxyz'")


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert a unit (w, x, y, z) quaternion to a 3x3 device-to-world matrix."""
    q_unit, _ = normalize_quat(q)
    w, x, y, z = float(q_unit[0]), float(q_unit[1]), float(q_unit[2]), float(q_unit[3])
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_yaw(
    R: np.ndarray,
    forward_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    yaw_sign: float = 1.0,
) -> float:
    """Project the device forward axis onto horizontal world (x, y) to get yaw."""
    fwd = np.asarray(forward_axis, dtype=np.float64).reshape(3)
    v = np.asarray(R, dtype=np.float64).reshape(3, 3) @ fwd
    if math.hypot(float(v[0]), float(v[1])) < 1e-6:
        return 0.0
    return float(yaw_sign) * math.atan2(float(v[1]), float(v[0]))


def _reorthogonalize_so3(R: np.ndarray) -> np.ndarray:
    """Project a near-orthogonal matrix back onto SO(3) via SVD."""
    u, _, vt = np.linalg.svd(R)
    R_ortho = u @ vt
    if float(np.linalg.det(R_ortho)) < 0.0:
        u[:, -1] *= -1.0
        R_ortho = u @ vt
    return R_ortho


def gyro_step_rotmat(R: np.ndarray, omega: np.ndarray, dt_s: float) -> np.ndarray:
    """Propagate device-to-world rotation via exact SO(3) Rodrigues exponential map."""
    R_cur = np.asarray(R, dtype=np.float64).reshape(3, 3)
    dt = float(dt_s)
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    if not math.isfinite(dt) or dt <= 0.0 or not np.all(np.isfinite(w)):
        return R_cur.copy()

    rv = w * dt
    theta = float(np.linalg.norm(rv))
    if theta < 1e-8:
        t2 = theta * theta
        t4 = t2 * t2
        a = 1.0 - t2 / 6.0 + t4 / 120.0
        b = 0.5 - t2 / 24.0 + t4 / 720.0
    else:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / (theta * theta)

    wx, wy, wz = float(rv[0]), float(rv[1]), float(rv[2])
    skew = np.array(
        [
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ],
        dtype=np.float64,
    )
    dR = np.eye(3, dtype=np.float64) + a * skew + b * (skew @ skew)
    R_next = R_cur @ dR

    # Re-project only when floating-point drift becomes measurable.
    if float(np.max(np.abs(R_next.T @ R_next - np.eye(3, dtype=np.float64)))) > 1e-6:
        R_next = _reorthogonalize_so3(R_next)
    return R_next


@dataclass(frozen=True)
class MotionParams:
    """Configuration for causal orientation tracking, step detection, and stride."""

    heading_offset_rad: float = 0.0
    yaw_sign: float = 1.0
    forward_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    stride_a: float = 0.45
    stride_b: float = 0.14
    stride_c: float = 0.02
    stride_min_m: float = 0.35
    stride_max_m: float = 1.35
    step_threshold: float = 0.85
    min_step_interval_s: float = 0.30
    peak_confirm_samples: int = 2
    nominal_fs_hz: float = 100.0
    bandpass_hz: tuple[float, float] = (0.7, 3.0)
    quat_norm_tol: float = 0.05
    yaw_rate_window_s: float = 0.50
    acc_mode: str = "norm"
    quat_order: str = "xyzw"
    max_quat_step_deg: float | None = 20.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "heading_offset_rad": float(self.heading_offset_rad),
            "yaw_sign": float(self.yaw_sign),
            "forward_axis": [float(v) for v in self.forward_axis],
            "stride_a": float(self.stride_a),
            "stride_b": float(self.stride_b),
            "stride_c": float(self.stride_c),
            "stride_min_m": float(self.stride_min_m),
            "stride_max_m": float(self.stride_max_m),
            "step_threshold": float(self.step_threshold),
            "min_step_interval_s": float(self.min_step_interval_s),
            "peak_confirm_samples": int(self.peak_confirm_samples),
            "nominal_fs_hz": float(self.nominal_fs_hz),
            "bandpass_hz": [float(v) for v in self.bandpass_hz],
            "quat_norm_tol": float(self.quat_norm_tol),
            "yaw_rate_window_s": float(self.yaw_rate_window_s),
            "acc_mode": str(self.acc_mode),
            "quat_order": str(self.quat_order),
            "max_quat_step_deg": None if self.max_quat_step_deg is None else float(self.max_quat_step_deg),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MotionParams:
        defaults = cls()
        raw_axis = data.get("forward_axis", defaults.forward_axis)
        raw_bp = data.get("bandpass_hz", defaults.bandpass_hz)
        if len(raw_axis) != 3:
            raise ValueError(f"forward_axis must have length 3, got {raw_axis}")
        if len(raw_bp) != 2:
            raise ValueError(f"bandpass_hz must have length 2, got {raw_bp}")
        raw_max_jump = data.get("max_quat_step_deg", defaults.max_quat_step_deg)
        return cls(
            heading_offset_rad=float(data.get("heading_offset_rad", defaults.heading_offset_rad)),
            yaw_sign=float(data.get("yaw_sign", defaults.yaw_sign)),
            forward_axis=(float(raw_axis[0]), float(raw_axis[1]), float(raw_axis[2])),
            stride_a=float(data.get("stride_a", defaults.stride_a)),
            stride_b=float(data.get("stride_b", defaults.stride_b)),
            stride_c=float(data.get("stride_c", defaults.stride_c)),
            stride_min_m=float(data.get("stride_min_m", defaults.stride_min_m)),
            stride_max_m=float(data.get("stride_max_m", defaults.stride_max_m)),
            step_threshold=float(data.get("step_threshold", defaults.step_threshold)),
            min_step_interval_s=float(data.get("min_step_interval_s", defaults.min_step_interval_s)),
            peak_confirm_samples=int(data.get("peak_confirm_samples", defaults.peak_confirm_samples)),
            nominal_fs_hz=float(data.get("nominal_fs_hz", defaults.nominal_fs_hz)),
            bandpass_hz=(float(raw_bp[0]), float(raw_bp[1])),
            quat_norm_tol=float(data.get("quat_norm_tol", defaults.quat_norm_tol)),
            yaw_rate_window_s=float(data.get("yaw_rate_window_s", defaults.yaw_rate_window_s)),
            acc_mode=str(data.get("acc_mode", defaults.acc_mode)),
            quat_order=str(data.get("quat_order", defaults.quat_order)),
            max_quat_step_deg=None if raw_max_jump is None else float(raw_max_jump),
        )


@dataclass(frozen=True)
class MotionStep:
    """Causally confirmed pedestrian step emitted at confirmation time ``t_s``."""

    t_s: float
    peak_t_s: float
    dt_s: float
    stride_m: float
    heading_rad: float
    cadence_hz: float
    acc_amp: float


@dataclass(frozen=True)
class MotionOutput:
    """Per-sample output from the causal inertial preprocessor."""

    t_s: float
    dt_s: float
    yaw_rad: float
    yaw_rate_z: float
    rms_yaw_rate_0p5s: float
    step: MotionStep | None
    quat_fallback: bool
    acc_hp: float


class MotionPreprocessor:
    """Strictly causal IMU preprocessor with gyro fallback and delayed peak confirmation.

    Every filter state, rolling window, and step emission uses only samples at or
    before the current event timestamp so online execution and counterfactual
    replays remain strictly non-anticipative.
    """

    def __init__(self, params: MotionParams | None = None) -> None:
        self.params = params if params is not None else MotionParams()
        if self.params.acc_mode not in ("norm", "vertical"):
            raise ValueError(f"Unsupported acc_mode={self.params.acc_mode!r}; expected 'norm' or 'vertical'")
        if self.params.quat_order not in ("xyzw", "wxyz"):
            raise ValueError(f"Unsupported quat_order={self.params.quat_order!r}; expected 'xyzw' or 'wxyz'")
        if self.params.max_quat_step_deg is not None and self.params.max_quat_step_deg <= 0.0:
            raise ValueError(f"max_quat_step_deg must be positive or None, got {self.params.max_quat_step_deg}")
        if self.params.peak_confirm_samples < 1:
            raise ValueError(f"peak_confirm_samples must be >= 1, got {self.params.peak_confirm_samples}")
        low_hz, high_hz = self.params.bandpass_hz
        if not (0.0 < low_hz < high_hz < 0.5 * self.params.nominal_fs_hz):
            raise ValueError(
                f"Invalid bandpass_hz={self.params.bandpass_hz} for nominal_fs_hz={self.params.nominal_fs_hz}"
            )
        self._sos = np.asarray(
            butter(2, [low_hz, high_hz], btype="bandpass", fs=self.params.nominal_fs_hz, output="sos"),
            dtype=np.float64,
        )
        self._forward_axis = np.asarray(self.params.forward_axis, dtype=np.float64).reshape(3)
        self.reset()

    def reset(self) -> None:
        """Clear all filter states, buffers, and summary counters."""
        self._sos_zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        self._R: np.ndarray | None = None
        self._prev_q: np.ndarray | None = None
        self._last_t_s: float | None = None
        self._last_yaw_rad: float = 0.0
        self._yaw_rate_buf: deque[tuple[float, float]] = deque()
        # Holds [prev, candidate, confirm_1, ..., confirm_k].
        self._acc_buf: deque[tuple[float, float, float]] = deque(maxlen=self.params.peak_confirm_samples + 2)
        self._last_peak_t_s: float | None = None
        self._step_intervals: deque[float] = deque(maxlen=6)
        self.fallback_count: int = 0
        self.quat_jump_count: int = 0
        self.total_steps: int = 0
        self.total_dist_m: float = 0.0
        self.last_step_t_s: float | None = None
        self.speed_est: float = 0.0

    def clone(self) -> MotionPreprocessor:
        """Return an independent deep copy for counterfactual branch replay."""
        dup = MotionPreprocessor.__new__(MotionPreprocessor)
        dup.params = self.params
        dup._sos = self._sos.copy()
        dup._forward_axis = self._forward_axis.copy()
        dup._sos_zi = self._sos_zi.copy()
        dup._R = None if self._R is None else self._R.copy()
        dup._prev_q = None if self._prev_q is None else self._prev_q.copy()
        dup._last_t_s = self._last_t_s
        dup._last_yaw_rad = self._last_yaw_rad
        dup._yaw_rate_buf = deque(self._yaw_rate_buf)
        dup._acc_buf = deque(self._acc_buf, maxlen=self._acc_buf.maxlen)
        dup._last_peak_t_s = self._last_peak_t_s
        dup._step_intervals = deque(self._step_intervals, maxlen=self._step_intervals.maxlen)
        dup.fallback_count = self.fallback_count
        dup.quat_jump_count = self.quat_jump_count
        dup.total_steps = self.total_steps
        dup.total_dist_m = self.total_dist_m
        dup.last_step_t_s = self.last_step_t_s
        dup.speed_est = self.speed_est
        return dup

    @property
    def R(self) -> np.ndarray | None:
        """Current device-to-world rotation matrix, or None before first event."""
        return None if self._R is None else self._R.copy()

    @property
    def step_regularity(self) -> float:
        """Coefficient of variation (std / mean) of up to the last 6 step intervals."""
        if len(self._step_intervals) < 2:
            return 0.0
        arr = np.asarray(self._step_intervals, dtype=np.float64)
        mean = float(np.mean(arr))
        if mean <= 0.0:
            return 0.0
        return float(np.std(arr) / mean)

    def process(self, ev: Any) -> MotionOutput:
        """Ingest one IMU event (duck-typed: t_s, acc, rot, quat) causally."""
        p = self.params
        t_s = float(ev.t_s)
        dt_s = 0.0 if self._last_t_s is None else max(0.0, t_s - self._last_t_s)
        self._last_t_s = t_s

        acc = np.asarray(ev.acc, dtype=np.float64).reshape(3)
        rot = np.asarray(ev.rot, dtype=np.float64).reshape(3)

        q_wxyz = _to_wxyz(ev.quat, p.quat_order)
        q_unit, raw_norm = normalize_quat(q_wxyz)
        quat_bad = (
            (not math.isfinite(raw_norm))
            or raw_norm < 1e-6
            or abs(raw_norm - 1.0) > p.quat_norm_tol
        )
        if not quat_bad:
            if self._prev_q is not None and float(np.dot(q_unit, self._prev_q)) < 0.0:
                q_unit = -q_unit
            R_cand = quat_to_rotmat(q_unit)
            quat_jump = False
            if self._R is not None and p.max_quat_step_deg is not None:
                tr = float(np.trace(self._R.T @ R_cand))
                angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
                if angle_deg > p.max_quat_step_deg:
                    quat_jump = True
            if quat_jump:
                # Bridge vendor filter resets with gyro so relative heading stays continuous.
                quat_fallback = True
                self.fallback_count += 1
                self.quat_jump_count += 1
                self._R = gyro_step_rotmat(self._R, rot, dt_s)
            else:
                self._prev_q = q_unit
                self._R = R_cand
                quat_fallback = False
        else:
            quat_fallback = True
            self.fallback_count += 1
            if self._R is None:
                self._R = np.eye(3, dtype=np.float64)
            else:
                self._R = gyro_step_rotmat(self._R, rot, dt_s)

        v_h = self._R @ self._forward_axis
        if math.hypot(float(v_h[0]), float(v_h[1])) >= 1e-6:
            yaw_raw = rotmat_to_yaw(self._R, p.forward_axis, p.yaw_sign)
            yaw_rad = wrap_angle(yaw_raw + p.heading_offset_rad)
            self._last_yaw_rad = yaw_rad
        else:
            # Hold last valid heading through vertical gimbal lock rather than snapping to zero.
            yaw_rad = self._last_yaw_rad

        omega_world = self._R @ rot
        yaw_rate_z = float(omega_world[2]) if math.isfinite(float(omega_world[2])) else 0.0
        self._yaw_rate_buf.append((t_s, yaw_rate_z))
        cutoff = t_s - p.yaw_rate_window_s
        while self._yaw_rate_buf and self._yaw_rate_buf[0][0] < cutoff:
            self._yaw_rate_buf.popleft()
        rms_yaw_rate = math.sqrt(
            sum(w * w for _, w in self._yaw_rate_buf) / len(self._yaw_rate_buf)
        )

        if p.acc_mode == "norm":
            acc_scalar = float(np.linalg.norm(acc)) - G0
        else:
            acc_scalar = float((self._R @ acc)[2]) - G0
        if not math.isfinite(acc_scalar):
            acc_scalar = 0.0

        y = acc_scalar
        for s_idx in range(self._sos.shape[0]):
            b0, b1, b2, _, a1, a2 = self._sos[s_idx]
            z0 = self._sos_zi[s_idx, 0]
            z1 = self._sos_zi[s_idx, 1]
            out_y = b0 * y + z0
            self._sos_zi[s_idx, 0] = b1 * y - a1 * out_y + z1
            self._sos_zi[s_idx, 1] = b2 * y - a2 * out_y
            y = out_y
        acc_hp = float(y)

        self._acc_buf.append((t_s, acc_hp, yaw_rad))
        step_out: MotionStep | None = None
        confirm_n = p.peak_confirm_samples
        if len(self._acc_buf) == confirm_n + 2:
            _, prev_acc, _ = self._acc_buf[0]
            peak_t_s, peak_acc, peak_yaw = self._acc_buf[1]
            is_peak = (
                peak_acc > p.step_threshold
                and peak_acc >= prev_acc
                and all(peak_acc > self._acc_buf[j][1] for j in range(2, confirm_n + 2))
            )
            refractory_ok = (
                self._last_peak_t_s is None
                or (peak_t_s - self._last_peak_t_s) >= p.min_step_interval_s
            )
            if is_peak and refractory_ok:
                if self._last_peak_t_s is None:
                    cadence_hz = 1.7
                    dt_step = 1.0 / cadence_hz
                else:
                    dt_step = peak_t_s - self._last_peak_t_s
                    cadence_hz = 1.0 / float(np.clip(dt_step, 0.30, 1.50))
                    self._step_intervals.append(dt_step)

                acc_amp = float(peak_acc)
                stride_m = float(
                    np.clip(
                        p.stride_a + p.stride_b * cadence_hz + p.stride_c * acc_amp,
                        p.stride_min_m,
                        p.stride_max_m,
                    )
                )
                step_out = MotionStep(
                    t_s=t_s,
                    peak_t_s=peak_t_s,
                    dt_s=float(dt_step),
                    stride_m=stride_m,
                    heading_rad=peak_yaw,
                    cadence_hz=float(cadence_hz),
                    acc_amp=acc_amp,
                )
                self._last_peak_t_s = peak_t_s
                self.last_step_t_s = t_s
                self.total_steps += 1
                self.total_dist_m += stride_m
                self.speed_est = stride_m / float(np.clip(dt_step, 0.30, 1.50))

        return MotionOutput(
            t_s=t_s,
            dt_s=dt_s,
            yaw_rad=yaw_rad,
            yaw_rate_z=yaw_rate_z,
            rms_yaw_rate_0p5s=rms_yaw_rate,
            step=step_out,
            quat_fallback=quat_fallback,
            acc_hp=acc_hp,
        )


def _circular_median_and_mad(angles: np.ndarray) -> tuple[float, float, float]:
    """Compute branch-cut-free circular median, circular MAD, and circular std."""
    arr = np.asarray(angles, dtype=np.float64)
    if arr.size == 0:
        return 0.0, float("nan"), float("nan")
    diffs = np.angle(np.exp(1j * (arr[None, :] - arr[:, None])))
    l1_sums = np.sum(np.abs(diffs), axis=1)
    best_idx = int(np.argmin(l1_sums))
    med = wrap_angle(float(arr[best_idx]))
    mad = float(np.median(np.abs(np.angle(np.exp(1j * (arr - med))))))
    r_len = float(np.hypot(np.mean(np.cos(arr)), np.mean(np.sin(arr))))
    circ_std = math.sqrt(max(0.0, -2.0 * math.log(max(r_len, 1e-12))))
    return med, mad, circ_std


def _interp_xy(ref_t_s: np.ndarray, ref_xy: np.ndarray, t: float) -> np.ndarray:
    return np.array(
        [
            float(np.interp(t, ref_t_s, ref_xy[:, 0])),
            float(np.interp(t, ref_t_s, ref_xy[:, 1])),
        ],
        dtype=np.float64,
    )


def _window_path_length(ref_t_s: np.ndarray, ref_xy: np.ndarray, ta: float, tb: float) -> float:
    p_start = _interp_xy(ref_t_s, ref_xy, ta)
    p_end = _interp_xy(ref_t_s, ref_xy, tb)
    mask = (ref_t_s > ta) & (ref_t_s < tb)
    pts = [p_start]
    if np.any(mask):
        pts.extend(ref_xy[mask])
    pts.append(p_end)
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] < 2:
        return 0.0
    segs = np.diff(arr, axis=0)
    return float(np.sum(np.hypot(segs[:, 0], segs[:, 1])))


def fit_motion_calibration(
    events: list[Any],
    ref_t_s: np.ndarray,
    ref_xy: np.ndarray,
    base_params: MotionParams,
    heading_candidates: list[tuple] | None = None,
    purge_s: float = 0.0,
) -> tuple[MotionParams, dict[str, Any]]:
    """Fit heading convention and linear stride law strictly on training data."""
    ref_t = np.asarray(ref_t_s, dtype=np.float64).reshape(-1)
    ref_pos = np.asarray(ref_xy, dtype=np.float64).reshape(-1, 2)
    if ref_t.size < 2 or ref_pos.shape[0] != ref_t.size:
        raise ValueError("ref_t_s and ref_xy must have matching lengths >= 2")

    order = np.argsort(ref_t)
    ref_t = ref_t[order]
    ref_pos = ref_pos[order]

    t_min = float(ref_t[0]) + max(0.0, float(purge_s))
    t_max = float(ref_t[-1]) - max(0.0, float(purge_s))
    if t_max <= t_min:
        raise ValueError(f"purge_s={purge_s} leaves no valid training span in [{ref_t[0]}, {ref_t[-1]}]")

    raw_candidates = heading_candidates if heading_candidates is not None else list(_DEFAULT_HEADING_CANDIDATES)
    candidates: list[tuple[tuple[float, float, float], float]] = [
        ((float(ax[0]), float(ax[1]), float(ax[2])), float(sgn))
        for ax, sgn in raw_candidates
    ]

    # Run once with zero offset: R, yaw_rate_z, and bandpass step peaks are invariant to yaw convention.
    probe_params = MotionParams(
        heading_offset_rad=0.0,
        yaw_sign=base_params.yaw_sign,
        forward_axis=base_params.forward_axis,
        stride_a=base_params.stride_a,
        stride_b=base_params.stride_b,
        stride_c=base_params.stride_c,
        stride_min_m=base_params.stride_min_m,
        stride_max_m=base_params.stride_max_m,
        step_threshold=base_params.step_threshold,
        min_step_interval_s=base_params.min_step_interval_s,
        peak_confirm_samples=base_params.peak_confirm_samples,
        nominal_fs_hz=base_params.nominal_fs_hz,
        bandpass_hz=base_params.bandpass_hz,
        quat_norm_tol=base_params.quat_norm_tol,
        yaw_rate_window_s=base_params.yaw_rate_window_s,
        acc_mode=base_params.acc_mode,
        quat_order=base_params.quat_order,
        max_quat_step_deg=base_params.max_quat_step_deg,
    )
    proc = MotionPreprocessor(probe_params)

    sample_t: list[float] = []
    sample_R: list[np.ndarray] = []
    sample_rms_yr: list[float] = []
    steps: list[MotionStep] = []
    quat_norms: list[float] = []
    nonfinite_quats = 0
    out_of_tol_quats = 0

    for ev in events:
        _, raw_norm = normalize_quat(_to_wxyz(ev.quat, base_params.quat_order))
        if not math.isfinite(raw_norm):
            nonfinite_quats += 1
            out_of_tol_quats += 1
        else:
            quat_norms.append(raw_norm)
            if raw_norm < 1e-6 or abs(raw_norm - 1.0) > base_params.quat_norm_tol:
                out_of_tol_quats += 1

        out = proc.process(ev)
        if t_min <= out.t_s <= t_max:
            R_cur = proc.R
            if R_cur is not None:
                sample_t.append(out.t_s)
                sample_R.append(R_cur)
                sample_rms_yr.append(out.rms_yaw_rate_0p5s)
            if out.step is not None:
                steps.append(out.step)

    sample_t_arr = np.asarray(sample_t, dtype=np.float64)
    sample_yr_arr = np.asarray(sample_rms_yr, dtype=np.float64)

    # Collect straight walking windows (2.0 s span, 0.5 s hop) to identify axis/sign/offset.
    win_s = 2.0
    hop_s = 0.5
    strict_windows: list[tuple[float, int, int]] = []
    relaxed_windows: list[tuple[float, int, int]] = []
    if sample_t_arr.size >= 2:
        ta = t_min
        while ta + win_s <= t_max:
            tb = ta + win_s
            i0 = int(np.searchsorted(sample_t_arr, ta, side="left"))
            i1 = int(np.searchsorted(sample_t_arr, tb, side="right"))
            if i1 - i0 >= 5:
                p0 = _interp_xy(ref_t, ref_pos, ta)
                p1 = _interp_xy(ref_t, ref_pos, tb)
                dx = float(p1[0] - p0[0])
                dy = float(p1[1] - p0[1])
                disp = math.hypot(dx, dy)
                if disp > 1.5:
                    path_len = _window_path_length(ref_t, ref_pos, ta, tb)
                    straightness = disp / max(path_len, 1e-9)
                    if straightness > 0.90:
                        ref_heading = math.atan2(dy, dx)
                        relaxed_windows.append((ref_heading, i0, i1))
                        if float(np.mean(sample_yr_arr[i0:i1])) < 0.35:
                            strict_windows.append((ref_heading, i0, i1))
            ta += hop_s

    used_windows = strict_windows if len(strict_windows) >= 3 else relaxed_windows
    candidate_reports: list[dict[str, Any]] = []
    best_cand: tuple[tuple[float, float, float], float] = (base_params.forward_axis, base_params.yaw_sign)
    best_offset = base_params.heading_offset_rad
    best_score = (float("inf"), float("inf"))

    if used_windows:
        for axis, sign in candidates:
            errs: list[float] = []
            for ref_heading, i0, i1 in used_windows:
                yaws = np.array(
                    [rotmat_to_yaw(sample_R[idx], axis, sign) for idx in range(i0, i1)],
                    dtype=np.float64,
                )
                mean_yaw = math.atan2(float(np.mean(np.sin(yaws))), float(np.mean(np.cos(yaws))))
                errs.append(wrap_angle(ref_heading - mean_yaw))
            offset_rad, mad_rad, circ_std_rad = _circular_median_and_mad(np.asarray(errs, dtype=np.float64))
            candidate_reports.append(
                {
                    "forward_axis": list(axis),
                    "yaw_sign": float(sign),
                    "offset_rad": float(offset_rad),
                    "offset_deg": float(math.degrees(offset_rad)),
                    "mad_rad": float(mad_rad),
                    "mad_deg": float(math.degrees(mad_rad)),
                    "circ_std_rad": float(circ_std_rad),
                    "circ_std_deg": float(math.degrees(circ_std_rad)),
                }
            )
            score = (mad_rad, circ_std_rad)
            if score < best_score:
                best_score = score
                best_cand = (axis, sign)
                best_offset = offset_rad

    # Fit linear stride law stride = a + b * cadence_hz + c * acc_amp with gentle ridge toward base params.
    design_rows: list[list[float]] = []
    targets: list[float] = []
    for idx in range(1, len(steps)):
        prev_step = steps[idx - 1]
        cur_step = steps[idx]
        if prev_step.peak_t_s < t_min or cur_step.peak_t_s > t_max:
            continue
        dt_pair = cur_step.peak_t_s - prev_step.peak_t_s
        if not (0.30 <= dt_pair <= 1.50):
            continue
        p0 = _interp_xy(ref_t, ref_pos, prev_step.peak_t_s)
        p1 = _interp_xy(ref_t, ref_pos, cur_step.peak_t_s)
        ref_dist = math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))
        if ref_dist < 0.15 or ref_dist > 2.50:
            continue
        cadence_hz = 1.0 / dt_pair
        design_rows.append([1.0, cadence_hz, cur_step.acc_amp])
        targets.append(ref_dist)

    stride_a = base_params.stride_a
    stride_b = base_params.stride_b
    stride_c = base_params.stride_c
    stride_rmse_m: float | None = None
    if len(targets) >= 5:
        X = np.asarray(design_rows, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        theta0 = np.array([base_params.stride_a, base_params.stride_b, base_params.stride_c], dtype=np.float64)
        reg = np.diag([1e-3, 1e-2, 1e-2])
        delta = np.linalg.solve(X.T @ X + reg, X.T @ (y - X @ theta0))
        theta = theta0 + delta
        stride_a, stride_b, stride_c = float(theta[0]), float(theta[1]), float(theta[2])
        preds = np.clip(X @ theta, base_params.stride_min_m, base_params.stride_max_m)
        stride_rmse_m = float(np.sqrt(np.mean((preds - y) ** 2)))

    calibrated = MotionParams(
        heading_offset_rad=float(best_offset),
        yaw_sign=float(best_cand[1]),
        forward_axis=best_cand[0],
        stride_a=stride_a,
        stride_b=stride_b,
        stride_c=stride_c,
        stride_min_m=base_params.stride_min_m,
        stride_max_m=base_params.stride_max_m,
        step_threshold=base_params.step_threshold,
        min_step_interval_s=base_params.min_step_interval_s,
        peak_confirm_samples=base_params.peak_confirm_samples,
        nominal_fs_hz=base_params.nominal_fs_hz,
        bandpass_hz=base_params.bandpass_hz,
        quat_norm_tol=base_params.quat_norm_tol,
        yaw_rate_window_s=base_params.yaw_rate_window_s,
        acc_mode=base_params.acc_mode,
        quat_order=base_params.quat_order,
        max_quat_step_deg=base_params.max_quat_step_deg,
    )

    total_quats = len(quat_norms) + nonfinite_quats
    if quat_norms:
        qn_arr = np.asarray(quat_norms, dtype=np.float64)
        quat_stats = {
            "count": int(total_quats),
            "min": float(np.min(qn_arr)),
            "max": float(np.max(qn_arr)),
            "median": float(np.median(qn_arr)),
            "frac_out_of_tol": float(out_of_tol_quats / max(total_quats, 1)),
            "frac_nonfinite": float(nonfinite_quats / max(total_quats, 1)),
        }
    else:
        quat_stats = {
            "count": int(total_quats),
            "min": float("nan"),
            "max": float("nan"),
            "median": float("nan"),
            "frac_out_of_tol": float(out_of_tol_quats / max(total_quats, 1)),
            "frac_nonfinite": float(nonfinite_quats / max(total_quats, 1)),
        }

    diagnostics: dict[str, Any] = {
        "step_count": int(len(steps)),
        "stride_pairs": int(len(targets)),
        "stride_rmse_m": stride_rmse_m,
        "stride_params": {"a": stride_a, "b": stride_b, "c": stride_c},
        "selected_forward_axis": list(best_cand[0]),
        "selected_yaw_sign": float(best_cand[1]),
        "heading_offset_rad": float(best_offset),
        "heading_offset_deg": float(math.degrees(best_offset)),
        "straight_segments": int(len(used_windows)),
        "heading_candidates": sorted(candidate_reports, key=lambda r: (r["mad_rad"], r["circ_std_rad"])),
        "fallback_count": int(proc.fallback_count),
        "quat_jump_count": int(proc.quat_jump_count),
        "quat_norm_stats": quat_stats,
        "purge_s": float(purge_s),
    }
    return calibrated, diagnostics
