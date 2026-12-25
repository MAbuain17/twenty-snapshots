"""Four-state planar EKF with Mahalanobis gating, optional recovery, and Joseph updates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .motion import wrap_angle

_H = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
_I4 = np.eye(4, dtype=np.float64)


def _sym_psd(mat: np.ndarray, min_eig: float) -> np.ndarray:
    """Symmetrize a matrix and floor its eigenvalues at ``min_eig``."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(eigvals[0]) < min_eig:
        floored = np.maximum(eigvals, min_eig)
        sym = (eigvecs * floored) @ eigvecs.T
        sym = 0.5 * (sym + sym.T)
    return sym


@dataclass(frozen=True)
class FilterParams:
    """Process noise, gating, and numerical parameters for :class:`PlanarEKF`."""

    init_heading_std_deg: float = 20.0
    init_stride_std: float = 0.15
    mahalanobis_gate_chi2: float = 9.21
    fixed_gain: float = 0.30
    q_pos_per_s: float = 0.02
    q_bias_per_s: float = 0.0025
    q_stride_per_s: float = 0.001
    q_bias_per_step: float = 0.0004
    q_stride_per_step: float = 0.0002
    recovery_max_rejects: int = 0
    recovery_pos_infl_m2: float = 0.0
    min_eig: float = 1e-9

    def to_dict(self) -> dict[str, Any]:
        return {
            "init_heading_std_deg": float(self.init_heading_std_deg),
            "init_stride_std": float(self.init_stride_std),
            "mahalanobis_gate_chi2": float(self.mahalanobis_gate_chi2),
            "fixed_gain": float(self.fixed_gain),
            "q_pos_per_s": float(self.q_pos_per_s),
            "q_bias_per_s": float(self.q_bias_per_s),
            "q_stride_per_s": float(self.q_stride_per_s),
            "q_bias_per_step": float(self.q_bias_per_step),
            "q_stride_per_step": float(self.q_stride_per_step),
            "recovery_max_rejects": int(self.recovery_max_rejects),
            "recovery_pos_infl_m2": float(self.recovery_pos_infl_m2),
            "min_eig": float(self.min_eig),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilterParams:
        defaults = cls()
        return cls(
            init_heading_std_deg=float(data.get("init_heading_std_deg", defaults.init_heading_std_deg)),
            init_stride_std=float(data.get("init_stride_std", defaults.init_stride_std)),
            mahalanobis_gate_chi2=float(data.get("mahalanobis_gate_chi2", defaults.mahalanobis_gate_chi2)),
            fixed_gain=float(data.get("fixed_gain", defaults.fixed_gain)),
            q_pos_per_s=float(data.get("q_pos_per_s", defaults.q_pos_per_s)),
            q_bias_per_s=float(data.get("q_bias_per_s", defaults.q_bias_per_s)),
            q_stride_per_s=float(data.get("q_stride_per_s", defaults.q_stride_per_s)),
            q_bias_per_step=float(data.get("q_bias_per_step", defaults.q_bias_per_step)),
            q_stride_per_step=float(data.get("q_stride_per_step", defaults.q_stride_per_step)),
            recovery_max_rejects=int(data.get("recovery_max_rejects", defaults.recovery_max_rejects)),
            recovery_pos_infl_m2=float(data.get("recovery_pos_infl_m2", defaults.recovery_pos_infl_m2)),
            min_eig=float(data.get("min_eig", defaults.min_eig)),
        )


@dataclass(frozen=True)
class UpdateResult:
    """Diagnostics returned by :meth:`PlanarEKF.update_radio`."""

    accepted: bool
    mahalanobis_sq: float
    innovation: np.ndarray
    S: np.ndarray
    pre_xy: np.ndarray
    post_xy: np.ndarray
    recovered: bool
    reason: str


class PlanarEKF:
    """Planar pedestrian EKF with state ``x = [px, py, heading_bias, stride_scale]``.

    Radio updates always use Joseph-form covariance propagation and eigenvalue
    flooring so branched counterfactual rollouts cannot drift non-PSD.
    """

    def __init__(self, params: FilterParams | None = None) -> None:
        self.params = params if params is not None else FilterParams()
        self.x = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        init_cov = np.diag(
            [
                1.0,
                1.0,
                math.radians(self.params.init_heading_std_deg) ** 2,
                self.params.init_stride_std ** 2,
            ]
        )
        self.P = _sym_psd(init_cov, self.params.min_eig)
        self._consecutive_rejects: int = 0

    def init(self, xy: np.ndarray, pos_cov: np.ndarray) -> None:
        """Reset filter state at position ``xy`` with position covariance ``pos_cov``."""
        pos = np.asarray(xy, dtype=np.float64).reshape(2)
        cov = np.asarray(pos_cov, dtype=np.float64).reshape(2, 2)
        self.x = np.array([pos[0], pos[1], 0.0, 1.0], dtype=np.float64)
        p_mat = np.zeros((4, 4), dtype=np.float64)
        p_mat[:2, :2] = 0.5 * (cov + cov.T)
        p_mat[2, 2] = math.radians(self.params.init_heading_std_deg) ** 2
        p_mat[3, 3] = self.params.init_stride_std ** 2
        self.P = _sym_psd(p_mat, self.params.min_eig)
        self._consecutive_rejects = 0

    def propagate_step(self, stride_m: float, heading_rad: float, dt_s: float = 0.0) -> None:
        """Propagate state and covariance across one confirmed pedestrian step."""
        dt = max(0.0, float(dt_s))
        stride = float(stride_m)
        b = float(self.x[2])
        s = float(self.x[3])
        u = float(heading_rad) + b
        cu = math.cos(u)
        su = math.sin(u)

        self.x[0] += s * stride * cu
        self.x[1] += s * stride * su

        f_mat = _I4.copy()
        f_mat[0, 2] = -s * stride * su
        f_mat[1, 2] = s * stride * cu
        f_mat[0, 3] = stride * cu
        f_mat[1, 3] = stride * su

        p = self.params
        q_mat = np.diag(
            [
                p.q_pos_per_s * dt,
                p.q_pos_per_s * dt,
                p.q_bias_per_s * dt + p.q_bias_per_step,
                p.q_stride_per_s * dt + p.q_stride_per_step,
            ]
        )
        self.P = _sym_psd(f_mat @ self.P @ f_mat.T + q_mat, p.min_eig)

    def propagate_time(self, dt_s: float) -> None:
        """Apply continuous-time random-walk covariance growth over ``dt_s``."""
        dt = max(0.0, float(dt_s))
        if dt == 0.0:
            return
        p = self.params
        q_mat = np.diag(
            [
                p.q_pos_per_s * dt,
                p.q_pos_per_s * dt,
                p.q_bias_per_s * dt,
                p.q_stride_per_s * dt,
            ]
        )
        self.P = _sym_psd(self.P + q_mat, p.min_eig)

    def update_radio(
        self,
        z: np.ndarray,
        R: np.ndarray,
        fixed_gain: float | None = None,
    ) -> UpdateResult:
        """Assimilate a 2D radio position measurement with optional fixed-gain mode."""
        meas = np.asarray(z, dtype=np.float64).reshape(2)
        r_mat = _sym_psd(np.asarray(R, dtype=np.float64).reshape(2, 2), self.params.min_eig)

        pre_xy = self.x[:2].copy()
        v = meas - pre_xy
        s_mat = _sym_psd(self.P[:2, :2] + r_mat, self.params.min_eig)
        m2 = float(v @ np.linalg.solve(s_mat, v))
        recovered = False

        if fixed_gain is None and m2 > self.params.mahalanobis_gate_chi2:
            self._consecutive_rejects += 1
            if (
                self.params.recovery_max_rejects > 0
                and self._consecutive_rejects >= self.params.recovery_max_rejects
            ):
                # Re-open position uncertainty after sustained rejections to escape lock-out.
                self.P[0, 0] += self.params.recovery_pos_infl_m2
                self.P[1, 1] += self.params.recovery_pos_infl_m2
                self.P = _sym_psd(self.P, self.params.min_eig)
                self._consecutive_rejects = 0
                s_mat = _sym_psd(self.P[:2, :2] + r_mat, self.params.min_eig)
                m2 = float(v @ np.linalg.solve(s_mat, v))
                if m2 <= self.params.mahalanobis_gate_chi2:
                    recovered = True
                else:
                    return UpdateResult(
                        accepted=False,
                        mahalanobis_sq=m2,
                        innovation=v.copy(),
                        S=s_mat.copy(),
                        pre_xy=pre_xy,
                        post_xy=pre_xy.copy(),
                        recovered=False,
                        reason="mahalanobis_gate",
                    )
            else:
                return UpdateResult(
                    accepted=False,
                    mahalanobis_sq=m2,
                    innovation=v.copy(),
                    S=s_mat.copy(),
                    pre_xy=pre_xy,
                    post_xy=pre_xy.copy(),
                    recovered=False,
                    reason="mahalanobis_gate",
                )

        if fixed_gain is not None:
            g = float(fixed_gain)
            k_mat = np.array(
                [
                    [g, 0.0],
                    [0.0, g],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ],
                dtype=np.float64,
            )
            # Fixed-gain ablation corrects position only without pulling bias or stride scale.
            self.x[:2] += g * v
            i_kh = _I4 - k_mat @ _H
            self.P = _sym_psd(i_kh @ self.P @ i_kh.T + k_mat @ r_mat @ k_mat.T, self.params.min_eig)
            self._consecutive_rejects = 0
            return UpdateResult(
                accepted=True,
                mahalanobis_sq=m2,
                innovation=v.copy(),
                S=s_mat.copy(),
                pre_xy=pre_xy,
                post_xy=self.x[:2].copy(),
                recovered=False,
                reason="fixed_gain",
            )

        k_mat = np.linalg.solve(s_mat, self.P[:2, :]).T
        self.x = self.x + k_mat @ v
        self.x[2] = wrap_angle(float(self.x[2]))
        self.x[3] = float(np.clip(self.x[3], 0.4, 2.0))

        i_kh = _I4 - k_mat @ _H
        self.P = _sym_psd(i_kh @ self.P @ i_kh.T + k_mat @ r_mat @ k_mat.T, self.params.min_eig)
        self._consecutive_rejects = 0
        return UpdateResult(
            accepted=True,
            mahalanobis_sq=m2,
            innovation=v.copy(),
            S=s_mat.copy(),
            pre_xy=pre_xy,
            post_xy=self.x[:2].copy(),
            recovered=recovered,
            reason="recovered" if recovered else "accepted",
        )

    def clone(self) -> PlanarEKF:
        """Return an independent copy of the filter state and covariance."""
        dup = PlanarEKF.__new__(PlanarEKF)
        dup.params = self.params
        dup.x = self.x.copy()
        dup.P = self.P.copy()
        dup._consecutive_rejects = self._consecutive_rejects
        return dup

    @property
    def xy(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def pos_cov(self) -> np.ndarray:
        return self.P[:2, :2].copy()

    @property
    def pos_trace(self) -> float:
        return float(self.P[0, 0] + self.P[1, 1])

    @property
    def bias(self) -> float:
        return float(self.x[2])

    @property
    def stride_scale(self) -> float:
        return float(self.x[3])

    @property
    def consecutive_rejects(self) -> int:
        return self._consecutive_rejects
