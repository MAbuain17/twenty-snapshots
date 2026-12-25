"""CIR burst profiling, masked kNN radio bank, and out-of-fold covariance calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

N_RX: int = 4
N_TAPS: int = 43
N_FEAT: int = N_RX * N_TAPS


@dataclass(frozen=True)
class RadioFix:
    """Single position estimate and spread diagnostic from a ``RadioBank`` query."""

    ok: bool
    xy: np.ndarray | None
    nn_dist: float
    spread: float
    n_valid_rx: int
    n_common_rx: int
    reason: str


def burst_profile(cir_burst: np.ndarray, masked: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Convert a ``(L, 2, 4, 43)`` CIR burst into a root-mean-power profile and rx mask.

    With ``masked=True``, rows where a receiver reports zero total energy are
    excluded from that receiver's average rather than biasing its profile down.
    With ``masked=False``, all rows are averaged directly to reproduce the pilot
    zero-filled sensitivity baseline.
    """
    arr = np.asarray(cir_burst, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[1:] != (2, N_RX, N_TAPS) or arr.shape[0] == 0:
        raise ValueError(f"cir_burst must have shape (L, 2, {N_RX}, {N_TAPS}) with L >= 1, got {arr.shape}")

    power = arr[:, 0] ** 2 + arr[:, 1] ** 2
    row_valid = power.sum(axis=2) > 0.0

    if masked:
        counts = row_valid.sum(axis=0)
        valid_mask = counts > 0
        avg_power = np.zeros((N_RX, N_TAPS), dtype=np.float64)
        if np.any(valid_mask):
            sum_power = (power * row_valid[:, :, None]).sum(axis=0)
            avg_power[valid_mask] = sum_power[valid_mask] / counts[valid_mask, None]
        feat = np.sqrt(avg_power)
    else:
        avg_power = power.mean(axis=0)
        feat = np.sqrt(avg_power)
        valid_mask = np.full(N_RX, bool(row_valid.any()), dtype=bool)

    return feat.astype(np.float64), valid_mask.astype(bool)


class RadioBank:
    """In-memory CIR fingerprint bank with receiver-masked distance-weighted kNN."""

    def __init__(
        self,
        feats: np.ndarray,
        valid_mask: np.ndarray,
        xy: np.ndarray,
        t_s: np.ndarray,
        length: int,
        masked: bool = True,
    ) -> None:
        feats_arr = np.ascontiguousarray(feats, dtype=np.float64)
        vmask_arr = np.ascontiguousarray(valid_mask, dtype=bool)
        xy_arr = np.ascontiguousarray(xy, dtype=np.float64)
        t_s_arr = np.ascontiguousarray(t_s, dtype=np.float64)

        if feats_arr.ndim != 3 or feats_arr.shape[1:] != (N_RX, N_TAPS):
            raise ValueError(f"feats must have shape (N, {N_RX}, {N_TAPS}), got {feats_arr.shape}")
        n = feats_arr.shape[0]
        if vmask_arr.shape != (n, N_RX):
            raise ValueError(f"valid_mask must have shape ({n}, {N_RX}), got {vmask_arr.shape}")
        if xy_arr.shape != (n, 2):
            raise ValueError(f"xy must have shape ({n}, 2), got {xy_arr.shape}")
        if t_s_arr.shape != (n,):
            raise ValueError(f"t_s must have shape ({n},), got {t_s_arr.shape}")
        if int(length) <= 0:
            raise ValueError(f"length must be positive, got {length}")

        feats_arr.setflags(write=False)
        vmask_arr.setflags(write=False)
        xy_arr.setflags(write=False)
        t_s_arr.setflags(write=False)

        self.feats = feats_arr
        self.valid_mask = vmask_arr
        self.xy = xy_arr
        self.t_s = t_s_arr
        self.length = int(length)
        self.masked = bool(masked)

        # Split receivers into contiguous (N, 43) blocks so queries run through BLAS gemv.
        rx_feats = []
        rx_sq = np.empty((n, N_RX), dtype=np.float64)
        for r in range(N_RX):
            block = np.ascontiguousarray(feats_arr[:, r, :], dtype=np.float64)
            block.setflags(write=False)
            rx_feats.append(block)
            rx_sq[:, r] = (block * block).sum(axis=1)
        rx_sq.setflags(write=False)
        self._rx_feats: tuple[np.ndarray, ...] = tuple(rx_feats)
        self._rx_sq_norm = rx_sq

    def __len__(self) -> int:
        return int(self.t_s.shape[0])

    @classmethod
    def from_training_arrays(
        cls,
        t_us: np.ndarray,
        t_s: np.ndarray,
        cir: np.ndarray,
        xy: np.ndarray,
        length: int,
        query_times_s: np.ndarray | None = None,
        window_us: int = 250_000,
        step_s: float = 0.25,
        masked: bool = True,
        min_valid_rx: int = 2,
        exclude_mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> RadioBank:
        """Build a bank via forward burst acquisition matching online replay.

        Each burst collects the first ``length`` samples inside
        ``[q_us, q_us + window_us)`` and inherits the timestamp and position of
        its final delivered row.
        """
        t_us_arr = np.asarray(t_us, dtype=np.int64)
        t_s_arr = np.asarray(t_s, dtype=np.float64)
        xy_arr = np.asarray(xy, dtype=np.float64)
        req_len = int(length)
        win_us = int(window_us)
        if req_len <= 0:
            raise ValueError(f"length must be positive, got {length}")
        if win_us <= 0:
            raise ValueError(f"window_us must be positive, got {window_us}")
        if len(t_s_arr) == 0:
            return cls(
                np.empty((0, N_RX, N_TAPS), dtype=np.float64),
                np.empty((0, N_RX), dtype=bool),
                np.empty((0, 2), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                length=req_len,
                masked=masked,
            )

        if query_times_s is None:
            grid = np.arange(0.25, float(t_s_arr[-1]) - 0.25, float(step_s), dtype=np.float64)
        else:
            grid = np.asarray(query_times_s, dtype=np.float64)

        feats_list: list[np.ndarray] = []
        vmask_list: list[np.ndarray] = []
        xy_list: list[np.ndarray] = []
        end_t_list: list[float] = []

        for q_s in grid:
            start_us = int(round(float(q_s) * 1_000_000.0))
            end_us = start_us + win_us
            lo = int(np.searchsorted(t_us_arr, start_us, side="left"))
            hi = int(np.searchsorted(t_us_arr, end_us, side="left"))
            if hi - lo < req_len:
                continue

            feat, vmask = burst_profile(cir[lo : lo + req_len], masked=masked)
            if masked and int(vmask.sum()) < min_valid_rx:
                continue

            last_idx = lo + req_len - 1
            feats_list.append(feat)
            vmask_list.append(vmask)
            xy_list.append(xy_arr[last_idx])
            end_t_list.append(float(t_s_arr[last_idx]))

        if not feats_list:
            return cls(
                np.empty((0, N_RX, N_TAPS), dtype=np.float64),
                np.empty((0, N_RX), dtype=bool),
                np.empty((0, 2), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                length=req_len,
                masked=masked,
            )

        feats_out = np.stack(feats_list, axis=0)
        vmask_out = np.stack(vmask_list, axis=0)
        xy_out = np.stack(xy_list, axis=0)
        t_out = np.asarray(end_t_list, dtype=np.float64)

        if exclude_mask_fn is not None:
            excl = np.asarray(exclude_mask_fn(t_out), dtype=bool)
            if excl.shape != t_out.shape:
                raise ValueError(f"exclude_mask_fn returned shape {excl.shape}, expected {t_out.shape}")
            keep = ~excl
            feats_out = feats_out[keep]
            vmask_out = vmask_out[keep]
            xy_out = xy_out[keep]
            t_out = t_out[keep]

        return cls(
            feats=feats_out,
            valid_mask=vmask_out,
            xy=xy_out,
            t_s=t_out,
            length=req_len,
            masked=masked,
        )

    def query_profile(
        self,
        feat: np.ndarray,
        valid_mask: np.ndarray,
        n_neighbors: int = 5,
        min_common_rx: int = 2,
        valid_bank_mask: np.ndarray | None = None,
    ) -> RadioFix:
        """Query the bank with a precomputed ``(4, 43)`` profile and receiver mask."""
        feat_arr = np.asarray(feat, dtype=np.float64)
        vmask = np.asarray(valid_mask, dtype=bool)
        if feat_arr.shape != (N_RX, N_TAPS):
            raise ValueError(f"feat must have shape ({N_RX}, {N_TAPS}), got {feat_arr.shape}")
        if vmask.shape != (N_RX,):
            raise ValueError(f"valid_mask must have shape ({N_RX},), got {vmask.shape}")
        if int(n_neighbors) <= 0:
            raise ValueError(f"n_neighbors must be positive, got {n_neighbors}")
        if int(min_common_rx) <= 0:
            raise ValueError(f"min_common_rx must be positive, got {min_common_rx}")

        n_valid_rx = int(vmask.sum())
        if self.masked and n_valid_rx < min_common_rx:
            return RadioFix(
                ok=False,
                xy=None,
                nn_dist=float("nan"),
                spread=float("nan"),
                n_valid_rx=n_valid_rx,
                n_common_rx=0,
                reason="insufficient_valid_rx",
            )

        n = len(self.t_s)
        if n == 0:
            return RadioFix(
                ok=False,
                xy=None,
                nn_dist=float("nan"),
                spread=float("nan"),
                n_valid_rx=n_valid_rx,
                n_common_rx=0,
                reason="empty_bank",
            )

        common = self.valid_mask & vmask[None, :]
        n_common = common.sum(axis=1)
        eligible = n_common >= min_common_rx
        if valid_bank_mask is not None:
            bank_mask = np.asarray(valid_bank_mask, dtype=bool)
            if bank_mask.shape != (n,):
                raise ValueError(f"valid_bank_mask must have shape ({n},), got {bank_mask.shape}")
            eligible &= bank_mask

        elig_idx = np.flatnonzero(eligible)
        if len(elig_idx) == 0:
            return RadioFix(
                ok=False,
                xy=None,
                nn_dist=float("nan"),
                spread=float("nan"),
                n_valid_rx=n_valid_rx,
                n_common_rx=0,
                reason="no_common_rx",
            )

        num = np.zeros(n, dtype=np.float64)
        q_sq_total = 0.0
        for r in range(N_RX):
            if not vmask[r]:
                continue
            q_r = np.ascontiguousarray(feat_arr[r], dtype=np.float64)
            q_sq = float(q_r @ q_r)
            q_sq_total += q_sq
            d_r = self._rx_sq_norm[:, r] + q_sq - 2.0 * (self._rx_feats[r] @ q_r)
            np.maximum(d_r, 0.0, out=d_r)
            num += d_r * self.valid_mask[:, r]

        denom = n_common[elig_idx].astype(np.float64) * N_TAPS
        dists_sq = num[elig_idx] / denom

        # The dot-product identity can leave ~1e-15 cancellation error on exact
        # matches; recompute those few candidates directly to preserve exact zeros.
        rx_scale = (self._rx_sq_norm[elig_idx] * common[elig_idx]).sum(axis=1) / denom
        q_scale = q_sq_total / max(1, n_valid_rx * N_TAPS)
        near_zero = dists_sq <= 1e-11 * np.maximum(1.0, rx_scale + q_scale)
        if np.any(near_zero):
            nz_pos = np.flatnonzero(near_zero)
            nz_idx = elig_idx[nz_pos]
            diff = self.feats[nz_idx] - feat_arr[None, :, :]
            exact_num = ((diff * diff).sum(axis=2) * common[nz_idx]).sum(axis=1)
            dists_sq[nz_pos] = exact_num / denom[nz_pos]

        dists = np.sqrt(dists_sq)

        exact_mask = dists == 0.0
        if np.any(exact_mask):
            chosen = elig_idx[exact_mask]
            pts = self.xy[chosen]
            xy_hat = pts.mean(axis=0)
            spread = float(np.sqrt(((pts - xy_hat) ** 2).sum(axis=1).mean()))
            return RadioFix(
                ok=True,
                xy=xy_hat,
                nn_dist=0.0,
                spread=spread,
                n_valid_rx=n_valid_rx,
                n_common_rx=int(np.median(n_common[chosen])),
                reason="ok",
            )

        # elig_idx is ascending, so mergesort breaks exact distance ties deterministically.
        order = np.argsort(dists, kind="mergesort")
        k = min(int(n_neighbors), len(elig_idx))
        top = order[:k]
        chosen = elig_idx[top]
        top_d = dists[top]
        weights = 1.0 / top_d
        w_sum = float(weights.sum())
        pts = self.xy[chosen]
        xy_hat = (weights[:, None] * pts).sum(axis=0) / w_sum
        spread = float(np.sqrt((weights * ((pts - xy_hat) ** 2).sum(axis=1)).sum() / w_sum))

        return RadioFix(
            ok=True,
            xy=xy_hat,
            nn_dist=float(top_d[0]),
            spread=spread,
            n_valid_rx=n_valid_rx,
            n_common_rx=int(np.median(n_common[chosen])),
            reason="ok",
        )

    def query(
        self,
        cir_burst: np.ndarray,
        n_neighbors: int = 5,
        min_common_rx: int = 2,
        valid_bank_mask: np.ndarray | None = None,
    ) -> RadioFix:
        """Profile ``cir_burst`` using this bank's masking mode and query it."""
        feat, vmask = burst_profile(cir_burst, masked=self.masked)
        return self.query_profile(
            feat,
            vmask,
            n_neighbors=n_neighbors,
            min_common_rx=min_common_rx,
            valid_bank_mask=valid_bank_mask,
        )


def _ensure_spd(cov: np.ndarray, min_eig: float) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(sym)
    floored = np.maximum(vals, float(min_eig))
    out = (vecs * floored) @ vecs.T
    return 0.5 * (out + out.T)


class RadioCalibrator:
    """Spread-conditioned 2x2 measurement covariance fitted from purged OOF residuals."""

    def __init__(
        self,
        bin_edges: dict[int, list[float]],
        cov_by_bin: dict[int, list[np.ndarray]],
        pooled_cov: dict[int, np.ndarray],
        support_counts: dict[int, list[int]],
        oof_residuals: dict[int, np.ndarray],
        oof_spreads: dict[int, np.ndarray],
        min_eig: float = 0.04,
        shrinkage: float = 50.0,
    ) -> None:
        self.bin_edges = {int(k): [float(x) for x in v] for k, v in bin_edges.items()}
        self.cov_by_bin = {
            int(k): [np.asarray(m, dtype=np.float64) for m in v]
            for k, v in cov_by_bin.items()
        }
        self.pooled_cov = {int(k): np.asarray(v, dtype=np.float64) for k, v in pooled_cov.items()}
        self.support_counts = {int(k): [int(c) for c in v] for k, v in support_counts.items()}
        self.oof_residuals = {
            int(k): np.asarray(v, dtype=np.float64) for k, v in oof_residuals.items()
        }
        self.oof_spreads = {
            int(k): np.asarray(v, dtype=np.float64) for k, v in oof_spreads.items()
        }
        self.min_eig = float(min_eig)
        self.shrinkage = float(shrinkage)

    @classmethod
    def fit_oof(
        cls,
        banks: dict[int, RadioBank],
        n_blocks: int = 3,
        purge_s: float = 10.0,
        n_neighbors: int = 5,
        min_common_rx: int = 2,
        n_spread_bins: int = 3,
        shrinkage: float = 50.0,
        min_eig: float = 0.04,
    ) -> RadioCalibrator:
        """Fit per-length covariance bins using contiguous purged time blocks."""
        if int(n_blocks) < 2:
            raise ValueError(f"n_blocks must be >= 2, got {n_blocks}")
        if int(n_spread_bins) < 1:
            raise ValueError(f"n_spread_bins must be >= 1, got {n_spread_bins}")
        if float(shrinkage) < 0.0:
            raise ValueError(f"shrinkage must be non-negative, got {shrinkage}")
        if float(min_eig) <= 0.0:
            raise ValueError(f"min_eig must be positive, got {min_eig}")

        bin_edges: dict[int, list[float]] = {}
        cov_by_bin: dict[int, list[np.ndarray]] = {}
        pooled_cov: dict[int, np.ndarray] = {}
        support_counts: dict[int, list[int]] = {}
        oof_residuals: dict[int, np.ndarray] = {}
        oof_spreads: dict[int, np.ndarray] = {}

        for length, bank in banks.items():
            length_i = int(length)
            n = len(bank)
            if n == 0:
                raise ValueError(f"Cannot calibrate empty RadioBank for length={length_i}")

            order = np.argsort(bank.t_s, kind="mergesort")
            residuals_list: list[np.ndarray] = []
            spreads_list: list[float] = []

            for val_idx in np.array_split(order, int(n_blocks)):
                if len(val_idx) == 0:
                    continue
                t_lo = float(bank.t_s[val_idx].min())
                t_hi = float(bank.t_s[val_idx].max())
                ref_mask = (bank.t_s < t_lo - purge_s) | (bank.t_s > t_hi + purge_s)
                if not np.any(ref_mask):
                    continue

                for idx in val_idx:
                    fix = bank.query_profile(
                        bank.feats[idx],
                        bank.valid_mask[idx],
                        n_neighbors=n_neighbors,
                        min_common_rx=min_common_rx,
                        valid_bank_mask=ref_mask,
                    )
                    if fix.ok and fix.xy is not None:
                        residuals_list.append(fix.xy - bank.xy[idx])
                        spreads_list.append(float(fix.spread))

            if not residuals_list:
                raise ValueError(f"No valid OOF fixes produced for length={length_i}")

            res = np.stack(residuals_list, axis=0)
            spr = np.asarray(spreads_list, dtype=np.float64)
            cov_pool = _ensure_spd((res.T @ res) / len(res), min_eig)

            if n_spread_bins == 1:
                edges: list[float] = []
            else:
                quantiles = np.linspace(0.0, 1.0, int(n_spread_bins) + 1)[1:-1]
                edges = [float(x) for x in np.quantile(spr, quantiles)]

            bin_ids = np.digitize(spr, edges, right=False)
            covs: list[np.ndarray] = []
            counts: list[int] = []
            for b in range(len(edges) + 1):
                mask_b = bin_ids == b
                n_b = int(mask_b.sum())
                counts.append(n_b)
                if n_b > 0:
                    eb = res[mask_b]
                    cov_b = (eb.T @ eb) / n_b
                    shrunk = (n_b * cov_b + shrinkage * cov_pool) / (n_b + shrinkage)
                else:
                    shrunk = cov_pool.copy()
                covs.append(_ensure_spd(shrunk, min_eig))

            bin_edges[length_i] = edges
            cov_by_bin[length_i] = covs
            pooled_cov[length_i] = cov_pool
            support_counts[length_i] = counts
            oof_residuals[length_i] = res
            oof_spreads[length_i] = spr

        return cls(
            bin_edges=bin_edges,
            cov_by_bin=cov_by_bin,
            pooled_cov=pooled_cov,
            support_counts=support_counts,
            oof_residuals=oof_residuals,
            oof_spreads=oof_spreads,
            min_eig=min_eig,
            shrinkage=shrinkage,
        )

    def covariance(self, length: int, spread: float) -> np.ndarray:
        """Return the shrunk 2x2 measurement covariance for ``(length, spread)``."""
        length_i = int(length)
        if not np.isfinite(spread):
            return self.pooled_cov[length_i].copy()
        edges = self.bin_edges[length_i]
        b = int(np.digitize(float(spread), edges, right=False))
        return self.cov_by_bin[length_i][b].copy()

    def pooled_covariance(self, length: int) -> np.ndarray:
        """Return the pooled OOF 2x2 measurement covariance for ``length``."""
        return self.pooled_cov[int(length)].copy()

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration parameters and OOF diagnostics to plain Python types."""
        return {
            "min_eig": self.min_eig,
            "shrinkage": self.shrinkage,
            "bin_edges": {str(k): list(v) for k, v in self.bin_edges.items()},
            "cov_by_bin": {
                str(k): [m.tolist() for m in v] for k, v in self.cov_by_bin.items()
            },
            "pooled_cov": {str(k): v.tolist() for k, v in self.pooled_cov.items()},
            "support_counts": {str(k): list(v) for k, v in self.support_counts.items()},
            "oof_residuals": {str(k): v.tolist() for k, v in self.oof_residuals.items()},
            "oof_spreads": {str(k): v.tolist() for k, v in self.oof_spreads.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RadioCalibrator:
        """Deserialize a ``RadioCalibrator`` from ``to_dict`` output."""
        bin_edges = {int(k): [float(x) for x in v] for k, v in data["bin_edges"].items()}
        cov_by_bin = {
            int(k): [np.asarray(m, dtype=np.float64) for m in v]
            for k, v in data["cov_by_bin"].items()
        }
        pooled_cov = {
            int(k): np.asarray(v, dtype=np.float64) for k, v in data["pooled_cov"].items()
        }
        support_counts = {
            int(k): [int(c) for c in v] for k, v in data["support_counts"].items()
        }
        raw_res = data.get("oof_residuals", {})
        oof_residuals = {
            int(k): (
                np.asarray(raw_res[str(k)], dtype=np.float64).reshape(-1, 2)
                if str(k) in raw_res
                else np.empty((0, 2), dtype=np.float64)
            )
            for k in bin_edges
        }
        raw_spr = data.get("oof_spreads", {})
        oof_spreads = {
            int(k): (
                np.asarray(raw_spr[str(k)], dtype=np.float64)
                if str(k) in raw_spr
                else np.empty(0, dtype=np.float64)
            )
            for k in bin_edges
        }
        return cls(
            bin_edges=bin_edges,
            cov_by_bin=cov_by_bin,
            pooled_cov=pooled_cov,
            support_counts=support_counts,
            oof_residuals=oof_residuals,
            oof_spreads=oof_spreads,
            min_eig=float(data.get("min_eig", 0.04)),
            shrinkage=float(data.get("shrinkage", 50.0)),
        )
