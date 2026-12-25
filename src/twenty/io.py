"""Dataset loading, read-only truth access, and metered radio burst I/O."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np

EXPECTED_FIELDS: tuple[str, ...] = (
    "timestamp",
    "reference",
    "cir",
    "acc",
    "rot",
    "mag",
    "quat",
)
CIR_SHAPE_TAIL: tuple[int, int, int] = (2, 4, 43)


def file_sha256(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha256(path: Path, expected_hex: str) -> bool:
    """Return True if ``path`` matches ``expected_hex``."""
    return file_sha256(path) == expected_hex.strip().lower()


def _readonly_copy(arr: np.ndarray, dtype: np.dtype[Any] | type[Any] | None = None) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True, order="C")
    out.setflags(write=False)
    return out


def _readonly_view(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.setflags(write=False)
    return view


@dataclass(frozen=True)
class MotionEvent:
    """Single inertial sample exposed to the online scheduler and filter.

    CIR and reference coordinates are excluded by construction so causal
    evaluation code cannot read privileged radio or truth fields through the
    motion stream.
    """

    idx: int
    t_us: int
    t_s: float
    acc: np.ndarray
    rot: np.ndarray
    mag: np.ndarray
    quat: np.ndarray


@dataclass(frozen=True)
class AcquisitionResult:
    """Outcome of a single metered radio burst request."""

    ok: bool
    requested: int
    delivered_rows: int
    delivered_t_us: int | None
    cir_burst: np.ndarray | None
    row_indices: tuple[int, ...]
    reason: str


class MeteredRadioReader:
    """Enforces window bounds, disjoint row charging, and immutable backing data."""

    def __init__(self, t_us: np.ndarray, t_s: np.ndarray, cir: np.ndarray) -> None:
        t_us_arr = _readonly_copy(np.asarray(t_us), dtype=np.int64)
        t_s_arr = _readonly_copy(np.asarray(t_s), dtype=np.float64)
        cir_arr = _readonly_copy(np.asarray(cir))

        if t_us_arr.ndim != 1 or t_s_arr.ndim != 1:
            raise ValueError("t_us and t_s must be 1D arrays")
        if cir_arr.ndim != 4 or cir_arr.shape[1:] != CIR_SHAPE_TAIL:
            raise ValueError(f"cir must have shape (N, {CIR_SHAPE_TAIL}), got {cir_arr.shape}")
        n = len(t_us_arr)
        if len(t_s_arr) != n or len(cir_arr) != n:
            raise ValueError("t_us, t_s, and cir must share the same leading dimension")
        if n > 1 and not np.all(np.diff(t_us_arr) >= 0):
            raise ValueError("t_us must be monotonically non-decreasing")

        self._t_us = t_us_arr
        self._t_s = t_s_arr
        self._cir = cir_arr
        self.reset_ledger()

    def _charge_rows(self, requested: int, rows: tuple[int, ...]) -> None:
        # Slots are disjoint half-open windows; overlap indicates a scheduler or
        # windowing bug that would silently read the same snapshot twice.
        overlap = self.unique_charged_rows.intersection(rows)
        if overlap:
            sample = sorted(overlap)[:5]
            raise RuntimeError(f"Duplicate charged CIR row indices detected: {sample}")
        self.charged_snapshots += requested
        self.request_count += 1
        self.unique_charged_rows.update(rows)

    def acquire_initial(self, n_rows: int = 20) -> AcquisitionResult:
        """Acquire the initial startup burst starting at index 0."""
        requested = int(n_rows)
        if requested <= 0:
            raise ValueError(f"n_rows must be positive, got {n_rows}")

        take = min(requested, len(self._t_us))
        rows = tuple(range(take))
        self._charge_rows(requested, rows)

        if take < requested:
            self.failed_count += 1
            self.delivered_snapshots += take
            delivered_t_us = int(self._t_us[take - 1]) if take > 0 else None
            return AcquisitionResult(
                ok=False,
                requested=requested,
                delivered_rows=take,
                delivered_t_us=delivered_t_us,
                cir_burst=None,
                row_indices=rows,
                reason="insufficient_rows",
            )

        self.delivered_snapshots += take
        return AcquisitionResult(
            ok=True,
            requested=requested,
            delivered_rows=take,
            delivered_t_us=int(self._t_us[take - 1]),
            cir_burst=self._cir[:take].copy(),
            row_indices=rows,
            reason="ok",
        )

    def acquire(self, t_start_us: int, length: int, window_us: int = 250_000) -> AcquisitionResult:
        """Acquire the first ``length`` rows inside ``[t_start_us, t_start_us + window_us)``."""
        requested = int(length)
        if requested <= 0:
            raise ValueError(f"length must be positive, got {length}")
        win = int(window_us)
        if win <= 0:
            raise ValueError(f"window_us must be positive, got {window_us}")

        start_us = int(t_start_us)
        end_us = start_us + win
        lo = int(np.searchsorted(self._t_us, start_us, side="left"))
        hi = int(np.searchsorted(self._t_us, end_us, side="left"))
        take_hi = min(hi, lo + requested)
        rows = tuple(range(lo, take_hi))

        # Requested length is always billed even on a short or empty window.
        self._charge_rows(requested, rows)
        n_rows = len(rows)

        if n_rows < requested:
            self.failed_count += 1
            self.delivered_snapshots += n_rows
            return AcquisitionResult(
                ok=False,
                requested=requested,
                delivered_rows=n_rows,
                delivered_t_us=end_us,
                cir_burst=None,
                row_indices=rows,
                reason="insufficient_rows",
            )

        self.delivered_snapshots += n_rows
        return AcquisitionResult(
            ok=True,
            requested=requested,
            delivered_rows=n_rows,
            delivered_t_us=int(self._t_us[take_hi - 1]),
            cir_burst=self._cir[lo:take_hi].copy(),
            row_indices=rows,
            reason="ok",
        )

    def reset_ledger(self) -> None:
        """Zero all accounting counters and clear charged row indices."""
        self.charged_snapshots: int = 0
        self.delivered_snapshots: int = 0
        self.request_count: int = 0
        self.failed_count: int = 0
        self.unique_charged_rows: set[int] = set()

    def clone_ledger_state(self) -> dict[str, Any]:
        """Snapshot ledger counters for speculative rollback."""
        return {
            "charged_snapshots": self.charged_snapshots,
            "delivered_snapshots": self.delivered_snapshots,
            "request_count": self.request_count,
            "failed_count": self.failed_count,
            "unique_charged_rows": set(self.unique_charged_rows),
        }

    def restore_ledger_state(self, state: dict[str, Any]) -> None:
        """Restore ledger counters from a previous ``clone_ledger_state`` snapshot."""
        self.charged_snapshots = int(state["charged_snapshots"])
        self.delivered_snapshots = int(state["delivered_snapshots"])
        self.request_count = int(state["request_count"])
        self.failed_count = int(state["failed_count"])
        self.unique_charged_rows = set(state["unique_charged_rows"])

    def make_branch_reader(self) -> MeteredRadioReader:
        """Create an independent ledger sharing this reader's immutable arrays."""
        branch = object.__new__(MeteredRadioReader)
        branch._t_us = self._t_us
        branch._t_s = self._t_s
        branch._cir = self._cir
        branch.reset_ledger()
        return branch


class TruthTable:
    """Read-only ground-truth trajectory with gap-aware linear interpolation."""

    def __init__(self, t_us: np.ndarray, t_s: np.ndarray, xy: np.ndarray) -> None:
        t_us_arr = _readonly_copy(np.asarray(t_us), dtype=np.int64)
        t_s_arr = _readonly_copy(np.asarray(t_s), dtype=np.float64)
        xy_arr = _readonly_copy(np.asarray(xy), dtype=np.float64)

        if t_us_arr.ndim != 1 or t_s_arr.ndim != 1:
            raise ValueError("t_us and t_s must be 1D arrays")
        if xy_arr.ndim != 2 or xy_arr.shape[1] != 2:
            raise ValueError(f"xy must have shape (N, 2), got {xy_arr.shape}")
        n = len(t_s_arr)
        if len(t_us_arr) != n or len(xy_arr) != n:
            raise ValueError("t_us, t_s, and xy must share the same leading dimension")
        if n > 0 and not np.all(np.isfinite(t_s_arr)):
            raise ValueError("t_s must be finite")
        if n > 1 and not np.all(np.diff(t_s_arr) >= 0.0):
            raise ValueError("t_s must be monotonically non-decreasing")

        self._t_us = t_us_arr
        self._t_s = t_s_arr
        self._xy = xy_arr

    @property
    def t_us(self) -> np.ndarray:
        return self._t_us

    @property
    def t_s(self) -> np.ndarray:
        return self._t_s

    @property
    def xy(self) -> np.ndarray:
        return self._xy

    def interpolate(
        self,
        query_t_s: np.ndarray,
        max_gap_s: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Linearly interpolate ``xy`` at ``query_t_s`` without extrapolation.

        Points outside ``[t_s[0], t_s[-1]]`` or bracketed by a gap exceeding
        ``max_gap_s`` are marked ``False`` in ``valid_mask`` with NaN coordinates.
        """
        q = np.asarray(query_t_s, dtype=np.float64)
        if q.ndim != 1:
            raise ValueError(f"query_t_s must be 1D, got shape {q.shape}")

        m = len(q)
        xy_out = np.full((m, 2), np.nan, dtype=np.float64)
        valid = np.zeros(m, dtype=bool)
        if m == 0 or len(self._t_s) == 0 or max_gap_s < 0.0:
            return xy_out, valid

        in_range = np.isfinite(q) & (q >= self._t_s[0]) & (q <= self._t_s[-1])
        if not np.any(in_range):
            return xy_out, valid

        in_idx = np.flatnonzero(in_range)
        q_in = q[in_idx]
        right = np.searchsorted(self._t_s, q_in, side="left")

        exact = self._t_s[right] == q_in
        if np.any(exact):
            ex_out = in_idx[exact]
            xy_out[ex_out] = self._xy[right[exact]]
            valid[ex_out] = True

        between = ~exact
        if np.any(between):
            r = right[between]
            l = r - 1
            t_l = self._t_s[l]
            t_r = self._t_s[r]
            gap = t_r - t_l
            ok = gap <= max_gap_s
            if np.any(ok):
                ok_out = in_idx[between][ok]
                l_ok = l[ok]
                r_ok = r[ok]
                alpha = (q_in[between][ok] - t_l[ok]) / gap[ok]
                xy_out[ok_out] = (1.0 - alpha)[:, None] * self._xy[l_ok] + alpha[:, None] * self._xy[r_ok]
                valid[ok_out] = True

        return xy_out, valid

    def slice_mask(self, t_start_s: float, t_end_s: float) -> np.ndarray:
        """Return a boolean mask selecting rows with ``t_start_s <= t_s < t_end_s``."""
        return (self._t_s >= float(t_start_s)) & (self._t_s < float(t_end_s))


class RawDataset:
    """Validated immutable container for one IPIN HDF5 recording."""

    def __init__(
        self,
        *,
        name: str,
        timestamp: np.ndarray,
        t_us: np.ndarray,
        t_s: np.ndarray,
        cir: np.ndarray,
        acc: np.ndarray,
        rot: np.ndarray,
        mag: np.ndarray,
        quat: np.ndarray,
        reference: np.ndarray,
    ) -> None:
        self.name = name
        self.timestamp = timestamp
        self.t_us = t_us
        self.t_s = t_s
        self.cir = cir
        self.acc = acc
        self.rot = rot
        self.mag = mag
        self.quat = quat
        self.reference = reference

    @classmethod
    def from_arrays(
        cls,
        name: str,
        timestamp: np.ndarray,
        cir: np.ndarray,
        acc: np.ndarray,
        rot: np.ndarray,
        mag: np.ndarray,
        quat: np.ndarray,
        reference: np.ndarray,
    ) -> RawDataset:
        """Validate raw numpy arrays and construct an immutable ``RawDataset``."""
        ts = _readonly_copy(np.asarray(timestamp), dtype=np.float64)
        ref = _readonly_copy(np.asarray(reference), dtype=np.float64)
        acc_a = _readonly_copy(np.asarray(acc), dtype=np.float64)
        rot_a = _readonly_copy(np.asarray(rot), dtype=np.float64)
        mag_a = _readonly_copy(np.asarray(mag), dtype=np.float64)
        quat_a = _readonly_copy(np.asarray(quat), dtype=np.float64)
        cir_in = np.asarray(cir)
        if not np.issubdtype(cir_in.dtype, np.floating):
            raise ValueError(f"cir must have a floating-point dtype, got {cir_in.dtype}")
        cir_a = _readonly_copy(cir_in)

        if ts.ndim != 1 or len(ts) == 0:
            raise ValueError(f"timestamp must be a non-empty 1D array, got shape {ts.shape}")
        n = len(ts)

        expected_shapes = {
            "cir": (n, *CIR_SHAPE_TAIL),
            "reference": (n, 2),
            "acc": (n, 3),
            "rot": (n, 3),
            "mag": (n, 3),
            "quat": (n, 4),
        }
        arrays = {
            "timestamp": ts,
            "cir": cir_a,
            "reference": ref,
            "acc": acc_a,
            "rot": rot_a,
            "mag": mag_a,
            "quat": quat_a,
        }
        for field_name, exp_shape in expected_shapes.items():
            actual = arrays[field_name].shape
            if actual != exp_shape:
                raise ValueError(f"{field_name} must have shape {exp_shape}, got {actual}")

        for field_name, arr in arrays.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"{field_name} contains non-finite values")

        if n > 1 and not np.all(np.diff(ts) > 0.0):
            raise ValueError("timestamp must be strictly monotonically increasing")

        t_s = _readonly_copy(ts - ts[0], dtype=np.float64)
        t_us = _readonly_copy(np.rint(t_s * 1_000_000.0), dtype=np.int64)

        return cls(
            name=name,
            timestamp=ts,
            t_us=t_us,
            t_s=t_s,
            cir=cir_a,
            acc=acc_a,
            rot=rot_a,
            mag=mag_a,
            quat=quat_a,
            reference=ref,
        )

    def audit_summary(self) -> dict[str, Any]:
        """Compute dataset integrity summary matching ``pilot/check.py``."""
        dt = np.diff(self.timestamp)
        zero_cir_pct = np.round(
            100.0 * (self.cir == 0).all(axis=(1, 3)).mean(axis=0),
            3,
        ).tolist()
        suspect_quaternions = int(
            (np.abs(np.linalg.norm(self.quat, axis=1) - 1.0) > 0.05).sum()
        )
        return {
            "rows": int(len(self.timestamp)),
            "seconds": round(float(dt.sum()), 2) if len(dt) > 0 else 0.0,
            "median_ms": round(float(np.median(dt) * 1000.0), 2) if len(dt) > 0 else 0.0,
            "max_ms": round(float(dt.max() * 1000.0), 2) if len(dt) > 0 else 0.0,
            "zero_cir_pct": zero_cir_pct,
            "suspect_quaternions": suspect_quaternions,
        }

    def make_motion_events(self, start_idx: int = 0, end_idx: int | None = None) -> list[MotionEvent]:
        """Build the inertial-only event stream for ``[start_idx, end_idx)``."""
        n = len(self.t_us)
        lo = 0 if start_idx is None else int(start_idx)
        hi = n if end_idx is None else int(end_idx)
        if lo < 0 or hi > n or lo > hi:
            raise ValueError(f"Invalid slice [{lo}, {hi}) for dataset of length {n}")

        return [
            MotionEvent(
                idx=i,
                t_us=int(self.t_us[i]),
                t_s=float(self.t_s[i]),
                acc=_readonly_view(self.acc[i]),
                rot=_readonly_view(self.rot[i]),
                mag=_readonly_view(self.mag[i]),
                quat=_readonly_view(self.quat[i]),
            )
            for i in range(lo, hi)
        ]

    def make_radio_reader(self) -> MeteredRadioReader:
        """Create a metered reader over this recording's CIR stream."""
        return MeteredRadioReader(self.t_us, self.t_s, self.cir)

    def make_truth_table(self) -> TruthTable:
        """Create a read-only truth table over this recording's reference path."""
        return TruthTable(self.t_us, self.t_s, self.reference)

    def extract_training_arrays(self) -> dict[str, Any]:
        """Return copied arrays for offline training bank construction only."""
        return {
            "name": self.name,
            "timestamp": self.timestamp.copy(),
            "t_us": self.t_us.copy(),
            "t_s": self.t_s.copy(),
            "cir": self.cir.copy(),
            "xy": self.reference.copy(),
            "reference": self.reference.copy(),
            "acc": self.acc.copy(),
            "rot": self.rot.copy(),
            "mag": self.mag.copy(),
            "quat": self.quat.copy(),
        }


def load_dataset(path: Path, name: str | None = None) -> RawDataset:
    """Load and validate an IPIN HDF5 recording containing dataset ``ds``."""
    ds_path = Path(path)
    with h5py.File(ds_path, "r") as handle:
        if "ds" not in handle:
            raise ValueError(f"{ds_path} does not contain dataset 'ds'")
        data = handle["ds"][:]

    names = data.dtype.names
    if names is None:
        raise ValueError(f"{ds_path} dataset 'ds' must be a structured array")
    missing = [field for field in EXPECTED_FIELDS if field not in names]
    if missing:
        raise ValueError(f"{ds_path} dataset 'ds' is missing fields: {missing}")

    for field in EXPECTED_FIELDS:
        if not np.issubdtype(data[field].dtype, np.floating):
            raise ValueError(f"Field '{field}' must be floating-point, got {data[field].dtype}")

    return RawDataset.from_arrays(
        name=name if name is not None else ds_path.stem,
        timestamp=data["timestamp"],
        cir=data["cir"],
        acc=data["acc"],
        rot=data["rot"],
        mag=data["mag"],
        quat=data["quat"],
        reference=data["reference"],
    )
