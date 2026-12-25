"""Causal burst-scheduling policies and past-only decision state.

Every feature in ``FEATURE_NAMES`` is strictly observable before a radio
acquisition begins. Current signal power, receiver validity, branch outcomes,
ground-truth error, time-of-day, and route index are intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .budget import (
    ACTIONS,
    SLOTS_PER_BLOCK,
    periodic,
    random_burst_plan,
)

FEATURE_NAMES: tuple[str, ...] = (
    "rms_yaw_rate_0p5s",
    "step_regularity",
    "time_since_last_fix_s",
    "pos_cov_trace",
    "last_accepted_residual_m",
    "last_accepted_length",
    "last_accepted_spread_m",
    "last_fix_rejected",
    "speed_est",
    "remaining_budget",
    "slots_left",
    "length",
)

# Column indices dropped during feature-group ablations.
MOTION_FEATURE_INDICES: tuple[int, ...] = (0, 1, 8)
RADIO_FEATURE_INDICES: tuple[int, ...] = (2, 4, 5, 6, 7)


def feature_indices(feature_mode: str = "full") -> list[int]:
    """Return active column indices into ``FEATURE_NAMES`` for an ablation mode."""
    all_idx = list(range(len(FEATURE_NAMES)))
    if feature_mode == "full":
        return all_idx
    if feature_mode == "no_motion":
        drop = set(MOTION_FEATURE_INDICES)
        return [i for i in all_idx if i not in drop]
    if feature_mode == "no_radio":
        drop = set(RADIO_FEATURE_INDICES)
        return [i for i in all_idx if i not in drop]
    raise ValueError(f"Unknown feature_mode={feature_mode!r}; expected 'full', 'no_motion', or 'no_radio'")


@dataclass(frozen=True)
class PolicySnapshot:
    """Past-only state exposed to a scheduling policy at a slot decision."""

    slot_idx_in_block: int
    block_idx: int
    t_s: float
    rms_yaw_rate_0p5s: float
    step_regularity: float
    time_since_last_fix_s: float
    pos_cov_trace: float
    last_accepted_residual_m: float
    last_accepted_length: int
    last_accepted_spread_m: float
    last_fix_rejected: int
    speed_est: float
    remaining_budget: int
    slots_left: int


def snapshot_feature_vector(
    snap: PolicySnapshot,
    action: int,
    feature_mode: str = "full",
) -> np.ndarray:
    """Extract a 1-D float64 feature vector for ``(snap, action)``."""
    full = np.array(
        [
            float(snap.rms_yaw_rate_0p5s),
            float(snap.step_regularity),
            float(snap.time_since_last_fix_s),
            float(snap.pos_cov_trace),
            float(snap.last_accepted_residual_m),
            float(snap.last_accepted_length),
            float(snap.last_accepted_spread_m),
            float(snap.last_fix_rejected),
            float(snap.speed_est),
            float(snap.remaining_budget),
            float(snap.slots_left),
            float(action),
        ],
        dtype=np.float64,
    )
    if feature_mode == "full":
        return full
    return full[feature_indices(feature_mode)]


class BasePolicy:
    """Interface for slot-level burst-scheduling policies."""

    name: str = "base"
    actions: tuple[int, ...] = ACTIONS
    enforces_budget: bool = True

    def reset(self) -> None:
        """Reset per-walk internal state before starting a replay."""

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        """Return ``(chosen_action, forced_flag)`` given feasible actions."""
        raise NotImplementedError


class PeriodicPolicy(BasePolicy):
    """Fixed uniform periodic schedule within each 20-slot block."""

    def __init__(
        self,
        total: int,
        length: int,
        phase: int = 0,
        name: str | None = None,
    ) -> None:
        self.total = int(total)
        self.length = int(length)
        self.phase = int(phase)
        self._plan = periodic(self.total, self.length, self.phase)
        self.actions = (self.length,) if 0 not in self._plan else (0, self.length)
        self.enforces_budget = True
        self.name = name if name is not None else f"periodic_L{self.length}_p{self.phase}"

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        forced = len(allowed) == 1
        action = self._plan[snap.slot_idx_in_block]
        if action not in allowed:
            raise ValueError(
                f"{self.name} planned action={action} at block={snap.block_idx}, "
                f"slot={snap.slot_idx_in_block} not in allowed={allowed}"
            )
        return action, forced


class RandomBurstPolicy(BasePolicy):
    """Draws an exact-budget random burst placement independently per block."""

    def __init__(
        self,
        total: int,
        burst_length: int,
        seed: int,
        name: str | None = None,
    ) -> None:
        self.total = int(total)
        self.burst_length = int(burst_length)
        self.seed = int(seed)
        self.actions = (0, self.burst_length) if (self.total // self.burst_length) < SLOTS_PER_BLOCK else (self.burst_length,)
        self.enforces_budget = True
        self.name = name if name is not None else f"random_L{self.burst_length}_s{self.seed}"
        self._rng = np.random.default_rng(self.seed)
        self._plans: dict[int, list[int]] = {}

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._plans = {}

    def _plan_for_block(self, block_idx: int) -> list[int]:
        if block_idx not in self._plans:
            # Draw missing intermediate blocks deterministically if jumped.
            next_idx = len(self._plans)
            while next_idx <= block_idx:
                if next_idx not in self._plans:
                    self._plans[next_idx] = random_burst_plan(self.total, self.burst_length, self._rng)
                next_idx += 1
        return self._plans[block_idx]

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        forced = len(allowed) == 1
        action = self._plan_for_block(snap.block_idx)[snap.slot_idx_in_block]
        if action not in allowed:
            raise ValueError(
                f"{self.name} planned action={action} at block={snap.block_idx}, "
                f"slot={snap.slot_idx_in_block} not in allowed={allowed}"
            )
        return action, forced


class InertialOnlyPolicy(BasePolicy):
    """Never requests radio updates; bypasses equal-budget enforcement."""

    def __init__(self, name: str = "inertial_only") -> None:
        self.name = name
        self.actions = (0,)
        self.enforces_budget = False

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        return 0, False


class UnrestrictedRadioPolicy(BasePolicy):
    """Requests a fixed burst length at every slot; bypasses budget enforcement."""

    def __init__(self, length: int = 20, name: str | None = None) -> None:
        self.length = int(length)
        self.name = name if name is not None else f"unrestricted_L{self.length}"
        self.actions = (self.length,)
        self.enforces_budget = False

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        return self.length, False


class MotionTriggerPolicy(BasePolicy):
    """Buys a burst whenever past 0.5 s RMS yaw rate meets ``threshold``."""

    def __init__(
        self,
        threshold: float,
        burst_length: int = 5,
        actions: tuple[int, ...] = (0, 5),
        name: str | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.burst_length = int(burst_length)
        self.actions = tuple(int(a) for a in actions)
        self.enforces_budget = True
        self.name = name if name is not None else f"motion_trigger_L{self.burst_length}"

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        if len(allowed) == 1:
            return allowed[0], True
        if snap.rms_yaw_rate_0p5s >= self.threshold and self.burst_length in allowed:
            return self.burst_length, False
        if 0 in allowed:
            return 0, False
        return allowed[0], False


class CovarianceTriggerPolicy(BasePolicy):
    """Buys a burst whenever filter position covariance trace meets ``threshold``."""

    def __init__(
        self,
        threshold: float,
        burst_length: int = 5,
        actions: tuple[int, ...] = (0, 5),
        name: str | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.burst_length = int(burst_length)
        self.actions = tuple(int(a) for a in actions)
        self.enforces_budget = True
        self.name = name if name is not None else f"cov_trigger_L{self.burst_length}"

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        if len(allowed) == 1:
            return allowed[0], True
        if snap.pos_cov_trace >= self.threshold and self.burst_length in allowed:
            return self.burst_length, False
        if 0 in allowed:
            return 0, False
        return allowed[0], False


class LearnedSchedulerPolicy(BasePolicy):
    """Selects action maximizing ``pred_gain(snap, a) - lam * a``."""

    def __init__(
        self,
        model: object,
        lam: float = 0.0,
        actions: tuple[int, ...] = ACTIONS,
        feature_mode: str = "full",
        name: str = "learned",
    ) -> None:
        self.model = model
        self.lam = float(lam)
        self.actions = tuple(int(a) for a in actions)
        feature_indices(feature_mode)
        self.feature_mode = feature_mode
        self.enforces_budget = True
        self.name = name

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        if len(allowed) == 1:
            return allowed[0], True

        ordered = sorted(allowed)
        nonzero = [a for a in ordered if a > 0]
        scores: dict[int, float] = {}
        if 0 in ordered:
            # Skip gain is zero by definition, so utility is exactly 0.0.
            scores[0] = 0.0
        if nonzero:
            X = np.vstack([snapshot_feature_vector(snap, a, self.feature_mode) for a in nonzero])
            preds = self.model.predict(X)
            for a, g in zip(nonzero, preds):
                scores[a] = float(g) - self.lam * float(a)

        # Ordered ascending so strict improvement breaks ties toward lower cost.
        best_action = ordered[0]
        best_score = scores[best_action]
        for a in ordered[1:]:
            if scores[a] > best_score:
                best_action = a
                best_score = scores[a]
        return best_action, False


def _feasible_uniform_lengths(total: int) -> tuple[int, ...]:
    """Return burst lengths forming uniform integer-stride periodic plans for ``total``."""
    lengths: list[int] = []
    for length in ACTIONS[1:]:
        if total <= 0 or total % length != 0:
            continue
        count = total // length
        if 1 <= count <= SLOTS_PER_BLOCK and SLOTS_PER_BLOCK % count == 0:
            lengths.append(length)
    return tuple(lengths)


class LengthOnlyPolicy(BasePolicy):
    """Picks one feasible uniform periodic burst length per block at slot 0."""

    def __init__(
        self,
        model: object,
        total: int = 20,
        lam: float = 0.0,
        feature_mode: str = "full",
        name: str = "length_only",
    ) -> None:
        self.model = model
        self.total = int(total)
        self.lam = float(lam)
        feature_indices(feature_mode)
        self.feature_mode = feature_mode
        self._candidate_lengths = _feasible_uniform_lengths(self.total)
        if not self._candidate_lengths:
            raise ValueError(f"No uniform periodic plans exist for total={self.total}")
        self.actions = tuple(sorted({0, *self._candidate_lengths}))
        self.enforces_budget = True
        self.name = name
        self._plans: dict[int, list[int]] = {}

    def reset(self) -> None:
        self._plans = {}

    def _select_block_plan(self, snap: PolicySnapshot) -> list[int]:
        X = np.vstack(
            [snapshot_feature_vector(snap, length, self.feature_mode) for length in self._candidate_lengths]
        )
        preds = self.model.predict(X)
        # Scale per-burst gain by bursts per block so equal-budget plans compare fairly.
        best_length = self._candidate_lengths[0]
        best_score = float("-inf")
        for length, g in zip(self._candidate_lengths, preds):
            count = self.total // length
            score = count * (float(g) - self.lam * float(length))
            if score > best_score:
                best_score = score
                best_length = length
        return periodic(self.total, best_length, phase=0)

    def choose(
        self,
        snap: PolicySnapshot,
        allowed: tuple[int, ...],
        remaining: int,
        slots_left: int,
    ) -> tuple[int, bool]:
        forced = len(allowed) == 1
        if snap.slot_idx_in_block == 0 or snap.block_idx not in self._plans:
            self._plans[snap.block_idx] = self._select_block_plan(snap)
        action = self._plans[snap.block_idx][snap.slot_idx_in_block]
        if action not in allowed:
            # Guard in case a block is started mid-offset with a non-matching remaining budget.
            return allowed[0], forced
        return action, forced
