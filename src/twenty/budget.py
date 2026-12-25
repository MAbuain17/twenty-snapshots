"""Exact five-second snapshot allowance and feasible schedule generators."""

from __future__ import annotations

from functools import lru_cache
import numpy as np

ACTIONS: tuple[int, ...] = (0, 1, 5, 10, 20)
SLOTS_PER_BLOCK: int = 20
SLOT_US: int = 250_000
BLOCK_US: int = SLOTS_PER_BLOCK * SLOT_US


@lru_cache(None)
def reachable(slots: int, actions: tuple[int, ...] = ACTIONS) -> frozenset[int]:
    """Return all exact remaining budgets spendable in ``slots`` decisions."""
    if slots < 0:
        raise ValueError("Negative slot count")
    if slots == 0:
        return frozenset({0})
    return frozenset(a + b for a in actions for b in reachable(slots - 1, actions))


def feasible(remaining: int, slots: int, actions: tuple[int, ...] = ACTIONS) -> tuple[int, ...]:
    """Return actions that keep the remaining budget exactly spendable.

    ``slots`` includes the current decision slot. A skip costs zero.
    """
    if slots < 1 or remaining not in reachable(slots, actions):
        raise ValueError(f"Unreachable budget remaining={remaining} for slots={slots} with actions={actions}")
    tail = reachable(slots - 1, actions)
    return tuple(a for a in actions if remaining - a in tail)


def periodic(total: int, length: int, phase: int = 0) -> list[int]:
    """Build an exact periodic 20-slot schedule with integer slot stride."""
    if total <= 0 or length not in ACTIONS[1:] or total % length:
        raise ValueError(f"Incompatible allocation total={total}, length={length}")
    count = total // length
    if count > SLOTS_PER_BLOCK or SLOTS_PER_BLOCK % count:
        raise ValueError(f"Use an explicitly defined nonuniform schedule for total={total}, length={length}")
    stride = SLOTS_PER_BLOCK // count
    if not 0 <= phase < stride:
        raise ValueError(f"Invalid phase={phase} for stride={stride}")
    return [length if i % stride == phase else 0 for i in range(SLOTS_PER_BLOCK)]


def periodic_phases(total: int, length: int) -> list[int]:
    """Return every distinct integer phase offset for a periodic schedule."""
    count = total // length
    stride = SLOTS_PER_BLOCK // count
    return list(range(stride))


def random_burst_plan(total: int, burst_length: int, rng: np.random.Generator) -> list[int]:
    """Draw ``total // burst_length`` distinct slots uniformly without replacement."""
    if total <= 0 or burst_length not in ACTIONS[1:] or total % burst_length:
        raise ValueError(f"Incompatible random allocation total={total}, burst_length={burst_length}")
    count = total // burst_length
    if count > SLOTS_PER_BLOCK:
        raise ValueError(f"Burst count {count} exceeds {SLOTS_PER_BLOCK} slots")
    chosen = set(rng.choice(SLOTS_PER_BLOCK, size=count, replace=False).tolist())
    return [burst_length if i in chosen else 0 for i in range(SLOTS_PER_BLOCK)]
