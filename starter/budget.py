"""Exact five-second allowance. See the brief for acquisition timing."""
from functools import lru_cache

ACTIONS = (0, 1, 5, 10, 20)


@lru_cache(None)
def reachable(slots, actions=ACTIONS):
    if slots < 0:
        raise ValueError("Negative slot count")
    if slots == 0:
        return frozenset({0})
    return frozenset(a + b for a in actions for b in reachable(slots - 1, actions))


def feasible(remaining, slots, actions=ACTIONS):
    """slots includes the current decision. A skip costs zero."""
    if slots < 1 or remaining not in reachable(slots, actions):
        raise ValueError("Unreachable budget")
    tail = reachable(slots - 1, actions)
    return tuple(a for a in actions if remaining - a in tail)


def periodic(total, length, phase=0):
    """Exact periodic schedules for integer slot spacings."""
    if total <= 0 or length not in ACTIONS[1:] or total % length:
        raise ValueError("Incompatible allocation")
    count = total // length
    if count > 20 or 20 % count:
        raise ValueError("Use an explicitly defined nonuniform schedule")
    stride = 20 // count
    if not 0 <= phase < stride:
        raise ValueError("Invalid phase")
    return [length if i % stride == phase else 0 for i in range(20)]
