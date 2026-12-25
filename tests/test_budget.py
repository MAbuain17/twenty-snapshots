"""Unit tests for twenty.budget exact-allowance and schedule helpers."""

from __future__ import annotations

import unittest
import numpy as np

from twenty.budget import (
    ACTIONS,
    BLOCK_US,
    SLOTS_PER_BLOCK,
    SLOT_US,
    feasible,
    periodic,
    periodic_phases,
    random_burst_plan,
    reachable,
)


class TestBudgetConstants(unittest.TestCase):
    def test_protocol_constants(self) -> None:
        self.assertEqual(ACTIONS, (0, 1, 5, 10, 20))
        self.assertEqual(SLOTS_PER_BLOCK, 20)
        self.assertEqual(SLOT_US, 250_000)
        self.assertEqual(BLOCK_US, 5_000_000)


class TestReachableAndFeasible(unittest.TestCase):
    def test_reachable_base_cases(self) -> None:
        self.assertEqual(reachable(0), frozenset({0}))
        self.assertEqual(reachable(1), frozenset(ACTIONS))
        expected_two = frozenset(a + b for a in ACTIONS for b in ACTIONS)
        self.assertEqual(reachable(2), expected_two)
        for b in (10, 20, 40):
            self.assertIn(b, reachable(SLOTS_PER_BLOCK))
            self.assertIn(b, reachable(SLOTS_PER_BLOCK, (0, 5)))

    def test_reachable_negative_slots_raises(self) -> None:
        with self.assertRaises(ValueError):
            reachable(-1)

    def test_feasible_matches_reachable_invariant(self) -> None:
        for actions in (ACTIONS, (0, 5)):
            for slots in range(1, 6):
                for rem in sorted(reachable(slots, actions)):
                    allowed = feasible(rem, slots, actions)
                    self.assertTrue(len(allowed) >= 1)
                    tail = reachable(slots - 1, actions)
                    expected = tuple(a for a in actions if rem - a in tail)
                    self.assertEqual(allowed, expected)

    def test_all_paths_finish_to_zero_for_standard_budgets(self) -> None:
        rng = np.random.default_rng(12345)
        for actions in (ACTIONS, (0, 5)):
            for budget in (10, 20, 40):
                for strategy in ("min", "max"):
                    rem = budget
                    spent = 0
                    for slots_left in range(SLOTS_PER_BLOCK, 0, -1):
                        allowed = feasible(rem, slots_left, actions)
                        choice = allowed[0] if strategy == "min" else allowed[-1]
                        rem -= choice
                        spent += choice
                    self.assertEqual(rem, 0)
                    self.assertEqual(spent, budget)

                for _ in range(25):
                    rem = budget
                    spent = 0
                    for slots_left in range(SLOTS_PER_BLOCK, 0, -1):
                        allowed = feasible(rem, slots_left, actions)
                        choice = int(rng.choice(allowed))
                        rem -= choice
                        spent += choice
                    self.assertEqual(rem, 0)
                    self.assertEqual(spent, budget)

    def test_restricted_trigger_forced_decisions(self) -> None:
        actions = (0, 5)
        self.assertEqual(feasible(15, 3, actions), (5,))
        self.assertEqual(feasible(20, 4, actions), (5,))
        self.assertEqual(feasible(5, 1, actions), (5,))
        self.assertEqual(feasible(0, 4, actions), (0,))
        self.assertEqual(feasible(0, 1, actions), (0,))
        self.assertEqual(feasible(10, 4, actions), (0, 5))
        self.assertEqual(feasible(5, 2, actions), (0, 5))

    def test_default_actions_forced_decisions(self) -> None:
        self.assertEqual(feasible(20, 1), (20,))
        self.assertEqual(feasible(10, 1), (10,))
        self.assertEqual(feasible(5, 1), (5,))
        self.assertEqual(feasible(1, 1), (1,))
        self.assertEqual(feasible(0, 1), (0,))
        self.assertEqual(feasible(0, 5), (0,))

    def test_impossible_feasible_requests_raise(self) -> None:
        cases = [
            (0, 0, ACTIONS),
            (10, -2, ACTIONS),
            (3, 1, ACTIONS),
            (21, 1, ACTIONS),
            (-1, 5, ACTIONS),
            (7, 20, (0, 5)),
            (105, 20, (0, 5)),
            (401, 20, ACTIONS),
            (10, 1, (0, 5)),
        ]
        for rem, slots, actions in cases:
            with self.subTest(remaining=rem, slots=slots, actions=actions):
                with self.assertRaises(ValueError):
                    feasible(rem, slots, actions)


class TestPeriodicSchedules(unittest.TestCase):
    def test_periodic_exact_sums_and_all_phases(self) -> None:
        valid_configs = [
            (10, 1, 2),
            (10, 5, 10),
            (10, 10, 20),
            (20, 1, 1),
            (20, 5, 5),
            (20, 10, 10),
            (20, 20, 20),
            (40, 10, 5),
            (40, 20, 10),
        ]
        for total, length, expected_stride in valid_configs:
            with self.subTest(total=total, length=length):
                phases = periodic_phases(total, length)
                self.assertEqual(phases, list(range(expected_stride)))
                seen: set[tuple[int, ...]] = set()
                for ph in phases:
                    plan = periodic(total, length, ph)
                    self.assertEqual(len(plan), SLOTS_PER_BLOCK)
                    self.assertEqual(sum(plan), total)
                    self.assertTrue(set(plan).issubset({0, length}))
                    active = [i for i, a in enumerate(plan) if a == length]
                    self.assertEqual(active[0], ph)
                    if len(active) > 1:
                        gaps = np.diff(active)
                        self.assertTrue(np.all(gaps == expected_stride))
                    seen.add(tuple(plan))
                self.assertEqual(len(seen), expected_stride)

    def test_periodic_invalid_cases_raise(self) -> None:
        invalid_cases = [
            (0, 5, 0),
            (-20, 5, 0),
            (20, 0, 0),
            (20, 3, 0),
            (20, 4, 0),
            (10, 20, 0),
            (15, 5, 0),   # 20 % 3 != 0
            (40, 5, 0),   # 20 % 8 != 0
            (40, 1, 0),   # count 40 > 20
            (20, 5, -1),
            (20, 5, 5),
            (20, 10, 10),
        ]
        for total, length, phase in invalid_cases:
            with self.subTest(total=total, length=length, phase=phase):
                with self.assertRaises(ValueError):
                    periodic(total, length, phase)


class TestRandomBurstPlan(unittest.TestCase):
    def test_deterministic_for_same_seed(self) -> None:
        rng_a = np.random.default_rng(20261224)
        rng_b = np.random.default_rng(20261224)
        for _ in range(10):
            plan_a = random_burst_plan(20, 5, rng_a)
            plan_b = random_burst_plan(20, 5, rng_b)
            self.assertEqual(plan_a, plan_b)

    def test_different_seeds_vary(self) -> None:
        plans_a = [tuple(random_burst_plan(20, 5, np.random.default_rng(100 + i))) for i in range(10)]
        plans_b = [tuple(random_burst_plan(20, 5, np.random.default_rng(200 + i))) for i in range(10)]
        self.assertNotEqual(plans_a, plans_b)

    def test_exact_sum_and_burst_count(self) -> None:
        rng = np.random.default_rng(7)
        for total, length in ((10, 1), (10, 5), (10, 10), (20, 1), (20, 5), (20, 10), (20, 20), (40, 5), (40, 10), (40, 20)):
            with self.subTest(total=total, length=length):
                plan = random_burst_plan(total, length, rng)
                self.assertEqual(len(plan), SLOTS_PER_BLOCK)
                self.assertEqual(sum(plan), total)
                self.assertTrue(set(plan).issubset({0, length}))
                self.assertEqual(sum(1 for a in plan if a == length), total // length)

    def test_invalid_random_plans_raise(self) -> None:
        rng = np.random.default_rng(0)
        invalid_cases = [
            (0, 5),
            (-10, 5),
            (20, 0),
            (20, 7),
            (10, 20),
            (40, 1),   # count 40 > 20
            (22, 5),
        ]
        for total, length in invalid_cases:
            with self.subTest(total=total, length=length):
                with self.assertRaises(ValueError):
                    random_burst_plan(total, length, rng)


if __name__ == "__main__":
    unittest.main()
