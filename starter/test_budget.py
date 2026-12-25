import unittest
from budget import feasible, periodic, reachable


class BudgetTests(unittest.TestCase):
    def test_periodic(self):
        for length in (1, 5, 10, 20):
            for phase in range(length):
                plan = periodic(20, length, phase)
                self.assertEqual(sum(plan), 20)
                self.assertEqual(len(plan), 20)
                self.assertEqual(plan[phase], length)

    def test_all_paths_can_finish(self):
        for slots in range(1, 21):
            for remaining in reachable(slots):
                choices = feasible(remaining, slots)
                self.assertTrue(choices)
                for action in choices:
                    self.assertIn(remaining - action, reachable(slots - 1))

    def test_restricted_trigger(self):
        self.assertEqual(feasible(20, 4, (0, 5)), (5,))
        self.assertEqual(feasible(0, 1), (0,))
        self.assertEqual(feasible(20, 1), (20,))

    def test_impossible(self):
        with self.assertRaises(ValueError):
            feasible(7, 1)
        with self.assertRaises(ValueError):
            periodic(40, 1)
