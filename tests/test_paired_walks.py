import unittest
import numpy as np

from twenty.evaluate import paired_block_bootstrap


class PairedWalkTests(unittest.TestCase):
    def setUp(self):
        self.base = {"T1": [np.array([4., 4., np.nan, 4.])]}
        self.valid = {"T1": np.array([True, True, False, True])}

    def test_missing_walk_is_not_silently_dropped(self):
        candidate = dict(self.base, T2=self.base["T1"])
        with self.assertRaisesRegex(ValueError, "identical walks"):
            paired_block_bootstrap(self.base, candidate, self.valid, n_draws=2)

    def test_incomplete_phase_cannot_improve_p95(self):
        for bad in ([], [[1., 2.]], [[1., 1., 1., np.nan]]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "T1"):
                paired_block_bootstrap(self.base, {"T1": bad}, self.valid, n_draws=2)

    def test_distinct_phase_counts_share_one_valid_grid(self):
        candidate = {"T1": [np.ones(4), np.full(4, 3.)]}
        result = paired_block_bootstrap(self.base, candidate, self.valid,
                                        block_s=.2, dt_s=.1, n_draws=10)
        np.testing.assert_allclose(result["draws_pct"], 50.)
