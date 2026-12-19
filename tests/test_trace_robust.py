import json
import unittest

import numpy as np

from models.TraceRobust import POLICIES, RATES, choose, complete, select, stopping_epoch


def example():
    curves = {rate: np.full((10, 3), 10.0) for rate in reversed(RATES)}
    for matrix in curves.values():
        matrix[0] = 8
    return curves


class TraceRobustTests(unittest.TestCase):
    def test_patience_starts_at_six_and_resets_on_ties(self):
        losses = [1] + [2] * 8
        self.assertEqual(stopping_epoch(losses), 0)
        self.assertEqual(stopping_epoch(losses + [2]), 10)
        self.assertEqual(stopping_epoch(losses + [1] + [2] * 5), 15)
        self.assertEqual(stopping_epoch([1] * 100), 100)

    def test_policy_pools_and_regret(self):
        curves = example()
        curves[5e-5][0] = [0, 6, 6]
        curves[5e-5][1] = 4.25
        curves[5e-4][0] = 4.375
        curves[1e-4][0] = 2
        choices = choose(curves)
        # Dropping the first cell raises the mean winner's error from 4 to 6.
        # rate4 cannot use the second epoch of the first rate as a competitor.
        expected = {
            "original4": (5e-5, 1, 4, 1.75, 40),
            "rate4": (5e-4, 1, 4.375, 1.375, 4),
            "joint4": (5e-5, 2, 4.25, 1.25, 40),
            "mean6": (1e-4, 1, 2, 0, 60),
            "joint6": (1e-4, 1, 2, 0, 60),
        }
        self.assertEqual(tuple(choices), POLICIES)
        for method, (rate, epoch, mean, regret, count) in expected.items():
            self.assertEqual(choices[method], dict(rate=rate, epoch=epoch, stop=10,
                                                   validation_MAPE=mean, worst_regret=regret,
                                                   candidates=count))

    def test_ties_prefer_lower_mean_then_lower_rate_then_later_epoch(self):
        curves = example()
        curves[5e-5][0] = 4.5
        curves[5e-4][:2] = [0, 6, 6]
        curves[1e-3][:3] = [0, 6, 6]
        for choice in choose(curves).values():
            self.assertEqual(choice["worst_regret"], 1.5)
            self.assertEqual((choice["rate"], choice["epoch"]), (5e-4, 2))

    def test_outer_omission_replays_stopping_before_scoring_held_out_cell(self):
        curves = example()
        x = curves[5e-5] = np.full((16, 3), 10.0)
        x[0] = 1
        x[5] = [10, 0.5, 0.5]
        x[10] = [1.25, 0.25, 0.25]
        self.assertFalse(complete(x[:10]))
        self.assertFalse(complete(x[:15]))
        self.assertTrue(complete(x))
        full, rows = select(curves)
        json.dumps((full, rows), allow_nan=False)
        self.assertEqual(len(rows), 3 * len(POLICIES))
        for method, choice in full.items():
            self.assertEqual((choice["epoch"], choice["stop"]), (1, 10))
            self.assertIn(dict(method=method, omitted=1, rate=5e-5, epoch=11, stop=16,
                               rate_change=0, pair_change=1, omitted_MAPE=1.25), rows)
        retained = choose(curves, [1, 2])
        for matrix in curves.values():
            matrix[:, 0] = np.nan
        self.assertEqual(choose(curves, [1, 2]), retained)
        with self.assertRaises(ValueError):
            choose(curves)

    def test_change_in_rate_alone_counts_as_change_in_pair(self):
        curves = example()
        curves[5e-5][0] = 1
        curves[5e-4][0] = [4, 0, 0]
        _, rows = select(curves)
        row = next(r for r in rows if r["method"] == "original4" and r["omitted"] == 1)
        self.assertEqual((row["rate_change"], row["pair_change"]), (1, 1))
        self.assertEqual((row["rate"], row["epoch"], row["omitted_MAPE"]), (5e-4, 1, 4))

    def test_reject_invalid_or_incomplete_curves(self):
        curves = example()
        with self.assertRaises(ValueError):
            choose({})
        for keep in ([1], [1, 1], [-1, 0], [1, 3], [0, 1.5]):
            with self.subTest(keep=keep), self.assertRaises(ValueError):
                choose(curves, keep)
        for bad in (np.ones(10), np.ones((10, 4)), np.ones((10, 3)),
                    np.full((10, 3), np.inf), np.full((10, 3), -1), curves[5e-5] + 1j):
            with self.assertRaises(ValueError):
                choose({**curves, 5e-5: bad})
        with self.assertRaises(ValueError):
            select({rate: x[:, :2] for rate, x in curves.items()})


if __name__ == "__main__":
    unittest.main()
