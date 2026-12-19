import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate_trace as runner
from models import TraceExpanded


class ExpandedTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())

    def run_split(self, dataset, mode):
        events = []
        recorded = {}
        weights = {}
        curves = np.zeros((1, 3, 3, 300))
        lengths = np.array([3])

        def load(root, name, seed, *, traces):
            def query(part):
                if part == "test":
                    events.append("test")
                y = np.array([250 if part == "val" else 350])
                trace = np.full((1, 3, 5), 500.) if traces else None
                return curves, y, lengths, trace

            return name, (curves, np.array([400]), lengths), query

        def fit(train, val, seed, name, choices=None, fade_only=False):
            events.append(seed)
            self.assertEqual(val[1].item(), 250)
            selected = choices or {"FadeNet": str(seed)}
            width = 1 if fade_only else 5
            values = np.full((3, width), 500.)
            values[:, -1] = 250.
            recorded[seed] = selected
            return selected, values, lambda x, n: values

        def report(seed, plan, names):
            weights[seed] = plan["Segmented"]
            self.assertEqual(names[-1], "FadeNet")

        with patch("sys.argv", ["evaluate_trace.py", "--dataset", dataset, mode]), \
                patch.object(runner, "load_split", side_effect=load), \
                patch.object(TraceExpanded, "fit", side_effect=fit), \
                patch.object(runner, "tree_predictions", return_value=np.full((1, 3, 4), 450.)), \
                patch.object(runner, "print_weights", side_effect=report), \
                contextlib.redirect_stdout(io.StringIO()):
            runner.main()
        self.assertEqual(set(events[:3]), set(runner.SEEDS))
        self.assertEqual(set(events[3:]), {"test"})
        return recorded, weights

    def test_fixed_split_reuses_seed_2021_choices_and_weights(self):
        selected, weights = self.run_split("MIX_large", "--expanded")
        self.assertEqual([x["FadeNet"] for x in selected.values()], ["2021"] * 3)
        self.assertEqual(list(weights), [2021])
        np.testing.assert_array_equal(weights[2021][:, -1], 1.)

    def test_rotating_splits_select_independently(self):
        selected, weights = self.run_split("NAion", "--expanded")
        for seed in runner.SEEDS:
            self.assertEqual(selected[seed]["FadeNet"], str(seed))
            self.assertEqual(weights[seed].shape, (3, 14))

    def test_standalone_fade_skips_the_blend(self):
        with patch.object(runner, "fit_blends", side_effect=AssertionError):
            _, weights = self.run_split("CALB", "--fade")
        self.assertFalse(weights)


if __name__ == "__main__":
    unittest.main()
