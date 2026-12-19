import unittest

import numpy as np
import pandas as pd

from check_data_scripts.trace_intervals import DATA, DATASETS, MODELS, bootstrap


class IntervalTests(unittest.TestCase):
    def test_cells_are_resampled_together_across_seeds(self):
        rows = []
        for seed in [42, 2021, 2024]:
            for cell in [1, 2]:
                row = dict(seed=seed, cell=cell, prefixes=100)
                # Opposite outcomes in two runs cancel only with shared cell weights.
                hits = 50 if seed == 2024 else 100 * int((seed == 42) == (cell == 1))
                for model in MODELS:
                    row[model + "_ape"] = 20
                    row[model + "_hits"] = hits
                rows.append(row)
        draws = bootstrap(pd.DataFrame(rows), "paired", draws=100)
        np.testing.assert_allclose(draws["FadeNet"][:, 1], .5)
        with self.assertRaises(ValueError):
            bootstrap(pd.DataFrame(rows + rows[:1]), "paired", draws=100)

    def test_bundled_results_are_equal_weighted_across_seeds(self):
        frame = pd.read_csv(DATA)
        self.assertEqual(set(frame.dataset), set(DATASETS))
        self.assertEqual(frame.prefixes.sum(), 56290)
        for dataset, group in frame.groupby("dataset"):
            observed = bootstrap(group.drop(columns="dataset"), dataset, draws=100)
            totals = group.groupby("seed").sum(numeric_only=True)
            for name in MODELS:
                means = totals[[name + "_ape", name + "_hits"]].div(totals.prefixes, axis=0).mean()
                np.testing.assert_allclose(observed[name][0], means)


if __name__ == "__main__":
    unittest.main()
