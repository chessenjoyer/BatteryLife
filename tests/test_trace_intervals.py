import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from check_data_scripts.trace_intervals import DATA, DATASETS, MODELS, bootstrap, li_sensitivity, results
from check_data_scripts.verify_trace import verify


class IntervalTests(unittest.TestCase):
    def test_shared_rate_replaces_only_the_two_affected_runs(self):
        baseline = results()
        shared = results(shared=True)
        changed = baseline.dataset.isin(["NAion", "ZN-coin"]) & (baseline.seed == 2021)
        pd.testing.assert_frame_equal(baseline[~changed], shared[~changed])
        cols = ["CPTransformer_ape", "CPTransformer_hits"]
        pd.testing.assert_frame_equal(baseline.drop(columns=cols), shared.drop(columns=cols))
        for label, expected in [("ZN-coin", [.43294173, .27105263]), ("NAion", [.28153397, .26])]:
            rows = shared[shared.dataset == label].drop(columns="dataset")
            np.testing.assert_allclose(bootstrap(rows, label, 100)["CPTransformer"][0], expected)

    def test_verifier_matches_anonymous_cells_and_rejects_changed_scores(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            plan = dict(dataset="NAion", models=["FadeNet"])
            (folder / "validation.json").write_text(json.dumps(plan))
            table = results().query("dataset == 'NAion'").sample(frac=1, random_state=42)
            table.to_csv(folder / "test.csv", index=False)
            verify(folder)
            table.loc[table.index[0], "FadeNet_hits"] += 1
            table.to_csv(folder / "test.csv", index=False)
            with self.assertRaises(AssertionError):
                verify(folder)
            table.iloc[1:].to_csv(folder / "test.csv", index=False)
            with self.assertRaises(ValueError):
                verify(folder)

    def test_li_sensitivity_removes_the_same_cells_from_every_seed(self):
        frame = pd.read_csv(DATA, float_precision="round_trip")
        li = frame[frame.dataset == "Li-ion"].drop(columns="dataset")
        kept = li_sensitivity(li.sample(frac=1, random_state=42))
        self.assertEqual(len(kept), 134 * 3)
        self.assertEqual(kept.prefixes.sum(), 40200)
        self.assertTrue(kept.groupby("cell").seed.nunique().eq(3).all())
        self.assertNotIn(101, kept.cell.values)  # MICH_EXP
        self.assertIn(102, kept.cell.values)     # MICH
        scores = bootstrap(kept, "Li-ion", draws=100)
        np.testing.assert_allclose(scores["Expanded"][0], [.14864084101005, .6718407960199])
        with self.assertRaises(ValueError):
            li_sensitivity(li.iloc[1:])
        with self.assertRaises(ValueError):
            li_sensitivity(li.assign(cell=li.cell + 1))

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
