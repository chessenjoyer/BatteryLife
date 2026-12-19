import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from check_data_scripts.trace_intervals import (
    DATA, DATASETS, MODELS, bootstrap, li_sensitivity, results, robust_tables,
)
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


class RobustTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        keys = ["dataset", "cell", "seed", "prefixes"]
        totals = pd.read_csv(DATA.with_name("TraceRobustTest.csv"), float_precision="round_trip")
        expanded = results()[keys + ["Expanded_ape", "Expanded_hits"]]
        cls.totals = totals.merge(expanded, on=keys, how="left", validate="one_to_one")
        cls.choices = pd.read_csv(DATA.with_name("TraceRobustChoices.csv"), float_precision="round_trip")

    def test_paired_results_for_every_policy(self):
        summary, by_seed, effects = robust_tables(self.totals.sample(frac=1, random_state=42),
                                                 self.choices.sample(frac=1, random_state=42))
        self.assertEqual((len(summary), len(by_seed), len(effects)), (22, 66, 36))
        for dataset, cells, draws in [("ZN-coin", 49, 10000), ("NAion", 10, 9972)]:
            rows = summary[summary.dataset == dataset]
            self.assertTrue(rows.cells.eq(cells).all())
            self.assertTrue(rows.valid_draws.eq(draws).all())
        key = ("NAion", "CPTransformer", "joint4")
        score = summary.set_index(["dataset", "model", "method"]).loc[key]
        np.testing.assert_allclose(score[["validation_MAPE", "test_MAPE", "acc15"]],
                                   [.163679398293041, .32197602326738767, .184], rtol=0, atol=1e-12)
        run = by_seed.set_index(["dataset", "model", "method", "seed"]).loc[(*key, 2024)]
        np.testing.assert_allclose(run[["rate", "epoch", "prefixes", "test_MAPE", "acc15"]],
                                   [5e-5, 10, 500, .2332552476742477, .352], rtol=0, atol=1e-12)
        paired = effects.set_index(["dataset", "first", "second"])
        np.testing.assert_allclose(paired.loc["NAion", "Expanded", "CPTransformer_joint4"], [
            -.11536213297892145, -.15950657126139825, -.06358275025834871,
            25.8, 1.25, 57.941388888888895, 35.829417298914215, 140.2173913043478,
        ], rtol=0, atol=1e-10)
        np.testing.assert_allclose(paired.loc["ZN-coin", "CPTransformer_original4", "CPTransformer_joint4"], [
            -.01909888190883824, -.10425925600708028, .059578615007781555,
            .9298245614035083, -6.066960784313721, 8.509096109839806, 3.538757962232189, 3.9218588130827277,
        ], rtol=0, atol=1e-10)

    def test_single_dataset_requires_paired_seeds_and_valid_scores(self):
        rows = self.totals.query("dataset == 'NAion'")
        choices = self.choices.query("dataset == 'NAion'")
        self.assertEqual(len(robust_tables(rows, choices)[0]), 11)
        for invalid in [choices.iloc[1:], pd.concat([choices, choices.iloc[:1]]),
                        choices.assign(validation_MAPE=np.nan), choices.assign(epoch=0)]:
            with self.assertRaises(ValueError):
                robust_tables(rows, invalid)
        for invalid in [rows[rows.seed != 42], pd.concat([rows, rows.iloc[:1]]),
                        rows.drop(columns="Expanded_hits"), rows.assign(CPMLP_joint4_hits=101),
                        rows.assign(CPTransformer_mean6_ape=-1)]:
            with self.assertRaises(ValueError):
                robust_tables(invalid, choices)


if __name__ == "__main__":
    unittest.main()
