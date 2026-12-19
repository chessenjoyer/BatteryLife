import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from data_provider.data_loader import Dataset_original
from evaluate_trace import forecast, load_split, main, metrics, unpack
from models.TraceResults import write_test


class LoaderTests(unittest.TestCase):
    def test_unlabelled_cell_is_skipped(self):
        reader = Dataset_original.__new__(Dataset_original)
        with patch.object(reader, "read_cell_data_according_to_prefix", return_value=({}, None)):
            self.assertEqual(reader.read_samples_from_one_cell("no_label.pkl"), (None,) * 5)

    def test_short_cell_keeps_its_own_label(self):
        masks = np.tri(3)
        curves = np.arange(2 * 3 * 3 * 20).reshape(2, 3, 3, 20)
        data = SimpleNamespace(
            total_curve_attn_masks=[*masks[:2], *masks],
            total_charge_discharge_curves=[curves[0]] * 2 + [curves[1]] * 3,
            unique_labels=[123, 456],
            raw_labels=[123, 123, 456, 456, 456],
        )
        x, y, lengths = unpack(data)
        np.testing.assert_array_equal(x, curves)
        np.testing.assert_array_equal(np.repeat(y, lengths), [123, 123, 456, 456, 456])
        with patch.object(data, "unique_labels", [456, 123]):
            with self.assertRaisesRegex(ValueError, "Prefix labels"):
                unpack(data)
        data.total_curve_attn_masks[-1] = masks[1]
        with self.assertRaises(ValueError):
            unpack(data)

    def test_inclusive_threshold(self):
        mape, accuracy = metrics(np.array([85, 115, 116]), np.array([100, 100, 100]))
        self.assertAlmostEqual(mape, 0.46 / 3)
        self.assertAlmostEqual(accuracy, 2 / 3)

    def test_bad_loader_inputs_cannot_produce_a_score(self):
        data = SimpleNamespace(total_curve_attn_masks=[])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            unpack(data)
        data.total_curve_attn_masks = [[1]]
        data.unique_labels = data.raw_labels = [200]
        data.total_charge_discharge_curves = [np.full((1, 3, 20), np.inf)]
        with self.assertRaisesRegex(ValueError, "finite curves"):
            unpack(data)

    def test_each_rotating_split_uses_its_own_validation_labels(self):
        def forecast(split, part, seed, ensemble, checkpoints):
            y = {42: 100, 2021: 200, 2024: 300}[seed]
            return np.arange(100, 1000, 100)[None, :], np.array([y]), np.array([1])

        with patch("sys.argv", ["evaluate_trace.py", "--dataset", "CALB", "--ensemble"]), \
                patch("evaluate_trace.load_split"), \
                patch("evaluate_trace.forecast", side_effect=forecast), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            main()
        before, after = log.getvalue().split("Test: seed")
        for seed, model in [(42, "Trace-Kernel"), (2021, "Trace-Nearest"), (2024, "Voltage")]:
            self.assertIn(f"Validation weights {seed} Global {{'{model}': 1.0}}", before)
        blends = [line.split() for line in after.splitlines()
                  if line.startswith(("42 ", "2021 ", "2024 ")) and "Global" in line]
        self.assertEqual(len(blends), 3)
        self.assertTrue(all(row[-2:] == ["0.000000", "1.000000"] for row in blends))

    def test_reuse_queries_only_within_the_same_partition(self):
        labels = {"train": 300, "val": 200, "test": 400}
        calls = []

        def dataset(args, flag, **kwargs):
            calls.append(flag)
            return SimpleNamespace(
                train_files=["a"], val_files=["b"], test_files=["c"],
                eligible_files=[flag + ".pkl"],
                return_label_scaler=lambda: None, return_life_class_scaler=lambda: None,
                total_curve_attn_masks=[[1]],
                total_charge_discharge_curves=[np.zeros((1, 3, 20))],
                unique_labels=[labels[flag]], raw_labels=[labels[flag]],
            )

        with patch("evaluate_trace.Dataset_original", side_effect=dataset):
            ids = {}
            split = load_split(".", "MIX_large", 2021, cell_ids=ids)
            _, val_y, _ = forecast(split, "val", 2021, False)
            self.assertEqual(val_y.item(), labels["val"])
            self.assertEqual(ids, {"train": ("train.pkl",), "val": ("val.pkl",)})
            for seed in (42, 2021, 2024):
                _, test_y, _ = forecast(split, "test", seed, False)
                self.assertEqual(test_y.item(), labels["test"])
            self.assertEqual(ids["test"], ("test.pkl",))
        self.assertEqual(calls, ["train", "val", "test"])

    def test_fixed_split_weights_are_frozen_before_test(self):
        def run(test_life):
            events = []

            def forecast(split, part, seed, ensemble, checkpoints):
                events.append((part, seed))
                predictions = np.tile(np.arange(100, 1000, 100), (3, 1))
                life = 150 if part == "val" else test_life
                return predictions, np.full(3, life), np.array([1, 11, 31])

            with patch("sys.argv", ["evaluate_trace.py", "--dataset", "MIX_large", "--ensemble"]), \
                    patch("evaluate_trace.load_split") as load, \
                    patch("evaluate_trace.forecast", side_effect=forecast), \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                main()
            load.assert_called_once_with("./dataset", "MIX_large", 2021)
            self.assertEqual(events, [("val", 2021), ("test", 42), ("test", 2021), ("test", 2024)])
            return log.getvalue().split("Test: seed")

        before, after = run(220)
        changed_before, changed_after = run(600)
        self.assertIn("Validation weights 2021 Global", before)
        self.assertEqual(before, changed_before)
        self.assertNotEqual(after, changed_after)


class ResultTests(unittest.TestCase):
    def test_cell_totals_share_ids_between_rotating_seeds(self):
        ids = {42: ["c", "a"], 2021: ["b", "c"]}
        block = np.array([[115.], [140.], [60.]]), np.full(3, 100.), np.array([1, 2, 1])
        blocks = dict.fromkeys(ids, block)
        with tempfile.TemporaryDirectory() as out:
            write_test(out, "CALB", blocks, ["CPMLP"], ids)
            with (Path(out) / "test.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["cell"], r["seed"]) for r in rows],
                             [("1", "42"), ("2", "2021"), ("3", "42"), ("3", "2021")])
            self.assertEqual([int(r["prefixes"]) for r in rows], [1, 2, 2, 1])
            self.assertEqual([int(r["CPMLP_hits"]) for r in rows], [0, 1, 1, 0])
            np.testing.assert_allclose([float(r["CPMLP_ape"]) for r in rows], [.4, .55, .55, .4])
            with self.assertRaisesRegex(ValueError, "filename"):
                write_test(out, "CALB", blocks, ["CPMLP"], {**ids, 42: ["a", "a"]})

    def test_fixed_split_exports_selection_before_test(self):
        def load(root, dataset, seed, *, cell_ids):
            return cell_ids

        def predict(files, part, seed, ensemble, checkpoints):
            if part == "test":
                self.assertTrue((out / "validation.json").exists())
                files["test"] = ["private.pkl"]
            return np.full((1, 9), 200.), np.array([200.]), np.array([1])

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            args = ["evaluate_trace.py", "--dataset", "MIX_large", "--ensemble", "--output_dir", folder]
            with patch("sys.argv", args), patch("evaluate_trace.load_split", side_effect=load), \
                    patch("evaluate_trace.forecast", side_effect=predict), contextlib.redirect_stdout(io.StringIO()):
                main()
            runs = json.loads((out / "validation.json").read_text())["runs"]
            self.assertEqual(set(runs), {"42", "2021", "2024"})
            for run in runs.values():
                self.assertEqual(run["selection_seed"], 2021)
                self.assertEqual(run["weights"]["1-10"], {"Trace-Kernel": 1.0})
            text = (out / "test.csv").read_text()
            self.assertNotIn("private.pkl", text)
            self.assertEqual(text.count("Li-ion,1,"), 3)
            self.assertIn("SegmentedCPU_ape", text)
            with patch("sys.argv", args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
            self.assertEqual((out / "test.csv").read_text(), text)


if __name__ == "__main__":
    unittest.main()
