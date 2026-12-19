import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import train_trace_robust as trainer
from check_data_scripts import replay_trace_robust as replay


class RobustRunTests(unittest.TestCase):
    def test_bundled_replay_and_shared_checkpoint_integrity(self):
        tables = replay.run()
        self.assertEqual(len(tables["selection"]), 60)
        self.assertEqual(len(tables["omissions"]), 780)
        summary = tables["summary"].set_index(["dataset", "model", "method"])
        self.assertAlmostEqual(summary.loc[("NAion", "CPTransformer", "joint6"), "test_MAPE"],
                               0.29260652)
        choices = replay.read(replay.ASSETS / "TraceRobustChoices.csv")
        totals = replay.read(replay.ASSETS / "TraceRobustTest.csv")
        totals.loc[(totals.dataset == "ZN-coin") & (totals.seed == 42), "CPMLP_joint4_ape"] += 1
        with self.assertRaisesRegex(ValueError, "Inconsistent ape"):
            replay.check_shared_scores(totals, choices)

    def test_freeze_before_test_and_verify_checkpoint_configuration(self):
        net = torch.nn.Linear(1, 1)
        data = np.zeros((6, 100)), np.arange(200, 206), np.full(6, 100)
        predictions = np.repeat(data[1], data[2])
        calls = []

        def split(root, dataset, seed, traces, cell_ids):
            def query(part):
                if part == "test":
                    self.assertEqual(len(calls), 36)
                    self.assertEqual(len(replay.read(out / "selection.csv")), 30)
                    with np.load(out / "validation.npz") as archive:
                        self.assertEqual(len(archive), 36)
                    cell_ids[part] = list(range(6))
                return (*data, None)
            return dataset, data, query

        def fit(cfg, train, val, on_epoch):
            calls.append((cfg.seed, cfg.model, cfg.learning_rate))
            for epoch in range(1, 11):
                stop = on_epoch(epoch, net, predictions + epoch)
                self.assertEqual(stop, epoch == 10)

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            args = SimpleNamespace(root_path=tmp, dataset="NAion", output_dir=out)
            with patch.multiple(trainer, load_split=split, check_inputs=lambda *a: None,
                                fit_reference=fit, load_model=lambda *a: net,
                                cp_predictions=lambda *a: predictions):
                trainer.run(args)
            self.assertEqual(len(set(calls)), 36)
            cells = pd.read_csv(out / "test.csv")[replay.TEST_KEYS]
            self.assertEqual(len(cells), 18)
            reference = cells.assign(Expanded_ape=20.0, Expanded_hits=40)
            with patch.object(replay, "results", return_value=reference.iloc[::-1]):
                local = replay.run(out, strict=False)
                self.assertEqual(len(local["summary"]), 11)
                with self.assertRaisesRegex(ValueError, "Test cell IDs"):
                    replay.paired_totals(cells, reference.iloc[1:], strict=False)
            choices = replay.read(out / "selection.csv").set_index(replay.CHOICE_KEYS).sort_index()
            (out / "TraceRobustVal.npz").write_bytes((out / "validation.npz").read_bytes())
            with patch.object(replay, "ASSETS", out):
                replay.verify_refit(out, choices)
                next(out.glob("*/args.json")).write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Configuration mismatch"):
                    replay.verify_refit(out, choices)
            with self.assertRaises(FileExistsError):
                trainer.run(args)


if __name__ == "__main__":
    unittest.main()
