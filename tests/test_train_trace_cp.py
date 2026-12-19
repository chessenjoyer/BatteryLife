import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import train_trace_cp as cp


class ControlTests(unittest.TestCase):
    def test_architectures_match_author_settings(self):
        domains = {"Li-ion": "MIX_large", "Zn-ion": "ZN-coin", "Na-ion": "NAion", "CALB": "CALB"}
        path = cp.REFERENCE.with_name("Selected_hyperparameters.md")
        seen = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            row = [v.strip() for v in line.strip("|").split("|")]
            if row[0] not in cp.MODELS:
                continue
            model, domain, seed, batch, width, ff, intra, inter, dropout, _ = row
            dataset, seed = domains[domain], int(seed)
            cfg = cp.config(dataset, seed, model)
            seen.add((dataset, model, seed))
            with self.subTest(dataset=dataset, model=model, seed=seed):
                self.assertEqual(cfg.batch_size, 2 * int(batch))
                self.assertEqual((cfg.d_model, cfg.d_ff, cfg.e_layers, cfg.d_layers, cfg.dropout),
                                 (int(width), int(ff), int(intra), int(inter), float(dropout)))
                split = dataset if seed == 2021 or domain == "Li-ion" else f"{dataset}{seed}"
                self.assertEqual((cfg.dataset, cfg.seed, cfg.model), (split, seed, model))
        self.assertEqual(len(seen), 24)

    def test_local_and_shared_validation_rates(self):
        table = pd.read_csv(cp.REFERENCE)
        for dataset, local, shared in [
            ("ZN-coin", [5e-3, 5e-5, 5e-3], 5e-3),
            ("NAion", [5e-5, 5e-4, 5e-5], 5e-5),
        ]:
            rates = [cp.published_rate(table, dataset, "CPTransformer", s) for s in cp.SEEDS]
            self.assertEqual(rates, local)
            self.assertEqual(cp.published_rate(table, dataset, "CPTransformer", 2021, True), shared)
        self.assertEqual(cp.published_rate(table, "MIX_large", "CPMLP", 42), 5e-5)
        incomplete = table[table.rate != 5e-3]
        with self.assertRaisesRegex(ValueError, "Incomplete validation grid"):
            cp.published_rate(incomplete, "MIX_large", "CPMLP", 2024)

    def test_li_search_freezes_all_checkpoints_before_test(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        args = SimpleNamespace(dataset="MIX_large", root_path=".", output_dir=out,
                               model="CPMLP", seed=None, rates="search")
        calls = []

        class Constant(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.z = torch.nn.Parameter(torch.zeros(1))

            def forward(self, curves, mask):
                return self.z.expand(len(curves))

        def split(root, dataset, seed, *, traces, cell_ids):
            self.assertEqual(seed, 2021)
            train = np.zeros((2, 2, 3, 1), dtype=np.float32), np.array([120., 320.]), np.array([1, 2])

            def query(part):
                if part == "test":
                    runs = json.loads((out / "validation.json").read_text())["runs"]
                    self.assertEqual(set(runs), {"42", "2021", "2024"})
                    for run in runs.values():
                        self.assertEqual(run["CPMLP"]["rate"], 1e-3)
                    cell_ids["test"] = ["a.pkl"]
                label = 320. if part == "test" else 240.
                return train[0][:1], np.array([label]), np.array([2]), None

            return dataset, train, query

        def fit(cfg, train, val):
            self.assertEqual(val[1].item(), 240.)
            calls.append((cfg.seed, cfg.learning_rate))
            net = Constant(cfg)
            best = cfg.learning_rate == 1e-3
            net.z.detach().fill_(1 if best else -1)
            return net, [0.1, 0.9] if best else [0.2, 0.3], 1

        with patch.object(cp, "load_split", side_effect=split), \
                patch.object(cp, "fit_reference", side_effect=fit), \
                patch("models.CPMLP.Model", Constant), patch("torch.cuda.is_available", return_value=False), \
                patch("torch.set_num_threads"), patch("torch.backends.cudnn"), \
                contextlib.redirect_stdout(io.StringIO()):
            cp.run(args)
        grid = [(2021, lr) for lr in (5e-5, 5e-4, 1e-3, 5e-3)]
        self.assertEqual(calls, grid + [(42, 1e-3), (2024, 1e-3)])
        scores = pd.read_csv(out / "test.csv")
        self.assertEqual(scores.seed.tolist(), list(cp.SEEDS))
        self.assertEqual(scores.CPMLP_hits.tolist(), [2, 2, 2])


if __name__ == "__main__":
    unittest.main()
