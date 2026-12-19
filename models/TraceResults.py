"""Export validation settings and per-cell totals for paired comparisons."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.TraceBlend import apply_blends


def weight_hash(state):
    """Hash tensor contents independently of the checkpoint container."""
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def named_weights(plan, names):
    rows = (plan["Global"], *plan["Segmented"])
    return {
        label: {name: float(w) for name, w in zip(names, row) if w}
        for label, row in zip(("Global", "1-10", "11-30", "31-100"), rows)
    }


def write_validation(output_dir, dataset, seeds, names, choices, plans):
    """Record the validation choices before the first test query."""
    fixed = dataset == "MIX_large" and len(seeds) > 1
    runs = {}
    for seed in seeds:
        selected = 2021 if fixed else seed
        runs[seed] = dict(selection_seed=selected, choices=choices.get(selected, {}),
                          weights=named_weights(plans[selected], names) if plans else {})
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(dataset=dataset, models=names, runs=runs)
    (out / "validation.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def test_totals(dataset, blocks, names, cell_ids, plans=None):
    """Number eligible test filenames from one, in sorted order across selected seeds."""
    files = sorted({file for s in blocks for file in cell_ids[s]})
    index = {file: i for i, file in enumerate(files, 1)}
    label = "Li-ion" if dataset == "MIX_large" else dataset
    tables = []
    for seed, (pred, truth, k) in blocks.items():
        ids = cell_ids[seed]
        starts = np.flatnonzero(k == 1)
        if not len(starts) or starts[0] != 0 or len(starts) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Expected one unique test filename per cell for seed {seed}")
        if pred.shape != (len(k), len(names)) or truth.shape != k.shape:
            raise ValueError("Prediction, label and prefix counts must match")
        if not np.isfinite(pred).all() or not np.isfinite(truth).all() or np.any(truth <= 0):
            raise ValueError("Expected finite predictions and positive finite lifetimes")
        n = np.diff(np.append(starts, len(k)))
        if not np.array_equal(k, np.arange(1, len(k) + 1) - np.repeat(starts, n)):
            raise ValueError("Expected consecutive prefixes for each cell")
        table = pd.DataFrame(dict(dataset=label, cell=[index[file] for file in ids], seed=seed, prefixes=n))
        outputs = dict(zip(names, pred.T))
        if plans:
            outputs.update(apply_blends(pred, k, plans[seed]))
        for method, values in outputs.items():
            if method == "Segmented" and "FadeNet" in names:
                method = "Expanded"
            elif method == "Segmented" and not {"CPMLP", "CPTransformer"}.intersection(names):
                method = "SegmentedCPU"
            elif method == "CPMLP-adapted":
                method = "AdaptedCPMLP"
            error = np.abs(values - truth) / truth
            table[method + "_ape"] = np.add.reduceat(error, starts)
            table[method + "_hits"] = np.add.reduceat(error <= .15, starts, dtype=np.int64)
        tables.append(table)
    return pd.concat(tables).sort_values(["cell", "seed"])


def write_test(output_dir, dataset, blocks, names, cell_ids, plans=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    totals = test_totals(dataset, blocks, names, cell_ids, plans)
    totals.to_csv(out / "test.csv", index=False, float_format="%.16g", lineterminator="\n")
