"""Recompute the five Zn-ion and Na-ion selection policies before opening test totals."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_data_scripts.trace_intervals import DATA, SEEDS, results, robust_tables
from models.TraceRobust import RATES, select


ASSETS = DATA.parent
CELLS = {"ZN-coin": 20, "NAion": 6}
MODELS = ("CPMLP", "CPTransformer")
CHOICE_KEYS = ["dataset", "seed", "model", "method"]
TEST_KEYS = ["dataset", "cell", "seed", "prefixes"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def replay(archive):
    """Use only the epoch-by-cell MAPE arrays, one training split at a time."""
    choices, omissions, used = [], [], set()
    for dataset, cells in CELLS.items():
        if not any(k.startswith(dataset + "_") for k in archive):
            continue
        for seed in SEEDS:
            for model in MODELS:
                curves = {}
                for rate in RATES:
                    key = f"{dataset}_{seed}_{model}_{rate:g}"
                    if key not in archive:
                        raise ValueError(f"Missing validation trace: {key}")
                    data = archive[key]
                    if data.ndim != 2 or data.shape[1] != cells:
                        raise ValueError(f"Expected {cells} validation cells for {key}")
                    curves[rate] = data
                    used.add(key)
                selected, folds = select(curves)
                group = dict(dataset=dataset, seed=seed, model=model)
                for method, row in selected.items():
                    choices.append(dict(**group, method=method, **row))
                omissions.extend(dict(**group, **row) for row in folds)
    if not used or set(archive) != used:
        raise ValueError("Expected complete Zn-ion or Na-ion validation traces")
    return pd.DataFrame(choices), pd.DataFrame(omissions)


def verify_refit(folder, choices, *, strict=True):
    """Verify frozen model files. Strict mode also checks the published validation arrays."""
    from safetensors.torch import load_file
    from models.TraceCPFit import config
    from models.TraceResults import weight_hash

    frozen = read(folder / "selection.csv").set_index(CHOICE_KEYS).sort_index()
    pd.testing.assert_frame_equal(frozen, choices, rtol=0, atol=1e-12)
    if strict:
        with np.load(folder / "validation.npz") as fresh, np.load(ASSETS / "TraceRobustVal.npz") as ref:
            for key in fresh:
                np.testing.assert_array_equal(fresh[key], ref[key], err_msg=key)
    keys = ["dataset", "seed", "model", "rate", "epoch"]
    for row in frozen.reset_index().drop_duplicates(keys).itertuples():
        name = f"{row.dataset}_{row.seed}_{row.model}_{row.rate:g}_{row.epoch}"
        args = json.loads((folder / name / "args.json").read_text(encoding="utf-8"))
        if args != vars(config(row.dataset, row.seed, row.model, row.rate)):
            raise ValueError(f"Configuration mismatch for {name}")
        state = load_file(str(folder / name / "model.safetensors"))
        if weight_hash(state) != row.weights_sha256:
            raise ValueError(f"Weight mismatch for {name}")


def check_shared_scores(totals, choices):
    """Policies that use the same checkpoint must also have the same test scores."""
    for (dataset, seed, model, rate, epoch), group in choices.groupby(
            ["dataset", "seed", "model", "rate", "epoch"]):
        if len(group) < 2:
            continue
        rows = totals[(totals.dataset == dataset) & (totals.seed == seed)]
        if group.weights_sha256.nunique(dropna=False) != 1:
            raise ValueError(f"Inconsistent weights for {dataset} {seed} {model} {rate} {epoch}")
        for field in ("hits", "ape"):
            columns = [f"{model}_{method}_{field}" for method in group.method]
            if not rows[columns].eq(rows[columns[0]], axis=0).all().all():
                raise ValueError(f"Inconsistent {field} for {dataset} {seed} {model} {rate} {epoch}")


def paired_totals(totals, reference, *, strict=True):
    """Recover the unchanged Expanded scores by cell identity, never by row position."""
    current = totals.set_index(TEST_KEYS, verify_integrity=True).sort_index()
    ref = reference.set_index(TEST_KEYS, verify_integrity=True).sort_index()
    if not current.index.equals(ref.index):
        raise ValueError("Test cell IDs, seeds or prefix counts differ from the PR")
    if strict:
        for model in MODELS:
            np.testing.assert_array_equal(current[model + "_original4_hits"], ref[model + "_hits"])
            np.testing.assert_allclose(current[model + "_original4_ape"], ref[model + "_ape"],
                                       rtol=0, atol=1e-10)
    return current.join(ref[["Expanded_ape", "Expanded_hits"]]).reset_index()


def run(refit=None, *, strict=True):
    if not strict and refit is None:
        raise ValueError("Local scoring requires a training directory")
    validation = refit / "validation.npz" if refit else ASSETS / "TraceRobustVal.npz"
    with np.load(validation) as archive:
        selection, folds = replay(archive)
    domains = set(selection.dataset)
    expected = read(ASSETS / "TraceRobustChoices.csv" if strict else refit / "selection.csv")
    if not refit and domains != set(CELLS):
        raise ValueError("The bundled replay must cover both datasets")
    choices = expected[expected.dataset.isin(domains)].set_index(CHOICE_KEYS).sort_index()
    pd.testing.assert_frame_equal(selection.set_index(CHOICE_KEYS).sort_index(),
                                  choices.drop(columns="weights_sha256"), rtol=0, atol=1e-12)
    if refit:
        verify_refit(refit, choices, strict=strict)

    if strict:
        saved = read(ASSETS / "TraceRobustTest.csv")
        totals = saved[saved.dataset.isin(domains)]
    if refit:
        fresh = read(refit / "test.csv")
        if strict:
            pd.testing.assert_frame_equal(fresh.set_index(TEST_KEYS).sort_index(),
                                          totals.set_index(TEST_KEYS).sort_index(), rtol=0, atol=1e-10)
        totals = fresh
    check_shared_scores(totals, choices.reset_index())
    original = results()
    paired = paired_totals(totals, original[original.dataset.isin(domains)], strict=strict)
    summary, splits, effects = robust_tables(paired, selection)
    stability = folds.groupby(["dataset", "method"], sort=False).agg(
        n=("rate", "size"), changed_rate=("rate_change", "sum"),
        changed_pair=("pair_change", "sum"), held_cell_MAPE=("omitted_MAPE", "mean")).reset_index()
    return dict(summary=summary, per_seed=splits, effects=effects, stability=stability,
                omissions=folds, selection=selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refit", type=Path, help="Verify a fresh run against the published results")
    mode.add_argument("--local", type=Path, help="Compare local CP fits with fixed Expanded on other hardware")
    parser.add_argument("--output_dir", type=Path, help="Write the six report tables to a new directory")
    args = parser.parse_args()
    tables = run(args.refit or args.local, strict=args.local is None)
    if args.local:
        print("Local CP fits vs published Expanded. Exact agreement with published CP fits was not checked.")
    print(tables["summary"].round(6).to_string(index=False))
    print(tables["stability"].round(6).to_string(index=False))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, table in tables.items():
            table.to_csv(args.output_dir / (name + ".csv"), index=False)
