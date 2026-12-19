"""Compare a full three-seed run with the published v12 per-cell scores."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .trace_intervals import DATA, MODELS, results
else:
    from trace_intervals import DATA, MODELS, results


def verify_training(folder, plan):
    """Check all split fingerprints, validation choices and selected tensor hashes."""
    from safetensors.torch import load_file

    if not __package__:
        sys.path.insert(0, str(DATA.parents[1]))
    from models.TraceResults import weight_hash

    inputs = pd.read_csv(DATA.with_name("TraceInputs.csv")).set_index(["dataset", "seed", "part"])
    grid = pd.read_csv(DATA.with_name("TraceControls.csv"), float_precision="round_trip")
    test = json.loads((folder / "test_sha256.json").read_text(encoding="utf-8"))
    dataset = plan["dataset"]
    for seed, run in plan["runs"].items():
        split = 2021 if dataset == "MIX_large" else int(seed)
        for part in ("train", "val", "test"):
            digest = test[seed] if part == "test" else run[part + "_sha256"]
            if digest != inputs.loc[(dataset, split, part), "sha256"]:
                raise ValueError(f"{dataset} {seed} {part} differs from processed v12")
        for model in ("CPMLP", "CPTransformer"):
            if model not in run:
                continue
            record = run[model]
            rows = grid[(grid.dataset == dataset) & (grid.model == model) & (grid.seed == int(seed))]
            selected = rows[rows.rate == record["rate"]]
            if len(selected) != 1:
                raise ValueError(f"{model} {seed} rate differs from the reference")
            state = load_file(str(folder / f"{model}_{seed}" / "model.safetensors"))
            digest = weight_hash(state)
            if digest != record["weights_sha256"] or digest != selected.iloc[0].weights_sha256:
                raise ValueError(f"{model} {seed} differs from the reference weights. Check Torch and device.")
            if record["rate"] != min(record["trials"], key=lambda t: min(t["val_mape"]))["rate"]:
                raise ValueError(f"{model} {seed} did not select the best validation trial")
            for trial in record["trials"]:
                ref = rows[rows.rate == trial["rate"]].iloc[0]
                history = trial["val_mape"]
                if len(history) != ref.epochs_run or trial["epoch"] != ref.epoch:
                    raise ValueError(f"{model} {seed} validation epochs differ for rate {ref.rate}")
                np.testing.assert_allclose(min(history), ref.val_mape, rtol=0, atol=1e-10)
                np.testing.assert_allclose(history[trial["epoch"] - 1], ref.val_mape, rtol=0, atol=1e-10)


def verify(folder):
    plan = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
    observed = pd.read_csv(folder / "test.csv", float_precision="round_trip")
    reference = results(shared=plan.get("rates") == "shared")
    label = "Li-ion" if plan["dataset"] == "MIX_large" else plan["dataset"]
    expected = reference[reference.dataset == label]
    keys = ["dataset", "cell", "seed", "prefixes"]
    a = observed.set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    if not len(b) or not a.index.equals(b.index):
        raise ValueError("Check dataset, cell order, prefix counts and all three seeds")
    if "rates" in plan:
        models = [m for m in ("CPMLP", "CPTransformer") if m in plan["runs"]["2021"]]
    elif "FadeNet" in plan["models"]:
        models = ["FadeNet"] if len(plan["models"]) == 1 else ["FadeNet", "AdaptedCPMLP", "Expanded"]
    else:
        models = [m for m in MODELS if m + "_ape" in a]
    if not models:
        raise ValueError("No matching model in the published comparison")
    for model in models:
        np.testing.assert_array_equal(a[model + "_hits"], b[model + "_hits"])
        # The original Retrieval column was serialized as decimal float32.
        np.testing.assert_allclose(a[model + "_ape"], b[model + "_ape"], rtol=0, atol=1e-5,
                                   equal_nan=False)
    if "rates" in plan:
        verify_training(folder, plan)
    print(f"{label}: {len(a)} cell/seed pairs, {observed.prefixes.sum()} prefixes. "
          f"Matched {', '.join(models)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        verify(folder)
