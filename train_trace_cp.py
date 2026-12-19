"""Train the raw CPMLP and CPTransformer controls for the processed v12 comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from evaluate_trace import DATASETS, SEEDS, load_split, summarize
from models.TraceCP import cp_predictions, load_model
from models.TraceCPFit import config, fit_reference
from models.TraceResults import weight_hash, write_test


MODELS = ("CPMLP", "CPTransformer")
RATES = (5e-5, 5e-4, 1e-3, 5e-3)
REFERENCE = Path(__file__).parent / "assets" / "TraceControls.csv"


def published_rate(table, dataset, model, seed, shared=False):
    """Use only the recorded validation curves, never scores from TraceResults.csv."""
    rows = table[(table.dataset == dataset) & (table.model == model)]
    seeds = SEEDS if shared else (seed,)
    if dataset == "MIX_large":
        seeds = (2021,)
    grid = rows.pivot(index="rate", columns="seed", values="val_mape").reindex(
        index=RATES, columns=list(seeds))
    if not np.isfinite(grid.to_numpy()).all():
        raise ValueError(f"Incomplete validation grid for {dataset} {model} {seeds}")
    return float(grid.mean(axis=1).idxmin())


def input_hash(data):
    digest = hashlib.sha256()
    for array, dtype in zip(data, ("<f4", "<f8", "<i8")):
        digest.update(np.ascontiguousarray(array, dtype=dtype))
    return digest.hexdigest()


def train_one(folder, dataset, model, seed, rates, train, val):
    trials = []
    best = float("inf")
    for rate in rates:
        cfg = config(dataset, seed, model, rate)
        net, history, epoch = fit_reference(cfg, train, val)
        score = history[epoch - 1]
        trials.append(dict(rate=rate, epoch=epoch, val_mape=history))
        print(f"{model} {seed} lr={rate:g} epoch={epoch} validation MAPE={score:.8f}", flush=True)
        if score < best:
            best, chosen, state = score, cfg, net.state_dict()
    folder.mkdir(parents=True, exist_ok=True)
    save_file(state, str(folder / "model.safetensors"))
    (folder / "args.json").write_text(json.dumps(vars(chosen), indent=2) + "\n", encoding="utf-8")
    return dict(rate=chosen.learning_rate, val_mape=best, trials=trials, weights_sha256=weight_hash(state))


def run(args):
    seeds = (args.seed,) if args.seed else SEEDS
    names = (args.model,) if args.model else MODELS
    fixed = args.dataset == "MIX_large"
    order = (2021, 42, 2024) if fixed and not args.seed else seeds
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.rates != "search":
        table = pd.read_csv(REFERENCE, float_precision="round_trip")

    splits, files, runs = {}, {}, {}
    for seed in order:
        if not fixed or seed == order[0]:
            ids = {}
            split = load_split(args.root_path, args.dataset, seed, traces=False, cell_ids=ids)
            train, val = split[1], split[2]("val")[:3]
        splits[seed], files[seed] = split, ids
        runs[seed] = dict(train_sha256=input_hash(train), val_sha256=input_hash(val))
        for name in names:
            if args.rates != "search":
                rates = [published_rate(table, args.dataset, name, seed, args.rates == "shared")]
            elif fixed and seed != 2021:
                rates = [runs[2021][name]["rate"]]
            else:
                rates = RATES
            runs[seed][name] = train_one(out / f"{name}_{seed}", args.dataset, name,
                                         seed, rates, train, val)

    plan = dict(dataset=args.dataset, models=names, rates=args.rates, torch=torch.__version__, runs=runs)
    (out / "validation.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    # Reload exactly the checkpoints a subsequent --ensemble run would consume.
    blocks, hashes = {}, {}
    for seed in seeds:
        dataset, train, query = splits[seed]
        x, y, lengths, _ = query("test")
        hashes[seed] = input_hash((x, y, lengths))
        columns = []
        for name in names:
            net = load_model(out / f"{name}_{seed}", name, dataset, seed)
            if weight_hash(net.state_dict()) != runs[seed][name]["weights_sha256"]:
                raise ValueError(f"Checkpoint changed for {name} {seed}")
            columns.append(cp_predictions(net, x, lengths, train[1]))
        k = np.nonzero(np.arange(x.shape[1]) < lengths[:, None])[1] + 1
        blocks[seed] = np.column_stack(columns), np.repeat(y, lengths), k
    write_test(out, args.dataset, blocks, names, {s: files[s]["test"] for s in seeds})
    (out / "test_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print("Test: seed, model, prefixes, MAPE, 15%-Acc")
    summarize(blocks, names, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root_path", default="./dataset")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output_dir", type=Path, required=True, help="Empty directory for this run")
    parser.add_argument("--model", choices=MODELS, help="Default: train both networks")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Default: run all three seeds")
    parser.add_argument("--rates", choices=("selected", "search", "shared"), default="selected",
                        help="Refit at published split-local rates, repeat the grid, or replay "
                             "the mean-validation rate sensitivity control")
    args = parser.parse_args()
    if args.rates == "search" and args.dataset == "MIX_large" and args.seed in (42, 2024):
        parser.error("For the Li-ion search omit --seed to select rates on seed 2021 first")
    run(args)


if __name__ == "__main__":
    main()
