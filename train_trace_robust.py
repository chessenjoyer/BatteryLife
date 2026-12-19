"""Repeat the validation-only CP learning-rate and checkpoint study on processed v12."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

from models.TraceCP import cp_predictions, load_model
from models.TraceCPFit import config, fit_reference
from models.TraceResults import test_totals, weight_hash
from models.TraceRobust import POLICIES, RATES, complete, select
from train_trace_cp import MODELS, SEEDS, input_hash, load_split


DOMAINS = ("ZN-coin", "NAion")
ASSETS = Path(__file__).parent / "assets"


def trace_rate(cfg, train, val, tmp):
    """Cache epochs only until all full and leave-one-cell-out stops are known."""
    if not np.all(val[2] == 100):
        raise ValueError("This protocol requires 100 prefixes per validation cell")
    truth = np.repeat(val[1], val[2])
    history = []

    def record(epoch, net, pred):
        error = np.abs(pred - truth) / truth
        history.append(error.reshape(-1, 100).mean(axis=1))
        save_file(net.state_dict(), str(tmp / f"{cfg.learning_rate:g}_{epoch}.safetensors"))
        return complete(np.asarray(history))

    fit_reference(cfg, train, val, on_epoch=record)
    return np.asarray(history)


def fit_group(out, dataset, seed, model, train, val, archive):
    key = f"{dataset}_{seed}_{model}"
    with TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch)
        curves = {}
        for rate in RATES:
            cfg = config(dataset, seed, model, rate)
            curves[rate] = trace_rate(cfg, train, val, tmp)
            archive[f"{key}_{rate:g}"] = curves[rate]
            print(key, f"lr={rate:g}", len(curves[rate]), "epochs", flush=True)

        choices, _ = select(curves)
        for choice in choices.values():
            rate, epoch = choice["rate"], choice["epoch"]
            folder = out / f"{key}_{rate:g}_{epoch}"
            if not folder.exists():
                folder.mkdir()
                cfg = config(dataset, seed, model, rate)
                (folder / "args.json").write_text(json.dumps(vars(cfg), indent=2), encoding="utf-8")
                (tmp / f"{rate:g}_{epoch}.safetensors").rename(folder / "model.safetensors")
            choice["weights_sha256"] = weight_hash(load_file(str(folder / "model.safetensors")))
    return [dict(dataset=dataset, seed=seed, model=model, method=method, **choice)
            for method, choice in choices.items()]


def score(out, dataset, choices, splits, files, inputs):
    blocks = {}
    names = [f"{m}_{p}" for m in MODELS for p in POLICIES]
    for seed in SEEDS:
        split_name, train, query = splits[dataset, seed]
        x, y, lengths, _ = query("test")
        check_inputs(inputs, dataset, seed, "test", (x, y, lengths))
        pred, cache = {}, {}
        rows = choices[(choices.dataset == dataset) & (choices.seed == seed)]
        for row in rows.itertuples():
            key = f"{dataset}_{seed}_{row.model}_{row.rate:g}_{row.epoch}"
            if key not in cache:
                net = load_model(out / key, row.model, split_name, seed)
                if weight_hash(net.state_dict()) != row.weights_sha256:
                    raise ValueError(f"Checkpoint changed for {key}")
                cache[key] = cp_predictions(net, x, lengths, train[1])
            pred[f"{row.model}_{row.method}"] = cache[key]
        k = np.nonzero(np.arange(x.shape[1]) < lengths[:, None])[1] + 1
        blocks[seed] = np.column_stack([pred[name] for name in names]), np.repeat(y, lengths), k
    return test_totals(dataset, blocks, names, {s: files[dataset, s]["test"] for s in SEEDS})


def check_inputs(inputs, dataset, seed, part, data):
    if input_hash(data) != inputs.loc[dataset, seed, part]:
        raise ValueError(f"{dataset} {seed} {part} differs from processed v12")


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    inputs = pd.read_csv(ASSETS / "TraceInputs.csv").set_index(["dataset", "seed", "part"]).sha256
    datasets = (args.dataset,) if args.dataset else DOMAINS
    splits, files, archive, records = {}, {}, {}, []
    for dataset in datasets:
        for seed in SEEDS:
            files[dataset, seed] = {}
            split = load_split(args.root_path, dataset, seed, traces=False, cell_ids=files[dataset, seed])
            splits[dataset, seed] = split
            train, val = split[1], split[2]("val")[:3]
            check_inputs(inputs, dataset, seed, "train", train)
            check_inputs(inputs, dataset, seed, "val", val)
            for model in MODELS:
                records.extend(fit_group(out, dataset, seed, model, train, val, archive))

    # Freeze all split-local choices before any test query.
    np.savez_compressed(out / "validation.npz", **archive)
    plan = out / "selection.csv"
    pd.DataFrame(records).to_csv(plan, index=False)
    choices = pd.read_csv(plan, float_precision="round_trip")
    totals = [score(out, d, choices, splits, files, inputs) for d in datasets]
    pd.concat(totals).to_csv(out / "test.csv", index=False)
    print("Saved validation curves, selected checkpoints and per-cell scores in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root_path", default="./dataset")
    parser.add_argument("--dataset", choices=DOMAINS, help="Omit to run both datasets")
    parser.add_argument("--output_dir", required=True, type=Path, help="Empty directory for this run")
    run(parser.parse_args())
