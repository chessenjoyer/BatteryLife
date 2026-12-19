"""Evaluate the trace baselines with BatteryLife's processed data and splits."""

import argparse
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_provider.data_loader import Dataset_original
from models.TraceBlend import apply_blends, fit_blends
from models.TraceKernel import TRACE_NAMES, TREE_NAMES, trace_predictions, tree_predictions
from models.TraceResults import named_weights, write_test, write_validation


SEEDS = (42, 2021, 2024)
DATASETS = ("CALB", "NAion", "ZN-coin", "MIX_large")


def unpack(dataset):
    """Keep a single copy of each curve and check the loader's actual prefix masks."""
    masks = np.asarray(dataset.total_curve_attn_masks)
    if masks.ndim != 2 or not masks.size:
        raise ValueError("Expected a nonempty prefix mask matrix")
    starts = np.flatnonzero(masks.sum(axis=1) == 1)
    lengths = np.diff(np.append(starts, len(masks)))
    life = np.asarray(dataset.unique_labels, dtype=float)
    if len(starts) != len(life) or not len(starts) or starts[0] != 0:
        raise ValueError("Expected one sequence of prefixes per eligible cell")
    expected = np.tri(masks.shape[1])
    for start, n in zip(starts, lengths):
        if not np.array_equal(masks[start:start+n], expected[:n]):
            raise ValueError("Expected consecutive prefixes starting at cycle one")
    if not np.array_equal(np.repeat(life, lengths), dataset.raw_labels):
        raise ValueError("Prefix labels do not match the corresponding cell lifetimes")
    curves = np.asarray([dataset.total_charge_discharge_curves[i] for i in starts], dtype=np.float32)
    if not np.isfinite(curves).all() or not np.isfinite(life).all() or (life <= 0).any():
        raise ValueError("Expected finite curves and positive finite lifetimes")
    return curves, life, lengths


def load_split(root, name, seed, *, traces=True, cell_ids=None):
    """Optionally record eligible filenames in curve order as each partition loads."""
    dataset = name if name == "MIX_large" or seed == 2021 else f"{name}{seed}"
    args = SimpleNamespace(root_path=root, dataset=dataset, seq_len=1,
                           charge_discharge_length=300, early_cycle_threshold=100,
                           weighted_loss=False)
    train = Dataset_original(args, flag="train")
    files = train.train_files + train.val_files + train.test_files
    if len(set(files)) != len(files):
        raise ValueError(f"Duplicated cell ID in {dataset}")

    def read(data, part):
        x, y, lengths = unpack(data)
        if cell_ids is not None:
            if len(data.eligible_files) != len(y):
                raise ValueError(f"Filename and curve counts differ for {dataset} {part}")
            cell_ids[part] = tuple(data.eligible_files)
        return x, y, lengths

    reference = read(train, "train")
    scalers = dict(label_scaler=train.return_label_scaler(),
                   life_class_scaler=train.return_life_class_scaler())

    # MIX_large uses the same cells and deterministic traces for every forest seed.
    @lru_cache(maxsize=1)
    def load_query(part):
        x, y, lengths = read(Dataset_original(args, flag=part, **scalers), part)
        return x, y, lengths, trace_predictions(*reference, x) if traces else None

    return dataset, reference, load_query


def forecast(split, part, seed, ensemble, checkpoints=None):
    dataset, (train, labels, lengths), load_query = split
    query, truth, observed, pred = load_query(part)
    if ensemble:
        trees = tree_predictions(train, labels, lengths, query, seed)
        pred = np.concatenate([pred, trees], axis=2)
    k = np.broadcast_to(np.arange(1, query.shape[1] + 1), query.shape[:2])
    keep = k <= observed[:, None]
    columns = [pred[keep]]
    if checkpoints:
        from models.TraceCP import cp_predictions, load_model

        for name, folder in checkpoints.items():
            net = load_model(folder.replace("{seed}", str(seed)), name, dataset, seed)
            columns.append(cp_predictions(net, query, observed, labels))
    return np.column_stack(columns), np.repeat(truth, observed), k[keep]


def metrics(pred, truth):
    error = np.abs(pred - truth) / truth
    return np.array([error.mean(), (error <= 0.15).mean()])


def summarize(blocks, names, weights):
    scores = {}
    for seed, (pred, truth, k) in blocks.items():
        methods = dict(zip(names, pred.T))
        if weights:
            methods.update(apply_blends(pred, k, weights[seed]))
        for model, values in methods.items():
            score = metrics(values, truth)
            print(f"{seed} {model:18s} {len(k):6d}  {score[0]:.6f}  {score[1]:.6f}")
            scores.setdefault(model, []).append(score)
    if len(blocks) == 1:
        return
    for model, values in scores.items():
        mean, sd = np.mean(values, axis=0), np.std(values, axis=0)
        print(f"Mean {model:18s}  {mean[0]:.6f} +/- {sd[0]:.6f}  "
              f"{mean[1]:.6f} +/- {sd[1]:.6f}")


def print_weights(seed, plan, names):
    for label, active in named_weights(plan, names).items():
        print("Validation weights", seed, label, active, flush=True)


def run_expanded(args, seeds):
    """Train all candidates and select weights before requesting test data."""
    import torch
    from models import TraceExpanded

    torch.set_num_threads(2)
    output_dir = getattr(args, "output_dir", None)
    names = ("FadeNet",) if args.fade else TRACE_NAMES + TREE_NAMES + TraceExpanded.EXPANDED_NAMES
    fixed = args.dataset == "MIX_large" and args.seed is None
    order = (2021, 42, 2024) if fixed else seeds
    splits, fitted, validation, plans = {}, {}, {}, {}
    choices, files = {}, {}

    def block(split, part, seed, extra):
        if args.fade:
            _, y, n, _ = split[2](part)
            k = np.concatenate([np.arange(1, count + 1) for count in n])
            return extra, np.repeat(y, n), k
        cpu, y, k = forecast(split, part, seed, True)
        return np.column_stack([cpu, extra]), y, k

    for seed in order:
        if not fixed or seed == 2021:
            files[seed] = {}
            options = {"cell_ids": files[seed]} if output_dir else {}
            split = load_split(args.root_path, args.dataset, seed, traces=not args.fade, **options)
        splits[seed] = split
        selected, pred, fitted[seed] = TraceExpanded.fit(
            split[1], split[2]("val")[:3], seed, args.dataset,
            choices=choices.get(2021) if fixed else None, fade_only=args.fade,
        )
        print("Validation choices", seed, selected, flush=True)
        if fixed and seed != 2021:
            if selected != choices[2021]:
                raise ValueError("Fixed-split choices changed between seeds")
            continue
        choices[seed] = selected
        validation[seed] = block(split, "val", seed, pred)
        if args.expanded:
            plans[seed] = fit_blends([validation[seed]])
            print_weights(seed, plans[seed], names)

    print("Validation: seed, model, prefixes, MAPE, 15%-Acc")
    summarize(validation, names, plans)
    if fixed and plans:
        plans = dict.fromkeys(seeds, plans[2021])
    if output_dir:
        write_validation(output_dir, args.dataset, seeds, names, choices, plans)
    test = {}
    for seed in seeds:
        split = splits[seed]
        x, _, lengths, _ = split[2]("test")
        extra = fitted[seed](x, lengths)
        test[seed] = block(split, "test", seed, extra)
    print("Test: seed, model, prefixes, MAPE, 15%-Acc")
    summarize(test, names, plans)
    if output_dir:
        ids = {s: files[2021 if fixed else s]["test"] for s in seeds}
        write_test(output_dir, args.dataset, test, names, ids, plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root_path", default="./dataset")
    parser.add_argument("--output_dir", type=Path, help="Empty directory for validation.json and per-cell test.csv")
    parser.add_argument("--dataset", choices=DATASETS, default="CALB")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ensemble", action="store_true", help="Also fit both validation blends")
    mode.add_argument("--fade", action="store_true", help="Train and evaluate standalone FadeNet")
    mode.add_argument("--expanded", action="store_true", help="Fit 14 candidates including FadeNet and both blends")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Fit and evaluate only this seed")
    parser.add_argument("--cpmlp", help="CPMLP checkpoint directory, use {seed} for multiple runs")
    parser.add_argument("--cptransformer", help="CPTransformer checkpoint directory, same convention")
    args = parser.parse_args()
    if args.output_dir and args.output_dir.exists():
        if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
            parser.error("Choose an empty --output_dir to keep previous results intact")
    seeds = (args.seed,) if args.seed else SEEDS
    paths = {"CPMLP": args.cpmlp, "CPTransformer": args.cptransformer}
    checkpoints = {name: path for name, path in paths.items() if path}
    if checkpoints and not args.ensemble:
        parser.error("Use --ensemble when adding CP checkpoints")
    if args.fade or args.expanded:
        return run_expanded(args, seeds)
    if not args.seed and any("{seed}" not in path for path in checkpoints.values()):
        parser.error("Provide --seed or include {seed} in each checkpoint directory")
    if checkpoints:
        import torch

        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")
    names = TRACE_NAMES + TREE_NAMES if args.ensemble else TRACE_NAMES
    names += tuple(checkpoints)
    fixed_split = args.dataset == "MIX_large" and not args.seed
    tuning = (2021,) if fixed_split else seeds
    splits, files = {}, {}
    for s in tuning:
        files[s] = {}
        options = {"cell_ids": files[s]} if args.output_dir else {}
        splits[s] = load_split(args.root_path, args.dataset, s, **options)

    def predict(part, seed):
        split = splits[2021 if fixed_split else seed]
        return forecast(split, part, seed, args.ensemble, checkpoints)

    weights = {}
    if args.ensemble:
        validation = {s: predict("val", s) for s in tuning}
        # A validation cell in one split can be a test cell in another.
        weights = {s: fit_blends([validation[s]]) for s in tuning}
        print("Validation: seed, model, prefixes, MAPE, 15%-Acc")
        summarize(validation, names, weights)
        for seed, plan in weights.items():
            print_weights(seed, plan, names)
        if fixed_split:
            weights = dict.fromkeys(seeds, weights[2021])

    if args.output_dir:
        write_validation(args.output_dir, args.dataset, seeds, names, {}, weights)
    test = {s: predict("test", s) for s in seeds}
    print("Test: seed, model, prefixes, MAPE, 15%-Acc")
    summarize(test, names, weights)
    if args.output_dir:
        ids = {s: files[2021 if fixed_split else s]["test"] for s in seeds}
        write_test(args.output_dir, args.dataset, test, names, ids, weights)


if __name__ == "__main__":
    main()
