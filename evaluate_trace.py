"""Evaluate the trace baselines with BatteryLife's processed data and splits."""

import argparse
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from data_provider.data_loader import Dataset_original
from models.TraceBlend import apply_blends, fit_blends
from models.TraceKernel import TRACE_NAMES, TREE_NAMES, trace_predictions, tree_predictions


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


def load_split(root, name, seed, *, traces=True):
    dataset = name if name == "MIX_large" or seed == 2021 else f"{name}{seed}"
    args = SimpleNamespace(root_path=root, dataset=dataset, seq_len=1,
                           charge_discharge_length=300, early_cycle_threshold=100,
                           weighted_loss=False)
    train = Dataset_original(args, flag="train")
    files = train.train_files + train.val_files + train.test_files
    if len(set(files)) != len(files):
        raise ValueError(f"Duplicated cell ID in {dataset}")
    reference = unpack(train)
    scalers = dict(label_scaler=train.return_label_scaler(),
                   life_class_scaler=train.return_life_class_scaler())

    # MIX_large uses the same cells and deterministic traces for every forest seed.
    @lru_cache(maxsize=1)
    def load_query(part):
        x, y, lengths = unpack(Dataset_original(args, flag=part, **scalers))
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
    labels = ("Global", "1-10", "11-30", "31-100")
    for label, weights in zip(labels, [plan["Global"], *plan["Segmented"]]):
        active = {n: float(w) for n, w in zip(names, weights) if w}
        print("Validation weights", seed, label, active, flush=True)


def run_expanded(args, seeds):
    """Train all candidates and select weights before requesting test data."""
    import torch
    from models import TraceExpanded

    torch.set_num_threads(2)
    names = ("FadeNet",) if args.fade else TRACE_NAMES + TREE_NAMES + TraceExpanded.EXPANDED_NAMES
    fixed = args.dataset == "MIX_large" and args.seed is None
    order = (2021, 42, 2024) if fixed else seeds
    splits, fitted, validation, plans = {}, {}, {}, {}
    choices = None

    def block(split, part, seed, extra):
        if args.fade:
            _, y, n, _ = split[2](part)
            k = np.concatenate([np.arange(1, count + 1) for count in n])
            return extra, np.repeat(y, n), k
        cpu, y, k = forecast(split, part, seed, True)
        return np.column_stack([cpu, extra]), y, k

    for seed in order:
        if not fixed or seed == 2021:
            split = load_split(args.root_path, args.dataset, seed, traces=not args.fade)
        splits[seed] = split
        selected, pred, fitted[seed] = TraceExpanded.fit(
            split[1], split[2]("val")[:3], seed, args.dataset,
            choices=choices if fixed else None, fade_only=args.fade,
        )
        print("Validation choices", seed, selected, flush=True)
        if fixed and seed != 2021:
            if selected != choices:
                raise ValueError("Fixed-split choices changed between seeds")
            continue
        choices = selected
        validation[seed] = block(split, "val", seed, pred)
        if args.expanded:
            plans[seed] = fit_blends([validation[seed]])
            print_weights(seed, plans[seed], names)

    print("Validation: seed, model, prefixes, MAPE, 15%-Acc")
    summarize(validation, names, plans)
    if fixed and plans:
        plans = dict.fromkeys(seeds, plans[2021])
    test = {}
    for seed in seeds:
        split = splits[seed]
        x, _, lengths, _ = split[2]("test")
        extra = fitted[seed](x, lengths)
        test[seed] = block(split, "test", seed, extra)
    print("Test: seed, model, prefixes, MAPE, 15%-Acc")
    summarize(test, names, plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root_path", default="./dataset")
    parser.add_argument("--dataset", choices=DATASETS, default="CALB")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ensemble", action="store_true", help="Also fit both validation blends")
    mode.add_argument("--fade", action="store_true", help="Train and evaluate standalone FadeNet")
    mode.add_argument("--expanded", action="store_true", help="Fit 14 candidates including FadeNet and both blends")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Fit and evaluate only this seed")
    parser.add_argument("--cpmlp", help="CPMLP checkpoint directory, use {seed} for multiple runs")
    parser.add_argument("--cptransformer", help="CPTransformer checkpoint directory, same convention")
    args = parser.parse_args()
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
    splits = {s: load_split(args.root_path, args.dataset, s) for s in tuning}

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

    test = {s: predict("test", s) for s in seeds}
    print("Test: seed, model, prefixes, MAPE, 15%-Acc")
    summarize(test, names, weights)


if __name__ == "__main__":
    main()
