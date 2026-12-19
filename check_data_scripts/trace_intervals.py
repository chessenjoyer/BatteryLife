"""Paired whole-cell bootstrap for the v12 test comparisons."""
import argparse
import json
import sys
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "assets" / "TraceResults.csv"
MODELS = ("CPMLP", "CPTransformer", "SegmentedCPU", "AdaptedCPMLP", "FadeNet", "Expanded")
DATASETS = ("Li-ion", "ZN-coin", "NAion", "CALB")
SEEDS = (42, 2021, 2024)

# Anonymous IDs in TraceResults.csv, numbered from 1 by sorted eligible filename.
# These sources have retrospective cleaning rules. UL_PUR has no test cells.
EXCLUDED = {
    "CALCE": (1, 2),
    "HNEI": (3, 4),
    "MICH_EXP": (101,),
    "RWTH": tuple(range(110, 119)),
    "SNL": tuple(range(119, 129)),
    "UL_PUR": (),
}


def verify_li_sources(root):
    """Rebuild the exclusion list from v12 labels without loading any curves."""
    if not __package__:
        sys.path.insert(0, str(DATA.parents[1]))
    from data_provider.data_split_recorder import split_recorder

    sources = {}
    for path in (root / "Life labels").glob("*_labels.json"):
        if path.name == "total_MICH_labels.json":
            continue  # Keep MICH and MICH_EXP separate.
        source = path.stem.removesuffix("_labels").replace("-", "_")
        for name, life in json.loads(path.read_bytes()).items():
            if life is not None and life > 100:
                # Tongji filenames use "--" where the labels use "-#".
                sources[name.replace("-#", "--")] = source

    files = sorted(set(split_recorder.MIX_large_test_files).intersection(sources))
    actual = {group: tuple(i for i, name in enumerate(files, 1) if sources[name] == group)
              for group in EXCLUDED}
    if len(files) != 158 or actual != EXCLUDED:
        raise ValueError("Li-ion source IDs differ from processed v12. Check --root_path and Life labels.")


def li_sensitivity(frame):
    """Keep predictions and validation choices fixed, removing whole test cells."""
    ids = {cell for group in EXCLUDED.values() for cell in group}
    expected = pd.MultiIndex.from_product([range(1, 159), SEEDS])
    keys = pd.MultiIndex.from_frame(frame[["cell", "seed"]])
    if not keys.sort_values().equals(expected) or not frame.prefixes.eq(100).all():
        raise ValueError("Expected 158 Li-ion cells with 100 prefixes in each of three runs")
    return frame[~frame.cell.isin(ids)]


def results(shared=False):
    frame = pd.read_csv(DATA, float_precision="round_trip")
    if not shared:
        return frame
    # Only the seed-2021 CPTransformer rate changed on these two datasets.
    keys = ["dataset", "cell", "seed", "prefixes"]
    control = pd.read_csv(DATA.with_name("TraceShared.csv"), float_precision="round_trip").set_index(keys)
    changed = frame.dataset.isin(["NAion", "ZN-coin"]) & (frame.seed == 2021)
    expected = pd.MultiIndex.from_frame(frame.loc[changed, keys])
    if not expected.sort_values().equals(control.index.sort_values()):
        raise ValueError("Shared-rate scores must cover exactly the affected cell/seed pairs")
    for key in ("CPTransformer_ape", "CPTransformer_hits"):
        frame.loc[changed, key] = control.loc[expected, key].to_numpy()
    return frame


def bootstrap(frame, dataset, draws=10000, models=MODELS):
    """Reuse each sampled cell's multiplicity across seeds, lengths and models."""
    if frame.duplicated(["cell", "seed"]).any() or set(frame.seed) != set(SEEDS):
        raise ValueError("Expected one row per cell and run, with all three seeds present")
    counts = frame[["cell", "prefixes"]].to_numpy(float)
    if not np.isfinite(frame.to_numpy(float)).all() or (counts <= 0).any() or (counts % 1).any():
        raise ValueError("Invalid counts or scores")
    index = frame.set_index(["cell", "seed"])

    def matrix(key):
        return index[key].unstack(fill_value=0).to_numpy(float)

    n = matrix("prefixes")
    rng = np.random.default_rng([20261217, crc32(dataset.encode())])
    weights = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=draws).astype(float)
    counts = weights @ n
    valid = (counts > 0).all(axis=1)
    if not valid.any():
        raise ValueError("No bootstrap sample contains every split")
    # Row zero gives the observed mean. Seeds retain equal weight after resampling.
    weights = np.vstack([np.ones(len(n)), weights[valid]])
    denominator = weights @ n
    samples = {}
    for model in models:
        errors, hits = matrix(model + "_ape"), matrix(model + "_hits")
        if (errors < 0).any() or (hits < 0).any() or (hits > n).any() or (hits % 1).any():
            raise ValueError(f"Invalid scores for {model}")
        samples[model] = np.column_stack([
            ((weights @ totals) / denominator).mean(axis=1) for totals in (errors, hits)
        ])
    return samples


def robust_tables(totals, selection):
    """Report all validation policies, with paired differences as first minus second."""
    if not __package__:
        sys.path.insert(0, str(DATA.parents[1]))
    from models.TraceRobust import ORIGINAL_RATES, POLICIES, RATES

    models = ("CPMLP", "CPTransformer")
    names = [f"{model}_{method}" for model in models for method in POLICIES] + ["Expanded"]
    columns = ["cell", "seed", "prefixes"] + [name + suffix for name in names for suffix in ("_ape", "_hits")]
    keys = ["dataset", "model", "method", "seed"]
    fields = ["rate", "epoch", "validation_MAPE"]
    if not {"dataset", *columns}.issubset(totals) or not totals.columns.is_unique:
        raise ValueError("Expected paired test scores for every policy and Expanded")
    if not set(keys + fields).issubset(selection) or not selection.columns.is_unique:
        raise ValueError("Missing or duplicate validation columns")
    datasets = [d for d in ("ZN-coin", "NAion") if totals.dataset.eq(d).any()]
    if not datasets or not totals.dataset.isin(datasets).all():
        raise ValueError("Expected ZN-coin or NAion test totals")
    expected = pd.MultiIndex.from_product([datasets, models, POLICIES, SEEDS])
    choices = selection.set_index(keys)[fields].sort_index().astype(float)
    if not choices.index.equals(expected.sort_values()):
        raise ValueError("Expected one validation choice for every dataset, model, policy and seed")
    four = choices.index.get_level_values("method").str.endswith("4")
    if (not np.isfinite(choices.to_numpy()).all() or not choices.rate.isin(RATES).all()
            or not choices.rate[four].isin(ORIGINAL_RATES).all()
            or not choices.epoch.isin(range(1, 101)).all() or (choices.validation_MAPE < 0).any()):
        raise ValueError("Invalid validation choice")

    summary, per_seed, effects = [], [], []
    for dataset in datasets:
        frame = totals.loc[totals.dataset == dataset, columns]
        samples = bootstrap(frame, dataset, models=names)
        splits = list(frame.groupby("seed"))
        for name, sample in samples.items():
            model, _, method = name.partition("_")
            label = dict(dataset=dataset, model=model, method=method)
            chosen = choices.loc[(dataset, model, method)] if method else None
            for seed, rows in splits:
                n = rows.prefixes.sum()
                settings = chosen.loc[seed].to_dict() if method else {}
                per_seed.append(dict(**label, seed=seed, **settings, cells=len(rows), prefixes=n,
                                     test_MAPE=rows[name + "_ape"].sum() / n,
                                     acc15=rows[name + "_hits"].sum() / n))
            summary.append(dict(**label, cells=frame.cell.nunique(), valid_draws=len(sample) - 1,
                                validation_MAPE=chosen.validation_MAPE.mean() if method else np.nan,
                                test_MAPE=sample[0, 0], acc15=sample[0, 1]))
            if not method:
                continue
            for first in ("Expanded", model + "_original4"):
                if first == name:
                    continue
                delta = (samples[first] - sample) * [1, 100]
                dm, da = delta[0]
                low, high = np.quantile(delta[1:], [.025, .975], axis=0)
                mape, acc = sample[0]
                effects.append(dict(dataset=dataset, first=first, second=name,
                                    delta_MAPE=dm, MAPE_low=low[0], MAPE_high=high[0],
                                    delta_acc_pp=da, acc_low_pp=low[1], acc_high_pp=high[1],
                                    MAPE_drop_pct=-100 * dm / mape if mape else np.nan,
                                    relative_acc_gain_pct=da / acc if acc else np.nan))
    return pd.DataFrame(summary), pd.DataFrame(per_seed), pd.DataFrame(effects)


def interval(sample):
    lo, hi = np.quantile(sample[1:], [.025, .975])
    return f"{sample[0]:.5f} [{lo:.5f}, {hi:.5f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--li-sensitivity", action="store_true",
                        help="Rescore the 134 retained Li-ion cells, without refitting")
    subset.add_argument("--shared-rate", action="store_true",
                        help="Compare against CP rates chosen by mean validation across splits")
    parser.add_argument("--root_path", type=Path,
                        help="Also verify the Li-ion exclusions using v12 Life labels")
    args = parser.parse_args()
    if args.root_path:
        verify_li_sources(args.root_path)
        print("Verified Li-ion source IDs against the v12 test split and labels.")

    frame = results(args.shared_rate)
    datasets = ("Li-ion",) if args.li_sensitivity else DATASETS
    if args.shared_rate:
        print("Shared-rate sensitivity. Only Zn-ion and Na-ion CPTransformer changed.")
        datasets = ("ZN-coin", "NAion")
    for dataset in datasets:
        rows = frame[frame.dataset == dataset].drop(columns="dataset")
        if args.li_sensitivity:
            rows = li_sensitivity(rows)
            print(f"Post hoc sensitivity check: {rows.cell.nunique()} of 158 test cells, fixed predictions.")
        sample = bootstrap(rows, dataset)
        print(f"\n{dataset}: mean and 95% intervals, MAPE (fraction) / 15%-Acc (%)")
        for model, result in sample.items():
            print(model, interval(result[:, 0]), "/", interval(100 * result[:, 1]))
        for model in ("FadeNet", "Expanded"):
            for ref in ("CPMLP", "CPTransformer", "SegmentedCPU", "AdaptedCPMLP"):
                diff = sample[model] - sample[ref]
                gains = 100 * diff[0] / sample[ref][0] * [-1, 1]
                print(f"{model} vs {ref}: MAPE reduction {gains[0]:+.2f}%, "
                      f"relative accuracy gain {gains[1]:+.2f}%, "
                      f"delta MAPE {interval(diff[:, 0])}, "
                      f"delta accuracy (pp) {interval(100 * diff[:, 1])}")


if __name__ == "__main__":
    main()
