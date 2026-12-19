"""Paired whole-cell bootstrap for the v12 test comparisons in TraceKernel.md."""
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "assets" / "TraceResults.csv"
MODELS = ("CPMLP", "CPTransformer", "SegmentedCPU", "AdaptedCPMLP", "FadeNet", "Expanded")
DATASETS = ("Li-ion", "ZN-coin", "NAion", "CALB")


def bootstrap(frame, dataset, draws=10000):
    """Reuse each sampled cell's multiplicity across seeds, lengths and models."""
    if frame.duplicated(["cell", "seed"]).any() or set(frame.seed) != {42, 2021, 2024}:
        raise ValueError("Expected one row per cell and run, with all three seeds present")
    if (frame.prefixes <= 0).any() or not np.isfinite(frame.to_numpy(float)).all():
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
    for model in MODELS:
        errors, hits = matrix(model + "_ape"), matrix(model + "_hits")
        if (errors < 0).any() or (hits < 0).any() or (hits > n).any():
            raise ValueError(f"Invalid scores for {model}")
        samples[model] = np.column_stack([
            ((weights @ totals) / denominator).mean(axis=1) for totals in (errors, hits)
        ])
    return samples


def interval(sample):
    lo, hi = np.quantile(sample[1:], [.025, .975])
    return f"{sample[0]:.5f} [{lo:.5f}, {hi:.5f}]"


def main():
    frame = pd.read_csv(DATA, float_precision="round_trip")
    for dataset in DATASETS:
        sample = bootstrap(frame[frame.dataset == dataset].drop(columns="dataset"), dataset)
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
