"""Choose CP checkpoints from per-cell validation MAPE for one model and split."""

import numpy as np


ORIGINAL_RATES = (5e-5, 5e-4, 1e-3, 5e-3)
RATES = tuple(sorted(ORIGINAL_RATES + (1e-4, 2e-4)))
POLICIES = ("original4", "rate4", "joint4", "mean6", "joint6")


def _errors(values):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, nonnegative validation MAPE")
    # Keep the summation order identical for stopping during fitting and replay.
    return np.asarray(values, dtype=float, order="C")


def stopping_epoch(values):
    """Return the first one-based CP stop, or zero if more epochs are needed."""
    values = _errors(values)
    if values.ndim != 1:
        raise ValueError("Expected one mean validation MAPE per epoch")
    best, stale = np.inf, 0
    for epoch, score in enumerate(values, 1):
        if score <= best:
            best, stale = score, 0
        elif epoch > 5:
            stale += 1
        if stale == 5 or epoch == 100:
            return epoch
    return 0


def _means(matrix):
    yield matrix.mean(axis=1)
    for cell in range(matrix.shape[1]):
        yield np.delete(matrix, cell, axis=1).mean(axis=1)


def complete(matrix):
    """Has training reached the stop for all cells and each outer omission?"""
    matrix = _errors(matrix)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("Expected epochs by at least two validation cells")
    return all(stopping_epoch(scores) for scores in _means(matrix))


def choose(curves, keep=None):
    """Select on the retained zero-based cell columns of each rate's MAPE matrix.

    Recompute the stop for each rate. Within a policy, all inner omissions
    score the same eligible checkpoints against their own scenario minimum.
    """
    if not isinstance(curves, dict) or set(curves) != set(RATES):
        raise ValueError(f"Expected validation curves for rates {RATES}")
    matrices = {rate: np.asarray(curves[rate]) for rate in RATES}
    if any(x.ndim != 2 for x in matrices.values()):
        raise ValueError("Expected a matrix of epochs by validation cells per rate")
    n = matrices[RATES[0]].shape[1]
    if any(x.shape[1] != n for x in matrices.values()):
        raise ValueError("Validation cells must match across rates")
    keep = np.arange(n) if keep is None else np.asarray(keep)
    if (keep.ndim != 1 or len(keep) < 2 or not np.issubdtype(keep.dtype, np.integer)
            or (keep < 0).any() or (keep >= n).any() or len(np.unique(keep)) != len(keep)):
        raise ValueError("Expected at least two distinct valid cell indices")

    pairs, errors, stops = [], [], {}
    for rate, matrix in matrices.items():
        retained = _errors(matrix[:, keep])
        end = stopping_epoch(retained.mean(axis=1))
        if not end:
            raise ValueError(f"Curve at {rate} ended before the validation stop")
        stops[rate] = end
        pairs.extend((rate, epoch) for epoch in range(1, end + 1))
        errors.extend(retained[:end])

    scenarios = np.column_stack(list(_means(np.asarray(errors))))
    mean = scenarios[:, 0]

    def order(i):
        rate, epoch = pairs[i]
        return mean[i], rate, -epoch

    original = [i for i, (rate, _) in enumerate(pairs) if rate in ORIGINAL_RATES]
    best_epochs = [min((i for i in original if pairs[i][0] == rate), key=order)
                   for rate in ORIGINAL_RATES]
    expanded = list(range(len(pairs)))
    pools = dict(original4=original, rate4=best_epochs, joint4=original,
                 mean6=expanded, joint6=expanded)
    choices = {}
    for method in POLICIES:
        pool = pools[method]
        regret = (scenarios - scenarios[pool].min(axis=0)).max(axis=1)
        if method in ("original4", "mean6"):
            i = min(pool, key=order)
        else:
            i = min(pool, key=lambda j: (regret[j], *order(j)))
        rate, epoch = pairs[i]
        choices[method] = dict(rate=rate, epoch=epoch, stop=stops[rate],
                               validation_MAPE=float(mean[i]), worst_regret=float(regret[i]),
                               candidates=len(pool))
    return choices


def select(curves):
    """Return full choices and diagnostics after reselecting without each cell."""
    choices = choose(curves)
    n = np.asarray(curves[RATES[0]]).shape[1]
    if n < 3:
        raise ValueError("Outer omissions require at least three validation cells")
    omissions = []
    for cell in range(n):
        reduced = choose(curves, [j for j in range(n) if j != cell])
        for method, choice in reduced.items():
            rate, epoch = choice["rate"], choice["epoch"]
            changed = rate != choices[method]["rate"]
            held_out = np.asarray(curves[rate])[epoch - 1, cell]
            omissions.append(dict(method=method, omitted=cell + 1, rate=rate, epoch=epoch,
                                  stop=choice["stop"], rate_change=int(changed),
                                  pair_change=int(changed or epoch != choices[method]["epoch"]),
                                  omitted_MAPE=float(held_out)))
    return choices, omissions
