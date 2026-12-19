"""Predict EOL from the distribution of training lifetimes in Extra Trees leaves."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtr
from sklearn.ensemble import ExtraTreesRegressor

from models.TraceKernel import _features


TRADEOFFS = (0., 0.1, 0.25, 0.5, 1.)
READOUTS = ("geometric", "median", "weighted") + tuple(f"risk_{a}" for a in TRADEOFFS)


def _prefixes(x, lengths):
    x = np.asarray(x)
    lengths = np.asarray(lengths)
    if x.ndim != 4 or x.shape[2:] != (3, 300) or not 1 <= x.shape[1] <= 100:
        raise ValueError("Expected (cells, cycles, 3, 300) with at most 100 cycles")
    if (not len(x) or lengths.shape != (len(x),) or lengths.dtype.kind not in "iu"
            or np.any(lengths < 1) or np.any(lengths > x.shape[1])):
        raise ValueError("Expected one valid prefix count per cell")
    return _features(x)[np.arange(x.shape[1]) < lengths[:, None]]


def _life(y, x):
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Expected one positive lifetime per cell")
    return y


def _distribution(forest, train, cells, n_cells, query):
    """Every tree assigns equal mass to training prefixes in the query leaf."""
    weights = np.zeros((len(query), n_cells))
    for tree in forest.estimators_:
        leaf = tree.apply(train)
        size = np.bincount(leaf, minlength=tree.tree_.node_count)
        bank = csr_matrix((1. / size[leaf], (leaf, cells)), shape=(len(size), n_cells))
        matches = bank[tree.apply(query)].tocoo()
        weights[matches.row, matches.col] += matches.data
    return weights / len(forest.estimators_)


def _readouts(life, weights):
    order = np.argsort(life)
    y, w = life[order], weights[:, order]

    def median(mass):
        return y[(np.cumsum(mass, axis=1) < mass.sum(axis=1, keepdims=True) / 2).sum(axis=1)]

    result = {"geometric": np.exp(w @ np.log(y)), "median": median(w), "weighted": median(w / y)}
    # Score possible predictions using expected MAPE and a smoothed 15% hit band.
    grid = np.geomspace(y.min(), y.max(), 241)
    ratio = grid[None, :] / y[:, None]
    hits = ndtr(np.log(ratio / .85) / .055) - ndtr(np.log(ratio / 1.15) / .055)
    error, accuracy = w @ np.abs(ratio - 1), w @ hits
    for alpha in TRADEOFFS:
        result[f"risk_{alpha}"] = grid[np.argmin(error - alpha * accuracy, axis=1)]
    return result


def fit(train, val, seed, choice=None):
    """Select a readout on validation or reuse one from the fixed-split run.

    Inputs are (curves, lifetimes, lengths) tuples. Return the readout name,
    its flat validation forecast and a function accepting curves and lengths.
    """
    if choice is not None and choice not in READOUTS:
        raise ValueError(f"Unknown leaf readout: {choice}")
    features = _prefixes(train[0], train[2])
    life = _life(train[1], train[0])
    cells = np.repeat(np.arange(len(life)), train[2])
    forest = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=8,
                                 max_features=.25, random_state=seed, n_jobs=2)
    forest.fit(features, np.log(life[cells]))

    def forecasts(x, lengths):
        query = _prefixes(x, lengths)
        weights = _distribution(forest, features, cells, len(life), query)
        return _readouts(life, weights)

    validation = forecasts(val[0], val[2])
    if choice is None:
        truth = np.repeat(_life(val[1], val[0]), val[2])

        def loss(name):
            error = np.abs(validation[name] / truth - 1.)
            return error.mean() + .12 * (error > .15).mean()

        choice = min(READOUTS, key=loss)

    def predict_query(x, lengths):
        return forecasts(x, lengths)[choice]

    return choice, validation[choice], predict_query
