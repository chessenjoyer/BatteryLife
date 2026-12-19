"""Causal charge and discharge features for lifetime estimation."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor


_FAMILIES = ("fade", "profile", "rate", "rf")
_SNAPSHOTS = (1, 2, 3, 4, 5, 7, 10, 14, 18, 22, 27, 32, 38, 44, 50, 56, 62, 68, 74, 80, 85, 90, 95, 100)


def _average(x, width=None):
    total = x.cumsum(axis=1)
    count = np.arange(1, x.shape[1] + 1)
    if width:
        total[:, width:] -= total[:, :-width].copy()
        count = np.minimum(count, width)
    return total / count[None, :, None]


def _changes(curve):
    # Before cycle five both windows contain the same observed prefix.
    reference = _average(curve)[:, np.minimum(np.arange(curve.shape[1]), 4)]
    delta = _average(curve, 5) - reference
    return np.stack([delta.mean(-1), delta.min(-1), delta.max(-1),
                     np.log(delta.var(-1) + 1e-12), np.abs(delta).mean(-1)], axis=2)


def _half_cycle(voltage, current, capacity):
    """Measure charge above voltage thresholds and voltage at fixed capacity fractions."""
    q = np.maximum.accumulate(capacity, axis=2)
    dq = np.diff(q, axis=2)
    v = (voltage[..., 1:] + voltage[..., :-1]) / 2
    i = np.abs(current[..., 1:] + current[..., :-1]) / 2
    span = dq.sum(axis=2)
    scale = np.maximum(span, 1e-5)
    energy = (dq * v).sum(-1)
    avg_v = energy / scale
    avg_i = (dq * i).sum(-1) / scale
    variance = (dq * (i - avg_i[..., None]) ** 2).sum(-1) / scale

    # Integrating dQ avoids dividing by dV on plateaux and tolerates voltage reversals.
    windows = np.stack([(dq * (v >= t)).sum(-1) for t in np.arange(.55, 1., .015)], axis=2)
    progress = (q - q[..., :1]) / scale[..., None]
    points = np.linspace(.05, .95, 19)
    profiles = [np.interp(points, a, b) for a, b in
                zip(progress.reshape(-1, 150), voltage.reshape(-1, 150))]
    profiles = np.stack(profiles).reshape(*voltage.shape[:2], len(points))
    stats = np.stack([span, energy, avg_v, avg_i, np.sqrt(variance),
                      voltage.min(-1), voltage.max(-1), voltage.mean(-1),
                      np.abs(current).max(-1), profiles[..., 9]], axis=2)
    return stats, profiles, windows


def _features(block):
    v, i, q = block.astype(float).transpose(2, 0, 1, 3)
    charge, vc, qc = _half_cycle(v[:, :, :150], i[:, :, :150], q[:, :, :150])
    discharge, vd, qd = _half_cycle(v[:, :, 150:], i[:, :, 150:], q[:, :, 150:])
    gap = vc[:, :, ::-1] - vd
    efficiency = np.stack([
        np.clip(discharge[..., 0] / np.maximum(charge[..., 0], 1e-5), 0, 1.5),
        np.clip(discharge[..., 1] / np.maximum(charge[..., 1], 1e-5), 0, 1.5),
        charge[..., 2] - discharge[..., 2], gap.mean(-1), gap.std(-1),
        gap[..., 9] / np.maximum(charge[..., 3] + discharge[..., 3], .1),
    ], axis=2)
    signal = np.concatenate([discharge, charge, efficiency], axis=2)
    k = np.arange(1, signal.shape[1] + 1)[None, :, None]
    avg = _average(signal)
    recent = _average(signal, 5)
    base = avg[:, np.minimum(np.arange(signal.shape[1]), 4)]
    # Least squares slope of each signal over cycles 1 through k.
    slope = ((signal * k).cumsum(axis=1) - avg * k * (k + 1) / 2) / np.maximum(k * (k*k - 1) / 12, .5)
    # The 80% reference is a proxy. The dataset supplies the actual lifetime labels.
    margin = np.clip(recent[..., 0] / np.maximum(base[..., 0], .05) - .80, .03, .50)
    age = np.broadcast_to(k, signal[:, :, :1].shape)
    core = np.concatenate([avg, recent, recent - base, slope, margin[..., None], age], axis=2)
    curves = (qd, vd, vc, gap, qc)
    profiles = np.concatenate(curves, axis=2)
    level = _average(profiles)
    drift = np.concatenate([_changes(a) for a in curves], axis=2)
    full = np.concatenate([core, drift, level, _average(profiles, 5) - level], axis=2)
    return dict(core=core, full=full, margin=margin, v=level, drift=drift)


def encode(x, lengths):
    """Encode (cells, cycles, 3, 300) curves. Masked rows follow cell then prefix order."""
    x, lengths = np.asarray(x), np.asarray(lengths)
    if x.ndim != 4 or x.shape[2:] != (3, 300) or not len(x):
        raise ValueError("Expected curves of shape (cells, cycles, 3, 300)")
    if (lengths.shape != (len(x),) or not np.issubdtype(lengths.dtype, np.integer)
            or np.any(lengths < 1) or np.any(lengths > x.shape[1])):
        raise ValueError("Expected one valid integer prefix count per cell")
    mask = np.arange(x.shape[1]) < lengths[:, None]
    blocks = []
    for start in range(0, len(x), 20):
        valid = mask[start:start + 20, :, None, None]
        block = np.where(valid, x[start:start + 20], 0)
        if not np.isfinite(block).all():
            raise ValueError("Observed cycles must be finite")
        blocks.append(_features(block))
    result = {key: np.concatenate([b[key] for b in blocks]).astype("float32") for key in blocks[0]}
    result.update(length=lengths, mask=mask, k=np.nonzero(mask)[1] + 1)
    return result


def _weighted_median(values):
    values = np.sort(values, axis=0)
    mass = (1 / values).cumsum(axis=0)
    index = (mass < .5 * mass[-1]).sum(axis=0)
    return values[index, np.arange(values.shape[1])]


def _forest(train, life, query, seed, family):
    key = "core" if family == "fade" else "full"
    use = train["mask"].copy()
    if len(life) > 100:
        use &= np.isin(np.arange(1, use.shape[1] + 1), _SNAPSHOTS)
    cells, pos = np.nonzero(use)
    target = np.log(life[cells])
    if family == "rate":
        target = np.log(train["margin"][use] / (life[cells] - pos - 1))
    cls = RandomForestRegressor if family == "rf" else ExtraTreesRegressor
    model = cls(n_estimators=144, min_samples_leaf=3, max_features=.16, random_state=seed, n_jobs=2)
    model.fit(train[key][use], target)
    x = query[key][query["mask"]]
    estimates = np.exp(np.stack([tree.predict(x) for tree in model.estimators_]))
    if family == "rate":
        estimates = query["k"] + query["margin"][query["mask"]] / estimates
    estimates = np.maximum(estimates, query["k"] + 1)
    return {family + "_logmean": np.exp(np.log(estimates).mean(axis=0)),
            family + "_median": _weighted_median(estimates)}


def _neighbors(train, life, query):
    output = np.zeros(query["mask"].shape)
    for j in range(output.shape[1]):
        active = query["mask"][:, j]
        if not active.any():
            continue
        valid = train["length"] > j
        if not valid.any():
            output[active, j] = output[active, j - 1]
            continue
        distances = 0.
        for key, weight in (("core", .4), ("v", .45), ("drift", .15)):
            a = train[key][valid, j].astype(float)
            b = query[key][active, j].astype(float)
            center = np.median(a, axis=0)
            scale = np.maximum(np.median(np.abs(a - center), axis=0) * 1.48, a.std(0) * .20 + 1e-6)
            a = np.clip((a - center) / scale, -5, 5)
            b = np.clip((b - center) / scale, -5, 5)
            distances += weight * cdist(b, a, "cityblock") / a.shape[1]
        closest = distances.min(axis=1, keepdims=True)
        width = .6 * np.maximum(closest, 1e-6)
        weights = np.exp(-(distances - closest) / width)
        output[active, j] = np.exp((weights @ np.log(life[valid])) / weights.sum(axis=1))
    return output[query["mask"]]


def predict(train, y, query, seed, only=None):
    """Return all nine profile estimators or a single named estimator fixed on validation."""
    life = np.asarray(y, dtype=float)
    if life.shape != train["length"].shape or not np.isfinite(life).all() or np.any(life <= train["length"]):
        raise ValueError("Each training lifetime must exceed its observed prefix count")
    pool = {}
    for family in _FAMILIES:
        if only is None or only in (family + "_median", family + "_logmean"):
            pool.update(_forest(train, life, query, seed, family))
    if only is None or only == "physical_neighbors":
        pool["physical_neighbors"] = _neighbors(train, life, query)
    if only is not None and only not in pool:
        raise ValueError(f"Unknown profile estimator: {only}")
    return pool if only is None else {only: pool[only]}
