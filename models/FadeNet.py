"""Prefix-based lifetime regression with optional local fade and consistency losses."""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


ARMS = ("direct", "remaining", "rate", "physics", "consistent", "both")


def _inputs(features):
    mask = features["mask"]
    arrays = (features["full"][mask], features["margin"][mask], features["k"])
    return tuple(torch.tensor(a, dtype=torch.float32) for a in arrays)


def _labels(features, life):
    life = np.asarray(life)
    lengths = features["length"]
    if life.shape != lengths.shape or not np.isfinite(life).all() or np.any(life <= lengths):
        raise ValueError("Each lifetime must exceed its observed prefix count")
    return torch.tensor(np.repeat(life, lengths), dtype=torch.float32)


def _network(width):
    return nn.Sequential(
        nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(.12),
        nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1),
    )


def _target(life, margin, k, arm):
    if arm == "direct":
        return life
    if arm == "remaining":
        return life - k
    return (life - k) / margin


def _forward(model, x, margin, k, arm, scale, center):
    z = (model(x).flatten() * scale + center).clamp(-8, 18).exp()
    if arm == "direct":
        return z, None
    if arm == "remaining":
        return k + z, None
    # z represents the inverse positive rate, in cycles per unit capacity margin.
    return k + margin * z, 1 / z


def _paired_loss(model, train, ids, arm, scale, center):
    x, margin, k, life = train
    # Prefix rows are contiguous within each cell. Never cross its first cycle.
    lag = torch.minimum(k[ids].long() - 1, torch.full_like(ids, 10))
    earlier = ids - lag
    pair = torch.cat([ids, earlier])
    pred, rate = _forward(model, x[pair], margin[pair], k[pair], arm, scale, center)
    ratio = pred / life[pair]
    loss = F.smooth_l1_loss(ratio.log(), torch.zeros_like(pred), beta=.1)
    loss = loss + .25 * (ratio - 1).abs().mean()
    if arm in ("physics", "both"):
        # Compare observed margin change with locally integrated fade. A soft
        # penalty allows transient recovery and limits the influence of outliers.
        new, old = rate.chunk(2)
        residual = (margin[ids] - margin[earlier] + lag * (new + old) / 2) / .04
        loss = loss + .10 * torch.log1p(residual.square()).mean()
    if arm in ("consistent", "both"):
        new, old = pred.log().chunk(2)
        loss = loss + .06 * F.smooth_l1_loss(new, old, beta=.05)
    return loss


def _train_one(train, val, seed, arm):
    x, margin, k, life = train
    # Reset both streams for every arm to match initialization, dropout and batches.
    torch.default_generator.manual_seed(seed)
    model = _network(x.shape[1])
    scale, center = torch.std_mean(_target(life, margin, k, arm).log(), correction=0)
    rng = torch.Generator().manual_seed(seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.005)
    steps = min(65, max(9, len(x) // 256))
    best = float("inf")
    for epoch in range(1, 81):
        model.train()
        for _ in range(steps):
            ids = torch.randint(len(life), (128,), generator=rng)
            loss = _paired_loss(model, train, ids, arm, scale, center)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred, _ = _forward(model, *val[:3], arm, scale, center)
            score = float((pred / val[3] - 1).abs().mean())
        if not np.isfinite(score):
            raise FloatingPointError(f"Nonfinite validation MAPE for {arm} at epoch {epoch}")
        if score < best:
            best, best_epoch = score, epoch
            weights = copy.deepcopy(model.state_dict())
            validation = pred.double().numpy()
        if epoch >= best_epoch + 9:
            break
    model.load_state_dict(weights)
    return best, model, scale, center, validation


def fit_fade(train_features, train_y, val_features, val_y, seed, arm=None):
    """Choose an arm and checkpoint by validation MAPE using per-cell EOL labels.

    With a fixed arm, select only its epoch. Return the arm name, validation
    predictions and a callable taking encoded query features without labels.
    Both predictions follow the flattened valid prefix order from TraceProfiles.
    """
    if arm is not None and arm not in ARMS:
        raise ValueError(f"Unknown FadeNet arm: {arm}")
    x, margin, k = _inputs(train_features)
    sd, mu = torch.std_mean(x, dim=0, correction=0)

    def normalize(raw):
        return ((raw - mu) / sd.clamp_min(1e-6)).clamp(-6, 6)

    def prepare(features):
        raw, m, age = _inputs(features)
        return normalize(raw), m, age

    train = normalize(x), margin, k, _labels(train_features, train_y)
    val = (*prepare(val_features), _labels(val_features, val_y))
    best = float("inf")
    with torch.random.fork_rng(devices=[]):
        for name in ARMS if arm is None else (arm,):
            score, model, scale, center, validation = _train_one(train, val, seed, name)
            if score < best:
                best, chosen, net = score, name, model
                target_scale, target_center, val_pred = scale, center, validation

    @torch.no_grad()
    def predict_query(features):
        pred, _ = _forward(net, *prepare(features), chosen, target_scale, target_center)
        return pred.double().numpy()

    return chosen, val_pred, predict_query
