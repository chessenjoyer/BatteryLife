"""Learn how to combine training-cell analogues at each observed prefix."""

import numpy as np
import torch
from torch import nn


def _curves(x, lengths):
    x = np.asarray(x)
    lengths = np.asarray(lengths)
    if x.ndim != 4 or x.shape[2:] != (3, 300) or not 1 <= x.shape[1] <= 100:
        raise ValueError("Expected (cells, cycles, 3, 300) with at most 100 cycles")
    if (not len(x) or lengths.shape != (len(x),) or lengths.dtype.kind not in "iu"
            or np.any(lengths < 1) or np.any(lengths > x.shape[1])):
        raise ValueError("Expected one valid prefix count per cell")
    pooled = x.reshape(*x.shape[:3], 30, 10).mean(axis=-1, dtype=float)
    return torch.from_numpy(pooled), torch.as_tensor(lengths, dtype=torch.long)


def _life(y, lengths):
    y = torch.as_tensor(y, dtype=torch.float32)
    if y.shape != lengths.shape or not torch.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Expected one positive lifetime per cell")
    return y


def _views(x, k):
    first = x[:, :min(k, 3)].mean(dim=1)
    recent = x[:, max(k - 5, 0):k].mean(dim=1)
    return torch.cat([x[:, k - 1], recent - first], dim=1)


def _neighbours(query, reference, life, exclude_self=False):
    x, lengths = query
    train, available = reference
    # Keep one slot free for leave-one-cell-out training.
    count = min(32, int((available == available.max()).sum()) - 1)
    if count < 2 or lengths.max() > available.max():
        raise ValueError("Need at least three training cells covering the longest prefix")
    running = torch.zeros(6, len(x), len(train), dtype=torch.float64)
    positions = torch.arange(len(x))
    features, targets, rows = [], [], []
    for k in range(1, int(lengths.max()) + 1):
        a = _views(x, k).transpose(0, 1)
        b = _views(train, k).transpose(0, 1)
        current = torch.cdist(a, b, compute_mode="use_mm_for_euclid_dist").square() / 30
        running[:3] += current[:3]
        running[3:] = 0.9 * running[3:] + 0.1 * current[3:]
        valid = lengths >= k
        dist = running[:, valid]
        dist[:3] /= k
        dist[:, :, available < k] = torch.inf
        if exclude_self:
            dist[:, torch.arange(int(valid.sum())), positions[valid]] = torch.inf

        # If fewer than half the references reach k, an infinite median gives
        # the available references equal distance scores. Missing ones stay masked.
        scale = dist.median(dim=2, keepdim=True).values.clamp_min(1e-12)
        scores = torch.log1p(dist / scale).masked_fill(dist.isinf(), torch.inf)
        nearest = scores.mean(dim=0).topk(count, largest=False).indices
        local = dist.gather(2, nearest[None].expand(6, -1, -1))
        relative = local / (local.amin(dim=-1, keepdim=True) + scale * 0.002)
        z = torch.cat([torch.log1p(local / scale), torch.log1p(relative)], dim=0)
        age = torch.full((*nearest.shape, 1), k / 100)
        features.append(torch.cat([z.permute(1, 2, 0).float(), age], dim=2))
        targets.append(life[nearest])
        rows.append(positions[valid] * 100 + k - 1)
    order = torch.cat(rows).argsort()
    return torch.cat(features)[order], torch.cat(targets)[order]


class NeighbourWeights(nn.Module):
    """Map prefix length to channel weights and the exponent on inverse lifetime."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 12), nn.Tanh(), nn.Linear(12, 13))

    def forward(self, z, lives):
        theta = self.net(z[:, :1, -1:])
        weights = nn.functional.softplus(theta[:, :, :12])
        logits = -(weights * z[:, :, :12]).sum(-1)
        if self.training:
            ignore = torch.rand_like(logits) < 0.22
            ignore[:, 0] &= ~ignore[:, 1]
            logits = logits.masked_fill(ignore, -1e6)
        power = theta[:, :, 12].sigmoid() * 1.5
        attention = (logits - power * lives.log()).softmax(dim=-1)
        return (attention * lives.log()).sum(dim=-1).exp()


@torch.no_grad()
def _predict(model, batch):
    model.eval()
    z, lives = batch
    return torch.cat([model(x, y) for x, y in zip(z.split(512), lives.split(512))])


def _train(pairs, labels, validation, truth):
    model = NeighbourWeights()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=0.01)
    best = float("inf")
    for epoch in range(81):
        if epoch:
            model.train()
            for _ in range(18):
                ids = torch.randint(len(labels), (128,))
                p = model(pairs[0][ids], pairs[1][ids])
                loss = ((p / labels[ids] - 1).square() + 0.025**2).sqrt().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        score = (_predict(model, validation) / truth - 1).abs().mean().item()
        if score < best:
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best, chosen = score, epoch
        if epoch >= chosen + 12:
            break
    model.load_state_dict(state)
    return model


def fit(train, val, seed, choice=None):
    """Return the model name, validation predictions and an EOL-free query function.

    Each split contains (curves, lifetimes, lengths). Only the stopping epoch
    varies by validation run. Outputs are flat arrays in cell and prefix order.
    """
    if choice not in (None, "retrieval"):
        raise ValueError("Expected the 'retrieval' model")
    reference = _curves(train[0], train[2])
    life = _life(train[1], reference[1])
    query = _curves(val[0], val[2])
    truth = _life(val[1], query[1])
    training = _neighbours(reference, reference, life, exclude_self=True)
    validation = _neighbours(query, reference, life)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        model = _train(training, life.repeat_interleave(reference[1]),
                       validation, truth.repeat_interleave(query[1]))

    def predict_query(x, lengths):
        pairs = _neighbours(_curves(x, lengths), reference, life)
        return _predict(model, pairs).numpy()

    return "retrieval", _predict(model, validation).numpy(), predict_query
