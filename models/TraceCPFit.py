"""One training loop for the two CP controls and the adapted CPMLP."""

import copy
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch

from models import CPMLP, CPTransformer
from models.TraceCP import cp_predictions


ARMS = ("raw", "scaled", "log", "scaled_log")
LR = 5e-5

# Global batch, d_model, d_ff, e_layers, d_layers, dropout. The batch in
# assets/Selected_hyperparameters.md is per process for two training GPUs.
SETTINGS = {
    "MIX_large": (32, 32, 256, 12, 7, 0.0),
    "ZN-coin": (128, 64, 64, 5, 9, 0.1),
    "NAion": (128, 64, 32, 1, 9, 0.0),
    "CALB42": (8, 128, 128, 7, 9, 0.05),
    "CALB2021": (16, 32, 32, 12, 6, 0.1),
    "CALB2024": (16, 256, 128, 12, 6, 0.0),
}
TRANSFORMER_SETTINGS = {
    "MIX_large": (256, 256, 64, 1, 12, 0.0),
    "ZN-coin": (64, 64, 128, 1, 11, 0.0),
    "NAion": (32, 128, 128, 4, 9, 0.1),
    "CALB42": (128, 256, 256, 6, 7, 0.05),
    "CALB2021": (16, 64, 256, 9, 9, 0.1),
    "CALB2024": (8, 128, 256, 7, 6, 0.0),
}


def config(dataset, seed, model="CPMLP", learning_rate=LR):
    key = f"CALB{seed}" if dataset == "CALB" else dataset
    settings = {"CPMLP": SETTINGS, "CPTransformer": TRANSFORMER_SETTINGS}
    if key not in settings.get(model, {}):
        raise ValueError(f"No {model} configuration for {dataset}, seed {seed}")
    batch, width, ff, intra, inter, dropout = settings[model][key]
    split = dataset if dataset == "MIX_large" or seed == 2021 else f"{dataset}{seed}"
    return SimpleNamespace(batch_size=batch, d_model=width, d_ff=ff, e_layers=intra,
                           d_layers=inter, dropout=dropout, early_cycle_threshold=100,
                           charge_discharge_length=300, seq_len=1, output_num=1,
                           factor=3, n_heads=4, activation="relu", model=model,
                           seed=seed, dataset=split, learning_rate=learning_rate)


@contextmanager
def _precision(device):
    if device.type == "cpu":
        yield
        return
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _inputs(x, lengths, device):
    x = torch.as_tensor(x, device=device, dtype=torch.float32)
    n = np.asarray(lengths)
    if x.ndim != 4 or x.shape[1:] != (100, 3, 300) or not len(x):
        raise ValueError("Expected curves with shape (cells, 100, 3, 300)")
    if n.shape != (len(x),) or not np.issubdtype(n.dtype, np.integer) or not np.all((n > 0) & (n <= 100)):
        raise ValueError("Expected one integer length in [1, 100] per cell")
    return x, n


def _split(data, device):
    x, life, lengths = data
    x, n = _inputs(x, lengths, device)
    y = np.asarray(life, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Expected one positive, finite lifetime per cell")
    return x, y, n


def _train(cfg, train, val, arm, on_epoch=None):
    x, y, lengths = train
    vx, vy, vn = val
    device = x.device
    network = {"CPMLP": CPMLP, "CPTransformer": CPTransformer}[cfg.model]
    net = network.Model(cfg).to(device)
    steps = torch.arange(x.shape[1], device=device)
    positions = torch.nonzero(steps < torch.as_tensor(lengths, device=device)[:, None])
    log_target = arm in ("log", "scaled_log")
    labels = np.log(y) if log_target else y
    target = torch.as_tensor((labels - labels.mean()) / labels.std(), device=device, dtype=torch.float32)
    truth = np.repeat(vy, vn)

    # Fit channel statistics on observed training cycles only. Mask after scaling.
    scaled = arm in ("scaled", "scaled_log")
    if scaled:
        observed = x[positions[:, 0], positions[:, 1]]
        std, mean = torch.std_mean(observed, dim=(0, 2), correction=0, keepdim=True)
        std = std.clamp_min(1e-6)
        x = (x - mean) / std
        vx = (vx - mean) / std
        del observed

    def predict(curves, n):
        p = cp_predictions(net, curves, n, labels)
        return np.exp(p) if log_target else p

    def predict_query(curves, lengths):
        curves, n = _inputs(curves, lengths, device)
        with _precision(device):
            return predict((curves - mean) / std if scaled else curves, n)

    gpu = device.type == "cuda"
    opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, fused=gpu, capturable=gpu)
    size = min(cfg.batch_size, len(positions))
    ids = torch.empty(size, dtype=torch.long, device=device)

    def update():
        opt.zero_grad(set_to_none=True)
        cells, last = positions[ids].unbind(1)
        mask = steps <= last[:, None]
        curves = x[cells].masked_fill(~mask[:, :, None, None], 0)
        loss = torch.nn.functional.mse_loss(net(curves, mask).flatten(), target[cells])
        loss.backward()
        opt.step()

    best = np.inf
    history = []
    stale = updates = 0
    graph = None
    for epoch in range(1, 101):
        net.train()
        order = torch.randperm(len(positions), device=device)
        for batch in order[:len(order) // size * size].split(size):
            ids.copy_(batch)
            if not gpu or updates < 5:
                update()
            else:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        update()
                graph.replay()
            updates += 1
        net.eval()
        p = predict(vx, vn)
        mape = np.mean(np.abs(p - truth) / truth)
        if not np.isfinite(mape):
            raise FloatingPointError(f"Nonfinite {cfg.model} validation error for {arm}")
        history.append(float(mape))
        if mape <= best:
            best, stale = mape, 0
            best_epoch = epoch
            state = copy.deepcopy(net.state_dict())
            best_pred = p
        elif epoch > 5:
            stale += 1
        if on_epoch is not None:
            if on_epoch(epoch, net, p):
                break
        elif stale == 5:
            break
    net.load_state_dict(state)
    return net, history, best_epoch, best_pred, predict_query


def _fit_arm(cfg, train, val, arm):
    _, history, epoch, pred, query = _train(cfg, train, val, arm)
    return history[epoch - 1], arm, pred, query


def fit_reference(cfg, train, val, *, on_epoch=None):
    """Fit a raw control. An optional validation callback controls when to stop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = _split(train, device), _split(val, device)
    if np.ptp(train[1]) == 0:
        raise ValueError("Training lifetimes must vary")
    torch.manual_seed(cfg.seed)
    with _precision(device):
        net, history, epoch, _, _ = _train(cfg, train, val, "raw", on_epoch)
    return net.cpu(), history, epoch


def fit(train, val, seed, choice=None, *, dataset="ZN-coin"):
    """Return the chosen transform, validation predictions and predict_query(x, lengths).

    Each split contains curves, one lifetime per cell and observed cycle counts.
    Supply the choice from seed 2021 when fitting other seeds on MIX_large.
    Each epoch is scored in cycles on this run's validation set.
    """
    if choice is not None and choice not in ARMS:
        raise ValueError(f"Expected a CPMLP transform from {ARMS}")
    cfg = config(dataset, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = _split(train, device), _split(val, device)
    if np.ptp(train[1]) == 0:
        raise ValueError("Training lifetimes must vary")

    def candidate(arm):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        return _fit_arm(cfg, train, val, arm)

    arms = ARMS if choice is None else (choice,)
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), _precision(device):
        _, selected, pred, query = min(map(candidate, arms), key=lambda row: row[0])
    return selected, pred, query
