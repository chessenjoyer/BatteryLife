"""Fit prefix predictors on training cells, then freeze their validation choices."""
import numpy as np

from models import TraceProfiles
from models.FadeNet import fit_fade


EXPANDED_NAMES = ("Profile", "Retrieval", "Posterior", "CPMLP-adapted", "FadeNet")


def fit(train, val, seed, dataset, choices=None, fade_only=False):
    """Return choices, validation predictions and a label-free predictor for new cells.

    For fixed-split repeats, choices comes from the seed-2021 validation run.
    Each neural fit still chooses its own stopping epoch.
    """
    x, y, lengths = train
    xv, yv, lengths_v = val
    train_features = TraceProfiles.encode(x, lengths)
    val_features = TraceProfiles.encode(xv, lengths_v)
    fixed = choices or {}
    arm, val_fade, fade = fit_fade(train_features, y, val_features, yv, seed, fixed.get("FadeNet"))
    selected = {"FadeNet": arm}

    if fade_only:
        def run_fade(curves, observed):
            return fade(TraceProfiles.encode(curves, observed))[:, None]

        return selected, val_fade[:, None], run_fade

    from models import TraceCPFit, TracePosterior, TraceRetrieval

    pool = TraceProfiles.predict(train_features, y, val_features, seed, fixed.get("Profile"))
    truth = np.repeat(yv, lengths_v)
    profile = min(pool, key=lambda key: np.abs(pool[key] / truth - 1).mean())
    selected["Profile"] = profile
    predictions = [pool[profile]]
    predictors = []
    for name, module in (("Retrieval", TraceRetrieval), ("Posterior", TracePosterior),
                         ("CPMLP-adapted", TraceCPFit)):
        kwargs = {"dataset": dataset} if module is TraceCPFit else {}
        choice, pred, predict = module.fit(train, val, seed, fixed.get(name), **kwargs)
        selected[name] = choice
        predictions.append(pred)
        predictors.append(predict)

    def run(curves, observed):
        query = TraceProfiles.encode(curves, observed)
        profiles = TraceProfiles.predict(train_features, y, query, seed, profile)
        extra = [predict(curves, observed) for predict in predictors]
        return np.column_stack([profiles[profile], *extra, fade(query)])

    return selected, np.column_stack([*predictions, val_fade]), run
