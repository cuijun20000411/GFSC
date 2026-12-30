"""Shared feature construction for the three tree baselines."""
import numpy as np

K = 8
N_TREES = 300


def _features(positions, visible, observed, targets, hours, coords, covariates):
    """Return rows ordered by hour then target, built without target readings.

    observed has shape (len(hours), len(visible)) in fold-standardized units.
    For a training target the known-site set excludes that target as well.
    """
    h, w = coords.shape[:2]
    diagonal = max(float(np.hypot(h - 1, w - 1)), 1.0)
    width = 2*K + 5 + 2 + covariates.shape[1]
    x = np.empty((len(hours), len(targets), width), dtype=np.float32)
    for j, target in enumerate(targets):
        row, col = positions[target]
        use = visible != target
        delta = positions[visible[use]].astype(np.float32) - positions[target].astype(np.float32)
        distance = np.linalg.norm(delta, axis=1)
        if len(distance) < K or (distance <= 0).any():
            raise ValueError("Tree baselines require eight distinct non-target stations")
        nearest = np.argsort(distance, kind="stable")[:K]
        known = np.ascontiguousarray(observed[:, use])
        weight = 1.0 / distance
        x[:, j, :K] = known[:, nearest]
        x[:, j, K:2*K] = distance[nearest] / diagonal
        x[:, j, 2*K] = (known * weight).sum(1) / weight.sum()
        x[:, j, 2*K+1] = known.mean(1)
        x[:, j, 2*K+2] = known.std(1)
        x[:, j, 2*K+3] = known.min(1)
        x[:, j, 2*K+4] = known.max(1)
        x[:, j, 2*K+5:2*K+7] = coords[row, col]
        x[:, j, 2*K+7:] = covariates[hours, :, row, col]
    if not np.isfinite(x).all():
        raise ValueError("Non-finite tree features")
    return x.reshape(-1, width)
