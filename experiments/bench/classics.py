"""GFSC v16 classical comparators on a fixed outer station or spatial block.

All predictors use simultaneous visible readings. KNN tunes k by validation
leave-one-visible-site-out MAE. The v16 settings apply to both split types.
Outputs always use sorted station-major, then chronological test-hour order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

import reference
import trees


METHODS = ("Nearest", "KNN", "RBF", "Kriging", "RandomForest", "ExtraTrees", "XGBoost")
K_VALUES = (3, 4, 6, 8)
SMOOTH = 0.1


def _knn(distance, observed, k):
    """Inputs Q x S and S x T. Equidistant stations retain ascending station ID."""
    ids = np.argsort(distance, axis=1, kind="stable")[:, :k]
    weights = 1.0 / np.take_along_axis(distance, ids, axis=1)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("qs,qst->qt", weights, observed[ids], dtype=np.float64)


def _rbf(visible, query, z):
    """Linear scipy.interpolate.Rbf with smooth=0.1, solving all hours at once."""
    gram = cdist(visible, visible)
    gram[np.diag_indices(len(visible))] -= SMOOTH
    return cdist(query, visible) @ np.linalg.solve(gram, z)


def _spherical(h, psill, span, nugget):
    # Keep the fitted polynomial's arithmetic order. Tiny rounding changes
    # can lead the nonlinear least-squares solver to a different local fit.
    a = max(float(span), np.finfo(float).eps)
    out = np.full_like(h, psill+nugget, dtype=float)
    sub = h[h <= a]
    out[h <= a] = psill * ((3.*sub)/(2.*a) - (sub**3.)/(2.*a**3.)) + nugget
    return out


def _kriging(visible, query, z):
    """Ordinary kriging, spherical semivariogram refitted per hour with SciPy.

    Six equal-width distance bins, unweighted soft-L1 fit to empirical bin
    means, free partial sill/range/nugget, matching the v16 PyKrige settings.
    All queries for one hour share one fit. A spatially constant hour has a
    unique constant prediction. Never silently substitute a different model.
    """
    n, t = z.shape
    within = cdist(visible, visible)
    across = cdist(visible, query)
    i, j = np.triu_indices(n, 1)
    h = within[i, j]
    if h.min() <= 0 or h.min() == h.max():
        raise ValueError("Kriging needs distinct visible locations and lags")
    bins = np.linspace(h.min(), h.max(), 7)
    labels = np.searchsorted(bins[1:-1], h, side="right")
    groups = [labels == index for index in np.unique(labels)]
    lag = np.array([h[take].mean() for take in groups])
    pair_gamma = 0.5 * (z[i] - z[j])**2
    out = np.empty((len(query), t), dtype=np.float64)
    matrix = np.ones((n+1, n+1))
    matrix[-1, -1] = 0.
    rhs = np.ones((n+1, len(query)))
    constant = 0
    for a in range(t):
        if np.ptp(z[:, a]) == 0:
            out[:, a] = z[0, a]
            constant += 1
            continue
        g = np.array([pair_gamma[take, a].mean() for take in groups])
        fit = least_squares(
            lambda p: _spherical(lag, *p) - g,
            [np.ptp(g), lag.max()/4, g.min()],
            bounds=([0., 0., 0.], [10*g.max(), lag.max(), g.max()]),
            loss="soft_l1",
        )
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(f"Spherical variogram fit failed at test offset {a}: {fit.message}")
        matrix[:n, :n] = _spherical(within, *fit.x)
        np.fill_diagonal(matrix, 0.)
        rhs[:n] = _spherical(across, *fit.x)
        weights = np.linalg.solve(matrix, rhs)[:n]
        if not np.allclose(weights.sum(axis=0), 1., atol=1e-7, rtol=0):
            raise ArithmeticError("Ordinary kriging weights do not sum to one")
        out[:, a] = z[:, a] @ weights
    return out, constant


def _tree_predict(name, base, pol, pos, ids, held, train, test, z, seed, jobs, quick):
    """RF, ExtraTrees and XGBoost share the exact same eight-neighbour features."""
    if name == "XGBoost":
        from xgboost import XGBRegressor
        params = dict(objective="reg:squarederror", n_estimators=2 if quick else 400,
                      max_depth=6, learning_rate=0.03, subsample=0.8,
                      colsample_bytree=0.8, reg_lambda=1.0)
        estimator = XGBRegressor
    else:
        from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
        params = dict(n_estimators=2 if quick else trees.N_TREES,
                      max_features=0.7, min_samples_leaf=2)
        estimator = RandomForestRegressor if name == "RandomForest" else ExtraTreesRegressor
    if quick:
        train = train[:8]
    folder = Path(base) / pol
    coords = np.load(folder / "coord_img.npy", allow_pickle=False)
    cov = np.load(folder / "cov_img_full.npy", allow_pickle=False, mmap_mode="r")
    if (coords.shape != (*cov.shape[2:], 2) or cov.ndim != 4 or cov.shape[0] != len(z)):
        raise ValueError("Tree model coordinates or covariates have invalid shape")
    x = trees._features(pos, ids, z[train], ids, train, coords, cov)
    q = trees._features(pos, ids, z[test], held, test, coords, cov)
    model = estimator(**params, n_jobs=jobs, random_state=seed)
    model.fit(x, z[train].ravel())
    pred = np.asarray(model.predict(q), dtype=np.float64).reshape(len(test), len(held)).T
    return pred, dict(**params, k=trees.K, seed=seed, train_hours=len(train))


def predict(name, base, pol, outer, *, seed, jobs, quick=False):
    """Return unstandardized held-out concentration predictions and JSON settings."""
    if name not in METHODS:
        raise ValueError(f"Unknown comparator {name!r}")
    pos, raw, _, train, val, test = reference._inputs(base, pol)
    held = np.asarray(outer)
    if (held.ndim != 1 or held.dtype.kind not in "iu" or not len(held)
            or len(np.unique(held)) != len(held) or (held < 0).any()
            or (held >= len(pos)).any() or len(pos)-len(held) <= max(K_VALUES)):
        raise ValueError("Invalid comparator holdout")
    held = np.sort(held)
    ids = np.setdiff1d(np.arange(len(pos)), held)
    visible, query = pos[ids], pos[held]
    # Only gather visible stations, even when constructing train/validation data.
    obs = np.ascontiguousarray(raw[:, visible[:, 0], visible[:, 1]], dtype=np.float32)
    if not np.isfinite(obs).all():
        raise ValueError("Missing visible station values")
    mu, sd = float(obs[train].mean()), float(obs[train].std())
    if sd < 1e-8:
        sd = 1.0
    z = (obs - mu) / sd
    dist = reference._distance(query, visible)
    settings = {}
    if name == "Nearest":
        result = obs[test].T[dist.argmin(axis=1)].astype(np.float64)
        settings["ties"] = "smallest_station_id"
    elif name == "KNN":
        d = reference._distance(visible, visible)
        np.fill_diagonal(d, np.inf)
        scores = {k: float(np.abs(_knn(d, z[val].T, k) - z[val].T).mean())*sd
                  for k in K_VALUES}
        k = min(scores, key=scores.get)
        result = _knn(dist, z[test].T, k)*sd + mu
        settings = dict(k=k, validation_mae={str(k): v for k, v in scores.items()},
                        weights="inverse distance", ties="smallest_station_id")
    elif name == "RBF":
        result = _rbf(visible, query, z[test].T.astype(float))*sd + mu
        settings = dict(function="linear", smooth=SMOOTH)
    elif name == "Kriging":
        values, constant = _kriging(visible, query, z[test].T.astype(float))
        result = values*sd + mu
        settings = dict(variogram="spherical", nlags=6, estimator="scipy soft_l1",
                        refit="each hour", constant_hours=constant)
    else:
        pred, settings = _tree_predict(name, base, pol, pos, ids, held, train, test,
                                       z, int(seed), jobs, quick)
        result = pred*sd + mu
    if result.shape != (len(held), 108) or not np.isfinite(result).all():
        raise ValueError(f"{name} generated malformed predictions")
    return np.asarray(result, dtype=np.float64).ravel(), settings
