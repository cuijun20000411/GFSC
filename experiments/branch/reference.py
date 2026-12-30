"""Independent same-hour IDW for held-out scoring and all-station maps."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


POWERS = (1.0, 1.5, 2.0)
SHAPE = (27, 37)


def _inputs(data_dir, pollutant):
    root = Path(data_dir) / pollutant
    pos = np.load(root / "station_positions.npy")
    y = np.load(root / "conc_img_raw.npy", mmap_mode="r")
    hours = np.load(root / "valid_time_indices.npy")
    # Read the split generated locally by raw_data.py in the prepared cache.
    split = np.load(root / "time_splits.npy", allow_pickle=True).item()
    train, val, test = [np.asarray(split[k]) for k in ("train", "val", "test")]
    if (list(map(len, (train, val, test))) != [504, 108, 108]
            or not np.array_equal(np.r_[train, val, test], np.arange(720))
            or y.ndim != 3 or y.shape[0] != 720
            or pos.shape != (55, 2) or len(np.unique(pos, axis=0)) != 55
            or pos.dtype.kind not in "iu" or np.any(pos < 0) or np.any(pos >= y.shape[1:])
            or hours.shape != (720,) or not np.all(np.diff(hours) > 0)):
        raise ValueError("Expected 55 unique stations and 504/108/108 ordered hours.")
    return pos, y, hours, train, val, test


def _distance(a, b):
    # Reproduce the precision of the original IDW reference.
    diff = a.astype(np.float32)[:, None, :] - b.astype(np.float32)[None, :, :]
    return np.linalg.norm(diff, axis=2).astype(np.float64)


def _idw(visible, obs, query, train, val, test):
    """Use only visible sites. The query array contains coordinates, never labels."""
    obs = np.ascontiguousarray(obs, dtype=np.float32)
    if not np.isfinite(obs).all():
        raise ValueError("Incomplete visible station records.")
    mu, sd = float(obs[train].mean()), float(obs[train].std())
    if sd < 1e-8:
        sd = 1.0
    z = ((obs - mu) / sd).astype(np.float32)

    # Each visible site takes its turn as a validation target. Its own weight is zero.
    d = _distance(visible, visible)
    np.fill_diagonal(d, np.inf)
    v = z[val].T
    errors = []
    for power in POWERS:
        w = 1.0 / np.power(d, power)
        errors.append(np.mean(np.abs((w @ v) / w.sum(axis=1, keepdims=True) - v)))
    power = POWERS[int(np.argmin(errors))]
    d = _distance(query, visible)
    if (d <= 0).any():
        raise ValueError("IDW queries must exclude all visible sites.")
    w = 1.0 / np.power(d, power)
    pred = (w @ z[test].T) / w.sum(axis=1, keepdims=True)
    return pred.astype(np.float32).astype(np.float64) * sd + mu, power


def baseline(data_dir: Path, pollutant: str, holdout: list[int]) -> pd.DataFrame:
    """Return paired test rows for one fold, excluding all its sites from interpolation."""
    pos, y, hours, train, val, test = _inputs(data_dir, pollutant)
    h = np.asarray(holdout)
    if (h.ndim != 1 or not 1 <= h.size <= 50 or h.dtype.kind not in "iu"
            or len(np.unique(h)) != h.size or np.any((h < 0) | (h >= 55))):
        raise ValueError("Invalid outer holdout.")
    h = np.sort(h)
    visible = pos[np.setdiff1d(np.arange(55), h)]
    obs = y[:, visible[:, 0], visible[:, 1]]
    pred, power = _idw(visible, obs, pos[h], train, val, test)
    truth = y[test[:, None], pos[h, 0], pos[h, 1]].T
    if not np.isfinite(truth).all():
        raise ValueError("Missing test target.")
    return pd.DataFrame(dict(station=np.repeat(h, len(test)), time_idx=np.tile(hours[test], len(h)),
                             true=truth.astype(float).ravel(), IDW=pred.ravel(), power=power))


def full_map(data_dir: Path, pollutant: str) -> tuple[np.ndarray, float]:
    """Fit one power with all 55 sites and return 108 unclipped, unpadded fields."""
    pos, y, _, train, val, test = _inputs(data_dir, pollutant)
    if np.any(np.array(y.shape[1:]) < SHAPE) or np.any(pos >= SHAPE):
        raise ValueError("Expected a 27 by 37 study area.")
    mask_file = Path(data_dir) / pollutant / "valid_grid_mask.npy"
    if mask_file.exists():
        mask = np.load(mask_file)
        if (mask.shape != y.shape[1:] or np.count_nonzero(mask) != np.prod(SHAPE)
                or not mask[:SHAPE[0], :SHAPE[1]].all()):
            raise ValueError("Valid cells are not aligned with the 27 by 37 study area.")
    missing = np.ones(SHAPE, dtype=bool)
    missing[tuple(pos.T)] = False
    obs = y[:, pos[:, 0], pos[:, 1]]
    pred, power = _idw(pos, obs, np.argwhere(missing), train, val, test)
    fields = np.empty((len(test), *SHAPE), dtype=np.float64)
    fields[:, missing] = pred.T
    fields[:, pos[:, 0], pos[:, 1]] = obs[test]
    return fields, power
