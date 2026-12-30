"""Training-only numerical feature audit. Does not infer channel semantics."""
import numpy as np
import pandas as pd

TOL = 1e-6
GROUPS = ("dynamic_spatial", "static_spatial", "global_temporal", "constant")


def _classify(values, dtype):
    temporal = np.nanstd(values, axis=0, dtype=dtype).mean(axis=1)
    spatial = np.nanstd(values, axis=2, dtype=dtype).mean(axis=0)
    names = [GROUPS[int(t <= TOL) + 2 * int(s <= TOL)] for t, s in zip(temporal, spatial)]
    return temporal, spatial, names


def classify(cov, grid_positions, valid, train, grouping):
    """Classify channels on 64 equally spaced training snapshots."""
    if grouping not in ("legacy32","float64"):
        raise ValueError("Unsupported grouping")
    if len(train)!=504 or not np.array_equal(train, np.arange(504)):
        raise ValueError("Unexpected training range")
    dim = cov.shape[1]
    selected = train[np.linspace(0, len(train)-1, 64, dtype=np.int64)]
    values = np.asarray(cov[selected], dtype=np.float32)
    rc = np.asarray(grid_positions)
    if rc.shape!=(999,2) or rc.dtype.kind not in "iu":
        raise ValueError("Expected 999 grid id positions")
    slots = np.ravel_multi_index(rc.T, valid.shape)
    if not np.array_equal(np.sort(slots),np.flatnonzero(valid.ravel())):
        raise ValueError("Grid ID lookup does not cover valid cells")
    flat = values.reshape(len(selected),dim,-1)
    legacy = np.zeros((len(selected),dim,1024),dtype=np.float32)
    legacy[:, :, :999] = flat[:, :, slots]
    values = legacy[:, :, np.arange(1024) < 999]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite inputs in training covariate sample")
    # In float32 reductions even constant spatial slices can have SD > 1e-6.
    # Keep both calculations so the differences can be audited directly.
    t64, s64, names64 = _classify(values, np.float64)
    t32, s32, names32 = _classify(values, np.float32)
    ts, ss, names = (t32, s32, names32) if grouping == "legacy32" else (t64, s64, names64)
    audit = pd.DataFrame(dict(channel_index=np.arange(dim), temporal_std=ts, spatial_std=ss,
                              auto_group=names, legacy_temporal_std=t32, legacy_spatial_std=s32,
                              legacy_group=names32, float64_temporal_std=t64,
                              float64_spatial_std=s64, float64_group=names64))
    return audit, selected


