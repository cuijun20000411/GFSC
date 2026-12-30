"""Deterministic, coordinate-only inner holdouts for the 55-station study.

Distances are Euclidean in grid cells. Station IDs index rows in
station_positions.npy. Distances in the plan follow the corresponding ID
list, so an individual station's nearest-visible distance is auditable.
"""
from __future__ import annotations


import numpy as np


def _outer_ids(outer):
    try:
        ids = list(outer)
    except TypeError as exc:
        raise ValueError("Expected an iterable of outer station IDs") from exc
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           or not 0 <= i < 55 for i in ids):
        raise ValueError("Station IDs must be integers in 0..54")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate outer station ID")
    # Equal outer/inner counts, pairwise distances and at least two fit sites.
    if len(ids) < 2 or 55 - 2 * len(ids) < 2:
        raise ValueError("Expected 2..26 stations per spatial block")
    return sorted(map(int, ids))


def make_plan(positions, outer):
    """Select one fixed, station-centred pseudo-gap for a given outer fold.

    Every remaining station is a candidate centre. Its k closest stations
    (including itself) form the inner region, with k = outer holdout size.
    Rank candidates using the mean of two dimensionless discrepancies:

    * Wasserstein-1 distance between the two nearest-visible distributions,
      divided by the outer region's mean nearest-visible distance.
    * Absolute difference in mean within-region pair distance, divided by
      the outer region's mean pair distance.

    Neighbour and score ties are resolved by ascending station ID. Only
    coordinates and outer membership are used. Exclude outer + inner from
    the selection fit and scaler, then restore inner for the outer refit.
    """
    pos = np.asarray(positions)
    if pos.shape != (55, 2) or pos.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric 55 by 2 array of row/column positions")
    pos = pos.astype(np.float64)
    if (not np.isfinite(pos).all() or (pos < 0).any()
            or not np.equal(pos, np.floor(pos)).all()
            or len(np.unique(pos, axis=0)) != 55):
        raise ValueError("Expected 55 distinct, finite non-negative grid cells")
    out = np.array(_outer_ids(outer), dtype=np.int64)
    visible = np.setdiff1d(np.arange(55), out)
    size = len(out)
    dr, dc = (pos[:, None, :] - pos[None, :, :]).transpose(2, 0, 1)
    distance = np.hypot(dr, dc)
    upper = np.triu_indices(size, k=1)

    def profile(held, seen):
        nearest = distance[np.ix_(held, seen)].min(axis=1)
        pair_mean = float(distance[held[upper[0]], held[upper[1]]].mean())
        return nearest, pair_mean

    out_dist, out_pair = profile(out, visible)
    target = np.sort(out_dist)
    best = None
    for centre in visible:
        order = np.lexsort((visible, distance[centre, visible]))
        inner = np.sort(visible[order[:size]])
        fit = np.setdiff1d(visible, inner)
        inner_dist, inner_pair = profile(inner, fit)
        gap = float(np.mean(np.abs(np.sort(inner_dist) - target)) / target.mean())
        compactness = abs(inner_pair - out_pair) / out_pair
        score = 0.5 * (gap + compactness)
        if best is None or score < best["score"]:
            best = dict(
                n_outer=size, n_inner=size, n_fit=len(fit),
                outer=out.tolist(), inner=inner.tolist(), fit=fit.tolist(),
                outer_nearest=out_dist.tolist(), inner_nearest=inner_dist.tolist(),
                outer_pair_mean=out_pair, inner_pair_mean=inner_pair,
                centre=int(centre), candidate_centres=len(visible),
                nearest_discrepancy=gap, compactness_discrepancy=compactness,
                score=score,
                units="grid cells",
                rule="k nearest non-outer stations including centre, ties by lower ID",
                visibility="outer nearest to fit+inner, inner nearest to fit, in station list order",
                objective="0.5*(W1(nearest)/mean(outer_nearest) + abs(inner_pair_mean/outer_pair_mean-1))",
            )
    if best is None or not np.isfinite(best["score"]):
        raise ValueError("Unable to form a finite inner spatial split")
    return best


