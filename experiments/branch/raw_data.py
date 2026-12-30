"""Prepare the 27 x 37 study grid from native sparse arrays."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CELLS, STATIONS, HOURS = 999, 55, 720
FEATURES = {"no2": 39, "o3": 39, "pm25": 40}
SPLITS = {"train": np.arange(504), "val": np.arange(504, 612), "test": np.arange(612, 720)}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sources(raw_root, pollutants, grid_csv, stations_csv):
    root = Path(raw_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Raw data directory missing {root}")
    files = {}
    for name in pollutants:
        p = str(name).strip().lower().replace("pm2_5", "pm25")
        _check(p in FEATURES and p + "_label" not in files, f"Unsupported or duplicate pollutant {name}")
        aliases = ("pm2_5", "pm25") if p == "pm25" else (p,)
        for kind in ("label", "features"):
            # Only these exact filenames are eligible. Never glob for label files.
            paths = [root / d / f"{prefix}_{kind}.npy" for d in aliases for prefix in aliases]
            paths += [root / f"{prefix}_{kind}.npy" for prefix in aliases]
            found = [x for x in paths if x.is_file()]
            if not found:
                raise FileNotFoundError(f"Missing {kind} array for {p}. Expected e.g. {paths[0]}.")
            _check(len(found) == 1, f"{p} has more than one {kind} file. Provide only one version {found}")
            target = found[0].resolve()
            _check(not target.name.lower().endswith("_ss_label.npy"), f"Rejecting a dense pseudo-label as a station observation {target}")
            files[p + "_" + kind] = target
    _check(files, "Select at least one pollutant.")
    if stations_csv is not None:
        files["stations"] = Path(stations_csv).expanduser().resolve()
    elif (root / "grid_label.csv").is_file():
        files["stations"] = root / "grid_label.csv"
    if grid_csv is not None:
        files["grid"] = Path(grid_csv).expanduser().resolve()
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found {path}")
    return files


def input_hashes(raw_root, pollutants, *, grid_csv=None, stations_csv=None):
    """Map absolute input paths to SHA-256, including optional coordinate CSVs."""
    return {str(v): _hash(v) for v in _sources(raw_root, pollutants, grid_csv, stations_csv).values()}


def _read_csv(path, **kw):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding, **kw)
        except UnicodeDecodeError:
            if encoding == "gb18030":
                raise ValueError(f"Cannot decode {path}. Convert to UTF-8.")


def _integers(col, source):
    x = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64)
    _check(np.isfinite(x).all() and np.all(x == np.floor(x)) and np.all(abs(x) <= CELLS),
           f"{source} requires finite integer grid IDs within range.")
    return x.astype(np.int64)


def _station_csv(path):
    table = _read_csv(path, header=None, dtype=str)
    headers = [str(v).strip().lower().replace(" ", "_") for v in table.iloc[0]]
    named = [k for k, name in enumerate(headers) if name in
             ("grid_id", "gridid", "grid_index", "grid_idx", "station_grid_idx", "网格编号", "格网编号")]
    _check(len(named) <= 1, f"{path} has several grid ID columns. Provide a single grid_id column.")
    k = named[0] if named else min(1, table.shape[1]-1)
    col = table.iloc[:, k].dropna()
    numeric_header = (len(col) == STATIONS+1 and (
                      headers == [str(j) for j in range(len(headers))]
                      or (len(headers) >= 2 and headers[0] in ("nan","index","unnamed:_0")
                          and headers[1] in ("0","1"))))
    if named or numeric_header or (len(col) and pd.isna(pd.to_numeric(col.iloc[0], errors="coerce"))):
        col = table.iloc[1:, k].dropna()
    values = _integers(col, path)
    _check(len(values) == STATIONS and len(np.unique(values)) == STATIONS,
           f"{path}, column {k+1} needs 55 unique station IDs. Found {len(values)} rows and "
           f"{len(np.unique(values))} unique IDs. Provide a single grid_id column.")
    return np.sort(values), k+1


def _stations(path, labels):
    # Compare both indexing conventions with the actual support in every requested label.
    # Unknown/dense values outside the station set are never accepted as observations.
    finite, active = {}, {}
    for p, y in labels.items():
        _check(not np.isinf(y).any(), f"{p} labels contain infinity. Check missing values.")
        finite[p] = np.flatnonzero(np.isfinite(y).any(axis=0))
        active[p] = np.flatnonzero((np.isfinite(y) & (y != 0)).any(axis=0))
    if path is None:
        ids = next(iter(finite.values()))
        _check(len(ids) == STATIONS and all(np.array_equal(finite[p], ids) and
               np.array_equal(active[p], ids) for p in labels),
               "Without grid_label.csv, all pollutants must share 55 station columns, each with a nonzero reading, "
               "and all other columns must be NaN. For zero padding provide the station CSV.")
        return ids, {"source": "sparse_label_columns", "index_base": 0}
    values, col = _station_csv(path)
    matches = []
    for base in (0, 1):
        ids = values - base
        if ids.min() >= 0 and ids.max() < CELLS and all(
                np.isin(ids, finite[p]).all() and np.isin(active[p], ids).all() for p in labels):
            matches.append((base, ids))
    support = {p: [len(finite[p]), len(active[p])] for p in labels}
    _check(len(matches) == 1,
           f"{path} matches {len(matches)} zero/one-based station assignments, expected exactly one. "
           f"Counts [finite columns, nonzero columns] {support}. Check station IDs and missing values.")
    base, ids = matches[0]
    return ids, {"source": str(path), "column_1based": col, "index_base": base,
                 "finite_and_nonzero_column_counts": support}


def _layouts(grid_path):
    ids = np.arange(CELLS)
    rc32 = np.column_stack(np.divmod(ids, 32))
    if grid_path is None:
        rc37 = np.column_stack(np.divmod(ids, 37))
        source = "row-major grid, divmod(grid_id,37)"
    else:
        table = _read_csv(grid_path)
        table.columns = [str(c).strip().lower() for c in table.columns]
        _check(len(table) == CELLS and {"grid_id", "row", "col"}.issubset(table.columns),
               "The grid table needs 999 rows and zero-based grid_id,row,col.")
        g, r, c = [_integers(table[key], grid_path) for key in ("grid_id", "row", "col")]
        _check(np.array_equal(np.sort(g), ids), "Expected grid_id 0 to 998 exactly once each.")
        rc37 = np.column_stack((r, c))[np.argsort(g)]
        _check(r.min() == c.min() == 0 and r.max() < 27 and c.max() < 37 and
               len(np.unique(rc37, axis=0)) == CELLS,
               "The grid coordinates must uniquely cover the 27 by 37 area and start at zero.")
        source = "provided grid_id,row,col: " + str(grid_path)
    return {"grid32": (32, rc32, "legacy: divmod(grid_id,32)"), "grid37": (40, rc37, source)}


def _array(path):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    _check(a.dtype.kind in "iuf", f"{path} must contain real numbers.")
    return a


def _standardize(x, times, ids, y, p):
    # Fit on unpadded training cells only. Concentration scaling belongs inside each fold.
    n = len(SPLITS["train"])
    train = np.asarray(x[times[:n]], dtype=np.float64)
    # Direct target copies at observed sites would expose each hidden target to the model.
    # A match check cannot replace a provenance audit of interpolated or derived features.
    if np.ptp(y[:n]) > 0:
        copied = np.all(train[:, ids].astype(np.float32) == y[:n, :, None], axis=(0, 1))
        _check(not copied.any(), f"{p} channels {np.flatnonzero(copied).tolist()} exactly copy the training targets. "
               "Check feature provenance for leakage.")
    constant = np.ptp(train, axis=(0, 1)) == 0
    mean = train.mean(axis=(0, 1))
    mean[constant] = train[0, 0, constant]
    std = train.std(axis=(0, 1))
    scale = np.where(constant | (std == 0), 1., std)
    del train
    out = np.empty((HOURS, x.shape[-1], CELLS), dtype=np.float32)
    for start in range(0, HOURS, 24):
        block = slice(start, start+24)
        out[block] = ((x[times[block]] - mean) / scale).transpose(0, 2, 1)
    _check(np.isfinite(out).all(), f"{p} features contain nonfinite values in valid hours.")
    return out, {"train_mean": mean.tolist(), "train_scale": scale.tolist(),
                 "constant_train_channels": np.flatnonzero(constant).tolist()}


def _write(folder, width, rc, ids, x, y, times):
    folder.mkdir(parents=True, exist_ok=False)
    rows, cols = rc.T
    pos = rc[ids]
    mask = np.zeros((32, width), dtype=np.float32)
    mask[rows, cols] = 1
    coords = np.indices(mask.shape, dtype=np.float32).transpose(1, 2, 0) / np.float32(width-1)
    conc = np.full((HOURS, *mask.shape), np.nan, dtype=np.float32)
    conc[:, pos[:, 0], pos[:, 1]] = y
    _check(np.isfinite(conc).sum() == HOURS*STATIONS and mask.sum() == CELLS, f"Invalid station or grid mask in {folder}")
    np.testing.assert_array_equal(conc[:, pos[:, 0], pos[:, 1]], y)
    arrays = dict(station_positions=pos, grid_positions=rc.astype(np.int64), coord_img=coords, valid_grid_mask=mask,
                  valid_time_indices=times, conc_img_raw=conc, time_splits=SPLITS)
    for name, value in arrays.items():
        np.save(folder / (name + ".npy"), value, allow_pickle=(name == "time_splits"))
    path = folder / "cov_img_full.npy"
    cov = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(*x.shape[:2], *mask.shape))
    for start in range(0, HOURS, 24):
        block = slice(start, start+24)
        cov[block] = 0
        cov[block, :, rows, cols] = x[block]
        _check(np.array_equal(cov[block, :, rows, cols], x[block]), f"Covariate position check failed in {folder}")
    cov.flush()
    del cov


def prepare(raw_root: Path, output: Path, pollutants: list[str], *, grid_csv=None, stations_csv=None):
    """Build fresh arrays in an empty folder. Return and persist the input/output audit."""
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use an empty preprocessing directory. Found existing files in {output}")
    files = _sources(raw_root, pollutants, grid_csv, stations_csv)
    hashes = {str(path): _hash(path) for path in files.values()}
    labels, features = {}, {}
    for p in FEATURES:
        if p + "_label" not in files:
            continue
        y, x = _array(files[p + "_label"]), _array(files[p + "_features"])
        _check(y.ndim == 2 and y.shape[1] == CELLS and x.shape == (*y.shape, FEATURES[p]),
               f"{p} needs labels (T,999) and features (T,999,{FEATURES[p]}). Got {y.shape} and {x.shape}.")
        labels[p], features[p] = y, x
    ids, station_info = _stations(files.get("stations"), labels)
    layouts = {"grid37":_layouts(files.get("grid"))["grid37"]}
    audit = {"input_hashes": hashes, "station_grid_ids": ids.tolist(), "station_table": station_info,
             "station_order": "ascending zero-based grid_id", "dense_ss_label_used": False,
             "time_rule": "chronological complete station hours; first 504 train, next 108 validation, last 108 test",
             "split_counts": {k: len(v) for k, v in SPLITS.items()}, "pollutants": {},
             "layouts": {key: {"canvas": [32, width], "source": source, "station_positions": rc[ids].tolist(),
                               "valid_cells": CELLS, "coordinate_divisor": width-1}
                         for key, (width, rc, source) in layouts.items()},
             "adjacency": {}}
    original_times = None
    for p, label in labels.items():
        times = np.flatnonzero(np.isfinite(label[:, ids]).all(axis=1))
        _check(len(times) == HOURS, f"{p} contains {len(times)} complete hours out of {len(label)}. Expected 720. "
               "Check the month, missing values and station IDs. No imputation or truncation is applied.")
        if original_times is not None:
            _check(np.array_equal(times, original_times) and len(label) == len(next(iter(labels.values()))),
                   f"{p} has a different valid time axis from the other pollutants.")
        original_times = times
        audit["pollutants"][p] = {"original_hours": len(label), "features_shape": list(features[p].shape),
                                  "valid_time_indices": times.tolist()}
    output.mkdir(exist_ok=True, parents=True)
    for p, label in labels.items():
        times = original_times
        y = label[np.ix_(times, ids)].astype(np.float32)
        x, scaling = _standardize(features[p], times, ids, y, p)
        audit["pollutants"][p].update(scaling)
        for key, (width, rc, _) in layouts.items():
            _write(output / key / p, width, rc, ids, x, y, times)
        del x
        print(f"{p}: 55 stations, 999 cells, {FEATURES[p]} channels, 504/108/108, grid37 ready", flush=True)
    audit["output_hashes"] = {path.relative_to(output).as_posix(): _hash(path)
                              for path in sorted(output.glob("grid*/*/*.npy"))}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False)
                                        + "\n", encoding="utf-8")
    return audit
