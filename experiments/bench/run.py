"""Fit up to fifteen baselines for spatial block and leave-one-station-out validation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "branch")]
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd

import classics
import fit
import fusion_final_strict as fusion
import legacy
import neural_fit
import raw_data
import recent
import reference
import rh4_final_strict_light as core
import shared
import train as hm

BASELINES = (
    "IDW", "KNN", "Kriging", "RBF", "Nearest", "SpatialMean",
    "ExtraTrees", "RandomForest", "XGBoost", "NeighborTransformer",
    "BSA_TNP26", "ViTNP25", "SparseGridCNN", "CovUNet", "PConvUNetCov",
)
TREE_MODELS = {"RandomForest", "ExtraTrees", "XGBoost"}
assert set(BASELINES) == {"IDW", "SpatialMean", *classics.METHODS, *legacy.METHODS, *recent.METHODS}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, dest="raw", required=True)
    p.add_argument("--out", type=Path, default=Path("runs/bench"))
    p.add_argument("--grid-csv", type=Path)
    p.add_argument("--stations-csv", type=Path)
    p.add_argument("--pollutants", nargs="+", choices=list(shared.LABELS), default=list(shared.LABELS))
    p.add_argument("--protocols", nargs="+", choices=["block", "loso"], default=["block", "loso"])
    p.add_argument("--methods", nargs="+", choices=BASELINES, default=list(BASELINES))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--smoke", action="store_true",
                   help="Use fold 0, eight training hours for learned models and reduced training budgets.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4, help="PyTorch data loader workers")
    p.add_argument("--jobs", type=int, default=4, help="CPU threads for tree models")
    p.add_argument("--save-weights", action="store_true", help="Keep each refitted neural network")
    args = p.parse_args(argv)
    args.raw, args.out = (f.expanduser().resolve() for f in (args.raw, args.out))
    for key in ("methods", "pollutants", "protocols"):
        setattr(args, key, list(dict.fromkeys(getattr(args, key))))
    if args.workers < 0 or min(args.batch_size, args.jobs) < 1:
        p.error("Check --workers, --batch-size and --jobs")
    if args.out == args.raw or args.raw in args.out.parents:
        p.error("Choose an output directory outside the input directory")
    if (args.raw / "SYNTHETIC.txt").exists() and not args.smoke:
        p.error("Use --smoke with the synthetic example. Full evaluations require study inputs.")
    return args


def fold_predict(cfg, directory, plan, idx, name, args):
    """Cache predictions per fold inside the run-specific directory."""
    seed = fusion.fold_seed(cfg.POLLUTANT, idx)
    folder = directory / name / f"fold_{idx:02d}"
    folder.mkdir(exist_ok=True, parents=True)
    fn, marker = folder / "prediction.npy", folder / "record.json"
    ident = dict(method=name, pollutant=cfg.POLLUTANT, fold=idx, seed=seed, **plan)
    if marker.exists():
        rec = json.loads(marker.read_text(encoding="utf8"))
        if (any(rec[k] != v for k, v in ident.items()) or not fn.exists()
                or raw_data._hash(fn) != rec["sha256"]):
            raise ValueError(f"Prediction cache mismatch at {folder}")
        pred = np.load(fn, allow_pickle=False)
    else:
        start = time.monotonic()
        if name in classics.METHODS:
            pred, info = classics.predict(name, cfg.DATA_ROOT_DIR, cfg.POLLUTANT, plan["outer"],
                                          seed=seed, jobs=args.jobs, quick=args.smoke)
        else:
            cfg.METHOD = name
            pred, info = neural_fit.deep(cfg, folder, plan["outer"], plan["inner"], seed)
        tmp = fn.with_suffix(".part")
        with tmp.open("wb") as fp:
            np.save(fp, pred.astype(np.float64), allow_pickle=False)
        tmp.replace(fn)
        rec = dict(**ident, fit_info=info, sha256=raw_data._hash(fn),
                   elapsed_s=round(time.monotonic() - start, 3))
        hm.atomic_json(marker, rec)
    if pred.shape != (len(plan["outer"]) * 108,) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid predictions for {name}")
    return pred


def held_out(cfg, plans, directory, args):
    base, pol = cfg.DATA_ROOT_DIR, cfg.POLLUTANT
    pos, obs, hours, _, _, idx = reference._inputs(base, pol)
    frames = []
    for k, plan in enumerate(plans):
        held = plan["outer"]
        # Construct one reference index. No target value enters a predictor.
        ref = reference.baseline(base, pol, held)
        if (not np.array_equal(ref.time_idx, np.tile(hours[idx], len(held)))
                or not np.array_equal(ref.station, np.repeat(held, len(idx)))):
            raise ValueError("Expected station-major, chronological rows")
        frame = ref[["station", "time_idx", "true"]].copy()
        frame.insert(0, "fold", k)
        for name in args.methods:
            shared.log(f"  Fold {k + 1}/{len(plans)}  {name}")
            if name == "IDW":
                frame[name] = ref.IDW
            elif name == "SpatialMean":
                visible = pos[np.setdiff1d(np.arange(len(pos)), held)]
                values = obs[idx[:, None], visible[:, 0], visible[:, 1]]
                frame[name] = np.tile(values.mean(axis=1, dtype=np.float64), len(held))
            else:
                frame[name] = fold_predict(cfg, directory, plan, k, name, args)
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    if (panel.duplicated(["station", "time_idx"]).any() or not np.isfinite(panel.to_numpy()).all()
            or (not args.smoke and len(panel) != 5940)):
        raise ValueError("Incomplete held-out panel")
    return panel


def scores(frame, methods):
    """Pool all held-out rows for this protocol and pollutant in physical units."""
    y = frame.true.to_numpy()
    denom = ((y - y.mean()) ** 2).sum()
    rows = []
    for m in methods:
        err = frame[m].to_numpy() - y
        sse = (err ** 2).sum()
        rows.append(dict(method=m, n=len(y), RMSE=np.sqrt(sse / len(y)), MAE=np.abs(err).mean(),
                         R2=(1 - sse / denom) if denom > 0 else None))
    return pd.DataFrame(rows)


def save_csv(frame, path):
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    tmp.replace(path)


def run(args):
    versions = shared.environment(args)
    if TREE_MODELS.intersection(args.methods):
        import sklearn
        versions["sklearn"] = sklearn.__version__
    if "XGBoost" in args.methods:
        import xgboost
        versions["xgboost"] = xgboost.__version__
    core.GLOBAL_SEED = fusion.GLOBAL_SEED = hm.GLOBAL_SEED = shared.SEED
    hm.seed_everything(shared.SEED)
    base, audit = shared.prepare(args)
    code = {f.name: raw_data._hash(f) for f in HERE.glob("*.py")}
    code.update({"branch/" + k: v for k, v in shared.code_hashes().items()})
    for pol in args.pollutants:
        cfg = shared.configure(args, base, pol)
        cfg.SAVE_WEIGHTS = args.save_weights
        ds = fit.dataset(cfg, [], "test")
        fit._check_inputs(ds)
        pos = ds.station_positions
        coords = ds.coord_img[tuple(pos.T)]
        del ds
        for protocol in args.protocols:
            plans = shared.make_plans(pos, coords, protocol)
            if args.smoke:
                plans = plans[:1]
            panel = args.out / protocol / pol
            panel.mkdir(exist_ok=True, parents=True)
            marker = panel / "run.json"
            if marker.exists():
                previous = json.loads(marker.read_text(encoding="utf8"))
                if previous.get("backend") != "bench":
                    raise ValueError("Use a dedicated output directory for baselines")
                if previous.get("smoke") != args.smoke:
                    raise ValueError("Keep smoke and full runs in different output directories")
            elif (panel / "held_out.csv.gz").exists():
                raise ValueError("Found other results in this panel. Use a separate --out directory.")
            config = dict(backend="bench", protocol=protocol, pollutant=pol, smoke=args.smoke,
                          data_key=shared.data_key(audit, pol), code=code, plans=plans, versions=versions,
                          batch_size=cfg.BATCH_SIZE, workers=cfg.NUM_WORKERS, jobs=args.jobs,
                          seed=shared.SEED, save_weights=cfg.SAVE_WEIGHTS)
            cache_id = shared.digest(config)
            folder = panel / "folds" / cache_id
            run_info = dict(**config, methods=args.methods, cache_id=cache_id)
            hm.atomic_json(marker, dict(**run_info, complete=False))
            shared.log(f"{protocol} / {pol}   {len(plans)} folds   smoke={args.smoke}")
            frame = held_out(cfg, plans, folder, args)
            summary = scores(frame, args.methods)
            summary.insert(0, "pollutant", pol)
            summary.insert(0, "protocol", protocol)
            save_csv(frame, panel / "held_out.csv.gz")
            save_csv(summary, panel / "metrics.csv")
            hm.atomic_json(marker, dict(**run_info, complete=True, n=len(frame)))
            shared.log(summary.to_string(index=False))


if __name__ == "__main__":
    args = parse()
    args.out.mkdir(parents=True, exist_ok=True)
    with shared.exclusive(args.out / ".active.lock"):
        run(args)
