"""Full-network refits for the three fixed GFSC heads.

Exactly 55 same-hour readings, 944 queried cells and 108 test hours.
No fitted Scale coefficient.  Local terms are in concentration units.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np

import reference
import rules

SHAPE = (27, 37)
PERIOD = np.arange(612, 720)
GRID = np.indices(SHAPE).reshape(2, -1).T


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def validate_maps(a, head):
    """Validate a loaded fields.npz independently of GPU or model weights."""
    check = rules.require
    check(head in rules.FIXED.values(), "Unknown map head")
    pos, hours = a["pos"], a["hours"]
    check(pos.shape == (55, 2) and pos.dtype.kind in "iu" and np.all(pos >= 0)
          and np.all(pos < SHAPE) and len(np.unique(pos, axis=0)) == 55
          and hours.shape == (108,) and hours.dtype.kind in "iu"
          and hours[0] >= 0 and np.all(hours[1:] > hours[:-1])
          and np.array_equal(a["array_idx"], PERIOD)
          and np.array_equal(a["grid_positions"], GRID), "Invalid stations, grid or times")
    for k in ("gfsc", "idw", "background", "local_effect", "local", "alpha"):
        check(a[k].shape == (108, *SHAPE) and np.isfinite(a[k]).all(), f"Incomplete field for {k}")
    g, d, bg, eff = (a[k] for k in ("gfsc", "idw", "background", "local_effect"))
    obs = a["observations"]
    check(obs.shape == (108, 55) and np.array_equal(g[:, pos[:, 0], pos[:, 1]], obs)
          and np.array_equal(d[:, pos[:, 0], pos[:, 1]], obs), "Visible station values changed")
    query = np.ones(SHAPE, dtype=bool)
    query[tuple(pos.T)] = False
    check(np.all((a["alpha"] >= 0) & (a["alpha"] <= 1))
          and all(not a[k][:, ~query].any() for k in ("alpha", "local", "local_effect")),
          "Invalid gate range or nonzero local term at stations")
    check(np.allclose(eff, a["alpha"] * a["local"], rtol=1e-5, atol=1e-5)
          and np.allclose(g[:, query], (bg + eff)[:, query], rtol=1e-5, atol=1e-4)
          and np.max(np.abs(eff[:, query].mean(axis=1))) <= 1e-4, "Incorrect decomposition or local centering")
    if head == "Background":
        check(not a["alpha"].any() and not a["local"].any() and not eff.any(),
              "Background-only maps cannot contain a local branch")
    if head == "Regional":
        check(np.all(bg == bg[:, :1, :1]), "Regional background must be one scalar per hour")
    # Recompute on the original scale. The reference normalizes first and
    # uses float32 internally; the equivalent physical formula may round differently.
    power = float(a["idw_power"])
    check(power in reference.POWERS, "Invalid IDW power")
    weights = reference._distance(np.argwhere(query), pos) ** (-power)
    baseline = (weights @ obs.T) / weights.sum(axis=1, keepdims=True)
    check(np.allclose(d[:, query], baseline.T, rtol=1e-5, atol=1e-4), "IDW field mismatch")


def _validate_schedule(schedule, smoke):
    best = schedule["best_epochs"]
    n = schedule["epochs"]
    rules.require(isinstance(schedule["seed"], int) and isinstance(n, int) and n > 0,
                  "Invalid map seed or epoch count")
    if not smoke:
        rules.require(len(best) == 5 and all(isinstance(x, int) and 66 <= x <= 150 for x in best)
                      and n == int(np.median(best)), "Expected the median inner-validation epoch across five folds")


def verify(folder):
    """Check locally or after unpacking the result bundle, without requiring weights."""
    folder = Path(folder)
    meta = json.loads((folder / "map.json").read_text(encoding="utf8"))
    rules.require(meta["head"] == rules.FIXED[meta["pollutant"]]
                  and meta["sha256"] == _hash(folder / "fields.npz")
                  and meta["log_sha256"] == _hash(folder / "train.csv"), "Inconsistent map files or head")
    _validate_schedule(meta["schedule"], meta["smoke"])
    with (folder / "train.csv").open(encoding="utf8", newline="") as f:
        history = list(csv.DictReader(f))
    rules.require([int(row["epoch"]) for row in history] == list(range(1, 1+meta["schedule"]["epochs"]))
                  and all(np.isfinite(float(row["train"])) for row in history), "Incomplete map training history")
    with np.load(folder / "fields.npz", allow_pickle=False) as pack:
        a = dict(pack)
    validate_maps(a, meta["head"])
    rules.require(float(a["idw_power"]) == meta["idw_power"], "Incorrect recorded IDW power")
    if (folder / "weights" / "best.pth").exists():
        rules.require(_hash(folder / "weights" / "best.pth") == meta["weights_sha256"], "Map weights failed verification")
    return meta


def _predict(model, te):
    import torch
    import fit

    rules.require(not te.outer_heldout and te.mode == "test" and te.mask_view == "none",
                  "Full-network mapping requires all stations visible at test time")
    model.eval()
    pos = te.station_positions
    rr, cc = pos.T
    result = {k: [] for k in ("gfsc", "background", "local", "local_effect", "alpha")}
    times, indices = [], []
    with torch.no_grad():
        for batch in fit.core.make_loader(te, te.config, shuffle=False):
            (g, alpha, bg, local), truth = fit.field(model, batch, return_parts=True)
            sites = batch["channel_mask"][:, 0].bool().numpy()
            rules.require((sites.sum((1, 2)) == 55).all() and sites[:, rr, cc].all()
                          and not torch.isfinite(truth).any()
                          and (batch["query"].sum((1, 2, 3)) == 944).all(),
                          "Expected 55 observed stations and 944 unknown cells")
            for name, v in (("gfsc", g), ("background", bg), ("alpha", alpha),
                            ("local", local), ("local_effect", alpha * local)):
                val = v[:, 0, :27, :37].double().cpu().numpy()
                if name != "alpha":
                    val = val * te.fold_std
                if name in ("gfsc", "background"):
                    val += te.fold_mean
                result[name].append(val)
            times.extend(batch["time_idx"].tolist())
            indices.extend(batch["array_idx"].tolist())
    rules.require(np.array_equal(times, te.valid_time_indices_original[PERIOD])
                  and np.array_equal(indices, PERIOD), "Unexpected test window or order")
    arrays = {k: np.concatenate(vals) for k, vals in result.items()}
    obs = np.asarray(te.conc_img_raw[PERIOD[:, None], rr, cc], np.float64)
    np.testing.assert_allclose(arrays["gfsc"][:, rr, cc], obs, rtol=1e-5, atol=1e-4)
    arrays["gfsc"][:, rr, cc] = obs  # Remove only known-site roundoff after checking.
    arrays.update(pos=pos, hours=np.array(times), array_idx=PERIOD, observations=obs,
                  grid_positions=np.load(te.data_dir / "grid_positions.npy", allow_pickle=False))
    return arrays


def _checkpoint(path, spec, engine, epoch, history):
    """Persist epoch boundary, optimizer schedule and sampling streams together."""
    import torch
    model, loader, opt, sch, scaler = engine
    state = list(np.random.get_state())
    state[1] = state[1].tolist()
    item = dict(spec=spec, epoch=epoch, log=history.read_bytes(),
                model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sch.state_dict(),
                scaler=scaler.state_dict(), generator=loader.generator.get_state(),
                python=random.getstate(), numpy=state, cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    tmp = path.with_suffix(".tmp")
    torch.save(item, tmp)
    tmp.replace(path)


def _restore(path, spec, engine, history):
    import torch
    if not path.exists():
        return 0
    item = torch.load(path, map_location="cpu", weights_only=True)
    rules.require(item["spec"] == spec and 0 < item["epoch"] <= spec["schedule"]["epochs"],
                  "Incompatible map checkpoint. Check the output directory.")
    model, loader, opt, sch, scaler = engine
    model.load_state_dict(item["model"])
    opt.load_state_dict(item["optimizer"])
    sch.load_state_dict(item["scheduler"])
    scaler.load_state_dict(item["scaler"])
    loader.generator.set_state(item["generator"])
    random.setstate(item["python"])
    state = item["numpy"]
    state[1] = np.array(state[1], dtype=np.uint32)
    np.random.set_state(tuple(state))
    torch.set_rng_state(item["cpu"])
    if item["cuda"] is not None:
        torch.cuda.set_rng_state(item["cuda"])
    history.write_bytes(item["log"])
    print(f"  Restored map training at epoch {item['epoch']}", flush=True)
    return item["epoch"]


def run(cfg, groups, folder: Path, schedule: dict) -> None:
    """Train on 504 hours, restore all station readings at test time and map IDW."""
    import fit
    import train as hm

    pol = cfg.POLLUTANT
    rules.require(cfg.METHOD == rules.FIXED[pol] and cfg.ABLATION == "Full",
                  "Use the complete fixed model for each pollutant map")
    _validate_schedule(schedule, cfg.QUICK)
    epochs = schedule["epochs"]
    rules.require(epochs <= cfg.EPOCHS, "Mapping exceeds the epoch limit")
    spec = dict(pollutant=pol, head=cfg.METHOD, smoke=cfg.QUICK, schedule=schedule,
                batch_size=cfg.BATCH_SIZE, workers=cfg.NUM_WORKERS, epoch_cap=cfg.EPOCHS)
    folder = Path(folder)
    fitdir = folder / "weights"
    fitdir.mkdir(exist_ok=True, parents=True)
    marker = folder / "map.json"
    path = folder / "fields.npz"
    history = folder / "train.csv"
    checkpoint = fitdir / "resume.pt"
    if marker.exists():
        meta = verify(folder)
        rules.require(all(meta[k] == v for k, v in spec.items())
                      and (fitdir / "best.pth").is_file(), "Incompatible map cache or missing weights")
        pos, y, hours, _, _, idx = reference._inputs(cfg.DATA_ROOT_DIR, pol)
        with np.load(path, allow_pickle=False) as a:
            rules.require(np.array_equal(a["pos"], pos) and np.array_equal(a["hours"], hours[idx])
                          and np.array_equal(a["observations"], y[idx[:, None], pos[:, 0], pos[:, 1]]),
                          "Station data do not match saved maps")
        print("  Restored verified maps and weights", flush=True)
        return

    tr = fit.dataset(cfg, [], "train")
    engine = hm._engine(cfg, tr, groups, schedule["seed"])
    start = _restore(checkpoint, spec, engine, history)
    for i in range(start, epochs):
        row = hm._step(cfg, pol, i, *engine)
        hm._append(history, row)
        if (i+1) % 5 == 0 or i+1 == epochs:
            _checkpoint(checkpoint, spec, engine, i+1, history)
        if i == start or (i+1) % cfg.LOG_INTERVAL == 0 or i+1 == epochs:
            print(f"  Map refit {i+1:3d}/{epochs}  loss {row['train']:.5f}", flush=True)

    model = engine[0]
    hm._weights(model, fitdir)
    te = fit.dataset(cfg, [], "test")
    rules.require((tr.fold_mean, tr.fold_std) == (te.fold_mean, te.fold_std), "Training and mapping scalers differ")
    arrays = _predict(model, te)
    arrays["idw"], power = reference.full_map(cfg.DATA_ROOT_DIR, pol)
    arrays["idw_power"] = np.float64(power)
    validate_maps(arrays, cfg.METHOD)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as out:
        np.savez_compressed(out, **arrays)
    tmp.replace(path)
    meta = dict(**spec, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                fit_hours=len(tr), fold_mean=tr.fold_mean, fold_std=tr.fold_std,
                weights_sha256=_hash(fitdir / "best.pth"), log_sha256=_hash(history),
                sha256=_hash(path), idw_power=power)
    hm.atomic_json(marker, meta)
    verify(folder)
    checkpoint.unlink(missing_ok=True)
