"""Reproduce the fixed-head ablations and the ALL-station concentration maps."""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
import sys

# Use the same data loader, splits and fusion blocks as the main experiment.
# Local training and prediction extensions also handle DirectOutput.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "branch")]

import shared
from shared import LABELS, SEED, log
import numpy as np
import pandas as pd

import ablations
import fit
import fusion_final_strict as fusion
import rh4_final_strict_light as core
import rules
from rules import require
import train as hm


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, dest="raw", required=True)
    parser.add_argument("--grid-csv", type=Path)
    parser.add_argument("--stations-csv", type=Path)
    parser.add_argument("--branch-root", type=Path, required=True,
                        help="Output root of the block run of experiments/branch/run.py")
    parser.add_argument("--out", type=Path, default=Path("runs/close"))
    parser.add_argument("--pollutants", nargs="+", choices=list(LABELS), default=list(LABELS))
    parser.add_argument("--tasks", nargs="+", choices=["maps", "ablation"],
                        default=["maps", "ablation"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--check", action="store_true", help="Validate inputs and block results only")
    parser.add_argument("--smoke", action="store_true", help="Use first fold and two training epochs")
    parser.set_defaults(batch_size=32)
    args = parser.parse_args(argv)
    args.pollutants = [p for p in LABELS if p in args.pollutants]
    args.tasks = list(dict.fromkeys(args.tasks))
    args.raw, args.branch_root, args.out = [p.expanduser().resolve()
                                           for p in (args.raw, args.branch_root, args.out)]
    for path in (args.raw, args.branch_root):
        if args.out == path or args.out in path.parents or path in args.out.parents:
            parser.error("Use a separate output directory outside the data and branch directories.")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.smoke:
        args.workers = 0
    return args


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run experiments/branch/run.py --protocols block first.")
    return json.loads(path.read_text(encoding="utf-8"))


def block_schedule(root, cfg, ds, plans):
    """Validate the controls and choose map training length from inner validation only."""
    p = cfg.POLLUTANT
    best = []
    for i, plan in enumerate(plans):
        folder = root / "block" / p / f"fold_{i:02d}" / cfg.METHOD
        selection, refit = [read_json(folder / file) for file in ("select.json", "refit.json")]
        spec = fit._spec(cfg, "block", i, plan, int(fusion.fold_seed(p, i)))
        spec.pop("ablation")
        for record, inner in ((selection, True), (refit, False)):
            require(all(record.get(k) == v for k, v in spec.items()),
                    f"Split or training protocol mismatch in {folder}")
            key = "inner" if inner else "outer"
            blob = (folder / (key + ".npz")).read_bytes()
            require(record["rows_sha256"] == rules.digest(blob), f"Changed predictions in {folder}")
            rows = rules.read_rows(blob)
            rules.validate(rows, cfg.METHOD, plan[key], ds.valid_time_indices_original, inner=inner)
            r, c = ds.station_positions[rows["station"].astype(int)].T
            truth = ds.conc_img_raw[rows["array_idx"].astype(int), r, c]
            require(np.array_equal(rows["true"], truth), f"Different measurements in {folder}")
        epoch = int(selection["best"])
        require(cfg.FIRST_SELECTION <= epoch <= cfg.EPOCHS and refit["epochs"] == epoch,
                f"Unexpected refit epoch in {folder}")
        require(refit["selection_sha256"] == rules.digest(rules.encode(selection)),
                f"Selection and refit records do not match in {folder}")
        best.append(epoch)
    return dict(best_epochs=best, seed=int(fusion.fold_seed(p, 5)),
                epochs=2 if cfg.QUICK else int(np.median(best)))


def prepare(args):
    branch = read_json(args.branch_root / "run.json")
    require(branch["smoke"] == args.smoke and branch["fixed"] == rules.FIXED,
            "The branch run must have the same mode and fixed head assignment.")
    synthetic = (args.raw / "SYNTHETIC.txt").is_file()
    require(branch.get("synthetic", False) == synthetic and (not synthetic or args.smoke),
            "Use matching synthetic data and --smoke together.")
    versions = shared.environment(args)
    core.GLOBAL_SEED = fusion.GLOBAL_SEED = hm.GLOBAL_SEED = SEED
    hm.seed_everything(SEED)
    log(f"Running on {versions['hardware']}. Smoke test: {args.smoke}")
    base, audit = shared.prepare(args)
    pols = args.pollutants
    pos = np.load(base / pols[0] / "station_positions.npy")
    coords = np.load(base / pols[0] / "coord_img.npy")[tuple(pos.T)]
    plans = shared.make_plans(pos, coords, "block")
    if args.smoke:
        plans = plans[:1]
    require(branch["station_grid_ids"] == audit["station_grid_ids"], "Station grid mismatch")
    code = {f.name: rules.digest(f.read_text(encoding="utf-8").encode()) for f in HERE.glob("*.py")}
    meta = dict(versions=versions, synthetic=synthetic, seed=SEED, fixed=rules.FIXED, smoke=args.smoke, tasks=args.tasks,
                pollutants=pols, plans=plans, time_index={}, schedule={}, data_keys={},
                code=code, branch_code=shared.code_hashes(), workers=args.workers)
    settings = {}
    for pol in pols:
        require(branch["runs"].get("block/" + pol, {}).get("plans") == plans,
                f"The branch run needs matching spatial block folds for {pol}.")
        key = meta["data_keys"][pol] = shared.data_key(audit, pol)
        require(key == branch["data_keys"][pol], f"Branch input mismatch for {pol}.")
        cfg = shared.configure(args, base, pol)
        cfg.METHOD, cfg.ABLATION = rules.FIXED[pol], "Full"
        ds = fit.dataset(cfg, [], "test")
        fit._check_inputs(ds)
        require(np.array_equal(pos, ds.station_positions), "Mismatched monitoring grids")
        times = meta["time_index"][pol] = ds.valid_time_indices_original.tolist()
        require(times == branch["time_index"][pol], "Different time indices")
        schedule = meta["schedule"][pol] = block_schedule(args.branch_root, cfg, ds, plans)
        folder = args.out / "settings" / pol
        folder.mkdir(exist_ok=True, parents=True)
        signature = dict(data=key, seed=SEED, smoke=args.smoke, workers=args.workers, head=cfg.METHOD,
                         device=versions["device"], schedule=schedule, code=code, branch=meta["branch_code"])
        marker = folder / "settings.json"
        if marker.exists():
            require(read_json(marker) == signature,
                    f"Configuration changed for {pol}. Set --out to a fresh directory.")
        elif not args.check:
            hm.atomic_json(marker, signature)
        groups, _, info = fit._group_channels(ds, folder, "float64")
        cfg.RESOLVED_GROUPS = info["resolved_groups"]
        expected = dict(groups=cfg.RESOLVED_GROUPS, neighbor_k=cfg.NEIGHBOR_K, tv=cfg.TV_WEIGHTS[pol],
                        laplacian=cfg.LAPLACIAN_WEIGHTS[pol], bg_weight=cfg.BG_WEIGHT,
                        local_weight=cfg.LOCAL_WEIGHT, lr=cfg.LR)
        require(branch["config"][pol] == json.loads(rules.encode(expected)),
                f"Changed environmental groups or training protocol for {pol}")
        settings[pol] = cfg, groups
        log(f"{pol}: {cfg.METHOD}, selected epochs {schedule['best_epochs']}, map epochs {schedule['epochs']}")
    return settings, meta


def make_maps(out, settings, meta):
    import matplotlib
    matplotlib.use("Agg")
    import figures
    import mapping

    folders, rows = {}, []
    for p, (cfg, groups) in settings.items():
        path = folders[p] = out / "maps" / p
        log(f"Mapping {p} at 55 stations for 108 hours")
        mapping.run(cfg, groups, path, meta["schedule"][p])
        info = mapping.verify(path)
        with np.load(path / "fields.npz", allow_pickle=False) as a:
            summary = figures.make_figures(path, p, a["gfsc"], a["idw"], a["pos"], a["hours"],
                                           smoke=cfg.QUICK, power=info["idw_power"])
        rows.append(dict(**summary, head=cfg.METHOD, idw_power=info["idw_power"],
                         epochs=info["schedule"]["epochs"]))
    pd.DataFrame(rows).to_csv(out / "map_summary.csv", index=False)
    paper = out / "paper"
    paper.mkdir(exist_ok=True)
    figures.profiles(paper, folders, smoke=meta["smoke"])
    if set(folders) == set(LABELS):
        figures.combined(paper, folders, smoke=meta["smoke"])


def ablate(args, settings, meta):
    from results import save_ablation

    jobs = []
    for p, (cfg, groups) in settings.items():
        for i, plan in enumerate(meta["plans"]):
            for method in ablations.METHODS:
                config = copy(cfg)
                config.ABLATION = method
                folder = args.out / "ablation" / p / f"fold_{i:02d}" / method
                jobs.append((config, groups, folder, "block", i, plan,
                             int(fusion.fold_seed(p, i)), meta["time_index"][p]))
    selected = []
    for j, job in enumerate(jobs, 1):
        cfg = job[0]
        log(f"Selection {j}/{len(jobs)}: {cfg.POLLUTANT}, fold {job[4]}, {cfg.ABLATION}")
        info, _ = fit.select(*job)
        selected.append(info)
    # All lengths are fixed before looking at the outer test predictions.
    for j, (job, sel) in enumerate(zip(jobs, selected, strict=True), 1):
        cfg = job[0]
        log(f"Refit {j}/{len(jobs)}: {cfg.POLLUTANT}, fold {job[4]}, {cfg.ABLATION}")
        fit.refit(*job, sel)
    save_ablation(args.out, args.branch_root, meta)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with shared.exclusive(args.out / ".active.lock"):
        settings, meta = prepare(args)
        if args.check:
            log("Inputs and branch controls validated.")
            return
        hm.atomic_json(args.out / "run.json", dict(meta, completed=False))
        if "maps" in args.tasks:
            make_maps(args.out, settings, meta)
        if "ablation" in args.tasks:
            ablate(args, settings, meta)
        hm.atomic_json(args.out / "run.json", dict(meta, completed=True))
        log(f"Completed. Outputs under {args.out}")


if __name__ == "__main__":
    run(parse())
