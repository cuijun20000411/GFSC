"""Run the published GFSC heads or the three-head comparison from raw arrays."""

from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path

import shared
import numpy as np
import fit
import fusion_final_strict as fusion
import rh4_final_strict_light as core
import rules
import train
import verify


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, dest="raw")
    parser.add_argument("--stations-csv", type=Path, help="Override grid_label.csv")
    parser.add_argument("--grid-csv", type=Path, help="Optional grid_id,row,col mapping")
    parser.add_argument("--out", type=Path, default=Path("runs/branch"))
    parser.add_argument("--pollutants", nargs="+", choices=list(rules.FIXED), default=list(rules.FIXED))
    parser.add_argument("--protocols", nargs="+", choices=["block", "loso"], default=["block", "loso"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--all-heads", action="store_true",
                        help="Train Background, Field and Regional independently for each pollutant.")
    parser.add_argument("--smoke", action="store_true",
                        help="First fold only, eight training hours, two epochs at most. No paper scores.")
    parser.add_argument("--check", action="store_true", help="Prepare inputs and check folds only.")
    parser.set_defaults(batch_size=32)
    args = parser.parse_args(argv)
    args.pollutants = list(dict.fromkeys(args.pollutants))
    args.protocols = list(dict.fromkeys(args.protocols))
    args.out = args.out.expanduser().resolve()
    args.raw = args.raw.expanduser().resolve()
    if args.workers < 0 or args.out == args.raw or args.raw in args.out.parents:
        parser.error("Use nonnegative workers and an output directory outside the raw data directory.")
    if (args.raw / "SYNTHETIC.txt").exists() and not (args.smoke or args.check):
        parser.error("Use --smoke with the synthetic example. Full evaluations require study inputs.")
    return args


def prepare(args):
    versions = shared.environment(args)
    core.GLOBAL_SEED = fusion.GLOBAL_SEED = train.GLOBAL_SEED = shared.SEED
    train.seed_everything(shared.SEED)
    base, audit = shared.prepare(args)
    source = base / args.pollutants[0]
    pos = np.load(source / "station_positions.npy")
    coords = np.load(source / "coord_img.npy")[tuple(pos.T)]
    plans = {pr: shared.make_plans(pos, coords, pr) for pr in args.protocols}
    if args.smoke:
        plans = {pr: items[:1] for pr, items in plans.items()}
    configs = {pol: shared.configure(args, base, pol) for pol in args.pollutants}
    first = configs[args.pollutants[0]]
    meta = dict(
        model=first.MODEL_VERSION, fixed=rules.FIXED,
        heads={p: list(rules.HEADS) if args.all_heads else [rules.FIXED[p]] for p in args.pollutants},
        smoke=args.smoke, synthetic=(args.raw / "SYNTHETIC.txt").is_file(),
        protocols=args.protocols, pollutants=args.pollutants,
        seed=shared.SEED, versions=versions, code=shared.code_hashes(),
        batch_size=first.BATCH_SIZE, workers=first.NUM_WORKERS,
        epoch_cap=first.EPOCHS, first_selection=first.FIRST_SELECTION, patience=first.PATIENCE,
        station_grid_ids=audit["station_grid_ids"], station_rc=pos.astype(int).tolist(),
        hours=[504, 108, 108],
        data_keys={p: shared.data_key(audit, p) for p in args.pollutants},
        time_index={p: audit["pollutants"][p]["valid_time_indices"] for p in args.pollutants},
        runs={f"{pr}/{pol}": dict(plans=plans[pr]) for pr in args.protocols for pol in args.pollutants},
        config={},
    )
    marker = args.out / "run.json"
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf8"))
        # A fixed-head run can be extended with --all-heads on the same inputs.
        for key in meta:
            if key not in {"heads", "config"} and old.get(key) != meta[key]:
                raise ValueError(f"Run differs in {key}. Use a new --out directory.")
        if any(not set(old["heads"][p]).issubset(meta["heads"][p]) for p in args.pollutants):
            raise ValueError("This directory already has all heads. Include --all-heads or change --out.")
    elif any((args.out / pr).exists() for pr in args.protocols):
        raise ValueError("Fold results without run.json. Use a new --out directory.")
    settings = {}
    for pol, cfg in configs.items():
        folder = args.out / "settings" / pol
        folder.mkdir(exist_ok=True, parents=True)
        ds = fit.dataset(cfg, [], "test")
        fit._check_inputs(ds)
        np.testing.assert_array_equal(pos, ds.station_positions)
        groups, _, info = fit._group_channels(ds, folder, "float64")
        cfg.RESOLVED_GROUPS = info["resolved_groups"]
        meta["config"][pol] = dict(
            groups=cfg.RESOLVED_GROUPS, neighbor_k=cfg.NEIGHBOR_K,
            tv=cfg.TV_WEIGHTS[pol], laplacian=cfg.LAPLACIAN_WEIGHTS[pol],
            bg_weight=cfg.BG_WEIGHT, local_weight=cfg.LOCAL_WEIGHT, lr=cfg.LR,
        )
        settings[pol] = cfg, groups
    return meta, settings


def run(args):
    meta, settings = prepare(args)
    shared.log(f"Input checks passed. Device {meta['versions']['hardware']}. Output {args.out}")
    if args.check:
        return
    if args.smoke:
        shared.log("Smoke test only. Do not report these scores.")
    marker = args.out / "run.json"
    train.atomic_json(marker, dict(meta, completed=False))
    for pr in args.protocols:
        # Each candidate selects its epoch using only the inner validation split.
        # The pollutant-to-head mapping is fixed in rules.py before any testing.
        selected = {}
        for phase in ("select", "refit"):
            for pol, (config, groups) in settings.items():
                task = f"{pr}/{pol}"
                times = meta["time_index"][pol]
                for i, plan in enumerate(meta["runs"][task]["plans"]):
                    seed = fusion.fold_seed(pol, i)
                    for head in meta["heads"][pol]:
                        cfg = copy(config)
                        cfg.METHOD = head
                        folder = args.out / task / f"fold_{i:02d}" / head
                        shared.log(f"{phase} {task} fold={i} {head}")
                        inputs = (cfg, groups, folder, pr, i, plan, seed, times)
                        if phase == "select":
                            info, _ = fit.select(*inputs)
                            selected[pol, i, head] = info
                        else:
                            fit.refit(*inputs, selected[pol, i, head])
    verify.summarize(args.out, meta, write=True)
    train.atomic_json(marker, dict(meta, completed=True))
    shared.log(f"Results written to {args.out / 'metrics.csv'}")


if __name__ == "__main__":
    options = parse()
    options.out.mkdir(parents=True, exist_ok=True)
    with shared.exclusive(options.out / ".active.lock"):
        run(options)
