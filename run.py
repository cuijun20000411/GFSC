"""Command line entry point for the GFSC experiments. Run from any directory."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
POLLUTANTS = ["no2", "o3", "pm25"]


def call(script, *argv):
    cmd = [sys.executable, "-u", str(ROOT / script), *map(str, argv)]
    print("\n>", subprocess.list2cmdline(cmd), flush=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(cmd, env=env, check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["demo", "check", "model", "paper"],
                     help="Synthetic smoke test, input checks, fixed GFSC or full paper workflow")
    cli.add_argument("--data-root", type=Path, help="Directory with the processed study inputs")
    cli.add_argument("--out", type=Path, required=True, help="Separate working directory for this run")
    cli.add_argument("--pollutants", choices=POLLUTANTS, nargs="+")
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"])
    cli.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4)
    cli.add_argument("--smoke", action="store_true", help="First fold only with shortened training")
    cli.add_argument("--all-baselines", action="store_true",
                     help="Include all 15 methods in demo mode (always enabled in paper mode)")
    args = cli.parse_args()
    demo = args.mode == "demo"
    if demo == (args.data_root is not None):
        cli.error("demo creates its own data. All other modes need --data-root.")
    if args.workers < 0:
        cli.error("workers must be nonnegative")
    out = args.out.expanduser().resolve()
    pols = list(dict.fromkeys(args.pollutants or (["no2"] if demo else POLLUTANTS)))
    smoke = demo or args.smoke
    protocols = ["block"] if demo else ["block", "loso"]
    device = args.device or ("cpu" if demo else "auto")
    raw = out / "synthetic" if demo else args.data_root.expanduser().resolve()
    if not demo and (not raw.is_dir() or raw == out or raw in out.parents):
        cli.error("Use an existing data folder and a separate output folder outside it.")
    out.mkdir(exist_ok=True, parents=True)
    if demo and not (raw / "SYNTHETIC.txt").is_file():
        call("tools/make_demo.py", "--out", raw, "--pollutants", *pols)
    if (raw / "SYNTHETIC.txt").exists() and not smoke and args.mode != "check":
        cli.error("Use --smoke on synthetic data.")
    if smoke:
        (out / "SMOKE_ONLY.txt").write_text("Short training. Do not report as study results.\n", encoding="utf8")
    elif (out / "SMOKE_ONLY.txt").exists():
        cli.error("Choose a new --out for a full run.")
    shared = ["--data-root", raw, "--pollutants", *pols, "--device", device,
              "--workers", 0 if smoke else args.workers]
    if smoke:
        shared.append("--smoke")
    compare = args.mode in ("demo", "paper")
    branch_opts = ["--all-heads"] if compare else []
    if args.mode == "check":
        branch_opts.append("--check")
    call("experiments/branch/run.py", *shared, "--out", out / "branch",
         "--protocols", *protocols, *branch_opts)
    if args.mode == "check":
        return
    table_opts = []
    if compare:
        all_baselines = args.mode == "paper" or args.all_baselines
        methods = [] if all_baselines else ["--methods", "IDW", "KNN"]
        call("experiments/bench/run.py", *shared, "--out", out / "bench",
             "--protocols", *protocols, *methods)
        table_opts = ["--all-heads", "--plots", "--require-all" if all_baselines else "--compare"]
    tables = out / "tables"
    suffix = 1
    while tables.exists() and any(tables.iterdir()):
        suffix += 1
        tables = out / f"tables_{suffix}"
    call("tools/summarize.py", "--root", out, "--out", tables, *table_opts)
    if compare:
        call("experiments/close/run.py", *shared, "--out", out / "close",
             "--branch-root", out / "branch", "--tasks", "ablation", "maps")
    print("\nCompleted", "SMOKE TEST ONLY" if smoke else args.mode)
    print("Validation and supplement:", tables)
    if compare:
        print("Ablations and maps:", out / "close")


if __name__ == "__main__":
    main()
