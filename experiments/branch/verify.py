"""Check station/hour alignment, fold records and pooled branch metrics offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import rules
from rules import require


def scores(y, p):
    y = np.asarray(y, dtype=np.float64)
    residual = np.asarray(p, dtype=np.float64) - y
    sst = float(np.square(y - y.mean()).sum())
    return dict(n=len(y), rmse=rules.rmse(y, p), mae=float(np.abs(residual).mean()),
                r2=1.0 - float(np.square(residual).sum()) / sst if sst else np.nan)


def record(folder, phase, common, times):
    info = json.loads((folder / (phase + ".json")).read_text(encoding="utf8"))
    require(all(info[k] == v for k, v in common.items()), f"Incorrect {phase} identifiers in {folder}")
    inner = phase == "select"
    raw = (folder / ("inner.npz" if inner else "outer.npz")).read_bytes()
    require(info["rows_sha256"] == rules.digest(raw), f"Predictions changed in {folder}")
    log = (folder / (phase + ".csv")).read_bytes()
    require(info["log_sha256"] == rules.digest(log), f"Training history changed in {folder}")
    rows = rules.read_rows(raw)
    rules.validate(rows, common["head"], common["inner" if inner else "outer"], times, inner=inner)
    if inner:
        rmse = rules.rmse(rows["true"], rows["prediction"])
        require(np.isclose(rmse, info["inner_rmse"], atol=1e-10, rtol=1e-10), "Invalid inner score")
        require(info["first"] <= info["best"] <= info["selection_epochs"] <= info["cap"],
                "Selection epoch outside eligible range")
    return info, rows


def table(path, df, write):
    if write:
        df.to_csv(path, index=False)
    actual = pd.read_csv(path, float_precision="round_trip")
    pd.testing.assert_frame_equal(actual, df, check_dtype=False, check_exact=False, rtol=1e-11, atol=1e-11)


def summarize(root, meta, write=False):
    require(meta["fixed"] == rules.FIXED, "Incorrect pollutant-to-head mapping")
    metrics, detail = [], []
    for pr in meta["protocols"]:
        for pol in meta["pollutants"]:
            task = f"{pr}/{pol}"
            plans = meta["runs"][task]["plans"]
            times = meta["time_index"][pol]
            fixed = rules.FIXED[pol]
            heads = meta["heads"][pol]
            require(heads in ([fixed], list(rules.HEADS)), "Unexpected reconstruction heads")
            expect = 1 if meta["smoke"] else {"block": 5, "loso": 55}[pr]
            require(len(plans) == expect, f"Wrong fold count for {task}")
            stations = [s for plan in plans for s in plan["outer"]]
            if not meta["smoke"]:
                require(sorted(stations) == list(range(55)), "Incomplete or duplicate held-out stations")
            folds = []
            for i, plan in enumerate(plans):
                require(not set(plan["outer"]).intersection(plan["inner"]), "Overlapping inner and outer sets")
                frame = None
                for head in heads:
                    folder = root / task / f"fold_{i:02d}" / head
                    common = dict(protocol=pr, pollutant=pol, fold=i, head=head, **plan,
                                  fit_hours=8 if meta["smoke"] else 504, cap=meta["epoch_cap"],
                                  first=meta["first_selection"], batch_size=meta["batch_size"])
                    selection, _ = record(folder, "select", common, times)
                    refit, rows = record(folder, "refit", common, times)
                    require(refit["epochs"] == selection["best"] and refit["seed"] == selection["seed"]
                            and refit["selection_sha256"] == rules.digest(rules.encode(selection)),
                            f"Refit does not match selection in {folder}")
                    detail.append(dict(
                        protocol=pr, pollutant=pol, fold=i, head=head, fixed=head == fixed,
                        seed=refit["seed"], inner_rmse=selection["inner_rmse"],
                        selection_epochs=selection["selection_epochs"], refit_epochs=refit["epochs"],
                        parameters=refit["parameters"], selection_seconds=selection["seconds"],
                        refit_seconds=refit["seconds"], seconds=selection["seconds"] + refit["seconds"],
                        **scores(rows["true"], rows["prediction"])))
                    cols = ["station", "time_idx", "array_idx", "true"]
                    if frame is None:
                        frame = pd.DataFrame({c: rows[c] for c in cols})
                        frame.insert(0, "fold", i)
                    else:
                        for c in cols:
                            np.testing.assert_array_equal(frame[c].values, rows[c])
                    if head == fixed:
                        frame["GFSC"] = rows["prediction"]
                        frame["background"] = rows["background"]
                        frame["effect"] = rows["effect"]
                    frame[head] = rows["prediction"]
                folds.append(frame)
            frame = pd.concat(folds, ignore_index=True).sort_values(["station", "time_idx"], ignore_index=True)
            require(not frame.duplicated(["station", "time_idx"]).any(), "Duplicate test observation")
            frame = frame[["fold", "station", "time_idx", "array_idx", "true", "GFSC", "background",
                           "effect", *heads]]
            table(root / task / "held_out.csv.gz", frame, write)
            for method in ["GFSC"] + (heads if len(heads) > 1 else []):
                metrics.append(dict(protocol=pr, pollutant=pol, method=method,
                                    head=fixed if method == "GFSC" else method,
                                    **scores(frame.true, frame[method])))
    table(root / "folds.csv", pd.DataFrame(detail), write)
    table(root / "metrics.csv", pd.DataFrame(metrics), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory from branch/run.py")
    root = parser.parse_args().out
    meta = json.loads((root / "run.json").read_text(encoding="utf8"))
    require(meta["completed"], "Run did not finish")
    summarize(root, meta)
    print("All branch checks passed.", "Smoke results only." if meta["smoke"] else "")
