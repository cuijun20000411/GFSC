"""Pooled and per-fold scores on aligned station-hour pairs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import rules
from rules import require

METHODS = ("Full", "FixedNeighbors", "InputConcat", "DirectOutput")
TEX = {"no2": r"NO$_2$", "o3": r"O$_3$", "pm25": r"PM$_{2.5}$"}


def score(y, pred):
    y,pred=np.asarray(y,np.float64),np.asarray(pred,np.float64)
    require(y.ndim==1 and y.shape==pred.shape and len(y) and
            np.isfinite(y).all() and np.isfinite(pred).all(),"Invalid observations or predictions")
    e=y-pred
    tot=float(np.square(y-y.mean()).sum())
    sse=float(np.square(e).sum())
    return dict(n=len(y),RMSE=float(np.sqrt(sse/len(y))),MAE=float(np.abs(e).mean()),
                R2=1-sse/tot if tot else float(sse==0))


def _delta(a,b):
    return 100*(a-b)/b if b else None


def summarize(table,pol,smoke=False):
    """Pool records before scoring. Count paired wins separately over folds."""
    lines,by_fold=[],[]
    full=score(table.true,table.Full)
    for method in METHODS:
        stats=score(table.true,table[method])
        worse=0
        for i,fold in table.groupby("fold"):
            ref=score(fold.true,fold.Full)
            r=score(fold.true,fold[method])
            worse+=int(r["RMSE"]>ref["RMSE"])
            by_fold.append(dict(pollutant=pol,fold=int(i),variant=method,smoke=smoke,
                **r,delta_RMSE=r["RMSE"]-ref["RMSE"],delta_MAE=r["MAE"]-ref["MAE"]))
        lines.append(dict(pollutant=pol,head=rules.FIXED[pol],variant=method,smoke=smoke,
            **stats,delta_RMSE=stats["RMSE"]-full["RMSE"],delta_MAE=stats["MAE"]-full["MAE"],
            delta_R2=stats["R2"]-full["R2"],delta_RMSE_pct=_delta(stats["RMSE"],full["RMSE"]),
            folds_full_better=worse,folds=int(table.fold.nunique())))
    return lines,by_fold


def held_out(meta,p,read):
    frames=[]
    for i,plan in enumerate(meta["plans"]):
        table=None
        for method in METHODS:
            path=f"ablation/{p}/fold_{i:02d}/{method}/outer.npz"
            r=rules.read_rows(read(path))
            rules.validate(r,rules.FIXED[p],plan["outer"],meta["time_index"][p],
                           inner=False,ablation=method)
            if table is None:
                table=pd.DataFrame({k:r[k] for k in rules.KEYS[:4]})
                table.insert(0,"fold",i)
            for key in rules.KEYS[:4]:
                require(np.array_equal(table[key].to_numpy(),r[key]),f"Unmatched evaluation records at {path}")
            table[method]=r["prediction"]
        frames.append(table)
    full=pd.concat(frames,ignore_index=True)
    require(not full.duplicated(["station","time_idx"]).any() and (meta['smoke'] or len(full)==5940),
            "Incomplete station-hour coverage")
    return full


def tex_table(rows,pols):
    lines=[r"% Preamble: \usepackage{booktabs,graphicx}",
           r"\begin{table*}[htbp]\centering",r"\caption{Spatial block ablation results. The best result in each column is bold.}",
           r"\label{tab:fixed_gfsc_ablation}",r"\resizebox{\linewidth}{!}{%",
           r"\begin{tabular}{l"+"rrr"*len(pols)+r"}\toprule",
           "Model & "+" & ".join(r"\multicolumn{3}{c}{"+TEX[p]+"}" for p in pols)+r" \\",
           "".join(r"\cmidrule(lr){%d-%d}"%(2+i*3,4+i*3) for i in range(len(pols))),
           " & "+" & ".join([r"RMSE & MAE & $R^2$"]*len(pols))+r" \\\midrule"]
    rows={(r['pollutant'],r['variant']):r for r in rows}
    for method,lab in zip(METHODS,["GFSC","Uniform neighbour weights","Input concatenation","Direct regression"]):
        numbers=[]
        for p in pols:
            for m in ("RMSE","MAE","R2"):
                val=rows[p,method][m]
                best=(max if m=="R2" else min)(rows[p,k][m] for k in METHODS)
                num=f"{val:.4f}"
                numbers.append(r"\textbf{"+num+"}" if val==best else num)
        lines.append(lab+" & "+" & ".join(numbers)+r" \\")
    return "\n".join(lines+[r"\bottomrule\end{tabular}}",r"\end{table*}",""]).encode()



def decompose(table, pollutant):
    """Separate fold-hour shifts from within-group error, weighted by record count."""
    keys = [table["fold"], table["time_idx"]]
    rows = []
    for variant in METHODS:
        residual = table[variant].astype(float) - table["true"].astype(float)
        mean = residual.groupby(keys, sort=False).transform("mean")
        total, common, centered = [float((r ** 2).mean()) for r in (residual, mean, residual - mean)]
        np.testing.assert_allclose(total, common + centered, rtol=1e-11, atol=1e-12)
        rows.append(dict(pollutant=pollutant, variant=variant,
                         total_mse=total, fold_hour_mean_mse=common, centered_mse=centered,
                         total_rmse=np.sqrt(total), fold_hour_mean_rmse=np.sqrt(common),
                         centered_rmse=np.sqrt(centered)))
    return rows


def save_ablation(out, branch, meta):
    """Match the new variants to the fixed branch predictions from the same folds."""
    totals, by_fold, components = [], [], []
    for pol in meta["pollutants"]:
        def read(key):
            # The full branch is already stored by the main experiment.
            if "/Full/" in key:
                _, pollutant, fold, _, name = key.split("/")
                return (branch / "block" / pollutant / fold / rules.FIXED[pollutant] / name).read_bytes()
            return (out / key).read_bytes()

        table = held_out(meta, pol, read)
        table.to_csv(out / "ablation" / pol / "held_out.csv.gz", index=False)
        pooled, folds = summarize(table, pol, meta["smoke"])
        totals.extend(pooled)
        by_fold.extend(folds)
        components.extend(decompose(table, pol))
    for name, records in (("ablation", totals), ("by_fold", by_fold), ("decomposition", components)):
        pd.DataFrame(records).to_csv(out / (name + ".csv"), index=False)
    if not meta["smoke"]:
        (out / "ablation_table.tex").write_bytes(tex_table(totals, meta["pollutants"]))
