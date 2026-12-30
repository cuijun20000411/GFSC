"""Fold-local selection, refit, and scored station predictions for the GFSC benchmark."""
from __future__ import annotations

from dataclasses import asdict
import json

import numpy as np
import torch

import train as hm
import fusion_final_strict as fusion
import rh4_final_strict_light as core

import feature_audit as fa
import rules
import time


def _group_channels(ds, directory, grouping):
    audit, selected = fa.classify(ds.cov_img_full, np.load(ds.data_dir/"grid_positions.npy"),
                                   ds.valid_grid_mask,ds.train_time_indices,grouping)
    names, names32, names64 = [audit[k].tolist() for k in ("auto_group","legacy_group","float64_group")]
    GROUPS, TOL = fa.GROUPS, fa.TOL
    audit.to_csv(directory / "channel_audit.csv", index=False)
    specs = [fusion.GroupSpec(name, tuple(i for i, key in enumerate(names) if key == name),
                              "global" if name in GROUPS[2:] else "spatial")
             for name in GROUPS if name in names]
    meta = dict(pollutant=ds.pollutant, threshold=TOL, grouping=grouping,
                n_valid_cells=int(ds.valid_grid_mask.sum()), training_indices=selected.tolist(),
                changed_from_float32=[i for i in range(ds.F_dim) if names64[i] != names32[i]],
                legacy32_sizes={key:names32.count(key) for key in GROUPS},
                float64_sizes={key:names64.count(key) for key in GROUPS},
                resolved_groups=[asdict(g) for g in specs])
    path = directory / "groups.json"
    hm.atomic_json(path, meta)
    return specs, path, meta


def _check_inputs(ds):
    h, w = ds.config.IMG_SHAPE
    mask = ds.valid_grid_mask
    expected = np.zeros((h, w), dtype=bool)
    if (h, w) == (32, 32):
        expected.ravel()[:999] = True
    elif (h, w) == (32, 40):
        expected[:27, :37] = True
    else:
        raise ValueError(f"Unexpected tensor shape {(h,w)}")
    if not np.array_equal(mask, expected):
        raise ValueError("Unexpected grid mask. Check 999 valid cells and padding.")
    if (ds.conc_img_raw.shape != (720, h, w) or ds.cov_img_full.shape != (720, ds.F_dim, h, w)
            or ds.coord_img.shape != (h, w, 2) or not np.isfinite(ds.coord_img).all()):
        raise ValueError("Concentration, coordinate and covariate grids do not match")
    positions = ds.station_positions
    if (positions.shape != (55, 2) or np.unique(positions, axis=0).shape[0] != 55
            or (positions < 0).any() or (positions >= [h, w]).any() or not mask[tuple(positions.T)].all()):
        raise ValueError("Expected 55 unique valid station cells")
    actual = np.isfinite(ds.conc_img_raw)
    station_cells = np.zeros((h, w), bool)
    station_cells[tuple(positions.T)] = True
    if not (actual == station_cells).all():
        raise ValueError("Expected sparse concentrations at the same 55 station cells in each hour")
    hours = ds.valid_time_indices_original
    if hours.shape != (720,) or not (np.diff(hours) > 0).all():
        raise ValueError("Invalid original hour indices")
    splits = np.load(ds.data_dir / "time_splits.npy", allow_pickle=True).item()
    for key, ids in zip(("train", "val", "test"), np.split(np.arange(720), [504, 612])):
        if not np.array_equal(splits[key], ids):
            raise ValueError(f"Expected chronological 504/108/108 split. Check {key}.")


class Selector:
    """Hold off both checkpoint selection and patience counting until the warmup is over."""
    def __init__(self, first=66, patience=15):
        self.first, self.patience = first, patience
        self.score, self.best = float("inf"), None

    def update(self, epoch, score):
        if epoch < self.first:
            return False
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation score")
        if score < self.score:
            self.best, self.score = epoch, float(score)
        return epoch - self.best >= self.patience


def dataset(cfg, excluded, mode, inner=()):
    view={"train":"mixed","val":"fixed","test":"none"}[mode]
    ds=hm.HybridMaskFusionDataset(cfg,cfg.POLLUTANT,tuple(excluded),mode,hm.d3_variant(cfg),
                                      mask_view=view,fixed_targets=tuple(inner))
    if mode=="train" and cfg.QUICK:
        ds.time_indices=ds.time_indices[:8]
    return ds


def field(model,batch,*,return_parts=False):
    x, obs, known, truth, valid=core.move_batch(batch)
    q=batch["query"].to(hm.DEVICE,non_blocking=True)
    if not torch.equal(q, (valid>0)&(obs==0)):
        raise RuntimeError("Unexpected prediction mask")
    if return_parts:
        return model(x,obs,known,q,return_parts=True),truth
    return model(x,obs,known,q).float(),truth



@torch.no_grad()
def predict(model, loader, *, inner):
    """Gather strictly hidden targets only. Report physical values, no clipping."""
    model.eval()
    ds = loader.dataset
    cfg = ds.config
    split = np.arange(504,612) if inner else np.arange(612,720)
    mode = ("val","fixed") if inner else ("test","none")
    rules.require((ds.mode,ds.mask_view)==mode and np.array_equal(ds.time_indices,split),
                  "Unexpected evaluation period or mask")
    ids = sorted(ds.fixed_targets if inner else ds.outer_heldout)
    rr,cc = ds.station_positions[ids].T
    hr,hc = ds.station_positions[list(ds.outer_heldout)].T
    pieces,idx,hours = [],[],[]
    direct = cfg.ABLATION == "DirectOutput"
    for batch in loader:
        if direct:
            pred,truth = field(model,batch)
            selected = (truth,pred)
        else:
            (pred,alpha,bg,local),truth = field(model,batch,return_parts=True)
            effect = alpha*local
            selected = (truth,pred,bg,effect)
        observed = batch["channel_mask"].bool()
        q = batch["query"].to(pred.device)
        vis = observed.to(pred.device)
        if (int(truth.isfinite().sum())!=len(ids)*len(pred) or not torch.isfinite(truth[:,0,rr,cc]).all()
                or observed[:,0,hr,hc].any() or not (observed.sum((1,2,3))==55-len(ds.outer_heldout)).all()
                or not torch.allclose(pred[vis],batch["known_values"].to(pred.device)[vis],atol=1e-5)
                or not torch.isfinite(pred[q]).all()):
            raise ValueError("Invalid mask, predictions or visible station readings")
        if not direct:
            if (not torch.allclose(pred[q],(bg+effect)[q],atol=2e-6)
                    or not ((alpha>=0)&(alpha<=1)).all()):
                raise ValueError("Invalid decomposition or local gate")
            center=effect.masked_fill(~q,0.).sum((-2,-1))/q.sum((-2,-1))
            if not torch.allclose(center,torch.zeros_like(center),atol=2e-5):
                raise ValueError("Local effect is not centered over unknown cells")
        pieces.append(torch.stack([v[:,0,rr,cc] for v in selected],dim=-1))
        idx.extend(batch["array_idx"].tolist())
        hours.extend(batch["time_idx"].tolist())
    # Station-major to line up with the original held_out table. Use the original
    # physical-unit labels after verifying the normalized target round trip.
    values=torch.cat(pieces).transpose(0,1).reshape(-1,2 if direct else 4).double().cpu().numpy()*ds.fold_std
    values[:,:3]+=ds.fold_mean
    labels=np.asarray(ds.conc_img_raw[split[:,None],rr,cc].T.ravel(),np.float64)
    np.testing.assert_allclose(values[:,0],labels,atol=4e-5,rtol=1e-5)
    rows=dict(station=np.repeat(ids,108),time_idx=np.tile(hours,len(ids)),array_idx=np.tile(idx,len(ids)),
              true=labels,prediction=values[:,1])
    if not direct:
        rows.update(background=values[:,2],effect=values[:,3])
    rules.validate(rows,cfg.METHOD,ids,ds.valid_time_indices_original,inner=inner,ablation=cfg.ABLATION)
    return rows


def _save(path, rows):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**rows)
    tmp.replace(path)
    return rules.digest(path.read_bytes())


def _resume(folder, spec, inner, times):
    phase="select" if inner else "refit"
    marker=folder/(phase+".json")
    if not marker.exists():
        return None
    info=json.loads(marker.read_text(encoding="utf8"))
    tab=folder/(phase+".csv")
    f=folder/("inner.npz" if inner else "outer.npz")
    blob=f.read_bytes()
    rules.require(all(info.get(k)==v for k,v in spec.items()) and info["rows_sha256"]==rules.digest(blob)
                  and info["log_sha256"]==rules.digest(tab.read_bytes()),
                  f"Resume mismatch. Check {folder} or choose a new --out.")
    rows=rules.read_rows(blob)
    rules.validate(rows,info["head"],info["inner" if inner else "outer"],times,inner=inner,
                   ablation=info["ablation"])
    print("  Restored completed "+("selection" if inner else "refit"),flush=True)
    return info,rows


def _spec(cfg,protocol,idx,plan,seed):
    return dict(protocol=protocol,pollutant=cfg.POLLUTANT,head=cfg.METHOD,
                ablation=cfg.ABLATION,fold=idx,
                inner=plan["inner"],outer=plan["outer"],seed=seed,
                cap=cfg.EPOCHS,first=cfg.FIRST_SELECTION,batch_size=cfg.BATCH_SIZE,
                fit_hours=8 if cfg.QUICK else 504)


def select(cfg,groups,folder,protocol,idx,plan,seed,times):
    folder.mkdir(parents=True,exist_ok=True)
    spec=_spec(cfg,protocol,idx,plan,seed)
    cached=_resume(folder,spec,True,times)
    if cached:
        rules.require(cfg.FIRST_SELECTION<=cached[0]["best"]<=cfg.EPOCHS,"Invalid cached epoch")
        return cached
    excluded=tuple(sorted(plan["outer"]+plan["inner"]))
    start=time.monotonic()
    tr=dataset(cfg,excluded,"train")
    val=dataset(cfg,excluded,"val",plan["inner"])
    rules.require((tr.fold_mean,tr.fold_std)==(val.fold_mean,val.fold_std),"Selection and validation use different scalers")
    loader=core.make_loader(val,cfg,shuffle=False)
    engine=hm._engine(cfg,tr,groups,seed)
    rule=Selector(cfg.FIRST_SELECTION,cfg.PATIENCE)
    best_rows=None
    for e in range(1,cfg.EPOCHS+1):
        row=hm._step(cfg,cfg.POLLUTANT,e-1,*engine)
        score=None
        if e>=rule.first:
            rows=predict(engine[0],loader,inner=True)
            score=rules.rmse(rows["true"],rows["prediction"])
        stop=rule.update(e,score)
        if rule.best==e:
            best_rows=rows
        hm._append(folder/"select.csv",dict(row,validation_rmse=score,selected=rule.best))
        if e in (1,cfg.CURRICULUM_EPOCH+1,rule.first) or e%cfg.LOG_INTERVAL==0 or stop:
            label=f"Inner RMSE {score:.5f}  Best epoch {rule.best}" if score is not None else "Warmup"
            print(f"  selection {e:3d}/{cfg.EPOCHS}  loss {row['train']:.5f}  {label}",flush=True)
        if stop:
            break
    rules.require(rule.best is not None and best_rows is not None,"No best epoch selected")
    info=dict(**spec,best=rule.best,inner_rmse=rule.score,selection_epochs=e,
              rows_sha256=_save(folder/"inner.npz",best_rows),
              log_sha256=rules.digest((folder/"select.csv").read_bytes()),
              seconds=round(time.monotonic()-start,3))
    hm.atomic_json(folder/"select.json",info)
    return info,best_rows


def refit(cfg,groups,folder,protocol,idx,plan,seed,times,selection):
    spec=_spec(cfg,protocol,idx,plan,seed)
    rules.require(all(selection[k]==v for k,v in spec.items()),"Changed model or split after selection")
    epochs=selection["best"]
    rules.require(cfg.FIRST_SELECTION<=epochs<=cfg.EPOCHS,"Invalid selected epoch")
    spec.update(epochs=epochs,selection_sha256=rules.digest(rules.encode(selection)))
    cached=_resume(folder,spec,False,times)
    if cached:
        return cached
    start=time.monotonic()
    tr=dataset(cfg,plan["outer"],"train")
    engine=hm._engine(cfg,tr,groups,seed)
    model=engine[0]
    for e in range(1,epochs+1):
        row=hm._step(cfg,cfg.POLLUTANT,e-1,*engine)
        hm._append(folder/"refit.csv",row)
        if e in (1,cfg.CURRICULUM_EPOCH+1,epochs) or e%cfg.LOG_INTERVAL==0:
            print(f"  refit {e:3d}/{epochs}  loss {row['train']:.5f}",flush=True)
    te=dataset(cfg,plan["outer"],"test")
    rules.require((te.fold_mean,te.fold_std)==(tr.fold_mean,tr.fold_std),"Training and test scalers differ")
    rows=predict(model,core.make_loader(te,cfg,shuffle=False),inner=False)
    info=dict(**spec,parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
              rows_sha256=_save(folder/"outer.npz",rows),log_sha256=rules.digest((folder/"refit.csv").read_bytes()),
              seconds=round(time.monotonic()-start,3))
    hm.atomic_json(folder/"refit.json",info)
    return info,rows
