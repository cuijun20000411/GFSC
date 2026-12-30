"""Station-level neural comparators using the same masks and folds as GFSC."""
from __future__ import annotations

import json

import numpy as np
import torch

import fit
import legacy
import recent
import rh4_final_strict_light as core
import train as hm


def _engine(cfg, dataset, seed):
    """Initialize selection and refitting identically, apart from the visible data."""
    hm.seed_everything(seed)
    backend = recent if cfg.METHOD in recent.METHODS else legacy
    model = backend.build(cfg.METHOD, cfg, None, dataset.station_positions).to(hm.DEVICE)
    loader = core.make_loader(dataset, cfg, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    # The refit uses a prefix of the same schedule as the selection stage.
    schedule = None
    if cfg.METHOD != "NeighborTransformer":
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg.LR, steps_per_epoch=len(loader), epochs=cfg.EPOCHS)
    amp = hm.USE_AMP and cfg.METHOD not in (*recent.METHODS, "NeighborTransformer")
    scaler = (torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=amp))
    return model, loader, optimizer, schedule, scaler


def _step(cfg, epoch, model, loader, optimizer, schedule, scaler):
    ds = loader.dataset
    ratio = cfg.START_MASK_RATIO if epoch < cfg.CURRICULUM_EPOCH else cfg.FINAL_MASK_RATIO
    ds.set_epoch(epoch)
    ds.set_mask_ratio(ratio)
    model.train()
    losses = []
    counts = [0, 0]
    for batch in loader:
        inputs, observed, known, targets, valid = core.move_batch(batch)
        query = batch["query"].to(hm.DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=hm.DEVICE.type, enabled=scaler.is_enabled()):
            if cfg.METHOD in recent.METHODS:
                loss = model.nll(inputs, observed, known, query, targets)
            else:
                pred = model(inputs, observed, known, query)
                loss = legacy.loss(cfg.METHOD, pred, targets, inputs, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        losses.append(loss.detach().float())
        for j in range(2):
            counts[j] += int((batch["mask_type"] == j + 1).sum())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if schedule is not None:
            schedule.step()
    if counts != [len(ds) // 2] * 2:
        raise RuntimeError("Unexpected number of training samples by mask type")
    return dict(epoch=epoch + 1, mask_ratio=ratio, train=torch.stack(losses).mean().item(),
                random_n=counts[0], block_n=counts[1], lr_end=optimizer.param_groups[0]["lr"])


@torch.no_grad()
def validate(model, loader):
    model.eval()
    errors = []
    for batch in loader:
        pred, true = fit.field(model, batch)
        take = torch.isfinite(true)
        errors.append((pred[take] - true[take]).double())
    err = torch.cat(errors)
    if err.numel() != len(loader.dataset) * len(loader.dataset.fixed_targets):
        raise RuntimeError("Validation sites do not match the inner holdout")
    return float(err.square().mean().sqrt()) * loader.dataset.fold_std


def select(cfg, folder, outer, inner, seed):
    excluded = tuple(sorted(outer + inner))
    if len(inner) != len(outer) or not inner or len(set(excluded)) != len(excluded):
        raise ValueError("Invalid inner and outer folds")
    spec = dict(outer=outer, inner=inner, seed=seed, pollutant=cfg.POLLUTANT, method=cfg.METHOD)
    marker = folder / "selection.json"
    if marker.is_file():
        rec = json.loads(marker.read_text(encoding="utf-8"))
        if any(rec[k] != v for k, v in spec.items()) or not cfg.FIRST_SELECTION <= rec["best"] <= cfg.EPOCHS:
            raise ValueError("Selection metadata mismatch. Use a new --out directory.")
        return rec
    ds = fit.dataset(cfg, excluded, "train")
    val = fit.dataset(cfg, excluded, "val", inner)
    if (ds.fold_mean, ds.fold_std) != (val.fold_mean, val.fold_std):
        raise ValueError("Inconsistent fold normalization in selection")
    loader = core.make_loader(val, cfg, shuffle=False)
    engine = _engine(cfg, ds, seed)
    rule = fit.Selector(cfg.FIRST_SELECTION, cfg.PATIENCE)
    for e in range(1, cfg.EPOCHS + 1):
        row = _step(cfg, e - 1, *engine)
        score = validate(engine[0], loader) if e >= rule.first else None
        stop = rule.update(e, score)
        hm._append(folder / "selection.csv", dict(row, validation_rmse=score, selected=rule.best))
        if e in (1, cfg.CURRICULUM_EPOCH + 1, rule.first) or e % cfg.LOG_INTERVAL == 0 or stop:
            print(f"  Select {e}/{cfg.EPOCHS}  loss={row['train']:.5f}  best={rule.best}", flush=True)
        if stop:
            break
    if rule.best is None:
        raise RuntimeError("No epoch selected")
    rec = dict(spec, best=rule.best, inner_rmse=rule.score, selection_epochs=e)
    hm.atomic_json(marker, rec)
    return rec


@torch.no_grad()
def predict(model, test, held):
    """Return rows in station-major order, with all 108 test hours per station."""
    model.eval()
    rr, cc = test.station_positions[sorted(held)].T
    out, times = [], []
    for batch in core.make_loader(test, test.config, shuffle=False):
        values, truth = fit.field(model, batch)
        if (not torch.isfinite(truth[:, 0, rr, cc]).all()
                or int(truth.isfinite().sum()) != len(rr) * len(values)
                or not (batch["channel_mask"][:, 0, rr, cc] == 0).all()):
            raise ValueError("Test observations do not match the outer holdout")
        mask = batch["channel_mask"].bool().to(hm.DEVICE)
        if not torch.allclose(values[mask], batch["known_values"].to(hm.DEVICE)[mask], atol=1e-5):
            raise ValueError("Visible readings changed during inference")
        out.append(values[:, 0, rr, cc].double().cpu().numpy() * test.fold_std + test.fold_mean)
        times.extend(batch["time_idx"].tolist())
    pred = np.concatenate(out)
    if (pred.shape != (108, len(held)) or not np.isfinite(pred).all()
            or not np.array_equal(times, test.valid_time_indices_original[612:])):
        raise ValueError("Invalid test hours or predictions")
    return pred.T.ravel()


def deep(cfg, folder, outer, inner, seed):
    rec = select(cfg, folder, outer, inner, seed)
    train = fit.dataset(cfg, outer, "train")
    test = fit.dataset(cfg, outer, "test")
    if (train.fold_mean, train.fold_std) != (test.fold_mean, test.fold_std):
        raise ValueError("Inconsistent normalization in refitting")
    engine = _engine(cfg, train, seed)
    model = engine[0]
    for e in range(1, rec["best"] + 1):
        row = _step(cfg, e - 1, *engine)
        hm._append(folder / "fit.csv", row)
        if e in (1, rec["best"]) or e % cfg.LOG_INTERVAL == 0:
            print(f"  Refit {e}/{rec['best']}  loss={row['train']:.5f}", flush=True)
    if cfg.SAVE_WEIGHTS:
        hm._weights(model, folder)
    rec.update(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               lr=cfg.LR, batch_size=cfg.BATCH_SIZE, fit_hours=len(train), epoch_cap=cfg.EPOCHS,
               first_selection=cfg.FIRST_SELECTION, weights_saved=cfg.SAVE_WEIGHTS)
    return predict(model, test, outer), rec
