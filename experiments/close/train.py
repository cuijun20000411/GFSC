"""GFSC direct fields. The query is always all unknown valid cells."""
from __future__ import annotations

import csv
import json
import os
import random

from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from scipy.ndimage import distance_transform_edt

import rh4_final_strict_light as core
import fusion_final_strict as fusion
from hybrid_masking import (
    balanced_mask_kind,
    deterministic_validation_seed,
    select_masked_stations,
)

GLOBAL_SEED = 42
DEVICE = core.DEVICE
USE_AMP = core.USE_AMP


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class D3Config(fusion.Config):
    """The runner trains each pollutant and each candidate independently."""

    MODEL_VERSION = "gfsc_branch_v1"
    METHOD = "Field"
    ABLATION = "Full"
    POLLUTANT = "no2"  # The runner sets a separate config instance for each model.
    NEIGHBOR_K = 8
    FIRST_SELECTION = 66
    BG_WEIGHT = 0.1
    LOCAL_WEIGHT = 0.1
    MASKING_PROTOCOL_VERSION = "balanced_random_nearest_block_v1"
    VALIDATION_MASK_SEED = 42
    USE_SCB_ATTENTION = False
    GROUP_WIDTH = 8
    GROUP_DROPOUT = 0.25
    GATE_BIAS = -3.0
    IMPORTANCE_BETA = 0.0
    START_MASK_RATIO = 0.05
    FINAL_MASK_RATIO = 0.25
    CURRICULUM_EPOCH = 50
    HUBER_WEIGHT = 0.8
    MSE_WEIGHT = 0.2
    DIFFUSION_COEFF = 0.1
    TV_WEIGHTS = {"no2": 0.01, "o3": 0.10, "pm25": 0.05}
    LAPLACIAN_WEIGHTS = {"no2": 0.01, "o3": 0.01, "pm25": 0.01}
    LR = 1e-4
    WEIGHT_DECAY = 1e-5
    EPOCHS = 150
    PATIENCE = 15
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    LOG_INTERVAL = 10



def d3_variant(config: D3Config) -> fusion.FusionVariant:
    return fusion.FusionVariant(
        code="D3HM",
        description="D3 with balanced random and contiguous spatial masking",
        use_covariates=True,
        bottleneck_fusion=True,
        decoder_fusion=True,
        group_dropout=float(config.GROUP_DROPOUT),
        ablate_group=None,
    )


class HybridMaskFusionDataset(fusion.FusionDataset):
    """Strict outer holdout with balanced random/block inner masking.

    ``outer_heldout`` may contain one station (LOSO), several stations
    (spatial-block validation), or be empty (full-region model).  The fold
    scaler is fitted only on the training-time observations from available stations.
    Use mixed training masks and a fixed validation region.
    """

    MASK_CODES = {"none": 0, "random": 1, "block": 2, "fixed": 3}

    def __init__(
        self,
        config: D3Config,
        pollutant: str,
        outer_heldout: list[int] | tuple[int, ...],
        mode: str,
        variant: fusion.FusionVariant,
        mask_view: str = "mixed",
        fixed_targets=(),
    ):
        if mask_view not in {"mixed", "random", "block", "none", "fixed"}:
            raise ValueError(f"Unsupported mask_view: {mask_view}")
        if mode == "test" and mask_view != "none":
            raise ValueError("Test data must use mask_view='none'")
        if mode in {"train", "val"} and mask_view == "none":
            raise ValueError("Training/validation requires a masking view")
        heldout = tuple(sorted({int(value) for value in outer_heldout}))
        self.fixed_targets = tuple(sorted(set(map(int, fixed_targets))))
        if mask_view == "fixed":
            if mode != "val" or not self.fixed_targets or not set(self.fixed_targets) < set(heldout):
                raise ValueError("Fixed validation needs an inner subset and a separate outer holdout")
        elif self.fixed_targets:
            raise ValueError("Fixed targets only belong in fixed validation")
        self.outer_heldout = heldout
        self.mask_view = mask_view
        self.current_epoch = 0

        # The base constructor is used only for loading/auditing data.  Its
        # single-station masking is bypassed because __getitem__ is replaced.
        super().__init__(config, pollutant, -1, mode=mode, variant=variant)
        if any(index < 0 or index >= self.total_stations for index in heldout):
            raise IndexError("outer_heldout contains an invalid station id")
        self.candidate_stations = np.asarray(
            [index for index in range(self.total_stations) if index not in heldout],
            dtype=np.int64,
        )
        if len(self.candidate_stations) < 2:
            raise ValueError("At least two non-held-out stations are required")

        # Re-fit normalization after excluding the complete outer holdout.
        train_raw = np.asarray(self.conc_img_raw[self.train_time_indices])
        rows, cols = self.station_positions[self.candidate_stations].T
        fit_values = train_raw[:, rows, cols].reshape(-1)
        fit_values = fit_values[np.isfinite(fit_values)]
        if fit_values.size == 0:
            raise ValueError("No finite training labels outside the outer holdout")
        self.fold_mean = float(fit_values.mean())
        self.fold_std = float(fit_values.std())
        if self.fold_std < 1e-8:
            self.fold_std = 1.0

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _validation_rng(self, current_t: int, mask_kind: str) -> np.random.Generator:
        seed = deterministic_validation_seed(
            self.config.VALIDATION_MASK_SEED, current_t, self.pollutant,
            self.outer_heldout, mask_kind,
        )
        return np.random.default_rng(seed)

    def _mask_kind(self, sample_index: int) -> str:
        if self.mask_view != "mixed":
            return self.mask_view
        if self.mode != "train":
            raise RuntimeError("Mixed masks are only allowed in the training split")
        # Exact balance (difference at most one sample) without a tunable mixing
        # probability.  Epoch parity lets every time index see both mask types.
        return balanced_mask_kind(sample_index, self.current_epoch)

    def _select_targets(
        self, sample_index: int, current_t: int, mask_kind: str
    ) -> list[int]:
        candidates = self.candidate_stations
        number = max(1, int(round(len(candidates) * self.mask_ratio)))
        # Centered supervision needs at least two hidden stations.
        if self.mode=="train":
            number = max(number, 2)
        number = min(number, len(candidates)-1)
        rng = None if self.mode == "train" else self._validation_rng(current_t, mask_kind)
        return select_masked_stations(
            candidates, self.station_positions, number, mask_kind, rng=rng
        )

    def __getitem__(self, idx: int) -> dict:
        array_idx = int(self.time_indices[idx])
        original_time_idx = int(self.valid_time_indices_original[array_idx])
        sparse = self._to_fold_normalized(
            np.asarray(self.conc_img_raw[array_idx], dtype=np.float32)
        ).copy()
        covariates = np.asarray(self.cov_img_full[array_idx], dtype=np.float32).copy()
        if not np.isfinite(covariates).all():
            raise ValueError(f"{self.pollutant}: non-finite covariates at array index {array_idx}")
        target = np.full(self.config.IMG_SHAPE, np.nan, dtype=np.float32)

        # The held-out union is always hidden. For inner validation only
        # fixed_targets contribute labels. Coordinates alone define queries.
        supervised = np.zeros(self.config.IMG_SHAPE, dtype=bool)
        for station_idx in self.outer_heldout:
            row, col = self.station_positions[station_idx]
            value = sparse[row, col]
            sparse[row, col] = np.nan
            if self.mode == "test" or station_idx in self.fixed_targets:
                target[row, col] = value
                supervised[row, col] = True

        mask_kind = "none"
        selected: list[int] = []
        if self.mask_view == "fixed":
            mask_kind = "fixed"
            selected = list(self.fixed_targets)
        elif self.mode in {"train", "val"}:
            mask_kind = self._mask_kind(idx)
            selected = self._select_targets(idx, array_idx, mask_kind)
            for station_idx in selected:
                row, col = self.station_positions[station_idx]
                target[row, col] = sparse[row, col]
                supervised[row, col] = True
                sparse[row, col] = np.nan

        observed_mask = np.isfinite(sparse) & (self.valid_grid_mask > 0)
        full_map = self.mode=="test" and not self.outer_heldout
        if ((not supervised.any() and not full_map) or (supervised & observed_mask).any()
                or not np.array_equal(supervised, np.isfinite(target))):
            raise ValueError("Supervision must use complete, hidden targets")
        known_values = sparse.copy()
        observed_values = sparse[observed_mask]
        sample_mean = float(observed_values.mean()) if observed_values.size else 0.0
        # Slots 1 and 2 are computed by RegionalNet after applying the mask.
        filled = np.where(observed_mask, sparse, sample_mean).astype(np.float32)
        context = np.zeros((3, *sparse.shape), dtype=np.float32)
        context[2].fill(sample_mean)
        distance = distance_transform_edt(~observed_mask).astype(np.float32)
        valid_distance = distance[self.valid_grid_mask > 0]
        maximum = float(valid_distance.max()) if valid_distance.size else float(distance.max())
        distance /= max(maximum, 1.0)
        distance *= self.valid_grid_mask

        base_features = np.concatenate(
            [filled[None], context, self.coord_feat, distance[None]], axis=0
        ).astype(np.float32)
        model_input = np.concatenate([base_features, covariates], axis=0)
        if not self.fusion_variant.use_covariates:
            model_input = model_input[: self.base_channels]
        infer_mask = ((self.valid_grid_mask > 0) & (~observed_mask)).astype(np.float32)
        known_values = np.nan_to_num(
            known_values, nan=sample_mean, posinf=sample_mean, neginf=sample_mean
        ).astype(np.float32)

        return {
            "input": torch.from_numpy(model_input),
            # In every phase the network receives the geometry of all missing cells.
            # Only the separated target channel contains supervised observations.
            "query": torch.from_numpy(infer_mask[None].astype(bool)),
            "channel_mask": torch.from_numpy(observed_mask[None].astype(np.float32)),
            "known_values": torch.from_numpy(known_values[None]),
            "target": torch.from_numpy(target[None]),
            "infer_mask": torch.from_numpy(infer_mask[None]),
            "valid_grid_mask": torch.from_numpy(self.valid_grid_mask[None]),
            "time_idx": original_time_idx,
            "array_idx": array_idx,
            "mask_type": self.MASK_CODES[mask_kind],
            "masked_station_count": len(selected),
        }



def _engine(cfg, dataset, groups, seed):
    """Recreate model, RNG, optimizer and schedule from scratch, including at refit."""
    from ablations import build
    seed_everything(seed)
    # Static geometry excludes every site in the held-out region.
    allowed = dataset.station_positions[dataset.candidate_stations]
    if dataset.base_channels != 7:
        raise ValueError("Expected the seven GFSC observation channels")
    model = build(cfg.ABLATION, cfg, groups, allowed, dataset.F_dim)
    model = model.to(DEVICE)
    train = core.make_loader(dataset,cfg,shuffle=True)
    opt = optim.AdamW(model.parameters(),lr=cfg.LR,weight_decay=cfg.WEIGHT_DECAY)
    # The refit uses a prefix of the SAME OneCycle schedule, never a shortened cycle.
    sch = optim.lr_scheduler.OneCycleLR(
        opt,max_lr=cfg.LR,steps_per_epoch=len(train),epochs=cfg.EPOCHS)
    amp = USE_AMP
    scaler = (torch.amp.GradScaler("cuda",enabled=amp) if hasattr(torch.amp,"GradScaler")
              else torch.cuda.amp.GradScaler(enabled=amp))
    return model,train,opt,sch,scaler


def _step(cfg,pol,epoch,model,train,opt,sch,scaler):
    from regional_model import regional_loss
    ds=train.dataset
    ratio=cfg.START_MASK_RATIO if epoch<cfg.CURRICULUM_EPOCH else cfg.FINAL_MASK_RATIO
    ds.set_epoch(epoch)
    ds.set_mask_ratio(ratio)
    model.train()
    terms=[]
    counts=[0,0]
    for batch in train:
        inputs,observed,known,targets,valid=core.move_batch(batch)
        query=batch["query"].to(DEVICE,non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type,enabled=scaler.is_enabled()):
            pred=model(inputs,observed,known,query)
            # Mean and centred errors depend on the final prediction only.
            # Keep the identical objective even for direct regression so the
            # readout contrast never also changes the supervision.
            loss,parts=regional_loss(cfg,pol,pred,targets,valid,observed)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        z=loss.new_zeros(())
        vals=[loss,parts["supervised"],parts.get("tv",z),parts.get("laplacian",z),
              parts.get("background",z),parts.get("local",z)]
        terms.append(torch.stack([x.detach().float() for x in vals]))
        for j in range(2):
            counts[j]+=int((batch["mask_type"]==j+1).sum())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        if sch is not None:
            sch.step()
    if counts!=[len(ds)//2,len(ds)//2]:
        raise RuntimeError("Unexpected number of training samples by view")
    avg=torch.stack(terms).mean(dim=0).cpu().tolist()
    return dict(epoch=epoch+1,mask_ratio=ratio,train=avg[0],supervised=avg[1],tv=avg[2],
                laplacian=avg[3],background=avg[4],local=avg[5],random_n=counts[0],
                block_n=counts[1],lr_end=opt.param_groups[0]["lr"])


def _append(path,row):
    with path.open("w" if row["epoch"]==1 else "a",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=row.keys())
        if row["epoch"]==1:
            writer.writeheader()
        writer.writerow(row)


def _weights(model,out):
    path=out/"best.pth"
    tmp=path.with_suffix(".tmp")
    torch.save(model.state_dict(),tmp)
    os.replace(tmp,path)


