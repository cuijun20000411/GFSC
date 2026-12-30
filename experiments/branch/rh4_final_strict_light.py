"""Shared data loader, masked spatial losses."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

GLOBAL_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class Config:
    EXPECTED_FEATURE_DIMS = {"no2": 39, "o3": 39, "pm25": 40}
    PREFETCH_FACTOR = 4


class SpatialInpaintDatasetLOOCV(Dataset):
    def __init__(
        self,
        config: Config,
        pollutant: str,
        mask_station_idx: int = -1,
        mode: str = "train",
    ):
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported mode: {mode}")

        self.config = config
        self.pollutant = pollutant
        self.mask_station_idx = mask_station_idx
        self.mode = mode
        self.mask_ratio = config.START_MASK_RATIO
        self.data_dir = Path(config.DATA_ROOT_DIR, pollutant)

        raw_conc_path = self.data_dir / "conc_img_raw.npy"

        self.conc_img_raw = np.load(raw_conc_path, mmap_mode="r")
        self.cov_img_full = np.load(self.data_dir / "cov_img_full.npy", mmap_mode="r")
        self.coord_img = np.load(self.data_dir / "coord_img.npy")
        self.valid_time_indices_original = np.load(
            self.data_dir / "valid_time_indices.npy"
        )
        self.station_positions = np.load(
            self.data_dir / "station_positions.npy"
        ).astype(np.int64)
        time_splits = np.load(
            self.data_dir / "time_splits.npy", allow_pickle=True
        ).item()
        self.time_indices = np.asarray(time_splits[mode], dtype=np.int64)
        self.train_time_indices = np.asarray(time_splits["train"], dtype=np.int64)

        valid_mask_path = self.data_dir / "valid_grid_mask.npy"

        self.valid_grid_mask = np.load(valid_mask_path).astype(np.float32)
        self.coord_feat = self.coord_img.transpose(2, 0, 1).astype(np.float32)
        self.total_stations = len(self.station_positions)
        self.F_dim = int(self.cov_img_full.shape[1])
        expected_dim = config.EXPECTED_FEATURE_DIMS.get(pollutant)
        if expected_dim is not None and self.F_dim != expected_dim:
            raise ValueError(
                f"{pollutant}: expected {expected_dim} feature channels, "
                f"got {self.F_dim}"
            )
        self.base_channels = 7
        self.total_in_dim = self.base_channels + self.F_dim

        if not (-1 <= mask_station_idx < self.total_stations):
            raise IndexError("mask_station_idx is outside the station list")

        # Only HybridMaskFusionDataset fits its scaler, after all outer stations
        # are removed. This base class never reads a target to fit statistics.

    def __len__(self) -> int:
        return len(self.time_indices)

    def set_mask_ratio(self, ratio: float) -> None:
        self.mask_ratio = float(np.clip(ratio, 0.0, 1.0))

    def _to_fold_normalized(self, stored_img: np.ndarray) -> np.ndarray:
        return ((stored_img - self.fold_mean) / self.fold_std).astype(np.float32)


def masked_total_variation(
    pred: torch.Tensor, valid_grid_mask: torch.Tensor
) -> torch.Tensor:
    vertical_mask = valid_grid_mask[:, :, 1:, :] * valid_grid_mask[:, :, :-1, :]
    horizontal_mask = valid_grid_mask[:, :, :, 1:] * valid_grid_mask[:, :, :, :-1]
    vertical = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
    horizontal = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
    return (vertical * vertical_mask).sum() / vertical_mask.sum().clamp_min(1.0) + (
        horizontal * horizontal_mask
    ).sum() / horizontal_mask.sum().clamp_min(1.0)


def masked_laplacian_penalty(
    pred: torch.Tensor,
    valid_grid_mask: torch.Tensor,
    diffusion_coeff: float,
) -> torch.Tensor:
    if pred.shape[-2] < 3 or pred.shape[-1] < 3:
        return pred.new_tensor(0.0)
    center = pred[:, :, 1:-1, 1:-1]
    laplacian = (
        pred[:, :, 2:, 1:-1]
        + pred[:, :, :-2, 1:-1]
        + pred[:, :, 1:-1, 2:]
        + pred[:, :, 1:-1, :-2]
        - 4.0 * center
    )
    stencil_mask = (
        valid_grid_mask[:, :, 1:-1, 1:-1]
        * valid_grid_mask[:, :, 2:, 1:-1]
        * valid_grid_mask[:, :, :-2, 1:-1]
        * valid_grid_mask[:, :, 1:-1, 2:]
        * valid_grid_mask[:, :, 1:-1, :-2]
    )
    residual_sq = (diffusion_coeff * laplacian).pow(2)
    return (residual_sq * stencil_mask).sum() / stencil_mask.sum().clamp_min(1.0)

def make_loader(
    dataset: Dataset,
    config: Config,
    shuffle: bool,
    batch_size: int | None = None,
) -> DataLoader:
    generator = torch.Generator().manual_seed(GLOBAL_SEED)
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size or config.BATCH_SIZE,
        "shuffle": shuffle,
        "num_workers": config.NUM_WORKERS,
        "worker_init_fn": seed_worker,
        "generator": generator,
        "pin_memory": DEVICE.type == "cuda",
    }
    if config.NUM_WORKERS > 0:
        kwargs["prefetch_factor"] = config.PREFETCH_FACTOR
        # Workers must be recreated each epoch so the updated curriculum
        # mask_ratio is visible inside Dataset.__getitem__.
        kwargs["persistent_workers"] = False
    return DataLoader(**kwargs)


def move_batch(batch: dict) -> tuple[torch.Tensor, ...]:
    return (
        batch["input"].to(DEVICE, non_blocking=True),
        batch["channel_mask"].to(DEVICE, non_blocking=True),
        batch["known_values"].to(DEVICE, non_blocking=True),
        batch["target"].to(DEVICE, non_blocking=True),
        batch["valid_grid_mask"].to(DEVICE, non_blocking=True),
    )

