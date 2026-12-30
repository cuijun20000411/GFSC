"""One GFSC instance and one reconstruction head per independent fit."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

import fusion_final_strict as fusion
from adaptive_neighbors import AdaptiveNeighbors
from local_gate import LocalGate, centered_departure
from spatial_background import SpatialBackground


HEADS = ("Background", "Field", "Regional")


def _pool(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-channel spatial means in float32. Mask is B x 1 x H x W."""
    total = values.float().masked_fill(~mask, 0.0).sum((-2, -1), keepdim=True)
    return total / mask.sum((-2, -1), keepdim=True).float().clamp_min(1)


class RegionalNet(fusion.FusionSCUNet):
    """A single set of query coordinates defines the regional level for each hour.

    The caller supplies a boolean mask on valid, unobserved cells, without labels.
    Changing this set may change the offset of the whole unobserved field. Always
    query a region jointly, including during evaluation and map generation.
    """

    def __init__(
        self, base_channels: int, cov_channels: int, groups: list[fusion.GroupSpec],
        variant: fusion.FusionVariant, config: fusion.Config, station_rc,
    ):
        if config.METHOD not in HEADS:
            raise ValueError(f"Unknown reconstruction head: {config.METHOD!r}")
        super().__init__(base_channels, cov_channels, groups, variant, config)
        self.method = config.METHOD
        if base_channels != 7:
            raise ValueError("RegionalNet expects the seven GFSC base channels")
        # Raw environment channels always start here. InputConcat widens
        # the first convolution, without changing the packed data layout.
        self.env_start = base_channels
        # Respect the backbone's ablations. Each retained environmental channel
        # supplies its query mean and its difference from the visible mean.
        channels = [i for g in groups if g.name != variant.ablate_group
                    for i in g.indices] if variant.use_covariates else []
        self.register_buffer("env_indices", torch.tensor(channels, dtype=torch.long))
        # All modules are constructed on CPU before .to(device). Keep the paired
        # backbone's RNG stream unchanged for subsequent group dropout.
        with torch.random.fork_rng(devices=[]):
            self.bg_head = nn.Sequential(
                nn.Linear(7 + 2 * len(channels), 16), nn.SiLU(), nn.Linear(16, 1)
            )
        # Start exactly at the contemporaneous visible-station mean.
        nn.init.zeros_(self.bg_head[-1].weight)
        nn.init.zeros_(self.bg_head[-1].bias)
        spatial = [g for g in groups if variant.use_covariates
                   and g.kind == "spatial" and g.name != variant.ablate_group]
        with torch.random.fork_rng(devices=[]):
            self.neighbors = AdaptiveNeighbors(
                config.IMG_SHAPE, station_rc, spatial, k=config.NEIGHBOR_K
            )
        if self.method == "Background":
            # Initializing the complete backbone first preserves the paired RNG
            # stream. Prune unused modules before creating the optimizer.
            del self.up4, self.up3, self.up2, self.dec3, self.dec2, self.dec1, self.out_conv
            self.decoder2_adapter = self.decoder1_adapter = None
        else:
            self.local_gate = LocalGate(self.neighbors.group_count)
        if self.method != "Regional":
            with torch.random.fork_rng(devices=[]):
                self.spatial_background = SpatialBackground(channels=256)

    def _prepare_inputs(
        self, inputs: torch.Tensor, observed_mask: torch.Tensor,
        known_values: torch.Tensor, query: torch.Tensor, *, need_support: bool,
    ):
        if (inputs.ndim != 4 or inputs.size(1) != self.env_start + self.cov_channels
                or query.dtype != torch.bool
                or query.shape != inputs[:, :1].shape
                or observed_mask.shape != query.shape or known_values.shape != query.shape):
            raise ValueError("Expected a boolean query matching the B x 1 x H x W station masks")
        visible = observed_mask > 0
        invalid = ((query & visible).flatten(1).any(1)
                   | ~query.flatten(1).any(1) | ~visible.flatten(1).any(1))
        if invalid.any():
            raise ValueError("Every hour needs nonempty, disjoint visible and query sets")

        # Use the same visible set for all label-derived features.
        known = known_values.float().masked_fill(~visible, 0.0)
        mean = _pool(known, visible)
        variance = _pool((known - mean).square(), visible)
        spread = variance.clamp_min(1e-12).sqrt()
        filled = torch.where(visible, known, mean)
        args = (visible, known, inputs[:, self.env_start:], mean, spread)
        if not need_support:
            neighbors = self.neighbors(*args)
            support = None
        else:
            neighbors, support = self.neighbors(*args, return_support=True)
        # Preserve the old fallback statistics at padded cells only.
        fallback = torch.cat((mean, torch.where(variance < 1e-12, 1., spread)), 1)
        neighbors = torch.where(visible | query, neighbors, fallback)
        x = torch.cat((filled, neighbors, inputs[:, 3:]), dim=1)
        return x, visible, known, mean, spread, neighbors, support

    def forward(
        self, inputs: torch.Tensor, observed_mask: torch.Tensor,
        known_values: torch.Tensor, query: torch.Tensor, *, return_parts: bool = False,
    ):
        x, visible, known, mean, spread, neighbors, support = self._prepare_inputs(
            inputs, observed_mask, known_values, query, need_support=self.method != "Background"
        )
        if self.method == "Background":
            fused = super().forward(x, visible.float(), known, bottleneck_only=True)
        else:
            raw, fused = super().forward(x, visible.float(), known, return_bottleneck=True)
            raw = raw.float()

        # The seven scalars are visible mean/std, mean neighbor departure,
        # local spread, two centroid differences and nearest-visible distance.
        context = _pool(x[:, 1:7], query)
        features = [mean, spread, context[:, 0:1] - mean, context[:, 1:2],
                    context[:, 3:5] - _pool(x[:, 4:6], visible), context[:, 5:6]]
        if self.env_indices.numel():
            env = x[:, self.env_start:].index_select(1, self.env_indices)
            q_env = _pool(env, query)
            features.extend((q_env, q_env - _pool(env, visible)))
        offset = self.bg_head(torch.cat(features, dim=1).flatten(1)).float()
        level = mean + offset[:, :, None, None]
        background = level if self.method == "Regional" else self.spatial_background(
            level, neighbors[:, :1], fused, query
        )
        if self.method == "Background":
            prediction = torch.where(visible, known, background)
            if return_parts:
                return prediction, torch.zeros_like(background), background, torch.zeros_like(background)
            return prediction
        alpha = self.local_gate(support, query)
        local = centered_departure(raw, alpha, query)
        prediction = torch.where(visible, known, background + alpha * local)
        if return_parts:
            return prediction, alpha, background.expand_as(prediction), local
        return prediction


def regional_loss(config, pollutant, prediction, target, valid_grid_mask, observed_mask):
    """Original E1 objective plus hourly mean and centered Smooth L1 terms.

    Only finite labels at valid, hidden cells supervise predictions. Center the
    error within each hour, equivalent to subtracting the prediction and label
    means separately. A singleton query has no identifiable local variation.
    """
    if (prediction.ndim != 4 or prediction.size(1) != 1
            or any(t.shape != prediction.shape for t in (target, valid_grid_mask, observed_mask))):
        raise ValueError("Expected B x 1 x H x W predictions, targets and masks")
    valid = valid_grid_mask > 0
    query = torch.isfinite(target) & valid & (observed_mask == 0)
    pred = prediction.float().masked_fill(~valid, 0.0)
    labels = target.float().masked_fill(~query, torch.nan)
    total, parts = fusion.fusion_loss(config, pollutant, pred, labels, valid.float())
    error = (pred - labels.masked_fill(~query, 0.0)).masked_fill(~query, 0.0)
    mean_error = _pool(error, query)
    background = F.smooth_l1_loss(mean_error, torch.zeros_like(mean_error), reduction="none")
    centered_error = error - mean_error
    local = F.smooth_l1_loss(centered_error, torch.zeros_like(error), reduction="none")
    counts = query.sum((-2, -1), keepdim=True)
    parts["background"] = background.sum() / (counts > 0).sum().clamp_min(1)
    parts["local"] = _pool(local, query).sum() / (counts > 1).sum().clamp_min(1)
    total = total + config.BG_WEIGHT * parts["background"] + config.LOCAL_WEIGHT * parts["local"]
    return total, parts
