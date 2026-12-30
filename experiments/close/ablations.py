"""Single-module replacements for the three frozen GFSC_Branch variants.

All models retain the original station mask, observation statistics, neighbor
geometry, valid-cell query and per-head fusion locations except for the module
under test. Construct the paired branch first to keep shared initialization.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from adaptive_neighbors import AdaptiveNeighbors
import fusion_final_strict as fusion
from regional_model import RegionalNet
from train import d3_variant

METHODS = ("FixedNeighbors", "InputConcat", "DirectOutput")
ALL = ("Full",) + METHODS


class _UniformNeighbors(AdaptiveNeighbors):
    """Use the frozen geometry, tie breaking, masks and support definitions."""

    def __init__(self, shape, station_rc, spatial_groups, k):
        super().__init__(shape, station_rc, spatial_groups, k)
        del self.score, self.decay_logit

    def forward(self, observed, known, covariates, mean, spread, *, inspect=False,
                return_support=False):
        if inspect and return_support:
            raise ValueError("Request neighbor identities or support separately")
        with torch.autocast(device_type=known.device.type, enabled=False):
            visible = observed.bool()
            selected, ok = self._select(visible)
            ids = self.flat[selected]
            weights = ok.float() / ok.sum(-1, keepdim=True)
            samples = self._take(
                known.float().masked_fill(~visible, 0).flatten(2).transpose(1, 2), ids
            ).squeeze(-1)
            avg = (samples * weights).sum(-1)
            var = ((samples - avg.unsqueeze(-1)).square() * weights).sum(-1)
            std = var.clamp_min(1e-12).sqrt().masked_fill(var <= 0, 0.)
            field = torch.stack([avg, std], 1).reshape(-1, 2, *self.shape)
            if inspect:
                return field, ids, weights
            if not return_support:
                return field
            # The output gate still sees the nearest distance, relative
            # dispersion and the per-group environmental mismatch.
            offsets = self.offsets.unsqueeze(0).expand(len(known), -1, -1, -1)
            nearest = offsets.gather(2, selected[..., :1, None].expand(-1, -1, -1, 2))
            distance = nearest.square().sum(-1).sqrt().squeeze(-1)
            scale = spread.flatten(1).float().clamp_min(0.1)
            support = [distance.log1p(), (std / scale).log1p()]
            for i in range(self.group_count):
                channels = getattr(self, f"group_{i}")
                x = covariates.float().index_select(1, channels).flatten(2).transpose(1, 2)
                mismatch = (self._take(x, ids) - x.unsqueeze(2)).abs().mean(-1)
                support.append((weights * mismatch.log1p()).sum(-1))
            return field, torch.stack(support, 1).reshape(
                len(known), len(support), *self.shape
            )


class _DirectOutput(RegionalNet):
    """Keep the selected branch's learned features and regress concentration.

    NO2 has no local decoder. Project its fused bottleneck with a 1x1
    convolution and upsample directly. O3 and PM2.5 retain their trained
    decoder architecture and original 1x1 readout at the fine resolution.
    There is no regional offset, mean centering or local amplitude gate.
    """

    def __init__(self, *args):
        super().__init__(*args)
        del self.bg_head, self.env_indices
        if self.method != "Regional":
            del self.spatial_background
        if self.method == "Background":
            with torch.random.fork_rng(devices=[]):
                self.coarse = nn.Conv2d(256, 1, 1)
        else:
            del self.local_gate

    def forward(self, inputs, observed_mask, known_values, query, *, return_parts=False):
        if return_parts:
            raise ValueError("DirectOutput has no background or local decomposition")
        x, visible, known, *_ = self._prepare_inputs(
            inputs, observed_mask, known_values, query, need_support=False
        )
        if self.method == "Background":
            fused = fusion.FusionSCUNet.forward(self, x, visible.float(), known, bottleneck_only=True)
            raw = F.interpolate(self.coarse(fused).float(), size=known.shape[-2:],
                                mode="bilinear", align_corners=False)
            return torch.where(visible, known, raw)
        return fusion.FusionSCUNet.forward(self, x, visible.float(), known).float()


def build(name, cfg, groups, station_rc, cov_count=None):
    """Create one CPU model from a frozen head and an explicit ablation name."""
    if name not in ALL:
        raise ValueError(f"Unknown GFSC variant {name!r}")
    channels = sorted(i for g in groups for i in g.indices)
    if cov_count is None:
        cov_count = len(channels)
    if not channels or channels != list(range(cov_count)):
        raise ValueError("Expected exactly one group per environmental channel")
    model_class = _DirectOutput if name == "DirectOutput" else RegionalNet
    model = model_class(7, cov_count, groups, d3_variant(cfg), cfg, station_rc)
    if name == "FixedNeighbors":
        spatial = [g for g in groups if g.kind == "spatial"]
        with torch.random.fork_rng(devices=[]):
            model.neighbors = _UniformNeighbors(
                cfg.IMG_SHAPE, station_rc, spatial, cfg.NEIGHBOR_K
            )
    elif name == "InputConcat":
        # FusionSCUNet sends the first base_channels into enc1. Preserve
        # env_start=7 for the adaptive score, gate and regional summaries.
        model.base_channels = 7 + cov_count
        with torch.random.fork_rng(devices=[]):
            wide = fusion.SpatialConstraintBlock(model.base_channels, 32, cfg.USE_SCB_ATTENTION)
        model.enc1.conv1 = wide.conv1
        model.enc1.shortcut = wide.shortcut
        model.covariate_encoder = model.bottleneck_adapter = None
        model.decoder2_adapter = model.decoder1_adapter = None
    return model
