"""Grouped covariate encoders, U-Net and supervised/spatial loss."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import rh4_final_strict_light as core

GLOBAL_SEED = 42


def fold_seed(pollutant: str, station_idx: int) -> int:
    """Use a common seed across all heads within a pollutant and fold."""

    digest = hashlib.sha256(
        f"{GLOBAL_SEED}|{pollutant}|{station_idx}".encode("utf-8")
    ).digest()
    offset = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return int((GLOBAL_SEED + offset) % (2**31 - 1))


class Config(core.Config):
    pass

@dataclass(frozen=True)
class GroupSpec:
    name: str
    indices: tuple[int, ...]
    kind: str = "spatial"


@dataclass(frozen=True)
class FusionVariant:
    code: str
    description: str
    use_covariates: bool
    bottleneck_fusion: bool
    decoder_fusion: bool
    group_dropout: float
    ablate_group: str | None = None

class FusionDataset(core.SpatialInpaintDatasetLOOCV):
    """Retain the seven base channels when covariates are disabled."""

    def __init__(self, *args, variant: FusionVariant, **kwargs):
        self.fusion_variant = variant
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx: int) -> dict:
        sample = super().__getitem__(idx)
        if not self.fusion_variant.use_covariates:
            sample["input"] = sample["input"][: self.base_channels]
        return sample


def norm_groups(channels: int) -> int:
    for groups in range(min(8, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class SpatialConstraintBlock(nn.Module):
    """The original SCB; only its channel-attention submodule is optional."""

    def __init__(
        self, in_channels: int, out_channels: int, use_channel_attention: bool
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
        )
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
        )
        self.norm1 = nn.GroupNorm(norm_groups(out_channels), out_channels)
        self.norm2 = nn.GroupNorm(norm_groups(out_channels), out_channels)
        self.attention = (
            ChannelAttention(out_channels, reduction=8)
            if use_channel_attention
            else nn.Identity()
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.leaky_relu(self.norm1(self.conv1(x)), 0.2, inplace=True)
        out = self.attention(self.norm2(self.conv2(out)))
        return F.leaky_relu(out + residual, 0.2, inplace=True)


class CovariateGroupEncoder(nn.Module):
    def __init__(self, spec: GroupSpec, width: int):
        super().__init__()
        self.spec = spec
        self.register_buffer(
            "channel_indices", torch.tensor(spec.indices, dtype=torch.long)
        )
        hidden = max(width, min(32, 2 * width))
        kernel_size = 1 if spec.kind == "global" else 3
        padding = kernel_size // 2
        second_conv_kwargs = {
            "kernel_size": kernel_size,
            "padding": padding,
        }
        if kernel_size == 3:
            second_conv_kwargs["padding_mode"] = "replicate"
        self.net = nn.Sequential(
            nn.Conv2d(len(spec.indices), hidden, kernel_size=1),
            nn.GroupNorm(norm_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, width, **second_conv_kwargs),
            nn.GroupNorm(norm_groups(width), width),
            nn.SiLU(inplace=True),
        )

    def forward(self, covariates: torch.Tensor) -> torch.Tensor:
        selected = torch.index_select(covariates, 1, self.channel_indices)
        return self.net(selected)


class GroupedCovariateEncoder(nn.Module):
    def __init__(
        self,
        groups: list[GroupSpec],
        width: int,
        dropout_probability: float,
    ):
        super().__init__()
        if not 0.0 <= dropout_probability < 1.0:
            raise ValueError("Group dropout must be in [0, 1)")
        self.groups = tuple(groups)
        self.width = width
        self.dropout_probability = float(dropout_probability)
        self.encoders = nn.ModuleList(
            [CovariateGroupEncoder(group, width) for group in groups]
        )
        self.out_channels = width * len(groups)

    def forward(self, covariates: torch.Tensor) -> torch.Tensor:
        encoded = []
        for encoder in self.encoders:
            features = encoder(covariates)
            if self.training and self.dropout_probability > 0:
                keep = (
                    torch.rand(
                        features.shape[0], 1, 1, 1, device=features.device
                    )
                    >= self.dropout_probability
                ).to(features.dtype)
                features = features * keep / (1.0 - self.dropout_probability)
            encoded.append(features)
        return torch.cat(encoded, dim=1)


class GatedResidualAdapter(nn.Module):
    """Zero-initialized covariate correction controlled by mask/distance gates."""

    def __init__(self, main_channels: int, cov_channels: int, gate_bias: float):
        super().__init__()
        hidden = max(8, min(64, main_channels // 2))
        self.condition_projection = nn.Sequential(
            nn.Conv2d(cov_channels, main_channels, kernel_size=1),
            nn.GroupNorm(norm_groups(main_channels), main_channels),
            nn.SiLU(inplace=True),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(cov_channels, hidden, kernel_size=1),
            nn.GroupNorm(norm_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, main_channels, kernel_size=1),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(2 * main_channels + 2, hidden, kernel_size=1),
            nn.GroupNorm(norm_groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, main_channels, kernel_size=1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, gate_bias)
        self.last_gate: torch.Tensor | None = None

    def forward(
        self,
        main: torch.Tensor,
        covariates: torch.Tensor,
        observed_mask: torch.Tensor,
        distance: torch.Tensor,
    ) -> torch.Tensor:
        size = main.shape[-2:]
        if covariates.shape[-2:] != size:
            covariates = F.adaptive_avg_pool2d(covariates, size)
        observed = F.interpolate(observed_mask, size=size, mode="nearest")
        distance_scaled = F.interpolate(
            distance, size=size, mode="bilinear", align_corners=False
        )
        condition = self.condition_projection(covariates)
        gate = torch.sigmoid(
            self.gate(torch.cat([main, condition, observed, distance_scaled], dim=1))
        )
        self.last_gate = gate.detach()
        return main + gate * self.residual(covariates)


class FusionSCUNet(nn.Module):
    """Encoder-decoder with optional grouped, gated residual conditioning."""

    def __init__(
        self,
        base_channels: int,
        cov_channels: int,
        groups: list[GroupSpec],
        variant: FusionVariant,
        config: Config,
    ):
        super().__init__()
        self.base_channels = base_channels
        self.cov_channels = cov_channels
        self.variant = variant

        # Define the backbone first and identically for every variant.  Together
        # with equal fold seeds, this preserves paired backbone initialization.
        attention = config.USE_SCB_ATTENTION
        self.enc1 = SpatialConstraintBlock(base_channels, 32, attention)
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2), SpatialConstraintBlock(32, 64, attention)
        )
        self.enc3 = nn.Sequential(
            nn.MaxPool2d(2), SpatialConstraintBlock(64, 128, attention)
        )
        self.enc4 = nn.Sequential(
            nn.MaxPool2d(2), SpatialConstraintBlock(128, 256, attention)
        )
        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = SpatialConstraintBlock(256, 128, attention)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = SpatialConstraintBlock(128, 64, attention)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = SpatialConstraintBlock(64, 32, attention)
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

        self.covariate_encoder: GroupedCovariateEncoder | None = None
        self.bottleneck_adapter: GatedResidualAdapter | None = None
        self.decoder2_adapter: GatedResidualAdapter | None = None
        self.decoder1_adapter: GatedResidualAdapter | None = None
        if variant.use_covariates:
            active_groups = [
                group for group in groups if group.name != variant.ablate_group
            ]
            if not active_groups:
                raise ValueError(
                    f"Variant {variant.code} removes every available covariate group"
                )
            self.covariate_encoder = GroupedCovariateEncoder(
                active_groups, config.GROUP_WIDTH, variant.group_dropout
            )
            condition_channels = self.covariate_encoder.out_channels
            if variant.bottleneck_fusion:
                self.bottleneck_adapter = GatedResidualAdapter(
                    256, condition_channels, config.GATE_BIAS
                )
            if variant.decoder_fusion:
                self.decoder2_adapter = GatedResidualAdapter(
                    64, condition_channels, config.GATE_BIAS
                )
                self.decoder1_adapter = GatedResidualAdapter(
                    32, condition_channels, config.GATE_BIAS
                )

    def forward(
        self,
        x: torch.Tensor,
        observed_mask: torch.Tensor,
        known_values: torch.Tensor,
        *,
        return_bottleneck: bool = False,
        bottleneck_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_bottleneck and bottleneck_only:
            raise ValueError("Request the fused bottleneck alone or alongside the decoded output")
        base = x[:, : self.base_channels]
        distance = base[:, 6:7]
        cov_encoded = None
        if self.covariate_encoder is not None:
            covariates = x[:, self.base_channels :]
            if covariates.shape[1] != self.cov_channels:
                raise ValueError(
                    f"Expected {self.cov_channels} covariate channels, "
                    f"received {covariates.shape[1]}"
                )
            cov_encoded = self.covariate_encoder(covariates)

        enc1 = self.enc1(base)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        enc4 = self.enc4(enc3)
        if self.bottleneck_adapter is not None and cov_encoded is not None:
            enc4 = self.bottleneck_adapter(
                enc4, cov_encoded, observed_mask, distance
            )
        if bottleneck_only:
            return enc4

        dec3 = self.dec3(torch.cat([self.up4(enc4), enc3], dim=1))
        dec2 = self.dec2(torch.cat([self.up3(dec3), enc2], dim=1))
        if self.decoder2_adapter is not None and cov_encoded is not None:
            dec2 = self.decoder2_adapter(
                dec2, cov_encoded, observed_mask, distance
            )
        dec1 = self.dec1(torch.cat([self.up2(dec2), enc1], dim=1))
        if self.decoder1_adapter is not None and cov_encoded is not None:
            dec1 = self.decoder1_adapter(
                dec1, cov_encoded, observed_mask, distance
            )

        raw_prediction = self.out_conv(dec1)
        output = observed_mask * known_values + (1.0 - observed_mask) * raw_prediction
        return (output, enc4) if return_bottleneck else output

    def gate_means(self) -> dict[str, float]:
        result = {}
        for name, adapter in (
            ("bottleneck", self.bottleneck_adapter),
            ("decoder_16", self.decoder2_adapter),
            ("decoder_32", self.decoder1_adapter),
        ):
            if adapter is not None and adapter.last_gate is not None:
                result[name] = float(adapter.last_gate.mean().cpu())
        return result


def fusion_loss(
    config: Config,
    pollutant: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_grid_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pointwise reconstruction loss with TV and Laplacian penalties."""

    supervised_mask = torch.isfinite(target) & (valid_grid_mask > 0)
    if supervised_mask.any():
        huber = F.smooth_l1_loss(
            prediction[supervised_mask],
            target[supervised_mask],
            beta=1.0,
            reduction="none",
        )
        mse = F.mse_loss(
            prediction[supervised_mask], target[supervised_mask], reduction="none"
        )
        supervised = (
            config.HUBER_WEIGHT * huber + config.MSE_WEIGHT * mse
        ).mean()
    else:
        supervised = prediction.sum() * 0.0
    tv = core.masked_total_variation(prediction, valid_grid_mask)
    laplacian = core.masked_laplacian_penalty(
        prediction, valid_grid_mask, config.DIFFUSION_COEFF
    )
    total = (
        supervised
        + config.TV_WEIGHTS[pollutant] * tv
        + config.LAPLACIAN_WEIGHTS[pollutant] * laplacian
    )
    return total, {"supervised": supervised, "tv": tv, "laplacian": laplacian}

