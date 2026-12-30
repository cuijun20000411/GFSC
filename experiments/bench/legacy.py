"""Four neural architectures from the archived v16 GFSC code (MIT).

The network definitions below are adapted from baseline_final_strict.py
and pconv_covariate_final_strict.py, copyright 2026 jun cui. The adapters
use a common fold-aware masked grid interface and never receive target
concentrations as model inputs. NeighborTransformer is pointwise and
returns estimates only at query stations; other unobserved cells are
zero placeholders and must not be used as a map.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

METHODS = ("NeighborTransformer", "SparseGridCNN", "CovUNet", "PConvUNetCov")


class NeighborTransformer(nn.Module):
    """Attention over same-time nearest-station value-distance tokens."""

    def __init__(self, k_neighbors: int, auxiliary_dim: int):
        super().__init__()
        embed_dim = 32
        self.k_neighbors = k_neighbors
        self.token_embedding = nn.Linear(2, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position = nn.Parameter(torch.randn(1, k_neighbors + 1, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.auxiliary = nn.Sequential(
            nn.Linear(auxiliary_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim + 32, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        k = self.k_neighbors
        values = features[:, :k].unsqueeze(-1)
        distances = features[:, k : 2 * k].unsqueeze(-1)
        tokens = self.token_embedding(torch.cat([values, distances], dim=-1))
        cls = self.cls_token.expand(features.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens], dim=1) + self.position)
        auxiliary = self.auxiliary(features[:, 2 * k :])
        return self.head(torch.cat([encoded[:, 0], auxiliary], dim=1)).squeeze(-1)


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = max(1, min(8, out_channels))
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def enforce_known_pixels(
    raw_prediction: torch.Tensor,
    observed: torch.Tensor,
    known: torch.Tensor,
) -> torch.Tensor:
    return torch.where(observed > 0, known, raw_prediction)


class SparseGridCNN(nn.Module):
    """Adapted CNN baseline using all gridded input channels."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(
        self, x: torch.Tensor, observed: torch.Tensor, known: torch.Tensor
    ) -> torch.Tensor:
        return enforce_known_pixels(self.net(x), observed, known)


class CovariateUNet(nn.Module):
    """Plain U-Net with identical gridded inputs but no ASF/SCB/attention."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.enc1 = ConvNormAct(in_channels, 32)
        self.enc2 = ConvNormAct(32, 64)
        self.enc3 = ConvNormAct(64, 128)
        self.mid = ConvNormAct(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvNormAct(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvNormAct(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvNormAct(64, 32)
        self.output = nn.Conv2d(32, 1, 1)

    def forward(
        self, x: torch.Tensor, observed: torch.Tensor, known: torch.Tensor
    ) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        middle = self.mid(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(middle), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return enforce_known_pixels(self.output(d1), observed, known)


class PartialConv2d(nn.Module):
    """Partial convolution conditioned only on valid pixels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.input_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
        )
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        updater = torch.ones(1, in_channels, kernel_size, kernel_size)
        self.register_buffer("mask_updater", updater)
        self.window_size = float(in_channels * kernel_size * kernel_size)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mask.shape[1] == 1:
            expanded_mask = mask.expand(-1, x.shape[1], -1, -1)
        elif mask.shape[1] == x.shape[1]:
            expanded_mask = mask
        else:
            raise ValueError(
                f"PartialConv mask has {mask.shape[1]} channels for "
                f"an input with {x.shape[1]} channels"
            )
        masked_x = x * expanded_mask
        raw = self.input_conv(masked_x)
        with torch.no_grad():
            mask_sum = F.conv2d(
                expanded_mask,
                self.mask_updater,
                stride=self.stride,
                padding=self.padding,
            )
            new_mask = (mask_sum > 0).to(x.dtype)
            ratio = self.window_size / mask_sum.clamp_min(1.0)
            ratio = ratio * new_mask
        if self.input_conv.bias is not None:
            bias = self.input_conv.bias.view(1, -1, 1, 1)
            output = (raw - bias) * ratio + bias
        else:
            output = raw * ratio
        return output * new_mask, new_mask


class PartialConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pconv1 = PartialConv2d(in_channels, out_channels)
        self.pconv2 = PartialConv2d(out_channels, out_channels)
        self.norm1 = nn.GroupNorm(max(1, min(8, out_channels)), out_channels)
        self.norm2 = nn.GroupNorm(max(1, min(8, out_channels)), out_channels)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.pconv1(x, mask)
        x = F.leaky_relu(self.norm1(x), 0.2, inplace=True)
        x, mask = self.pconv2(x, mask)
        x = F.leaky_relu(self.norm2(x), 0.2, inplace=True)
        return x, mask


class PConvUNetCov(nn.Module):
    """Partial-convolution U-Net with channel-specific input validity.

    Concentration is sparse, whereas auxiliary channels are known throughout
    the valid study grid.  After the first partial convolution, the propagated
    single-channel validity masks follow the original PConv implementation.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        if in_channels < 2:
            raise ValueError("PConvUNetCov requires concentration and auxiliaries")
        self.in_channels = int(in_channels)
        self.enc1 = PartialConvBlock(self.in_channels, 32)
        self.enc2 = PartialConvBlock(32, 64)
        self.enc3 = PartialConvBlock(64, 128)
        self.mid = PartialConvBlock(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = PartialConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = PartialConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = PartialConvBlock(64, 32)
        self.output = nn.Conv2d(32, 1, 1)

    def initial_channel_mask(
        self, observed: torch.Tensor, valid_grid: torch.Tensor
    ) -> torch.Tensor:
        if observed.ndim != 4 or valid_grid.ndim != 4:
            raise ValueError("observed and valid_grid must be BCHW tensors")
        if observed.shape[1] != 1 or valid_grid.shape[1] != 1:
            raise ValueError("observed and valid_grid must each have one channel")
        if observed.shape != valid_grid.shape:
            raise ValueError(
                f"Mask shape mismatch: observed={observed.shape}, "
                f"valid_grid={valid_grid.shape}"
            )
        valid = (valid_grid > 0).to(observed.dtype)
        concentration_valid = (observed > 0).to(observed.dtype) * valid
        auxiliary_valid = valid.expand(
            -1, self.in_channels - 1, -1, -1
        )
        return torch.cat([concentration_valid, auxiliary_valid], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        observed: torch.Tensor,
        known: torch.Tensor,
        valid_grid: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected BCHW input with {self.in_channels} channels, "
                f"got {tuple(x.shape)}"
            )
        input_mask = self.initial_channel_mask(observed, valid_grid)
        # Invalid-grid cells must never affect a partial convolution.  torch.where
        # also avoids NaN*0 propagation if padded cells contain non-finite values.
        safe_x = torch.where(input_mask > 0, x, torch.zeros_like(x))

        e1, m1 = self.enc1(safe_x, input_mask)
        e2, m2 = self.enc2(self.pool(e1), self.pool(m1))
        e3, m3 = self.enc3(self.pool(e2), self.pool(m2))
        middle, mm = self.mid(self.pool(e3), self.pool(m3))

        u3 = self.up3(middle)
        um3 = F.interpolate(mm, size=e3.shape[-2:], mode="nearest")
        d3, dm3 = self.dec3(
            torch.cat([u3, e3], dim=1),
            torch.cat([um3.expand_as(u3), m3.expand_as(e3)], dim=1),
        )
        u2 = self.up2(d3)
        um2 = F.interpolate(dm3, size=e2.shape[-2:], mode="nearest")
        d2, dm2 = self.dec2(
            torch.cat([u2, e2], dim=1),
            torch.cat([um2.expand_as(u2), m2.expand_as(e2)], dim=1),
        )
        u1 = self.up1(d2)
        um1 = F.interpolate(dm2, size=e1.shape[-2:], mode="nearest")
        d1, _ = self.dec1(
            torch.cat([u1, e1], dim=1),
            torch.cat([um1.expand_as(u1), m1.expand_as(e1)], dim=1),
        )
        return enforce_known_pixels(self.output(d1), observed, known)


def _grid_predictors(inputs, observed, known):
    """Rebuild v16's 5 x 5 local statistics from visible observations only."""
    mask = observed > 0
    values = known.float().masked_fill(~mask, 0)
    n = mask.sum((2, 3), keepdim=True).clamp_min(1)
    mean = values.sum((2, 3), keepdim=True) / n
    var = ((values - mean).square() * mask).sum((2, 3), keepdim=True) / n
    std = torch.where(var < 1e-12, 1., var.sqrt())
    sums = F.avg_pool2d(torch.cat((values, values.square(), mask.float()), 1),
                        kernel_size=5, stride=1, padding=2, divisor_override=1)
    total, square, count = sums.chunk(3, dim=1)
    local = total / count.clamp_min(1)
    local_var = (square / count.clamp_min(1) - local.square()).clamp_min(0)
    return torch.cat((torch.where(mask, values, mean),
                      torch.where(count > 0, local, mean),
                      torch.where(count > 0, local_var.sqrt(), std),
                      mean.expand_as(known), inputs[:, 4:]), dim=1)


class _ImageAdapter(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, inputs, observed_mask, known_values, query):
        x = _grid_predictors(inputs, observed_mask, known_values)
        if isinstance(self.network, PConvUNetCov):
            valid = (observed_mask > 0) | query.bool()
            return self.network(x, observed_mask.float(), known_values, valid.float())
        return self.network(x, observed_mask, known_values)


class _StationAdapter(nn.Module):
    """Vectorize the v16 tabular predictors at masked station locations."""

    def __init__(self, n_covariates, shape, station_rc):
        super().__init__()
        self.shape = tuple(int(x) for x in shape)
        h, w = self.shape
        rc = torch.as_tensor(station_rc, dtype=torch.long)
        if (rc.ndim != 2 or rc.shape[1] != 2 or len(rc) < 9
                or rc.unique(dim=0).shape[0] != len(rc) or (rc < 0).any()
                or (rc[:, 0] >= h).any() or (rc[:, 1] >= w).any()):
            raise ValueError("Expected all distinct station locations, including held-out sites")
        flat = rc[:, 0] * w + rc[:, 1]
        delta = rc[:, None, :] - rc[None, :, :]
        distances = delta.square().sum(-1).float().sqrt()
        self.diagonal = ((h - 1)**2 + (w - 1)**2)**0.5
        self.register_buffer("flat", flat, persistent=False)
        self.register_buffer("distances", distances, persistent=False)
        self.network = NeighborTransformer(8, 5 + 2 + n_covariates)

    def features(self, inputs, observed_mask, known_values, query):
        visible = (observed_mask.flatten(1).index_select(1, self.flat) > 0)
        if (visible.sum(1) < 8).any():
            raise ValueError("NeighborTransformer requires eight visible sites per hour")
        target = query.flatten(1).index_select(1, self.flat).bool() & ~visible
        batch_idx, site_idx = target.nonzero(as_tuple=True)
        pos = self.flat[site_idx]
        # Hidden station values are removed before gathering any token/summary.
        safe = known_values.float().flatten(1).index_select(1, self.flat).masked_fill(~visible, 0)
        known = safe[batch_idx]
        mask = visible[batch_idx]
        distance = self.distances[site_idx].masked_fill(~mask, torch.inf)
        # Stable ties match the archived tree features used in this comparison.
        nearest = torch.argsort(distance, dim=1, stable=True)[:, :8]
        values = known.gather(1, nearest)
        dists = distance.gather(1, nearest) / self.diagonal
        weights = distance.reciprocal()
        n = mask.sum(1)
        mean = known.sum(1) / n
        std = (((known - mean[:, None]).square() * mask).sum(1) / n).sqrt()
        summary = torch.stack(((weights * known).sum(1) / weights.sum(1), mean, std,
                               known.masked_fill(~mask, torch.inf).amin(1),
                               known.masked_fill(~mask, -torch.inf).amax(1)), dim=1)
        x = inputs.flatten(2)[batch_idx, :, pos]
        features = torch.cat((values, dists, summary, x[:, 4:6], x[:, 7:]), dim=1)
        return features, batch_idx, pos

    def forward(self, inputs, observed_mask, known_values, query):
        if tuple(inputs.shape[-2:]) != self.shape:
            raise ValueError("Station geometry is inconsistent with model input")
        features, batch_idx, pos = self.features(inputs, observed_mask, known_values, query)
        # The archive ran attention in full precision. Preserve this in AMP runs.
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            raw = torch.zeros_like(known_values, dtype=torch.float32).flatten(1)
            if pos.numel():
                raw[batch_idx, pos] = self.network(features.float())
        return enforce_known_pixels(raw.reshape_as(known_values), observed_mask, known_values)


def build(name, cfg, groups, station_rc):
    """Pass all station coordinates (also those of target stations)."""
    n_cov = int(cfg.EXPECTED_FEATURE_DIMS[cfg.POLLUTANT])
    if name == "NeighborTransformer":
        return _StationAdapter(n_cov, cfg.IMG_SHAPE, station_rc)
    constructors = {"SparseGridCNN": SparseGridCNN, "CovUNet": CovariateUNet,
                    "PConvUNetCov": PConvUNetCov}
    if name not in constructors:
        raise ValueError(f"Unknown archived architecture {name}")
    return _ImageAdapter(constructors[name](7 + n_cov))


def loss(name, prediction, target, inputs, valid):
    """v16 supervised objective. Only finite targets in valid cells are scored."""
    if name not in METHODS:
        raise ValueError(f"Unknown archived architecture {name}")
    mask = torch.isfinite(target) & (valid > 0)
    err = prediction.float()[mask] - target.float()[mask]
    huber = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none")
    if name == "NeighborTransformer":
        return huber.mean()
    importance = inputs[:, 7:].float().abs().mean(dim=1, keepdim=True) * valid
    peak = importance.amax(dim=(2, 3), keepdim=True)
    weights = 1.0 + 2.0 * (importance / peak.clamp_min(1e-8))
    return ((0.8 * huber + 0.2 * err.square()) * weights[mask]).mean()
