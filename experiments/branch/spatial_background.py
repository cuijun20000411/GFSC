"""The low-resolution part of GFSC's background and local-departure head."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpatialBackground(nn.Module):
    """Estimate a coarse background from the original adaptive-neighbour means.

    The bottleneck spatial grid is aligned with the padded raster. Only valid,
    unobserved cells contribute to the downsampling and final centering. The
    amount of spatial variation retained is a learned function of the existing
    fused bottleneck. No target, test geography or baseline field is required.
    """
    def __init__(self, channels=256):
        super().__init__()
        self.strength = nn.Conv2d(channels, 1, kernel_size=1)
        # Every coarse cell starts with the same retention, sigmoid(0) = 0.5.
        nn.init.zeros_(self.strength.weight)
        nn.init.zeros_(self.strength.bias)

    def forward(self, level, neighbor_mean, fused, query):
        if (query.ndim != 4 or query.shape[1] != 1 or query.dtype != torch.bool
                or neighbor_mean.shape != query.shape or fused.ndim != 4
                or fused.shape[0] != query.shape[0] or level.shape != query[:, :, :1, :1].shape):
            raise ValueError("Background expects Bx1x1x1 levels, Bx1xHxW means and a boolean query")
        size = fused.shape[-2:]
        if tuple(query.shape[-2:]) != tuple(8*n for n in size):
            raise ValueError("GFSC uses three 2x reductions, with aligned coarse and input grids")
        with torch.autocast(device_type=level.device.type, enabled=False):
            mask = query.float()
            count = mask.sum((-2, -1), keepdim=True).clamp_min(1.)
            def center(x):
                x = x.float().masked_fill(~query, 0.)
                return x - x.sum((-2, -1), keepdim=True) / count

            contrast = center(neighbor_mean).masked_fill(~query, 0.)
            # Numerator and support are resized separately. Padding and visible
            # cells have zero weight, including the incomplete southern/eastern tiles.
            mass = F.avg_pool2d(mask, kernel_size=8, stride=8)
            numerator = F.avg_pool2d(contrast, kernel_size=8, stride=8)
            gain = torch.sigmoid(self.strength(fused.float()))
            def expand(x):
                return F.interpolate(x, size=query.shape[-2:], mode="bilinear", align_corners=False)

            coverage = expand(mass)
            smooth = expand(gain * numerator) / coverage.clamp_min(1e-8)
            smooth = smooth.masked_fill(coverage <= 0, 0.)
            # The mean is defined on the query. Keep a continuous background at
            # monitored cells for visualization; final predictions there use readings.
            shift = smooth.masked_fill(~query, 0.).sum((-2, -1), keepdim=True) / count
            return level.float() + (smooth - shift)
