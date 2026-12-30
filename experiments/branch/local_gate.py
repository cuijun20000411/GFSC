"""One shared, trainable attenuation function for the local deviation."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LocalGate(nn.Module):
    """Per-cell sigmoid gate on log-distance, disagreement and group mismatches.

    A separate nonnegative penalty for each feature ensures the gate coefficient
    cannot grow when only that mismatch increases. The gate has no station or
    fold identifier. Both penalties and intercept learn from the ordinary loss.
    """
    def __init__(self, n_groups: int):
        super().__init__()
        self.logit_bias = nn.Parameter(torch.tensor(2.0))
        self.penalty_raw = nn.Parameter(torch.zeros(2 + n_groups))

    def forward(self, support: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        if (support.ndim != 4 or support.shape[1] != self.penalty_raw.numel()
                or query.dtype != torch.bool or query.shape != support[:, :1].shape):
            raise ValueError("Incorrect gate features or query mask")
        with torch.autocast(device_type=support.device.type, enabled=False):
            cost = F.softplus(self.penalty_raw.float())[None, :, None, None]
            logit = self.logit_bias.float() - (support.float() * cost).sum(1, keepdim=True)
            return torch.sigmoid(logit).masked_fill(~query, 0.)


def centered_departure(raw: torch.Tensor, alpha: torch.Tensor, query: torch.Tensor):
    """Preserve the background as the mean over the unobserved valid cells.

    Center before scaling, with weights alpha. A constant gate of 1 preserves the
    centered deviation. A gate of 0 returns the background. Neither observed points
    nor padding enter the center. Reductions never combine different hours.
    """
    if raw.shape != alpha.shape or raw.shape != query.shape or query.dtype != torch.bool:
        raise ValueError("Expected same-shaped raw prediction, gate and query")
    with torch.autocast(device_type=raw.device.type, enabled=False):
        raw = raw.float().masked_fill(~query, 0.)
        weights = alpha.float().masked_fill(~query, 0.)
        mass = weights.sum((-2, -1), keepdim=True)
        center = (weights * raw).sum((-2, -1), keepdim=True) / mass.clamp_min(1e-12)
        return (raw - center).masked_fill(~query, 0.)
