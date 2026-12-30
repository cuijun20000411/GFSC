"""Two differentiable neighbourhood channels from the currently visible sites.

Only static geometry is cached. Each forward pass selects neighbours *after*
applying its own visibility mask, including the randomized training masks.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class AdaptiveNeighbors(nn.Module):
    def __init__(self, shape, station_rc, spatial_groups, k=8):
        super().__init__()
        self.shape = tuple(map(int, shape))
        h, w = self.shape
        sites = torch.as_tensor(station_rc, dtype=torch.long).clone()
        if (sites.ndim != 2 or sites.shape[1] != 2 or not len(sites) or k < 1
                or (sites < 0).any() or (sites >= torch.tensor([h, w])).any()
                or sites.unique(dim=0).shape[0] != len(sites)):
            raise ValueError("Invalid candidate station geometry or neighbour count")
        self.k = min(int(k), len(sites))
        flat = sites[:, 0] * w + sites[:, 1]
        rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        pixels = torch.stack([rows.flatten(), cols.flatten()], dim=1)
        offsets = sites[None, :, :] - pixels[:, None, :]
        d2 = offsets.square().sum(-1)
        # Equidistant sites are ordered by row-major position, on CPU and GPU.
        rank = d2 * (h*w) + flat[None, :]
        self.register_buffer("rank", rank.to(torch.int32), persistent=False)
        self.register_buffer("flat", flat, persistent=False)
        self.register_buffer("offsets", offsets.float(), persistent=False)
        groups = [tuple(g.indices) for g in spatial_groups if g.indices]
        self.group_count = len(groups)
        for n, channels in enumerate(groups):
            self.register_buffer(f"group_{n}", torch.tensor(channels, dtype=torch.long))

        # Bound the initial effect of random weights. A finite, learnable decay
        # in grid cells has no singularity even at an observed location.
        self.decay_logit = nn.Parameter(torch.tensor(-1.25869155))  # softplus = 0.25
        self.score = nn.Sequential(
            nn.Linear(5 + len(groups), 16), nn.SiLU(), nn.Linear(16, 1, bias=False)
        )
        nn.init.normal_(self.score[-1].weight, std=0.02)

    def _select(self, visible):
        keep = visible.flatten(1).index_select(1, self.flat)
        if (not keep.any(dim=1).all()
                or not torch.equal(keep.sum(1), visible.flatten(1).sum(1))):
            raise ValueError("Expected observed stations within the permitted fold only")
        sentinel = torch.iinfo(self.rank.dtype).max
        ranks = self.rank[None].masked_fill(~keep[:, None, :], sentinel)
        best, index = ranks.topk(self.k, dim=-1, largest=False, sorted=True)
        ok = best != sentinel
        # Fill unused slots from a visible station, then mask them out entirely.
        index = torch.where(ok, index, index[..., :1])
        return index, ok

    @staticmethod
    def _take(values, ids):
        # values [batch, H*W, features], ids [batch, H*W, K].
        return torch.gather(
            values, 1, ids.flatten(1).unsqueeze(-1).expand(-1, -1, values.size(-1))
        ).reshape(*ids.shape, values.size(-1))

    def forward(self, observed, known, covariates, mean, spread, *, inspect=False,
                return_support=False):
        """Optionally reuse the same visible neighbours for the local gate."""
        if inspect and return_support:
            raise ValueError("Request neighbour identities or gate inputs separately")
        if (observed.ndim != 4 or observed.shape[1] != 1
                or tuple(observed.shape[-2:]) != self.shape or known.shape != observed.shape):
            raise ValueError("Neighbour inputs must have shape [batch,1,H,W]")
        # Keep distance scores, variance and softmax in fp32 under CUDA AMP.
        with torch.autocast(device_type=known.device.type, enabled=False):
            visible = observed.bool()
            selected, ok = self._select(visible)
            ids = self.flat[selected]
            clean = torch.where(visible, known.float(), 0.)
            samples = self._take(clean.flatten(2).transpose(1, 2), ids).squeeze(-1)
            z = ((samples - mean.flatten(1)[:, :, None]) /
                 spread.flatten(1)[:, :, None].clamp_min(0.1)).clamp(-5., 5.)
            geometry = self.offsets.unsqueeze(0).expand(len(observed), -1, -1, -1)
            delta = geometry.gather(2, selected[..., None].expand(-1, -1, -1, 2))
            distance = delta.square().sum(-1).sqrt()
            direction = delta / distance.clamp_min(1.)[..., None]
            features = [distance.log1p(), direction[..., 0], direction[..., 1], z, z.abs()]
            # Covariates were standardized using the first 504 hours. Compare
            # spatial groups separately to avoid overweighting larger groups.
            for n in range(self.group_count):
                channels = getattr(self, f"group_{n}")
                x = covariates.float().index_select(1, channels).flatten(2).transpose(1, 2)
                diff = (self._take(x, ids) - x.unsqueeze(2)).abs().mean(-1)
                features.append(diff.log1p())
            scores = self.score(torch.stack(features, dim=-1)).squeeze(-1)
            scores = scores - F.softplus(self.decay_logit) * distance
            weights = torch.softmax(scores.masked_fill(~ok, -torch.inf), dim=-1)
            local_mean = (weights * samples).sum(-1)
            variance = (weights * (samples - local_mean[..., None]).square()).sum(-1)
            # Finite derivative at zero spread, exact zero for a single site.
            local_std = (variance.clamp_min(1e-12)).sqrt().masked_fill(variance <= 0, 0.)
            result = torch.stack([local_mean, local_std], 1).reshape(-1, 2, *self.shape)
            if inspect:
                return result, ids, weights
            if return_support:
                # The nearest distance, scaled disagreement and environmental
                # mismatches are nonnegative and share the current sample mask.
                # features[5:] contains log1p of each group's mean absolute
                # standardized environmental difference, per neighbour.
                scale = spread.flatten(1).float().clamp_min(0.1)
                support = [features[0][..., 0], (local_std / scale).log1p()]
                support.extend((weights * diff).sum(-1) for diff in features[5:])
                return result, torch.stack(support, 1).reshape(
                    len(observed), 2 + self.group_count, *self.shape
                )
            return result
