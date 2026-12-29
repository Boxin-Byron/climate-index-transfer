"""Separate equatorial heat state from the spatial temperature anomalies."""

from __future__ import annotations

import torch

from ocean_geo.grid import Grid
from ocean_geo.models import Forecast, GRID_SHAPE, MONTHS


def split(x: torch.Tensor, g: Grid) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the residual and equatorial mean field, separately for each month and variable."""
    if x.ndim != 5 or x.shape[1:] != (MONTHS, 2, *GRID_SHAPE):
        raise ValueError("x must have shape [B, 3, 2, 24, 72]")
    if x.device.type != "cpu" or x.dtype != torch.float32 or x.shape[0] == 0:
        raise ValueError("x must be a nonempty CPU float32 batch")
    if g.wet.shape != (x.shape[0], 2, *GRID_SHAPE):
        raise ValueError("grid masks must match the input batch")

    # The union of the two disjoint equatorial Pacific regions is 5S–5N, 120E–280E.
    regions = g.region_membership
    equator = regions[0] | regions[1]
    wet = g.wet[:, None]
    clean = torch.where(wet, x, 0.0)
    support = wet & equator
    weights = support * g.area.double()
    area = weights.sum(dim=(-2, -1), keepdim=True)
    total = (torch.where(support, clean, 0.0).double() * weights).sum(dim=(-2, -1), keepdim=True)
    mean = (total / torch.where(area > 0, area, 1.0)).to(x.dtype)
    field = torch.where(support, mean, 0.0)
    return clean - field, field


def predict(net: Forecast, x: torch.Tensor, g: Grid, separate: bool) -> torch.Tensor:
    """Apply R4 unchanged or use F(residual) + F(mean) - F(zero) with shared dropout."""
    if not separate:
        return net(x, g)

    residual, mean = split(x, g)
    # Replay the same CPU dropout randomness on all three paths. Only the residual path advances it.
    with torch.random.fork_rng(devices=[]):
        mean_pred = net(mean, g)
    with torch.random.fork_rng(devices=[]):
        # All A/B/C spatial branches map a zero field to zero, even after training.
        zeros = x.new_zeros((x.shape[0], MONTHS, g.block_valid.shape[-1], 4))
        zero_pred = net.readout(net.features(zeros, zeros, g)).squeeze(-1)
    return net(residual, g) + (mean_pred - zero_pred)
