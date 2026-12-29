"""Nested, matched-initialization extensions of the geographic rank-two readout."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ocean_cell.training import CellKey
from ocean_geo.grid import Grid, N_REGIONS
from ocean_geo.models import Forecast, WIDTH
from ocean_geo.train import fresh


def expanded(key: CellKey, rank: int) -> Forecast:
    """Keep the original initialization and add new readout directions at zero output."""
    if type(rank) is not int or rank not in (2, 4, 8):
        raise ValueError("Expected rank 2, 4 or 8")
    net = fresh(key)
    if rank == 2:
        return net

    # Preserve the baseline RNG state as well as its initialized parameter values.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(key.random_seed("rank", "extend"))
        bound = 1 / math.sqrt(WIDTH)
        extra = torch.empty(6, WIDTH, dtype=net.location_projection.weight.dtype)
        extra.uniform_(-bound, bound)
        projection = nn.Linear(WIDTH, rank, bias=False)
        readout = nn.Linear(N_REGIONS * rank, 1)

    with torch.no_grad():
        projection.weight[:2].copy_(net.location_projection.weight)
        projection.weight[2:].copy_(extra[: rank - 2])
        coefficients = readout.weight.view(N_REGIONS, rank)
        coefficients.zero_()
        coefficients[:, :2].copy_(net.readout.weight.view(N_REGIONS, 2))
        readout.bias.copy_(net.readout.bias)
    net.location_projection = projection
    net.readout = readout
    return net


def matrix(net: Forecast) -> np.ndarray:
    """Return the effective geographic coefficients W = H P in float64."""
    projection = net.location_projection.weight.detach().cpu().numpy().astype(np.float64)
    readout = net.readout.weight.detach().cpu().numpy().astype(np.float64)
    return readout.reshape(N_REGIONS, projection.shape[0]) @ projection


def truncate(net: Forecast, rank: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return a Frobenius-optimal truncated W and all eight singular values."""
    if type(rank) is not int or not 1 <= rank <= N_REGIONS:
        raise ValueError("Truncation rank must lie in [1, 8]")
    u, singular, vh = np.linalg.svd(matrix(net), full_matrices=False)
    truncated = (u[:, :rank] * singular[:rank]) @ vh[:rank]
    return truncated, singular


def pooled(net: Forecast, pair: tuple[torch.Tensor, torch.Tensor], g: Grid) -> torch.Tensor:
    """Apply the original temporal and attention blocks, then pool before projection."""
    tokens = net.temporal(*pair) * g.block_valid.unsqueeze(-1)
    return g.readout(net.attention(tokens, g))
