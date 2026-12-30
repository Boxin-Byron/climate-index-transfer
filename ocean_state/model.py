"""Six physical coordinates, their complementary fields, and an R4 residual."""

from __future__ import annotations

import torch
from torch import nn

from ocean_cell.training import CellKey
from ocean_geo.grid import Grid
from ocean_rank.model import expanded


def decompose(
    x: torch.Tensor, background: torch.Tensor, g: Grid
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (cS,cH,cD,vS,vH,vD), U(x), and U(x-background)."""
    if x.ndim != 5 or x.shape[1:] != (3, 2, 24, 72) or not x.shape[0]:
        raise ValueError("x must have shape [B,3,2,24,72] with B > 0")
    if x.dtype != torch.float32 or background.dtype != torch.float32:
        raise ValueError("x and background must be float32")
    if background.shape != g.wet.shape or background.shape != (x.shape[0], 2, 24, 72):
        raise ValueError("Background and wet masks must have shape [B,2,24,72]")
    if x.device != background.device or x.device != g.wet.device:
        raise ValueError("Inputs and wet masks must be on the same device")

    regions = g.region_membership
    s_support = g.wet[:, 0] & regions[2]
    west = g.wet[:, 1] & regions[0]
    east = g.wet[:, 1] & regions[1]
    h_support = west | east
    if not (s_support.any((-2, -1)) & west.any((-2, -1)) & east.any((-2, -1))).all():
        raise ValueError("Each sample must have wet S, H-west and H-east support")

    # Use the same float64 area and orthonormal tilt convention as the physics probe.
    area = torch.arange(-55, 65, 5, dtype=torch.float64, device=x.device).deg2rad().cos()[:, None]
    s_weight = s_support * area
    s_weight = s_weight / s_weight.sum((-2, -1), keepdim=True)
    h_weight = h_support * area
    h_weight = h_weight / h_weight.sum((-2, -1), keepdim=True)
    signed = torch.where(west, 1.0, -1.0).double()
    tilt = (signed - (signed * h_weight).sum((-2, -1), keepdim=True)) * h_support
    tilt = tilt / (h_weight * tilt.square()).sum((-2, -1), keepdim=True).sqrt()
    d_weight = h_weight * tilt

    def coordinates(field: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (
                torch.einsum("bthw,bhw->bt", field[:, :, 0], s_weight),
                torch.einsum("bthw,bhw->bt", field[:, :, 1], h_weight),
                torch.einsum("bthw,bhw->bt", field[:, :, 1], d_weight),
            ),
            dim=-1,
        )

    def projection(coefficients: torch.Tensor) -> torch.Tensor:
        s, h, d = coefficients[..., None, None].unbind(dim=2)
        return torch.stack((s * s_support[:, None], h * h_support[:, None] + d * tilt[:, None]), dim=2)

    clean = torch.where(g.wet[:, None], x, 0.0).double()
    past = torch.where(g.wet, background, 0.0).double()[:, None]
    if not torch.isfinite(clean).all() or not torch.isfinite(past).all():
        raise ValueError("Wet temperatures must be finite")
    monthly = coordinates(clean)
    center = monthly.mean(dim=1)
    change = monthly[:, 2] - monthly[:, 0]
    coords = torch.cat((center, change), dim=-1)
    # Retain the temporal curvature by removing only the mean and linear tendency.
    removed = torch.stack((center - 0.5 * change, center, center + 0.5 * change), dim=1)
    raw = clean - projection(removed)
    # U is linear; the static background contributes only its physical-coordinate complement.
    relative = raw - (past - projection(coordinates(past)))
    return coords, raw.float(), relative.float()


class Residual(nn.Module):
    """R4 on the complementary field, with optional heat-conditioned redistribution."""

    def __init__(self, key: CellKey, coupled: bool) -> None:
        super().__init__()
        if type(coupled) is not bool:
            raise ValueError("coupled must be boolean")
        self.coupled = coupled
        self.net = expanded(key, 4)
        with torch.no_grad():
            self.net.readout.weight.zero_()
            self.net.readout.bias.zero_()
        if coupled:
            self.gate = nn.Parameter(torch.zeros(5))

    def components(
        self, x: torch.Tensor, coords: torch.Tensor, g: Grid
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return base, direct heat–tilt-tendency and conditioned spatial contributions."""
        if coords.shape != (x.shape[0], 6) or coords.dtype != torch.float64 or coords.device != x.device:
            raise ValueError("coords must be float64[B,6] on the input device")
        if not torch.isfinite(coords).all():
            raise ValueError("Physical coordinates must be finite")
        z = self.net.features(*self.net.branches(x, g), g)
        base = self.net.readout(z).squeeze(-1)
        if not self.coupled:
            zero = torch.zeros_like(base)
            return base, zero, zero
        heat = coords[:, 1].float().tanh()
        direct = heat * self.gate[0] * coords[:, 5].float()
        spatial = heat * ((z[:, :4] - z[:, 4:8]) @ self.gate[1:])
        return base, direct, spatial

    def forward(self, x: torch.Tensor, coords: torch.Tensor, g: Grid) -> torch.Tensor:
        base, direct, spatial = self.components(x, coords, g)
        return base + direct + spatial
