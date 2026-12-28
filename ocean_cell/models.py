"""Single-cell ocean forecasts with matched common backbones and A/B/C branches."""

from __future__ import annotations

import math
from typing import Iterator

import torch
from torch import nn
from torch.nn import functional as F

VALID_MODELS = ("A", "B", "C")
GRID_LAT, GRID_LON = 24, 72
PATCH_LAT, PATCH_LON = 12, 36
TOKEN_LAT, TOKEN_LON = 6, 18
TOKEN_COUNT = TOKEN_LAT * TOKEN_LON
MONTHS = 3
RAW_WIDTH = 16  # Eight temperature values and the corresponding eight wet flags.
BRANCH_WIDTH = 8
D_MODEL = 24
DROPOUT = 0.2


class GeoConv(nn.Module):
    """A 3x3 local convolution with periodic longitude and zero latitude padding."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=(1, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (1, 1, 0, 0), mode="circular"))


class LocalBranch(nn.Module):
    """Two independent learned local convolutions, masked between layers."""

    def __init__(self, hidden: int = 12) -> None:
        super().__init__()
        self.conv1 = GeoConv(RAW_WIDTH, hidden)
        self.conv2 = GeoConv(hidden, BRANCH_WIDTH)

    def forward(self, raw: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.conv1(raw)) * valid
        return F.silu(self.conv2(x)) * valid


class FFTBranch(nn.Module):
    """A: low-mode 2D Fourier operator and pointwise residual/bypass."""

    def __init__(self) -> None:
        super().__init__()
        self.modes_lat = 4
        self.modes_lon = 6
        self.lat_pad = 4
        self.lift = nn.Conv2d(RAW_WIDTH, BRANCH_WIDTH, 1)
        self.bypass = nn.Conv2d(BRANCH_WIDTH, BRANCH_WIDTH, 1)
        # The positive latitude block includes the zero mode. The negative block
        # has one fewer row so both sides retain the same nonzero frequencies.
        scale = 1.0 / BRANCH_WIDTH
        self.w_pos = nn.Parameter(
            scale
            * torch.randn(
                BRANCH_WIDTH,
                BRANCH_WIDTH,
                self.modes_lat,
                self.modes_lon,
                dtype=torch.complex64,
            )
        )
        self.w_neg = nn.Parameter(
            scale
            * torch.randn(
                BRANCH_WIDTH,
                BRANCH_WIDTH,
                self.modes_lat - 1,
                self.modes_lon,
                dtype=torch.complex64,
            )
        )

    def forward(self, raw: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = self.lift(raw) * valid
        padded = F.pad(x, (0, 0, self.lat_pad, self.lat_pad))
        spectrum = torch.fft.rfft2(padded, norm="ortho")
        pos = torch.einsum(
            "nixy,ioxy->noxy", spectrum[:, :, : self.modes_lat, : self.modes_lon], self.w_pos
        )
        neg = torch.einsum(
            "nixy,ioxy->noxy", spectrum[:, :, -(self.modes_lat - 1) :, : self.modes_lon], self.w_neg
        )
        low = torch.cat(
            (
                pos,
                pos.new_zeros(
                    pos.shape[0],
                    BRANCH_WIDTH,
                    spectrum.shape[-2] - 2 * self.modes_lat + 1,
                    self.modes_lon,
                ),
                neg,
            ),
            dim=-2,
        )
        coefficients = F.pad(low, (0, spectrum.shape[-1] - self.modes_lon))
        spatial = torch.fft.irfft2(coefficients, s=padded.shape[-2:], norm="ortho")
        spatial = spatial[:, :, self.lat_pad : -self.lat_pad, :]
        return (x + F.silu(spatial + self.bypass(x))) * valid


class AttentionBlock(nn.Module):
    """Pre-normalized multihead self-attention with a feed-forward residual."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        n, length, width = tokens.shape
        qkv = self.qkv(self.attn_norm(tokens)).reshape(n, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Give the fully dry sample harmless keys to guarantee a finite softmax.
        safe = valid | ~valid.any(dim=1, keepdim=True)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None, None, :])
        h = h.transpose(1, 2).reshape(n, length, width)
        mask = valid.unsqueeze(-1)
        tokens = (tokens + self.dropout(self.attn_out(h))) * mask
        return (tokens + self.dropout(self.ff(self.ff_norm(tokens)))) * mask


class RegionBranch(nn.Module):
    """B: thermal/position-dependent eight-region pooling, attention and write-back."""

    def __init__(self) -> None:
        super().__init__()
        self.regions = 8
        self.lift = nn.Conv2d(RAW_WIDTH, BRANCH_WIDTH, 1)
        self.assignment = nn.Sequential(
            nn.Conv2d(RAW_WIDTH + 3, 12, 1), nn.SiLU(), nn.Conv2d(12, self.regions, 1)
        )
        self.attention = AttentionBlock(BRANCH_WIDTH, 2)
        self.write = nn.Conv2d(BRANCH_WIDTH, BRANCH_WIDTH, 1)

        lat = torch.arange(PATCH_LAT, dtype=torch.float32) * 10.0 - 52.5
        lon = torch.arange(PATCH_LON, dtype=torch.float32) * 10.0 + 2.5
        lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
        lon_rad = lon_grid * (math.pi / 180.0)
        self.register_buffer("coords", torch.stack((lat_grid / 60.0, lon_rad.sin(), lon_rad.cos()))[None])
        # Original 5-degree cell areas in pixel-unshuffle channel order (00, 01,
        # 10, 11). A partly dry patch contributes only the wet subcell areas.
        sublat = lat[None, :] + torch.tensor([-2.5, -2.5, 2.5, 2.5])[:, None]
        self.register_buffer("cell_area", (sublat * (math.pi / 180.0)).cos()[None, :, :, None])

    def weights(self, raw: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the area-normalized gather and location-normalized write weights."""
        coords = self.coords.expand(raw.shape[0], -1, -1, -1)
        logits = self.assignment(torch.cat((raw, coords), dim=1)).flatten(2)
        write = logits.softmax(dim=1) * valid.flatten(2)
        wet_union = (raw[:, 8:12] > 0) | (raw[:, 12:16] > 0)
        wet_area = (wet_union * self.cell_area).sum(dim=1, keepdim=True).flatten(2)
        weighted = write * wet_area
        mass = weighted.sum(dim=-1, keepdim=True)
        gather = weighted / torch.where(mass > 0, mass, torch.ones_like(mass))
        return gather, write

    def forward(self, raw: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        values = F.silu(self.lift(raw)) * valid
        gather, write = self.weights(raw, valid)
        tokens = torch.bmm(gather, values.flatten(2).transpose(1, 2))
        tokens = self.attention(tokens, gather.sum(dim=-1) > 0)
        h = torch.bmm(tokens.transpose(1, 2), write).reshape_as(values)
        return (values + F.silu(self.write(h))) * valid


class CellForecast(nn.Module):
    """One stand-alone scalar forecast from exactly three observed ocean frames."""

    def __init__(self, name: str) -> None:
        super().__init__()
        if name not in VALID_MODELS:
            raise ValueError(f"Unknown model {name!r}; expected one of {VALID_MODELS}")
        self.model_name = name

        # Construct every common layer first so a fresh identical seed generates
        # the same common weights for each of A, B and C.
        self.local = LocalBranch()
        self.fusion = nn.Conv2d(RAW_WIDTH + 2 * BRANCH_WIDTH, 16, 1)
        self.patch_merge = nn.Conv2d(RAW_WIDTH + 16, D_MODEL, 2, stride=2)
        self.temporal = nn.Linear(5 * D_MODEL, D_MODEL)
        self.position = nn.Parameter(0.02 * torch.randn(1, TOKEN_COUNT, D_MODEL))
        self.spatial = AttentionBlock(D_MODEL, 4)
        self.location_readout = nn.Linear(D_MODEL, 6)
        self.prediction = nn.Sequential(
            nn.Linear(TOKEN_COUNT * 6, 16), nn.SiLU(), nn.Dropout(DROPOUT), nn.Linear(16, 1)
        )

        if name == "A":
            self.branch = FFTBranch()
        elif name == "B":
            self.branch = RegionBranch()
        else:
            self.branch = LocalBranch(hidden=16)

    def _patch_input(self, x: torch.Tensor, wet: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(x, torch.Tensor) or x.ndim != 5 or x.shape[1:] != (MONTHS, 2, GRID_LAT, GRID_LON):
            raise ValueError("x must have shape [B, 3, 2, 24, 72]")
        if not x.is_floating_point() or x.shape[0] == 0:
            raise ValueError("x must be floating-point with a nonempty batch")
        if not isinstance(wet, torch.Tensor) or wet.shape != (x.shape[0], 2, GRID_LAT, GRID_LON):
            raise ValueError("wet must have shape [B, 2, 24, 72]")
        if wet.dtype != torch.bool:
            raise ValueError("wet must be a boolean tensor")

        batch = x.shape[0]
        x = x.to(dtype=self.fusion.weight.dtype)
        wet = wet.to(device=x.device)
        clean = torch.where(wet[:, None], x, 0.0)
        values = F.pixel_unshuffle(clean.reshape(batch * MONTHS, 2, GRID_LAT, GRID_LON), 2)
        flags = F.pixel_unshuffle(wet.to(dtype=x.dtype), 2)
        flags = flags[:, None].expand(-1, MONTHS, -1, -1, -1).reshape_as(values)
        raw = torch.cat((values, flags), dim=1).contiguous(memory_format=torch.channels_last)
        valid = flags.sum(dim=1, keepdim=True) > 0
        return raw, valid

    def forward(self, x: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
        raw, valid = self._patch_input(x, wet)
        batch = x.shape[0]
        local = self.local(raw, valid)
        other = self.branch(raw, valid)
        same_grid = F.silu(self.fusion(torch.cat((raw, local, other), dim=1))) * valid
        merged = self.patch_merge(torch.cat((raw, same_grid), dim=1))
        token_valid = F.max_pool2d(valid.float(), 2).flatten(1) > 0
        tokens = merged.flatten(2).transpose(1, 2) * token_valid.unsqueeze(-1)
        first, middle, last = tokens.reshape(batch, MONTHS, TOKEN_COUNT, D_MODEL).unbind(1)

        # Keep chronological order and the adjacent observed-month differences.
        changes = torch.cat((first, middle, last, middle - first, last - middle), dim=-1)
        tokens = last + F.silu(self.temporal(changes))
        valid_locations = token_valid.reshape(batch, MONTHS, TOKEN_COUNT)[:, -1]
        tokens = (tokens + self.position) * valid_locations.unsqueeze(-1)
        tokens = self.spatial(tokens, valid_locations)

        # Low-rank channel compression precedes the location-specific readout.
        # No terminal normalization erases the retained anomaly amplitudes.
        locations = self.location_readout(tokens) * valid_locations.unsqueeze(-1)
        return self.prediction(locations.flatten(1)).squeeze(-1)


def build(name: str) -> nn.Module:
    """Create a completely independent A, B or C forecaster."""
    return CellForecast(name)


def readout_parameters(model: CellForecast) -> Iterator[nn.Parameter]:
    """Parameters of the final location projection and scalar prediction MLP."""
    yield from model.location_readout.parameters()
    yield from model.prediction.parameters()


__all__ = ["VALID_MODELS", "build", "readout_parameters"]
