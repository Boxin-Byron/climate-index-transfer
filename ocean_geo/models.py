"""Three-month forecasts through two masked spatial branches and a geographic readout."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .grid import Grid


VALID_MODELS = ("A", "B", "C")
GRID_SHAPE = (24, 72)
MONTHS = 3
WIDTH = 24
HEADS = 3
HEAD_WIDTH = 4
ATTENTION_WIDTH = HEADS * HEAD_WIDTH


class ZonalConv(nn.Module):
    """Bias-free convolution with periodic longitude and zero latitude padding."""

    def __init__(self, incoming: int, outgoing: int, dilation: int) -> None:
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv2d(incoming, outgoing, 3, padding=(1, 0), dilation=(1, dilation), bias=False).to(
            memory_format=torch.channels_last
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding = self.dilation
        x = torch.cat((x[..., -padding:], x, x[..., :padding]), dim=-1)
        return self.conv(x.contiguous(memory_format=torch.channels_last))


class LocalBranch(nn.Module):
    """Two signed zonal means followed by two independently learned channels."""

    def __init__(self, dilation: int = 1) -> None:
        super().__init__()
        self.window = 2 * dilation + 1
        self.conv1 = ZonalConv(2, 8, dilation)
        self.conv2 = ZonalConv(8, 2, dilation)

    def forward(self, x: torch.Tensor, g: Grid) -> torch.Tensor:
        batch, months, channels, height, width = x.shape
        flat = x.reshape(batch * months, channels, height, width)
        mask = g.common[:, None].expand(-1, months, -1, -1).reshape(-1, 1, height, width)
        hidden = F.silu(self.conv1(flat)) * mask
        learned = (self.conv2(hidden) * mask).reshape_as(x)
        return torch.cat((g.zonal_mean(x, self.window), learned), dim=2)


class FourierBranch(nn.Module):
    """A phase-preserving low-mode operator with 304 real mixing degrees of freedom."""

    def __init__(self) -> None:
        super().__init__()
        # Positive longitude frequencies have seven independent latitude rows.
        # On the longitude-zero axis only latitude +1,+2,+3 are independent;
        # negative latitude follows by conjugation and the origin is fixed zero.
        self.weight = nn.Parameter(0.5 * torch.randn(7, 5, 2, 2, 2))
        self.axis = nn.Parameter(0.5 * torch.randn(3, 2, 2, 2))

    def forward(self, x: torch.Tensor, g: Grid) -> torch.Tensor:
        batch, months = x.shape[:2]
        original_mean = g.wet_mean(x)
        centered = (x - original_mean) * g.wet[:, None]
        flat = centered.reshape(-1, 2, *GRID_SHAPE)
        padded = F.pad(flat, (0, 0, 4, 4))
        spectrum = torch.fft.rfft2(padded, norm="ortho")
        # Work in signed latitude order -3,-2,-1,0,1,2,3.
        selected = torch.cat((spectrum[..., -3:, :6], spectrum[..., :4, :6]), dim=-2)
        mixing = torch.view_as_complex(self.weight)
        positive_axis = torch.view_as_complex(self.axis)
        axis = torch.cat((positive_axis.flip(0).conj(), positive_axis.new_zeros(1, 2, 2), positive_axis))
        mixed_lon = torch.einsum("nilf,lfio->nolf", selected[..., 1:], mixing)
        mixed_axis = torch.einsum("nil,lio->nol", selected[..., 0], axis)
        mixed = torch.cat((mixed_axis.unsqueeze(-1), mixed_lon), dim=-1)

        # Invert the fixed and mixed modes in one batched FFT.
        both = torch.cat((selected, mixed), dim=1)
        missing = both.new_zeros(both.shape[0], 4, spectrum.shape[-2] - 7, 6)
        low = torch.cat((both[..., 3:, :], missing, both[..., :3, :]), dim=-2)
        coefficients = F.pad(low, (0, spectrum.shape[-1] - 6))
        spatial = torch.fft.irfft2(coefficients, s=padded.shape[-2:], norm="ortho")
        spatial = spatial[..., 4:-4, :].reshape(batch, months, 4, *GRID_SHAPE)
        fixed, learned = spatial.split(2, dim=2)

        fixed = (fixed - g.wet_mean(fixed) + original_mean) * g.wet[:, None]
        # The mixed spectrum has no DC coefficient; cropping and wet masking
        # can nevertheless give its reconstructed field a nonzero area mean.
        learned = learned * g.common[:, None, None]
        return torch.cat((fixed, learned), dim=2)


class RegionBranch(nn.Module):
    """Fixed geographic pooling and monthly, temperature-dependent region exchange."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(5, 8, bias=False)
        self.key = nn.Linear(5, 8, bias=False)
        self.value = nn.Linear(2, 8, bias=False)
        self.out = nn.Linear(8, 2, bias=False)

    def forward(self, x: torch.Tensor, g: Grid) -> torch.Tensor:
        regional = g.region_mean(x)
        coords = g.region_position[:, None].expand(-1, x.shape[1], -1, -1)
        conditioned = torch.cat((regional, coords), dim=-1)
        query = self.query(conditioned)
        key = self.key(conditioned)
        value = self.value(regional)
        valid = g.region_valid[:, None, :, None]
        scores = (query @ key.transpose(-2, -1)) * (8**-0.5)
        scores = scores.masked_fill(~valid.transpose(-2, -1), torch.finfo(scores.dtype).min)
        attention = scores.softmax(dim=-1) * valid.transpose(-2, -1)
        exchanged = self.out(attention @ value) * valid
        fixed = g.region_broadcast(regional)
        learned = g.region_broadcast(exchanged, mixed=True)
        return torch.cat((fixed, learned), dim=2)


class NeighborAttention(nn.Module):
    """Pre-normalized three-head attention over common-wet edge neighbors only."""

    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, ATTENTION_WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, ATTENTION_WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, ATTENTION_WIDTH, bias=False)
        self.out = nn.Linear(ATTENTION_WIDTH, WIDTH, bias=False)
        self.feedforward_norm = nn.LayerNorm(WIDTH)
        self.feedforward = nn.Sequential(
            nn.Linear(WIDTH, WIDTH, bias=False), nn.SiLU(), nn.Linear(WIDTH, WIDTH, bias=False)
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, tokens: torch.Tensor, g: Grid) -> torch.Tensor:
        batch, blocks, _ = tokens.shape
        normalized = self.attention_norm(tokens)
        # Absolute position influences where to attend; value projections carry
        # the normalized temperatures and their changes without position terms.
        positioned = normalized + g.position
        query = self.query(positioned).reshape(batch, blocks, HEADS, HEAD_WIDTH)
        key = self.key(positioned)
        value = self.value(normalized)
        neighbors = g.neighbor_index.shape[-1]
        pairs = torch.cat((key, value), dim=-1).index_select(1, g.neighbor_index.reshape(-1))
        pairs = pairs.reshape(batch, blocks, neighbors, 2, HEADS, HEAD_WIDTH)
        nearby_key, nearby_value = pairs.unbind(3)

        scores = (query.unsqueeze(2) * nearby_key).sum(dim=-1) * (HEAD_WIDTH**-0.5)
        active = g.neighbor_active.unsqueeze(-1)
        scores = scores.masked_fill(~active, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=2) * active
        attended = (weights.unsqueeze(-1) * nearby_value).sum(dim=2)

        mask = g.block_valid.unsqueeze(-1)
        attended = self.out(attended.reshape(batch, blocks, ATTENTION_WIDTH))
        tokens = (tokens + self.dropout(attended)) * mask
        update = self.feedforward(self.feedforward_norm(tokens))
        return (tokens + self.dropout(update)) * mask


class Forecast(nn.Module):
    """An independent scalar forecaster for one model, target season and lead."""

    def __init__(self, name: str) -> None:
        super().__init__()
        if name not in VALID_MODELS:
            raise ValueError(f"Unknown model {name!r}; expected one of {VALID_MODELS}")
        self.model_name = name
        # Common initialization is identical for a matched seed across models.
        self.local = LocalBranch()
        self.attention = NeighborAttention()
        self.location_projection = nn.Linear(WIDTH, 2, bias=False)
        self.readout = nn.Linear(16, 1)
        if name == "A":
            self.second = FourierBranch()
        elif name == "B":
            self.second = RegionBranch()
        else:
            self.second = LocalBranch(dilation=2)

    def branches(self, x: torch.Tensor, g: Grid) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the two area-pooled monthly representations before time differencing."""
        if x.ndim != 5 or x.shape[1:] != (MONTHS, 2, *GRID_SHAPE):
            raise ValueError("x must have shape [B, 3, 2, 24, 72]")
        if x.dtype != torch.float32 or x.shape[0] == 0:
            raise ValueError("x must be a nonempty float32 batch")
        if g.wet.shape != (x.shape[0], 2, *GRID_SHAPE):
            raise ValueError("grid masks must match the input batch")
        clean = torch.where(g.wet[:, None], x, 0.0)
        return g.pool(self.local(clean, g)), g.pool(self.second(clean, g))

    @staticmethod
    def temporal(local: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """Same-block fusion followed by ordered (last, middle-first, last-middle)."""
        first, middle, last = torch.cat((local, second), dim=-1).unbind(dim=1)
        return torch.cat((last, middle - first, last - middle), dim=-1)

    def features(self, local: torch.Tensor, second: torch.Tensor, g: Grid) -> torch.Tensor:
        """Return eight geographic projections of the learned rank-two block state."""
        tokens = self.temporal(local, second) * g.block_valid.unsqueeze(-1)
        tokens = self.attention(tokens, g)
        return g.readout(self.location_projection(tokens)).flatten(1)

    def forward(self, x: torch.Tensor, g: Grid) -> torch.Tensor:
        return self.readout(self.features(*self.branches(x, g), g)).squeeze(-1)


def build(name: str) -> Forecast:
    """Build A, B or C with independent trainable parameters."""
    return Forecast(name)
