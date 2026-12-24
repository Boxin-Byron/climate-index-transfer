"""Factorial seasonal forecast models: 3 spatial encoders x 2 temporal modules.

Spatial encoders (shared across months, preserving coarse spatial coordinates):
- ``cnn``: longitude-periodic / latitude-zero-padded convolutional encoder
- ``unet``: multi-scale encoder-decoder with learnable upsampling and skip fusion
- ``fno``: 2D Fourier neural operator with split +/- latitude complex modes,
  latitude-only zero padding (longitude periodic), and 1x1 local linear bypass

Temporal modules (oldest-first monthly sequence [B, T, 32] -> [B, 32]):
- ``lstm``: single-layer LSTM reading the final time step
- ``transformer``: Transformer encoder with learnable sinusoid-initialized
  temporal positional embeddings reading the final time step
"""
import math
from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


SPATIAL_ENCODERS = ("cnn", "unet", "fno")
TEMPORAL_MODULES = ("lstm", "transformer")
VALID_MONTHS = (3, 6, 12)
EXPECTED_FRAME_SHAPE = (2, 24, 72)
FEATURE_DIM = 32
COARSE_GRID_SHAPE = (6, 18)


def count_parameters(module: nn.Module, real_equivalent: bool = True) -> int:
    """Count parameters in a module, optionally counting complex weights as 2 real scalars."""
    total = 0
    for param in module.parameters():
        factor = 2 if (real_equivalent and param.is_complex()) else 1
        total += param.numel() * factor
    return total


def _sinusoidal_positions(length: int, dim: int) -> torch.Tensor:
    """Create deterministic non-zero sinusoidal positional embeddings [1, length, dim]."""
    if dim % 2 != 0:
        raise ValueError(f"Embedding dimension must be even for sinusoidal encoding, got {dim}")
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / float(dim))
    )
    pe = torch.zeros(1, length, dim, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(positions * div_term)
    pe[0, :, 1::2] = torch.cos(positions * div_term)
    return pe


class PeriodicConvBlock(nn.Module):
    """2D convolution with circular longitude padding and zero latitude padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: int = 1,
    ) -> None:
        super().__init__()
        kh, kw = kernel_size
        if kh % 2 == 0 or kw % 2 == 0:
            raise ValueError(f"Odd kernel_size required, got {kernel_size}")
        self.lon_pad = kw // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kh // 2, 0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.lon_pad > 0:
            x = F.pad(x, (self.lon_pad, self.lon_pad, 0, 0), mode="circular")
        return F.silu(self.conv(x))


class SpatialProjectionHead(nn.Module):
    """Project a spatial feature map to a compact embedding while preserving 6x18 layout."""

    def __init__(self, in_channels: int, out_dim: int = FEATURE_DIM, pool_size: int = 4) -> None:
        super().__init__()
        if pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size}")
        layers = []
        if pool_size > 1:
            layers.append(nn.AvgPool2d(kernel_size=pool_size, stride=pool_size))
        flat_dim = in_channels * COARSE_GRID_SHAPE[0] * COARSE_GRID_SHAPE[1]
        layers.extend([nn.Flatten(), nn.Linear(flat_dim, out_dim), nn.Tanh()])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNEncoder(nn.Module):
    """Longitude-periodic convolutional spatial encoder [N, 2, 24, 72] -> [N, 32]."""

    def __init__(self, out_dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.features = nn.Sequential(
            PeriodicConvBlock(2, 12, kernel_size=(3, 5), stride=2),
            PeriodicConvBlock(12, 16, kernel_size=(3, 5), stride=2),
            PeriodicConvBlock(16, 16, kernel_size=(3, 3), stride=1),
            PeriodicConvBlock(16, 8, kernel_size=(3, 3), stride=1),
        )
        self.head = SpatialProjectionHead(8, out_dim=out_dim, pool_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class UNetEncoder(nn.Module):
    """Multi-scale U-Net spatial encoder with downsampling, upsampling, and skip fusion."""

    def __init__(self, out_dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.enc1 = PeriodicConvBlock(2, 12, kernel_size=(3, 5), stride=1)
        self.down1 = PeriodicConvBlock(12, 16, kernel_size=(3, 5), stride=2)
        self.down2 = PeriodicConvBlock(16, 24, kernel_size=(3, 5), stride=2)
        self.bottleneck = PeriodicConvBlock(24, 24, kernel_size=(3, 3), stride=1)

        self.up1 = nn.ConvTranspose2d(24, 16, kernel_size=2, stride=2)
        self.fuse1 = PeriodicConvBlock(32, 16, kernel_size=(3, 3), stride=1)

        self.up2 = nn.ConvTranspose2d(16, 12, kernel_size=2, stride=2)
        self.fuse2 = PeriodicConvBlock(24, 8, kernel_size=(3, 3), stride=1)

        self.head = SpatialProjectionHead(8, out_dim=out_dim, pool_size=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip1 = self.enc1(x)
        skip2 = self.down1(skip1)
        bottleneck = self.bottleneck(self.down2(skip2))

        up1 = self.up1(bottleneck)
        dec1 = self.fuse1(torch.cat([up1, skip2], dim=1))

        up2 = self.up2(dec1)
        dec2 = self.fuse2(torch.cat([up2, skip1], dim=1))
        return self.head(dec2)


class SpectralConv2d(nn.Module):
    """2D Fourier layer: periodic in longitude, zero-padded (non-periodic) in latitude.

    Positive and negative latitude frequency bands use separate complex weight tensors
    over non-overlapping slices ``[:modes_lat, :modes_lon]`` and ``[-modes_lat:, :modes_lon]``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_lat: int,
        modes_lon: int,
        lat_pad: int = 4,
    ) -> None:
        super().__init__()
        if modes_lat < 1 or modes_lon < 1:
            raise ValueError(
                f"Fourier mode counts must be positive, got modes_lat={modes_lat}, modes_lon={modes_lon}"
            )
        if lat_pad < 0:
            raise ValueError(f"lat_pad must be non-negative, got {lat_pad}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_lat = modes_lat
        self.modes_lon = modes_lon
        self.lat_pad = lat_pad

        scale = 1.0 / math.sqrt(float(in_channels))
        self.weight_pos = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_lat, modes_lon, dtype=torch.cfloat)
        )
        self.weight_neg = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_lat, modes_lon, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        if self.lat_pad > 0:
            x_pad = F.pad(x, (0, 0, self.lat_pad, self.lat_pad), mode="constant", value=0.0)
        else:
            x_pad = x

        h_pad = height + 2 * self.lat_pad
        if 2 * self.modes_lat > h_pad:
            raise ValueError(
                f"Overlapping latitude Fourier modes: 2 * {self.modes_lat} > {h_pad}"
            )
        if self.modes_lon > width // 2 + 1:
            raise ValueError(
                f"Longitude Fourier modes exceed rfft2 spectrum: {self.modes_lon} > {width // 2 + 1}"
            )

        x_ft = torch.fft.rfft2(x_pad, norm="ortho")
        w_pos = self.weight_pos.to(dtype=x_ft.dtype)
        w_neg = self.weight_neg.to(dtype=x_ft.dtype)

        out_ft = torch.zeros(
            batch,
            self.out_channels,
            h_pad,
            width // 2 + 1,
            dtype=x_ft.dtype,
            device=x_ft.device,
        )
        out_ft[:, :, :self.modes_lat, :self.modes_lon] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, :self.modes_lat, :self.modes_lon],
            w_pos,
        )
        out_ft[:, :, -self.modes_lat:, :self.modes_lon] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -self.modes_lat:, :self.modes_lon],
            w_neg,
        )

        out = torch.fft.irfft2(out_ft, s=(h_pad, width), norm="ortho")
        if self.lat_pad > 0:
            out = out[:, :, self.lat_pad : self.lat_pad + height, :]
        return out


class FNOBlock(nn.Module):
    """Single 2D FNO layer combining spectral convolution with a 1x1 local linear bypass."""

    def __init__(
        self,
        channels: int,
        modes_lat: int,
        modes_lon: int,
        lat_pad: int = 4,
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(
            channels,
            channels,
            modes_lat=modes_lat,
            modes_lon=modes_lon,
            lat_pad=lat_pad,
        )
        self.bypass = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.spectral(x) + self.bypass(x))


class FNOEncoder(nn.Module):
    """2D FNO spatial encoder [N, 2, 24, 72] -> [N, 32] preserving coarse spatial layout."""

    def __init__(
        self,
        out_dim: int = FEATURE_DIM,
        channels: int = 10,
        modes_lat: int = 6,
        modes_lon: int = 8,
        lat_pad: int = 4,
    ) -> None:
        super().__init__()
        self.lift = nn.Conv2d(2, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                FNOBlock(channels, modes_lat=modes_lat, modes_lon=modes_lon, lat_pad=lat_pad),
                FNOBlock(channels, modes_lat=modes_lat, modes_lon=modes_lon, lat_pad=lat_pad),
            ]
        )
        self.reduce = nn.Conv2d(channels, 8, kernel_size=1)
        self.head = SpatialProjectionHead(8, out_dim=out_dim, pool_size=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.lift(x))
        for block in self.blocks:
            h = block(h)
        h = F.silu(self.reduce(h))
        return self.head(h)


class LSTMTemporal(nn.Module):
    """Temporal encoder using an LSTM over oldest-first monthly features."""

    def __init__(self, dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=dim, hidden_size=dim, num_layers=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return out[:, -1, :]


class TransformerTemporal(nn.Module):
    """Temporal encoder using a Transformer with explicit temporal positional embeddings."""

    def __init__(
        self,
        dim: int = FEATURE_DIM,
        months: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 64,
    ) -> None:
        super().__init__()
        self.months = months
        self.pos_embedding = nn.Parameter(0.5 * _sinusoidal_positions(months, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=1,
            norm=nn.LayerNorm(dim),
            enable_nested_tensor=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.pos_embedding
        out = self.encoder(h)
        return out[:, -1, :]


class SeasonalForecaster(nn.Module):
    """Factorial seasonal forecaster combining a shared spatial encoder and temporal module.

    Args:
        spatial: One of ``('cnn', 'unet', 'fno')``.
        temporal: One of ``('lstm', 'transformer')``.
        months: Number of input months, one of ``(3, 6, 12)``.
    """

    def __init__(self, spatial: str, temporal: str, months: int = 3) -> None:
        super().__init__()
        if not isinstance(spatial, str) or spatial not in SPATIAL_ENCODERS:
            raise ValueError(
                f"Invalid spatial encoder {spatial!r}; expected one of {SPATIAL_ENCODERS}"
            )
        if not isinstance(temporal, str) or temporal not in TEMPORAL_MODULES:
            raise ValueError(
                f"Invalid temporal module {temporal!r}; expected one of {TEMPORAL_MODULES}"
            )
        if isinstance(months, bool) or not isinstance(months, int) or months not in VALID_MONTHS:
            raise ValueError(
                f"Invalid months {months!r}; expected one of {VALID_MONTHS}"
            )

        self.spatial = spatial
        self.temporal = temporal
        self.months = months
        self.feature_dim = FEATURE_DIM

        if spatial == "cnn":
            self.encoder: nn.Module = CNNEncoder(out_dim=FEATURE_DIM)
        elif spatial == "unet":
            self.encoder = UNetEncoder(out_dim=FEATURE_DIM)
        else:
            self.encoder = FNOEncoder(out_dim=FEATURE_DIM)

        if temporal == "lstm":
            self.temporal_module: nn.Module = LSTMTemporal(dim=FEATURE_DIM)
        else:
            self.temporal_module = TransformerTemporal(dim=FEATURE_DIM, months=months)

        self.head = nn.Linear(FEATURE_DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor input, got {type(x).__name__}")
        if not x.is_floating_point():
            raise ValueError(f"Expected floating-point tensor input, got dtype {x.dtype}")
        if x.ndim != 5:
            raise ValueError(
                f"Expected 5D input [B, {self.months}, 2, 24, 72], got {x.ndim}D tensor {tuple(x.shape)}"
            )
        if x.shape[0] < 1:
            raise ValueError(f"Batch size must be >= 1, got shape {tuple(x.shape)}")
        if x.shape[1] != self.months:
            raise ValueError(
                f"Expected {self.months} input months along dim=1, got {x.shape[1]}"
            )
        if tuple(x.shape[2:]) != EXPECTED_FRAME_SHAPE:
            raise ValueError(
                f"Expected frame shape {EXPECTED_FRAME_SHAPE} along dims 2..4, got {tuple(x.shape[2:])}"
            )

        batch_size = x.shape[0]
        frames = x.reshape(batch_size * self.months, *EXPECTED_FRAME_SHAPE)
        spatial_features = self.encoder(frames).reshape(batch_size, self.months, self.feature_dim)
        temporal_features = self.temporal_module(spatial_features)
        return self.head(temporal_features).squeeze(-1)


__all__ = [
    "CNNEncoder",
    "FNOBlock",
    "FNOEncoder",
    "LSTMTemporal",
    "PeriodicConvBlock",
    "SPATIAL_ENCODERS",
    "SeasonalForecaster",
    "SpatialProjectionHead",
    "SpectralConv2d",
    "TEMPORAL_MODULES",
    "TransformerTemporal",
    "UNetEncoder",
    "VALID_MONTHS",
    "count_parameters",
]
