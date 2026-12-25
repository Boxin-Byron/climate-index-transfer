"""Lead-dependent architectural and regularization control models (months=3).

Five variants sharing the canonical input/output contract:
- Input: floating-point ``Tensor[B, 3, 2, 24, 72]`` (B >= 1, 3 months oldest-first,
  2 channels [SST, T300], 24 latitudes, 72 longitudes).
- Output: ``Tensor[B]`` (scalar Niño3.4 anomaly forecast per sample).

Variants:
- ``ham30``: Ham et al. (2019) C30H30 CNN architecture with PyTorch default
  initialization and contiguous CPU tensors (117,511 parameters).
- ``cnn_tf``: Factorial CNN + Transformer forecaster (43,165 parameters).
- ``drop_tf``: Factorial FNO + Transformer with Dropout(p=0.3) before the
  temporal module and before the linear head; parameter layout and seeded
  initial weights are bit-for-bit identical to ``fno_tf`` (75,155 parameters).
- ``fno_tf``: Factorial FNO + Transformer baseline (75,155 parameters).
- ``early_fno``: Early-fusion 6-channel FNO without a temporal Transformer,
  mapping directly from the 32-dim spatial projection to scalar output
  (66,491 real-equivalent parameters).
"""

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from models.factorial import (
    EXPECTED_FRAME_SHAPE,
    FEATURE_DIM,
    FNOBlock,
    SeasonalForecaster,
    SpatialProjectionHead,
    count_parameters,
)


VARIANTS: Tuple[str, ...] = ("ham30", "cnn_tf", "drop_tf", "fno_tf", "early_fno")
MONTHS = 3
DEFAULT_DROPOUT = 0.3

EXPECTED_PARAMETERS: Dict[str, int] = {
    "ham30": 117511,
    "cnn_tf": 43165,
    "drop_tf": 75155,
    "fno_tf": 75155,
    "early_fno": 66491,
}


def _validate_input(x: torch.Tensor, months: int = MONTHS) -> None:
    """Validate [B, months, 2, 24, 72] floating-point input tensor."""
    if not isinstance(x, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor input, got {type(x).__name__}")
    if not x.is_floating_point():
        raise ValueError(f"Expected floating-point tensor input, got dtype {x.dtype}")
    if x.ndim != 5:
        raise ValueError(
            f"Expected 5D input [B, {months}, 2, 24, 72], got {x.ndim}D tensor {tuple(x.shape)}"
        )
    if x.shape[0] < 1:
        raise ValueError(f"Batch size must be >= 1, got shape {tuple(x.shape)}")
    if x.shape[1] != months:
        raise ValueError(f"Expected {months} input months along dim=1, got {x.shape[1]}")
    if tuple(x.shape[2:]) != EXPECTED_FRAME_SHAPE:
        raise ValueError(
            f"Expected frame shape {EXPECTED_FRAME_SHAPE} along dims 2..4, "
            f"got {tuple(x.shape[2:])}"
        )


class Ham30Forecaster(nn.Module):
    """Ham C30H30 CNN architecture with PyTorch default init on standard contiguous tensors."""

    def __init__(self, channels: int = 30, hidden: int = 30) -> None:
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError(f"channels must be a positive integer, got {channels!r}")
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError(f"hidden must be a positive integer, got {hidden!r}")

        self.months = MONTHS
        self.channels = channels
        self.hidden = hidden

        in_channels = MONTHS * EXPECTED_FRAME_SHAPE[0]  # 6 (3 SST + 3 T300)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=(8, 4), padding="same"),
            nn.Tanh(),
            nn.MaxPool2d(2),
            nn.Conv2d(channels, channels, kernel_size=(4, 2), padding="same"),
            nn.Tanh(),
            nn.MaxPool2d(2),
            nn.Conv2d(channels, channels, kernel_size=(4, 2), padding="same"),
            nn.Tanh(),
            nn.Flatten(),
            nn.Linear(108 * channels, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [B, 3, 2, 24, 72] -> [B, 6 (SST x3, T300 x3), 72 (lon), 24 (lat)]."""
        batch_size = x.shape[0]
        return x.permute(0, 2, 1, 4, 3).contiguous().reshape(batch_size, 6, 72, 24)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _validate_input(x, self.months)
        prepared = self._prepare_input(x)
        return self.net(prepared).squeeze(-1)


class DropFNOTransformer(SeasonalForecaster):
    """FNO + Transformer with Dropout(p=0.3) before temporal module and before head.

    Subclasses ``SeasonalForecaster("fno", "transformer", months=3)`` without
    adding parameters or buffers so that ``state_dict()`` and seeded initial
    weights match ``fno_tf`` bit-for-bit.
    """

    def __init__(self, dropout: float = DEFAULT_DROPOUT) -> None:
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError(f"dropout must be a float in [0, 1), got {dropout!r}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

        super().__init__("fno", "transformer", months=MONTHS)
        self.dropout = float(dropout)
        self.spatial_dropout = nn.Dropout(p=self.dropout)
        self.head_dropout = nn.Dropout(p=self.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _validate_input(x, self.months)
        batch_size = x.shape[0]
        frames = x.reshape(batch_size * self.months, *EXPECTED_FRAME_SHAPE)
        spatial_features = self.encoder(frames).reshape(batch_size, self.months, self.feature_dim)
        spatial_features = self.spatial_dropout(spatial_features)
        temporal_features = self.temporal_module(spatial_features)
        temporal_features = self.head_dropout(temporal_features)
        return self.head(temporal_features).squeeze(-1)


class EarlyFNOForecaster(nn.Module):
    """Early-fusion 6-channel 2D FNO forecaster without a temporal Transformer."""

    def __init__(
        self,
        out_dim: int = FEATURE_DIM,
        channels: int = 10,
        modes_lat: int = 6,
        modes_lon: int = 8,
        lat_pad: int = 4,
    ) -> None:
        super().__init__()
        self.months = MONTHS
        self.feature_dim = out_dim

        in_channels = MONTHS * EXPECTED_FRAME_SHAPE[0]  # 6
        self.lift = nn.Conv2d(in_channels, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                FNOBlock(channels, modes_lat=modes_lat, modes_lon=modes_lon, lat_pad=lat_pad),
                FNOBlock(channels, modes_lat=modes_lat, modes_lon=modes_lon, lat_pad=lat_pad),
            ]
        )
        self.reduce = nn.Conv2d(channels, 8, kernel_size=1)
        self.projection = SpatialProjectionHead(8, out_dim=out_dim, pool_size=4)
        self.head = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _validate_input(x, self.months)
        batch_size = x.shape[0]
        fused = x.reshape(
            batch_size,
            self.months * EXPECTED_FRAME_SHAPE[0],
            EXPECTED_FRAME_SHAPE[1],
            EXPECTED_FRAME_SHAPE[2],
        )
        h = F.silu(self.lift(fused))
        for block in self.blocks:
            h = block(h)
        h = F.silu(self.reduce(h))
        features = self.projection(h)
        return self.head(features).squeeze(-1)


def make_model(variant: str) -> nn.Module:
    """Instantiate one of the 5 control variants (call after ``torch.manual_seed``)."""
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"Invalid variant {variant!r}; expected one of {VARIANTS}")
    if variant == "ham30":
        return Ham30Forecaster(channels=30, hidden=30)
    if variant == "cnn_tf":
        return SeasonalForecaster("cnn", "transformer", months=MONTHS)
    if variant == "drop_tf":
        return DropFNOTransformer(dropout=DEFAULT_DROPOUT)
    if variant == "fno_tf":
        return SeasonalForecaster("fno", "transformer", months=MONTHS)
    return EarlyFNOForecaster()


__all__ = [
    "DEFAULT_DROPOUT",
    "DropFNOTransformer",
    "EXPECTED_PARAMETERS",
    "EarlyFNOForecaster",
    "Ham30Forecaster",
    "MONTHS",
    "SeasonalForecaster",
    "VARIANTS",
    "count_parameters",
    "make_model",
]
