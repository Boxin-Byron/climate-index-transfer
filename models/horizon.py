"""HorizonNet: multi-lead Niño3.4 seasonal forecasting architecture.

Extends the global FNO + Transformer backbone from ``models.factorial`` with
three optional physical/structural components and a parameter-shared 22-lead
decoder (leads 2..23 months):

- ``local``: native 5-degree equatorial Pacific encoder (10S-10N, 120E-280E)
  with causal monthly first-differences and no spatial downsampling pooling
- ``state``: causal monthly encoder for 10 climate mode anomalies + monthly
  first-differences, plus a direct origin-month state+tendency bypass into the
  shared decoder
- ``season``: exact modulo-12 annual and semiannual (sin, cos) calendar phase
  conditioning at both input months and target forecast months
"""
import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from models.factorial import (
    EXPECTED_FRAME_SHAPE,
    FEATURE_DIM,
    FNOEncoder,
    TransformerTemporal,
    count_parameters,
)


INPUT_MONTHS = 3
STATE_DIM = 10
PHASE_DIM = 4
LEADS = tuple(range(2, 24))
NUM_LEADS = len(LEADS)
DROPOUT_P = 0.25

# Native 5-degree grid coordinates: lat = -55:5:60 (24 pts), lon = 0:5:355 (72 pts).
# Equatorial Pacific box: lat in [-10, +10] (indices 9..13, 5 pts),
# lon in [120E, 280E] (indices 24..56, 33 pts).
EQ_LAT_SLICE = slice(9, 14)
EQ_LON_SLICE = slice(24, 57)
EQ_GRID_SHAPE = (5, 33)

LEAD_EMBED_DIM = 16
DECODER_HIDDEN_DIM = 64

_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def append_monthly_diff(seq: torch.Tensor) -> torch.Tensor:
    """Append causal monthly first-differences along dim=2 (earliest month diff = 0).

    Args:
        seq: Tensor of shape ``[B, T, C, ...]`` ordered oldest-to-newest along dim=1.

    Returns:
        Tensor of shape ``[B, T, 2 * C, ...]`` where the appended channels are
        exact zeros at ``t=0`` and ``seq[:, t] - seq[:, t - 1]`` for ``t >= 1``.
    """
    if not isinstance(seq, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor, got {type(seq).__name__}")
    if seq.ndim < 3:
        raise ValueError(
            f"Expected tensor with ndim >= 3 [B, T, C, ...], got shape {tuple(seq.shape)}"
        )
    if seq.shape[1] < 1:
        raise ValueError(f"Time dimension must be >= 1, got shape {tuple(seq.shape)}")

    zero_first = torch.zeros_like(seq[:, :1])
    if seq.shape[1] > 1:
        diffs = seq[:, 1:] - seq[:, :-1]
        delta = torch.cat([zero_first, diffs], dim=1)
    else:
        delta = zero_first
    return torch.cat([seq, delta], dim=2)


def calendar_phase_features(
    months: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute 4D annual + semiannual (sin, cos) phase features from 0-based month indices.

    Modulo-12 reduction is performed in integer arithmetic before floating-point
    conversion to guarantee exact 12-month periodicity (including negative wrap-around
    and large month indices without floating-point drift).

    Args:
        months: Integer tensor of 0-based month indices (any shape ``[...]``).
        dtype: Output floating-point dtype (default ``torch.float32``).

    Returns:
        Tensor of shape ``[..., 4]`` containing
        ``[sin(2*pi*m/12), cos(2*pi*m/12), sin(4*pi*m/12), cos(4*pi*m/12)]``.
    """
    if not isinstance(months, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor for months, got {type(months).__name__}")
    if months.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"Expected integer tensor for months, got dtype {months.dtype}")

    m = torch.remainder(months, 12).to(dtype=dtype)
    annual = m * (2.0 * math.pi / 12.0)
    semiannual = m * (4.0 * math.pi / 12.0)
    return torch.stack(
        [
            torch.sin(annual),
            torch.cos(annual),
            torch.sin(semiannual),
            torch.cos(semiannual),
        ],
        dim=-1,
    )


class LocalPacificEncoder(nn.Module):
    """Native-resolution 5-degree equatorial Pacific encoder [B, T, 2, 24, 72] -> [B, T, 32].

    Extracts ``[-10..+10] x [120E..280E]`` (shape ``(5, 33)``), appends causal
    monthly first-differences (``[SSTa, T300a, dSSTa, dT300a]``), and applies
    two 3x3 convolutions with zero downsampling pooling before linear projection.
    """

    def __init__(self, out_dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.conv1 = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 3, kernel_size=3, padding=1)
        flat_dim = 3 * EQ_GRID_SHAPE[0] * EQ_GRID_SHAPE[1]
        self.proj = nn.Linear(flat_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor, got {type(x).__name__}")
        if x.ndim != 5 or tuple(x.shape[2:]) != EXPECTED_FRAME_SHAPE:
            raise ValueError(
                f"Expected 5D tensor [B, T, 2, 24, 72], got shape {tuple(x.shape)}"
            )

        eq = x[:, :, :, EQ_LAT_SLICE, EQ_LON_SLICE]
        eq_with_diff = append_monthly_diff(eq)
        batch_size, months = eq_with_diff.shape[0], eq_with_diff.shape[1]

        h = eq_with_diff.reshape(batch_size * months, 4, EQ_GRID_SHAPE[0], EQ_GRID_SHAPE[1])
        h = F.silu(self.conv1(h))
        h = F.silu(self.conv2(h))
        h = torch.flatten(h, start_dim=1)
        h = torch.tanh(self.proj(h))
        return h.reshape(batch_size, months, self.out_dim)


class StateEncoder(nn.Module):
    """Causal per-month MLP encoder for raw mode anomalies + monthly first-differences."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        out_dim: int = FEATURE_DIM,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.out_dim = out_dim
        self.fc1 = nn.Linear(2 * state_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if not isinstance(states, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor, got {type(states).__name__}")
        if states.ndim != 3 or states.shape[2] != self.state_dim:
            raise ValueError(
                f"Expected 3D tensor [B, T, {self.state_dim}], got shape {tuple(states.shape)}"
            )

        state_with_diff = append_monthly_diff(states)
        h = F.silu(self.fc1(state_with_diff))
        return torch.tanh(self.fc2(h))


class SharedHorizonDecoder(nn.Module):
    """Parameter-shared 22-lead decoder predicting Niño3.4 for leads 2..23 months.

    All optional projections are constructed in a fixed order before disabled
    projections are removed, keeping initialization aligned across ablations.
    """

    def __init__(
        self,
        state: bool,
        season: bool,
        temporal_dim: int = FEATURE_DIM,
        state_dim: int = STATE_DIM,
        lead_embed_dim: int = LEAD_EMBED_DIM,
        hidden_dim: int = DECODER_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        if not isinstance(state, bool):
            raise ValueError(f"state must be a bool, got {type(state).__name__}")
        if not isinstance(season, bool):
            raise ValueError(f"season must be a bool, got {type(season).__name__}")

        self.state = state
        self.season = season
        self.temporal_dim = temporal_dim
        self.state_dim = state_dim
        self.lead_embed_dim = lead_embed_dim
        self.hidden_dim = hidden_dim

        leads = torch.arange(LEADS[0], LEADS[-1] + 1, dtype=torch.long)
        norm_leads = ((leads.to(dtype=torch.float32) - 12.5) / 10.5).unsqueeze(-1)
        lead_indices = torch.arange(NUM_LEADS, dtype=torch.long)

        self.register_buffer("leads", leads)
        self.register_buffer("norm_leads", norm_leads)
        self.register_buffer("lead_indices", lead_indices)

        # Construct all submodules in fixed order for identical RNG alignment.
        self.lead_embedding = nn.Embedding(NUM_LEADS, lead_embed_dim)
        self.fc1_base = nn.Linear(temporal_dim + lead_embed_dim + 1, hidden_dim)
        self.fc1_phase: Optional[nn.Linear] = nn.Linear(PHASE_DIM, hidden_dim, bias=False)
        self.fc1_state: Optional[nn.Linear] = nn.Linear(2 * state_dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, 1)

        # Cleanly remove disabled projections so they hold zero parameters.
        if not season:
            del self.fc1_phase
            self.fc1_phase = None
        if not state:
            del self.fc1_state
            self.fc1_state = None

    def forward(
        self,
        temporal_feat: torch.Tensor,
        origin: Optional[torch.Tensor] = None,
        state_bypass: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = temporal_feat.shape[0]
        lead_emb = self.lead_embedding(self.lead_indices)

        temporal_exp = temporal_feat.unsqueeze(1).expand(batch_size, NUM_LEADS, self.temporal_dim)
        lead_emb_exp = lead_emb.unsqueeze(0).expand(batch_size, NUM_LEADS, self.lead_embed_dim)
        norm_leads_exp = self.norm_leads.unsqueeze(0).expand(batch_size, NUM_LEADS, 1)

        base_in = torch.cat([temporal_exp, lead_emb_exp, norm_leads_exp], dim=-1)
        h = self.fc1_base(base_in)

        if self.season:
            if origin is None:
                raise ValueError("origin is required when season=True")
            target_months = origin.unsqueeze(1) + self.leads.unsqueeze(0)
            target_phase = calendar_phase_features(target_months, dtype=temporal_feat.dtype)
            h = h + self.fc1_phase(target_phase)

        if self.state:
            if state_bypass is None:
                raise ValueError("state_bypass is required when state=True")
            h = h + self.fc1_state(state_bypass).unsqueeze(1)

        h = F.gelu(h)
        return self.fc2(h).squeeze(-1)


class HorizonNet(nn.Module):
    """Multi-lead Niño3.4 forecaster with ablative local, state, and season branches.

    Args:
        local: Enable native 5-degree equatorial Pacific encoder branch.
        state: Enable 10-mode state encoder branch and direct decoder bypass.
        season: Enable annual + semiannual calendar phase conditioning (default ``True``).
    """

    def __init__(self, local: bool, state: bool, season: bool = True) -> None:
        super().__init__()
        if not isinstance(local, bool):
            raise ValueError(f"local must be a bool, got {type(local).__name__} ({local!r})")
        if not isinstance(state, bool):
            raise ValueError(f"state must be a bool, got {type(state).__name__} ({state!r})")
        if not isinstance(season, bool):
            raise ValueError(f"season must be a bool, got {type(season).__name__} ({season!r})")

        self.local = local
        self.state = state
        self.season = season
        self.feature_dim = FEATURE_DIM

        self.register_buffer("input_offsets", torch.tensor([-2, -1, 0], dtype=torch.long))

        # Construct all submodules in fixed order regardless of flags for exact RNG alignment.
        self.fno = FNOEncoder()
        self.local_branch: Optional[LocalPacificEncoder] = LocalPacificEncoder(
            out_dim=FEATURE_DIM
        )
        self.state_branch: Optional[StateEncoder] = StateEncoder(
            state_dim=STATE_DIM,
            out_dim=FEATURE_DIM,
        )
        self.input_phase: Optional[nn.Linear] = nn.Linear(
            PHASE_DIM,
            FEATURE_DIM,
            bias=False,
        )
        self.input_dropout = nn.Dropout(p=DROPOUT_P)
        self.temporal = TransformerTemporal(months=INPUT_MONTHS)
        self.temporal_dropout = nn.Dropout(p=DROPOUT_P)
        self.decoder = SharedHorizonDecoder(state=state, season=season)

        # Cleanly delete disabled submodules so they contribute 0 parameters.
        if not local:
            del self.local_branch
            self.local_branch = None
        if not state:
            del self.state_branch
            self.state_branch = None
        if not season:
            del self.input_phase
            self.input_phase = None

    def _validate_inputs(
        self,
        x: torch.Tensor,
        origin: torch.Tensor,
        states: torch.Tensor,
    ) -> int:
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor for x, got {type(x).__name__}")
        if x.dtype != torch.float32:
            raise ValueError(f"Expected torch.float32 for x, got {x.dtype}")
        if x.ndim != 5:
            raise ValueError(
                f"Expected 5D x [B, {INPUT_MONTHS}, 2, 24, 72], "
                f"got {x.ndim}D tensor {tuple(x.shape)}"
            )
        batch_size = x.shape[0]
        if batch_size < 1:
            raise ValueError(f"Batch size must be >= 1, got x shape {tuple(x.shape)}")
        if x.shape[1] != INPUT_MONTHS:
            raise ValueError(
                f"Expected {INPUT_MONTHS} input months in x along dim=1, got {x.shape[1]}"
            )
        if tuple(x.shape[2:]) != EXPECTED_FRAME_SHAPE:
            raise ValueError(
                f"Expected frame shape {EXPECTED_FRAME_SHAPE} along dims 2..4, "
                f"got {tuple(x.shape[2:])}"
            )

        if not isinstance(origin, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor for origin, got {type(origin).__name__}")
        if origin.dtype != torch.long:
            raise ValueError(f"Expected torch.long for origin, got {origin.dtype}")
        if origin.ndim != 1:
            raise ValueError(
                f"Expected 1D origin [B], got {origin.ndim}D tensor {tuple(origin.shape)}"
            )
        if origin.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch: x has B={batch_size}, origin has shape {tuple(origin.shape)}"
            )
        if origin.device != x.device:
            raise ValueError(
                f"Device mismatch: x is on {x.device}, origin is on {origin.device}"
            )

        if not isinstance(states, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor for states, got {type(states).__name__}")
        if states.dtype != torch.float32:
            raise ValueError(f"Expected torch.float32 for states, got {states.dtype}")
        if states.ndim != 3:
            raise ValueError(
                f"Expected 3D states [B, {INPUT_MONTHS}, {STATE_DIM}], "
                f"got {states.ndim}D tensor {tuple(states.shape)}"
            )
        if tuple(states.shape) != (batch_size, INPUT_MONTHS, STATE_DIM):
            raise ValueError(
                f"Expected states shape {(batch_size, INPUT_MONTHS, STATE_DIM)}, "
                f"got {tuple(states.shape)}"
            )
        if states.device != x.device:
            raise ValueError(
                f"Device mismatch: x is on {x.device}, states is on {states.device}"
            )

        return batch_size

    def forward(
        self,
        x: torch.Tensor,
        origin: torch.Tensor,
        states: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = self._validate_inputs(x, origin, states)

        frames = x.reshape(batch_size * INPUT_MONTHS, *EXPECTED_FRAME_SHAPE)
        tokens = self.fno(frames).reshape(batch_size, INPUT_MONTHS, self.feature_dim)

        if self.local:
            tokens = tokens + self.local_branch(x)

        state_bypass: Optional[torch.Tensor] = None
        if self.state:
            tokens = tokens + self.state_branch(states)
            state_with_diff = append_monthly_diff(states)
            state_bypass = state_with_diff[:, -1, :]

        if self.season:
            input_months = origin.unsqueeze(1) + self.input_offsets.unsqueeze(0)
            input_phase = calendar_phase_features(input_months, dtype=x.dtype)
            tokens = tokens + self.input_phase(input_phase)

        tokens = self.input_dropout(tokens)
        temporal_feat = self.temporal(tokens)
        temporal_feat = self.temporal_dropout(temporal_feat)

        return self.decoder(
            temporal_feat,
            origin=origin if self.season else None,
            state_bypass=state_bypass,
        )


__all__ = [
    "DECODER_HIDDEN_DIM",
    "DROPOUT_P",
    "EQ_GRID_SHAPE",
    "EQ_LAT_SLICE",
    "EQ_LON_SLICE",
    "FEATURE_DIM",
    "HorizonNet",
    "INPUT_MONTHS",
    "LEADS",
    "LEAD_EMBED_DIM",
    "LocalPacificEncoder",
    "NUM_LEADS",
    "PHASE_DIM",
    "STATE_DIM",
    "SharedHorizonDecoder",
    "StateEncoder",
    "append_monthly_diff",
    "calendar_phase_features",
    "count_parameters",
]
