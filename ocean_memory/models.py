"""Direct Niño3.4 forecasts with a shared encoder and two physical factors.

D1/D3 add fixed spatial contrasts and D2/D3 add explicit state-dependent
thermal responses. All temperatures and forecast components use degrees C.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ocean.models import GRID_LAT, GRID_LON, GeoConv2d, NUM_LEADS

VALID_MODELS = ("D0", "D1", "D2", "D3")
TRANSFER_MODES = ("full", "head")
COMPONENTS = ("network", "linear_state", "spatial", "interaction")
REGION_LAT, REGION_LON = 6, 18
WIDTH = 64
HEADS = 4
CONDITION_DIM = 32
DROPOUT = 0.1

STATE_NAMES = ("S0", "H", "west_minus_east")
SPATIAL_NAMES = (
    "sst_west_minus_central",
    "sst_east_minus_central",
    "t300_central_minus_H",
    "sst_north_minus_S0",
    "sst_south_minus_S0",
    "t300_north_minus_H",
    "t300_south_minus_H",
)


def _history_names(names: tuple[str, ...]) -> tuple[str, ...]:
    return names + tuple(n + "_trend" for n in names) + tuple(n + "_curvature" for n in names)


LINEAR_FEATURES = _history_names(STATE_NAMES)
SPATIAL_FEATURES = _history_names(SPATIAL_NAMES)
INTERACTION_FEATURES = (
    "H_by_S0",
    "S0_by_H",
    "west_minus_east_by_S0",
    "H_trend_by_S0",
    "west_minus_east_trend_by_S0",
)


def _clean_fields(x: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor) or x.ndim != 5 or x.shape[1:] != (3, 2, GRID_LAT, GRID_LON):
        raise ValueError("x must have shape [B,3,2,24,72]")
    if x.shape[0] < 1 or x.dtype != torch.float32:
        raise ValueError("x must be a nonempty float32 batch")
    if not isinstance(wet, torch.Tensor) or wet.shape != (x.shape[0], 2, GRID_LAT, GRID_LON):
        raise ValueError("wet must have shape [B,2,24,72]")
    if wet.dtype != torch.bool or wet.device != x.device:
        raise ValueError("wet must be a bool tensor on the input device")
    clean = torch.where(wet[:, None], x, 0.0)
    if not torch.isfinite(clean).all():
        raise ValueError("Wet temperature values must be finite")
    return clean


def _validate_month(month: torch.Tensor, x: torch.Tensor) -> None:
    if not isinstance(month, torch.Tensor) or month.shape != (x.shape[0],):
        raise ValueError("month must have shape [B]")
    if month.dtype != torch.int64 or month.device != x.device:
        raise ValueError("month must be an int64 tensor on the input device")
    if torch.any((month < 0) | (month >= 12)):
        raise ValueError("month must be the zero-based index of the last input month (0..11)")


def _grid() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.meshgrid(
        torch.arange(-55.0, 65.0, 5.0, dtype=torch.float32),
        torch.arange(0.0, 360.0, 5.0, dtype=torch.float32), indexing="ij",
    )


def _harmonics() -> torch.Tensor:
    phase = torch.arange(12, dtype=torch.float32) * (2.0 * math.pi / 12.0)
    return torch.stack((phase.sin(), phase.cos(), (2 * phase).sin(), (2 * phase).cos()), dim=-1)


def _history_features(histories: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Current value, two-month slope and the middle-frame curvature (three frames)."""
    features = {n: v[:, 2] for n, v in histories.items()}
    features.update({n + "_trend": (v[:, 2] - v[:, 0]) / 2.0 for n, v in histories.items()})
    features.update({n + "_curvature": v[:, 2] - 2.0 * v[:, 1] + v[:, 0] for n, v in histories.items()})
    return features


def _interactions(features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # The 1 degree C gate scales are fixed; signed output coefficients are learned.
    surface_gate = torch.tanh(features["S0"])
    heat_gate = torch.tanh(features["H"])
    return {
        "H_by_S0": features["H"] * surface_gate,
        "S0_by_H": features["S0"] * heat_gate,
        "west_minus_east_by_S0": features["west_minus_east"] * surface_gate,
        "H_trend_by_S0": features["H_trend"] * surface_gate,
        "west_minus_east_trend_by_S0": features["west_minus_east_trend"] * surface_gate,
    }


class PhysicalState(nn.Module):
    """Area-weighted raw temperatures and contrasts, with variable-specific wet masks."""

    def __init__(self) -> None:
        super().__init__()
        lat, lon = _grid()
        area = torch.deg2rad(lat).cos()

        def box(south: float, north: float, west: float, east: float) -> torch.Tensor:
            return area * ((lat >= south) & (lat <= north) & (lon >= west) & (lon <= east))

        # Exact bounds and grid-center convention of ocean.perturb for S0 and H.
        s0 = box(-5, 5, 190, 240)
        h = box(-5, 5, 120, 280)
        h_west = h * (lon < 200)
        h_east = h * (lon >= 200)
        eq_west = box(-5, 5, 120, 175)
        eq_central = box(-5, 5, 180, 225)
        eq_east = box(-5, 5, 230, 280)
        north = box(10, 20, 120, 280)
        south = box(-20, -10, 120, 280)
        self.register_buffer("base_sst_area", s0[None])
        self.register_buffer("base_heat_area", torch.stack((h, h_west, h_east)))
        self.register_buffer("spatial_sst_area", torch.stack((eq_west, eq_central, eq_east, north, south)))
        self.register_buffer("spatial_heat_area", torch.stack((eq_central, north, south)))

    @staticmethod
    def _means(x: torch.Tensor, wet: torch.Tensor, area: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize each box over available wet cells and return [B,3,R] and [B,R]."""
        weights = (wet[:, None] * area).flatten(2)
        totals = weights.sum(dim=-1)
        weights = weights / totals.clamp_min(1e-6).unsqueeze(-1)
        means = torch.bmm(x.flatten(2), weights.transpose(1, 2))
        return means, totals > 0

    @staticmethod
    def _difference(
        left: torch.Tensor, right: torch.Tensor, left_valid: torch.Tensor, right_valid: torch.Tensor
    ) -> torch.Tensor:
        # A contrast is defined only where both regions have observations.
        return (left - right) * (left_valid & right_valid)[:, None]

    def forward(self, x: torch.Tensor, wet: torch.Tensor, include_spatial: bool) -> dict[str, torch.Tensor]:
        sst, sst_valid = self._means(x[:, :, 0], wet[:, 0], self.base_sst_area)
        heat, heat_valid = self._means(x[:, :, 1], wet[:, 1], self.base_heat_area)
        s0, h = sst[:, :, 0], heat[:, :, 0]
        tilt = self._difference(heat[:, :, 1], heat[:, :, 2], heat_valid[:, 1], heat_valid[:, 2])
        states = _history_features({"S0": s0, "H": h, "west_minus_east": tilt})
        if not include_spatial:
            return states

        s, sv = self._means(x[:, :, 0], wet[:, 0], self.spatial_sst_area)
        t, tv = self._means(x[:, :, 1], wet[:, 1], self.spatial_heat_area)
        difference = self._difference
        spatial = {
            "sst_west_minus_central": difference(s[:, :, 0], s[:, :, 1], sv[:, 0], sv[:, 1]),
            "sst_east_minus_central": difference(s[:, :, 2], s[:, :, 1], sv[:, 2], sv[:, 1]),
            "t300_central_minus_H": difference(t[:, :, 0], h, tv[:, 0], heat_valid[:, 0]),
            "sst_north_minus_S0": difference(s[:, :, 3], s0, sv[:, 3], sst_valid[:, 0]),
            "sst_south_minus_S0": difference(s[:, :, 4], s0, sv[:, 4], sst_valid[:, 0]),
            "t300_north_minus_H": difference(t[:, :, 1], h, tv[:, 1], heat_valid[:, 0]),
            "t300_south_minus_H": difference(t[:, :, 2], h, tv[:, 2], heat_valid[:, 0]),
        }
        states.update(_history_features(spatial))
        return states


def _split_heads(x: torch.Tensor) -> torch.Tensor:
    b, n, width = x.shape
    return x.reshape(b, n, HEADS, width // HEADS).transpose(1, 2)


def _join_heads(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], WIDTH)


def _area_attention_bias(area: torch.Tensor) -> torch.Tensor:
    """Only wet regions are keys; their effective area enters the attention mass."""
    valid = area > 0
    bias = area.clamp_min(1e-6).log().masked_fill(~valid, float("-inf"))
    # An all-dry example has no keys. The zero bias keeps the kernel finite;
    # callers explicitly gate out its resulting context.
    bias = torch.where(valid.any(dim=-1, keepdim=True), bias, 0.0)
    return bias[:, None, None, :]


class RegionExchange(nn.Module):
    """One residual attention block on the 108 coarse regions, not the fine grid."""

    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.attention_out = nn.Linear(WIDTH, WIDTH)
        self.ff_norm = nn.LayerNorm(WIDTH)
        self.ff1 = nn.Linear(WIDTH, 2 * WIDTH)
        self.ff2 = nn.Linear(2 * WIDTH, WIDTH)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, tokens: torch.Tensor, area: torch.Tensor) -> torch.Tensor:
        valid = (area > 0)[:, :, None]
        q, k, v = self.qkv(self.attention_norm(tokens)).chunk(3, dim=-1)
        exchanged = F.scaled_dot_product_attention(
            _split_heads(q), _split_heads(k), _split_heads(v), attn_mask=_area_attention_bias(area),
            dropout_p=DROPOUT if self.training else 0.0,
        )
        tokens = (tokens + self.dropout(self.attention_out(_join_heads(exchanged)))) * valid
        ff = self.ff2(self.dropout(F.silu(self.ff1(self.ff_norm(tokens)))))
        return (tokens + self.dropout(ff)) * valid


class LocalMemoryEncoder(nn.Module):
    """Local monthly CNN, three-frame fusion at 2x2 patches, then 4x4 regions."""

    def __init__(self) -> None:
        super().__init__()
        # Each monthly encoder sees both raw fields, both backward differences,
        # and the two distinct wet masks. Longitude wraps in GeoConv2d.
        self.conv1 = GeoConv2d(6, 12, 3)
        self.conv2 = GeoConv2d(12, 12, 3)
        self.conv3 = GeoConv2d(12, 12, 3)
        self.patch_projection = nn.Conv2d(48, 16, 1)
        # Per frame: raw/difference values (16), projected CNN (16), season (4).
        # Static mask positions (8) are retained once per patch.
        self.temporal_in = nn.Linear(3 * 36 + 8, WIDTH)
        self.temporal_out = nn.Linear(WIDTH, WIDTH)
        self.position_projection = nn.Linear(5, WIDTH, bias=False)
        self.position_embedding = nn.Parameter(torch.empty(1, REGION_LAT * REGION_LON, WIDTH))
        nn.init.normal_(self.position_embedding, std=0.02)
        self.exchange = RegionExchange()

        lat, lon = _grid()
        self.register_buffer("cell_area", torch.deg2rad(lat).cos())
        region_lat = lat.reshape(REGION_LAT, 4, REGION_LON, 4).mean(dim=(1, 3))
        region_lon = lon.reshape(REGION_LAT, 4, REGION_LON, 4).mean(dim=(1, 3))
        lat_rad, lon_rad = torch.deg2rad(region_lat), torch.deg2rad(region_lon)
        coords = torch.stack((region_lat / 60.0, lat_rad.sin(), lat_rad.cos(), lon_rad.sin(), lon_rad.cos()), dim=-1)
        self.register_buffer("region_coords", coords.reshape(1, REGION_LAT * REGION_LON, 5))
        self.register_buffer("history_phase", _harmonics())
        self.register_buffer("history_offsets", torch.arange(-2, 1, dtype=torch.long))

    def forward(self, x: torch.Tensor, month: torch.Tensor, wet: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        dx = torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]), dim=1)
        raw = torch.cat((x, dx), dim=2).reshape(3 * b, 4, GRID_LAT, GRID_LON)
        wet_frames = wet[:, None].expand(-1, 3, -1, -1, -1).reshape(3 * b, 2, GRID_LAT, GRID_LON)
        valid = wet_frames.any(dim=1, keepdim=True)
        first = F.silu(self.conv1(torch.cat((raw, wet_frames.to(x.dtype)), dim=1))) * valid
        second = F.silu(self.conv2(first)) * valid
        local = (first + F.silu(self.conv3(second))) * valid

        # Preserve the four ordered fine cells per variable in every patch and
        # in every input month, alongside separately projected CNN features.
        raw_patch = F.pixel_unshuffle(raw, 2)
        cnn_patch = self.patch_projection(F.pixel_unshuffle(local, 2))
        patches = torch.cat((raw_patch, cnn_patch), dim=1).reshape(b, 3, 32, GRID_LAT // 2, GRID_LON // 2)
        months = (month[:, None] + self.history_offsets) % 12
        phase = self.history_phase[months, :, None, None].expand(-1, -1, -1, GRID_LAT // 2, GRID_LON // 2)
        patches = torch.cat((patches, phase), dim=2).flatten(1, 2)
        mask_patch = F.pixel_unshuffle(wet.to(x.dtype), 2)
        patch_input = torch.cat((patches, mask_patch), dim=1).permute(0, 2, 3, 1)

        patch_area = 4.0 * F.avg_pool2d((wet.any(dim=1) * self.cell_area)[:, None], 2)
        first_time = F.silu(self.temporal_in(patch_input))
        temporal = first_time + F.silu(self.temporal_out(first_time))
        weighted = temporal.permute(0, 3, 1, 2) * patch_area
        region_area = 4.0 * F.avg_pool2d(patch_area, 2)
        region = (4.0 * F.avg_pool2d(weighted, 2)) / region_area.clamp_min(1e-6)
        area = region_area.flatten(1)
        region = region.flatten(2).transpose(1, 2)
        position = self.position_projection(self.region_coords) + self.position_embedding
        region = (region + position) * (area > 0)[:, :, None]
        return self.exchange(region, area), area


class ForecastCalendar(nn.Module):
    """A shared, low-rank interaction of lead, target-center season and seasonal path."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("phase", _harmonics())
        self.register_buffer("leads", torch.arange(2, 24, dtype=torch.long))
        self.register_buffer("future_offsets", torch.arange(1, 24, dtype=torch.long))
        self.lead_embedding = nn.Embedding(NUM_LEADS, 16)
        nn.init.normal_(self.lead_embedding.weight, std=0.1)
        self.season_projection = nn.Linear(12, 16)
        self.combine = nn.Sequential(nn.Linear(49, WIDTH), nn.SiLU(), nn.Linear(WIDTH, CONDITION_DIM))

    def target_months(self, month: torch.Tensor) -> torch.Tensor:
        """Calendar month of the center of the target three-month mean."""
        return (month[:, None] + self.leads) % 12

    def calendar_terms(self, month: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        origin = self.phase[month, None].expand(-1, NUM_LEADS, -1)
        target = self.phase[self.target_months(month)]
        future = self.phase[(month[:, None] + self.future_offsets) % 12]
        # Sum the known calendar phases from the first forecast month through
        # the target center. Divide by an annual cycle to keep a fixed scale.
        accumulated = future.cumsum(dim=1)[:, self.leads - 1] / 12.0
        return origin, target, accumulated

    def forward(self, month: torch.Tensor) -> torch.Tensor:
        season = self.season_projection(torch.cat(self.calendar_terms(month), dim=-1))
        lead = self.lead_embedding.weight[None].expand(month.shape[0], -1, -1)
        scaled_lead = (self.leads / 23.0)[None, :, None].expand(month.shape[0], -1, -1)
        return self.combine(torch.cat((lead, season, lead * season, scaled_lead), dim=-1))


class ForecastReadout(nn.Module):
    """Read all 22 target leads directly from the same regional memory."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(CONDITION_DIM, WIDTH)
        self.key_value = nn.Linear(WIDTH, 2 * WIDTH)
        self.context_out = nn.Linear(WIDTH, WIDTH)
        self.context_gain = nn.Linear(CONDITION_DIM, WIDTH)
        self.output = nn.Linear(WIDTH, 1)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, condition: torch.Tensor, tokens: torch.Tensor, area: torch.Tensor) -> torch.Tensor:
        q = self.query(condition)
        k, v = self.key_value(tokens).chunk(2, dim=-1)
        read = F.scaled_dot_product_attention(
            _split_heads(q), _split_heads(k), _split_heads(v), attn_mask=_area_attention_bias(area),
            dropout_p=DROPOUT if self.training else 0.0,
        )
        context = self.dropout(self.context_out(_join_heads(read)))
        context = context * (area > 0).any(dim=-1)[:, None, None]
        # Calendar changes the value gain even for spatially uniform memory.
        # A bounded modulation retains signed context and its amplitude (no final LN).
        gain = 1.0 + torch.tanh(self.context_gain(condition))
        return self.output(q + gain * context).squeeze(-1)


class MemoryForecast(nn.Module):
    """The four matched factor variants share every non-optional initialization."""

    def __init__(self, name: str) -> None:
        super().__init__()
        if name not in VALID_MODELS:
            raise ValueError(f"Unknown model {name!r}")
        self.model_name = name
        self.months = 3
        self.use_spatial = name in ("D1", "D3")
        self.use_interaction = name in ("D2", "D3")
        self.encoder = LocalMemoryEncoder()
        self.calendar = ForecastCalendar()
        self.readout = ForecastReadout()
        self.physics = PhysicalState()
        self.linear_head = nn.Linear(CONDITION_DIM, len(LINEAR_FEATURES))

        # Initialize both candidates in the same order for each factor variant.
        # Disabled heads are never registered, trained or evaluated.
        spatial_head = nn.Linear(CONDITION_DIM, len(SPATIAL_FEATURES))
        interaction_head = nn.Linear(CONDITION_DIM, len(INTERACTION_FEATURES))
        self.spatial_head = spatial_head if self.use_spatial else None
        self.interaction_head = interaction_head if self.use_interaction else None

    def physical_features(self, x: torch.Tensor, wet: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return named [B] raw proxies, spatial contrasts and interactions for diagnostics."""
        clean = _clean_fields(x, wet)
        features = self.physics(clean, wet, include_spatial=True)
        features.update(_interactions(features))
        return features

    @staticmethod
    def _physical_readout(
        condition: torch.Tensor, head: nn.Linear, features: dict[str, torch.Tensor], names: tuple[str, ...]
    ) -> torch.Tensor:
        state = torch.stack([features[name] for name in names], dim=1)
        return (head(condition) * state[:, None]).sum(dim=-1)

    def forecast_components(
        self, x: torch.Tensor, month: torch.Tensor, wet: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Four additive [B,22] components; evaluate with model.eval() for diagnostics."""
        clean = _clean_fields(x, wet)
        _validate_month(month, x)
        tokens, area = self.encoder(clean, month, wet)
        condition = self.calendar(month)
        network = self.readout(condition, tokens, area)
        physical = self.physics(clean, wet, include_spatial=self.use_spatial)
        linear_state = self._physical_readout(condition, self.linear_head, physical, LINEAR_FEATURES)
        spatial = torch.zeros_like(network)
        interaction = torch.zeros_like(network)
        if self.spatial_head is not None:
            spatial = self._physical_readout(condition, self.spatial_head, physical, SPATIAL_FEATURES)
        if self.interaction_head is not None:
            interaction = self._physical_readout(condition, self.interaction_head, _interactions(physical), INTERACTION_FEATURES)
        return dict(network=network, linear_state=linear_state, spatial=spatial, interaction=interaction)

    def forward(self, x: torch.Tensor, month: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
        terms = self.forecast_components(x, month, wet)
        return terms["network"] + terms["linear_state"] + terms["spatial"] + terms["interaction"]


def build(name: str, months: int = 3) -> MemoryForecast:
    """Build an ocean-memory factor model for the original three-frame history."""
    if not isinstance(name, str) or name not in VALID_MODELS:
        raise ValueError(f"Unknown model {name!r}; expected one of {VALID_MODELS}")
    if type(months) is not int or months != 3:
        raise ValueError("D models require exactly three input months")
    return MemoryForecast(name)


def set_transfer(model: nn.Module, mode: str) -> None:
    """Freeze the encoder for head transfer, preserving mode and dropout semantics."""
    if not isinstance(model, MemoryForecast):
        raise TypeError("set_transfer requires a D model")
    if mode not in TRANSFER_MODES:
        raise ValueError(f"Unknown transfer mode {mode!r}; expected one of {TRANSFER_MODES}")
    model.requires_grad_(True)
    if mode == "head":
        model.encoder.requires_grad_(False)
        # Clear stale gradients if a caller switches mode after a full update.
        for param in model.encoder.parameters():
            param.grad = None
