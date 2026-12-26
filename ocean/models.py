"""Ocean-only Niño3.4 forecast model architectures (A, B, C, S, Hu)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID_LAT = 24
GRID_LON = 72
PATCH_LAT = GRID_LAT // 2
PATCH_LON = GRID_LON // 2
NUM_LEADS = 22
LEAD_START = 2
NUM_REGIONS = 8
D_MODEL = 80
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1
VALID_MODELS = ("A", "B", "C", "S", "Hu")


def _validate_months(months: int) -> None:
    if not isinstance(months, int) or isinstance(months, bool) or months < 1:
        raise ValueError(f"months must be a positive integer, got {months!r}")


def _validate_and_prepare(
    x: torch.Tensor,
    month: torch.Tensor,
    wet: torch.Tensor,
    expected_months: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate inputs and construct masked float inputs and boolean/float masks."""
    if not isinstance(x, torch.Tensor) or x.ndim != 5:
        raise ValueError(
            f"x must be a 5D tensor [b, {expected_months}, 2, {GRID_LAT}, {GRID_LON}], "
            f"got {type(x).__name__} with shape {getattr(x, 'shape', None)}"
        )
    if not x.is_floating_point():
        raise ValueError(f"x must be a floating-point tensor, got dtype {x.dtype}")
    b, t, c, h, w = x.shape
    if (t, c, h, w) != (expected_months, 2, GRID_LAT, GRID_LON):
        raise ValueError(
            f"x shape must be [b, {expected_months}, 2, {GRID_LAT}, {GRID_LON}], "
            f"got {tuple(x.shape)}"
        )
    if b < 1:
        raise ValueError(f"batch size must be >= 1, got {b}")

    if not isinstance(month, torch.Tensor) or month.ndim != 1 or month.shape[0] != b:
        raise ValueError(
            f"month must be a 1D integer tensor [{b}], "
            f"got {type(month).__name__} with shape {getattr(month, 'shape', None)}"
        )
    if month.is_floating_point() or month.is_complex() or month.dtype == torch.bool:
        raise ValueError(f"month must be an integer tensor, got dtype {month.dtype}")

    if not isinstance(wet, torch.Tensor) or wet.ndim != 4 or wet.shape != (b, 2, GRID_LAT, GRID_LON):
        raise ValueError(
            f"wet must be a 4D tensor [{b}, 2, {GRID_LAT}, {GRID_LON}], "
            f"got {type(wet).__name__} with shape {getattr(wet, 'shape', None)}"
        )
    if wet.is_complex():
        raise ValueError(f"wet must not be a complex tensor, got dtype {wet.dtype}")

    x_f = x.to(dtype=torch.float32)
    month_idx = torch.remainder(month.to(device=x_f.device, dtype=torch.long), 12)
    wet_bool = wet.to(device=x_f.device, dtype=torch.bool)
    x_clean = torch.where(wet_bool[:, None, :, :, :], x_f, x_f.new_zeros(()))
    wet_any = wet_bool[:, 0] | wet_bool[:, 1]
    wet_any_f = wet_any.to(dtype=x_f.dtype)
    return x_clean, month_idx, wet_bool, wet_any, wet_any_f


class GeoConv2d(nn.Module):
    """2D convolution with circular longitude padding and zero latitude padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kh, kw = kernel_size, kernel_size
        else:
            kh, kw = kernel_size
        self.pad_h = kh // 2
        self.pad_w = kw // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kh, kw),
            stride=stride,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_w > 0:
            x = F.pad(x, (self.pad_w, self.pad_w, 0, 0), mode="circular")
        if self.pad_h > 0:
            x = F.pad(x, (0, 0, self.pad_h, self.pad_h), mode="constant", value=0.0)
        return self.conv(x)


class LocalBranch1(nn.Module):
    """Shared Branch 1: two-layer 3x3 same-resolution local GeoConv2d."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = GeoConv2d(2, 8, kernel_size=3)
        self.conv2 = GeoConv2d(8, 8, kernel_size=3)

    def forward(self, x: torch.Tensor, wet_any_f: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.conv1(x)) * wet_any_f
        h = F.silu(self.conv2(h)) * wet_any_f
        return h


class SpectralConv2dLayer(nn.Module):
    """Real 2D FNO layer with latitude zero-padding, low-mode spectral mixing, and 1x1 bypass."""

    def __init__(
        self,
        channels: int = 8,
        modes_lat: int = 6,
        modes_lon: int = 8,
        lat_pad: int = 4,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.modes_lat = modes_lat
        self.modes_lon = modes_lon
        self.lat_pad = lat_pad

        scale = 1.0 / (channels * math.sqrt(2.0))
        self.w_pos = nn.Parameter(
            torch.empty(channels, channels, modes_lat, modes_lon, 2).normal_(0.0, scale)
        )
        self.w_neg = nn.Parameter(
            torch.empty(channels, channels, modes_lat, modes_lon, 2).normal_(0.0, scale)
        )
        self.bypass = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, wet_any_f: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        h_pad_len = h + 2 * self.lat_pad
        w_rfft = w // 2 + 1

        x_pad = F.pad(x, (0, 0, self.lat_pad, self.lat_pad), mode="constant", value=0.0)
        x_ft = torch.fft.rfft2(x_pad, dim=(-2, -1), norm="ortho")

        w_pos = torch.view_as_complex(self.w_pos.contiguous())
        w_neg = torch.view_as_complex(self.w_neg.contiguous())

        out_pos = torch.einsum("nihw,iohw->nohw", x_ft[:, :, : self.modes_lat, : self.modes_lon], w_pos)
        out_neg = torch.einsum("nihw,iohw->nohw", x_ft[:, :, -self.modes_lat :, : self.modes_lon], w_neg)

        mid_h = h_pad_len - 2 * self.modes_lat
        low_lon = torch.cat(
            [out_pos, x_ft.new_zeros((n, c, mid_h, self.modes_lon)), out_neg],
            dim=-2,
        )
        out_ft = torch.cat(
            [low_lon, x_ft.new_zeros((n, c, h_pad_len, w_rfft - self.modes_lon))],
            dim=-1,
        )
        spec = torch.fft.irfft2(out_ft, s=(h_pad_len, w), dim=(-2, -1), norm="ortho")
        if self.lat_pad > 0:
            spec = spec[:, :, self.lat_pad : -self.lat_pad, :]

        bypass = self.bypass(x)
        return (x + F.silu(spec + bypass)) * wet_any_f


class Branch2FNO(nn.Module):
    """Branch 2A: per-frame real 2D Fourier Neural Operator."""

    def __init__(self) -> None:
        super().__init__()
        self.lift = nn.Conv2d(2, 8, kernel_size=1)
        self.layers = nn.ModuleList(
            [
                SpectralConv2dLayer(channels=8, modes_lat=6, modes_lon=8, lat_pad=4),
                SpectralConv2dLayer(channels=8, modes_lat=6, modes_lon=8, lat_pad=4),
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        wet_any: torch.Tensor,
        wet_any_f: torch.Tensor,
    ) -> torch.Tensor:
        del wet_any
        h = self.lift(x) * wet_any_f
        for layer in self.layers:
            h = layer(h, wet_any_f)
        return h


class RegionTokenSelfAttention(nn.Module):
    """Lightweight single-layer PreLN self-attention + FFN over 8 region tokens."""

    def __init__(
        self,
        dim: int = 32,
        num_heads: int = 4,
        ff_dim: int = 128,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

        self.ff_norm = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, ff_dim)
        self.ff_drop1 = nn.Dropout(dropout)
        self.ff2 = nn.Linear(ff_dim, dim)
        self.ff_drop2 = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, has_valid_f: torch.Tensor) -> torch.Tensor:
        n, g, d = tokens.shape
        h = self.attn_norm(tokens)
        qkv = self.qkv(h).reshape(n, g, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        attn = attn.transpose(1, 2).reshape(n, g, d)
        tokens = (tokens + self.attn_drop(self.out_proj(attn))) * has_valid_f

        h_ff = self.ff2(self.ff_drop1(F.silu(self.ff1(self.ff_norm(tokens)))))
        tokens = (tokens + self.ff_drop2(h_ff)) * has_valid_f
        return tokens


class Branch2Region(nn.Module):
    """Branch 2B (adaptive) and Branch 2S (position-only static) soft region attention."""

    def __init__(self, static: bool = False) -> None:
        super().__init__()
        self.static = static

        lat_deg = torch.arange(-55.0, 65.0, 5.0, dtype=torch.float32)
        lon_deg = torch.arange(0.0, 360.0, 5.0, dtype=torch.float32)
        lat_rad = torch.deg2rad(lat_deg)
        lon_rad = torch.deg2rad(lon_deg)

        cos_lat = torch.cos(lat_rad).view(1, 1, GRID_LAT, 1).expand(1, 1, GRID_LAT, GRID_LON).clone()
        log_cos_lat = torch.log(cos_lat)

        lat_norm = (lat_deg / 60.0).view(1, 1, GRID_LAT, 1).expand(1, 1, GRID_LAT, GRID_LON)
        sin_lon = torch.sin(lon_rad).view(1, 1, 1, GRID_LON).expand(1, 1, GRID_LAT, GRID_LON)
        cos_lon = torch.cos(lon_rad).view(1, 1, 1, GRID_LON).expand(1, 1, GRID_LAT, GRID_LON)
        coords = torch.cat([lat_norm, sin_lon, cos_lon], dim=1).contiguous()

        self.register_buffer("cos_lat", cos_lat)
        self.register_buffer("log_cos_lat", log_cos_lat)
        self.register_buffer("coords", coords)

        # Shared modules instantiated in identical order for B and S
        self.local_conv1 = GeoConv2d(2, 32, kernel_size=3)
        self.local_conv2 = GeoConv2d(32, 32, kernel_size=3)
        self.token_attn = RegionTokenSelfAttention(dim=32, num_heads=4, ff_dim=128, dropout=DROPOUT)
        self.proj_local = nn.Conv2d(32, 8, kernel_size=1)
        self.proj_write = nn.Conv2d(32, 8, kernel_size=1)

        # Variant-specific assignment logit head instantiated last
        logit_in = 3 if static else 35
        self.logit_conv1 = nn.Conv2d(logit_in, 32, kernel_size=1)
        self.logit_conv2 = nn.Conv2d(32, NUM_REGIONS, kernel_size=1)

    def _encode_local(self, x: torch.Tensor, wet_any_f: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.local_conv1(x)) * wet_any_f
        h = F.silu(self.local_conv2(h)) * wet_any_f
        return h

    def _compute_weights(
        self,
        local_feat: torch.Tensor | None,
        wet_any: torch.Tensor,
        wet_any_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = wet_any.shape[0]
        if self.static:
            logits = self.logit_conv2(F.silu(self.logit_conv1(self.coords))).expand(n, -1, -1, -1)
        else:
            assert local_feat is not None
            coords_exp = self.coords.expand(n, -1, -1, -1)
            logits = self.logit_conv2(F.silu(self.logit_conv1(torch.cat([local_feat, coords_exp], dim=1))))

        log_p = F.log_softmax(logits, dim=1)
        write = log_p.exp() * wet_any_f

        log_gather = (log_p + self.log_cos_lat).reshape(n, NUM_REGIONS, GRID_LAT * GRID_LON)
        wet_flat = wet_any.reshape(n, 1, GRID_LAT * GRID_LON)
        has_valid = wet_flat.any(dim=-1, keepdim=True)
        safe_wet = wet_flat | (~has_valid)

        gather = (
            F.softmax(log_gather.masked_fill(~safe_wet, float("-inf")), dim=-1)
            .reshape(n, NUM_REGIONS, GRID_LAT, GRID_LON)
            * wet_any_f
        )
        return gather, write, has_valid

    def compute_region_weights(
        self,
        x: torch.Tensor,
        wet_any: torch.Tensor,
        wet_any_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local_feat = None if self.static else self._encode_local(x, wet_any_f)
        gather, write, _ = self._compute_weights(local_feat, wet_any, wet_any_f)
        return gather, write

    def forward(
        self,
        x: torch.Tensor,
        wet_any: torch.Tensor,
        wet_any_f: torch.Tensor,
    ) -> torch.Tensor:
        local_feat = self._encode_local(x, wet_any_f)
        gather, write, has_valid = self._compute_weights(local_feat, wet_any, wet_any_f)

        tokens = torch.einsum("nghw,nchw->ngc", gather, local_feat)
        tokens = self.token_attn(tokens, has_valid.to(dtype=x.dtype))
        written = torch.einsum("nghw,ngc->nchw", write, tokens)
        return (self.proj_local(local_feat) + self.proj_write(written)) * wet_any_f


class Branch2LocalCNN(nn.Module):
    """Branch 2C: capacity-matched purely local GeoConv2d stack."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = GeoConv2d(2, 36, kernel_size=3)
        self.conv2 = GeoConv2d(36, 36, kernel_size=3)
        self.conv3 = GeoConv2d(36, 36, kernel_size=3)
        self.conv4 = nn.Conv2d(36, 8, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        wet_any: torch.Tensor,
        wet_any_f: torch.Tensor,
    ) -> torch.Tensor:
        del wet_any
        h = F.silu(self.conv1(x)) * wet_any_f
        h = F.silu(self.conv2(h)) * wet_any_f
        h = F.silu(self.conv3(h)) * wet_any_f
        h = F.silu(self.conv4(h)) * wet_any_f
        return h


class AxialAttentionSublayer(nn.Module):
    """PreLN multi-head self-attention along a single sequence axis."""

    def __init__(self, d_model: int = D_MODEL, num_heads: int = NUM_HEADS, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        n, seq_len, d = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(n, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(n, seq_len, d)
        return self.out_drop(self.out_proj(out))


class AxialTransformerBlock(nn.Module):
    """PreLN residual axial Transformer block in Time -> Longitude -> Latitude -> FF order."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        num_heads: int = NUM_HEADS,
        ff_dim: int = FF_DIM,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.time_attn = AxialAttentionSublayer(d_model, num_heads, dropout)
        self.lon_attn = AxialAttentionSublayer(d_model, num_heads, dropout)
        self.lat_attn = AxialAttentionSublayer(d_model, num_heads, dropout)

        self.ff_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ff_dim)
        self.ff_drop1 = nn.Dropout(dropout)
        self.ff2 = nn.Linear(ff_dim, d_model)
        self.ff_drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_valid_f: torch.Tensor,
    ) -> torch.Tensor:
        b, t, hp, wp, d = x.shape

        # 1. Time axis: [b * hp * wp, t, d]
        x_t = x.permute(0, 2, 3, 1, 4).reshape(b * hp * wp, t, d)
        out_t = self.time_attn(x_t).reshape(b, hp, wp, t, d).permute(0, 3, 1, 2, 4)
        x = (x + out_t) * tok_valid_f

        # 2. Longitude axis: [b * t * hp, wp, d]
        x_w = x.reshape(b * t * hp, wp, d)
        mask_w = tok_valid[:, None, :, :].expand(b, t, hp, wp).reshape(b * t * hp, wp)
        safe_w = (mask_w | (~mask_w.any(dim=-1, keepdim=True)))[:, None, None, :]
        out_w = self.lon_attn(x_w, attn_mask=safe_w).reshape(b, t, hp, wp, d)
        x = (x + out_w) * tok_valid_f

        # 3. Latitude axis: [b * t * wp, hp, d]
        x_h = x.permute(0, 1, 3, 2, 4).reshape(b * t * wp, hp, d)
        mask_h = tok_valid[:, None, :, :].expand(b, t, hp, wp).permute(0, 1, 3, 2).reshape(b * t * wp, hp)
        safe_h = (mask_h | (~mask_h.any(dim=-1, keepdim=True)))[:, None, None, :]
        out_h = self.lat_attn(x_h, attn_mask=safe_h).reshape(b, t, wp, hp, d).permute(0, 1, 3, 2, 4)
        x = (x + out_h) * tok_valid_f

        # 4. Feed-forward sublayer
        h_ff = self.ff2(self.ff_drop1(F.silu(self.ff1(self.ff_norm(x)))))
        x = (x + self.ff_drop2(h_ff)) * tok_valid_f
        return x


class LeadCrossAttention(nn.Module):
    """PreLN 4-head cross-attention from 22 lead/target-month queries to 432*T spacetime tokens."""

    def __init__(self, d_model: int = D_MODEL, num_heads: int = NUM_HEADS, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        kv_valid: torch.Tensor,
    ) -> torch.Tensor:
        b, nq, d = queries.shape
        nk = memory.shape[1]

        has_valid = kv_valid.any(dim=-1, keepdim=True)
        safe_kv = (kv_valid | (~has_valid))[:, None, None, :]

        q = self.q_proj(self.q_norm(queries)).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm(memory)).reshape(b, nk, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_kv, dropout_p=drop_p)
        attn = attn.transpose(1, 2).reshape(b, nq, d)
        attn = self.out_drop(self.out_proj(attn)) * has_valid[:, :, None].to(dtype=queries.dtype)
        return queries + attn


class OceanForecastNet(nn.Module):
    """Shared dual-branch + axial-Transformer backbone for models A, B, C, and S."""

    def __init__(self, variant: str, months: int = 3) -> None:
        super().__init__()
        _validate_months(months)
        self.model_name = variant
        self.months = months

        # Instantiate ALL shared modules FIRST in a fixed deterministic order
        # so A, B, C, and S share bit-for-bit identical common initial weights per seed.
        self.branch1 = LocalBranch1()
        self.fuse_conv = nn.Conv2d(16, 16, kernel_size=1)

        self.pos_embed = nn.Parameter(torch.empty(1, 1, PATCH_LAT, PATCH_LON, D_MODEL))
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        self.rel_time_embed = nn.Embedding(months, D_MODEL)
        nn.init.normal_(self.rel_time_embed.weight, mean=0.0, std=0.02)
        self.cal_month_embed = nn.Embedding(12, D_MODEL)
        nn.init.normal_(self.cal_month_embed.weight, mean=0.0, std=0.02)
        self.valid_proj = nn.Linear(8, D_MODEL)
        self.embed_drop = nn.Dropout(DROPOUT)

        self.axial_blocks = nn.ModuleList(
            [
                AxialTransformerBlock(D_MODEL, NUM_HEADS, FF_DIM, DROPOUT),
                AxialTransformerBlock(D_MODEL, NUM_HEADS, FF_DIM, DROPOUT),
            ]
        )

        self.lead_embed = nn.Embedding(NUM_LEADS, D_MODEL)
        nn.init.normal_(self.lead_embed.weight, mean=0.0, std=0.02)
        self.target_month_embed = nn.Embedding(12, D_MODEL)
        nn.init.normal_(self.target_month_embed.weight, mean=0.0, std=0.02)
        self.cross_attn = LeadCrossAttention(D_MODEL, NUM_HEADS, DROPOUT)
        self.out_norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, 1)

        self.register_buffer("leads", torch.arange(LEAD_START, LEAD_START + NUM_LEADS, dtype=torch.long))
        self.register_buffer("lead_indices", torch.arange(NUM_LEADS, dtype=torch.long))

        # Instantiate variant-specific Branch 2 LAST.
        if variant == "A":
            self.branch2: nn.Module = Branch2FNO()
        elif variant == "B":
            self.branch2 = Branch2Region(static=False)
        elif variant == "S":
            self.branch2 = Branch2Region(static=True)
        elif variant == "C":
            self.branch2 = Branch2LocalCNN()
        else:
            raise ValueError(f"Unsupported OceanForecastNet variant: {variant!r}")

    def _encode_spacetime(
        self,
        x_clean: torch.Tensor,
        month_idx: torch.Tensor,
        wet_bool: torch.Tensor,
        wet_any: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = x_clean.shape[:2]
        dtype = x_clean.dtype
        device = x_clean.device

        x_flat = x_clean.reshape(b * t, 2, GRID_LAT, GRID_LON)
        wet_any_bt = wet_any[:, None, :, :].expand(b, t, GRID_LAT, GRID_LON).reshape(b * t, 1, GRID_LAT, GRID_LON)
        wet_any_bt_f = wet_any_bt.to(dtype=dtype)

        f1 = self.branch1(x_flat, wet_any_bt_f)
        f2 = self.branch2(x_flat, wet_any_bt, wet_any_bt_f)
        cat16 = torch.cat([f1, f2], dim=1)
        z = (cat16 + F.silu(self.fuse_conv(cat16))) * wet_any_bt_f

        if t > 1:
            dx = torch.cat(
                [x_clean.new_zeros((b, 1, 2, GRID_LAT, GRID_LON)), x_clean[:, 1:] - x_clean[:, :-1]],
                dim=1,
            )
        else:
            dx = x_clean.new_zeros((b, 1, 2, GRID_LAT, GRID_LON))
        dx_flat = dx.reshape(b * t, 2, GRID_LAT, GRID_LON)

        feat20 = torch.cat([z, x_flat, dx_flat], dim=1)
        unshuffled = (
            F.pixel_unshuffle(feat20, 2)
            .reshape(b, t, D_MODEL, PATCH_LAT, PATCH_LON)
            .permute(0, 1, 3, 4, 2)
        )

        wet_patch = F.pixel_unshuffle(wet_bool.to(dtype=dtype), 2)
        tok_valid = wet_patch.sum(dim=1) > 0
        tok_valid_f = tok_valid[:, None, :, :, None].to(dtype=dtype)
        valid_emb = self.valid_proj(wet_patch.permute(0, 2, 3, 1))[:, None, :, :, :]

        t_idx = torch.arange(t, device=device, dtype=torch.long)
        rel_time = self.rel_time_embed(t_idx)[None, :, None, None, :]
        frame_months = torch.remainder(month_idx[:, None] - (t - 1) + t_idx[None, :], 12)
        cal_month = self.cal_month_embed(frame_months)[:, :, None, None, :]

        tokens = self.embed_drop(unshuffled + self.pos_embed + rel_time + cal_month + valid_emb) * tok_valid_f

        for block in self.axial_blocks:
            tokens = block(tokens, tok_valid, tok_valid_f)

        memory = tokens.reshape(b, t * PATCH_LAT * PATCH_LON, D_MODEL)
        kv_valid = tok_valid[:, None, :, :].expand(b, t, PATCH_LAT, PATCH_LON).reshape(b, t * PATCH_LAT * PATCH_LON)
        return memory, kv_valid

    def forward(
        self,
        x: torch.Tensor,
        month: torch.Tensor,
        wet: torch.Tensor,
    ) -> torch.Tensor:
        x_clean, month_idx, wet_bool, wet_any, _ = _validate_and_prepare(x, month, wet, self.months)
        memory, kv_valid = self._encode_spacetime(x_clean, month_idx, wet_bool, wet_any)

        target_month = torch.remainder(month_idx[:, None] + self.leads[None, :], 12)
        queries = self.lead_embed(self.lead_indices)[None, :, :] + self.target_month_embed(target_month)

        readout = self.cross_attn(queries, memory, kv_valid)
        out = self.head(self.out_norm(readout)).squeeze(-1)
        return out.to(dtype=torch.float32)


class RegionOceanForecastNet(OceanForecastNet):
    """OceanForecastNet subclass for B and S exposing diagnostic region_weights()."""

    def region_weights(
        self,
        x: torch.Tensor,
        month: torch.Tensor,
        wet: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_clean, _, _, wet_any, _ = _validate_and_prepare(x, month, wet, self.months)
        b, t = x_clean.shape[:2]
        x_flat = x_clean.reshape(b * t, 2, GRID_LAT, GRID_LON)
        wet_any_bt = wet_any[:, None, :, :].expand(b, t, GRID_LAT, GRID_LON).reshape(b * t, 1, GRID_LAT, GRID_LON)
        wet_any_bt_f = wet_any_bt.to(dtype=x_clean.dtype)

        assert isinstance(self.branch2, Branch2Region)
        gather, write = self.branch2.compute_region_weights(x_flat, wet_any_bt, wet_any_bt_f)
        gather = gather.reshape(b, t, NUM_REGIONS, GRID_LAT, GRID_LON).to(dtype=torch.float32)
        write = write.reshape(b, t, NUM_REGIONS, GRID_LAT, GRID_LON).to(dtype=torch.float32)
        return gather, write


class HuForecastNet(nn.Module):
    """Unified 22-lead residual CNN baseline (7 conv, 3 maxpool, 2 skip, Tanh, Dropout, no BN)."""

    def __init__(self, months: int = 3) -> None:
        super().__init__()
        _validate_months(months)
        self.model_name = "Hu"
        self.months = months

        ch = 48
        latent_dim = 120
        self.act = nn.Tanh()

        self.conv1 = GeoConv2d(2 * months, ch, kernel_size=3)
        self.origin_month_embed = nn.Embedding(12, ch)
        nn.init.normal_(self.origin_month_embed.weight, mean=0.0, std=0.02)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = GeoConv2d(ch, ch, kernel_size=3)
        self.drop1 = nn.Dropout(DROPOUT)
        self.conv3 = GeoConv2d(ch, ch, kernel_size=3)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv4 = GeoConv2d(ch, ch, kernel_size=3)
        self.drop2 = nn.Dropout(DROPOUT)
        self.conv5 = GeoConv2d(ch, ch, kernel_size=3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv6 = GeoConv2d(ch, ch, kernel_size=3)
        self.drop3 = nn.Dropout(DROPOUT)
        self.conv7 = GeoConv2d(ch, ch, kernel_size=3)
        self.drop4 = nn.Dropout(DROPOUT)

        self.fc_spatial = nn.Linear(ch * (GRID_LAT // 8) * (GRID_LON // 8), latent_dim)
        self.drop_fc = nn.Dropout(DROPOUT)

        self.lead_embed = nn.Embedding(NUM_LEADS, 2 * latent_dim)
        self.target_month_embed = nn.Embedding(12, 2 * latent_dim)
        nn.init.normal_(self.lead_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.target_month_embed.weight, mean=0.0, std=0.02)

        self.drop_lead = nn.Dropout(DROPOUT)
        self.head = nn.Linear(latent_dim, 1)

        self.register_buffer("leads", torch.arange(LEAD_START, LEAD_START + NUM_LEADS, dtype=torch.long))
        self.register_buffer("lead_indices", torch.arange(NUM_LEADS, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        month: torch.Tensor,
        wet: torch.Tensor,
    ) -> torch.Tensor:
        x_clean, month_idx, _, wet_any, wet_any_f = _validate_and_prepare(x, month, wet, self.months)
        b = x_clean.shape[0]
        x_in = x_clean.reshape(b, 2 * self.months, GRID_LAT, GRID_LON)

        h = self.act(self.conv1(x_in) + self.origin_month_embed(month_idx)[:, :, None, None])
        h_masked = torch.where(wet_any[:, None, :, :], h, h.new_full((), -2.0))
        wet_p1_f = self.pool1(wet_any_f[:, None, :, :])
        p1 = self.pool1(h_masked) * wet_p1_f
        s1 = self.conv3(self.drop1(self.act(self.conv2(p1))))
        h2 = self.act(p1 + s1)

        p2 = self.pool2(h2)
        s2 = self.conv5(self.drop2(self.act(self.conv4(p2))))
        h3 = self.act(p2 + s2)

        p3 = self.pool3(h3)
        h4 = self.drop3(self.act(self.conv6(p3)))
        h5 = self.drop4(self.act(self.conv7(h4)))

        z = self.drop_fc(self.act(self.fc_spatial(h5.flatten(1))))

        target_month = torch.remainder(month_idx[:, None] + self.leads[None, :], 12)
        cond = self.lead_embed(self.lead_indices)[None, :, :] + self.target_month_embed(target_month)
        scale, shift = cond.chunk(2, dim=-1)
        h_lead = self.drop_lead(self.act(z[:, None, :] * (1.0 + scale) + shift))

        out = self.head(h_lead).squeeze(-1)
        return out.to(dtype=torch.float32)


def build(name: str, months: int = 3) -> nn.Module:
    """Build one of the ocean-only Niño3.4 forecast models ('A', 'B', 'C', 'S', 'Hu')."""
    _validate_months(months)
    if not isinstance(name, str) or name not in VALID_MODELS:
        raise ValueError(f"Unknown model name {name!r}; expected one of {VALID_MODELS}")
    if name == "Hu":
        return HuForecastNet(months=months)
    if name in ("B", "S"):
        return RegionOceanForecastNet(variant=name, months=months)
    return OceanForecastNet(variant=name, months=months)


__all__ = [
    "GRID_LAT",
    "GRID_LON",
    "NUM_LEADS",
    "NUM_REGIONS",
    "VALID_MODELS",
    "GeoConv2d",
    "OceanForecastNet",
    "RegionOceanForecastNet",
    "HuForecastNet",
    "build",
]
