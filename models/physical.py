"""Physical process encoders and adapter for daily wind and subsurface salinity.

Wraps the ``joint`` :class:`models.multimodal.FusionAdapter` via its ``extra_tokens``
interface so existing atmospheric branches, tags, and initialization remain unchanged.

Variants (11 total):

- ``wind_month``: monthly-mean daily wind token (656 params)
- ``wind_daily``: daily 3-day-window wind token (656 params)
- ``wind_shuffled``: same architecture as ``wind_daily`` (shuffling done externally, 656)
- ``wind_shift``: same architecture as ``wind_daily`` (shifting done externally, 656)
- ``salt_surface``: surface-only salinity token with depth channel zeroed (610 params)
- ``salt_depth``: full 2-channel salinity token (610 params)
- ``salt_shift``: same architecture as ``salt_depth`` (shifting done externally, 610)
- ``both``: daily wind + full salinity tokens (746 params)
- ``both_mean``: monthly-mean wind + full salinity tokens (746 params)
- ``both_surface``: daily wind + surface-only salinity tokens (746 params)
- ``both_shift``: same architecture as ``both`` (shifting done externally, 746)

Submodules are initialized on CPU inside isolated ``fork_rng`` contexts using
deterministic SHA-256 derived seeds so shared encoders match across variants without
perturbing the global RNG state.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from models.multimodal import EMBED_DIM, FEATURE_DIM, MONTHS, FusionAdapter


PHYSICAL_VARIANTS: Tuple[str, ...] = (
    "wind_month",
    "wind_daily",
    "wind_shuffled",
    "wind_shift",
    "salt_surface",
    "salt_depth",
    "salt_shift",
    "both",
    "both_mean",
    "both_surface",
    "both_shift",
)

WIND_MAX_DAYS = 31
WIND_MIN_DAYS = 28
WIND_LON_BANDS = 8
WIND_SHAPE: Tuple[int, int] = (WIND_MAX_DAYS, WIND_LON_BANDS)
WIND_TAG: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.1)

SALT_SHAPE: Tuple[int, int, int] = (2, 11, 31)
SALT_TAG: Tuple[float, float, float, float] = (-0.05, -0.05, -0.05, -0.05)

_PHYSICAL_VARIANT_SPECS: Dict[str, Dict[str, Optional[str]]] = {
    "wind_month": {"wind": "mean", "salt": None},
    "wind_daily": {"wind": "daily", "salt": None},
    "wind_shuffled": {"wind": "daily", "salt": None},
    "wind_shift": {"wind": "daily", "salt": None},
    "salt_surface": {"wind": None, "salt": "surface"},
    "salt_depth": {"wind": None, "salt": "full"},
    "salt_shift": {"wind": None, "salt": "full"},
    "both": {"wind": "daily", "salt": "full"},
    "both_mean": {"wind": "mean", "salt": "full"},
    "both_surface": {"wind": "daily", "salt": "surface"},
    "both_shift": {"wind": "daily", "salt": "full"},
}


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {value!r}")
    return value


def _validate_float_tensor(tensor: Any, name: str, ndim: int) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor for {name}, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise ValueError(f"Expected floating-point tensor for {name}, got dtype {tensor.dtype}")
    if tensor.ndim != ndim:
        raise ValueError(
            f"Expected {ndim}D tensor for {name}, got {tensor.ndim}D tensor {tuple(tensor.shape)}"
        )
    return tensor


def _validate_days(days: Any, batch_size: int, device: torch.device) -> torch.Tensor:
    if not isinstance(days, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor for days, got {type(days).__name__}")
    if days.dtype != torch.long:
        raise ValueError(f"Expected torch.long tensor for days, got dtype {days.dtype}")
    expected_shape = (batch_size, MONTHS)
    if days.ndim != 2 or tuple(days.shape) != expected_shape:
        raise ValueError(f"Expected days shape {expected_shape}, got {tuple(days.shape)}")
    if days.device != device:
        raise ValueError(f"Expected days device {device}, got {days.device}")
    in_range = (days >= WIND_MIN_DAYS) & (days <= WIND_MAX_DAYS)
    if not bool(in_range.all().item()):
        raise ValueError(
            f"days values must be in [{WIND_MIN_DAYS}, {WIND_MAX_DAYS}]"
        )
    return days


def _physical_component_seed(init_seed: int, key: str) -> int:
    """Derive a cross-process deterministic 63-bit seed for a physical submodule."""
    _validate_int(init_seed, "init_seed")
    payload = f"PhysicalAdapter:{init_seed}:{key}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


class WindEncoder(nn.Module):
    """Vectorized per-sample, per-month 1D CNN encoder for daily zonal wind bands.

    Applies a 3-day unpadded convolution strictly within each month, masks padded days
    and invalid windows with ``torch.where`` so non-finite padding cannot leak into
    forward outputs or gradients, and concatenates masked mean and max pooling.
    Returns pre-``tanh`` embeddings of shape ``[N, 3, 4]`` (136 parameters total).
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(WIND_LON_BANDS, EMBED_DIM, kernel_size=3, padding=0, bias=True)
        self.act = nn.GELU()
        self.proj = nn.Linear(EMBED_DIM * 2, EMBED_DIM, bias=True)

    def forward(
        self,
        wind: torch.Tensor,
        days: torch.Tensor,
        use_monthly_mean: bool = False,
    ) -> torch.Tensor:
        wind = _validate_float_tensor(wind, "wind", ndim=4)
        if wind.shape[0] < 1:
            raise ValueError(f"Batch size must be >= 1, got shape {tuple(wind.shape)}")
        if tuple(wind.shape[1:]) != (MONTHS, WIND_MAX_DAYS, WIND_LON_BANDS):
            raise ValueError(
                f"Expected wind shape [N, {MONTHS}, {WIND_MAX_DAYS}, {WIND_LON_BANDS}], "
                f"got {tuple(wind.shape)}"
            )
        batch_size = wind.shape[0]
        days = _validate_days(days, batch_size, wind.device)

        flat_b = batch_size * MONTHS
        wind_flat = wind.reshape(flat_b, WIND_MAX_DAYS, WIND_LON_BANDS)
        days_flat = days.reshape(flat_b)

        # Build a boolean mask over valid calendar days (NaN-safe via torch.where).
        day_idx = torch.arange(WIND_MAX_DAYS, device=wind.device).unsqueeze(0)
        day_mask = day_idx < days_flat.unsqueeze(1)
        zero_wind = torch.zeros_like(wind_flat)
        clean_wind = torch.where(day_mask.unsqueeze(-1), wind_flat, zero_wind)

        if use_monthly_mean:
            day_counts = days_flat.to(dtype=wind_flat.dtype).unsqueeze(1)
            monthly_mean = clean_wind.sum(dim=1) / day_counts
            seq = torch.where(
                day_mask.unsqueeze(-1),
                monthly_mean.unsqueeze(1).expand(flat_b, WIND_MAX_DAYS, WIND_LON_BANDS),
                zero_wind,
            )
        else:
            seq = clean_wind

        # Window w uses days w, w+1, w+2 strictly inside a single month (29 windows total).
        feat = self.act(self.conv(seq.transpose(1, 2)))
        num_windows = WIND_MAX_DAYS - 2
        win_idx = torch.arange(num_windows, device=wind.device).unsqueeze(0)
        valid_win_counts = days_flat - 2
        win_mask = (win_idx < valid_win_counts.unsqueeze(1)).unsqueeze(1)

        feat_mean_masked = torch.where(win_mask, feat, torch.zeros_like(feat))
        win_denom = valid_win_counts.to(dtype=feat.dtype).unsqueeze(1)
        pooled_mean = feat_mean_masked.sum(dim=-1) / win_denom

        # Mask invalid windows with -inf so negative GELU activations preserve true max.
        neg_inf = torch.full_like(feat, float("-inf"))
        pooled_max = torch.where(win_mask, feat, neg_inf).max(dim=-1).values

        pooled = torch.cat([pooled_mean, pooled_max], dim=-1)
        return self.proj(pooled).reshape(batch_size, MONTHS, EMBED_DIM)


class SaltEncoder(nn.Module):
    """Per-sample, per-month 2D CNN encoder for surface/subsurface salinity fields.

    When ``surface_only=True``, channel 1 is never read and is replaced by a zero
    tensor matching channel 0 so values or NaNs in channel 1 cannot affect outputs
    or gradients while keeping the 2-channel architecture isomorphic.
    Returns pre-``tanh`` embeddings of shape ``[N, 3, 4]`` (90 parameters total).
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(SALT_SHAPE[0], 2, kernel_size=3, padding=1, bias=True)
        self.act = nn.GELU()
        self.pool = nn.AdaptiveAvgPool2d((2, 3))
        self.proj = nn.Linear(2 * 2 * 3, EMBED_DIM, bias=True)

    def forward(self, salt: torch.Tensor, surface_only: bool = False) -> torch.Tensor:
        salt = _validate_float_tensor(salt, "salt", ndim=5)
        if salt.shape[0] < 1:
            raise ValueError(f"Batch size must be >= 1, got shape {tuple(salt.shape)}")
        if tuple(salt.shape[1:]) != (MONTHS,) + SALT_SHAPE:
            raise ValueError(
                f"Expected salt shape [N, {MONTHS}, {SALT_SHAPE[0]}, "
                f"{SALT_SHAPE[1]}, {SALT_SHAPE[2]}], got {tuple(salt.shape)}"
            )

        if surface_only:
            surface = salt[:, :, 0:1, :, :]
            x = torch.cat([surface, torch.zeros_like(surface)], dim=2)
        else:
            x = salt

        batch_size = x.shape[0]
        h = x.reshape(batch_size * MONTHS, SALT_SHAPE[0], SALT_SHAPE[1], SALT_SHAPE[2])
        h = self.pool(self.act(self.conv(h))).reshape(batch_size, MONTHS, 2 * 2 * 3)
        return self.proj(h)


class PhysicalAdapter(nn.Module):
    """Multimodal fusion adapter extended with daily wind and salinity tokens.

    Args:
        variant: Physical variant name, one of ``PHYSICAL_VARIANTS``.
        init_seed: Integer seed used to derive independent CPU initialization seeds
            for ``base``, ``wind_encoder``, and ``salt_encoder``.
    """

    def __init__(self, variant: str, init_seed: int) -> None:
        super().__init__()
        if not isinstance(variant, str) or variant not in _PHYSICAL_VARIANT_SPECS:
            raise ValueError(
                f"Invalid variant {variant!r}; expected one of {PHYSICAL_VARIANTS}"
            )
        _validate_int(init_seed, "init_seed")

        self.variant = variant
        self.init_seed = init_seed
        self._spec = _PHYSICAL_VARIANT_SPECS[variant]

        self.base = FusionAdapter("joint", init_seed)
        extra_names: List[str] = []

        if self._spec["wind"] is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(_physical_component_seed(init_seed, "wind_encoder"))
                self.wind_encoder = WindEncoder()
            self.register_buffer("tag_wind", torch.tensor(WIND_TAG, dtype=torch.float32))
            extra_names.append("wind")

        if self._spec["salt"] is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(_physical_component_seed(init_seed, "salt_encoder"))
                self.salt_encoder = SaltEncoder()
            self.register_buffer("tag_salt", torch.tensor(SALT_TAG, dtype=torch.float32))
            extra_names.append("salt")

        self.token_names: Tuple[str, ...] = ("slp", "olr", "soi") + tuple(extra_names) + ("null",)

    def _encode_extra_tokens(
        self,
        z: torch.Tensor,
        wind: Optional[torch.Tensor],
        days: Optional[torch.Tensor],
        salt: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        z = _validate_float_tensor(z, "z", ndim=3)
        if z.shape[0] < 1:
            raise ValueError(f"Batch size must be >= 1, got shape {tuple(z.shape)}")
        if z.shape[1] != MONTHS or z.shape[2] != FEATURE_DIM:
            raise ValueError(
                f"Expected z shape [N, {MONTHS}, {FEATURE_DIM}], got {tuple(z.shape)}"
            )

        batch_size = z.shape[0]
        tokens: List[torch.Tensor] = []

        wind_mode = self._spec["wind"]
        if wind_mode is not None:
            wind_tensor = _validate_float_tensor(wind, "wind", ndim=4)
            expected_wind_shape = (batch_size, MONTHS) + WIND_SHAPE
            if tuple(wind_tensor.shape) != expected_wind_shape:
                raise ValueError(
                    f"Expected wind shape {expected_wind_shape}, got {tuple(wind_tensor.shape)}"
                )
            if wind_tensor.dtype != z.dtype:
                raise ValueError(
                    f"Expected wind dtype {z.dtype}, got {wind_tensor.dtype}"
                )
            if wind_tensor.device != z.device:
                raise ValueError(
                    f"Expected wind device {z.device}, got {wind_tensor.device}"
                )
            days_tensor = _validate_days(days, batch_size, z.device)
            tag_wind = self.tag_wind.to(dtype=z.dtype, device=z.device)
            wind_token = (
                torch.tanh(
                    self.wind_encoder(
                        wind_tensor,
                        days_tensor,
                        use_monthly_mean=(wind_mode == "mean"),
                    )
                )
                + tag_wind
            )
            tokens.append(wind_token)

        salt_mode = self._spec["salt"]
        if salt_mode is not None:
            salt_tensor = _validate_float_tensor(salt, "salt", ndim=5)
            expected_salt_shape = (batch_size, MONTHS) + SALT_SHAPE
            if tuple(salt_tensor.shape) != expected_salt_shape:
                raise ValueError(
                    f"Expected salt shape {expected_salt_shape}, got {tuple(salt_tensor.shape)}"
                )
            if salt_tensor.dtype != z.dtype:
                raise ValueError(
                    f"Expected salt dtype {z.dtype}, got {salt_tensor.dtype}"
                )
            if salt_tensor.device != z.device:
                raise ValueError(
                    f"Expected salt device {z.device}, got {salt_tensor.device}"
                )
            tag_salt = self.tag_salt.to(dtype=z.dtype, device=z.device)
            salt_token = (
                torch.tanh(
                    self.salt_encoder(
                        salt_tensor,
                        surface_only=(salt_mode == "surface"),
                    )
                )
                + tag_salt
            )
            tokens.append(salt_token)

        return tuple(tokens)

    def forward(
        self,
        z: torch.Tensor,
        slp: Optional[torch.Tensor],
        olr: Optional[torch.Tensor],
        olr5: Optional[torch.Tensor],
        soi: Optional[torch.Tensor],
        scale: torch.Tensor,
        wind: Optional[torch.Tensor],
        days: Optional[torch.Tensor],
        salt: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Apply the multimodal residual update with active physical tokens."""
        extra_tokens = self._encode_extra_tokens(z, wind, days, salt)
        return self.base(z, slp, olr, olr5, soi, scale, extra_tokens=extra_tokens)

    def inspect_attention(
        self,
        z: torch.Tensor,
        slp: Optional[torch.Tensor] = None,
        olr: Optional[torch.Tensor] = None,
        olr5: Optional[torch.Tensor] = None,
        soi: Optional[torch.Tensor] = None,
        scale: Optional[torch.Tensor] = None,
        wind: Optional[torch.Tensor] = None,
        days: Optional[torch.Tensor] = None,
        salt: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Return token names and detached attention weights without caching state."""
        with torch.no_grad():
            extra_tokens = self._encode_extra_tokens(z, wind, days, salt)
            info = self.base.inspect_attention(
                z,
                slp=slp,
                olr=olr,
                olr5=olr5,
                soi=soi,
                scale=scale,
                extra_tokens=extra_tokens,
            )
        return {
            "token_names": self.token_names,
            "weights": info["weights"],
        }


__all__ = [
    "PHYSICAL_VARIANTS",
    "WIND_MAX_DAYS",
    "WIND_MIN_DAYS",
    "WIND_LON_BANDS",
    "WIND_SHAPE",
    "WIND_TAG",
    "SALT_SHAPE",
    "SALT_TAG",
    "WindEncoder",
    "SaltEncoder",
    "PhysicalAdapter",
]
