"""Multimodal fusion adapter and atmospheric encoders for seasonal Ni\u00f1o3.4 forecasting.

Variants (all operating on normalized 3-month ocean state sequences ``z`` of shape
``[N, 3, 32]`` and outputting a residual update ``z + 0.25 * scale * tanh(out_proj(h))``):

- ``ocean``: query + null token only (no atmospheric inputs, 292 params)
- ``joint``: SLP (DCT-II), OLR (local CNN), SOI (linear) with dot-product attention (520)
- ``no_slp``: OLR (local CNN), SOI (linear) (420)
- ``no_olr``: SLP (DCT-II), SOI (linear) (400)
- ``no_soi``: SLP (DCT-II), OLR (local CNN) (512)
- ``slp_only``: SLP (DCT-II) (392)
- ``olr_only``: OLR (local CNN) (412)
- ``soi_only``: SOI (linear) (300)
- ``shift``: same architecture and initialization as ``joint`` (rolling handled externally, 520)
- ``joint5``: SLP (DCT-II), OLR5 (local CNN), SOI (linear) (520)
- ``shared5``: shared local CNN for SLP and OLR5, SOI (linear) (420)
- ``separate5``: separate local CNNs for SLP and OLR5, SOI (linear) (540)
- ``swapped5``: SLP (local CNN), OLR5 (DCT-II), SOI (linear) (520)
- ``uniform``: same architecture and initialization as ``joint``, uniform attention over
  all tokens including null (520)

All trainable submodules are initialized on CPU inside isolated ``fork_rng`` contexts
using deterministic SHA-256 derived seeds so shared components match across variants
without perturbing the global RNG state.
"""
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


VARIANTS: Tuple[str, ...] = (
    "ocean",
    "joint",
    "no_slp",
    "no_olr",
    "no_soi",
    "slp_only",
    "olr_only",
    "soi_only",
    "shift",
    "joint5",
    "shared5",
    "separate5",
    "swapped5",
    "uniform",
)

FEATURE_DIM = 32
MONTHS = 3
EMBED_DIM = 4
SLP_SHAPE = (9, 39)
OLR_SHAPE = (17, 77)
OLR5_SHAPE = (9, 39)
SOI_DIM = 1
DCT_MODES_LAT = 3
DCT_MODES_LON = 8
RESIDUAL_SCALE = 0.25
TAG_SCALE = 0.1
TRAIN_SCALE_MIN = 1e-3

_VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "ocean": {"slp": None, "olr": None, "olr_key": None, "soi": False, "attention": "null"},
    "joint": {"slp": "dct", "olr": "cnn", "olr_key": "olr", "soi": True, "attention": "dot"},
    "no_slp": {"slp": None, "olr": "cnn", "olr_key": "olr", "soi": True, "attention": "dot"},
    "no_olr": {"slp": "dct", "olr": None, "olr_key": None, "soi": True, "attention": "dot"},
    "no_soi": {"slp": "dct", "olr": "cnn", "olr_key": "olr", "soi": False, "attention": "dot"},
    "slp_only": {"slp": "dct", "olr": None, "olr_key": None, "soi": False, "attention": "dot"},
    "olr_only": {"slp": None, "olr": "cnn", "olr_key": "olr", "soi": False, "attention": "dot"},
    "soi_only": {"slp": None, "olr": None, "olr_key": None, "soi": True, "attention": "dot"},
    "shift": {"slp": "dct", "olr": "cnn", "olr_key": "olr", "soi": True, "attention": "dot"},
    "joint5": {"slp": "dct", "olr": "cnn", "olr_key": "olr5", "soi": True, "attention": "dot"},
    "shared5": {
        "slp": "shared_cnn",
        "olr": "shared_cnn",
        "olr_key": "olr5",
        "soi": True,
        "attention": "dot",
    },
    "separate5": {
        "slp": "cnn",
        "olr": "cnn",
        "olr_key": "olr5",
        "soi": True,
        "attention": "dot",
    },
    "swapped5": {
        "slp": "cnn",
        "olr": "dct",
        "olr_key": "olr5",
        "soi": True,
        "attention": "dot",
    },
    "uniform": {
        "slp": "dct",
        "olr": "cnn",
        "olr_key": "olr",
        "soi": True,
        "attention": "uniform",
    },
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


def _validate_scale(scale: Any) -> torch.Tensor:
    scale = _validate_float_tensor(scale, "scale", ndim=1)
    if scale.shape[0] != FEATURE_DIM:
        raise ValueError(f"Expected scale shape ({FEATURE_DIM},), got {tuple(scale.shape)}")
    return scale


def _validate_active_input(
    tensor: Any,
    name: str,
    batch_size: int,
    trailing_shape: Tuple[int, ...],
) -> torch.Tensor:
    expected_shape = (batch_size, MONTHS) + trailing_shape
    tensor = _validate_float_tensor(tensor, name, ndim=len(expected_shape))
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Expected {name} shape {expected_shape}, got {tuple(tensor.shape)}"
        )
    return tensor


def _component_seed(init_seed: int, key: str) -> int:
    """Derive a cross-process deterministic 63-bit seed for a named submodule."""
    _validate_int(init_seed, "init_seed")
    payload = f"FusionAdapter:{init_seed}:{key}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def train_scale(z_train: torch.Tensor) -> torch.Tensor:
    """Compute detached per-channel RMS scale clamped from below at ``TRAIN_SCALE_MIN``.

    Args:
        z_train: Floating-point training feature tensor of shape ``[N, T, 32]``
            with ``N >= 1`` and ``T >= 1``.

    Returns:
        Detached tensor of shape ``(32,)`` matching ``z_train`` dtype and device.
    """
    z_train = _validate_float_tensor(z_train, "z_train", ndim=3)
    if z_train.shape[0] < 1 or z_train.shape[1] < 1:
        raise ValueError(
            f"z_train batch and month dimensions must be >= 1, got shape {tuple(z_train.shape)}"
        )
    if z_train.shape[2] != FEATURE_DIM:
        raise ValueError(
            f"Expected z_train feature dim {FEATURE_DIM}, got {z_train.shape[2]}"
        )
    with torch.no_grad():
        rms = torch.sqrt(torch.mean(z_train.detach() ** 2, dim=(0, 1)))
        return torch.clamp(rms, min=TRAIN_SCALE_MIN).detach()


def build_dct2_basis(length: int, num_modes: int) -> torch.Tensor:
    """Construct an orthonormal 1D DCT-II basis matrix of shape ``[num_modes, length]``.

    Computed in ``float64`` for numerical accuracy and returned in ``float32``.
    """
    _validate_int(length, "length")
    _validate_int(num_modes, "num_modes")
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    if num_modes < 1 or num_modes > length:
        raise ValueError(f"num_modes must be in [1, {length}], got {num_modes}")

    k = torch.arange(num_modes, dtype=torch.float64).unsqueeze(1)
    n = torch.arange(length, dtype=torch.float64).unsqueeze(0)
    angles = math.pi * (n + 0.5) * k / float(length)
    alpha = torch.full((num_modes, 1), math.sqrt(2.0 / float(length)), dtype=torch.float64)
    alpha[0, 0] = math.sqrt(1.0 / float(length))
    return (alpha * torch.cos(angles)).to(dtype=torch.float32)


class DCTFieldEncoder(nn.Module):
    """Low-frequency 2D DCT-II projection encoder for gridded atmospheric fields."""

    def __init__(
        self,
        height: int = SLP_SHAPE[0],
        width: int = SLP_SHAPE[1],
        modes_lat: int = DCT_MODES_LAT,
        modes_lon: int = DCT_MODES_LON,
        out_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        _validate_int(out_dim, "out_dim")
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}")

        dct_h = build_dct2_basis(height, modes_lat)
        dct_w = build_dct2_basis(width, modes_lon)

        self.height = height
        self.width = width
        self.modes_lat = modes_lat
        self.modes_lon = modes_lon
        self.out_dim = out_dim
        self.norm_factor = math.sqrt(float(height * width))

        self.register_buffer("dct_h", dct_h)
        self.register_buffer("dct_w", dct_w)
        self.proj = nn.Linear(modes_lat * modes_lon, out_dim)

    def extract_coefficients(self, x: torch.Tensor) -> torch.Tensor:
        """Compute amplitude-preserving DCT-II coefficients ``[N, T, modes_lat, modes_lon]``."""
        x = _validate_float_tensor(x, "x", ndim=4)
        if x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError(
                f"Batch and month dimensions must be >= 1, got shape {tuple(x.shape)}"
            )
        if x.shape[2] != self.height or x.shape[3] != self.width:
            raise ValueError(
                f"Expected spatial shape ({self.height}, {self.width}), got {tuple(x.shape[2:])}"
            )
        dct_h = self.dct_h.to(dtype=x.dtype, device=x.device)
        dct_w = self.dct_w.to(dtype=x.dtype, device=x.device)
        return torch.einsum("ah,nthw,bw->ntab", dct_h, x, dct_w) / self.norm_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coeffs = self.extract_coefficients(x)
        flat = coeffs.reshape(coeffs.shape[0], coeffs.shape[1], -1)
        return self.proj(flat)


class LocalCNNEncoder(nn.Module):
    """Per-sample, per-month 2D CNN encoder for gridded atmospheric fields."""

    def __init__(self, out_dim: int = EMBED_DIM) -> None:
        super().__init__()
        _validate_int(out_dim, "out_dim")
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}")

        self.out_dim = out_dim
        self.conv = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=True)
        self.act = nn.GELU()
        self.pool = nn.AdaptiveAvgPool2d((2, 6))
        self.proj = nn.Linear(2 * 2 * 6, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_float_tensor(x, "x", ndim=4)
        if x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError(
                f"Batch and month dimensions must be >= 1, got shape {tuple(x.shape)}"
            )
        if x.shape[2] < 1 or x.shape[3] < 1:
            raise ValueError(
                f"Spatial dimensions must be >= 1, got shape {tuple(x.shape[2:])}"
            )
        batch_size, months, height, width = x.shape
        h = x.reshape(batch_size * months, 1, height, width)
        h = self.pool(self.act(self.conv(h)))
        h = h.reshape(batch_size, months, -1)
        return self.proj(h)


class SOIEncoder(nn.Module):
    """Per-sample, per-month linear encoder for scalar SOI inputs."""

    def __init__(self, in_dim: int = SOI_DIM, out_dim: int = EMBED_DIM) -> None:
        super().__init__()
        _validate_int(in_dim, "in_dim")
        _validate_int(out_dim, "out_dim")
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_float_tensor(x, "x", ndim=3)
        if x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError(
                f"Batch and month dimensions must be >= 1, got shape {tuple(x.shape)}"
            )
        if x.shape[2] != self.in_dim:
            raise ValueError(f"Expected input feature dim {self.in_dim}, got {x.shape[2]}")
        return self.proj(x)


class FusionAdapter(nn.Module):
    """Residual cross-modal attention adapter over monthly ocean feature vectors.

    Args:
        variant: Model variant name, one of ``VARIANTS``.
        init_seed: Integer seed used to derive independent CPU initialization seeds
            for each trainable submodule.
    """

    def __init__(self, variant: str, init_seed: int) -> None:
        super().__init__()
        if not isinstance(variant, str) or variant not in _VARIANT_SPECS:
            raise ValueError(f"Invalid variant {variant!r}; expected one of {VARIANTS}")
        _validate_int(init_seed, "init_seed")

        self.variant = variant
        self.init_seed = init_seed
        self._spec = _VARIANT_SPECS[variant]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_component_seed(init_seed, "query_proj"))
            self.query_proj = nn.Linear(FEATURE_DIM, EMBED_DIM)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_component_seed(init_seed, "out_proj"))
            self.out_proj = nn.Linear(EMBED_DIM, FEATURE_DIM)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

        token_names: List[str] = []
        slp_kind = self._spec["slp"]
        olr_kind = self._spec["olr"]

        if slp_kind == "shared_cnn" or olr_kind == "shared_cnn":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(_component_seed(init_seed, "local_cnn"))
                self.shared_field_encoder = LocalCNNEncoder(out_dim=EMBED_DIM)

        if slp_kind is not None:
            if slp_kind == "dct":
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(_component_seed(init_seed, "dct_project"))
                    self.slp_encoder: nn.Module = DCTFieldEncoder(
                        height=SLP_SHAPE[0],
                        width=SLP_SHAPE[1],
                        modes_lat=DCT_MODES_LAT,
                        modes_lon=DCT_MODES_LON,
                        out_dim=EMBED_DIM,
                    )
            elif slp_kind == "cnn":
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(_component_seed(init_seed, "local_cnn"))
                    self.slp_encoder = LocalCNNEncoder(out_dim=EMBED_DIM)
            self.register_buffer(
                "tag_slp",
                torch.tensor([TAG_SCALE, 0.0, 0.0, 0.0], dtype=torch.float32),
            )
            token_names.append("slp")

        if olr_kind is not None:
            if olr_kind == "cnn":
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(_component_seed(init_seed, "local_cnn"))
                    self.olr_encoder: nn.Module = LocalCNNEncoder(out_dim=EMBED_DIM)
            elif olr_kind == "dct":
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(_component_seed(init_seed, "dct_project"))
                    self.olr_encoder = DCTFieldEncoder(
                        height=OLR5_SHAPE[0],
                        width=OLR5_SHAPE[1],
                        modes_lat=DCT_MODES_LAT,
                        modes_lon=DCT_MODES_LON,
                        out_dim=EMBED_DIM,
                    )
            self.register_buffer(
                "tag_olr",
                torch.tensor([0.0, TAG_SCALE, 0.0, 0.0], dtype=torch.float32),
            )
            token_names.append("olr")

        if self._spec["soi"]:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(_component_seed(init_seed, "soi_linear"))
                self.soi_encoder = SOIEncoder(in_dim=SOI_DIM, out_dim=EMBED_DIM)
            self.register_buffer(
                "tag_soi",
                torch.tensor([0.0, 0.0, TAG_SCALE, 0.0], dtype=torch.float32),
            )
            token_names.append("soi")

        token_names.append("null")
        self.token_names: Tuple[str, ...] = tuple(token_names)

    def get_branch_encoder(self, branch: str) -> nn.Module:
        """Return the encoder module assigned to an active branch (``slp``, ``olr``, ``soi``)."""
        if branch == "slp":
            slp_kind = self._spec["slp"]
            if slp_kind == "shared_cnn":
                return self.shared_field_encoder
            if slp_kind is not None:
                return self.slp_encoder
        elif branch == "olr":
            olr_kind = self._spec["olr"]
            if olr_kind == "shared_cnn":
                return self.shared_field_encoder
            if olr_kind is not None:
                return self.olr_encoder
        elif branch == "soi":
            if self._spec["soi"]:
                return self.soi_encoder
        else:
            raise ValueError(f"Unknown branch {branch!r}; expected one of ('slp', 'olr', 'soi')")
        raise ValueError(f"Branch {branch!r} is inactive for variant {self.variant!r}")

    def _compute_fusion(
        self,
        z: torch.Tensor,
        slp: Optional[torch.Tensor],
        olr: Optional[torch.Tensor],
        olr5: Optional[torch.Tensor],
        soi: Optional[torch.Tensor],
        extra_tokens: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if extra_tokens is not None and self.variant != "joint":
            raise ValueError(
                f"extra_tokens is only supported for variant 'joint', got {self.variant!r}"
            )
        z = _validate_float_tensor(z, "z", ndim=3)
        if z.shape[0] < 1:
            raise ValueError(f"Batch size must be >= 1, got shape {tuple(z.shape)}")
        if z.shape[1] != MONTHS or z.shape[2] != FEATURE_DIM:
            raise ValueError(
                f"Expected z shape [N, {MONTHS}, {FEATURE_DIM}], got {tuple(z.shape)}"
            )

        batch_size = z.shape[0]
        q = torch.tanh(self.query_proj(F.layer_norm(z, (FEATURE_DIM,))))

        source_tokens: List[torch.Tensor] = []
        if self._spec["slp"] is not None:
            slp_tensor = _validate_active_input(slp, "slp", batch_size, SLP_SHAPE)
            slp_enc = self.get_branch_encoder("slp")
            tag_slp = self.tag_slp.to(dtype=q.dtype, device=q.device)
            source_tokens.append(torch.tanh(slp_enc(slp_tensor)) + tag_slp)

        if self._spec["olr"] is not None:
            olr_key = self._spec["olr_key"]
            if olr_key == "olr":
                olr_tensor = _validate_active_input(olr, "olr", batch_size, OLR_SHAPE)
            else:
                olr_tensor = _validate_active_input(olr5, "olr5", batch_size, OLR5_SHAPE)
            olr_enc = self.get_branch_encoder("olr")
            tag_olr = self.tag_olr.to(dtype=q.dtype, device=q.device)
            source_tokens.append(torch.tanh(olr_enc(olr_tensor)) + tag_olr)

        if self._spec["soi"]:
            soi_tensor = _validate_active_input(soi, "soi", batch_size, (SOI_DIM,))
            soi_enc = self.get_branch_encoder("soi")
            tag_soi = self.tag_soi.to(dtype=q.dtype, device=q.device)
            source_tokens.append(torch.tanh(soi_enc(soi_tensor)) + tag_soi)

        if extra_tokens is not None:
            if not isinstance(extra_tokens, tuple):
                raise ValueError(
                    f"Expected tuple for extra_tokens, got {type(extra_tokens).__name__}"
                )
            expected_token_shape = (batch_size, MONTHS, EMBED_DIM)
            for idx, token in enumerate(extra_tokens):
                if not isinstance(token, torch.Tensor):
                    raise ValueError(
                        f"Expected torch.Tensor for extra_tokens[{idx}], "
                        f"got {type(token).__name__}"
                    )
                if not token.is_floating_point():
                    raise ValueError(
                        f"Expected floating-point tensor for extra_tokens[{idx}], "
                        f"got dtype {token.dtype}"
                    )
                if token.ndim != 3 or tuple(token.shape) != expected_token_shape:
                    raise ValueError(
                        f"Expected extra_tokens[{idx}] shape {expected_token_shape}, "
                        f"got {tuple(token.shape)}"
                    )
                if token.dtype != q.dtype:
                    raise ValueError(
                        f"Expected extra_tokens[{idx}] dtype {q.dtype}, got {token.dtype}"
                    )
                if token.device != q.device:
                    raise ValueError(
                        f"Expected extra_tokens[{idx}] device {q.device}, got {token.device}"
                    )
                if not bool(torch.isfinite(token).all().item()):
                    raise ValueError(f"extra_tokens[{idx}] contains non-finite values")
                source_tokens.append(token)

        null_token = torch.zeros_like(q)
        tokens = torch.stack(source_tokens + [null_token], dim=2)
        num_tokens = tokens.shape[2]

        attention_mode = self._spec["attention"]
        if attention_mode == "null":
            attn = torch.ones((batch_size, MONTHS, 1), dtype=q.dtype, device=q.device)
            h = q
        elif attention_mode == "uniform":
            attn = torch.full(
                (batch_size, MONTHS, num_tokens),
                1.0 / float(num_tokens),
                dtype=q.dtype,
                device=q.device,
            )
            h = q + torch.einsum("ntk,ntkd->ntd", attn, tokens)
        else:
            logits = torch.einsum("ntd,ntkd->ntk", q, tokens) / math.sqrt(float(EMBED_DIM))
            attn = F.softmax(logits, dim=-1)
            h = q + torch.einsum("ntk,ntkd->ntd", attn, tokens)

        return q, attn, h

    def forward(
        self,
        z: torch.Tensor,
        slp: Optional[torch.Tensor],
        olr: Optional[torch.Tensor],
        olr5: Optional[torch.Tensor],
        soi: Optional[torch.Tensor],
        scale: torch.Tensor,
        extra_tokens: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        """Apply the multimodal residual update to ocean state features ``z``."""
        scale = _validate_scale(scale)
        _, _, h = self._compute_fusion(z, slp, olr, olr5, soi, extra_tokens=extra_tokens)
        return z + RESIDUAL_SCALE * scale * torch.tanh(self.out_proj(h))

    def inspect_attention(
        self,
        z: torch.Tensor,
        slp: Optional[torch.Tensor] = None,
        olr: Optional[torch.Tensor] = None,
        olr5: Optional[torch.Tensor] = None,
        soi: Optional[torch.Tensor] = None,
        scale: Optional[torch.Tensor] = None,
        extra_tokens: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Dict[str, Any]:
        """Return token names and detached attention weights without caching state.

        For ``*5`` variants (``joint5``, ``shared5``, ``separate5``, ``swapped5``),
        the logical token name ``"olr"`` corresponds to the ``olr5`` input tensor.
        When ``extra_tokens`` is non-empty on ``joint``, names ``"extra_0"``, ...
        are inserted after existing source tokens and before ``"null"``.
        """
        if scale is not None:
            _validate_scale(scale)
        with torch.no_grad():
            _, attn, _ = self._compute_fusion(z, slp, olr, olr5, soi, extra_tokens=extra_tokens)
        if extra_tokens:
            token_names = (
                self.token_names[:-1]
                + tuple(f"extra_{i}" for i in range(len(extra_tokens)))
                + (self.token_names[-1],)
            )
        else:
            token_names = self.token_names
        return {
            "token_names": token_names,
            "weights": attn.detach().clone(),
        }


__all__ = [
    "VARIANTS",
    "train_scale",
    "FusionAdapter",
    "build_dct2_basis",
    "DCTFieldEncoder",
    "LocalCNNEncoder",
    "SOIEncoder",
]
