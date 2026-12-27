"""Mechanism-control variants (B0, BU, C2) and transfer helpers for ocean-only models.

Supported model names:
- "B", "C": unmodified models returned by ``ocean.models.build``.
- "B0": B with the entire ``proj_write(written)`` term zeroed out before return
  in ``branch2`` and detached from autograd, keeping ``proj_local``,
  ``token_attn``, and dropout RNG flow. Because the write-back parameters are
  inactive in forward (and receive ``grad=None`` in backward), B0 does NOT match
  B's effective parameter capacity; they remain registered solely to preserve
  parameter initialization order and exact ``state_dict`` compatibility with B.
- "BU": B with the pointwise ``proj_write(written)`` term replaced by its
  per-(sample, frame, channel) ``cos(latitude)``-weighted spatial mean over
  ``wet_any``, broadcast to wet cells (0 on dry cells) and fully differentiable.
- "C2": C with ``branch2.conv3`` (and its SiLU/mask step) bypassed so the
  output of ``conv2`` feeds directly into the 1x1 ``conv4``. Because ``conv3``
  is bypassed, C2 does NOT match C's effective parameter capacity; ``conv3``
  remains registered solely for initialization and ``state_dict`` parity with C.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ocean import models as ocean_models
from ocean.models import Branch2LocalCNN, Branch2Region

VALID_MODELS = ("B", "C", "B0", "BU", "C2")
TRANSFER_MODES = ("full", "head")
HEAD_MODULE_NAMES = (
    "lead_embed",
    "target_month_embed",
    "cross_attn",
    "out_norm",
    "head",
)


def _copy_module_state(src: nn.Module, dst: nn.Module) -> None:
    """Copy registered parameters, buffers, submodules, and training flag without RNG."""
    for name, param in src._parameters.items():
        dst.register_parameter(name, param)
    for name, buf in src._buffers.items():
        dst.register_buffer(
            name,
            buf,
            persistent=(name not in src._non_persistent_buffers_set),
        )
    for name, sub in src._modules.items():
        dst.add_module(name, sub)
    dst.training = src.training


class _Branch2RegionZeroWrite(Branch2Region):
    """Branch2Region variant for B0 that multiplies proj_write(written) by zero.

    Inactive write-path modules (``proj_write``, ``token_attn``, ``logit_conv1``,
    ``logit_conv2``) remain registered for exact ``state_dict`` and initialization
    parity with B, and ``token_attn`` still runs to preserve the dropout RNG stream.
    The write term is detached before returning so write-path parameters receive
    ``grad=None`` (no AdamW weight-decay drift and no upstream NaN/Inf leak into
    ``local_conv1``/``local_conv2`` gradients). This variant does not match B's
    effective parameter capacity.
    """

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

        local_term = self.proj_local(local_feat)
        write_term = self.proj_write(written)
        # Guard against 0 * NaN contamination in forward and detach so backward
        # never enters the write path (write-path params get grad=None, avoiding
        # AdamW weight-decay drift and upstream Inf/NaN leakage into local convs).
        safe_write = torch.where(
            torch.isfinite(write_term),
            write_term,
            write_term.new_zeros(()),
        )
        zero_write = safe_write.detach() * 0.0
        wet_any_bool = wet_any.to(device=local_term.device, dtype=torch.bool)
        return torch.where(
            wet_any_bool,
            local_term + zero_write,
            local_term.new_zeros(()),
        )


class _Branch2RegionUniformWrite(Branch2Region):
    """Branch2Region variant for BU with cos(lat)-weighted spatial-mean write-back.

    Reuses ``self.cos_lat`` registered by ``Branch2Region`` (-55 to 60 deg at 5 deg
    spacing) so no extra persistent buffer is added and ``state_dict`` keys match B.
    """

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

        local_term = self.proj_local(local_feat)
        write_term = self.proj_write(written)

        wet_any_bool = wet_any.to(device=write_term.device, dtype=torch.bool)
        acc_dtype = (
            torch.float32
            if write_term.dtype in (torch.float16, torch.bfloat16)
            else write_term.dtype
        )
        wet_acc = wet_any_bool.to(dtype=acc_dtype)
        cos_w = self.cos_lat.to(device=write_term.device, dtype=acc_dtype) * wet_acc
        zero_acc = torch.zeros((), device=write_term.device, dtype=acc_dtype)
        write_acc = torch.where(wet_any_bool, write_term.to(dtype=acc_dtype), zero_acc)

        numerator = (write_acc * cos_w).sum(dim=(-2, -1), keepdim=True)
        denom = cos_w.sum(dim=(-2, -1), keepdim=True)
        has_mass = denom > 0
        # Avoid eager 0 / 0 NaN in forward and Inf in backward for all-dry frames.
        safe_denom = torch.where(
            has_mass,
            denom,
            torch.ones((), device=write_term.device, dtype=acc_dtype),
        )
        write_mean = torch.where(has_mass, numerator / safe_denom, zero_acc).to(
            dtype=write_term.dtype
        )

        write_uniform = torch.where(
            wet_any_bool,
            write_mean.expand_as(write_term),
            write_term.new_zeros(()),
        )
        return torch.where(
            wet_any_bool,
            local_term + write_uniform,
            local_term.new_zeros(()),
        )


class _Branch2LocalCNN2(Branch2LocalCNN):
    """Branch2LocalCNN variant for C2 that bypasses conv3 and its SiLU/mask step.

    ``conv3`` remains registered solely to preserve initialization order and
    ``state_dict`` compatibility with C; it is not executed in forward, so C2
    does not match C's effective parameter capacity.
    """

    def forward(
        self,
        x: torch.Tensor,
        wet_any: torch.Tensor,
        wet_any_f: torch.Tensor,
    ) -> torch.Tensor:
        del wet_any
        h = F.silu(self.conv1(x)) * wet_any_f
        h = F.silu(self.conv2(h)) * wet_any_f
        h = F.silu(self.conv4(h)) * wet_any_f
        return h


def build(name: str, months: int = 3) -> nn.Module:
    """Build one of ('B', 'C', 'B0', 'BU', 'C2') with the ocean.models interface."""
    if not isinstance(name, str) or name not in VALID_MODELS:
        raise ValueError(f"Unknown model name {name!r}; expected one of {VALID_MODELS}")

    if name in ("B", "C"):
        return ocean_models.build(name, months=months)

    if name in ("B0", "BU"):
        model = ocean_models.build("B", months=months)
        if not isinstance(model.branch2, Branch2Region):
            raise TypeError(
                f"Expected Branch2Region for base model 'B', got {type(model.branch2).__name__}"
            )
        target_cls = _Branch2RegionZeroWrite if name == "B0" else _Branch2RegionUniformWrite
        wrapped = target_cls.__new__(target_cls)
        nn.Module.__init__(wrapped)
        wrapped.static = model.branch2.static
        _copy_module_state(model.branch2, wrapped)
        model.branch2 = wrapped
        model.model_name = name
        return model

    model = ocean_models.build("C", months=months)
    if not isinstance(model.branch2, Branch2LocalCNN):
        raise TypeError(
            f"Expected Branch2LocalCNN for base model 'C', got {type(model.branch2).__name__}"
        )
    wrapped_c2 = _Branch2LocalCNN2.__new__(_Branch2LocalCNN2)
    nn.Module.__init__(wrapped_c2)
    _copy_module_state(model.branch2, wrapped_c2)
    model.branch2 = wrapped_c2
    model.model_name = name
    return model


def set_transfer(model: nn.Module, mode: str) -> None:
    """Toggle parameter trainability for 'full' or 'head' transfer mode.

    Does not override ``train()``, alter dropout behavior, touch RNG state, or
    modify any parameter values.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")
    if not isinstance(mode, str) or mode not in TRANSFER_MODES:
        raise ValueError(f"Unknown transfer mode {mode!r}; expected one of {TRANSFER_MODES}")

    if mode == "full":
        for param in model.parameters():
            param.requires_grad_(True)
        return

    head_param_ids: set[int] = set()
    missing: list[str] = []
    for name in HEAD_MODULE_NAMES:
        if name in model._modules and isinstance(model._modules[name], nn.Module):
            for param in model._modules[name].parameters():
                head_param_ids.add(id(param))
        elif name in model._parameters and isinstance(model._parameters[name], nn.Parameter):
            head_param_ids.add(id(model._parameters[name]))
        else:
            missing.append(name)

    if missing:
        raise ValueError(
            f"Model {getattr(model, 'model_name', type(model).__name__)!r} is missing "
            f"required head modules/parameters for transfer mode 'head': {tuple(missing)}"
        )

    for param in model.parameters():
        param.requires_grad_(id(param) in head_param_ids)


__all__ = [
    "VALID_MODELS",
    "TRANSFER_MODES",
    "HEAD_MODULE_NAMES",
    "build",
    "set_transfer",
]
