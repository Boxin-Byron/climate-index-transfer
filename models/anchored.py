"""Anchored multi-horizon Niño3.4 fine-tuning builders and midpoint utility.

Modes from pretrained ``HorizonNet(True, True, True)``: ``full``/``labels`` (all trainable,
same ``state_dict``), ``readout`` (only ``decoder.fc2``, 65 real params, same ``state_dict``),
``adapter`` (original params frozen; ``decoder.fc2`` wrapped in zero-init ``ResidualReadout``,
529 trainable real params; ``state_dict`` replaces ``decoder.fc2.{weight,bias}`` with frozen
``decoder.fc2.base.{weight,bias}`` and trainable ``decoder.fc2.{down,up}.{weight,bias}``).
"""
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple
import torch
from torch import nn
import torch.nn.functional as F
from models.horizon import DECODER_HIDDEN_DIM, HorizonNet

MODES: Tuple[str, ...] = ("full", "labels", "readout", "adapter")
ADAPTER_HIDDEN_DIM, ADAPTER_SEED_OFFSET = 8, 20

def _is_int(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, int)
def _is_finite(t: torch.Tensor) -> bool:
    return (bool(torch.isfinite(t.real).all()) and bool(torch.isfinite(t.imag).all())) if t.is_complex() else bool(torch.isfinite(t).all())
def _clone_cpu_state(state: Mapping[str, Any], name: str) -> Dict[str, torch.Tensor]:
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"{name} must be a non-empty state_dict mapping")
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor) or v.device.type != "cpu" or not _is_finite(v):
            raise ValueError(f"{name} entry {k!r} must be a finite CPU torch.Tensor")
        out[k] = v.detach().cpu().clone()
    return out

class ResidualReadout(nn.Module):
    """Frozen linear readout plus zero-initialized residual bottleneck MLP on ``h``."""
    def __init__(self, base: nn.Linear, hidden_dim: int = ADAPTER_HIDDEN_DIM) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear) or base.in_features != DECODER_HIDDEN_DIM or base.out_features != 1:
            raise ValueError(f"Expected base nn.Linear({DECODER_HIDDEN_DIM}, 1), got {base!r}")
        if not _is_int(hidden_dim) or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be a positive int, got {hidden_dim!r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.down, self.up = nn.Linear(base.in_features, hidden_dim), nn.Linear(hidden_dim, base.out_features)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.base(h) + self.up(F.gelu(self.down(h)))

def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    """Count real-equivalent parameters (complex parameters count as 2 real scalars)."""
    if not isinstance(trainable_only, bool):
        raise ValueError(f"trainable_only must be a bool, got {type(trainable_only).__name__}")
    return sum(int(p.numel()) * (2 if p.is_complex() else 1) for p in model.parameters() if not trainable_only or p.requires_grad)

def build_model(mode: str, pre_state: Mapping[str, Any], seed: int, *, model_cls: Optional[Any] = None) -> nn.Module:
    """Build an anchored fine-tuning model in ``.train()`` mode from ``pre_state``."""
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    if not _is_int(seed):
        raise ValueError(f"seed must be a plain int, got {seed!r}")
    cloned, rng_state = _clone_cpu_state(pre_state, "pre_state"), torch.get_rng_state()
    try:
        model = (HorizonNet if model_cls is None else model_cls)(True, True, True)
        expected = model.state_dict()
        if set(cloned.keys()) != set(expected.keys()) or any(cloned[k].shape != expected[k].shape or cloned[k].dtype != expected[k].dtype for k in cloned):
            raise ValueError("pre_state keys, shapes, or dtypes do not match HorizonNet(True, True, True)")
        model.load_state_dict(cloned, strict=True)
        for p in model.parameters():
            p.requires_grad_(mode in ("full", "labels"))
        if mode in ("readout", "adapter"):
            decoder = getattr(model, "decoder", None)
            fc2 = getattr(decoder, "fc2", None)
            if not isinstance(fc2, nn.Linear) or (mode == "adapter" and (fc2.in_features != DECODER_HIDDEN_DIM or fc2.out_features != 1)):
                raise ValueError(f"{mode} mode requires valid nn.Linear model.decoder.fc2")
            if mode == "readout":
                for p in fc2.parameters():
                    p.requires_grad_(True)
            else:
                torch.manual_seed(seed + ADAPTER_SEED_OFFSET)
                decoder.fc2 = ResidualReadout(fc2, ADAPTER_HIDDEN_DIM)
    finally:
        torch.set_rng_state(rng_state)
    return model.train()

def midpoint(pre_state: Mapping[str, Any], adapted_state: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute 0.5*(pre + adapted) on float/complex tensors; require equal non-float buffers."""
    if not isinstance(pre_state, Mapping) or not pre_state or not isinstance(adapted_state, Mapping) or not adapted_state:
        raise ValueError("pre_state and adapted_state must be non-empty mappings")
    if set(pre_state.keys()) != set(adapted_state.keys()):
        raise ValueError("pre_state and adapted_state must have identical key sets")
    out: Dict[str, Any] = {}
    for k in pre_state:
        ra, rb = pre_state[k], adapted_state[k]
        if not isinstance(k, str) or not isinstance(ra, torch.Tensor) or not isinstance(rb, torch.Tensor):
            raise ValueError(f"State dict entry {k!r} must map str -> torch.Tensor")
        a, b = ra.detach().cpu(), rb.detach().cpu()
        if a.shape != b.shape or a.dtype != b.dtype or not _is_finite(a) or not _is_finite(b):
            raise ValueError(f"Invalid shape/dtype/finiteness on {k!r}")
        if a.is_floating_point() or a.is_complex():
            mid = (0.5 * (a + b)).to(dtype=a.dtype)
            if not _is_finite(mid):
                raise ValueError(f"Non-finite midpoint output on {k!r}")
            out[k] = mid
        else:
            if not torch.equal(a, b):
                raise ValueError(f"Non-floating buffer mismatch on {k!r}")
            out[k] = a.clone()
    return out

__all__ = ["ADAPTER_HIDDEN_DIM", "ADAPTER_SEED_OFFSET", "MODES", "ResidualReadout", "build_model", "count_parameters", "midpoint"]
