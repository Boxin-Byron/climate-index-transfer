"""Model C with calendar- and state-conditioned lead cross-attention bias.

Only the readout's spatial attention logits change. E0 uses the calendar, E1
adds basin-scale thermal state, and E2 adds equatorial spatial contrasts.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ocean import models as ocean_models
from ocean.models import (
    PATCH_LAT,
    PATCH_LON,
    NUM_HEADS,
    LeadCrossAttention,
    OceanForecastNet,
    _validate_and_prepare,
)
from ocean_memory.controls import TRANSFER_MODES, _copy_module_state, set_transfer
from ocean_memory.models import PhysicalState

VALID_MODELS = ("C", "E0", "E1", "E2")
STATE_WIDTHS = {"E0": 1, "E1": 6, "E2": 10}


class RoutingCrossAttention(LeadCrossAttention):
    """Preserve C's initialized attention modules and add bounded logit routing."""

    def __init__(self, base: LeadCrossAttention, name: str) -> None:
        # Reuse the original attention's registered state without initializing any
        # random tensors. The incoming module is from a newly constructed C.
        nn.Module.__init__(self)
        self.d_model = base.d_model
        self.num_heads = base.num_heads
        self.head_dim = base.head_dim
        self.dropout = base.dropout
        _copy_module_state(base, self)
        self.variant = name
        self.physics = PhysicalState()
        self.W = nn.Parameter(torch.zeros(NUM_HEADS, 3, 6, STATE_WIDTHS[name]))

    def _maps(self, wet: torch.Tensor) -> torch.Tensor:
        """Three wet-area maps on 2x2 patches, before repeating across time."""
        # Reuse PhysicalState's exact H, west, east and central box definitions.
        area = torch.cat((self.physics.base_heat_area, self.physics.spatial_heat_area[:1]), dim=0)
        area = area[None] * wet[:, 1, None]
        totals = area.sum(dim=(-2, -1), keepdim=True)
        valid = totals > 0
        normalized = area / torch.where(valid, totals, 1.0)
        h, west, east, central = normalized.unbind(dim=1)
        vh, vw, ve, vc = valid.unbind(dim=1)
        maps = torch.stack((h, (west - east) * (vw & ve), (central - h) * (vc & vh)), dim=1)
        b = maps.shape[0]
        patches = maps.reshape(b, 3, PATCH_LAT, 2, PATCH_LON, 2).sum(dim=(3, 5)).flatten(2)
        scale = patches.abs().amax(dim=-1, keepdim=True)
        return patches / torch.where(scale > 0, scale, 1.0)

    def _calendar(self, month: torch.Tensor, leads: torch.Tensor) -> torch.Tensor:
        """Constant, normalized lead, target-center and origin annual phases."""
        target = (month[:, None] + leads[None]) % 12
        target = target.to(self.W.dtype) * (2.0 * math.pi / 12.0)
        origin = month[:, None].to(self.W.dtype) * (2.0 * math.pi / 12.0)
        lead = (leads.to(self.W.dtype) - 12.5) / 10.5
        return torch.stack(
            (
                torch.ones_like(target),
                lead[None].expand_as(target),
                target.sin(),
                target.cos(),
                origin.sin().expand_as(target),
                origin.cos().expand_as(target),
            ),
            dim=-1,
        )

    def _state(self, x: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
        """Dimensionless thermal terms from the three observed input frames."""
        one = x.new_ones(x.shape[0])
        if self.variant == "E0":
            return one[:, None]
        state = self.physics(x, wet, include_spatial=self.variant == "E2")
        surface = state["S0"].tanh()
        heat = state["H"].tanh()
        terms = [
            one,
            surface,
            heat,
            (2 * state["S0_trend"]).tanh(),
            (2 * state["H_trend"]).tanh(),
            surface * heat,
        ]
        if self.variant == "E2":
            terms.extend(
                (
                    state["west_minus_east"].tanh(),
                    state["t300_central_minus_H"].tanh(),
                    (2 * state["west_minus_east_trend"]).tanh(),
                    (2 * state["t300_central_minus_H_trend"]).tanh(),
                )
            )
        return torch.stack(terms, dim=-1)

    def logit_bias(
        self, x: torch.Tensor, month: torch.Tensor, wet: torch.Tensor, leads: torch.Tensor
    ) -> torch.Tensor:
        """Return finite physical bias on valid inputs, [B, head, lead, time*patch]."""
        maps = self._maps(wet)
        calendar = self._calendar(month, leads)
        state = self._state(x, wet)
        state_weights = torch.einsum("hpij,bj->bhpi", self.W, state)
        coefficient = torch.einsum("bhpi,bli->bhlp", state_weights, calendar)
        coefficient = (1.5 / math.sqrt(3.0)) * coefficient.tanh()
        patch_bias = torch.einsum("bhlp,bpk->bhlk", coefficient, maps)
        # C's memory is flattened in [time, latitude-patch, longitude-patch]
        # order, so every frame gets the same map in row-major patch order.
        return patch_bias.repeat(1, 1, 1, x.shape[1])

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        kv_valid: torch.Tensor,
        *,
        logit_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logit_bias is None:
            return super().forward(queries, memory, kv_valid)

        # This is C's LeadCrossAttention with one change: add the routing term
        # to scaled QK logits, using SDPA's floating-point attention mask.
        b, nq, d = queries.shape
        nk = memory.shape[1]
        has_valid = kv_valid.any(dim=-1, keepdim=True)
        safe_kv = (kv_valid | (~has_valid))[:, None, None, :]
        q = self.q_proj(self.q_norm(queries)).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm(memory)).reshape(b, nk, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        mask = logit_bias.masked_fill(~safe_kv, float("-inf"))
        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop_p)
        attn = attn.transpose(1, 2).reshape(b, nq, d)
        attn = self.out_drop(self.out_proj(attn)) * has_valid[:, :, None].to(dtype=queries.dtype)
        return queries + attn


class RoutingForecast(OceanForecastNet):
    """Model C's local/axial encoder and lead head with physical routing."""

    def __init__(self, name: str) -> None:
        super().__init__("C", 3)
        self.model_name = name
        self.cross_attn = RoutingCrossAttention(self.cross_attn, name)

    def logit_bias(self, x: torch.Tensor, month: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
        """Physical logits (before the original wet-token attention mask)."""
        clean, month_idx, wet_bool, _, _ = _validate_and_prepare(x, month, wet, self.months)
        return self.cross_attn.logit_bias(clean, month_idx, wet_bool, self.leads)

    def forward(
        self,
        x: torch.Tensor,
        month: torch.Tensor,
        wet: torch.Tensor,
        *,
        neutral: bool = False,
    ) -> torch.Tensor:
        if neutral:
            return super().forward(x, month, wet)
        clean, month_idx, wet_bool, wet_any, _ = _validate_and_prepare(x, month, wet, self.months)
        memory, kv_valid = self._encode_spacetime(clean, month_idx, wet_bool, wet_any)
        target_month = (month_idx[:, None] + self.leads[None, :]) % 12
        queries = self.lead_embed(self.lead_indices)[None, :, :] + self.target_month_embed(target_month)
        bias = self.cross_attn.logit_bias(clean, month_idx, wet_bool, self.leads)
        readout = self.cross_attn(queries, memory, kv_valid, logit_bias=bias)
        return self.head(self.out_norm(readout)).squeeze(-1).to(dtype=torch.float32)


def build(name: str, months: int = 3) -> nn.Module:
    """Build the unmodified C control, or a three-frame physical routing variant."""
    if not isinstance(name, str) or name not in VALID_MODELS:
        raise ValueError(f"Unknown model {name!r}; expected one of {VALID_MODELS}")
    if name == "C":
        return ocean_models.build(name, months=months)
    if type(months) is not int or months != 3:
        raise ValueError("E models require exactly three input months")
    return RoutingForecast(name)


__all__ = ["VALID_MODELS", "TRANSFER_MODES", "RoutingForecast", "build", "set_transfer"]
