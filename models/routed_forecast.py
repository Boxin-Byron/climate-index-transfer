"""Cross-fitted physical state forecasts and regime-routed forecast gate.

Provides leakage-free cross-fitted 10-state XRO ``[full, cut]`` seasonal
Niño3.4 forecasts, frozen-operator dev/test evaluation, and the 4-expert
convex routing gate (`Gate`) over ``[neural, full, cut, zero]``.
"""

import math
from typing import Tuple

import numpy as np
import torch
from torch import nn

from models.recharge import (
    N_FEATURES, N_HARMONICS, N_MONTHS, N_SEASONAL_LEADS, N_STATES,
    _active_equation_columns, _build_equation_features, _harmonic_basis,
    _validate_origin, _validate_real_array, fit_operator, forecast, seasonal,
)

N_INPUT_FRAMES = 3
N_GATE_FEATURES = 13
N_GATE_HIDDEN = 12
N_GATE_EXPERTS = 4
VALID_GATE_VARIANTS = ("static", "calendar", "dual", "full_only", "cut_only", "shrink")

__all__ = ["crossfit_states", "frozen_states", "Gate"]


def _cut_operator(coeff_full: np.ndarray) -> np.ndarray:
    """Zero bidirectional linear couplings between [T, H] and states 2..9."""
    coeff_cut = coeff_full.copy()
    coeff_cut[:, :2, 2:N_STATES] = 0.0
    coeff_cut[:, 2:N_STATES, :2] = 0.0
    return coeff_cut


def _fit_xro_masked(series_f64: np.ndarray, allowed_t: np.ndarray) -> np.ndarray:
    """Fit 10-state XRO coefficients using only allowed transitions t -> t + 1."""
    t_idx = np.asarray(allowed_t, dtype=np.intp)
    x_curr = series_f64[t_idx]
    x_next = series_f64[t_idx + 1]
    n_steps = int(t_idx.shape[0])

    m_t = (t_idx % N_MONTHS).astype(np.float64)
    basis_train = _harmonic_basis(2.0 * np.pi * (m_t + 0.5) / float(N_MONTHS))
    basis_eval = _harmonic_basis(
        2.0 * np.pi * np.arange(N_MONTHS, dtype=np.float64) / float(N_MONTHS)
    )

    eq_cols = _active_equation_columns("xro")
    coeff = np.zeros((N_MONTHS, N_STATES, N_FEATURES), dtype=np.float64)

    for eq, cols in eq_cols.items():
        n_active = len(cols)
        n_params = n_active * N_HARMONICS
        if n_steps < n_params:
            raise ValueError(f"Insufficient transitions ({n_steps}) for eq {eq} ({n_params} params).")

        with np.errstate(over="ignore", invalid="ignore"):
            y_eq = float(N_MONTHS) * (x_next[:, eq] - x_curr[:, eq])
        if not np.all(np.isfinite(y_eq)):
            raise ValueError(f"Non-finite tendency target for equation {eq}.")

        features = _build_equation_features(x_curr, cols)
        if not np.all(np.isfinite(features)):
            raise ValueError(f"Non-finite feature value for equation {eq}.")

        with np.errstate(over="ignore", invalid="ignore"):
            design = (features[:, :, np.newaxis] * basis_train[:, np.newaxis, :]).reshape(
                n_steps, n_params
            )
        if not np.all(np.isfinite(design)):
            raise ValueError(f"Non-finite design matrix for equation {eq}.")

        beta, _, rank, _ = np.linalg.lstsq(design, y_eq, rcond=None)
        if int(rank) < n_params:
            raise ValueError(f"Rank-deficient design for eq {eq}: rank {int(rank)} < {n_params}.")
        if not np.all(np.isfinite(beta)):
            raise ValueError(f"Non-finite regression solution for equation {eq}.")

        beta_mat = beta.reshape(n_active, N_HARMONICS)
        with np.errstate(over="ignore", invalid="ignore"):
            monthly_vals = basis_eval @ beta_mat.T
        if not np.all(np.isfinite(monthly_vals)):
            raise ValueError(f"Non-finite monthly coefficients for equation {eq}.")

        for feat_idx, col_idx in enumerate(cols):
            coeff[:, eq, col_idx] = monthly_vals[:, feat_idx]

    return coeff


def _pair_seasonal(
    coeff_full: np.ndarray, initial: np.ndarray, origins: np.ndarray
) -> np.ndarray:
    """Integrate ``full`` and ``cut`` operators and stack seasonal Niño3.4 ``(n, 22, 2)``."""
    coeff_cut = _cut_operator(coeff_full)
    full_seas = seasonal(forecast(coeff_full, initial, origins))
    cut_seas = seasonal(forecast(coeff_cut, initial, origins))
    return np.stack((full_seas, cut_seas), axis=-1)


def crossfit_states(
    series: np.ndarray, origins: np.ndarray, folds: int = 10
) -> np.ndarray:
    """Compute leakage-free cross-fitted ``[full, cut]`` seasonal XRO forecasts.

    Returns ``np.float32`` array of shape ``(len(origins), 22, 2)``.
    """
    series_f64 = _validate_real_array(series, name="series", ndim=2)
    if series_f64.shape[1] != N_STATES:
        raise ValueError(f"series must have {N_STATES} columns, got {series_f64.shape}.")
    n_time = int(series_f64.shape[0])
    if n_time < 4:
        raise ValueError(f"series must have at least 4 time steps, got {n_time}.")

    raw_origins = np.asarray(origins)
    if raw_origins.dtype == np.bool_ or not np.issubdtype(raw_origins.dtype, np.integer):
        raise ValueError(f"origins must be integer (non-bool), got {raw_origins.dtype!r}.")
    if raw_origins.ndim != 1 or raw_origins.shape[0] < 1:
        raise ValueError(f"origins must be non-empty 1D, got shape {raw_origins.shape}.")
    if bool(np.any(raw_origins < 2)) or bool(np.any(raw_origins > n_time - 2)):
        raise ValueError(f"origins must lie within [2, {n_time - 2}].")
    orig_idx = raw_origins.astype(np.intp, copy=False)
    n_origins = int(orig_idx.shape[0])
    if n_origins > 1 and not bool(np.all(np.diff(orig_idx) == 1)):
        raise ValueError("origins must be strictly ascending and contiguous (step 1).")

    if isinstance(folds, (bool, np.bool_)) or not isinstance(folds, (int, np.integer)):
        raise ValueError(f"folds must be a positive integer (non-bool), got {folds!r}.")
    n_folds = int(folds)
    if n_folds < 1:
        raise ValueError(f"folds must be >= 1, got {n_folds}.")

    all_t = np.arange(n_time - 1, dtype=np.intp)
    out = np.empty((n_origins, N_SEASONAL_LEADS, 2), dtype=np.float32)

    pos = 0
    for block_origins in np.array_split(orig_idx, n_folds):
        if block_origins.size == 0:
            continue
        lo = int(block_origins[0]) - 2
        hi = int(block_origins[-1]) + 24
        allowed_t = all_t[(all_t + 1 < lo) | (all_t > hi)]
        coeff_full = _fit_xro_masked(series_f64, allowed_t)
        block_out = _pair_seasonal(coeff_full, series_f64[block_origins], block_origins)
        end = pos + int(block_origins.size)
        out[pos:end] = block_out
        pos = end

    return out


def frozen_states(
    series: np.ndarray, initial: np.ndarray, origins: np.ndarray
) -> np.ndarray:
    """Fit a single XRO operator on ``series`` and forecast ``[full, cut]`` pairs.

    Returns ``np.float32`` array of shape ``(len(origins), 22, 2)``.
    """
    coeff_full = fit_operator(series, variant="xro")
    initial_f64 = _validate_real_array(initial, name="initial", ndim=2)
    if initial_f64.shape[1] != N_STATES:
        raise ValueError(f"initial must have shape (n, {N_STATES}), got {initial_f64.shape}.")
    batch_size = int(initial_f64.shape[0])
    _validate_origin(origins, batch_size=batch_size)
    if batch_size == 0:
        return np.empty((0, N_SEASONAL_LEADS, 2), dtype=np.float32)
    return _pair_seasonal(coeff_full, initial_f64, origins)


def _sin_cos_harmonics(phase: torch.Tensor) -> torch.Tensor:
    """Return ``[sin(phase), cos(phase), sin(2*phase), cos(2*phase)]``."""
    two_phase = 2.0 * phase
    return torch.stack(
        (torch.sin(phase), torch.cos(phase), torch.sin(two_phase), torch.cos(two_phase)),
        dim=-1,
    )


def _validate_float_tensor(
    tensor: torch.Tensor, name: str, tail_shape: Tuple[int, ...]
) -> int:
    """Validate floating-point tensor shape ``(B, *tail_shape)`` and return ``B``."""
    if not isinstance(tensor, torch.Tensor) or not torch.is_floating_point(tensor):
        raise ValueError(f"{name} must be a floating-point torch.Tensor.")
    if tensor.ndim != 1 + len(tail_shape) or tuple(tensor.shape[1:]) != tail_shape:
        raise ValueError(f"{name} must have shape (B, {tail_shape}), got {tuple(tensor.shape)}.")
    return int(tensor.shape[0])


class Gate(nn.Module):
    """Convex 4-expert routing gate over ``[neural, full, cut, zero]``."""

    def __init__(self, variant: str) -> None:
        super().__init__()
        if not isinstance(variant, str) or variant not in VALID_GATE_VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {VALID_GATE_VARIANTS!r}.")
        self.variant = variant
        self._use_full = variant not in ("cut_only", "shrink")
        self._use_cut = variant not in ("full_only", "shrink")

        self.fc1 = nn.Linear(N_GATE_FEATURES, N_GATE_HIDDEN)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(N_GATE_HIDDEN, N_GATE_EXPERTS)
        with torch.no_grad():
            self.fc2.weight.zero_()
            self.fc2.bias.copy_(torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=self.fc2.bias.dtype))

        self.register_buffer("_leads", torch.arange(2, 2 + N_SEASONAL_LEADS, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "_logit_mask",
            torch.tensor([False, not self._use_full, not self._use_cut, False], dtype=torch.bool),
            persistent=False,
        )

    def _build_features(
        self, batch_size: int, origin: torch.Tensor, states: torch.Tensor
    ) -> torch.Tensor:
        dtype = self.fc1.weight.dtype
        device = self.fc1.weight.device
        if self.variant == "static":
            return torch.zeros((batch_size, N_SEASONAL_LEADS, N_GATE_FEATURES), dtype=dtype, device=device)

        leads = self._leads
        lead_feat = ((leads.to(dtype=dtype) - 12.5) / 10.5).view(1, N_SEASONAL_LEADS, 1).expand(
            batch_size, N_SEASONAL_LEADS, 1
        )
        scale = 2.0 * math.pi / float(N_MONTHS)
        orig_mod = torch.remainder(origin, N_MONTHS).to(device=device, dtype=dtype)
        orig_phase = _sin_cos_harmonics(scale * orig_mod).unsqueeze(1).expand(batch_size, N_SEASONAL_LEADS, 4)

        tgt_mod = torch.remainder(
            origin[:, None] + leads.to(device=origin.device)[None, :], N_MONTHS
        ).to(device=device, dtype=dtype)
        tgt_phase = _sin_cos_harmonics(scale * tgt_mod)

        if self.variant == "calendar":
            state_feat = torch.zeros((batch_size, N_SEASONAL_LEADS, 4), dtype=dtype, device=device)
        else:
            t_last = states[:, -1, 0].to(device=device, dtype=dtype)
            h_last = states[:, -1, 1].to(device=device, dtype=dtype)
            dt = t_last - states[:, 0, 0].to(device=device, dtype=dtype)
            dh = h_last - states[:, 0, 1].to(device=device, dtype=dtype)
            state_feat = torch.stack((t_last, h_last, dt, dh), dim=-1).unsqueeze(1).expand(
                batch_size, N_SEASONAL_LEADS, 4
            )

        return torch.cat((lead_feat, orig_phase, tgt_phase, state_feat), dim=-1)

    def forward(
        self,
        ocean: torch.Tensor,
        physical: torch.Tensor,
        origin: torch.Tensor,
        states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return convex routed forecast ``yhat[B, 22]`` and ``weights[B, 22, 4]``."""
        batch_size = _validate_float_tensor(ocean, "ocean", (N_SEASONAL_LEADS,))
        phys_b = _validate_float_tensor(physical, "physical", (N_SEASONAL_LEADS, 2))
        states_b = _validate_float_tensor(states, "states", (N_INPUT_FRAMES, N_STATES))

        if not isinstance(origin, torch.Tensor) or origin.dtype != torch.int64:
            raise ValueError("origin must be a torch.int64 tensor.")
        if origin.ndim != 1:
            raise ValueError(f"origin must be 1D, got shape {tuple(origin.shape)}.")
        if phys_b != batch_size or states_b != batch_size or origin.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch: ocean={batch_size}, physical={phys_b}, "
                f"origin={origin.shape[0]}, states={states_b}."
            )

        features = self._build_features(batch_size, origin, states)
        logits = self.fc2(self.act(self.fc1(features)))
        if not (self._use_full and self._use_cut):
            logits = logits.masked_fill(self._logit_mask, float("-inf"))
        w = torch.softmax(logits, dim=-1).to(device=ocean.device, dtype=ocean.dtype)

        yhat = w[:, :, 0] * ocean
        if self._use_full:
            yhat = yhat + w[:, :, 1] * physical[:, :, 0].to(device=ocean.device, dtype=ocean.dtype)
        if self._use_cut:
            yhat = yhat + w[:, :, 2] * physical[:, :, 1].to(device=ocean.device, dtype=ocean.dtype)
        return yhat, w
