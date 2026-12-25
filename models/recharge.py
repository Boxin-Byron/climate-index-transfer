"""Deterministic 10-state Extended Recharge Oscillator (XRO) model.

Implements the deterministic seasonal operator fitting, 24-month sub-monthly
Euler forecast integration, and 3-month rolling seasonal Niño3.4 index
following the 10-state XRO formulation of Zhao et al. (2024).

State vector ordering (all anomalies in deg C):
    0: Nino3.4 (T)
    1: Equatorial T300 (H)
    2: NPMM
    3: SPMM
    4: IOBW
    5: IOD
    6: SIOD
    7: NTA
    8: ATL3
    9: SASD
"""

from typing import Dict, Tuple

import numpy as np

N_MONTHS = 12
N_STATES = 10
N_FEATURES = 13
N_HARMONICS = 5
N_LEADS = 24
N_SUBSTEPS = 10
DT_SUBSTEP = 1.0 / (N_MONTHS * N_SUBSTEPS)
SEASONAL_WINDOW = 3
N_SEASONAL_LEADS = N_LEADS - SEASONAL_WINDOW + 1

VALID_VARIANTS = ("xro", "ro", "linear")
_LINEAR_COLS = tuple(range(N_STATES))

__all__ = ["fit_operator", "forecast", "seasonal"]


def _validate_real_array(
    arr: np.ndarray,
    name: str,
    ndim: int,
) -> np.ndarray:
    """Validate that `arr` is a real numeric, finite array with `ndim` axes."""
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not (
        np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
    ):
        raise ValueError(
            f"{name} must have a real numeric dtype, got {raw.dtype!r}."
        )
    if raw.ndim != ndim:
        raise ValueError(
            f"{name} must be {ndim}D, got {raw.ndim}D with shape {raw.shape}."
        )
    out = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values.")
    return out


def _validate_origin(origin: np.ndarray, batch_size: int) -> np.ndarray:
    """Validate 1D integer origin array and return 0-based calendar months 0..11."""
    raw = np.asarray(origin)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(
            f"origin must have an integer dtype (excluding bool), got {raw.dtype!r}."
        )
    if raw.ndim != 1:
        raise ValueError(
            f"origin must be 1D with shape ({batch_size},), got shape {raw.shape}."
        )
    if raw.shape[0] != batch_size:
        raise ValueError(
            f"origin length ({raw.shape[0]}) must match initial batch size ({batch_size})."
        )
    return np.remainder(raw, N_MONTHS).astype(np.intp, copy=False)


def _harmonic_basis(theta: np.ndarray) -> np.ndarray:
    """Evaluate 5 seasonal harmonics: [1, cos(t), sin(t), cos(2t), sin(2t)]."""
    phase = np.asarray(theta, dtype=np.float64)
    return np.column_stack(
        (
            np.ones_like(phase, dtype=np.float64),
            np.cos(phase),
            np.sin(phase),
            np.cos(2.0 * phase),
            np.sin(2.0 * phase),
        )
    )


def _active_equation_columns(variant: str) -> Dict[int, Tuple[int, ...]]:
    """Return active feature column indices for each fitted equation."""
    if variant == "xro":
        eq_cols: Dict[int, Tuple[int, ...]] = {
            eq: _LINEAR_COLS for eq in range(N_STATES)
        }
        eq_cols[0] = _LINEAR_COLS + (10, 11)
        eq_cols[5] = _LINEAR_COLS + (12,)
        return eq_cols
    if variant == "linear":
        return {eq: _LINEAR_COLS for eq in range(N_STATES)}
    if variant == "ro":
        return {
            0: (0, 1, 10, 11),
            1: (0, 1),
        }
    raise ValueError(
        f"Unsupported variant {variant!r}; expected one of {VALID_VARIANTS!r}."
    )


def _build_equation_features(
    x_curr: np.ndarray,
    cols: Tuple[int, ...],
) -> np.ndarray:
    """Construct active feature matrix for a single equation without touching unused columns."""
    feature_cols = []
    with np.errstate(over="ignore", invalid="ignore"):
        for col in cols:
            if col < N_STATES:
                feature_cols.append(x_curr[:, col])
            elif col == 10:
                feature_cols.append(x_curr[:, 0] * x_curr[:, 0])
            elif col == 11:
                feature_cols.append(x_curr[:, 0] * x_curr[:, 1])
            elif col == 12:
                feature_cols.append(x_curr[:, 5] * x_curr[:, 5])
            else:
                raise ValueError(f"Unsupported feature column index: {col}.")
    return np.column_stack(feature_cols)


def fit_operator(series: np.ndarray, variant: str = "xro") -> np.ndarray:
    """Fit monthly seasonal XRO/RO/linear deterministic operator coefficients.

    Parameters
    ----------
    series:
        Single training trajectory of shape ``(ntime, 10)``, starting in
        January (index 0 corresponds to calendar month 0), already in deg C
        anomalies.
    variant:
        One of ``"xro"``, ``"ro"``, or ``"linear"``.

    Returns
    -------
    np.ndarray
        Monthly operator array of dtype ``np.float64`` and shape ``(12, 10, 13)``.
    """
    if not isinstance(variant, str) or variant not in VALID_VARIANTS:
        raise ValueError(
            f"Unsupported variant {variant!r}; expected one of {VALID_VARIANTS!r}."
        )

    series_f64 = _validate_real_array(series, name="series", ndim=2)
    if series_f64.shape[1] != N_STATES:
        raise ValueError(
            f"series must have {N_STATES} state columns, got shape {series_f64.shape}."
        )
    n_time = series_f64.shape[0]
    if n_time < 2:
        raise ValueError(
            f"series must have at least 2 time steps, got {n_time}."
        )

    x_curr = series_f64[:-1]
    x_next = series_f64[1:]
    n_steps = x_curr.shape[0]

    m_t = np.arange(n_steps, dtype=np.float64) % float(N_MONTHS)
    theta_train = 2.0 * np.pi * (m_t + 0.5) / float(N_MONTHS)
    basis_train = _harmonic_basis(theta_train)

    theta_eval = 2.0 * np.pi * np.arange(N_MONTHS, dtype=np.float64) / float(N_MONTHS)
    basis_eval = _harmonic_basis(theta_eval)

    eq_cols = _active_equation_columns(variant)
    coeff = np.zeros((N_MONTHS, N_STATES, N_FEATURES), dtype=np.float64)

    for eq, cols in eq_cols.items():
        n_active = len(cols)
        n_params = n_active * N_HARMONICS
        if n_steps < n_params:
            raise ValueError(
                f"Insufficient time steps ({n_steps}) to fit equation {eq} "
                f"with {n_params} parameters for variant {variant!r}."
            )

        with np.errstate(over="ignore", invalid="ignore"):
            y_eq = float(N_MONTHS) * (x_next[:, eq] - x_curr[:, eq])
        if not np.all(np.isfinite(y_eq)):
            raise ValueError(
                f"Non-finite tendency target encountered while fitting equation {eq}."
            )

        features = _build_equation_features(x_curr, cols)
        if not np.all(np.isfinite(features)):
            raise ValueError(
                f"Non-finite feature value encountered while fitting equation {eq}."
            )

        with np.errstate(over="ignore", invalid="ignore"):
            design = (
                features[:, :, np.newaxis] * basis_train[:, np.newaxis, :]
            ).reshape(n_steps, n_params)
        if not np.all(np.isfinite(design)):
            raise ValueError(
                f"Non-finite design matrix encountered while fitting equation {eq}."
            )

        beta, _, rank, _ = np.linalg.lstsq(design, y_eq, rcond=None)
        if int(rank) < n_params:
            raise ValueError(
                f"Rank-deficient design matrix for equation {eq} "
                f"(variant {variant!r}): rank {int(rank)} < {n_params}."
            )
        if not np.all(np.isfinite(beta)):
            raise ValueError(
                f"Non-finite regression solution for equation {eq}."
            )

        beta_mat = beta.reshape(n_active, N_HARMONICS)
        with np.errstate(over="ignore", invalid="ignore"):
            monthly_vals = basis_eval @ beta_mat.T
        if not np.all(np.isfinite(monthly_vals)):
            raise ValueError(
                f"Non-finite evaluated monthly coefficients for equation {eq}."
            )

        for feat_idx, col_idx in enumerate(cols):
            coeff[:, eq, col_idx] = monthly_vals[:, feat_idx]

    return coeff


def forecast(
    coeff: np.ndarray,
    initial: np.ndarray,
    origin: np.ndarray,
) -> np.ndarray:
    """Integrate deterministic 24-month forecasts with 10 Euler substeps/month.

    Parameters
    ----------
    coeff:
        Monthly operator coefficients of shape ``(12, 10, 13)``.
    initial:
        Initial states of shape ``(batch, 10)``.
    origin:
        0-based integer origin month indices of shape ``(batch,)`` (0 = Jan).

    Returns
    -------
    np.ndarray
        Monthly-mean forecast trajectories of dtype ``np.float64`` and shape
        ``(batch, 24, 10)`` covering physical leads 1..24.
    """
    coeff_f64 = _validate_real_array(coeff, name="coeff", ndim=3)
    if coeff_f64.shape != (N_MONTHS, N_STATES, N_FEATURES):
        raise ValueError(
            f"coeff must have shape {(N_MONTHS, N_STATES, N_FEATURES)}, "
            f"got {coeff_f64.shape}."
        )

    initial_f64 = _validate_real_array(initial, name="initial", ndim=2)
    if initial_f64.shape[1] != N_STATES:
        raise ValueError(
            f"initial must have shape (batch, {N_STATES}), got {initial_f64.shape}."
        )

    batch_size = initial_f64.shape[0]
    m0 = _validate_origin(origin, batch_size=batch_size)

    out = np.empty((batch_size, N_LEADS, N_STATES), dtype=np.float64)
    if batch_size == 0:
        return out

    linear_op_t = np.ascontiguousarray(
        np.swapaxes(coeff_f64[:, :, :N_STATES], 1, 2)
    )
    has_nl_col = np.any(coeff_f64[:, :, N_STATES:] != 0.0, axis=1)

    for month_start in range(N_MONTHS):
        idx = np.flatnonzero(m0 == month_start)
        if idx.size == 0:
            continue

        x = initial_f64[idx].copy()
        group_out = np.empty((idx.size, N_LEADS, N_STATES), dtype=np.float64)

        for lead_idx in range(N_LEADS):
            m = (month_start + lead_idx) % N_MONTHS
            lin_t = linear_op_t[m]
            use_c10 = bool(has_nl_col[m, 0])
            use_c11 = bool(has_nl_col[m, 1])
            use_c12 = bool(has_nl_col[m, 2])
            c10 = coeff_f64[m, :, 10]
            c11 = coeff_f64[m, :, 11]
            c12 = coeff_f64[m, :, 12]

            month_sum = np.zeros_like(x)
            for _ in range(N_SUBSTEPS):
                with np.errstate(over="ignore", invalid="ignore"):
                    dx_dt = x @ lin_t
                    if use_c10:
                        t_sq = x[:, 0] * x[:, 0]
                        if not np.all(np.isfinite(t_sq)):
                            raise ValueError(
                                "Non-finite T^2 term encountered during forecast integration."
                            )
                        dx_dt = dx_dt + np.outer(t_sq, c10)
                    if use_c11:
                        t_h = x[:, 0] * x[:, 1]
                        if not np.all(np.isfinite(t_h)):
                            raise ValueError(
                                "Non-finite T*H term encountered during forecast integration."
                            )
                        dx_dt = dx_dt + np.outer(t_h, c11)
                    if use_c12:
                        iod_sq = x[:, 5] * x[:, 5]
                        if not np.all(np.isfinite(iod_sq)):
                            raise ValueError(
                                "Non-finite IOD^2 term encountered during forecast integration."
                            )
                        dx_dt = dx_dt + np.outer(iod_sq, c12)

                    if not np.all(np.isfinite(dx_dt)):
                        raise ValueError(
                            "Non-finite tendency encountered during forecast integration."
                        )

                    x = x + DT_SUBSTEP * dx_dt
                    if not np.all(np.isfinite(x)):
                        raise ValueError(
                            "Non-finite state encountered during forecast integration."
                        )

                    month_sum = month_sum + x
                    if not np.all(np.isfinite(month_sum)):
                        raise ValueError(
                            "Non-finite monthly accumulator encountered during forecast integration."
                        )

            with np.errstate(over="ignore", invalid="ignore"):
                month_mean = month_sum / float(N_SUBSTEPS)
            if not np.all(np.isfinite(month_mean)):
                raise ValueError(
                    "Non-finite monthly mean encountered during forecast integration."
                )

            group_out[:, lead_idx, :] = month_mean

        out[idx] = group_out

    return out


def seasonal(trajectory: np.ndarray) -> np.ndarray:
    """Compute 3-month rolling seasonal Niño3.4 mean (leads L2..L23).

    Parameters
    ----------
    trajectory:
        Forecast trajectories of shape ``(batch, 24, 10)``.

    Returns
    -------
    np.ndarray
        Seasonal Niño3.4 array of dtype ``np.float32`` and shape ``(batch, 22)``.
    """
    traj_f64 = _validate_real_array(trajectory, name="trajectory", ndim=3)
    if traj_f64.shape[1:] != (N_LEADS, N_STATES):
        raise ValueError(
            f"trajectory must have shape (batch, {N_LEADS}, {N_STATES}), "
            f"got {traj_f64.shape}."
        )

    batch_size = traj_f64.shape[0]
    if batch_size == 0:
        return np.empty((0, N_SEASONAL_LEADS), dtype=np.float32)

    nino34 = traj_f64[:, :, 0]
    with np.errstate(over="ignore", invalid="ignore"):
        rolling_f64 = (nino34[:, :-2] + nino34[:, 1:-1] + nino34[:, 2:]) / 3.0
    if not np.all(np.isfinite(rolling_f64)):
        raise ValueError(
            "Non-finite value encountered while computing seasonal mean."
        )

    with np.errstate(over="ignore", invalid="ignore"):
        out_f32 = rolling_f64.astype(np.float32)
    if not np.all(np.isfinite(out_f32)):
        raise ValueError(
            "Float32 overflow encountered when casting seasonal mean."
        )
    return out_f32
