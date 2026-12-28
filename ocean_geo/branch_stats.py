"""Equal-cell branch diagnostics for frozen geographic-model predictions."""

from __future__ import annotations

import numpy as np

# Keep this module NumPy-only; the test checks the order against attribution.py.
MODELS = ("A", "B", "C")
SEEDS = (42, 43, 44, 45, 46)
PATHS = (
    "local",
    "second",
    "local_physical",
    "local_learned",
    "second_physical",
    "second_learned",
    "local_conditional",
    "second_conditional",
)
SHIFTS = (5, -5, 11, -11)
BANDS = ((2, 6), (7, 12), (13, 23), (2, 23))
YEARS, SEASONS, LEADS = 23, tuple(range(1, 13)), tuple(range(2, 24))
GRID = (len(SEASONS), len(LEADS))
CELL_COUNT = len(SEASONS) * len(LEADS)
METRICS = ("change_rms", "delta_rmse", "delta_r", "normal_rmse", "normal_r")


def bootstrap_indices(draws):
    """One common year index for every model, cell, intervention and shift."""
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Expected a positive bootstrap draw count")
    rng = np.random.default_rng(20261228)
    starts = rng.integers(0, YEARS, size=(draws, (YEARS + 2) // 3))
    return ((starts[..., None] + np.arange(3)) % YEARS).reshape(draws, -1)[:, :YEARS]


def _weights(indices):
    return (indices[..., None] == np.arange(YEARS)).sum(axis=1) / float(YEARS)


def _moment(weights, x):
    # Explicit non-BLAS contraction to keep bootstrap arithmetic single-threaded.
    return np.einsum("dy,yc->dc", weights, x, optimize=False)


def _rmse(x, y):
    return np.sqrt(np.mean((x - y) ** 2, axis=0))


def _correlation(x, y):
    # Subtract a first-year origin so even non-binary constant values are exact zeros.
    xc, yc = x - x[0], y - y[0]
    xc -= xc.mean(axis=0)
    yc -= yc.mean(axis=0)
    den = np.sqrt((xc * xc).mean(axis=0)) * np.sqrt((yc * yc).mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip((xc * yc).mean(axis=0) / den, -1, 1)


def _direct_correlations(weights, x, y, draw, cell):
    """Recenter near-degenerate resamples on one of their actually sampled years."""
    result = np.empty(len(draw))
    for start in range(0, len(draw), 4096):
        sl = slice(start, start + 4096)
        w = weights[draw[sl]]
        first = np.argmax(w > 0, axis=1)
        xc, yc = x[:, cell[sl]].T, y[:, cell[sl]].T
        xc -= xc[np.arange(len(w)), first, None]
        yc -= yc[np.arange(len(w)), first, None]
        xc -= np.sum(w * xc, axis=1, keepdims=True)
        yc -= np.sum(w * yc, axis=1, keepdims=True)
        den = np.sqrt(np.sum(w * xc * xc, axis=1)) * np.sqrt(np.sum(w * yc * yc, axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            result[sl] = np.clip(np.sum(w * xc * yc, axis=1) / den, -1, 1)
    return result


def _bootstrap_scores(x, y, weights):
    """Score weighted yearly moments, retaining undefined Pearson correlations."""
    rmse = np.sqrt(_moment(weights, (x - y) ** 2))
    r = np.full(rmse.shape, np.nan)
    varying = np.any(x != x[0], axis=0) & np.any(y != y[0], axis=0)
    if not varying.any():
        return rmse, r
    x, y = x[:, varying], y[:, varying]
    xc, yc = x - x[0], y - y[0]
    mx, my = _moment(weights, xc), _moment(weights, yc)
    xx, yy = _moment(weights, xc * xc), _moment(weights, yc * yc)
    vx, vy = xx - mx * mx, yy - my * my
    cov = _moment(weights, xc * yc) - mx * my
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.clip(cov / (np.sqrt(vx) * np.sqrt(vy)), -1, 1)
    # Moment subtraction can lose all significant digits when the sampled years
    # are nearly constant. Recompute those pairs by direct centering, including
    # the case where a variable is constant only on the sampled years.
    tol = 64 * np.finfo(np.float64).eps
    draw, cell = np.nonzero((vx <= tol * xx) | (vy <= tol * yy))
    score[draw, cell] = _direct_correlations(weights, x, y, draw, cell)
    r[:, varying] = score
    return rmse, r


def _validate(arrays):
    shapes = {
        "truth": (YEARS,) + GRID,
        "forecast": (len(MODELS), len(SEEDS), YEARS) + GRID,
        "interventions": (len(MODELS), len(SEEDS), len(PATHS), len(SHIFTS), YEARS) + GRID,
    }
    out = []
    for key, shape in shapes.items():
        value = np.asarray(arrays[key], dtype=np.float64)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid branch statistic array: {key}")
        out.append(value.reshape(shape[:-2] + (CELL_COUNT,)))
    return out


def _band_cells(band):
    lo, hi = band
    leads = np.tile(LEADS, len(SEASONS))
    return (leads >= lo) & (leads <= hi)


def _aggregate(scores, mask):
    row = {name: float(scores[name][mask].mean()) for name in METRICS}
    row.update(
        n_cells=int(mask.sum()), n_undefined_r_cells=int((~np.isfinite(scores["delta_r"][mask])).sum())
    )
    return row


def _interval(values, tail=0.025):
    # Undefined whole-band draws are explicitly counted, never made into
    # apparently meaningful partial-band means. Percentiles use finite draws.
    valid = np.isfinite(values)
    missing = int((~valid).sum())
    if not valid.any():
        return float("nan"), float("nan"), missing
    lo, hi = np.percentile(values[valid], [100 * tail, 100 * (1 - tail)])
    return float(lo), float(hi), missing


def tables(arrays, draws=10000):
    """Average five seeded forecasts, then score each shift/cell/year combination.

    Array axes follow (model, seed, path, shift, year, season, lead), with
    absent axes omitted from the normal forecasts and targets. Return only
    per-cell and per-band aggregate statistics, never annual predictions.
    """
    y, member_forecast, member_interventions = _validate(arrays)
    weights = _weights(bootstrap_indices(draws))
    masks = {f"{lo}-{hi}": _band_cells((lo, hi)) for lo, hi in BANDS}
    leave = [np.arange(len(SEEDS)) != i for i in range(len(SEEDS))]
    effects, shifts, cells = [], [], []

    for mi, model in enumerate(MODELS):
        members = member_forecast[mi]
        normal = members.mean(axis=0)
        normal_rmse, normal_r = _rmse(normal, y), _correlation(normal, y)
        normal_boot_rmse, normal_boot_r = _bootstrap_scores(normal, y, weights)
        leave_normal = np.stack([_rmse(members[mask].mean(axis=0), y) for mask in leave])
        for pi, path in enumerate(PATHS):
            changed_members = member_interventions[mi, :, pi]
            changed = changed_members.mean(axis=0)
            point_shifts = []
            boot_change_rms = np.zeros_like(normal_boot_rmse)
            boot_delta_rmse = np.zeros_like(normal_boot_rmse)
            boot_delta_r = np.zeros_like(normal_boot_r)
            leave_delta = np.zeros_like(leave_normal)
            for si in range(len(SHIFTS)):
                x = changed[si]
                point_shifts.append(
                    dict(
                        change_rms=_rmse(x, normal),
                        delta_rmse=_rmse(x, y) - normal_rmse,
                        delta_r=_correlation(x, y) - normal_r,
                        normal_rmse=normal_rmse,
                        normal_r=normal_r,
                    )
                )
                changed_boot_rmse, changed_boot_r = _bootstrap_scores(x, y, weights)
                boot_change_rms += np.sqrt(_moment(weights, (x - normal) ** 2)) / len(SHIFTS)
                boot_delta_rmse += (changed_boot_rmse - normal_boot_rmse) / len(SHIFTS)
                boot_delta_r += (changed_boot_r - normal_boot_r) / len(SHIFTS)
                for i, mask in enumerate(leave):
                    x_leave = changed_members[mask, si].mean(axis=0)
                    leave_delta[i] += (_rmse(x_leave, y) - leave_normal[i]) / len(SHIFTS)

            # For every cell, each shift has already been scored separately.
            # Ordinary means ensure that any undefined shift remains undefined.
            point = {name: np.mean([s[name] for s in point_shifts], axis=0) for name in METRICS}
            for i, (season, lead) in enumerate((s, l) for s in SEASONS for l in LEADS):
                cells.append(
                    dict(
                        model=model,
                        path=path,
                        season=season,
                        lead=lead,
                        **{name: float(point[name][i]) for name in METRICS},
                    )
                )
            for band, mask in masks.items():
                for shift, scores in zip(SHIFTS, point_shifts):
                    shifts.append(
                        dict(model=model, path=path, band=band, shift=shift, **_aggregate(scores, mask))
                    )
                # Equal weighting of grid cells after scoring and averaging shifts.
                change = boot_change_rms[:, mask].mean(axis=1)
                drmse = boot_delta_rmse[:, mask].mean(axis=1)
                dr = boot_delta_r[:, mask].mean(axis=1)
                change_lo, change_hi, change_missing = _interval(change)
                rmse_lo, rmse_hi, rmse_missing = _interval(drmse)
                r_lo, r_hi, r_missing = _interval(dr)
                blo, bhi = float("nan"), float("nan")
                if path in PATHS[:2]:
                    blo, bhi, _ = _interval(drmse, 0.05 / (2 * len(MODELS) * len(BANDS) * 2))
                omitted = leave_delta[:, mask].mean(axis=1)
                effects.append(
                    dict(
                        model=model,
                        path=path,
                        band=band,
                        **_aggregate(point, mask),
                        n_boot=int(draws),
                        change_rms_lo=change_lo,
                        change_rms_hi=change_hi,
                        delta_rmse_lo=rmse_lo,
                        delta_rmse_hi=rmse_hi,
                        delta_r_lo=r_lo,
                        delta_r_hi=r_hi,
                        n_undefined_change_rms_draws=change_missing,
                        n_undefined_rmse_draws=rmse_missing,
                        n_undefined_r_draws=r_missing,
                        delta_rmse_bonferroni_lo=blo,
                        delta_rmse_bonferroni_hi=bhi,
                        delta_rmse_leave_one_min=float(omitted.min()),
                        delta_rmse_leave_one_max=float(omitted.max()),
                    )
                )
    return dict(branch_effects=effects, branch_shifts=shifts, branch_cells=cells)
