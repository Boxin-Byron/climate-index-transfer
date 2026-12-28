"""Equal-cell skill and paired temporal uncertainty for the frozen geographic forecasts."""

from __future__ import annotations

import itertools

import numpy as np

from ocean_geo import branch_stats as bs


MODELS = ("A", "B", "C")
SEASONS = tuple(range(1, 13))
LEADS = tuple(range(2, 24))
BANDS = ((2, 6), (7, 12), (13, 23), (2, 23), (8, 19), (13, 18), (19, 23))
GRID = (len(SEASONS), len(LEADS))
METRICS = ("r", "rmse", "bias", "sd_ratio", "mse", "bias2", "amplitude", "unexplained")
EXTRA = ("mean_seed_rmse", "ensemble_gain", "seed_error_corr", "fit_rmse")


def _validated(arrays):
    shape = {
        "truth": (23,) + GRID,
        "persistence": (23,) + GRID,
        "forecast": (3, 5, 23) + GRID,
        "source": (3, 5, 23) + GRID,
        "previous": (3, 5, 23) + GRID,
        "fit_pred": (3, 5, 70) + GRID,
        "fit_truth": (70,) + GRID,
    }
    result = {}
    for name, expected in shape.items():
        value = np.asarray(arrays[name], dtype=np.float64)
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(f"Invalid skill array: {name}")
        result[name] = value
    return result


def _metrics(x, y):
    error = x - y
    r = bs._correlation(x, y)
    bias = error.mean(axis=0)
    mse = (error * error).mean(axis=0)
    sd_x, sd_y = (np.std(a - a[0], axis=0) for a in (x, y))
    ratio = np.divide(sd_x, sd_y, out=np.full_like(sd_x, np.nan), where=sd_y > 0)
    # Same Murphy decomposition as the preceding development audit. A constant
    # forecast or target has zero covariance, even though its Pearson r is undefined.
    effective = np.where(np.isfinite(r), r, 0.0)
    bias2 = bias**2
    amplitude = (sd_x - effective * sd_y) ** 2
    unexplained = sd_y**2 * (1 - effective**2)
    if not np.isfinite(mse).all() or not np.allclose(
        bias2 + amplitude + unexplained, mse, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("Skill MSE decomposition does not close")
    return dict(
        r=r,
        rmse=np.sqrt(mse),
        bias=bias,
        sd_ratio=ratio,
        mse=mse,
        bias2=bias2,
        amplitude=amplitude,
        unexplained=unexplained,
    )


def _members(x, y, fit, fit_truth, rmse):
    errors = x - y
    mean_seed_rmse = np.sqrt((errors**2).mean(axis=1)).mean(axis=0)
    error_corr = np.mean(
        [bs._correlation(errors[i], errors[j]) for i, j in itertools.combinations(range(5), 2)], axis=0
    )
    return dict(
        mean_seed_rmse=mean_seed_rmse,
        ensemble_gain=mean_seed_rmse - rmse,
        seed_error_corr=error_corr,
        fit_rmse=bs._rmse(fit.mean(axis=0), fit_truth),
    )


def _aggregate(metrics, selection):
    selected_r = metrics["r"][selection]
    return dict(
        **{name: float(metrics[name][selection].mean()) for name in METRICS},
        n_cells=int(selected_r.size),
        n_undefined_r=int((~np.isfinite(selected_r)).sum()),
    )


def _band_slice(band):
    return slice(band[0] - LEADS[0], band[1] - LEADS[0] + 1)


def _band_name(band):
    return f"{band[0]}-{band[1]}"


def _bootstrap_bands(forecast, truth, weights):
    rmse, r = bs._bootstrap_scores(forecast.reshape(23, -1), truth.reshape(23, -1), weights)
    rmse, r = rmse.reshape((-1,) + GRID), r.reshape((-1,) + GRID)
    scores = {}
    for band in BANDS:
        span = _band_slice(band)
        scores[band] = dict(r=r[..., span].mean(axis=(1, 2)), rmse=rmse[..., span].mean(axis=(1, 2)))
    return scores


def _counts(a, b, span):
    ar, br = a["r"][:, span], b["r"][:, span]
    ae, be = a["rmse"][:, span], b["rmse"][:, span]
    result = {}
    for label, axis in (("cell", None), ("lead", 0), ("season", 1)):
        if axis is None:
            ma, mb, ea, eb = ar, br, ae, be
        else:
            ma, mb, ea, eb = (v.mean(axis=axis) for v in (ar, br, ae, be))
        rw = np.isfinite(ma) & np.isfinite(mb) & (ma > mb)
        ew = np.isfinite(ea) & np.isfinite(eb) & (ea < eb)
        if label == "cell":
            result.update(r_cell_wins=int(rw.sum()), rmse_cell_wins=int(ew.sum()))
        result[label + "_wins"] = int((rw & ew).sum())
        result[label + "_total"] = int(rw.size)
    return result


def _comparison(model, reference, band, score, boot, draws):
    a, b = score[model], score[reference]
    ba, bb = boot[model][band], boot[reference][band]
    span = _band_slice(band)
    dr = float(a["r"][:, span].mean() - b["r"][:, span].mean())
    de = float(a["rmse"][:, span].mean() - b["rmse"][:, span].mean())
    r_lo, r_hi, n_missing = bs._interval(ba["r"] - bb["r"])
    e_lo, e_hi, n_missing_rmse = bs._interval(ba["rmse"] - bb["rmse"])
    if n_missing_rmse:
        raise ValueError("Undefined paired bootstrap RMSE")
    return dict(
        model=model,
        reference=reference,
        band=_band_name(band),
        delta_r=dr,
        delta_rmse=de,
        delta_r_lo=r_lo,
        delta_r_hi=r_hi,
        delta_rmse_lo=e_lo,
        delta_rmse_hi=e_hi,
        n_boot=int(draws),
        n_undefined_r_draws=n_missing,
        **_counts(a, b, span),
    )


def tables(arrays, draws=10000):
    """Return cell, axis, band and comparison rows without mutating source arrays.

    All models share a circular three-year-block bootstrap of target years.
    Averages across cells use ordinary means so undefined correlations remain
    visible. The five member forecasts are averaged before calculating skill.
    """
    inputs = _validated(arrays)
    truth = inputs["truth"]
    weights = bs._weights(bs.bootstrap_indices(draws))
    forecasts = {}
    for key, suffix in (("forecast", ""), ("source", "_source"), ("previous", "_previous")):
        for i, model in enumerate(MODELS):
            forecasts[model + suffix] = inputs[key][i].mean(axis=0)
    forecasts.update(persistence=inputs["persistence"], zero=np.zeros_like(truth))

    score, boot = {}, {}
    cells, axes, bands = [], [], []
    for model, forecast in forecasts.items():
        metrics = _metrics(forecast, truth)
        score[model] = metrics
        boot[model] = _bootstrap_bands(forecast, truth, weights)
        extras = {}
        if model in MODELS:
            i = MODELS.index(model)
            extras = _members(
                inputs["forecast"][i], truth, inputs["fit_pred"][i], inputs["fit_truth"], metrics["rmse"]
            )

        for i, season in enumerate(SEASONS):
            for j, lead in enumerate(LEADS):
                cells.append(dict(model=model, season=season, lead=lead, **_aggregate(metrics, (i, j))))
        for j, lead in enumerate(LEADS):
            axes.append(dict(model=model, axis="lead", value=lead, **_aggregate(metrics, (slice(None), j))))
        for i, season in enumerate(SEASONS):
            axes.append(
                dict(model=model, axis="season", value=season, **_aggregate(metrics, (i, slice(None))))
            )
        for band in BANDS:
            sel = (slice(None), _band_slice(band))
            extra = {
                key: float(extras[key][sel].mean()) if key in extras else float("nan") for key in EXTRA
            }
            bands.append(dict(model=model, band=_band_name(band), **_aggregate(metrics, sel), **extra))

    pairs = [
        (model, ref)
        for model in MODELS
        for ref in (model + "_previous", model + "_source", "persistence", "zero")
    ]
    pairs.extend((("A", "C"), ("B", "C"), ("A", "B")))
    comparisons = [
        _comparison(model, ref, band, score, boot, draws) for model, ref in pairs for band in BANDS
    ]
    return dict(cells=cells, axes=axes, bands=bands, comparisons=comparisons)
