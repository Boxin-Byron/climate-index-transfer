"""Recompute the preregistered seventh-round mechanism tables from reviewed arrays."""

from itertools import product as _product

import numpy as np
from validation import check_geo_scores as _geo


ROWS = dict(drift=168, components=180, physics=72, extremes=168, signals=252, seeds=84)
_MODELS = _geo.MODELS
_BANDS = _geo.BANDS[:4]
_FITTED = ("R", "U", "UG", "V", "VG")
_ARMS = ("R", "p", "U", "UG", "V", "VG", "W")
_PERIODS = (("1884-1924", slice(0, 41)), ("1930-1944", slice(41, 56)), ("1950-1972", slice(56, 79)))


def _locked(epochs, model):
    """Select the epoch on the last (lead) axis, with epoch at axis zero."""
    value = epochs[0].copy()
    if model in ("B", "C"):
        value[..., :5] = epochs[1, ..., :5]
    return value


def _forecast(forecasts, model, arm):
    return forecasts["p" if arm == "p" else model + "_" + arm]


def _band_fields(band, **fields):
    span = _geo.band_slice(band)
    return {name: float(value[..., span].mean()) for name, value in fields.items()}


def _drift(arrays, forecasts):
    rows = []
    for model, arm in _product(_MODELS, _ARMS):
        x = _forecast(forecasts, model, arm)
        y = arrays["truth"]
        for transition, (_, first), (_, second) in zip(
            ("early-middle", "middle-late"), _PERIODS[:-1], _PERIODS[1:]
        ):
            prediction = x[second].mean(axis=0) - x[first].mean(axis=0)
            target = y[second].mean(axis=0) - y[first].mean(axis=0)
            gap = prediction - target
            for band in _BANDS:
                rows.append(
                    dict(
                        model=model,
                        arm=arm,
                        transition=transition,
                        band=_geo.band_name(band),
                        **_band_fields(
                            band,
                            forecast_change=prediction,
                            target_change=target,
                            bias_change=gap,
                            gap_ms=gap**2,
                            gap_abs=np.abs(gap),
                        ),
                    )
                )
    return rows


def _components(arrays, w, forecasts):
    rows = []
    for mi, model in enumerate(_MODELS):
        for arm in ("U", "UG", "V", "VG", "W"):
            ai = _FITTED.index("VG" if arm == "W" else arm)
            parts = _locked(arrays["components"][mi, ai].mean(axis=0), model)
            if arm == "W":
                parts *= _locked(w[mi], model)
            forecast = _forecast(forecasts, model, arm)
            for period, time in _PERIODS:
                p, y = arrays["p"][time], arrays["truth"][time]
                base, direct, spatial = parts[:, time]
                increment = base + direct + spatial
                cp = _geo.centered(p, 0)
                ci = _geo.centered(increment, 0)
                cg = _geo.centered(direct + spatial, 0)
                cy = _geo.centered(y - p, 0)
                cf = _geo.centered(forecast[time] - y, 0)
                var = (ci**2).mean(axis=0)
                cov = (ci * cy).mean(axis=0)
                delta = (cf**2).mean(axis=0) - (cy**2).mean(axis=0)
                _geo.need(
                    np.allclose(delta, var - 2 * cov, rtol=1e-10, atol=1e-12),
                    "independent component centered-error identity failed",
                )
                for band in _BANDS:
                    rows.append(
                        dict(
                            model=model,
                            arm=arm,
                            period=period,
                            band=_geo.band_name(band),
                            **_band_fields(
                                band,
                                p_mean=p.mean(axis=0),
                                base_mean=base.mean(axis=0),
                                direct_mean=direct.mean(axis=0),
                                spatial_mean=spatial.mean(axis=0),
                                total_mean=forecast[time].mean(axis=0),
                                p_sd=np.sqrt((cp**2).mean(axis=0)),
                                increment_sd=np.sqrt(var),
                                gate_sd=np.sqrt((cg**2).mean(axis=0)),
                                p_inc_cov=(cp * ci).mean(axis=0),
                                inc_error_cov=cov,
                                inc_var=var,
                                delta_centered=delta,
                            ),
                        )
                    )
    return rows


def _physics(arrays, w, forecasts):
    rows = []
    slopes = arrays["theta"][[2, 3, 6]]
    for mi, model in enumerate(_MODELS):
        for arm in (*_FITTED, "W"):
            fitted = "VG" if arm == "W" else arm
            ai = _FITTED.index(fitted)
            thermal = arrays["thermal"][mi, ai].mean(axis=0)
            static, dynamic = thermal
            heat = (static[0] + static[1] - static[2] - static[3]) / 0.8
            tilt = (static[0] - static[1] + static[2] - static[3]) / 0.8
            tendency = (dynamic[0] - dynamic[1] + dynamic[2] - dynamic[3]) / 0.8
            mixed_static = (static[0] - static[1] - static[2] + static[3]) / 0.16
            mixed_dynamic = (dynamic[0] - dynamic[1] - dynamic[2] + dynamic[3]) / 0.16
            changed = arrays["exchange"][mi, ai].mean(axis=0)
            normal = _forecast(forecasts, model, fitted)[-38:]
            difference = changed - normal
            window, paired = 0.5 * (difference[:, :15].mean(axis=1) - difference[:, 15:].mean(axis=1))
            if arm == "W":
                weight = _locked(w[mi], model)
                heat, tilt, tendency = slopes[:, None] + weight * (
                    np.stack((heat, tilt, tendency)) - slopes[:, None]
                )
                mixed_static *= weight
                mixed_dynamic *= weight
                window *= weight
                paired *= weight
            for band in _BANDS:
                rows.append(
                    dict(
                        model=model,
                        arm=arm,
                        band=_geo.band_name(band),
                        **_band_fields(
                            band,
                            heat_gain=heat,
                            static_gain=tilt,
                            tendency_gain=tendency,
                            static_mixed=mixed_static,
                            dynamic_mixed=mixed_dynamic,
                            dynamic_abs=np.abs(mixed_dynamic),
                            window_response=window,
                            window_abs=np.abs(window),
                            paired_response=paired,
                            paired_abs=np.abs(paired),
                        ),
                    )
                )
    return rows


def _extremes(arrays, forecasts):
    rows = []
    y = arrays["truth"][-23:, :, 0]
    historical = arrays["fit_truth"][:, :, 0]
    mu = historical.mean(axis=0)
    sd = np.sqrt((_geo.centered(historical, 0) ** 2).mean(axis=0))
    for model, arm, band in _product(_MODELS, _ARMS, _BANDS):
        x = _forecast(forecasts, model, arm)[-23:, :, _geo.band_slice(band)]
        for state, sign in (("warm", 1), ("cold", -1)):
            mask = (sign * (y - mu) >= 1.5 * sd) & (sd > 0)
            seasons = []
            for s in np.flatnonzero(mask.any(axis=0)):
                selected = mask[:, s]
                observed = y[selected, s, None]
                forecast = x[selected, s]
                seasons.append(
                    (
                        np.mean(sign * (observed - mu[s])),
                        np.mean(sign * (forecast - mu[s])),
                        np.mean(np.abs(forecast - observed)),
                    )
                )
            values = np.mean(seasons, axis=0) if seasons else (np.nan,) * 3
            rows.append(
                dict(
                    model=model,
                    arm=arm,
                    band=_geo.band_name(band),
                    state=state,
                    n_windows=int(mask.sum()),
                    n_seasons=len(seasons),
                    **dict(zip(("observed", "forecast", "mae"), map(float, values))),
                )
            )
    return rows


def _signals(arrays, forecasts):
    rows = []
    mu, sd = arrays["reference"]
    y = arrays["truth"][-23:]
    p = arrays["p"][-23:]
    warm = p - mu >= sd
    cold = mu - p >= sd
    for model, arm, band in _product(_MODELS, _ARMS, _BANDS):
        x = _forecast(forecasts, model, arm)[-23:]
        span = _geo.band_slice(band)
        for state, mask, sign in (("warm", warm, 1), ("cold", cold, -1), ("other", ~(warm | cold), 1)):
            count = mask.sum(axis=0)
            active = count[:, span] > 0
            values = []
            for value in (sign * (y - mu), sign * (x - mu), np.abs(x - y)):
                total = np.where(mask, value, 0).sum(axis=0)[:, span]
                values.append(
                    float(np.mean(total[active] / count[:, span][active])) if active.any() else np.nan
                )
            rows.append(
                dict(
                    model=model,
                    arm=arm,
                    band=_geo.band_name(band),
                    state=state,
                    n_samples=int(count[:, span].sum()),
                    n_cells=int(active.sum()),
                    **dict(zip(("observed", "forecast", "mae"), values)),
                )
            )
    return rows


def _seeds(arrays, allpred, forecasts):
    rows = []
    y = arrays["truth"][-23:]
    cy = _geo.centered(y, 0)
    for model, arm in _product(_MODELS, _ARMS):
        x = _forecast(forecasts, model, arm)[-23:]
        members = (x,) * 5 if arm == "p" else _locked(allpred[model, arm].swapaxes(0, 1), model)[:, -23:]
        points = _geo.points(x, y)
        per_seed = [_geo.points(member, y) for member in members]
        seed_rmse = np.mean([p["rmse"] for p in per_seed], axis=0)
        seed_ratio = np.mean([p["sd_ratio"] for p in per_seed], axis=0)
        cx = _geo.centered(x, 0)
        for band in _BANDS:
            span = _geo.band_slice(band)
            xf, yf = cx[..., span], cy[..., span]
            denominator = np.sum(xf**2)
            slope = max(0.0, float(np.sum(xf * yf) / denominator)) if denominator > 0 else 0.0
            gain = np.mean((xf - yf) ** 2) - np.mean((slope * xf - yf) ** 2)
            over = points["sd_ratio"][:, span] > np.maximum(points["r"][:, span], 0)
            rows.append(
                dict(
                    model=model,
                    arm=arm,
                    band=_geo.band_name(band),
                    **_band_fields(
                        band,
                        mean_seed_rmse=seed_rmse,
                        ensemble_rmse=points["rmse"],
                        mean_seed_ratio=seed_ratio,
                        ensemble_ratio=points["sd_ratio"],
                    ),
                    scale_over=int(over.sum()),
                    pooled_slope=slope,
                    pooled_gain=float(gain),
                )
            )
    return rows


def tables(arrays, w, allpred, forecasts):
    result = dict(
        drift=_drift(arrays, forecasts),
        components=_components(arrays, w, forecasts),
        physics=_physics(arrays, w, forecasts),
        extremes=_extremes(arrays, forecasts),
        signals=_signals(arrays, forecasts),
        seeds=_seeds(arrays, allpred, forecasts),
    )
    _geo.same({name: len(rows) for name, rows in result.items()}, ROWS, "independent mechanism rows differ")
    return result
