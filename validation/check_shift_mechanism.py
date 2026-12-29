"""Independent four-arm transfer, mechanism and member-holdout score tables."""

from validation import check_geo_scores as geo

import numpy as np


ARMS = ("R", "S", "P", "SP")
PRE = (1, 4)
PROBE = (2, 7, 10, 13, 18, 23)
HELD = (6, 13, 20)
BANDS = (*geo.BANDS, (2, 13), (12, 23))
PERIODS = (("1875-1924", slice(0, 50)), ("1930-1944", slice(50, 65)), ("1950-1972", slice(65, 88)))
ROWS = dict(transfer=324, learning=144, members=336, transition=2808, reliance=96, thermal=624, extremes=96)


def scores(x, y):
    """Score years separately in each cell (including each CMIP5 member)."""
    error = x - y
    bias = error.mean(axis=0)
    mse = np.square(error).mean(axis=0)
    sx, sy = (np.sqrt(np.square(geo.centered(v, 0)).mean(axis=0)) for v in (x, y))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sy > 0, sx / sy, np.nan)
    return dict(
        r=geo.pearson(x, y),
        rmse=np.sqrt(mse),
        bias=bias,
        sd_ratio=ratio,
        mse=mse,
        bias2=bias**2,
        centered=mse - bias**2,
    )


def average_fields(fields, selection, names=None):
    return {key: float(fields[key][selection].mean()) for key in (names or fields)}


def transfer_rows(identity, forecast, truth):
    rows = []
    for period, time in PERIODS:
        x, y = forecast[time], truth[time]
        fields = dict(forecast_mean=x.mean(axis=0), target_mean=y.mean(axis=0), **scores(x, y))
        for band in BANDS:
            selection = (slice(None), geo.band_slice(band))
            rows.append(
                dict(
                    **identity,
                    period=period,
                    band=geo.band_name(band),
                    n_cells=fields["r"][selection].size,
                    **average_fields(fields, selection),
                )
            )
    return rows


def learning_rows(identity, forecast, truth):
    rows = []
    for period, time in PERIODS[:2]:
        fields = [scores(x[time], truth[time]) for x in forecast]
        for band in BANDS[:3]:
            selection = (slice(None), geo.band_slice(band))
            locked = 4 if identity["model"] in ("B", "C") and band[1] == 6 else 1
            for ep, values in zip(PRE, fields):
                rows.append(
                    dict(
                        **identity,
                        period=period,
                        band=geo.band_name(band),
                        epoch=ep,
                        locked=int(ep == locked),
                        n_cells=values["r"][selection].size,
                        **average_fields(values, selection, ("r", "rmse", "bias", "sd_ratio")),
                    )
                )
    return rows


def member_rows(identity, forecast, truth):
    rows = []
    groups = (("train", np.flatnonzero(~np.isin(np.arange(21), HELD))), ("held", np.array(HELD)))
    for ep, x in zip(PRE, forecast):
        fields = scores(x.swapaxes(0, 1), truth.swapaxes(0, 1))
        for j, lead in enumerate((*PROBE, 0)):
            columns = slice(None) if lead == 0 else slice(j, j + 1)
            for subset, members in groups:
                selection = (members, slice(None), columns)
                rows.append(
                    dict(
                        **identity,
                        epoch=ep,
                        lead=lead,
                        subset=subset,
                        n_members=len(members),
                        n_cells=72 if lead == 0 else 12,
                        **average_fields(
                            fields, selection, ("r", "rmse", "bias", "bias2", "centered", "sd_ratio")
                        ),
                    )
                )
    return rows


def transition_rows(identity, forecast, level, rest, null, exchanged, truth):
    rows = []
    interaction = forecast - level - rest + null
    if "S" in identity["arm"]:
        geo.need(np.max(np.abs(interaction)) <= 1e-5, "separated forecast has an interaction")
    mean_term = level - null + interaction / 2
    residual_term = rest - null + interaction / 2
    geo.need(exchanged.shape == (3, 38, 12, 22), "invalid background exchange shape")
    exchanges = (
        (exchanged[:, :15] - forecast[50:65]).mean(axis=1)
        - (exchanged[:, 15:] - forecast[65:]).mean(axis=1)
    ) / 2
    months = (np.arange(1, 13)[:, None] - np.asarray(geo.LEADS)) % 12 + 1
    transitions = (
        ("early-middle", PERIODS[0][1], PERIODS[1][1]),
        ("middle-late", PERIODS[1][1], PERIODS[2][1]),
    )
    for transition, before, after in transitions:

        def delta(values):
            return values[after].mean(axis=0) - values[before].mean(axis=0)

        change, target = delta(forecast), delta(truth)
        geo.need(
            np.allclose(delta(mean_term) + delta(residual_term), change, rtol=0, atol=1e-10),
            "transition decomposition differs from forecast change",
        )
        bias = change - target
        exterior, flank, outside = (
            exchanges if transition == "middle-late" else np.full_like(exchanges, np.nan)
        )
        fields = dict(
            forecast_change=change,
            target_change=target,
            bias_change=bias,
            bias_change_ms=bias**2,
            level=delta(mean_term),
            rest=delta(residual_term),
            interaction_change=delta(interaction),
            exterior=exterior,
            exterior_abs=np.abs(exterior),
            flank_shift=flank,
            flank_abs=np.abs(flank),
            outside_shift=outside,
            outside_abs=np.abs(outside),
        )
        for band in BANDS:
            span = (np.asarray(geo.LEADS) >= band[0]) & (np.asarray(geo.LEADS) <= band[1])
            for month in range(13):
                selection = np.broadcast_to(span, months.shape) & ((months == month) if month else True)
                rows.append(
                    dict(
                        **identity,
                        transition=transition,
                        band=geo.band_name(band),
                        month=month,
                        n_cells=int(selection.sum()),
                        **average_fields(fields, selection),
                    )
                )
    return rows


def resampled_rmse(normal, shifted, truth, indices):
    """Index the same circular year blocks across all four shifts and all cells."""
    baseline_sq = np.square(normal - truth)
    shifted_sq = np.square(shifted - truth)
    out = np.empty((len(indices), len(geo.BRANCH_BANDS)))
    for start in range(0, len(indices), 128):
        block = slice(start, start + 128)
        sampled = indices[block]
        baseline = np.sqrt(baseline_sq[sampled].mean(axis=1))
        delta = (np.sqrt(shifted_sq[:, sampled].mean(axis=2)) - baseline).mean(axis=0)
        for j, band in enumerate(geo.BRANCH_BANDS):
            out[block, j] = delta[:, :, geo.band_slice(band)].mean(axis=(1, 2))
    return out


def reliance_rows(identity, normal, perturbations, truth, indices):
    rows = []
    normal_rmse, normal_r = geo.rmse(normal, truth), geo.pearson(normal, truth)
    for component, shifted in zip(("level", "rest"), perturbations):
        change = np.mean([geo.rmse(x, normal) for x in shifted], axis=0)
        delta_rmse = np.mean([geo.rmse(x, truth) - normal_rmse for x in shifted], axis=0)
        delta_r = np.mean([geo.pearson(x, truth) - normal_r for x in shifted], axis=0)
        boot = resampled_rmse(normal, shifted, truth, indices)
        for j, band in enumerate(geo.BRANCH_BANDS):
            selection = (slice(None), geo.band_slice(band))
            lo, hi, missing = geo.interval(boot[:, j])
            geo.need(missing == 0, "undefined reliance RMSE draws")
            rows.append(
                dict(
                    **identity,
                    component=component,
                    band=geo.band_name(band),
                    n_cells=change[selection].size,
                    change_rms=float(change[selection].mean()),
                    delta_rmse=float(delta_rmse[selection].mean()),
                    lo=lo,
                    hi=hi,
                    delta_r=float(delta_r[selection].mean()),
                )
            )
    return rows


def thermal_rows(arrays):
    rows = []
    scopes = [("lead", str(lead), (lead, lead)) for lead in geo.LEADS]
    scopes.extend(("band", geo.band_name(band), band) for band in geo.BRANCH_BANDS)
    for a, arm in enumerate(ARMS):
        for m, model in enumerate(geo.MODELS):
            for p, pattern in enumerate(("heat", "tilt")):
                plus, minus = arrays["thermal"][m, a, :, 2 * p : 2 * p + 2].swapaxes(0, 1)
                derivatives = (plus - minus) / 0.4
                response = derivatives.mean(axis=0)
                member_mean = derivatives.mean(axis=1)
                unanimous = (member_mean.min(axis=0) > 0) | (member_mean.max(axis=0) < 0)
                for scope, group, band in scopes:
                    sl = geo.band_slice(band)
                    annual = response[..., sl]
                    selected = annual.mean(axis=0)
                    rows.append(
                        dict(
                            model=model,
                            arm=arm,
                            pattern=pattern,
                            scope=scope,
                            group=group,
                            n_cells=selected.size,
                            gain=float(selected.mean()),
                            mean_abs_gain=float(np.abs(annual).mean()),
                            rms_gain=float(np.sqrt(np.mean(annual**2, axis=0)).mean()),
                            positive_cells=int((selected > 0).sum()),
                            unanimous_cells=int(unanimous[:, sl].sum()),
                        )
                    )
    return rows


def extreme_rows(arrays):
    rows = []
    observed = arrays["truth"][65:, :, 0]
    fitted = arrays["fit_truth"][:, :, 0]
    center = fitted.mean(axis=0)
    scale = np.sqrt(np.mean(geo.centered(fitted, 0) ** 2, axis=0))
    for a, arm in enumerate(ARMS):
        for state, sign in (("warm", 1), ("cold", -1)):
            events = [
                np.flatnonzero(sign * (observed[:, s] - center[s]) >= 1.5 * scale[s])
                if scale[s] > 0
                else np.empty(0, dtype=int)
                for s in range(12)
            ]
            n_windows = sum(map(len, events))
            n_present = sum(bool(len(event)) for event in events)
            n_undefined = int((scale <= 0).sum())
            for band in geo.BRANCH_BANDS:
                width = band[1] - band[0] + 1
                for m, model in enumerate(geo.MODELS):
                    forecast = arrays["forecast"][m, a, :, 65:].mean(axis=0)
                    seasonal = []
                    for s, event in enumerate(events):
                        if len(event):
                            y = observed[event, s, None]
                            x = forecast[event, s, geo.band_slice(band)]
                            seasonal.append(
                                (
                                    np.mean(sign * (y - center[s])),
                                    np.mean(sign * (x - center[s])),
                                    np.mean(x - y),
                                    np.mean(np.abs(x - y)),
                                )
                            )
                    amp, pred_amp, bias, mae = np.mean(seasonal, axis=0) if seasonal else (np.nan,) * 4
                    rows.append(
                        dict(
                            model=model,
                            arm=arm,
                            band=geo.band_name(band),
                            state=state,
                            n_target_windows=n_windows,
                            seasons_present=n_present,
                            n_undefined_seasons=n_undefined,
                            n_cells=n_present * width,
                            observed_amplitude=float(amp),
                            forecast_amplitude=float(pred_amp),
                            amplitude_ratio=float(pred_amp / amp) if amp > 0 else np.nan,
                            signed_bias=float(bias),
                            mae=float(mae),
                        )
                    )
    return rows


def tables(arrays, draws=10000):
    indices = geo.bootstrap_indices(draws)
    out = {key: [] for key in ROWS}
    for m, model in enumerate(geo.MODELS):
        for a, arm in enumerate(ARMS):
            identity = dict(model=model, arm=arm)
            # The forecast archive uses five aligned initialization seeds throughout.
            x = {
                key: arrays[key][m, a].mean(axis=0)
                for key in (
                    "forecast",
                    "inner",
                    "member_pred",
                    "level",
                    "rest",
                    "null",
                    "exchange",
                    "permutation",
                )
            }
            y = arrays["truth"]
            out["transfer"].extend(transfer_rows(identity, x["forecast"], y))
            out["learning"].extend(learning_rows(identity, x["inner"], y))
            out["members"].extend(member_rows(identity, x["member_pred"], arrays["member_truth"]))
            out["transition"].extend(
                transition_rows(identity, x["forecast"], x["level"], x["rest"], x["null"], x["exchange"], y)
            )
            out["reliance"].extend(
                reliance_rows(identity, x["forecast"][65:], x["permutation"], y[65:], indices)
            )
    out["thermal"] = thermal_rows(arrays)
    out["extremes"] = extreme_rows(arrays)
    geo.same({name: len(rows) for name, rows in out.items()}, ROWS, "mechanism table coverage differs")
    return out
