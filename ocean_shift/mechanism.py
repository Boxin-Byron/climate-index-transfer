"""Mechanism and transfer checks on already frozen forecasts."""

from __future__ import annotations

import numpy as np

from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, report as old, skill
from ocean_rank.origin import season_lead
from ocean_shift import experiment as ex
from ocean_shift.drift import TRANSITIONS

PERIODS = (("1875-1924", slice(50)), ("1930-1944", slice(50, 65)), ("1950-1972", slice(65, 88)))
BANDS = (*skill.BANDS, (2, 13), (12, 23))


def portion(x, band):
    return x[..., skill._band_slice(band)]


def transfer(meta, y, p):
    for label, period in PERIODS:
        score = skill._metrics(p[period], y[period])
        for band in BANDS:
            sel = skill._band_slice(band)
            use = np.s_[:, sel]
            v = skill._aggregate(score, use)
            yield dict(
                **meta,
                period=label,
                band=skill._band_name(band),
                n_cells=v["n_cells"],
                forecast_mean=p[period][:, :, sel].mean(),
                target_mean=y[period][:, :, sel].mean(),
                r=v["r"],
                rmse=v["rmse"],
                bias=v["bias"],
                sd_ratio=v["sd_ratio"],
                mse=v["mse"],
                bias2=v["bias2"],
                centered=v["mse"] - v["bias2"],
            )


def learning(meta, y, x):
    for label, period in PERIODS[:2]:
        stats = [skill._metrics(q[period], y[period]) for q in x]
        for band in ex.geo.BANDS:
            chosen = ex.rank.target_epoch(ex.cells.CellKey(meta["model"], band[0], 1, 42))
            for epoch, data in zip(ex.geo.PRE, stats):
                v = skill._aggregate(data, (slice(None), skill._band_slice(band)))
                yield dict(
                    **meta,
                    period=label,
                    band=skill._band_name(band),
                    epoch=epoch,
                    locked=int(chosen == epoch),
                    n_cells=v["n_cells"],
                    r=v["r"],
                    rmse=v["rmse"],
                    bias=v["bias"],
                    sd_ratio=v["sd_ratio"],
                )


def source_generalization(meta, y, x):
    require(y.shape == (21, 139, 12, 6) and x.shape == (2, 21, 139, 12, 6), "Wrong source diagnostic shape")
    held = np.isin(np.arange(21), ex.HELD)
    for epoch, p in zip(ex.geo.PRE, x):
        point = skill._metrics(p.swapaxes(0, 1), y.swapaxes(0, 1))
        for k, lead in enumerate((*ex.PROBE, 0)):
            for subset, mask in (("train", ~held), ("held", held)):
                index = (mask, slice(None), slice(None) if not lead else k)
                v = skill._aggregate(point, index)
                yield dict(
                    **meta,
                    epoch=epoch,
                    lead=lead,
                    subset=subset,
                    n_members=int(mask.sum()),
                    n_cells=72 if not lead else 12,
                    r=v["r"],
                    rmse=v["rmse"],
                    bias=v["bias"],
                    bias2=v["bias2"],
                    centered=v["mse"] - v["bias2"],
                    sd_ratio=v["sd_ratio"],
                )


def transitions(meta, y, p, level, rest, zero, exchange):
    interaction = p - rest - level + zero
    if "S" in meta["arm"]:
        require(abs(interaction).max() <= 1e-5, "Separated evidence is not additive")
    h = level - zero + 0.5 * interaction
    d = rest - zero + 0.5 * interaction
    require(exchange.shape == (3, 38, 12, 22), "Incomplete background exchange")
    response, flank, outside = 0.5 * (
        (exchange[:, :15] - p[50:65]).mean(1) + (p[65:] - exchange[:, 15:]).mean(1)
    )
    for transition, first, last in TRANSITIONS:

        def change(values):
            return values[last].mean(0) - values[first].mean(0)

        df, dt = change(p), change(y)
        bias = df - dt
        require(abs(change(h) + change(d) - df).max() < 1e-10, "Drift identity failed")
        stats = dict(
            forecast_change=df,
            target_change=dt,
            bias_change=bias,
            bias_change_ms=bias**2,
            level=change(h),
            rest=change(d),
            interaction_change=change(interaction),
        )
        for band in BANDS:
            for month in range(13):
                ix = season_lead(month, band) if month else (slice(None), skill._band_slice(band))
                active = transition == "middle-late"
                yield dict(
                    **meta,
                    transition=transition,
                    band=skill._band_name(band),
                    month=month,
                    n_cells=df[ix].size,
                    **{k: float(v[ix].mean()) for k, v in stats.items()},
                    exterior=response[ix].mean() if active else np.nan,
                    exterior_abs=abs(response[ix]).mean() if active else np.nan,
                    flank_shift=flank[ix].mean() if active else np.nan,
                    flank_abs=abs(flank[ix]).mean() if active else np.nan,
                    outside_shift=outside[ix].mean() if active else np.nan,
                    outside_abs=abs(outside[ix]).mean() if active else np.nan,
                )


def reliance(meta, truth, normal, swaps, weights):
    x, y = normal[65:], truth[65:]
    base = bs._rmse(x, y)
    r = bs._correlation(x, y)

    def sample(z):
        return np.sqrt(bs._moment(weights, ((z - y) ** 2).reshape(23, -1))).reshape(-1, 12, 22)

    ref = sample(x)
    for name, shifts in zip(("level", "rest"), swaps):
        require(shifts.shape == (4, 23, 12, 22), "Expected four matched shifts")
        delta = np.mean([bs._rmse(z, y) - base for z in shifts], 0)
        dr = np.mean([bs._correlation(z, y) - r for z in shifts], 0)
        change = np.mean([bs._rmse(z, x) for z in shifts], 0)
        boot = np.zeros_like(ref)
        for z in shifts:
            boot += (sample(z) - ref) / 4
        for band in bs.BANDS:
            lo, hi, missing = bs._interval(portion(boot, band).mean((1, 2)))
            require(not missing, "Undefined shift difference")
            yield dict(
                **meta,
                component=name,
                band=skill._band_name(band),
                n_cells=portion(delta, band).size,
                change_rms=portion(change, band).mean(),
                delta_rmse=portion(delta, band).mean(),
                lo=lo,
                hi=hi,
                delta_r=portion(dr, band).mean(),
            )


def thermal(arm, values):
    for i, name in enumerate(skill.MODELS):
        for j, pattern in enumerate(("heat", "tilt")):
            grad = (values[i, :, 2 * j] - values[i, :, 2 * j + 1]) / 0.4
            ensemble = grad.mean(0)
            member_mean = grad.mean(1)
            same = (member_mean > 0).all(0) | (member_mean < 0).all(0)
            groups = [("lead", str(l), (l, l)) for l in skill.LEADS]
            groups.extend(("band", skill._band_name(b), b) for b in bs.BANDS)
            for scope, group, band in groups:
                q = portion(ensemble, band)
                yield dict(
                    model=name,
                    arm=arm,
                    pattern=pattern,
                    scope=scope,
                    group=group,
                    n_cells=q[0].size,
                    gain=q.mean(),
                    mean_abs_gain=abs(q).mean(),
                    rms_gain=np.sqrt((q**2).mean(0)).mean(),
                    positive_cells=int((q.mean(0) > 0).sum()),
                    unanimous_cells=int(portion(same, band).sum()),
                )


def tables(arrays, draws=10000):
    y = arrays["truth"]
    weights = bs._weights(bs.bootstrap_indices(draws))
    result = {
        k: [] for k in ("transfer", "learning", "members", "transition", "reliance", "thermal", "extremes")
    }
    for i, m in enumerate(skill.MODELS):
        for j, arm in enumerate(ex.ARMS):
            meta = dict(model=m, arm=arm)

            def ensemble(k):
                return arrays[k][i, j].mean(0)

            pred = ensemble("forecast")
            result["transfer"].extend(transfer(meta, y, pred))
            result["learning"].extend(learning(meta, y, ensemble("inner")))
            result["members"].extend(
                source_generalization(meta, arrays["member_truth"], ensemble("member_pred"))
            )
            result["transition"].extend(
                transitions(
                    meta,
                    y,
                    pred,
                    ensemble("level"),
                    ensemble("rest"),
                    ensemble("null"),
                    ensemble("exchange"),
                )
            )
            result["reliance"].extend(reliance(meta, y, pred, ensemble("permutation"), weights))
    for j, arm in enumerate(ex.ARMS):
        result["thermal"].extend(thermal(arm, arrays["thermal"][:, j]))
        pred = arrays["forecast"][:, j, :, 65:]
        for r in old.extremes(
            dict(truth=y[65:], fit_truth=arrays["fit_truth"], forecast=pred, previous=pred)
        ):
            if r["model"] in skill.MODELS:
                result["extremes"].append(dict(model=r.pop("model"), arm=arm, **r))
    return result
