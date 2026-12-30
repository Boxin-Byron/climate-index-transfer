"""Test the physical transfers, conditional amplitudes and sources of residual skill."""

import numpy as np

from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, report, skill
from ocean_state import scores

COUNTS = dict(drift=168, components=180, physics=72, extremes=168, signals=252, seeds=84)


def avg(x, band):
    return x[..., skill._band_slice(band)].mean()


def drift(meta, x, y):
    for j, t in enumerate(("early-middle", "middle-late")):
        early = scores.PERIODS[j][1]
        late = scores.PERIODS[j + 1][1]

        def change(z):
            return z[late].mean(0) - z[early].mean(0)

        pred, target = change(x), change(y)
        v = pred - target
        for b in bs.BANDS:
            yield dict(
                **meta,
                transition=t,
                band=skill._band_name(b),
                forecast_change=avg(pred, b),
                target_change=avg(target, b),
                bias_change=avg(v, b),
                gap_ms=avg(v * v, b),
                gap_abs=avg(abs(v), b),
            )


def components(meta, y, p, x, z):
    require(abs(p + z.sum(0) - x).max() < 1e-10, "Wrong increment attribution")

    def cov(u, v):
        return ((u - u.mean(0)) * (v - v.mean(0))).mean(0)

    for period, sl in scores.PERIODS:
        base, direct, spatial = z[:, sl]
        inc = z[:, sl].sum(0)
        total = x[sl]
        gain = cov(inc, y[sl] - p[sl])
        var = inc.var(0)
        centered = (total - y[sl]).var(0) - (p[sl] - y[sl]).var(0)
        require(abs(centered - (var - 2 * gain)).max() < 1e-10, "Component identity failed")
        values = dict(
            p_mean=p[sl],
            base_mean=base,
            direct_mean=direct,
            spatial_mean=spatial,
            total_mean=total,
            p_sd=p[sl].std(0),
            increment_sd=inc.std(0),
            gate_sd=(direct + spatial).std(0),
            p_inc_cov=cov(p[sl], inc),
            inc_error_cov=gain,
            inc_var=var,
            delta_centered=centered,
        )
        for b in bs.BANDS:
            yield dict(
                **meta, period=period, band=skill._band_name(b), **{k: avg(v, b) for k, v in values.items()}
            )


def physics(meta, a, i, k, x, scale):
    def gains(z):
        pp, pm, mp, mm = z
        return ((pp + pm - mp - mm) / 0.8, (pp - pm + mp - mm) / 0.8, (pp - pm - mp + mm) / 0.16)

    h0, d0, m0 = gains(a["thermal"][i, k, :, 0].mean(0))
    _, d1, m1 = gains(a["thermal"][i, k, :, 1].mean(0))
    swaps = a["exchange"][i, k].mean(0)
    diff = swaps - x[None, 41:]
    q = (diff[:, :15].mean(1) - diff[:, 15:].mean(1)) * 0.5
    if meta["arm"] == "W":
        # The paired shift is orthogonal to p. The ridge derivatives are retained under scaling.
        h0, d0, d1 = (a["theta"][j] + scale * (v - a["theta"][j]) for j, v in zip((2, 3, 6), (h0, d0, d1)))
        m0, m1, q = scale * m0, scale * m1, scale * q
    window, paired = q
    values = dict(
        heat_gain=h0,
        static_gain=d0,
        tendency_gain=d1,
        static_mixed=m0,
        dynamic_mixed=m1,
        dynamic_abs=abs(m1),
        window_response=window,
        window_abs=abs(window),
        paired_response=paired,
        paired_abs=abs(paired),
    )
    for b in bs.BANDS:
        yield dict(**meta, band=skill._band_name(b), **{n: avg(v, b) for n, v in values.items()})


def signals(meta, a, x, y):
    mu, sd = a["reference"]
    p = a["p"][56:]
    hot = p - mu >= sd
    cold = mu - p >= sd
    for b in bs.BANDS:
        for label, include, sign in (("warm", hot, 1), ("cold", cold, -1), ("other", ~(hot | cold), 1)):
            sl = skill._band_slice(b)
            mask = include[..., sl]
            counts = mask.sum(0)
            ok = counts > 0

            def value(v):
                total = np.where(mask, v[..., sl], 0.0).sum(0)
                return (total[ok] / counts[ok]).mean() if ok.any() else np.nan

            yield dict(
                **meta,
                band=skill._band_name(b),
                state=label,
                n_samples=int(counts.sum()),
                n_cells=int(ok.sum()),
                observed=value(sign * (y - mu)),
                forecast=value(sign * (x - mu)),
                mae=value(abs(x - y)),
            )


def seeds(meta, pred, y):
    ensemble = pred.mean(0)
    q = skill._metrics(ensemble, y)
    by_seed = skill._metrics(pred.swapaxes(0, 1), np.broadcast_to(y[:, None], pred.swapaxes(0, 1).shape))
    u = ensemble - ensemble.mean(0)
    v = y - y.mean(0)
    for b in bs.BANDS:
        a = avg(u**2, b)
        slope = max(0.0, avg(u * v, b) / a) if a else 0.0
        over = (q["sd_ratio"] > np.maximum(q["r"], 0))[:, skill._band_slice(b)]
        yield dict(
            **meta,
            band=skill._band_name(b),
            mean_seed_rmse=avg(by_seed["rmse"], b),
            ensemble_rmse=avg(q["rmse"], b),
            mean_seed_ratio=avg(by_seed["sd_ratio"], b),
            ensemble_ratio=avg(q["sd_ratio"], b),
            scale_over=int(over.sum()),
            pooled_slope=slope,
            pooled_gain=avg((u - v) ** 2 - (u * slope - v) ** 2, b),
        )


def extremes(a, forecast):
    for arm in scores.SHOW:
        x = np.stack([forecast[scores.name(m, arm)][56:] for m in scores.MODELS])
        values = report.extremes(
            dict(truth=a["truth"][56:], fit_truth=a["fit_truth"], forecast=x[:, None], previous=x[:, None])
        )
        for v in values:
            if v["model"] in scores.MODELS:
                yield dict(
                    model=v["model"],
                    arm=arm,
                    band=v["band"],
                    state=v["state"],
                    n_windows=v["n_target_windows"],
                    n_seasons=v["seasons_present"],
                    observed=v["observed_amplitude"],
                    forecast=v["forecast_amplitude"],
                    mae=v["mae"],
                )


def tables(a, w, per_seed, forecast):
    result = {k: [] for k in COUNTS}
    events = {(e["model"], e["arm"], e["band"], e["state"]): e for e in extremes(a, forecast)}
    y, p = a["truth"], a["p"]
    for i, m in enumerate(scores.MODELS):
        scale = scores.take_epoch(w[i], m)
        for arm in scores.SHOW:
            meta = dict(model=m, arm=arm)
            x = forecast[scores.name(m, arm)]
            result["drift"].extend(drift(meta, x, y))
            for b in bs.BANDS:
                for state in ("warm", "cold"):
                    result["extremes"].append(events[m, arm, skill._band_name(b), state])
            result["signals"].extend(signals(meta, a, x[56:], y[56:]))
            members = p[None] if arm == "p" else scores.take_epoch(per_seed[m, arm].swapaxes(0, 1), m)
            result["seeds"].extend(seeds(meta, members[:, 56:], y[56:]))
            if arm == "p":
                continue
            label = "VG" if arm == "W" else arm
            k = scores.tr.ARMS.index(label)
            result["physics"].extend(physics(meta, a, i, k, forecast[scores.name(m, label)], scale))
            if arm == "R":
                continue
            z = scores.take_epoch(a["components"][i, k].mean(0), m)
            result["components"].extend(components(meta, y, p, x, scale * z if arm == "W" else z))
    require({k: len(v) for k, v in result.items()} == COUNTS, "Missing mechanism checks")
    return result
