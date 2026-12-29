"""Matched frozen-network interaction contrasts. No fitting or calibration."""

import numpy as np

from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, contract as geo, report, skill
from ocean_shift import experiment as ex, mechanism as mech

COUNTS = dict(coupling_skill=144, coupling_members=84, coupling_drift=48, coupling_physics=48)


def compare(old, k, y, mask):
    a, b = [skill._metrics(v[mask], y[mask]) for v in (old, k)]

    def diff(name):
        return (b[name] - a[name]).mean()

    return dict(
        old_rmse=a["rmse"].mean(),
        k_rmse=b["rmse"].mean(),
        delta_r=diff("r"),
        delta_bias2=diff("bias2"),
        delta_centered=diff("mse") - diff("bias2"),
    ), diff("sd_ratio")


def periods(meta, old, k, y):
    for label, sl in mech.PERIODS:
        err = (old - y)[sl]
        removed = (old - k)[sl]
        var = removed.var(0)
        cov = 2 * ((err - err.mean(0)) * (removed - removed.mean(0))).mean(0)
        require(
            abs((k[sl] - y[sl]).var(0) - err.var(0) - var + cov).max() < 1e-10, "Centered error mismatch"
        )
        for b in bs.BANDS:
            s = skill._band_slice(b)
            stats, ratio = compare(old, k, y, np.s_[sl, :, s])
            yield dict(
                **meta,
                period=label,
                band=skill._band_name(b),
                **stats,
                delta_sd_ratio=ratio,
                adjustment_var=var[:, s].mean(),
                twice_cov=cov[:, s].mean(),
            )


def held_members(meta, main, k):
    # Use the locked epoch for each probe, including epoch 4 at B/C lead 2.
    held = list(ex.HELD)
    y = main["member_truth"][held].swapaxes(0, 1)
    i, j = geo.MODELS.index(meta["model"]), ex.ARMS.index(meta["arm"])
    p = main["member_pred"][i, j].mean(0)[:, held]
    chosen = p[0].copy()
    if meta["model"] in ("B", "C"):
        chosen[..., 0] = p[1, ..., 0]
    for lead in (*ex.PROBE, 0):
        selected = slice(None) if lead == 0 else ex.PROBE.index(lead)
        values, _ = compare(chosen.swapaxes(0, 1), k.swapaxes(0, 1), y, np.s_[..., selected])
        yield dict(**meta, lead=lead, **values)


def shift(x):
    return x[65:].mean(0) - x[50:65].mean(0)


def response(x, swapped):
    return abs(0.5 * ((swapped[:15] - x[50:65]).mean(0) + (x[65:] - swapped[15:]).mean(0)))


def changes(meta, old, k, y, joint, add, old_swap, k_swap, weights):
    a, inner, outer, j = map(shift, (add, k - add, joint - k, joint))
    require(abs(j - a - inner - outer).max() < 1e-10, "Interaction identity failed")
    ro, rk = response(old, old_swap), response(k, k_swap)
    if "S" in meta["arm"]:
        require(abs(ro - rk).max() < 1e-5, "Static negative control failed")

    def draw(x):
        v = (x[65:] - y[65:]) ** 2
        return np.sqrt(bs._moment(weights, v.reshape(23, -1))).reshape(-1, 12, 22)

    delta = draw(k) - draw(old)
    score = bs._rmse(k[65:], y[65:]) - bs._rmse(old[65:], y[65:])
    for b in bs.BANDS:

        def avg(v):
            return mech.portion(v, b).mean()

        lo, hi, missing = bs._interval(mech.portion(delta, b).mean((1, 2)))
        require(missing == 0, "Missing paired draw")
        yield dict(
            **meta,
            band=skill._band_name(b),
            add_change=avg(a),
            inner_change=avg(inner),
            outer_change=avg(outer),
            joint_change=avg(j),
            k_change=avg(shift(k)),
            old_response_abs=avg(ro),
            k_response_abs=avg(rk),
            delta_rmse=avg(score),
            lo=lo,
            hi=hi,
            old_gap_ms=avg(shift(old - y) ** 2),
            k_gap_ms=avg(shift(k - y) ** 2),
        )


def physics(meta, corners, events):
    # The D and T terms in K are independent of an equatorial uniform increment.
    joint, k = (corners[:, 0] - corners[:, 1] - corners[:, 2] + corners[:, 3]) / 0.16
    for b in bs.BANDS:
        label = skill._band_name(b)

        def avg(v):
            return mech.portion(v, b).mean()

        def amplitude(state, suffix=""):
            return events[meta["model"] + suffix, label, state]

        yield dict(
            **meta,
            band=label,
            joint_mixed=avg(joint),
            k_mixed=avg(k),
            joint_abs=avg(abs(joint)),
            k_abs=avg(abs(k)),
            warm_old=amplitude("warm"),
            warm_k=amplitude("warm", "_previous"),
            cold_old=amplitude("cold"),
            cold_k=amplitude("cold", "_previous"),
        )


def tables(main, probe, draws=10000):
    weights = bs._weights(bs.bootstrap_indices(draws))
    rows = {k: [] for k in COUNTS}
    y = main["truth"]
    events = []
    for j in range(4):
        amplitudes = report.extremes(
            dict(
                truth=y[65:],
                fit_truth=main["fit_truth"],
                forecast=main["forecast"][:, j, :, 65:],
                previous=probe["k"][:, j, :, 65:],
            )
        )
        events.append({(r["model"], r["band"], r["state"]): r["forecast_amplitude"] for r in amplitudes})
    for i, m in enumerate(geo.MODELS):
        for j, arm in enumerate(ex.ARMS):
            meta = dict(model=m, arm=arm)

            def avg(group, name):
                return group[name][i, j].mean(0)

            old = avg(main, "forecast")
            joint, k = avg(probe, "joint"), avg(probe, "k")
            add = avg(main, "rest") + avg(main, "level") - avg(main, "null")
            require(abs(old - (add if "S" in arm else joint)).max() <= 1e-5, "Original forecast differs")
            rows["coupling_skill"].extend(periods(meta, old, k, y))
            rows["coupling_members"].extend(held_members(meta, main, avg(probe, "held")))
            rows["coupling_drift"].extend(
                changes(
                    meta, old, k, y, joint, add, avg(main, "exchange")[0], avg(probe, "exchange"), weights
                )
            )
            rows["coupling_physics"].extend(physics(meta, avg(probe, "corners"), events[j]))
    require({k: len(v) for k, v in rows.items()} == COUNTS, "Wrong comparison grid")
    return rows
