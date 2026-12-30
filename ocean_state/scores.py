"""Paired ocean-state forecasts, held-source scaling, and evaluation by era."""

from __future__ import annotations

import numpy as np

from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, skill
from ocean_shift.scores import block_weights, moments
from ocean_state import training as tr, probe

MODELS = skill.MODELS
ARMS = tr.ARMS + ("W", "UGcut", "VGcut", "Wcut")
SHOW = ("R", "p", "U", "UG", "V", "VG", "W")
PERIODS = (("1884-1924", slice(41)), ("1930-1944", slice(41, 56)), ("1950-1972", slice(56, 79)))
LONG = (13, 23)
PAIRS = (
    ("W", "R"),
    ("W", "p"),
    ("W", "VG"),
    ("VG", "V"),
    ("UG", "U"),
    ("V", "U"),
    ("VG", "UG"),
    ("U", "R"),
    ("VG", "R"),
    ("W", "Wcut"),
    ("VG", "VGcut"),
    ("UG", "UGcut"),
    ("V", "p"),
    ("UG", "R"),
    ("W", "zero"),
    ("R", "zero"),
    ("W", "persistence"),
)
COUNTS = dict(
    calibration=1584,
    cells=7920,
    axes=1020,
    bands=210,
    comparisons=357,
    robustness=9,
    transfer=756,
    members=1764,
    individual=882,
)


def name(m, arm):
    return m + "_" + arm if arm in ARMS else arm


def take_epoch(x, m, leads=skill.LEADS):
    require(x.shape[0] == 2 and x.shape[-1] == len(leads), "Missing epoch or lead")
    return np.where((np.asarray(leads) <= 6) & (m != "A"), x[1], x[0])


def reliability(cal, y, p):
    n = cal.mean(1)
    d = y - p
    num = (n * d).sum((2, 3))
    den = (n * n).sum((2, 3))
    w = np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12), 0, 1)
    mse = ((d - n * w[:, :, None, None]) ** 2).mean((2, 3))
    before = (d**2).mean((0, 1))
    joint = ((d - n) ** 2).mean((2, 3))
    require(
        np.isfinite(w).all()
        and np.where(
            den > 1e-12, mse <= np.minimum(before, joint) + 1e-10, abs(mse - before) <= 1e-10
        ).all(),
        "Invalid residual scaling",
    )
    return w, num, den, before, joint, mse


def calibration(stats):
    w, num, den, base, joint, mse = stats
    for i, m in enumerate(MODELS):
        for j, epoch in enumerate((1, 4)):
            for s, season in enumerate(skill.SEASONS):
                for l, lead in enumerate(skill.LEADS):
                    ix = i, j, s, l
                    yield dict(
                        model=m,
                        epoch=epoch,
                        season=season,
                        lead=lead,
                        numerator=num[ix],
                        denominator=den[ix],
                        weight=w[ix],
                        p_mse=base[s, l],
                        unscaled_mse=joint[ix],
                        weighted_mse=mse[ix],
                    )


def build(a, w):
    per_seed = {}
    selected = {}
    p = a["p"]
    for i, m in enumerate(MODELS):
        for arm in ARMS:
            label = arm.removesuffix("cut")
            k = tr.ARMS.index("VG" if label == "W" else label)
            v = a["components"][i, k]
            increment = v[:, :, 0] if arm.endswith("cut") else v.sum(2)
            if label == "W":
                increment = increment * w[i, :, None]
            out = increment if arm == "R" else p + increment
            per_seed[m, arm] = out
            ensemble = take_epoch(out.mean(0), m)
            if label == "W":
                # An average of five identical floats can otherwise become a spurious win over p.
                ensemble = np.where(take_epoch(w[i], m) == 0, p, ensemble)
            selected[name(m, arm)] = ensemble
    selected.update(p=p, persistence=a["persistence"], zero=np.zeros_like(a["persistence"]))
    return per_seed, selected


def skill_tables(y, forecast, draws):
    score, boot = {}, {}
    cells, axes, bands, pairs = [], [], [], []
    weights = bs._weights(bs.bootstrap_indices(draws))
    for key, out in forecast.items():
        x = out[-23:]
        q = score[key] = skill._metrics(x, y)
        boot[key] = skill._bootstrap_bands(x, y, weights)
        for i, s in enumerate(skill.SEASONS):
            for j, l in enumerate(skill.LEADS):
                cells.append(dict(model=key, season=s, lead=l, **skill._aggregate(q, (i, j))))
        for axis, items in (("lead", skill.LEADS), ("season", skill.SEASONS)):
            for j, value in enumerate(items):
                sl = np.s_[:, j] if axis == "lead" else np.s_[j, :]
                axes.append(dict(model=key, axis=axis, value=value, **skill._aggregate(q, sl)))
        for band in skill.BANDS:
            sl = np.s_[:, skill._band_slice(band)]
            bands.append(dict(model=key, band=skill._band_name(band), **skill._aggregate(q, sl)))
    for m in MODELS:
        for first, second in PAIRS:
            k, r = name(m, first), name(m, second)
            for band in skill.BANDS:
                q = skill._comparison(k, r, band, score, boot, draws)
                lo, hi = np.nan, np.nan
                if (first, second) == ("W", "R") and band == LONG:
                    lo, hi, _ = bs._interval(boot[k][band]["rmse"] - boot[r][band]["rmse"], 0.025 / 3)
                pairs.append(dict(**q, family_lo=lo, family_hi=hi))
    return dict(cells=cells, axes=axes, bands=bands, comparisons=pairs)


def robustness(y, forecast, draws):
    span = skill._band_slice(LONG)
    for m in MODELS:
        err = [(forecast[name(m, a)][41:, :, span] - y[41:, :, span]).reshape(38, -1) for a in ("W", "R")]
        for size in (2, 3, 5):
            weights = (block_weights(15, size, draws, 20261230), block_weights(23, size, draws, 20261228))
            a, b = [moments(e, *weights) for e in err]
            diff = a["rmse"] - b["rmse"]
            lo, hi, _ = bs._interval(diff[1:])
            lower, upper, _ = bs._interval(diff[1:], 0.025 / 3)
            row = dict(
                model=m, block=size, delta_rmse=diff[0], lo=lo, hi=hi, family_lo=lower, family_hi=upper
            )
            for k in ("bias2", "centered", "gap_ms"):
                d = a[k] - b[k]
                row["delta_" + k] = d[0]
                row[k + "_lo"], row[k + "_hi"], _ = bs._interval(d[1:])
            yield row


def points(metrics, ix):
    data = skill._aggregate(metrics, ix)
    return dict(
        r=data["r"],
        rmse=data["rmse"],
        bias=data["bias"],
        sd_ratio=data["sd_ratio"],
        mse=data["mse"],
        bias2=data["bias2"],
        centered=data["mse"] - data["bias2"],
        amplitude=data["amplitude"],
        unexplained=data["unexplained"],
    )


def epochs(x, m, leads=skill.LEADS):
    return (("1", x[0]), ("4", x[1]), ("locked", take_epoch(x, m, leads)))


def transfer(a, per_seed):
    y = a["truth"]
    for m in MODELS:
        for arm in SHOW:
            data = np.stack([a["p"]] * 2) if arm == "p" else per_seed[m, arm].mean(0)
            for e, p in epochs(data, m):
                for period, sl in PERIODS:
                    q = skill._metrics(p[sl], y[sl])
                    for band in bs.BANDS:
                        portion = skill._band_slice(band)
                        chunk = p[sl, :, portion]
                        yield dict(
                            model=m,
                            arm=arm,
                            epoch=e,
                            period=period,
                            band=skill._band_name(band),
                            n_cells=chunk[0].size,
                            forecast_mean=chunk.mean(),
                            target_mean=y[sl, :, portion].mean(),
                            **points(q, np.s_[:, portion]),
                        )


def members(a, w):
    groups = (
        ("train", probe.TRAIN, slice(88)),
        ("held", probe.HOLD, slice(88)),
        ("future", probe.TRAIN, slice(88, 115)),
        ("both", probe.HOLD, slice(88, 115)),
    )
    rows, individual = [], []
    p, y = a["src_p"], a["src_y"]
    for i, m in enumerate(MODELS):
        mix = np.take(w[i], [l - 2 for l in tr.LEADS], axis=-1)[:, None, None]
        for arm in SHOW:
            if arm == "p":
                x = np.stack([p, p])
            else:
                k = tr.ARMS.index("VG" if arm == "W" else arm)
                x = a["src"][i, k].mean(0)
                if arm == "W":
                    x = p + mix * (x - p)
            for e, forecast in epochs(x, m, tr.LEADS):
                for group, ids, sl in groups:
                    pred, obs = (v[list(ids), sl].swapaxes(0, 1) for v in (forecast, y))
                    q = skill._metrics(pred, obs)
                    for lead in (*tr.LEADS, 0):
                        ix = np.s_[...] if lead == 0 else np.s_[..., tr.LEADS.index(lead)]
                        rows.append(
                            dict(
                                model=m,
                                arm=arm,
                                epoch=e,
                                sample=group,
                                lead=lead,
                                n_members=len(ids),
                                n_cells=72 if lead == 0 else 12,
                                **points(q, ix),
                            )
                        )
                    if e == "locked":
                        for j, member in enumerate(ids):
                            individual.append(
                                dict(model=m, arm=arm, sample=group, member=member + 1, **points(q, j))
                            )
    return dict(members=rows, individual=individual)


def tables(a, draws=10000):
    stats = reliability(a["cal"], a["cal_y"], a["cal_p"])
    w = stats[0]
    per_seed, forecast = build(a, w)
    result = dict(
        calibration=list(calibration(stats)),
        **skill_tables(a["truth"][-23:], forecast, draws),
        robustness=list(robustness(a["truth"], forecast, draws)),
        transfer=list(transfer(a, per_seed)),
        **members(a, w),
    )
    require({k: len(rows) for k, rows in result.items()} == COUNTS, "Incomplete state comparisons")
    return result, w, per_seed, forecast
