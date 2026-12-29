"""Paired skill and the prespecified two-by-two contrasts at fixed epochs."""

import numpy as np

from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, skill
from ocean_shift.experiment import ARMS

LONG = (13, 23)
CONTRASTS = {
    "separate": (-0.5, 0.5, -0.5, 0.5),
    "perturb": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1, -1, -1, 1),
}


def predictions(arrays):
    y = arrays["truth"][-23:]
    samples = arrays["forecast"]
    require(
        samples.shape == (3, 4, 5, 88, 12, 22) and np.isfinite(samples).all() and y.shape == (23, 12, 22),
        "Incomplete main grid",
    )
    data = {}
    comparisons = []
    for i, m in enumerate(skill.MODELS):
        keys = [m + "_" + k for k in ARMS]
        for key, p in zip(keys, samples[i]):
            data[key] = p[:, -23:]
        r, s, p, sp = keys
        comparisons.extend([(sp, r), (s, r), (p, r), (sp, s), (sp, p)])
        comparisons.extend((k, ref) for k in (r, sp) for ref in ("persistence", "zero"))
    data["persistence"] = arrays["persistence"][None]
    data["zero"] = np.zeros_like(y)[None]
    return y, data, comparisons


def pair_rows(pairs, score, boot, leave, forecast, draws):
    for model, ref in pairs:
        rms = bs._rmse(forecast[model], forecast[ref])
        for band in skill.BANDS:
            row = skill._comparison(model, ref, band, score, boot, draws)
            sl = skill._band_slice(band)
            diff = (leave[model] - leave[ref])[:, :, sl].mean((1, 2))
            lo, hi = np.nan, np.nan
            if band == LONG and model.endswith("_SP") and ref.endswith("_R"):
                lo, hi, _ = bs._interval(boot[model][band]["rmse"] - boot[ref][band]["rmse"], 0.025 / 3)
            yield dict(
                **row,
                family_lo=lo,
                family_hi=hi,
                leave_one_min=diff.min(),
                leave_one_max=diff.max(),
                change_rms=rms[:, sl].mean(),
            )


def factorial(score, boot):
    for model in skill.MODELS:
        names = [model + "_" + a for a in ARMS]
        for effect, coef in CONTRASTS.items():
            for band in skill.BANDS:
                span = skill._band_slice(band)
                diff = sum(w * boot[k][band]["rmse"] for k, w in zip(names, coef))
                lo, hi, _ = bs._interval(diff)
                change = {
                    field: float(sum(w * score[k][field][:, span].mean() for k, w in zip(names, coef)))
                    for field in ("rmse", "r", "bias2", "mse")
                }
                yield dict(
                    model=model,
                    effect=effect,
                    band=skill._band_name(band),
                    delta_rmse=change["rmse"],
                    lo=lo,
                    hi=hi,
                    delta_r=change["r"],
                    delta_bias2=change["bias2"],
                    delta_centered=change["mse"] - change["bias2"],
                )


def block_weights(n, size, draws, seed):
    starts = np.random.default_rng(seed).integers(0, n, size=(draws, (n + size - 1) // size))
    idx = ((starts[..., None] + np.arange(size)) % n).reshape(draws, -1)[:, :n]
    # First row is the point estimate with each observed year used once.
    return np.vstack((np.full((1, n), 1 / n), (idx[..., None] == np.arange(n)).sum(1) / n))


def moments(error, middle, late):
    before = bs._moment(middle, error[:15])
    after = bs._moment(late, error[15:])
    mse = bs._moment(late, error[15:] ** 2)
    return dict(
        rmse=np.sqrt(mse).mean(1),
        bias2=(after**2).mean(1),
        centered=(mse - after**2).mean(1),
        gap_ms=((after - before) ** 2).mean(1),
    )


def robustness(arrays, draws):
    span = skill._band_slice(LONG)
    for i, m in enumerate(skill.MODELS):
        errors = [
            (arrays["forecast"][i, k, :, 50:, :, span].mean(0) - arrays["truth"][50:, :, span]).reshape(
                38, -1
            )
            for k in (3, 0)
        ]
        for size in (2, 3, 5):
            w = block_weights(15, size, draws, 20261230), block_weights(23, size, draws, 20261228)
            a, b = (moments(v, *w) for v in errors)
            delta = a["rmse"] - b["rmse"]
            lo, hi, _ = bs._interval(delta[1:])
            flo, fhi, _ = bs._interval(delta[1:], 0.025 / 3)
            row = dict(model=m, block=size, delta_rmse=delta[0], lo=lo, hi=hi, family_lo=flo, family_hi=fhi)
            for key in ("bias2", "centered", "gap_ms"):
                diff = a[key] - b[key]
                row["delta_" + key] = diff[0]
                row[key + "_lo"], row[key + "_hi"], _ = bs._interval(diff[1:])
            yield row


def tables(arrays, draws=10000):
    y, members, pairs = predictions(arrays)
    weights = bs._weights(bs.bootstrap_indices(draws))
    score, boot, leave, forecast = {}, {}, {}, {}
    cells, axes, bands = [], [], []
    for name, x in members.items():
        p = forecast[name] = x.mean(0)
        metrics = score[name] = skill._metrics(p, y)
        boot[name] = skill._bootstrap_bands(p, y, weights)
        omitted = p[None] if len(x) == 1 else (x.sum(0) - x) / 4
        leave[name] = np.sqrt(((omitted - y) ** 2).mean(1))
        for i, s in enumerate(skill.SEASONS):
            for j, l in enumerate(skill.LEADS):
                cells.append(dict(model=name, season=s, lead=l, **skill._aggregate(metrics, (i, j))))
        for axis, labels in (("lead", skill.LEADS), ("season", skill.SEASONS)):
            for k, label in enumerate(labels):
                pos = (slice(None), k) if axis == "lead" else (k, slice(None))
                axes.append(dict(model=name, axis=axis, value=label, **skill._aggregate(metrics, pos)))
        for band in skill.BANDS:
            pos = (slice(None), skill._band_slice(band))
            bands.append(dict(model=name, band=skill._band_name(band), **skill._aggregate(metrics, pos)))
    return dict(
        cells=cells,
        axes=axes,
        bands=bands,
        comparisons=list(pair_rows(pairs, score, boot, leave, forecast, draws)),
        robustness=list(robustness(arrays, draws)),
        factorial=list(factorial(score, boot)),
    )
