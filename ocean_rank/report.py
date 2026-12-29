"""Paired scores, intervention diagnostics and spectral decomposition of the locked experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import assess, attribution, branch_stats as bs, contract as geo, report as old, skill
from ocean_rank import evaluate as ev
from validation.replay_rank_outer import CHECKER_CODE

SOURCES = ("ocean_rank/report.py", "ocean_geo/report.py", "ocean_geo/skill.py", "ocean_geo/branch_stats.py")
LONG = (13, 23)
CHECKER = "validation/replay_rank_outer.py"


def verified(root, previous):
    lock = ev.frozen(root, previous)
    forecasts, oh = base.read_seal(root, "forecasts")
    outer = forecasts["outer"]
    require(
        forecasts == dict(version=1, control=lock.control, outer=outer)
        and set(outer) == set(lock.heads)
        and all(base.valid_hash(h) for h in outer.values())
        and len(set(outer.values())) == 3960,
        "Unexpected forecasts",
    )
    review, rh = base.read_seal(root, "outer_review")
    hashes = geo.hashes(CHECKER_CODE)
    fields = dict(
        version=1, forecasts=oh, checker=hashes[CHECKER], checker_code=hashes, cells=3960, states=11880
    )
    limits = review["max_checks"]
    require(
        all(base.encode(review.get(k)) == base.encode(v) for k, v in fields.items())
        and 0 <= review["max_abs"] <= 1e-4
        and 0 <= review["max_projection_rel"] <= 1e-6
        and len(limits) == 3
        and all(0 <= x <= tol for x, tol in zip(limits, (1e-5, 1e-6, 1e-5))),
        "Missing or mismatched independent replay",
    )
    inputs = {k: lock.control[k] for k in ("protocol", "selection", "inner_review")}
    return lock, outer, dict(**inputs, forecasts=oh, outer_review=rh)


def collect(root, previous):
    lock, index, inputs = verified(root, previous)
    assess.check_tree(root / "outer")
    shared = {"truth": 23, "persistence": 23, "fit_truth": 70}
    arrays = {
        k: np.full((3, 3, 5, *s[1:], 12, 22), np.nan) for k, s in ev.SHAPES.items() if k not in shared
    }
    arrays.update({k: np.full((n, 12, 22), np.nan) for k, n in shared.items()})
    for task in base.tasks():
        key = cells.CellKey(*task)
        tag = geo.identifier(key)
        data, _ = ev.read(root, key, ev.spec(root, lock, key), index[tag])
        pos = (key.season - 1, key.lead - 2)
        i, j = geo.MODELS.index(key.model), geo.SEEDS.index(key.seed)
        if i == j == 0:
            head = geo.read_arrays(
                geo.cell(previous, "refit", key) / "head.npz", lock.heads[tag]["head"], assess.HEAD_SHAPES
            )
            arrays["fit_truth"][(slice(None), *pos)] = head["truth"]
            for k in ("truth", "persistence"):
                arrays[k][(slice(None), *pos)] = data[k]
        for k, v in data.items():
            if k in shared:
                require(np.array_equal(arrays[k][(slice(None), *pos)], v), "Mismatched target or reference")
            else:
                arrays[k][(slice(None), i, j, Ellipsis, *pos)] = v
    require(all(np.isfinite(v).all() for v in arrays.values()), "Incomplete cell cube")
    for name in ("truth", "fit_truth"):
        require((arrays[name] == arrays[name][:, :, :1]).all(), "Truth varies by lead")
    return arrays, inputs


def members(arrays):
    y = arrays["truth"]
    predictions = {}
    pairs = []
    for i, m in enumerate(geo.MODELS):
        two, four, eight = (m + str(w) for w in ev.WIDTHS)
        for k, w in enumerate(ev.WIDTHS):
            predictions[m + str(w)] = arrays["forecast"][k, i]
        for k in (1, 2):
            predictions[m + str(ev.WIDTHS[k]) + "cut"] = arrays["truncated"][k, i]
        pairs.extend(
            [(four, two), (eight, two), (eight, four), (four + "cut", four), (eight + "cut", eight)]
        )
        pairs.extend((x, ref) for x in (two, four, eight) for ref in ("persistence", "zero"))
    predictions.update(persistence=arrays["persistence"][None], zero=np.zeros_like(y)[None])
    return predictions, pairs


def skills(arrays, draws):
    y = arrays["truth"]
    predictions, pairs = members(arrays)
    weights = bs._weights(bs.bootstrap_indices(draws))
    scores, boot, leave, forecasts = {}, {}, {}, {}
    cell, axes, bands, comparisons = [], [], [], []
    for model, x in predictions.items():
        f = forecasts[model] = x.mean(axis=0)
        metrics = scores[model] = skill._metrics(f, y)
        boot[model] = skill._bootstrap_bands(f, y, weights)
        omitted = f[None] if len(x) == 1 else (x.sum(0) - x) / 4
        leave[model] = np.sqrt(((omitted - y) ** 2).mean(1))
        for i, season in enumerate(geo.SEASONS):
            for j, lead in enumerate(geo.LEADS):
                cell.append(
                    dict(model=model, season=season, lead=lead, **skill._aggregate(metrics, (i, j)))
                )
        for axis, values in (("lead", geo.LEADS), ("season", geo.SEASONS)):
            for j, value in enumerate(values):
                sel = (slice(None), j) if axis == "lead" else (j, slice(None))
                axes.append(dict(model=model, axis=axis, value=value, **skill._aggregate(metrics, sel)))
        for band in skill.BANDS:
            sel = (slice(None), skill._band_slice(band))
            bands.append(dict(model=model, band=skill._band_name(band), **skill._aggregate(metrics, sel)))
    for model, ref in pairs:
        change = bs._rmse(forecasts[model], forecasts[ref])
        for band in skill.BANDS:
            row = skill._comparison(model, ref, band, scores, boot, draws)
            lo, hi = np.nan, np.nan
            if band == LONG and ref == model[0] + "2":
                diff = boot[model][band]["rmse"] - boot[ref][band]["rmse"]
                lo, hi, _ = bs._interval(diff, 0.025 / 6)
            span = skill._band_slice(band)
            omitted = (leave[model] - leave[ref])[:, :, span].mean((1, 2))
            comparisons.append(
                dict(
                    **row,
                    family_lo=lo,
                    family_hi=hi,
                    leave_one_min=omitted.min(),
                    leave_one_max=omitted.max(),
                    change_rms=change[:, span].mean(),
                )
            )
    return dict(cells=cell, axes=axes, bands=bands, comparisons=comparisons)


def directions(width, data):
    """Separate the error cost of the removed output from its alignment with the missing signal."""
    y = data["truth"]
    for i, name in enumerate(geo.MODELS):
        spectrum = data["singular"][i]
        energy = (spectrum**2).sum(axis=1)
        require((energy > 0).all(), "No geographic readout")
        tail = (spectrum[:, 2:] ** 2).sum(axis=1) / energy
        full, cut = (data[k][i].mean(axis=0) for k in ("forecast", "truncated"))
        q = full - cut
        bias2 = (full - y).mean(0) ** 2 - (cut - y).mean(0) ** 2
        dmse = ((full - y) ** 2 - (cut - y) ** 2).mean(0)
        ms = (q**2).mean(0)
        match = 2 * (q * (y - cut)).mean(0)
        require(np.allclose(dmse, ms - match, atol=1e-12, rtol=1e-10), "Truncation decomposition failed")
        for band in skill.BANDS:
            sl = skill._band_slice(band)
            s = spectrum[..., sl].mean((0, 2, 3))
            yield dict(
                width=width,
                model=name,
                band=skill._band_name(band),
                n_cells=dmse[:, sl].size,
                **{f"s{j}": v for j, v in enumerate(s, 1)},
                tail_fraction=tail[..., sl].mean(),
                change_rms=np.sqrt(ms[:, sl]).mean(),
                increment_mean=q[..., sl].mean(),
                increment_ms=ms[:, sl].mean(),
                alignment=match[:, sl].mean(),
                delta_mse=dmse[:, sl].mean(),
                delta_bias2=bias2[:, sl].mean(),
                delta_centered_mse=(dmse - bias2)[:, sl].mean(),
            )


def thermal(width, data):
    groups = [("lead", str(l), (l, l)) for l in geo.LEADS]
    groups.extend(("band", skill._band_name(v), v) for v in skill.BANDS)
    for i, m in enumerate(geo.MODELS):
        for j, pattern in enumerate(("heat", "tilt", "west")):

            def response(field):
                x = data[field][i]
                return (x[:, 2 * j] - x[:, 2 * j + 1]) / (2 * attribution.HEAT)

            raw = response("thermal")
            full = raw.mean(0)
            low = response("thermal_cut").mean(0)
            member = raw.mean(1)
            same = (member > 0).all(0) | (member < 0).all(0)
            for scope, label, band in groups:
                sl = skill._band_slice(band)
                f, c = full[..., sl], low[..., sl]
                yield dict(
                    width=width,
                    model=m,
                    pattern=pattern,
                    scope=scope,
                    group=label,
                    n_cells=f[0].size,
                    gain=f.mean(),
                    rms_gain=np.sqrt((f**2).mean(0)).mean(),
                    cut_gain=c.mean(),
                    cut_rms_gain=np.sqrt((c**2).mean(0)).mean(),
                    positive_cells=int((f.mean(0) > 0).sum()),
                    unanimous_cells=int(same[:, sl].sum()),
                )


def calculate(arrays, draws=10000):
    require(
        (bs.PATHS, bs.SHIFTS, bs.MODELS, bs.SEEDS)
        == (attribution.PATHS, attribution.SHIFTS, geo.MODELS, geo.SEEDS),
        "Mismatched interventions",
    )
    out = skills(arrays, draws)
    out.update(directions=[], thermal=[], extremes=[], projection=[], branch_effects=[], branch_shifts=[])
    for k, width in enumerate(ev.WIDTHS):
        data = {
            key: v if key in ("truth", "fit_truth", "persistence") else v[k] for key, v in arrays.items()
        }
        out["directions"].extend(directions(width, data))
        out["thermal"].extend(thermal(width, data))
        branch = bs.tables(data, draws)
        for key in ("branch_effects", "branch_shifts"):
            out[key].extend(dict(width=width, **row) for row in branch[key])
        projection = old.signal_tables(data)["projection"]
        out["projection"].extend(dict(width=width, **row) for row in projection)
        # The earlier reporter accepts a pair. Keep only the untruncated forecast for each width.
        rows = old.extremes(dict(**data, previous=data["forecast"]))
        out["extremes"].extend(dict(width=width, **row) for row in rows if row["model"] in geo.MODELS)
    return out


def run(root, previous):
    target = root / "scores"
    require(
        not target.is_symlink() and not (root / "report.sha256").exists(), "Unexpected score destination"
    )
    hashes = geo.hashes(SOURCES)
    arrays, inputs = collect(root, previous)
    tables = calculate(arrays)
    require(
        geo.hashes(SOURCES) == hashes and verified(root, previous)[2] == inputs, "Assessment inputs changed"
    )
    sizes, files = {}, {}
    for name, rows in tables.items():
        filename = name + ".csv"
        base.keep_or_publish(target / filename, old.csv_bytes(rows))
        files[filename] = base.digest(target / filename)
        sizes[name] = len(rows)
        print(name, len(rows), flush=True)
    require(set(f.name for f in target.iterdir()) == set(files), "Unexpected score files")
    return base.seal(
        root, "report", dict(version=1, inputs=inputs, sources=hashes, rows=sizes, files=files)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args()
    print("Report", run(args.root, args.previous))
