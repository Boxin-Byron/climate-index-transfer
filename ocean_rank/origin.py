"""Exploratory re-indexing of the locked ensemble errors by last observed input month."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, contract as geo, report as output, skill
from ocean_rank import evaluate as ev, learning, report, train

CODE = ("ocean_rank/origin.py", "ocean_rank/learning.py", *report.SOURCES)
BANDS = ((2, 23), (2, 13), (12, 23), (13, 23))


def season_lead(month, band):
    """Target season starts one month before its center. Return zero-based indices."""
    leads = np.arange(band[0], band[1] + 1)
    return (month + leads - 2) % 12, leads - 2


def tables(y, p, period, draws=10000):
    n = len(y)
    require(
        y.shape == (n, 12, 22)
        and p.shape == (3, 3, n, 12, 22)
        and np.isfinite(y).all()
        and np.isfinite(p).all(),
        "Invalid ensemble cube",
    )
    starts = np.random.default_rng(20261228).integers(0, n, size=(draws, (n + 2) // 3))
    years = ((starts[..., None] + np.arange(3)) % n).reshape(draws, -1)[:, :n]
    weights = (years[..., None] == np.arange(n)).sum(1) / float(n)
    rows = []
    for i, model in enumerate(geo.MODELS):
        for k, width in enumerate(ev.WIDTHS):
            forecast = p[k, i]
            score = skill._metrics(forecast, y)
            sampled = np.sqrt(bs._moment(weights, ((forecast - y) ** 2).reshape(n, -1))).reshape(
                draws, 12, 22
            )
            if width == 2:
                reference, ref_draw = score, sampled
                continue
            delta = {name: score[name] - reference[name] for name in ("rmse", "r", "mse", "bias2")}
            diff = sampled - ref_draw
            for band in BANDS:
                for month in range(1, 13):
                    s, l = season_lead(month, band)
                    err = delta["rmse"][s, l]
                    omitted = (err.sum() - err) / (err.size - 1)
                    lo, hi, missing = bs._interval(diff[:, s, l].mean(1))
                    require(missing == 0, "Missing month resamples")
                    cost = delta["bias2"][s, l].mean()
                    dm = delta["mse"][s, l].mean()
                    rows.append(
                        dict(
                            period=period,
                            model=model,
                            width=width,
                            band=skill._band_name(band),
                            month=month,
                            years=n,
                            n_cells=len(l),
                            rmse=score["rmse"][s, l].mean(),
                            ref_rmse=reference["rmse"][s, l].mean(),
                            delta_rmse=err.mean(),
                            lo=lo,
                            hi=hi,
                            delta_r=delta["r"][s, l].mean(),
                            delta_mse=dm,
                            delta_bias2=cost,
                            delta_centered=dm - cost,
                            median_delta=np.median(err),
                            leave_lead_min=omitted.min(),
                            leave_lead_max=omitted.max(),
                            rmse_wins=int((err < 0).sum()),
                        )
                    )
    return rows


def inputs(root, primary):
    result = {}
    for name in ("learning", "report"):
        doc, h = base.read_seal(root, name)
        key = "learning_review" if name == "learning" else "score_review"
        review, rh = base.read_seal(root, key)
        checker = "learning" if name == "learning" else "scores"
        require(
            review[name] == h
            and review["rows"] == doc["rows"]
            and review["version"] == doc["version"] == 1
            and review["checker"] == base.digest(base.REPO / f"validation/check_rank_{checker}.py")
            and review["dependencies"] == geo.hashes(("validation/check_geo_scores.py",)),
            "Incomplete prior verification",
        )
        if name == "learning":
            require(
                doc["inner_review"] == primary["inner_review"]
                and doc["code"] == geo.hashes(learning.CODE)
                and doc["csv"] == base.digest(root / "learning.csv"),
                "Different learning results",
            )
        else:
            require(
                doc["inputs"] == primary
                and doc["sources"] == geo.hashes(report.SOURCES)
                and review["draws"] == 10000,
                "Different primary results",
            )
        result.update({name: h, key: rh})
    return result


def run(root, previous):
    code = geo.hashes(CODE)
    lock, outer, primary = report.verified(root, previous)
    initial = inputs(root, primary)
    _, prior = train.reference(previous)
    values = np.full((3, 3, 5, 88, 12, 22), np.nan)
    y = np.full((88, 12, 22), np.nan)
    for task in base.tasks():
        key = cells.CellKey(*task)
        tag = geo.identifier(key)
        h = prior["development"][tag]
        old = geo.inner_receipt(previous, key, train.BASELINE["protocol"], h)[2]
        data, _ = ev.read(root, key, ev.spec(root, lock, key), outer[tag])
        truth = np.r_[old["truth"], data["truth"]]
        m, j = geo.MODELS.index(key.model), geo.SEEDS.index(key.seed)
        s, l = key.season - 1, key.lead - 2
        if m == j == 0:
            y[:, s, l] = truth
        require(np.array_equal(y[:, s, l], truth), "Target disagreement")
        epoch = geo.PRE.index(train.target_epoch(key))
        values[0, m, j, :65, s, l] = old["base"][epoch]
        values[:, m, j, 65:, s, l] = data["forecast"]
        for k, w in enumerate(train.RANKS, 1):
            new = train.read_fit(root, lock.control["protocol"], w, key, lock.index[f"r{w}/{tag}"])[2]
            require(np.array_equal(new["truth"], old["truth"]), "Unmatched targets")
            values[k, m, j, :65, s, l] = new["forecast"][epoch]
    require((y == y[:, :, :1]).all(), "Targets vary by lead")
    p = values.mean(axis=2)
    rows = []
    for period, span in (
        ("1875-1924", slice(50)),
        ("1930-1944", slice(50, 65)),
        ("1950-1972", slice(65, 88)),
    ):
        rows.extend(tables(y[span], p[:, :, span], period))
    require(
        len(rows) == 864
        and inputs(root, primary) == initial
        and geo.hashes(CODE) == code
        and primary == report.verified(root, previous)[2],
        "Changed sources",
    )
    base.keep_or_publish(root / "origin.csv", output.csv_bytes(rows))
    return base.seal(
        root,
        "origin",
        dict(version=1, **initial, code=code, rows=len(rows), csv=base.digest(root / "origin.csv")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args()
    print("Origin diagnostic", run(args.root, args.previous))
