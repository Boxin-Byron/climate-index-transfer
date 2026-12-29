"""Describe the two checkpoints before opening development forecasts. Never reselect."""

import argparse
from pathlib import Path

import numpy as np

from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo, report, skill
from ocean_rank import evaluate, train

CODE = ("ocean_rank/learning.py", "ocean_geo/skill.py", "ocean_geo/branch_stats.py", "ocean_geo/report.py")


def summarize(name, width, y, forecasts, loss):
    require(
        y.shape == (65, 12, 22)
        and forecasts.shape == (5, 2, 65, 12, 22)
        and loss.shape == (5, 4, 12, 22)
        and all(np.isfinite(v).all() for v in (y, forecasts, loss)),
        "Incomplete inner forecast cube",
    )
    ensemble = forecasts.mean(axis=0, dtype=np.float64)
    for band in geo.BANDS:
        span = skill._band_slice(band)
        target = train.target_epoch(cells.CellKey(name, band[0], 1, 42))
        for j, epoch in enumerate(geo.PRE):
            row = dict(
                model=name,
                width=width,
                band=skill._band_name(band),
                epoch=epoch,
                locked=int(target == epoch),
                n_cells=12 * (band[1] - band[0] + 1),
                cmip_mse=float(loss[:, epoch - 1, :, span].mean()),
            )
            for period, years in (("early", slice(0, 50)), ("late", slice(50, 65))):
                stats = skill._metrics(ensemble[j, years, :, span], y[years, :, span])
                row.update(
                    {f"{period}_{k}": float(stats[k].mean()) for k in ("rmse", "r", "bias", "sd_ratio")}
                )
            yield row


def run(root, previous):
    meta, index, _, prior = evaluate.verified(root, previous)
    code = geo.hashes(CODE)
    rows = []
    y = np.full((65, 12, 22), np.nan)
    for m in geo.MODELS:
        pred = np.full((3, 5, 2, 65, 12, 22), np.nan)
        loss = np.full((3, 5, 4, 12, 22), np.nan)
        for z, seed in enumerate(geo.SEEDS):
            for i, season in enumerate(geo.SEASONS):
                for j, lead in enumerate(geo.LEADS):
                    key = cells.CellKey(m, lead, season, seed)
                    tag = geo.identifier(key)
                    old = geo.inner_receipt(
                        previous, key, train.BASELINE["protocol"], prior["development"][tag]
                    )[2]
                    if m == "A" and z == 0:
                        y[:, i, j] = old["truth"]
                    for k, width in enumerate(evaluate.WIDTHS):
                        d = (
                            old
                            if width == 2
                            else train.read_fit(
                                root, meta["protocol"], width, key, index[f"r{width}/{tag}"]
                            )[2]
                        )
                        require(np.array_equal(y[:, i, j], d["truth"]), "Mismatched inner truth")
                        pred[k, z, :, :, i, j] = d["base" if width == 2 else "forecast"]
                        loss[k, z, :, i, j] = d["epoch_mse"]
        for width, x, curve in zip(evaluate.WIDTHS, pred, loss):
            rows.extend(summarize(m, width, y, x, curve))
        print("Checked", m, len(rows), "rows", flush=True)
    require(
        len(rows) == 54 and code == geo.hashes(CODE) and evaluate.verified(root, previous)[0] == meta,
        "Learning inputs changed",
    )
    base.keep_or_publish(root / "learning.csv", report.csv_bytes(rows))
    return base.seal(
        root,
        "learning",
        dict(
            version=1,
            inner_review=meta["inner_review"],
            code=code,
            rows=len(rows),
            csv=base.digest(root / "learning.csv"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--previous", required=True, type=Path)
    args = p.parse_args()
    print("Learning", run(args.root, args.previous))
