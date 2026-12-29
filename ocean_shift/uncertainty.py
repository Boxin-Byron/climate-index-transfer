"""Estimate uncertainty in signed changes, conditional on the pilot mean maps."""

import argparse
from pathlib import Path
import numpy as np
from ocean_cell import contract as base
from ocean_cell.contract import require
from ocean_geo import contract as geo, report as csv
from ocean_shift import drift, experiment as ex, report, scores

SOURCES = ("ocean_shift/SENSITIVITY.md", "ocean_shift/uncertainty.py", *report.SOURCES)


def reviewed(root):
    from validation.check_shift_scores import DEPENDENCIES

    doc, h = base.read_seal(root, "report")
    record, ticket = base.read_seal(root, "score_review")
    require(
        record
        == dict(
            version=1,
            report=h,
            checker=base.digest(base.REPO / "validation/check_shift_scores.py"),
            dependencies=geo.hashes(DEPENDENCIES),
            draws=10000,
            rows=report.SIZES,
        )
        and doc["sources"] == geo.hashes(report.SOURCES)
        and doc["rows"] == report.SIZES
        and set(doc["files"]) == {n + ".csv" for n in report.SIZES}
        and all(base.digest(root / "scores" / name) == sig for name, sig in doc["files"].items()),
        "Unaudited score archive",
    )
    return ticket, doc["inputs"]


def changes(p, y):
    # Last axis is the grid of lead / target-season cells.
    b = p - y
    return dict(
        forecast=p.mean(-1), target=y.mean(-1), bias=b.mean(-1), rms_bias=np.sqrt(np.mean(b**2, axis=-1))
    )


def samples(raw, model, truth, block, draws):
    left = scores.block_weights(15, block, draws, 20261230)
    right = scores.block_weights(23, block, draws, 20261228)
    diff = np.concatenate((-left, right), axis=1)
    dp, dy = diff @ model, diff @ truth
    values = np.vstack((raw[:, :15] @ left.T, raw[:, 15:] @ right.T))
    phi = drift.decompose(values)
    require(
        np.max(abs(phi.sum(0) - dp[0].mean(-1))) <= 1e-5,
        "Conditional drift differs from original forecasts",
    )
    return dp, dy, phi


def tables(main, archive, draws=10000):
    require(np.array_equal(archive["truth"], main["truth"]), "Different time periods")
    y = main["truth"][50:, :, 11:].reshape(38, 132)
    all_rows = []
    for i, m in enumerate(geo.MODELS):
        p = main["forecast"][i, :, :, 50:, :, 11:].mean(1).reshape(4, 38, 132)
        raw = archive["pred"][i, :, :, 65:, :, 11:].mean((0, 3, 4))
        require(
            raw.shape == (16, 38)
            and abs(raw[0, :15] - p[0, :15].mean(1)).max() <= 1e-5
            and abs(raw[-1, 15:] - p[0, 15:].mean(1)).max() <= 1e-5,
            "Period endpoints differ",
        )
        by_block = {b: samples(raw, p, y, b, draws) for b in (2, 3, 5)}
        for j, a in enumerate(ex.ARMS):
            for b, (dp, dy, phi) in by_block.items():
                metrics = changes(dp[j], dy)
                metrics["vs_R"] = (dp[j] - dp[0]).mean(-1)
                if j == 0:
                    metrics.update(zip(drift.FACTORS, phi))
                for name, v in metrics.items():
                    require(v.shape == (draws + 1,) and np.isfinite(v).all(), "Nonfinite drift")
                    lo, hi = np.quantile(v[1:], (0.025, 0.975))
                    all_rows.append(dict(model=m, arm=a, block=b, metric=name, value=v[0], lo=lo, hi=hi))
        del by_block
    return all_rows


def run(root, previous, reference):
    code = geo.hashes(SOURCES)
    certified = reviewed(root)
    ticket = ex.ready(root)
    doc, _ = base.read_seal(root, "drift")
    pilot = geo.read_arrays(
        root / "drift.npz", doc["archive"], dict(pred=(3, 5, 16, 103, 12, 22), truth=(88, 12, 22))
    )
    main, inputs = report.collect(root, previous, reference)
    require(inputs == certified[1], "Forecast lineage changed")
    rows = tables(main, pilot)
    require(
        len(rows) == 225
        and reviewed(root) == certified
        and ex.ready(root) == ticket
        and geo.hashes(SOURCES) == code,
        "Changed uncertainty inputs",
    )
    path = root / "uncertainty.csv"
    base.keep_or_publish(path, csv.csv_bytes(rows))
    return base.seal(
        root,
        "uncertainty",
        dict(
            version=1,
            drift_review=ticket,
            score_review=certified[0],
            code=code,
            files={path.name: base.digest(path)},
            rows=len(rows),
            draws=10000,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print("Uncertainty", run(args.root, args.previous, args.reference))
