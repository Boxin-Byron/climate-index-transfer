"""Publish only aggregate summaries after complete independent forecast replay."""

import argparse
from pathlib import Path
import numpy as np

from ocean_cell import contract as base
from ocean_cell.contract import require
from ocean_geo import contract as geo, report as csv
from ocean_state import training as tr, predict, scores, mechanism

SOURCES = (
    "ocean_state/report.py",
    "ocean_state/scores.py",
    "ocean_state/mechanism.py",
    "ocean_state/predict.py",
    "ocean_shift/scores.py",
    "ocean_geo/skill.py",
    "ocean_geo/report.py",
    "ocean_geo/branch_stats.py",
)
SIZES = {**scores.COUNTS, **mechanism.COUNTS}


def ready(root):
    from validation.replay_state_forecasts import DEPENDENCIES

    ctl, fit = predict.context(root)
    doc, fh = base.read_seal(root, "forecasts")
    index = doc["index"]
    require(
        doc == dict(version=1, control=ctl, index=index)
        and set(index) == set(map(predict.tag, predict.JOBS))
        and len(set(index.values())) == 264
        and all(base.valid_hash(h) for h in index.values()),
        "Incomplete forecast set",
    )
    review, rh = base.read_seal(root, "forecast_review")
    parts = {n: base.read_seal(root / "forecast_parts", n)[1] for n in ("p0", "p1", "p2", "p3")}
    require(
        review
        == dict(
            version=1,
            forecasts=fh,
            checker=base.digest(base.REPO / "validation/replay_state_forecasts.py"),
            dependencies=geo.hashes(DEPENDENCIES),
            parts=parts,
            cells=264,
            states=58320,
            max_abs=review["max_abs"],
        )
        and 0 <= review["max_abs"] <= 1e-5,
        "Forecast replay incomplete",
    )
    return ctl, fit, index, fh, rh


def allocate():
    a = {k: np.full((*s, 12, 22), np.nan) for k, s in predict.MAIN.items()}
    a.update({k: np.full((*s, 12, len(tr.LEADS)), np.nan) for k, s in predict.EXTRA.items()})
    a["theta"] = np.full((7, 12, 22), np.nan)
    return a


def collect(root, proof):
    ctl, fit, index, _, _ = proof
    a = allocate()
    for l, s in predict.JOBS:
        data, _ = predict.read_result(root, ctl, (l, s), index[predict.tag((l, s))])
        for key, x in data.items():
            j = tr.LEADS.index(l) if key in predict.EXTRA else l - 2
            a[key][..., s - 1, j] = x
        cell = tr.cells.CellKey("A", l, s, 42)
        summary = tr.receipt(root, "main", cell, ctl["design"], fit["main/" + geo.identifier(cell)])[2]
        a["theta"][:, s - 1, l - 2] = summary["theta"]
    require(
        all(np.isfinite(v).all() for v in a.values())
        and all((a[k] == a[k][..., :1]).all() for k in ("truth", "fit_truth", "cal_y", "src_y")),
        "Missing forecasts or inconsistent target dates",
    )
    return a


def calculate(a, draws=10000):
    core, w, per_seed, forecast = scores.tables(a, draws)
    result = {**core, **mechanism.tables(a, w, per_seed, forecast)}
    require({k: len(v) for k, v in result.items()} == SIZES, "Incomplete report")
    return result


def run(root):
    dest = root / "scores"
    require(not dest.is_symlink(), "Linked score directory")
    proof = ready(root)
    code = geo.hashes(SOURCES)
    rows = calculate(collect(root, proof))
    require(ready(root) == proof and geo.hashes(SOURCES) == code, "Sources changed while scoring")
    files = {}
    for name, table in rows.items():
        path = dest / (name + ".csv")
        base.keep_or_publish(path, csv.csv_bytes(table))
        files[path.name] = base.digest(path)
        print(name, len(table), flush=True)
    require(set(files) == {p.name for p in dest.iterdir()}, "Unexpected file in scores")
    return base.seal(
        root,
        "report",
        dict(
            version=1,
            forecasts=proof[3],
            forecast_review=proof[4],
            code=code,
            rows=SIZES,
            files=files,
            draws=10000,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "data"):
        p.add_argument("--" + name, required=True, type=Path)
    print("Signed report", run(p.parse_args().root))
