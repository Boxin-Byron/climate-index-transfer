"""Gate scoring on complete independent forecasts and publish development aggregates."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo, report as csv
from ocean_shift import experiment as ex, predict, scores, mechanism

SOURCES = (
    "ocean_shift/report.py",
    "ocean_shift/scores.py",
    "ocean_shift/mechanism.py",
    "ocean_shift/repeat.py",
    *csv.SOURCES,
)
SHARED = ("truth", "fit_truth", "persistence")
SIZES = dict(
    cells=3696,
    axes=476,
    bands=98,
    comparisons=189,
    robustness=9,
    factorial=63,
    transfer=324,
    learning=144,
    members=336,
    transition=2808,
    reliance=96,
    thermal=624,
    extremes=96,
)


def verified(root, previous, reference):
    from validation.replay_shift_forecasts import CHECKER, DEPENDENCIES

    control, index, _, _ = predict.frozen(root, previous, reference)
    doc, fh = base.read_seal(root, "forecasts")
    outputs = doc["index"]
    require(
        doc == dict(version=1, control=control, index=outputs)
        and set(outputs) == set(index)
        and len(set(outputs.values())) == 5040
        and all(base.valid_hash(v) for v in outputs.values()),
        "Invalid forecast coverage",
    )
    review, rh = base.read_seal(root, "forecast_review")
    directory = root / "forecast_parts"
    parts = {f"p{i}": base.read_seal(directory, f"p{i}")[1] for i in range(4)}
    require(
        review
        == dict(
            version=1,
            forecasts=fh,
            checker=base.digest(base.REPO / CHECKER),
            dependencies=geo.hashes(DEPENDENCIES),
            parts=parts,
            main=3960,
            members=1080,
            max_abs=review["max_abs"],
        )
        and 0 <= review["max_abs"] <= 1e-5,
        "Forecast review not verified",
    )
    inputs = {k: control[k] for k in ("design", "selection", "fit_review")}
    inputs.update(repeat_review=base.read_seal(root, "repeat_review")[1], forecasts=fh, forecast_review=rh)
    return control, index, outputs, inputs


def initialize():
    shapes = {
        k: shape + (12, 22) if k in SHARED else (3, 4, 5, *shape[1:], 12, 22)
        for k, shape in predict.SHAPES["main"].items()
    }
    shapes.update(member_pred=(3, 4, 5, 2, 21, 139, 12, 6), member_truth=(21, 139, 12, 6))
    return {k: np.full(shape, np.nan) for k, shape in shapes.items()}


def record(arrays, group, key, data):
    m, j = geo.MODELS.index(key.model), geo.SEEDS.index(key.seed)
    pos = (key.season - 1, key.lead - 2 if group == "main" else ex.PROBE.index(key.lead))
    for k, v in data.items():
        name = k if group == "main" else ("member_pred" if k == "forecast" else "member_truth")
        if k in SHARED:
            slot = arrays[name][(Ellipsis, *pos)]
            if m == j == 0:
                slot[:] = v
            require(np.array_equal(slot, v), "Inconsistent truth or persistence")
        else:
            arrays[name][(m, slice(None), j, Ellipsis, *pos)] = v


def collect(root, previous, reference):
    control, index, outputs, inputs = verified(root, previous, reference)
    arrays = initialize()
    for group in ex.SETS:
        for task in ex.runs(group):
            key = cells.CellKey(*task)
            tag = group + "/" + geo.identifier(key)
            data, _ = predict.read_result(root, group, key, control, index, outputs[tag])
            record(arrays, group, key, data)
    require(all(np.isfinite(v).all() for v in arrays.values()), "Incomplete archives")
    for k in ("truth", "fit_truth", "member_truth"):
        require((arrays[k] == arrays[k][..., :1]).all(), "Target varies across leads")
    return arrays, inputs


def calculate(arrays, draws=10000):
    result = scores.tables(arrays, draws)
    result.update(mechanism.tables(arrays, draws))
    require({k: len(v) for k, v in result.items()} == SIZES, "Missing published measures")
    return result


def run(root, previous, reference):
    dest = root / "scores"
    require(not dest.is_symlink() and not (root / "report.sha256").exists(), "Invalid score destination")
    src = geo.hashes(SOURCES)
    arrays, inputs = collect(root, previous, reference)
    result = calculate(arrays)
    require(
        verified(root, previous, reference)[3] == inputs and geo.hashes(SOURCES) == src, "Forecasts changed"
    )
    files = {}
    for name, rows in result.items():
        filename = name + ".csv"
        base.keep_or_publish(dest / filename, csv.csv_bytes(rows))
        files[filename] = base.digest(dest / filename)
        print(name, len(rows), flush=True)
    require(set(p.name for p in dest.iterdir()) == set(files), "Unexpected tables")
    return base.seal(root, "report", dict(version=1, inputs=inputs, sources=src, rows=SIZES, files=files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "reference"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    print("Report", run(a.root, a.previous, a.reference))
