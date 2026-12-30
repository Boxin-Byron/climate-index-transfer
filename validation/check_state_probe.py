"""Independently replay the source-member physical-state probe and seal its review."""

import argparse
import csv
import io
import math
import os
from pathlib import Path
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

from ocean_cell import contract
from validation import replay_cell as raw
from validation import replay_geo_inner as geo
from validation import replay_memory as audit


REPO = Path(__file__).resolve().parents[1]
PROTOCOL = "61b9c8a9a732f71ccc52af06b635e844d8678c3be5afb556e9abaaf3c74b881a"
CODE = (
    "ocean_state/__init__.py",
    "ocean_state/PROBE.md",
    "ocean_state/probe.py",
    "ocean/perturb.py",
    "ocean_geo/skill.py",
    "ocean_geo/branch_stats.py",
    "ocean_geo/report.py",
    "ocean_rank/train.py",
    "ocean_cell/training.py",
    "ocean_geo/contract.py",
)
DEPENDENCIES = (
    "docs/zenodo-4646653.json",
    "ocean_cell/contract.py",
    "validation/replay_cell.py",
    "validation/replay_geo_inner.py",
    "validation/replay_memory.py",
)
MEMBERS = tuple(i for i in range(21) if (i + 1) % 7)
ROWS = np.arange(11, 99)
LEADS = tuple(range(2, 24))
SEASONS = tuple(range(1, 13))
REFERENCES = ("raw", "relative")
MODELS = ("basic", "memory", "coupled")
BANDS = ((2, 6), (7, 12), (13, 23), (2, 23))
TRUTH_SHAPE = (18, 88, 12, 22)
FORECAST_SHAPE = (2, 3, *TRUTH_SHAPE)
need = audit.need


def regional_series(source):
    """Return S, H and D for each selected member and month, on its own wet support."""
    latitude = np.asarray(source.lat, dtype=np.float64)[:, None]
    longitude = np.asarray(source.lon, dtype=np.float64)[None, :] % 360
    area = np.broadcast_to(np.cos(np.deg2rad(latitude)), source.wet.shape[-2:])
    equator = (abs(latitude) <= 5) & (longitude >= 120) & (longitude <= 280)
    nino = equator & (longitude >= 190) & (longitude <= 240)
    west = np.broadcast_to(np.where(longitude < 200, 1.0, -1.0), area.shape)
    months = min(source.fields.shape[1], 24 + 12 * 99)
    result = np.empty((len(MEMBERS), months, 3), dtype=np.float64)
    for i, member in enumerate(MEMBERS):
        sst = nino & source.wet[member, 0]
        heat = equator & source.wet[member, 1]
        sw, hw = area[sst], area[heat]
        need(sw.sum() > 0 and hw.sum() > 0, "empty wet regional support")
        need(np.any(west[heat] > 0) and np.any(west[heat] < 0), "missing wet zonal-redistribution support")
        sw, hw = sw / sw.sum(), hw / hw.sum()
        pattern = west[heat] - hw @ west[heat]
        norm = np.sqrt(hw @ (pattern**2))
        need(norm > 0, "missing wet zonal-redistribution support")
        s = source.fields[member, :months, 0][:, sst].astype(np.float64)
        h = source.fields[member, :months, 1][:, heat].astype(np.float64)
        result[i, :, 0] = s @ sw
        result[i, :, 1] = h @ hw
        result[i, :, 2] = h @ (hw * pattern / norm)
    need(np.isfinite(result).all(), "invalid regional time series")
    return result


def feature_sets(series, lead, season, relative):
    # Each window and the older reference stay inside the same member.
    end = 24 + 12 * ROWS + season - lead
    need(
        lead in LEADS and season in SEASONS and end.min() >= 134 and end.max() < series.shape[1],
        "invalid causal probe calendar",
    )
    current = series[:, end[:, None] - np.array([2, 1, 0])]
    past = series[:, end[:, None] - np.array([14, 13, 12])]
    c, p = current.mean(axis=2), past.mean(axis=2)
    v = current[:, :, 2] - current[:, :, 0]
    if relative:
        prefix = np.concatenate((np.zeros_like(series[:, :1]), series.cumsum(axis=1)), axis=1)
        background = (prefix[:, end - 14] - prefix[:, end - 134]) / 120
        c, p = c - background, p - background
    basic = np.concatenate((c, v), axis=-1)
    memory = np.concatenate((basic, p), axis=-1)
    coupled = np.stack(
        (c[..., 1] * c[..., 2], c[..., 1] * p[..., 2], p[..., 1] * c[..., 2], p[..., 1] * p[..., 2]),
        axis=-1,
    )
    return basic, memory, np.concatenate((memory, coupled), axis=-1)


def predict_fold(x, y, held):
    """Solve training-member ridge as an augmented least-squares system."""
    train = x[~held].reshape(-1, x.shape[-1])
    target = y[~held].ravel()
    mean, scale = train.mean(axis=0), train.std(axis=0)
    live = scale > 1e-8
    center = target.mean()
    z = (train[:, live] - mean[live]) / scale[live]
    test = (x[held][..., live] - mean[live]) / scale[live]
    # The augmentation corresponds to mean squared residual plus 0.01 ||theta||².
    penalty = np.sqrt(0.01 * len(target)) * np.eye(z.shape[1])
    coef = np.linalg.lstsq(
        np.vstack((z, penalty)), np.concatenate((target - center, np.zeros(z.shape[1]))), rcond=None
    )[0]
    return center + test @ coef


def predictions(source):
    series = regional_series(source)
    labels = source.labels[np.asarray(MEMBERS), 11:99].astype(np.float64)
    need(labels.shape == TRUTH_SHAPE[:-1] and np.isfinite(labels).all(), "invalid probe targets")
    truth = np.repeat(labels[..., None], len(LEADS), axis=-1)
    forecast = np.empty(FORECAST_SHAPE, dtype=np.float64)
    position = np.arange(len(MEMBERS))
    for j, lead in enumerate(LEADS):
        for i, season in enumerate(SEASONS):
            y = labels[:, :, i]
            for ri, relative in enumerate((False, True)):
                for mi, x in enumerate(feature_sets(series, lead, season, relative)):
                    for fold in range(3):
                        held = position % 3 == fold
                        forecast[ri, mi, held, :, i, j] = predict_fold(x, y, held)
    need(np.isfinite(forecast).all(), "invalid independent forecasts")
    return truth, forecast


def scores(forecast, truth):
    """Score each member and cell across the 88 years before aggregating."""
    error = forecast - truth
    mse = (error**2).mean(axis=1)
    fd = forecast - forecast.mean(axis=1, keepdims=True)
    yd = truth - truth.mean(axis=1, keepdims=True)
    fs = np.sqrt((fd**2).mean(axis=1))
    ys = np.sqrt((yd**2).mean(axis=1))
    need(np.all(fs > 0) and np.all(ys > 0), "undefined member-cell correlation")
    r = (fd * yd).mean(axis=1) / (fs * ys)
    values = dict(
        rmse=np.sqrt(mse),
        r=r,
        bias2=error.mean(axis=1) ** 2,
        mse=mse,
        sd_ratio=fs / ys,
        amplitude=(fs - r * ys) ** 2,
    )
    need(all(np.isfinite(v).all() for v in values.values()), "nonfinite probe score")
    return values


def table(truth, forecast):
    result = []
    members = np.arange(len(MEMBERS))
    for ri, ref in enumerate(REFERENCES):
        for mi, model in enumerate(MODELS):
            values = scores(forecast[ri, mi], truth)
            for fold in (0, 1, 2, "all"):
                selected = members if fold == "all" else members[members % 3 == fold]
                for lo, hi in BANDS:
                    band = slice(lo - 2, hi - 1)
                    result.append(
                        dict(
                            reference=ref,
                            model=model,
                            fold=fold,
                            band=f"{lo}-{hi}",
                            n_members=len(selected),
                            n_cells=len(SEASONS) * (hi - lo + 1),
                            **{k: float(v[selected, :, band].mean()) for k, v in values.items()},
                        )
                    )
    return result


def compare_table(payload, rows):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
    need(reader.fieldnames == list(rows[0]), "incorrect probe CSV header")
    observed = list(reader)
    need(len(observed) == len(rows) == 96, "incorrect probe CSV row count")
    for index, (actual, expected) in enumerate(zip(observed, rows), 2):
        need(actual.keys() == expected.keys(), f"incorrect probe CSV fields at row {index}")
        for key, value in expected.items():
            if isinstance(value, float):
                number = float(actual[key])
                correct = math.isfinite(number) and abs(number - value) <= 1e-9
            else:
                correct = actual[key] == str(value)
            need(correct, f"probe CSV differs at row {index}, column {key}")


def read_probe(root):
    doc, sha = geo.seal(root, "probe")
    need(
        set(doc) == {"version", "protocol", "code", "archive", "files", "rows"}
        and type(doc["version"]) is int
        and doc["version"] == 1
        and doc["protocol"] == PROTOCOL
        and type(doc["rows"]) is int
        and doc["rows"] == 96
        and set(doc["code"]) == set(CODE)
        and set(doc["files"]) == {"probe.csv"},
        "invalid probe manifest",
    )
    for name in CODE:
        audit.signed(REPO / name, doc["code"][name])
    csv_payload = geo.signed_payload(root / "probe.csv", doc["files"]["probe.csv"])
    archive_payload = geo.signed_payload(root / "probe.npz", doc["archive"])
    return doc, sha, csv_payload, archive_payload


def decode_archive(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        need(sorted(archive.files) == ["forecast", "truth"], "unexpected probe archive keys")
        truth, forecast = archive["truth"], archive["forecast"]
    for value, shape in ((truth, TRUTH_SHAPE), (forecast, FORECAST_SHAPE)):
        need(
            value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
            "incorrect probe archive shape, dtype or contents",
        )
    return truth, forecast


def compare_predictions(actual, expected):
    observed_y, observed_f = actual
    truth, forecast = expected
    need(np.array_equal(observed_y, truth), "probe targets differ")
    difference = float(np.max(np.abs(observed_f - forecast)))
    need(difference <= 1e-8, "probe forecasts differ beyond tolerance")
    return difference


def hashes():
    return {name: audit.hash_file(REPO / name) for name in DEPENDENCIES}


def run(root, previous, data):
    root, previous, data = map(Path, (root, previous, data))
    paths = [p.resolve() for p in (root, previous, data)]
    need(
        all(
            a != b and a not in b.parents and b not in a.parents
            for i, a in enumerate(paths)
            for b in paths[i + 1 :]
        ),
        "directories overlap",
    )
    checker = audit.hash_file(Path(__file__))
    dependencies = hashes()
    report = read_probe(root)
    _, sha, csv_payload, archive_payload = report
    protocol, ph = geo.seal(previous, "protocol")
    need(ph == PROTOCOL, "unexpected geographic protocol")
    receipts = raw.verify_sources(data, REPO, ("CMIP5",))
    audit.same(
        {k: protocol["raw"][k] for k in receipts},
        {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in receipts.items()},
        "raw CMIP5 evidence differs",
    )
    source = geo.load_source(data, "CMIP5")
    audit.same(
        raw.archive_fingerprint(source, "CMIP5"),
        protocol["archives"]["CMIP5"],
        "decoded CMIP5 evidence differs",
    )
    actual = decode_archive(archive_payload)
    max_abs = compare_predictions(actual, predictions(source))
    compare_table(csv_payload, table(*actual))
    need(
        read_probe(root) == report
        and geo.seal(previous, "protocol")[1] == ph
        and audit.hash_file(Path(__file__)) == checker
        and hashes() == dependencies,
        "artifacts changed during review",
    )
    return dict(version=1, probe=sha, checker=checker, rows=96, max_abs=max_abs, dependencies=dependencies)


def publish(root, doc):
    sha = contract.seal(root, "probe_review", doc)
    need(geo.seal(root, "probe_review") == (doc, sha), "review seal readback differs")
    return sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "data"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print("probe review PASS", publish(args.root, run(args.root, args.previous, args.data)))
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        TypeError,
        IndexError,
        EOFError,
    ) as exc:
        print(f"probe review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
