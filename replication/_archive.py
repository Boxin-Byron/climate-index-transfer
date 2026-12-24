"""Shared paths and read-only checks for the archived lead-7 CNN experiment."""
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DL_ENSO = ROOT / "third_party" / "DL_ENSO"
ARCHIVE = ROOT / "results" / "lead07_ensemble"
SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()
WIDTHS = list(product((30, 50), repeat=2))
SEEDS = (42, 43, 44)
YEARS = list(range(1984, 2018))
MEMBER_COLUMNS = ("season", "width", "seed", "pre_r", "post_r", "delta_r",
                  "pre_rmse_C", "post_rmse_C", "delta_rmse_C")


def unique(directory, pattern):
    """Reject missing or ambiguous observations instead of taking an arbitrary match."""
    files = sorted(directory.glob(pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one {directory / pattern}, found {len(files)}")
    return files[0]


def ensure_unarchived(path):
    path = path.expanduser().resolve()
    if path.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("results/ is a read-only archive. Choose a new directory under runs/.")
    return path


def new_directory(path):
    path = ensure_unarchived(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def read_members(directory=ARCHIVE):
    """Load arrays [stage, width, seed, season, year] with one common truth per season."""
    predictions = np.empty((2, len(WIDTHS), len(SEEDS), len(SEASONS), len(YEARS)))
    truth = np.empty((len(SEASONS), len(YEARS)))
    for i, season in enumerate(SEASONS):
        folder = directory / season
        if len(list(folder.glob("C*H*_seed*.json"))) != len(WIDTHS) * len(SEEDS):
            raise ValueError(f"Expected exactly 12 member JSON files under {folder}")
        for k, (c, h) in enumerate(WIDTHS):
            for j, seed in enumerate(SEEDS):
                src = folder / f"C{c}H{h}_seed{seed}.json"
                record = json.loads(src.read_text(encoding="utf-8"))
                expected = dict(season=season, lead=7, c=c, h=h, seed=seed, years=YEARS)
                if any(record[key] != value for key, value in expected.items()):
                    raise ValueError(f"Incorrect metadata in {src}")
                for key in ("truth", "CMIP5", "SODA"):
                    vector = np.asarray(record[key], dtype=float)
                    if vector.shape != (len(YEARS),) or not np.isfinite(vector).all() or vector.std() == 0:
                        raise ValueError(f"Invalid {key} time series in {src}")
                if (k, j) == (0, 0):
                    truth[i] = record["truth"]
                np.testing.assert_array_equal(truth[i], record["truth"], err_msg=str(src))
                predictions[:, k, j, i] = [record["CMIP5"], record["SODA"]]
    return predictions, truth


def metrics(a, b):
    """Pearson r, RMSE, MAE, bias, and prediction SD along the year axis."""
    err = a - b
    diff = a - a.mean(-1, keepdims=True)
    corr = (diff * (b - b.mean(-1, keepdims=True))).mean(-1) / (a.std(-1) * b.std(-1))
    return np.stack((corr, np.sqrt((err**2).mean(-1)), np.abs(err).mean(-1),
                     err.mean(-1), a.std(-1)), axis=-1)


def member_rows(scores):
    for i, season in enumerate(SEASONS):
        for k, (c, h) in enumerate(WIDTHS):
            for j, seed in enumerate(SEEDS):
                a, b = scores[:, k, j, i, :2]
                yield (season, f"C{c}H{h}", seed, a[0], b[0], b[0]-a[0], a[1], b[1], b[1]-a[1])


def check_csv(directory, members, predictions, truth, *, require_members=True):
    """Recompute summary.csv and members.csv. Author columns need original predictions."""
    scores = metrics(predictions, truth)
    cols = ["pre_r", "pre_rmse", "post_r", "post_rmse"]
    if len(predictions) == 3:
        cols += ["author_r", "author_rmse"]
    with (directory / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["season"] for r in rows] != [*SEASONS, "season_mean"] or any(int(r["members"]) != 12 for r in rows):
        raise ValueError("Unexpected seasons or member counts in summary.csv")
    expected = scores[:, :, :2].transpose(1, 0, 2).reshape(12, len(cols))
    actual = [[float(row[col]) for col in cols] for row in rows]
    np.testing.assert_allclose(actual, np.vstack((expected, expected.mean(0))), atol=1e-8, rtol=0)
    path = directory / "members.csv"
    if require_members or path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        target = list(member_rows(metrics(members, truth)))
        if len(rows) != len(target):
            raise ValueError("Unexpected row count in members.csv")
        for row, values in zip(rows, target):
            if (row["season"], row["width"], int(row["seed"])) != values[:3]:
                raise ValueError("Unexpected member order in members.csv")
            np.testing.assert_allclose([float(row[k]) for k in MEMBER_COLUMNS[3:]], values[3:],
                                       atol=1e-8, rtol=0)
    return scores


def observed_labels(data=DATA, kind="12mon"):
    from scipy.io import netcdf_file

    with netcdf_file(unique(data, f"GODAS.label.{kind}*.nc"), mmap=False) as f:
        labels = f.variables["pr"].data[:, :, 0, 0].astype(float)
    if labels.shape != (36, 12) or not np.isfinite(labels).all() or np.max(abs(labels)) >= 100:
        raise ValueError(f"Invalid GODAS labels ({kind})")
    return labels


def ham_predictions(lead=7, dl_enso=DL_ENSO):
    output = dl_enso / "CNN" / "output"
    if not output.is_dir():
        raise FileNotFoundError(f"{output} missing. Initialize the third_party/DL_ENSO submodule.")
    result = np.array([np.fromfile(output / f"nino34_{lead}month_{m}" / "combination.gdat", "<f4")[2:]
                       for m in range(1, 13)], dtype=float)
    if result.shape != (12, 34) or not np.isfinite(result).all() or result.max() > 100:
        raise ValueError(f"Invalid Ham predictions for lead {lead}")
    return result
