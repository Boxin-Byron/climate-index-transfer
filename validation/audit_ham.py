"""Read-only audit of the local Ham lead-7 replication. Requires NumPy and SciPy."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file


SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()


def netcdf_path(root, pattern):
    files = sorted((root / "data").glob(pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one data/{pattern} under {root}, found {len(files)}. "
                                "For stored forecasts only, run replication/check_defense_numbers.py.")
    return files[0]


def field_audit(root, source, groups, rows):
    """Derive segment boundaries from identical adjacent overlap, not synthetic CF years."""
    with netcdf_file(netcdf_path(root, source + ".input.*nc"), mmap=True) as f:
        lat = f.variables["lat"][:].copy()
        lon = f.variables["lon"][:].copy()
        np.testing.assert_array_equal(lat[10:13], [-5, 0, 5])
        np.testing.assert_array_equal(lon[38:49], np.arange(190, 241, 5))
        for var in ("sst1" if source == "CMIP5" else "sst", "t300"):
            x = f.variables[var].data
            assert x.shape == (groups * rows, 36, 24, 72)
            gaps = [j for j in range(1, len(x)) if not np.array_equal(x[j - 1, 12:], x[j, :24])]
            np.testing.assert_array_equal(gaps, np.arange(rows, rows * groups, rows))
            assert x.min() > -100 and x.max() < 100
            if var != "t300":
                box = x[:, :, 10:13, 38:49].astype(float)
                sst = np.average(box.mean(-1), weights=np.cos(np.deg2rad(lat[10:13])), axis=-1)
            if source == "GODAS":
                # Year starts are annual. Keep all of row 0 and only the last year of each subsequent row.
                years = np.concatenate([x[0, :24].reshape(2, 12, 24, 72), x[:, 24:]])
                print(source, var, "active grid cells", np.any(years != 0, axis=(0, 1)).sum(),
                      "max_abs_monthly_mean", abs(years.mean(0, dtype=float)).max())
            del x
    with netcdf_file(netcdf_path(root, source + ".label.12mon*.nc"), mmap=False) as f:
        y = f.variables["pr"][:, :, 0, 0].astype(float)
    assert y.shape == (groups * rows, 12) and np.max(np.abs(y)) < 100
    if source == "GODAS":
        with netcdf_file(netcdf_path(root, "GODAS.label.12mn_3mv*.nc"), mmap=False) as f:
            np.testing.assert_array_equal(f.variables["pr"][:, :, 0, 0], y)
        print(source, "max_abs_label_season_mean", abs(y.mean(0)).max())

    # The last two seasonal targets need the next year's SST, absent in the final row of each group.
    sst = sst.reshape(groups, rows, 36)
    monthly = np.concatenate([sst[:, 0, :24], sst[:, :, 24:].reshape(groups, -1)], axis=1)
    avg = np.lib.stride_tricks.sliding_window_view(monthly, 3, axis=1).mean(-1)
    # Same sample for all shifts. Positive shift means reconstruct from later SST.
    truth = y.reshape(groups, -1)[:, :-3].ravel()
    r = [np.corrcoef(avg[:, 24 + k:24 + k + rows * 12 - 3].ravel(), truth)[0, 1] for k in (-1, 0, 1)]
    assert np.argmax(r) == 1
    err = avg[:, 24:] - y.reshape(groups, -1)[:, :-2]
    print(source, "segments/rows", groups, rows, "matched windows", err.size,
          "r_lag(-1,0,+1)", np.round(r, 6), "RMSE—all matched", np.sqrt(np.mean(err**2)),
          "r—all matched", np.corrcoef(avg[:, 24:].ravel(), y.reshape(groups, -1)[:, :-2].ravel())[0, 1])
    return y, avg[0]


def scores(pred, truth):
    """Last dimensions are season and year, in that order. No averaging over members here."""
    p = pred - pred.mean(-1, keepdims=True)
    q = truth - truth.mean(-1, keepdims=True)
    corr = (p * q).sum(-1) / np.sqrt((p**2).sum(-1) * (q**2).sum(-1))
    rmse = np.sqrt(np.mean((pred - truth)**2, axis=-1))
    return np.stack([corr, rmse], axis=-1)


def paired_intervals(pred, truth, length, draws=10000):
    """Sample the same circular blocks of years for every season and both methods."""
    rng = np.random.default_rng(20261224)
    n = truth.shape[-1]
    starts = rng.integers(n, size=(draws, (n + length - 1) // length, 1))
    idx = ((starts + np.arange(length)) % n).reshape(draws, -1)[:, :n]
    diff = []
    for batch in np.array_split(idx, 100):
        values = scores(pred[..., batch], truth[..., batch]).mean(axis=1)
        diff.append(values[1] - values[0])
    return np.quantile(np.concatenate(diff), [0.025, 0.975], axis=0).T


def ensemble_audit(root, labels, avg):
    result_dir = root / "results" / "lead07_ensemble"
    targets = labels[2:].T
    pred = np.empty((2, 12, 34))
    for j, season in enumerate(SEASONS):
        files = sorted((result_dir / season).glob("C*H*_seed*.json"))
        runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        assert len(runs) == 12
        assert {(r["c"], r["h"], r["seed"]) for r in runs} == set(product([30, 50], [30, 50], [42, 43, 44]))
        for r in runs:
            assert r["lead"] == 7 and r["season"] == season and r["years"] == list(range(1984, 2018))
            np.testing.assert_array_equal(r["truth"], targets[j])
        for stage, key in enumerate(("CMIP5", "SODA")):
            pred[stage, j] = np.mean([r[key] for r in runs], axis=0)
    assert np.isfinite(pred).all()
    # Count months from Jan 1980. The verification year denotes the first month, even for DJF.
    target_start = 12 * np.arange(4, 38)[None, :] + np.arange(12)[:, None]
    input_last = target_start + 1 - 7
    input_first = input_last - 2
    np.testing.assert_array_equal(input_first - 12 * np.arange(2, 36)[None, :],
                                  np.repeat(np.arange(16, 28)[:, None], 34, axis=1))
    assert np.all(input_last < target_start)
    persistence = labels.ravel()[input_first - 24]
    print("persistence label / coarse-field", scores(persistence, targets).mean(0),
          scores(avg[input_first], targets).mean(0))
    observed = scores(pred, targets)
    table = np.loadtxt(result_dir / "summary.csv", delimiter=",", skiprows=1,
                       max_rows=12, usecols=(2, 3, 4, 5))
    np.testing.assert_allclose(observed.transpose(1, 0, 2).reshape(12, 4), table, atol=1e-9, rtol=0)
    print("pre/post mean r, RMSE", observed.mean(1))
    print("pre/post 1984–2016, published labels", scores(pred[..., :-1], targets[:, :-1]).mean(1))
    print("persistence 1984–2016, published labels", scores(persistence[:, :-1], targets[:, :-1]).mean(0))
    field_targets = avg[target_start[:, :-1]]
    print("pre/post 1984–2016, field labels", scores(pred[..., :-1], field_targets).mean(1))
    print("persistence 1984–2016, field labels", scores(avg[input_first[:, :-1]], field_targets).mean(0))
    print("post-pre", observed.mean(1)[1] - observed.mean(1)[0])
    print("DJF 1997/98, 2015/16 post bias", (pred[1, -1] - targets[-1])[[13, 31]])
    for length in (2, 3, 5):
        print("block years", length, "post-pre 95% intervals [r, RMSE]", paired_intervals(pred, targets, length))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fields-only", action="store_true")
    args = parser.parse_args()
    for source, groups, rows in (("CMIP5", 21, 141), ("SODA", 1, 100), ("GODAS", 1, 36)):
        labels, avg = field_audit(args.root, source, groups, rows)
    if not args.fields_only:
        ensemble_audit(args.root, labels, avg)
