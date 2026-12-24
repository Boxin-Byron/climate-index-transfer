"""Frozen evaluation of all 18 runs. Use on the cluster, from the repository root."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "indices"))
from climate_indices import NAMES, climate_indices

SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()
STAGES = ("CMIP5", "SODA", "SODA_only")
SEEDS = (42, 43, 44)
METRICS = ("r", "rmse_C", "bias_C", "sd_ratio", "mae_C")


def scores(p, y):
    """Last dimension is year. Zero-variance forecasts have undefined correlation."""
    d = p - y
    sy, sp = y.std(-1), p.std(-1)
    c = ((p - p.mean(-1, keepdims=True)) * (y - y.mean(-1, keepdims=True))).mean(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([c / (sy * sp), np.sqrt((d*d).mean(-1)), d.mean(-1),
                         sp / sy, np.abs(d).mean(-1)], -1)


def paired(a, b, y, block=3, draws=10000):
    """Paired circular years. Every season and forecast gets exactly the same indices."""
    n = y.shape[-1]
    rng = np.random.default_rng(20261224)
    ix = rng.integers(n, size=(draws, (n+block-1)//block, 1))
    ix = ((ix + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    sample = []
    for pick in np.array_split(ix, (draws+99)//100):
        def two(x):
            v = np.take(x, pick, axis=-1)
            return v - v.mean(-1, keepdims=True), v
        z, truth = two(y)
        ss = (z*z).sum(-1)
        def evaluate(x):
            c, p = two(x)
            r = (c*z).sum(-1) / np.sqrt((c*c).sum(-1)*ss)
            e = np.sqrt(np.square(p-truth).mean(-1))
            return np.stack([r.mean(0), e.mean(0)], -1)
        sample.append(evaluate(a) - evaluate(b))
    values = np.concatenate(sample)
    if not np.isfinite(values).all():
        raise ValueError("Degenerate bootstrap sample")
    return np.quantile(values, [.025, .975], axis=0).T


def labels(target, dataset):
    if target != "archive":
        return np.load(ROOT / "targets" / target / f"{dataset}.npy", allow_pickle=False).astype(float)
    with netcdf_file(str(next((ROOT / "data").glob(dataset + ".label.12mon*.nc"))), mmap=False) as f:
        return f.variables["pr"].data[:, :, 0, 0].astype(float)


def load_runs(target, mode, y, seeds_out):
    nt = y.shape[1]
    truth = labels(target, "GODAS")[2:]
    actual = np.isfinite(truth)
    member = []
    for seed in SEEDS:
        src = ROOT / "runs" / f"{target}-{mode}-{seed}"
        info = json.loads((src / "run.json").read_text())
        args = info["args"]
        assert info["target"] == ("archived_Nino34" if target == "archive" else target)
        assert args["seed"] == seed and args["temporal"] == mode and not args["smoke"]
        assert (args["pre_epochs"], args["ft_epochs"], args["pre_lr"], args["ft_lr"],
                args["batch_size"], info["lead"], info["parameters"]) == (8,5,.002,.0005,128,7,51941)
        for path in ("train.py", "windows.py"):
            assert info["code_sha256"][path] == sha256((ROOT / "models" / path).read_bytes()).hexdigest()
        for name in STAGES:
            assert (src / f"{name}.pt").stat().st_size > 0
        series = np.full((3, 34, 12), np.nan)
        with (src / "predictions.csv").open() as f:
            for row in csv.DictReader(f):
                i, m = int(row["year"])-1984, int(row["month"])-1
                assert 0 <= i < 34 and 0 <= m < 12 and row["season"] == SEASONS[m]
                assert int(row["lead"]) == 7 and int(row["seed"]) == seed
                assert np.isnan(series[:, i, m]).all() and float(row["truth"]) == truth[i, m]
                series[:, i, m] = [float(row[k]) for k in STAGES]
        np.testing.assert_array_equal(np.isfinite(series), np.broadcast_to(actual, series.shape))
        series = series[:, :nt].transpose(0, 2, 1)
        for name, p in zip(STAGES, series):
            seeds_out.append([target, mode, seed, name, *scores(p, y).mean(0)])
        member.append(series)
    return np.mean(member, axis=0)


def midterm(y):
    root = ROOT / "results" / "lead07_ensemble"
    if not root.is_dir():
        root = ROOT / "baseline"
    p = np.empty((2, 12, 34))
    for m, s in enumerate(SEASONS):
        rows = [json.loads(f.read_text()) for f in sorted((root/s).glob("C*H*_seed*.json"))]
        assert len(rows) == 12 and len({(v["c"],v["h"],v["seed"]) for v in rows}) == 12
        for v in rows:
            np.testing.assert_array_equal(y[m], v["truth"])
            assert v["years"] == list(range(1984,2018)) and v["season"] == s and v["lead"] == 7
        for i, key in enumerate(STAGES[:2]):
            p[i, m] = np.mean([v[key] for v in rows], 0)
    np.testing.assert_allclose(scores(p, y).mean(1)[:, :2],
                               [[.7271626424,.6055783020],[.7309092664,.6241290522]], atol=1e-8)
    return p


def features(source):
    """Same three months and channels as the CNN. Only the input windows are accessed."""
    with netcdf_file(str(next((ROOT / "data").glob(source+".input*.nc"))), mmap=False) as ds:
        lat, lon = (ds.variables[k][:].copy() for k in ("lat", "lon"))
        wet = np.any(ds.variables["sst"][0, :12] != 0, axis=0)
        parts = []
        for k in ("sst","t300"):
            vals = climate_indices(ds.variables[k][:, 16:30], lat, lon, ocean_mask=wet)
            parts.extend(vals[n] for n in NAMES)
    return np.lib.stride_tricks.sliding_window_view(np.stack(parts,-1), 3, axis=1).reshape(len(parts[0]),12,24)


def ridge(x, y, test):
    """24 standardized box features. Unpenalized intercept. Fixed MSE penalty 0.1."""
    pred = []
    for j in range(12):
        valid = np.isfinite(y[:, j])
        a, b = x[valid, j], y[valid, j]
        mu, sd = a.mean(0), a.std(0)
        assert (sd > 0).all()
        a = (a-mu)/sd
        coef = np.linalg.solve(a.T@a + 0.1*len(a)*np.eye(a.shape[1]), a.T@(b-b.mean()))
        pred.append(((test[:, j]-mu)/sd)@coef + b.mean())
    return np.array(pred)


def reference(target, n):
    """External product check only. Never fits, calibrates, or selects a model."""
    file = {"ATL3":"atl3.txt","DMI":"dmi.had.long.data","TNA":"tna.data",
            "NINO34":"nina34.anom.data","archive":"nina34.anom.data"}[target]
    raw = (ROOT / "data" / "external" / file).read_text(encoding="latin1")
    monthly = np.full((n+1,12), np.nan)
    for line in raw.splitlines():
        cols = line.split()
        if not cols or not cols[0].isdigit() or len(cols[0]) != 4:
            continue
        i = int(cols[0]) - 1984
        if not 0 <= i <= n:
            continue
        if target == "ATL3" and len(cols)==6:
            m = int(cols[1])-1
            assert 0 <= m < 12 and np.isnan(monthly[i, m])
            monthly[i, m] = float(cols[-1])
        elif len(cols)==13:
            assert np.isnan(monthly[i]).all()
            monthly[i] = list(map(float, cols[1:]))
    x = monthly.ravel()[:n*12+2]
    assert np.isfinite(x).all() and np.max(np.abs(x)) < 10
    return np.lib.stride_tricks.sliding_window_view(x,3).mean(-1).reshape(n,12).T


def write(out, name, header, rows):
    with (out / (name+".csv")).open("x", newline="",encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow([("" if not np.isfinite(x) else f"{x:.9f}")
                        if isinstance(x,(np.floating,float)) else x for x in row])


def main(out):
    overall, seasonal, draws, seed_rows, external, events, export = [], [], [], [], [], [], []
    train_x, test_x = features("SODA"), features("GODAS")
    for target in ("archive", *NAMES):
        n = 34 if target == "archive" else 33
        all_y = labels(target, "GODAS")
        y = all_y[2:2+n].T
        assert np.isfinite(y).all() and y.shape == (12,n)
        # Three-month persistence ends at the last input month, i.e. starts 8 months earlier.
        ix = 12*np.arange(2,2+n)[None,:] + np.arange(12)[:,None] - 8
        pred = {"zero":np.zeros_like(y), "persistence":all_y.ravel()[ix],
                "ridge":ridge(train_x, labels(target,"SODA"), test_x[2:2+n])}
        for mode in (("lstm","mlp") if target=="archive" else ("lstm",)):
            values = load_runs(target, mode, y, seed_rows)
            for stage, p in zip(("pre","post","scratch"), values):
                pred[f"{mode}_{stage}"] = p
        pairs = [("lstm_post","lstm_pre"),("lstm_post","lstm_scratch"),("lstm_post","ridge")]
        if target == "archive":
            pred["midterm_pre"], pred["midterm_post"] = midterm(y)
            pairs.extend([("lstm_post","mlp_post"),("lstm_post","midterm_post"),("midterm_post","midterm_pre")])
            for name, p in pred.items():
                for year in [1997,2015]:
                    k = year - 1984
                    events.append([year, name, y[-1,k],p[-1,k],p[-1,k]-y[-1,k]])
        stats = {}
        for name, p in pred.items():
            assert p.shape==y.shape and np.isfinite(p).all()
            s = scores(p, y)
            assert np.isfinite(s[:, 1:]).all() and (name=="zero" or np.isfinite(s).all())
            stats[name] = s.mean(0)
            overall.append([target, name, 1984, 1983+n, *stats[name]])
            for j, season in enumerate(SEASONS):
                seasonal.append([target, name, season, n, *s[j]])
                for i in range(n):
                    export.append([target, name, season, i+1984,y[j,i],p[j,i]])
        ref = reference(target, n)
        check = scores(y,ref).mean(0)
        centered = scores(y-y.mean(-1,keepdims=True),ref-ref.mean(-1,keepdims=True)).mean(0)
        # Cross-product r is invariant to a different constant seasonal climatology.
        external.append([target, n, *check, centered[1], scores(pred["lstm_post"],ref).mean(0)[0]])
        print(target, "post", stats["lstm_post"], "label consistency", check[0], flush=True)
        for a,b in pairs:
            delta = stats[a]-stats[b]
            for block in (3,2,5):
                bounds = paired(pred[a],pred[b],y,block)
                draws.append([target,a,b,block,delta[0],*bounds[0],delta[1],*bounds[1]])
    out.mkdir(exist_ok=False,parents=True)
    write(out,"metrics",["target","method","first_year","last_year",*METRICS],overall)
    write(out,"by_season",["target","method","season","years",*METRICS],seasonal)
    write(out,"by_seed",["target","temporal","seed","stage",*METRICS],seed_rows)
    write(out,"paired",["target","a","b","block_years","delta_r","r_low","r_high","delta_rmse_C","rmse_low","rmse_high"],draws)
    write(out,"label_check",["target","years",*METRICS,"centered_rmse_C","post_r_vs_external"],external)
    write(out,"winter",["year","method","observed_C","predicted_C","error_C"],events)
    # Year-level products stay with the original data. The public tables contain summaries only.
    write(out,"paired_forecasts",["target","method","season","year","truth","prediction"],export)
    print("EVALUATION_COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
