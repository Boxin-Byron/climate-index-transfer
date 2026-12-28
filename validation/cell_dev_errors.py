"""Read-only analysis of the signed single-task development predictions.

No training, refits, historical forecasts or new selection. Every difference in
mean cell RMSE is attributed before averaging over the 12 by 22 cells.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
from pathlib import Path

import numpy as np

from ocean_cell import contract as c
from validation.replay_memory_members import bootstrap

SNAPSHOTS = ((1, 0), (1, 12), (4, 0), (4, 24), (16, 0))
TERMS = ("bias2", "amplitude", "unexplained")
BANDS = ((2, 23), (2, 6), (8, 19), (13, 23))


def signed_table(root, doc, ph):
    selection, sh = c.read_selection(root, ph)
    c.require(selection["primary"] == "C", "Expected the locked development primary C")
    c.require(
        selection["selector_sha256"] == c.digest(c.REPO / "ocean_cell/select.py")
        and selection["dev_pretrain_sha256"] == c.digest(root / "dev_pretrain.csv"),
        "Signed development sources differ",
    )
    c.require(
        all(r == {"pre_epoch": 1, "ft_epoch": 0} for r in selection["chosen"].values()),
        "These diagnostics refer to the first checkpoint before transfer",
    )
    raw = c.checked_bytes(root / "dev_summary.csv", selection["dev_summary_sha256"])
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    table = {(r["model"], int(r["pre_epoch"]), int(r["ft_epoch"])): r for r in rows}
    cfg = doc["config"]
    c.require(len(rows) == len(table) == 108, "Incomplete development settings")
    truth = np.full((23, 12, 22), np.nan)
    settings = {}
    for m in c.MODELS:
        forecasts = np.empty((5, 6, 6, 23, 12, 22))
        fit = np.empty((5, 6, 6, 12, 22))
        for lead, season, seed in itertools.product(c.LEADS, c.SEASONS, c.SEEDS):
            task = (m, lead, season, seed)
            d = c.cell_dir(root, "develop", *task)
            key = c.key(*task)
            done, _ = c.read_record(d / "done.json", selection["development"][key])
            c.require(
                [done[k] for k in ("model", "lead", "season", "seed")] == list(task)
                and done["protocol_sha256"] == ph
                and done["stage"] == "develop",
                "Task identifier differs",
            )
            a = c.dev_arrays(d / "dev.npz", done["artifacts"]["dev.npz"], cfg)
            i, j, k = seed - 42, season - 1, lead - 2
            if m == c.MODELS[0] and i == 0:
                truth[:, j, k] = a["truth"]
            c.require(np.array_equal(a["truth"], truth[:, j, k]), "Targets differ")
            forecasts[i, :, :, :, j, k] = a["pred"]
            fit[i, :, :, j, k] = a["fit_rmse"]
        for i, p in enumerate(cfg["pre_epochs"]):
            for j, t in enumerate(cfg["ft_epochs"]):
                settings[m, p, t] = (forecasts[:, i, j], fit[:, i, j], table[m, p, t])
    y = np.ascontiguousarray(truth[:, :, 0], dtype="<f4")
    c.require(
        np.array_equal(truth, np.broadcast_to(truth[:, :, :1], truth.shape))
        and hashlib.sha256(y.tobytes()).hexdigest() == selection["truth_sha256"],
        "Signed target changed",
    )
    return settings, truth, sh


def correlation(x, y):
    a = x - x[0]
    b = y - y[0]
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    denom = np.sqrt((a * a).mean(axis=0) * (b * b).mean(axis=0))
    return np.clip(
        np.divide((a * b).mean(axis=0), denom, out=np.full(denom.shape, np.nan), where=denom > 0), -1, 1
    )


def metrics(p, y):
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    c.require(
        p.shape == y.shape and p.ndim == 3 and np.isfinite(p).all() and np.isfinite(y).all(),
        "Wrong shapes or nonfinite prediction",
    )
    r = correlation(p, y)
    d = p - y
    sd, sy = np.std(p - p[0], axis=0), np.std(y - y[0], axis=0)
    bias = d.mean(axis=0)
    mse = (d * d).mean(axis=0)
    # A constant series has zero covariance. Keep its correlation undefined
    # while preserving the exact squared-error identity with no covariance term.
    effective = np.where(np.isfinite(r), r, 0.0)
    parts = dict(
        bias2=bias**2, amplitude=(sd - effective * sy) ** 2, unexplained=sy**2 * (1 - effective**2)
    )
    c.require(
        np.allclose(sum(parts.values()), mse, rtol=0, atol=1e-10),
        "Invalid MSE identity",
    )
    ratio = np.divide(sd, sy, out=np.full_like(sd, np.nan), where=sy > 0)
    return dict(r=r, bias=bias, sd=sd, obs_sd=sy, ratio=ratio, mse=mse, rmse=np.sqrt(mse), **parts)


def delta(start, finish):
    denom = start["rmse"] + finish["rmse"]
    result = {
        k + "_cost": np.divide(finish[k] - start[k], denom, out=np.zeros_like(denom), where=denom > 0)
        for k in TERMS
    }
    diff = finish["rmse"] - start["rmse"]
    c.require(np.allclose(sum(result.values()), diff, rtol=0, atol=1e-10), "RMSE change does not close")
    return dict(delta_rmse=diff, delta_r=finish["r"] - start["r"], **result)


def member_stats(x, y):
    c.require(x.ndim == 4 and x.shape[0] == 5 and x.shape[1:] == y.shape, "Expected all five members")
    errors = x - y[None]
    pairs = list(itertools.combinations(range(5), 2))

    def mean_corr(a):
        return np.mean([correlation(a[i], a[j]) for i, j in pairs], axis=0)

    rmse = np.sqrt((errors**2).mean(axis=1))
    variance = np.var(x, axis=0).mean(axis=0)
    c.require(
        np.allclose(
            (rmse**2).mean(axis=0), variance + np.mean(errors.mean(axis=0) ** 2, axis=0), atol=1e-10, rtol=0
        ),
        "Member spread identity failed",
    )
    return dict(
        mean_seed_rmse=rmse.mean(axis=0),
        seed_sd_rmse=rmse.std(axis=0),
        spread_mse=variance,
        seed_pair_corr=mean_corr(x),
        seed_error_corr=mean_corr(errors),
        seed_pair_rms=np.sqrt(2 * len(x) / (len(x) - 1) * variance),
    )


def contrast(x, z, y):
    a = x.mean(axis=0)
    b = z.mean(axis=0)
    dx = a - b
    return dict(
        forecast_corr=correlation(a, b),
        error_corr=correlation(a - y, b - y),
        rms_diff=np.sqrt((dx * dx).mean(axis=0)),
        mean_abs_diff=np.abs(dx).mean(axis=0),
        paired_seed_rms=np.sqrt(((x - z) ** 2).mean(axis=(0, 1))),
        bias_diff=dx.mean(axis=0),
    )


def summaries(settings, truth):
    start = {m: metrics(settings[m, 1, 0][0].mean(axis=0), truth) for m in c.MODELS}
    settings_rows, cell_rows, pairs = [], [], []
    for (m, p, t), (x, fit, record) in settings.items():
        g = metrics(x.mean(axis=0), truth)
        all_fields = {**g, **delta(start[m], g), **member_stats(x, truth), "fit_rmse": fit.mean(axis=0)}
        all_fields["ensemble_gain"] = all_fields["mean_seed_rmse"] - g["rmse"]
        for k, col in (
            ("r", "ensemble_r"),
            ("rmse", "ensemble_rmse"),
            ("mse", "ensemble_mse"),
            ("ratio", "ensemble_sd_ratio"),
            ("bias", "ensemble_bias"),
            ("fit_rmse", "mean_fit_rmse"),
            ("mean_seed_rmse", "mean_seed_val_rmse"),
            ("spread_mse", "spread_mse"),
        ):
            c.require(
                np.isclose(
                    all_fields[k].mean(), float(record[col] or "nan"), atol=1e-9, rtol=0, equal_nan=True
                ),
                f"Public reference differs at {(m, p, t, col)}",
            )
        for lo, hi in BANDS:
            sl = np.s_[:, lo - 2 : hi - 1]
            row = dict(model=m, pre_epoch=p, ft_epoch=t, band=f"{lo}-{hi}", n_cells=g["r"][sl].size)
            row.update({k: float(z[sl].mean()) for k, z in all_fields.items()})
            row["rms_bias"] = float(np.sqrt(row["bias2"]))
            row["r_up_rmse_up"] = int(
                ((all_fields["delta_r"][sl] > 0) & (all_fields["delta_rmse"][sl] > 0)).sum()
            )
            row["r_up"] = int((all_fields["delta_r"][sl] > 0).sum())
            row["rmse_up"] = int((all_fields["delta_rmse"][sl] > 0).sum())
            settings_rows.append(row)
        if (p, t) in SNAPSHOTS:
            for s, l in np.ndindex(12, 22):
                row = dict(model=m, pre_epoch=p, ft_epoch=t, lead=l + 2, season=s + 1)
                row.update(
                    {
                        k: float(all_fields[k][s, l])
                        for k in (
                            "r",
                            "rmse",
                            "bias",
                            "ratio",
                            "mean_seed_rmse",
                            "seed_error_corr",
                            "delta_r",
                            "delta_rmse",
                            "bias2_cost",
                            "amplitude_cost",
                            "unexplained_cost",
                        )
                    }
                )
                cell_rows.append(row)
    for m, n in itertools.combinations(c.MODELS, 2):
        for pre, ft in itertools.product(c.CONFIG["pre_epochs"], c.CONFIG["ft_epochs"]):
            q = contrast(settings[m, pre, ft][0], settings[n, pre, ft][0], truth)
            pairs.append(
                dict(
                    model=m,
                    reference=n,
                    pre_epoch=pre,
                    ft_epoch=ft,
                    **{k: float(v.mean()) for k, v in q.items()},
                )
            )
    return dict(settings=settings_rows, cells=cell_rows, pairs=pairs)


def resample(settings, y, draws=10000):
    # The same chronological blocks are used for every season, lead and model.
    n = y.shape[0]
    starts = np.random.default_rng(20261228).integers(0, n, size=(draws, (n + 2) // 3))
    indices = ((starts[:, :, None] + np.arange(3)) % n).reshape(draws, -1)[:, :n]
    mask = {"all": np.ones(y.shape[1:], dtype=bool)}
    rows = []
    for a, b in [(("C", 1, 0), (m, 1, 0)) for m in ("A", "B")] + [
        (("C", p, t), ("C", 1, 0)) for p, t in SNAPSHOTS[1:]
    ]:
        x, z = settings[a][0], settings[b][0]
        px, pz = x.mean(axis=0), z.mean(axis=0)
        est = delta(metrics(pz, y), metrics(px, y))
        interval = bootstrap(px, pz, y, mask, indices)["all"]
        row = dict(
            model=a[0],
            pre_epoch=a[1],
            ft_epoch=a[2],
            reference=b[0],
            ref_pre=b[1],
            ref_ft=b[2],
            draws=draws,
        )
        left_out = [
            delta(
                metrics(np.delete(z, i, axis=0).mean(axis=0), y),
                metrics(np.delete(x, i, axis=0).mean(axis=0), y),
            )
            for i in range(5)
        ]
        for j, k in enumerate(("r", "rmse")):
            lo, hi = interval[j][0]
            row["delta_" + k] = float(est["delta_" + k].mean())
            row[k + "_lo"], row[k + "_hi"], row[k + "_undefined"] = lo, hi, interval[j][1]
            vals = [float(u["delta_" + k].mean()) for u in left_out]
            row[k + "_loo_min"] = min(vals)
            row[k + "_loo_max"] = max(vals)
        rows.append(row)
    return rows


def encode(rows):
    stream = io.StringIO(newline="")
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow(
            {
                k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                for k, v in row.items()
            }
        )
    return stream.getvalue().encode("utf-8")


def run(root, out):
    root, out = Path(root), Path(out)
    c.require(
        out == root / "error_audit" and not out.is_symlink() and not (out / "receipt.sha256").exists(),
        "Expected new error_audit directory",
    )
    files = (Path(__file__), c.REPO / "validation/replay_memory_members.py")
    code = {p.name: c.digest(p) for p in files}
    doc, ph = c.read_protocol(root)
    settings, y, sh = signed_table(root, doc, ph)
    tables = summaries(settings, y)
    tables["paired"] = resample(settings, y)
    c.require(
        c.read_protocol(root)[1] == ph
        and c.read_selection(root, ph)[1] == sh
        and code == {p.name: c.digest(p) for p in files},
        "Inputs changed",
    )
    for name, rows in tables.items():
        c.keep_or_publish(out / (name + ".csv"), encode(rows))
    c.seal(
        out,
        "receipt",
        dict(
            protocol=ph,
            selection=sh,
            reviewer=code,
            hashes={name: c.digest(out / (name + ".csv")) for name in tables},
        ),
    )
    print("Development audit PASS", {k: len(v) for k, v in tables.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    run(a.root, a.out)


if __name__ == "__main__":
    main()
