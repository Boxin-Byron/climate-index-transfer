"""Aggregate signed cell hindcasts; never expose annual predictions."""

from __future__ import annotations
import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np
from ocean_cell import contract as c
from ocean_memory import metrics as m
from scripts.score_memory_members import bootstrap_all
from validation.replay_memory_members import bootstrap as replay_bootstrap

NAMES = ("A", "B", "C", "Hu", "Ham")
BANDS = tuple(x for x in m.BANDS if x[0] != "8-12")


def load(root):
    root = Path(root)
    protocol, ph = c.read_seal(root, "protocol")
    frozen, fh = c.read_seal(root, "freeze")
    c.require(
        (root / "eval").is_dir()
        and not (root / "eval").is_symlink()
        and (root / "scores").is_dir()
        and not (root / "scores").is_symlink(),
        "Invalid report inputs",
    )
    summary, _ = c.read_record(root / "eval" / "summary.json")
    c.require(
        frozen["protocol_sha256"] == ph == summary["protocol_sha256"]
        and summary["freeze_sha256"] == fh
        and summary["selection_sha256"] == frozen["selection_sha256"]
        and summary["primary"] == frozen["primary"]
        and summary["code_sha256"] == frozen["code_sha256"]
        and summary["baseline_audit_sha256"] == frozen["baseline"]["audit_sha256"]
        and summary["baseline_predictions_sha256"]
        == frozen["baseline"]["artifact_digests"]["predictions_sha256"]
        and frozen["models"] == list(c.MODELS)
        and frozen["leads"] == list(c.LEADS)
        and frozen["seasons"] == list(c.SEASONS)
        and frozen["seeds"] == list(c.SEEDS),
        "Inconsistent signed manifests",
    )
    c.require(
        all(frozen["code_sha256"].get(k) == v for k, v in protocol["code_sha256"].items()),
        "Frozen source mismatch",
    )
    c.require(
        set(frozen["refit"]) == {c.key(*task) for task in c.tasks()}
        and all(
            set(x) == {"done_sha256", "model_sha256"} and all(c.valid_hash(v) for v in x.values())
            for x in frozen["refit"].values()
        )
        and len({x["model_sha256"] for x in frozen["refit"].values()}) == 3960,
        "Invalid frozen refit index",
    )
    for k, v in c.definition().items():
        c.require(c.encode(protocol.get(k)) == c.encode(v), "Protocol mismatch: " + k)
    payload = c.checked_bytes(root / "eval" / "predictions.npz", summary["predictions_sha256"])
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        c.require(set(f.files) == set(NAMES) | {"truth"} and len(f.files) == 6, "Prediction fields")
        arrays = {k: f[k] for k in f.files}
    for k, a in arrays.items():
        shape = (34, 12, 22) if k in ("truth", "Ham") else (5, 34, 12, 22)
        c.require(
            a.dtype == np.float32
            and a.shape == shape
            and np.isfinite(a).all()
            and summary["shapes"][k] == list(shape),
            "Invalid prediction array: " + k,
        )
    c.require(set(summary["shapes"]) == set(arrays), "Invalid shape receipt")
    c.require(
        np.array_equal(arrays["truth"], np.broadcast_to(arrays["truth"][:, :, :1], (34, 12, 22))),
        "Truth differs by lead",
    )
    return arrays, frozen


def masks():
    lead = np.arange(2, 24)[None, :]
    return {name: np.broadcast_to((lead >= lo) & (lead <= hi), (12, 22)) for name, lo, hi in BANDS}


def equal(a, b):
    try:
        x, y = float(a), float(b)
        return (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-8)
    except (ValueError, TypeError):
        return str(a) == str(b)


def read_csv(path):
    with c.regular(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validate_cells(root, stats):
    rows = read_csv(root / "scores" / "cells.csv")
    c.require(len(rows) == 5 * 264, "Incorrect score cell count")
    seen = set()
    for row in rows:
        name, s, l = row["model"], int(row["season"]) - 1, int(row["lead"]) - 2
        key = name, s, l
        c.require(name in NAMES and 0 <= s < 12 and 0 <= l < 22 and key not in seen, "Invalid score cell")
        seen.add(key)
        for field in (
            "r",
            "rmse",
            "bias",
            "sd_ratio",
            "obs_sd",
            "pred_sd",
            "nrmse",
            "mse",
            "mse_bias2",
            "mse_reg",
            "mse_uncorr",
            "mse_decomp_err",
        ):
            c.require(equal(row[field] or "nan", stats[name][field][s, l]), "Score cell mismatch: " + field)
    return rows


def counts(a, b, mask):
    result = {}
    for label, axis in (("lead", 0), ("season", 1), ("cell", None)):
        if axis is None:
            ar, br, ae, be = (x[mask] for x in (a["r"], b["r"], a["rmse"], b["rmse"]))
        else:
            ar, br, ae, be = (
                np.array([np.mean(x[:, j][mask[:, j]]) for j in range(22) if mask[:, j].any()])
                if axis == 0
                else np.array([np.mean(x[j, :][mask[j, :]]) for j in range(12) if mask[j, :].any()])
                for x in (a["r"], b["r"], a["rmse"], b["rmse"])
            )
        rw = np.isfinite(ar) & np.isfinite(br) & (ar > br)
        ew = np.isfinite(ae) & np.isfinite(be) & (ae < be)
        result.update(
            {
                label + "_total": len(ar),
                "r_" + label + "_wins": int(rw.sum()),
                "rmse_" + label + "_wins": int(ew.sum()),
                label + "_wins": int((rw & ew).sum()),
            }
        )
    return result


def comparisons(pred, truth, stats, n_boot=10000):
    mask = masks()
    starts = np.random.default_rng(20261226).integers(0, 34, size=(n_boot, 12))
    idx = ((starts[:, :, None] + np.arange(3)) % 34).reshape(n_boot, 36)[:, :34]
    rows = []
    for name in ("A", "B", "C"):
        for ref in ("Ham", "Hu"):
            ci = bootstrap_all(pred[name], pred[ref], truth, list(mask.items()), idx)
            independent = replay_bootstrap(pred[name], pred[ref], truth, mask, idx)
            for band, sel in mask.items():
                for i in (0, 1):
                    c.require(
                        ci[band][i][1] == independent[band][i][1]
                        and all(equal(x, y) for x, y in zip(ci[band][i][0], independent[band][i][0])),
                        "Bootstrap replay mismatch",
                    )
                a, b = stats[name], stats[ref]
                row = dict(model=name, reference=ref, band=band)
                for metric, i in (("r", 0), ("rmse", 1)):
                    av, bv = float(np.mean(a[metric][sel])), float(np.mean(b[metric][sel]))
                    row.update(
                        {
                            metric: av,
                            "reference_" + metric: bv,
                            "delta_" + metric: av - bv,
                            metric + "_lo": ci[band][i][0][0],
                            metric + "_hi": ci[band][i][0][1],
                            metric + "_n_undef_boot": ci[band][i][1],
                        }
                    )
                row.update(n_boot=n_boot, **counts(a, b, sel))
                rows.append(row)
    return rows


def evolution(pred, truth):
    rows = []
    for gap, bands in ((6, ("8-19", "13-23")), (12, ("14-23",))):
        for band in bands:
            lo, hi = map(int, band.split("-"))
            for name in NAMES:
                scores = []
                for s in range(1, 13):
                    for lead in range(lo, hi + 1):
                        earlier_abs = s - gap
                        prior_s = (earlier_abs - 1) % 12 + 1
                        shift = (earlier_abs - 1) // 12
                        # Pair later year y with earlier year y+shift; never wrap.
                        y = np.arange(max(0, -shift), 34)
                        x = (
                            pred[name][y, s - 1, lead - 2]
                            - pred[name][y + shift, prior_s - 1, lead - gap - 2]
                        )
                        t = truth[y, s - 1, lead - 2] - truth[y + shift, prior_s - 1, lead - gap - 2]
                        xc, tc = x - x.mean(), t - t.mean()
                        den = np.sqrt(np.mean(xc * xc) * np.mean(tc * tc))
                        r = float(np.mean(xc * tc) / den) if den > 0 else np.nan
                        ratio = float(np.std(x) / np.std(t)) if np.std(t) > 0 else np.nan
                        # A crossing requires strict opposite signs; zeros are not events.
                        t0, t1 = truth[y + shift, prior_s - 1, lead - gap - 2], truth[y, s - 1, lead - 2]
                        p0, p1 = (
                            pred[name][y + shift, prior_s - 1, lead - gap - 2],
                            pred[name][y, s - 1, lead - 2],
                        )
                        obs_cross, pred_cross = t0 * t1 < 0, p0 * p1 < 0
                        same = obs_cross & pred_cross & (np.sign(t1) == np.sign(p1))
                        scores.append(
                            (
                                r,
                                np.sqrt(np.mean((x - t) ** 2)),
                                ratio,
                                int(same.sum()),
                                int(obs_cross.sum()),
                                int((pred_cross & ~same).sum()),
                                int(pred_cross.sum()),
                            )
                        )
                arr = np.asarray(scores, dtype=float)
                row = dict(
                    model=name,
                    gap_months=gap,
                    band=band,
                    n_cells=len(scores),
                    n_pairs=sum(
                        34 - int((s - gap - 1) // 12 < 0)
                        for s in range(1, 13)
                        for lead in range(lo, hi + 1)
                    ),
                )
                for i, key in enumerate(("change_r", "change_rmse", "change_sd_ratio")):
                    good = np.isfinite(arr[:, i])
                    row[key] = float(np.mean(arr[good, i])) if good.any() else np.nan
                    row[key + "_valid_cells"] = int(good.sum())
                for ix, key, denom in ((3, "cross_hit", 4), (5, "cross_false_alarm", 6)):
                    ok = arr[:, denom] > 0
                    row[key + "_rate"] = (
                        float(np.mean(arr[ok, ix] / arr[ok, denom])) if ok.any() else np.nan
                    )
                    row[key + "_valid_cells"] = int(ok.sum())
                    row[key + "_count"] = int(arr[:, ix].sum())
                    row[key + "_total"] = int(arr[:, denom].sum())
                rows.append(row)
    return rows


def skills(rows):
    result = []
    for name in NAMES:
        subset = [r for r in rows if r["model"] == name]
        groups = [("lead", str(i), [r for r in subset if int(r["lead"]) == i]) for i in range(2, 24)]
        groups += [("season", str(i), [r for r in subset if int(r["season"]) == i]) for i in range(1, 13)]
        groups += [
            (
                "season_band",
                str(s) + ":" + b,
                [r for r in subset if int(r["season"]) == s and lo <= int(r["lead"]) <= hi],
            )
            for s in range(1, 13)
            for b, lo, hi in BANDS
        ]
        for kind, group, cells in groups:
            row = dict(model=name, scope=kind, group=group, n_cells=len(cells))
            for metric in ("r", "rmse", "bias", "sd_ratio"):
                values = np.array([float(r[metric] or "nan") for r in cells])
                valid = np.isfinite(values)
                row[metric] = float(values.mean()) if valid.all() else np.nan
                row[metric + "_valid_cells"] = int(valid.sum())
            result.append(row)
    return result


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: "" if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}
            )


def run(root, out):
    root, out = Path(root), Path(out)
    c.require(out == root / "details" and not out.exists() and not out.is_symlink(), "Use new RUN/details")
    arrays, frozen = load(root)
    truth = arrays["truth"].astype("float64")
    pred = {
        k: arrays[k].astype("float64").mean(axis=0) if k != "Ham" else arrays[k].astype("float64")
        for k in NAMES
    }
    stats = {k: m._cell_stats(pred[k], truth, np) for k in NAMES}
    cells = validate_cells(root, stats)
    comp = comparisons(pred, truth, stats)
    # Require the formal score tables and verify their comparable rows.
    for table in ("bands", "coverage", "comparisons"):
        rows = read_csv(root / "scores" / (table + ".csv"))
        c.require(bool(rows), "Empty formal score table")
        if table == "bands":
            keys = {(r["model"], r["band"]) for r in rows}
            c.require(
                len(keys) == len(rows) and all((name, band) in keys for name in NAMES for band in masks()),
                "Incomplete formal bands",
            )
            for row in rows:
                sel = masks().get(row["band"])
                if sel is None:
                    continue
                for field in ("r", "rmse", "bias", "sd_ratio"):
                    c.require(
                        equal(row[field] or "nan", np.mean(stats[row["model"]][field][sel])),
                        "Band score mismatch",
                    )
        else:
            lookup = {(r["model"], r["reference"], r["band"]): r for r in comp}
            keys = [(r["model"], r["reference"], r["band"]) for r in rows]
            c.require(len(set(keys)) == len(keys), "Duplicate formal score rows")
            required = {(frozen["primary"], ref, band) for ref in ("Ham", "Hu") for band in masks()}
            c.require(required <= set(keys), "Incomplete formal comparisons")
            for row in rows:
                key = (row["model"], row["reference"], row["band"])
                if key not in lookup:
                    continue
                fields = (
                    ("delta_r", "delta_rmse", "r_lo", "r_hi", "rmse_lo", "rmse_hi")
                    if table == "comparisons"
                    else (
                        "lead_wins",
                        "lead_total",
                        "season_wins",
                        "season_total",
                        "cell_wins",
                        "cell_total",
                        "r_lead_wins",
                        "rmse_lead_wins",
                        "r_season_wins",
                        "rmse_season_wins",
                        "r_cell_wins",
                        "rmse_cell_wins",
                    )
                )
                for field in fields:
                    c.require(
                        equal(row[field] or "nan", lookup[key][field]), "Formal score mismatch: " + field
                    )
    ev, sk = evolution(pred, truth), skills(cells)
    out.mkdir()
    for name, rows in (("comparisons", comp), ("evolution", ev), ("skills", sk)):
        write_csv(out / (name + ".csv"), rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.root, a.out)


if __name__ == "__main__":
    main()
