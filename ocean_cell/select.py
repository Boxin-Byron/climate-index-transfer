"""Choose one early stop per architecture using only the 23-year SODA validation period."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path
import re

import numpy as np

from ocean_cell import contract as c


def coverage(root, doc):
    """Require exactly the intended labels and seeds; ignore only known inactive worker records."""
    base = root / "dev"

    def exact(folder, names, allow_sidecars=False):
        c.require(folder.is_dir() and not folder.is_symlink(), "Missing or linked development directory")
        found = set()
        for d in folder.iterdir():
            c.require(not d.is_symlink(), "Linked development entry")
            if d.name in names and d.is_dir():
                found.add(d.name)
            elif allow_sidecars and re.fullmatch(r"\.4[2-6]\.lock", d.name) and d.is_file():
                continue
            elif (
                allow_sidecars and re.fullmatch(r"\.4[2-6](?:\.work)?\.failed\.\d+", d.name) and d.is_dir()
            ):
                continue
            else:
                raise ValueError("Unexpected development path or active task")
        c.require(found == names, "Incomplete development grid")

    exact(base, set(doc["models"]))
    for name in doc["models"]:
        exact(base / name, {f"L{l:02d}" for l in doc["leads"]})
        for lead in doc["leads"]:
            d = base / name / f"L{lead:02d}"
            exact(d, {f"S{s:02d}" for s in doc["seasons"]})
            for season in doc["seasons"]:
                exact(d / f"S{season:02d}", set(map(str, doc["seeds"])), True)


def mean_defined(a):
    return float(a.mean()) if np.isfinite(a).all() else ""


def member_statistics(x, truth):
    """Cell statistics reduce years only, with no pooling across leads or seasons."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    c.require(x.ndim == 4 and x.shape[1:] == y.shape and x.shape[0] > 0, "Invalid ensemble shape")
    c.require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite development data")
    f = x.mean(axis=0)
    # Shift by the first year so a constant sequence remains exactly constant.
    fx = f - f[0]
    fx -= fx.mean(axis=0)
    yy = y - y[0]
    yy -= yy.mean(axis=0)
    sd_f = np.sqrt((fx * fx).mean(axis=0))
    sd_y = np.sqrt((yy * yy).mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(
            (sd_f > 0) & (sd_y > 0), np.clip((fx * yy).mean(axis=0) / (sd_f * sd_y), -1, 1), np.nan
        )
        ratio = np.where(sd_y > 0, sd_f / sd_y, np.nan)
    mse = ((f - y) ** 2).mean(axis=0)
    rmse = np.sqrt(mse)
    member = ((x - y[None]) ** 2).mean(axis=1)
    spread = float(((x - f[None]) ** 2).mean())
    c.require(
        np.isclose(float(member.mean()), float(mse.mean()) + spread, rtol=1e-10, atol=1e-12),
        "Ensemble decomposition failed",
    )
    result = dict(
        mean_seed_val_rmse=float(np.sqrt(member).mean()),
        ensemble_rmse=float(rmse.mean()),
        ensemble_r=mean_defined(r),
        ensemble_bias=float((f - y).mean()),
        ensemble_sd_ratio=mean_defined(ratio),
        ensemble_mse=float(mse.mean()),
        member_mse=float(member.mean()),
        spread_mse=spread,
    )
    for label, span in (("8_19", slice(6, 18)), ("13_23", slice(11, 22))):
        result["rmse_" + label] = float(rmse[:, span].mean())
        result["r_" + label] = mean_defined(r[:, span])
    return result


def summarize(model, pred, fit, truth, cmip, config):
    # [seed, pre, ft, year, season, lead], [seed, pre, ft, season, lead].
    n = pred.shape[0]
    p, f = len(config["pre_epochs"]), len(config["ft_epochs"])
    c.require(
        pred.shape == (n, p, f) + truth.shape and fit.shape == (n, p, f) + truth.shape[1:],
        "Inconsistent grid",
    )
    val = np.sqrt(np.mean((pred - truth[None, None, None]) ** 2, axis=3))
    rows = []
    for i, pre in enumerate(config["pre_epochs"]):
        for j, ft in enumerate(config["ft_epochs"]):
            row = dict(
                model=model,
                pre_epoch=pre,
                ft_epoch=ft,
                selected=0,
                primary=0,
                n_cells=int(np.prod(truth.shape[1:])),
                n_seeds=n,
                mean_fit_rmse=float(fit[:, i, j].mean()),
            )
            row.update(member_statistics(pred[:, i, j], truth))
            for k, col in ((max(0, j - 1), "fit_down_val_up"), (0, "fit_down_val_up_from_zero")):
                row[col] = int(
                    np.count_nonzero((fit[:, i, j] < fit[:, i, k]) & (val[:, i, j] > val[:, i, k]))
                )
            rows.append(row)
    curves = [
        dict(model=model, pre_epoch=i + 1, mean_cmip_mse=float(v))
        for i, v in enumerate(cmip.mean(axis=(0, 2, 3)))
    ]
    return rows, curves


def choose(rows, models):
    def rank(row):
        x = row["ensemble_rmse"]
        c.require(np.isfinite(x) and x >= 0, "Invalid ranking score")
        return x, row["pre_epoch"], row["ft_epoch"], row["model"]

    chosen = {}
    for m in models:
        r = min((z for z in rows if z["model"] == m), key=rank)
        chosen[m] = dict(pre_epoch=r["pre_epoch"], ft_epoch=r["ft_epoch"])
        r["selected"] = 1
    best = min(rows, key=rank)
    best["primary"] = 1
    return chosen, best["model"]


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode("utf-8")


def compute_selection(root, doc, protocol_sha):
    root = Path(root)
    coverage(root, doc)
    cfg = doc["config"]
    n = len(doc["seeds"])
    pre, ft = len(cfg["pre_epochs"]), len(cfg["ft_epochs"])
    shape = (n, pre, ft)
    truth = np.full((23, 12), np.nan, dtype=np.float64)
    hashes, all_scores, pretrain = {}, [], []
    seen = set()
    for model in c.MODELS:
        pred = np.empty(shape + (23, 12, 22), dtype=np.float64)
        fit = np.empty(shape + (12, 22), dtype=np.float64)
        curve = np.empty((n, max(cfg["pre_epochs"]), 12, 22), dtype=np.float64)
        for lead in c.LEADS:
            for season in c.SEASONS:
                j, k = season - 1, lead - 2
                for i, seed in enumerate(doc["seeds"]):
                    task = (model, lead, season, seed)
                    cell = c.cell_dir(root, "develop", *task)
                    done_sha = c.digest(cell / "done.json")
                    rec = c.check_dev(root, doc, protocol_sha, *task, expected_sha=done_sha)
                    hashes[c.key(*task)] = done_sha
                    weights = {v for name, v in rec["artifacts"].items() if name.endswith(".pt")}
                    c.require(len(weights) == pre and seen.isdisjoint(weights), "Duplicate cell checkpoint")
                    seen.update(weights)
                    arr = c.dev_arrays(cell / "dev.npz", rec["artifacts"]["dev.npz"], cfg)
                    if np.isnan(truth[0, j]):
                        truth[:, j] = arr["truth"]
                    c.require(np.array_equal(truth[:, j], arr["truth"]), "Shared target differs by task")
                    pred[i, :, :, :, j, k] = arr["pred"]
                    fit[i, :, :, j, k] = arr["fit_rmse"]
                    curve[i, :, j, k] = arr["cmip_mse"]
        c.require(np.isfinite(truth).all(), "Missing validation target")
        y = np.broadcast_to(truth[:, :, None], (23, 12, 22))
        rows, curves = summarize(model, pred, fit, y, curve, cfg)
        all_scores.extend(rows)
        pretrain.extend(curves)
    chosen, primary = choose(all_scores, c.MODELS)
    summary, pre_bytes = csv_bytes(all_scores), csv_bytes(pretrain)
    selection = dict(
        version=1,
        protocol_sha256=protocol_sha,
        primary=primary,
        chosen=chosen,
        development=hashes,
        truth_sha256=hashlib.sha256(truth.astype("<f4").tobytes()).hexdigest(),
        dev_summary_sha256=hashlib.sha256(summary).hexdigest(),
        dev_pretrain_sha256=hashlib.sha256(pre_bytes).hexdigest(),
        selector_sha256=c.digest(Path(__file__)),
    )
    return selection, summary, pre_bytes


def verify_selection(root, doc, protocol_sha):
    root = Path(root)
    selection, hashed = c.read_selection(root, protocol_sha)
    expected, table, curve = compute_selection(root, doc, protocol_sha)
    c.require(c.encode(selection) == c.encode(expected), "Selection differs from development archive")
    for name, payload in (("dev_summary.csv", table), ("dev_pretrain.csv", curve)):
        c.require(c.regular(root / name).read_bytes() == payload, f"Incorrect {name}")
    return selection, hashed


def run(root, data_dir):
    from ocean import data, train

    root = Path(root)
    doc, sha = c.read_protocol(root)
    for stage in ("refit", "freeze.json", "freeze.sha256", "eval", "scores"):
        p = root / stage
        c.require(not p.exists() and not p.is_symlink(), "Refit or evaluation has started")
    selector_sha = c.digest(Path(__file__))
    selection, table, curve = compute_selection(root, doc, sha)
    a = data.load_archive(Path(data_dir), "SODA")
    c.require(train.archive_digest(a) == doc["archives"]["SODA"], "SODA source changed")
    y = np.ascontiguousarray(a.labels[0, 77:100, :], dtype="<f4")
    c.require(hashlib.sha256(y.tobytes()).hexdigest() == selection["truth_sha256"], "SODA target mismatch")
    c.require(
        selector_sha == selection["selector_sha256"] and c.read_protocol(root)[1] == sha,
        "Selection inputs changed",
    )
    c.keep_or_publish(root / "dev_summary.csv", table)
    c.keep_or_publish(root / "dev_pretrain.csv", curve)
    h = c.seal(root, "selection", selection)
    c.require(c.read_selection(root, sha)[1] == h, "Selection readback failed")
    return selection, h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    args = p.parse_args()
    v, h = run(args.root, args.data)
    print("Locked", v["primary"], v["chosen"], "SHA256", h)


if __name__ == "__main__":
    main()
