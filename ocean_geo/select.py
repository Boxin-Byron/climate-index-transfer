"""Seal one inner-period schedule per geographic architecture and lead band."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
from pathlib import Path
import re

import numpy as np

from ocean_cell import contract as base
from ocean_cell.training import CellKey, load_verified_archive
from ocean_geo import contract as c

from ocean_cell.contract import require


INNER_FIELDS = (
    "model",
    "band",
    "pre_epoch",
    "mode",
    "rmse",
    "r",
    "mean_fit_rmse",
    "mean_seed_rmse",
    "bias",
    "sd_ratio",
    "n_cells",
    "minimum",
    "delta_rmse",
    "paired_se",
    "eligible",
    "selected",
)
LEARNING_FIELDS = ("model", "pre_epoch", "mean_cmip_mse")


def band_name(band):
    return f"{band[0]}-{band[1]}"


def coverage(root):
    """Allow documented inactive worker artifacts; reject missing or extra cells."""

    def exact(folder, names, sidecars=False):
        require(folder.is_dir() and not folder.is_symlink(), "Missing or linked development directory")
        found = set()
        for p in folder.iterdir():
            require(not p.is_symlink(), "Linked development entry")
            if p.name in names and p.is_dir():
                found.add(p.name)
            elif sidecars and re.fullmatch(r"\.4[2-6]\.lock", p.name) and p.is_file():
                continue
            elif sidecars and re.fullmatch(r"\.4[2-6](?:\.work)?\.failed\.\d+", p.name) and p.is_dir():
                continue
            else:
                raise ValueError("Unexpected development path or active task")
        require(found == names, "Incomplete development grid")

    directory = Path(root) / "dev"
    exact(directory, set(c.MODELS))
    for model in c.MODELS:
        exact(directory / model, {f"L{l:02d}" for l in c.LEADS})
        for lead in c.LEADS:
            d = directory / model / f"L{lead:02d}"
            exact(d, {f"S{season:02d}" for season in c.SEASONS})
            for season in c.SEASONS:
                exact(d / f"S{season:02d}", set(map(str, c.SEEDS)), sidecars=True)


def load_inner_truth(data, protocol):
    soda = c.inner_source(load_verified_archive(Path(data), protocol, "SODA"))
    fit = slice(*c.SPLITS["inner_fit"])
    val = slice(*c.SPLITS["inner_val"])
    # Match the float32 targets used by extract_cell in development.
    truth = np.concatenate((soda.labels[0, fit], soda.labels[0, val])).astype("<f4")
    require(truth.shape == (65, 12) and np.isfinite(truth).all(), "Wrong inner targets")
    return truth


def mean_defined(x):
    return float(x.mean()) if np.isfinite(x).all() else ""


def member_statistics(pred, fit, truth, fit_truth):
    """Seed averages precede year-wise metrics; the final reduction weights cells equally."""
    pred, fit, truth, fit_truth = (np.asarray(a, dtype=np.float64) for a in (pred, fit, truth, fit_truth))
    require(
        pred.shape == (len(c.SEEDS), 15) + truth.shape[1:]
        and fit.shape == (len(c.SEEDS), 50) + truth.shape[1:]
        and truth.shape[0] == 15
        and fit_truth.shape == (50,) + truth.shape[1:]
        and all(np.isfinite(a).all() for a in (pred, fit, truth, fit_truth)),
        "Invalid inner ensemble",
    )
    forecast = pred.mean(axis=0)
    error = forecast - truth
    # Subtract a first-year origin before centering, so constant series have exactly zero spread.
    x, y = forecast - forecast[0], truth - truth[0]
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    sd_x = np.sqrt((x * x).mean(axis=0))
    sd_y = np.sqrt((y * y).mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((sd_x > 0) & (sd_y > 0), np.clip((x * y).mean(0) / (sd_x * sd_y), -1, 1), np.nan)
        ratio = np.where(sd_y > 0, sd_x / sd_y, np.nan)
    squared = error * error
    metrics = dict(
        rmse=float(np.sqrt(squared.mean(axis=0)).mean()),
        r=mean_defined(r),
        mean_fit_rmse=float(np.sqrt(((fit.mean(axis=0) - fit_truth) ** 2).mean(axis=0)).mean()),
        mean_seed_rmse=float(np.sqrt(((pred - truth) ** 2).mean(axis=1)).mean()),
        bias=float(error.mean()),
        sd_ratio=mean_defined(ratio),
        n_cells=int(np.prod(truth.shape[1:])),
    )
    require(all(v == "" or np.isfinite(v) for v in metrics.values()), "Nonfinite inner score")
    return metrics, squared


def bootstrap_indices():
    """Return the common circular three-year blocks in their sampled order."""
    rng = np.random.default_rng(c.CONFIG["bootstrap_seed"])
    block = c.CONFIG["block_years"]
    starts = rng.integers(0, 15, size=(c.CONFIG["draws"], 15 // block))
    return ((starts[:, :, None] + np.arange(block)) % 15).reshape(-1, 15)


def bootstrap_weights(indices):
    # The metric depends only on the multiplicity of each year, not its position in a draw.
    return (indices[:, :, None] == np.arange(15)).sum(axis=1) / 15.0


def bootstrap_rmse(squared, weights):
    flat = squared.reshape(15, -1)
    # Avoid materializing (draw, year, cell). The non-BLAS contraction is single-threaded.
    sampled_mse = np.einsum("dy,yc->dc", weights, flat, optimize=False)
    scores = np.sqrt(sampled_mse).mean(axis=1)
    require(np.isfinite(scores).all(), "Nonfinite bootstrap score")
    return scores


def preference(row):
    return c.MODES.index(row["mode"]), row["pre_epoch"]


def choose_band(rows, sampled):
    require(
        len(rows) == len(c.PRE) * len(c.MODES) == len(sampled)
        and {(r["pre_epoch"], r["mode"]) for r in rows} == set(itertools.product(c.PRE, c.MODES)),
        "Incomplete band candidates",
    )
    best = min(range(len(rows)), key=lambda i: (rows[i]["rmse"], preference(rows[i])))
    for i, row in enumerate(rows):
        delta = row["rmse"] - rows[best]["rmse"]
        se = float(np.std(sampled[i] - sampled[best], ddof=1))
        require(np.isfinite(delta) and np.isfinite(se), "Nonfinite paired score")
        row.update(
            minimum=int(i == best),
            delta_rmse=delta,
            paired_se=se,
            eligible=int(delta <= se + 1e-12),
            selected=0,
        )
    preferred = min((row for row in rows if row["eligible"]), key=preference)
    preferred["selected"] = 1
    return dict(pre_epoch=preferred["pre_epoch"], mode=preferred["mode"])


def summarize(model, pred, fit, truth, curve, weights):
    # Forecasts: seed, pre, mode, year, season, lead. Targets: year, season.
    rows, chosen = [], {}
    for band in c.BANDS:
        first, last = band
        name = band_name(band)
        span = slice(first - c.LEADS[0], last - c.LEADS[0] + 1)
        shape = (len(c.SEASONS), last - first + 1)
        y = np.broadcast_to(truth[50:, :, None], (15,) + shape)
        y_fit = np.broadcast_to(truth[:50, :, None], (50,) + shape)
        group, sampled = [], []
        for i, pre in enumerate(c.PRE):
            for j, mode in enumerate(c.MODES):
                metrics, squared = member_statistics(
                    pred[:, i, j, ..., span], fit[:, i, j, ..., span], y, y_fit
                )
                group.append(dict(model=model, band=name, pre_epoch=pre, mode=mode, **metrics))
                sampled.append(bootstrap_rmse(squared, weights))
        chosen[name] = choose_band(group, sampled)
        rows.extend(group)
    curves = [
        dict(model=model, pre_epoch=i + 1, mean_cmip_mse=float(v))
        for i, v in enumerate(curve.mean(axis=(0, 2, 3)))
    ]
    return rows, curves, chosen


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def compute_selection(root, ph, truth):
    require(
        base.valid_hash(ph) and truth.shape == (65, 12) and np.isfinite(truth).all(),
        "Invalid selection inputs",
    )
    coverage(root)
    development, seen, chosen, all_scores, all_curves = {}, set(), {}, [], []
    weights = bootstrap_weights(bootstrap_indices())
    shape = (len(c.SEEDS), len(c.PRE), len(c.MODES))
    cells = (len(c.SEASONS), len(c.LEADS))
    for model in c.MODELS:
        pred = np.empty(shape + (15,) + cells, dtype=np.float64)
        fit = np.empty(shape + (50,) + cells, dtype=np.float64)
        curve = np.empty((len(c.SEEDS), max(c.PRE)) + cells, dtype=np.float64)
        for k, lead in enumerate(c.LEADS):
            for j, season in enumerate(c.SEASONS):
                for i, seed in enumerate(c.SEEDS):
                    key = CellKey(model, lead, season, seed)
                    record, h, a = c.inner_receipt(root, key, ph)
                    development[base.key(model, lead, season, seed)] = h
                    checkpoints = {record["artifacts"][f"pre{epoch:02d}.pt"] for epoch in c.PRE}
                    require(
                        len(checkpoints) == len(c.PRE) and seen.isdisjoint(checkpoints),
                        "Duplicate cell checkpoint",
                    )
                    seen.update(checkpoints)
                    require(np.array_equal(a["truth"], truth[:, j]), "Incorrect inner target")
                    pred[i, :, :, :, j, k] = a["pred"]
                    fit[i, :, :, :, j, k] = a["fit_pred"]
                    curve[i, :, j, k] = a["epoch_mse"]
        scores, curves, chosen[model] = summarize(model, pred, fit, truth, curve, weights)
        all_scores.extend(scores)
        all_curves.extend(curves)
    require(set(development) == {base.key(*t) for t in base.tasks()}, "Incomplete development index")
    table = csv_bytes(all_scores, INNER_FIELDS)
    learning = csv_bytes(all_curves, LEARNING_FIELDS)
    selection = dict(
        version=1,
        protocol_sha256=ph,
        selector_sha256=base.digest(Path(__file__)),
        truth_sha256=hashlib.sha256(truth.astype("<f4").tobytes()).hexdigest(),
        inner_sha256=hashlib.sha256(table).hexdigest(),
        learning_sha256=hashlib.sha256(learning).hexdigest(),
        development=development,
        chosen=chosen,
    )
    return selection, table, learning


def _read_table(root, name, digest, fields):
    raw = base.checked_bytes(root / name, digest)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    require(reader.fieldnames == list(fields), f"Invalid {name} columns")
    rows = list(reader)
    require(
        all(set(row) == set(fields) and None not in row.values() for row in rows), f"Invalid {name} row"
    )
    return rows


def read_selection(root, ph):
    root = Path(root)
    selection, h = base.read_seal(root, "selection")
    require(
        set(selection)
        == {
            "version",
            "protocol_sha256",
            "selector_sha256",
            "truth_sha256",
            "inner_sha256",
            "learning_sha256",
            "development",
            "chosen",
        }
        and selection["version"] == 1
        and base.valid_hash(ph)
        and selection["protocol_sha256"] == ph
        and base.valid_hash(selection["truth_sha256"])
        and selection["selector_sha256"] == base.digest(Path(__file__)),
        "Invalid selection protocol or selector",
    )
    development = selection["development"]
    require(
        set(development) == {base.key(*t) for t in base.tasks()}
        and all(base.valid_hash(v) for v in development.values())
        and len(set(development.values())) == len(development),
        "Invalid development index",
    )
    chosen = selection["chosen"]
    bands = [band_name(band) for band in c.BANDS]
    require(set(chosen) == set(c.MODELS), "Invalid architecture schedule")
    for model in c.MODELS:
        require(set(chosen[model]) == set(bands), "Invalid band schedule")
        for setting in chosen[model].values():
            require(
                set(setting) == {"pre_epoch", "mode"}
                and type(setting["pre_epoch"]) is int
                and setting["pre_epoch"] in c.PRE
                and setting["mode"] in c.MODES,
                "Invalid candidate schedule",
            )
    rows = _read_table(root, "inner.csv", selection["inner_sha256"], INNER_FIELDS)
    expected = list(itertools.product(c.MODELS, bands, c.PRE, c.MODES))
    require(
        [(r["model"], r["band"], int(r["pre_epoch"]), r["mode"]) for r in rows] == expected,
        "Incomplete inner table",
    )
    for row in rows:
        setting = chosen[row["model"]][row["band"]]
        is_chosen = setting == dict(pre_epoch=int(row["pre_epoch"]), mode=row["mode"])
        require(row["selected"] == str(int(is_chosen)), "Selection disagrees with inner table")
    curve = _read_table(root, "learning.csv", selection["learning_sha256"], LEARNING_FIELDS)
    require(
        [(r["model"], int(r["pre_epoch"])) for r in curve]
        == list(itertools.product(c.MODELS, range(1, max(c.PRE) + 1))),
        "Incomplete learning table",
    )
    return selection, h


def _guard_selection(root):
    for stage in ("refit", "freeze.json", "freeze.sha256", "eval", "scores"):
        path = root / stage
        require(not path.exists() and not path.is_symlink(), "Refit or evaluation has started")


def run(root, data):
    root = Path(root)
    protocol, ph = c.protocol(root)
    _guard_selection(root)
    selector_sha = base.digest(Path(__file__))
    truth = load_inner_truth(data, protocol)
    selection, table, learning = compute_selection(root, ph, truth)
    require(
        selector_sha == selection["selector_sha256"] and c.protocol(root)[1] == ph,
        "Selection inputs changed",
    )
    _guard_selection(root)
    base.keep_or_publish(root / "inner.csv", table)
    base.keep_or_publish(root / "learning.csv", learning)
    h = base.seal(root, "selection", selection)
    require(read_selection(root, ph)[1] == h, "Selection readback failed")
    return selection, h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    selection, sha = run(args.root, args.data)
    print("Locked", selection["chosen"], "SHA256", sha)


if __name__ == "__main__":
    main()
