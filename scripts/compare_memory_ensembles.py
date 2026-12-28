"""Post-hoc descriptive comparisons of the frozen member ensembles."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from ocean_memory import metrics
from scripts import score_memory_members as score
from validation import replay_memory_members as replay


def signed_arrays(path, sha, shapes):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Prediction archive must be a regular file")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError("Prediction payload signature mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        if len(f.files) != len(set(f.files)) or set(f.files) != set(shapes):
            raise ValueError("Unexpected prediction keys")
        arrays = {}
        for name, shape in shapes.items():
            a = f[name]
            if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
                raise ValueError("Invalid prediction array: " + name)
            arrays[name] = np.array(a, dtype=np.float64)
    return arrays


def inputs(root, previous):
    _, summary = replay.verify_manifests(root, previous)
    audit_payload = (previous / "metadata" / "audit.json").read_bytes()
    if hashlib.sha256(audit_payload).hexdigest() != summary["previous_audit_sha256"]:
        raise ValueError("Historical audit signature mismatch")
    audit = json.loads(audit_payload)
    names = audit["models"]
    if not isinstance(names, list) or len(set(names)) != len(names) or not {"B", "C", "Hu"} <= set(names):
        raise ValueError("Invalid historical models")
    shape = replay.SHAPE
    current_shapes = {"B": (40,) + shape, "C": (40,) + shape, "Ham": shape, "truth": shape}
    old_shapes = {name: (5,) + shape for name in names}
    old_shapes.update(Ham=shape, truth=shape)
    current = signed_arrays(
        root / "members/eval/predictions.npz", summary["predictions_sha256"], current_shapes
    )
    old = signed_arrays(
        previous / "eval/predictions.npz", audit["artifact_digests"]["predictions_sha256"], old_shapes
    )
    if summary["shapes"] != {k: list(v) for k, v in current_shapes.items()}:
        raise ValueError("Evaluation shapes differ")
    for name in ("B", "C"):
        if not np.array_equal(current[name][:5], old[name]):
            raise ValueError("Historical member order or values differ")
    for name in ("truth", "Ham"):
        if not np.array_equal(current[name], old[name]):
            raise ValueError("Historical truth or Ham differs")
    return current, old


def close(a, b):
    return bool(np.allclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=True))


def block_indices(n_boot):
    starts = np.random.default_rng(20261226).integers(0, 34, size=(n_boot, 12))
    return ((starts[:, :, None] + np.arange(3)) % 34).reshape(n_boot, 36)[:, :34]


def calculate(current, old, n_boot=10000):
    truth = current["truth"]
    forecasts = {
        "B40": current["B"].mean(axis=0),
        "C40": current["C"].mean(axis=0),
        "Ham": current["Ham"],
        "Hu": old["Hu"].mean(axis=0),
    }
    cells = {k: metrics._cell_stats(v, truth, np) for k, v in forecasts.items()}
    for k, v in forecasts.items():
        for a, b in zip((cells[k]["r"], cells[k]["rmse"]), replay.stats(v, truth)):
            if not close(a, b):
                raise ValueError("Independent point verification failed")
    masks = {name: mask for name, mask in score.masks() if name in {b[0] for b in metrics.BANDS}}
    _, cov = metrics._evaluate_coverage(cells, list(forecasts), masks, np)
    indices = block_indices(n_boot)
    cell_rows = []
    for model in ("B40", "C40"):
        for season in range(1, 13):
            for lead in range(2, 24):
                row = dict(model=model, season=season, lead=lead)
                row.update(
                    {
                        k: float(cells[model][k][season - 1, lead - 2])
                        for k in ("r", "rmse", "bias", "sd_ratio")
                    }
                )
                cell_rows.append(row)
    rows = []
    for model in ("B40", "C40"):
        for ref in ("Ham", "Hu"):
            intervals = score.bootstrap_all(
                forecasts[model], forecasts[ref], truth, list(masks.items()), indices
            )
            independent = replay.bootstrap(forecasts[model], forecasts[ref], truth, masks, indices)
            for band, mask in masks.items():
                for x, y in zip(intervals[band], independent[band]):
                    if x[1] != y[1] or not close(x[0], y[0]):
                        raise ValueError("Independent bootstrap verification failed")
                m, r = cells[model], cells[ref]
                (ri, rn), (ei, en) = intervals[band]
                row = dict(
                    model=model,
                    reference=ref,
                    band=band,
                    r=float(np.mean(m["r"][mask])),
                    rmse=float(np.mean(m["rmse"][mask])),
                    delta_r=float(np.mean((m["r"] - r["r"])[mask])),
                    delta_rmse=float(np.mean((m["rmse"] - r["rmse"])[mask])),
                    r_lo=ri[0],
                    r_hi=ri[1],
                    rmse_lo=ei[0],
                    rmse_hi=ei[1],
                    n_boot=n_boot,
                    r_undefined_boot=rn,
                    rmse_undefined_boot=en,
                    n_r_undefined=int((~np.isfinite((m["r"] - r["r"])[mask])).sum()),
                    n_rmse_undefined=int((~np.isfinite((m["rmse"] - r["rmse"])[mask])).sum()),
                )
                row.update(
                    {
                        k: cov[(model, ref, band)][k]
                        for k in (
                            "lead_wins",
                            "lead_total",
                            "season_wins",
                            "season_total",
                            "cell_wins",
                            "cell_total",
                        )
                    }
                )
                rows.append(row)
    return cell_rows, rows, cells


def check_prior(root, cells, rows, current):
    with (root / "member_scores/comparisons.csv").open(encoding="utf-8", newline="") as f:
        prior = list(csv.DictReader(f))
    masks = [(n, m) for n, m in score.masks() if n in {b[0] for b in metrics.BANDS}]
    indices = block_indices(10000)
    b, c, truth = current["B"].mean(axis=0), current["C"].mean(axis=0), current["truth"]
    cross = score.bootstrap_all(c, b, truth, masks, indices)
    independent = replay.bootstrap(c, b, truth, dict(masks), indices)
    for band, mask in masks:
        for x, y in zip(cross[band], independent[band]):
            if x[1] != y[1] or not close(x[0], y[0]):
                raise ValueError("Independent bootstrap verification failed")
        for model, ref in (("B40", "Ham"), ("C40", "B40")):
            matching = [r for r in prior if (r["model"], r["reference"], r["band"]) == (model, ref, band)]
            if len(matching) != 1:
                raise ValueError("Missing or duplicate prior comparison")
            for metric in ("r", "rmse"):
                actual = float(np.mean((cells[model][metric] - cells[ref][metric])[mask]))
                expected = float(matching[0]["delta_" + metric] or "nan")
                if not close(actual, expected):
                    raise ValueError("Prior point comparison differs")
        for model, ref in (("B40", "Ham"), ("C40", "B40")):
            old = next(r for r in prior if (r["model"], r["reference"], r["band"]) == (model, ref, band))
            if model == "B40":
                computed = next(
                    r for r in rows if (r["model"], r["reference"], r["band"]) == (model, ref, band)
                )
                vals = (
                    computed["r_lo"],
                    computed["r_hi"],
                    computed["rmse_lo"],
                    computed["rmse_hi"],
                    computed["r_undefined_boot"],
                    computed["rmse_undefined_boot"],
                )
            else:
                (ri, rn), (ei, en) = cross[band]
                vals = (ri[0], ri[1], ei[0], ei[1], rn, en)
            for key, value in zip(
                ("r_lo", "r_hi", "rmse_lo", "rmse_hi", "r_undefined_boot", "rmse_undefined_boot"), vals
            ):
                if not close(value, float(old[key] or "nan")):
                    raise ValueError("Prior bootstrap comparison differs")
            if int(old["n_boot"]) != 10000:
                raise ValueError("Prior bootstrap count differs")
        direct = next(r for r in rows if (r["model"], r["reference"], r["band"]) == ("C40", "Ham", band))
        for metric in ("r", "rmse"):
            values = [
                next(r for r in prior if (r["model"], r["reference"], r["band"]) == (a, b, band))[
                    "delta_" + metric
                ]
                for a, b in (("B40", "Ham"), ("C40", "B40"))
            ]
            parts = [float(v or "nan") for v in values]
            if all(np.isfinite(parts)) and not close(direct["delta_" + metric], sum(parts)):
                raise ValueError("Direct point comparison differs from prior points")


def run(root, previous, out):
    out = Path(out)
    if out.is_symlink():
        raise FileExistsError(out)
    root, previous, out = map(lambda p: Path(p).resolve(), (root, previous, out))
    if root == previous or root in previous.parents or previous in root.parents:
        raise ValueError("Input directories overlap")
    if out != root / "member_context":
        raise ValueError("Output must be root/member_context")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    current, old = inputs(root, previous)
    cell_rows, rows, cells = calculate(current, old)
    check_prior(root, cells, rows, current)
    out.mkdir(parents=False, exist_ok=False)
    score.write_csv(out / "cells.csv", list(cell_rows[0]), cell_rows)
    score.write_csv(out / "comparisons.csv", list(rows[0]), rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.previous, a.out)


if __name__ == "__main__":
    main()
