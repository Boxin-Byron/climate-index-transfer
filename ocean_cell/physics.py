"""Descriptive heat contrasts in the new, already frozen single-cell hindcasts."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import io
from pathlib import Path

import numpy as np

from ocean import perturb
from ocean_cell import contract as c, evaluate as e, report

DELTA = 0.2
REGIMES = ("warm", "cold")
PATTERNS = ("heat", "tilt")
SIGNS = ("plus", "minus")
FIELDS = tuple(f"{p}_{s}" for p in PATTERNS for s in SIGNS)
TARGETS = ("observed", *report.NAMES)
SLOPES = ("b_sst", "b_heat", "b_tilt")
RESPONSE = tuple(f"{p}_{q}" for p in PATTERNS for q in ("gain", "unanimous"))
CONDITIONAL = tuple(f"{m}_{r}" for m in ("bias", "heat", "tilt") for r in REGIMES)
VALUES = SLOPES + RESPONSE + CONDITIONAL


def spatial(archive):
    masks = perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
    patterns = perturb.build_perturbation_patterns(archive.lat, archive.lon, masks["wet_t300"], DELTA)
    weights = masks["h_weights"]
    c.require(np.array_equal(masks["h_wet"], patterns["h_wet"]), "Thermal domain mismatch")
    c.require(
        abs(np.sum(weights * patterns["tilt_unit"])) < 1e-12
        and abs(np.sum(weights * patterns["tilt_unit"] ** 2) - 1) < 1e-12,
        "Redistribution changes area mean or RMS",
    )
    return masks, patterns


def indices(x, masks, patterns):
    last = np.asarray(x, dtype=np.float64)[:, -1]
    heat = last[:, 1] * masks["h_weights"]
    return {
        "S": np.sum(last[:, 0] * masks["s0_weights"], axis=(1, 2)),
        "H": np.sum(heat, axis=(1, 2)),
        "Z": np.sum(heat * patterns["tilt_unit"], axis=(1, 2)),
    }


def variants(cell, patterns):
    import torch

    x = cell.x.numpy()
    result = {}
    for p in PATTERNS:
        for sign, code in zip((1, -1), SIGNS):
            y = perturb.apply_t300_perturbation(x, patterns[p + "_unit"], sign * DELTA)
            c.require(
                np.array_equal(x[:, :, 0], y[:, :, 0]) and np.isfinite(y).all(),
                "Surface temperatures changed or perturbation is nonfinite",
            )
            result[p + "_" + code] = replace(cell, x=torch.from_numpy(y))
    return result


def fit_factors(s, h, z, f):
    # Do not mistake conditioning on two coarse proxies for a controlled perturbation.
    a = np.column_stack((np.ones_like(s), s, h, z)).astype(np.float64)
    weights, _, rank, _ = np.linalg.lstsq(a, np.asarray(f, dtype=np.float64), rcond=None)
    return dict(zip(SLOPES, weights[1:] if rank == 4 else (np.nan,) * 3))


def describe(s, h, z, truth, prediction, shifts):
    s, h, z, truth, prediction = [np.asarray(x, dtype=np.float64) for x in (s, h, z, truth, prediction)]
    c.require(
        all(v.shape == (34,) and np.isfinite(v).all() for v in (s, h, z, truth, prediction)),
        "Invalid annual vector",
    )
    states = {"warm": s >= 0.5, "cold": s <= -0.5}
    eligible = all(int(x.sum()) >= 3 for x in states.values())
    row = dict(n_warm=int(states["warm"].sum()), n_cold=int(states["cold"].sum()), paired=int(eligible))
    row.update({f: np.nan for f in VALUES})
    row.update(fit_factors(s, h, z, prediction))
    measures = {"bias": prediction - truth}
    if shifts is not None:
        c.require(
            set(shifts) == set(FIELDS)
            and all(a.shape == (5, 34) and np.isfinite(a).all() for a in shifts.values()),
            "Invalid paired predictions",
        )
        for pattern in PATTERNS:
            pos, neg = (shifts[pattern + "_" + k].astype(np.float64) for k in SIGNS)
            slopes = (pos - neg) / (2 * DELTA)
            measures[pattern] = slopes.mean(axis=0)
            row[pattern + "_gain"] = float(slopes.mean())
            means = slopes.mean(axis=1)
            row[pattern + "_unanimous"] = int(np.all(means > 0) or np.all(means < 0))
    if eligible:
        for k, value in measures.items():
            for reg, mask in states.items():
                row[k + "_" + reg] = float(value[mask].mean())
    return row


def summarize(rows):
    groups = [("lead", str(l), l, l) for l in c.LEADS] + [("band", k, i, j) for k, i, j in report.BANDS]
    results = []
    for m in TARGETS:
        part = [r for r in rows if r["model"] == m]
        c.require(
            len(part) == 264
            and {(r["lead"], r["season"]) for r in part} == {(l, s) for l in c.LEADS for s in c.SEASONS},
            "Incomplete physics rows",
        )
        for axis, key, lo, hi in groups:
            sub = [r for r in part if lo <= r["lead"] <= hi]
            use = [r for r in sub if r["paired"]]
            line = dict(
                model=m,
                scope=axis,
                group=key,
                n_cells=len(sub),
                paired_cells=len(use),
                paired_warm_years=sum(r["n_warm"] for r in use),
                paired_cold_years=sum(r["n_cold"] for r in use),
            )
            for k in VALUES:
                v = np.array([r[k] for r in (use if k in CONDITIONAL else sub)], dtype=float)
                line[k] = float(v.mean()) if len(v) and np.isfinite(v).all() else np.nan
                line[k + "_cells"] = int(np.isfinite(v).sum())
            results.append(line)
    return results


def analyze(arrays, raw):
    rows = []
    truth = arrays["truth"].astype(np.float64)
    ensembles = {
        m: (arr.astype(np.float64).mean(axis=0) if arr.ndim == 4 else arr.astype(np.float64))
        for m, arr in arrays.items()
        if m != "truth"
    }
    ensembles["observed"] = truth
    for m in TARGETS:
        for lead in c.LEADS:
            for season in c.SEASONS:
                k = (slice(None), season - 1, lead - 2)
                v = {f: raw[m + "_" + f][(slice(None),) + k] for f in FIELDS} if m in c.MODELS else None
                line = describe(*(raw[t][k] for t in ("S", "H", "Z")), truth[k], ensembles[m][k], v)
                if m == "observed":
                    line["bias_warm"] = line["bias_cold"] = np.nan
                rows.append(dict(model=m, lead=lead, season=season, **line))
    return rows, summarize(rows)


def probe(root, archive, arrays, frozen, doc):
    from ocean_cell import training as t

    masks, patterns = spatial(archive)
    raw = {k: np.full(e.CUBE, np.nan, dtype=np.float64) for k in ("S", "H", "Z")}
    raw.update(
        {
            m + "_" + f: np.full((len(c.SEEDS),) + e.CUBE, np.nan, dtype=np.float32)
            for m in c.MODELS
            for f in FIELDS
        }
    )
    max_error = 0.0
    for lead in c.LEADS:
        for season in c.SEASONS:
            coords = (slice(None), season - 1, lead - 2)
            cell = t.extract_cell(archive, e.BOUNDS, t.CellKey("A", lead, season, 42))
            c.require(np.array_equal(arrays["truth"][coords], cell.y.numpy()), "Historical target changed")
            for k, v in indices(cell.x.numpy(), masks, patterns).items():
                raw[k][coords] = v
            modified = variants(cell, patterns)
            for m in c.MODELS:
                for index, seed in enumerate(c.SEEDS):
                    task = (m, lead, season, seed)
                    file = c.cell_dir(root, "refit", *task) / "model.pt"
                    entry = frozen["refit"][c.key(*task)]
                    model = e.checked_model(
                        c.checked_bytes(file, entry["model_sha256"]), m, doc["params"][m]
                    )
                    pred, _ = t.predict(model, cell, e.BATCH_SIZE)
                    pos = (index,) + coords
                    error = float(np.max(np.abs(pred - arrays[m][pos])))
                    c.require(error <= 1e-4, "Unperturbed prediction differs from the signed run")
                    max_error = max(max_error, error)
                    for f, v in modified.items():
                        raw[m + "_" + f][pos] = t.predict(model, v, e.BATCH_SIZE)[0]
        print("Probe through lead", lead, flush=True)
    c.require(all(np.isfinite(a).all() for a in raw.values()), "Missing perturbation output")
    return raw, max_error


def csv_content(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                for k, v in row.items()
            }
        )
    return stream.getvalue().encode("utf-8")


def run(root, baseline, data):
    import torch
    from ocean import data as source, train

    train.configure_cpu(1)
    torch.use_deterministic_algorithms(True)
    root, baseline, data = map(Path, (root, baseline, data))
    store, target = root / "probes", root / "physics"
    for d, names in ((store, {"sensitivity.npz", "receipt.json"}), (target, {"cells.csv", "means.csv"})):
        c.require(
            not d.is_symlink()
            and (
                not d.exists()
                or (d.is_dir() and all(z.name in names and not z.is_symlink() for z in d.iterdir()))
            ),
            "Unexpected probe files or completed run",
        )
    scripts = ["ocean/perturb.py", "ocean_cell/physics.py", "ocean_cell/report.py"]
    code = {k: c.digest(c.REPO / k) for k in scripts}
    frozen, fh = e.verify_freeze(root, baseline)
    doc, _ = c.read_protocol(root)
    summary, sh = c.read_record(root / "eval" / "summary.json")
    arrays, check = report.load(root)
    c.require(
        frozen == check
        and summary["freeze_sha256"] == fh
        and e.verify_godas_sources(data) == summary["godas_source_hashes"],
        "Archive or freeze changed",
    )
    archive = source.load_archive(data, "GODAS")
    c.require(
        train.archive_digest(archive)["sha256"] == summary["godas_data_sha256"], "Decoded GODAS changed"
    )
    raw, error = probe(root, archive, arrays, frozen, doc)
    rows, means = analyze(arrays, raw)
    c.require(
        c.read_seal(root, "freeze")[1] == fh
        and sh == c.digest(root / "eval" / "summary.json")
        and c.digest(root / "eval" / "predictions.npz") == summary["predictions_sha256"],
        "Input changed",
    )
    payload = io.BytesIO()
    np.savez_compressed(payload, **raw)
    c.require(
        code == {k: c.digest(c.REPO / k) for k in scripts}
        and e.code_digests(c.read_protocol(root)[0]) == frozen["code_sha256"],
        "Analysis source changed",
    )
    c.keep_or_publish(store / "sensitivity.npz", payload.getvalue())
    c.keep_or_publish(target / "cells.csv", csv_content(rows))
    c.keep_or_publish(target / "means.csv", csv_content(means))
    files = ["probes/sensitivity.npz", "physics/cells.csv", "physics/means.csv"]
    receipt = dict(
        freeze_sha256=fh,
        summary_sha256=sh,
        delta=DELTA,
        n_networks=3960,
        n_responses=4 * 3960 * 34,
        max_error=error,
        code=code,
        outputs={k: c.digest(root / k) for k in files},
    )
    c.seal(store, "receipt", receipt)
    print("Probe completed", len(rows), len(means), "base replay maximum", error, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "data"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.baseline, a.data)


if __name__ == "__main__":
    main()
