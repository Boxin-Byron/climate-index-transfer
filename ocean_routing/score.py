"""Score the frozen SODA development trajectories without accessing source data."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from ocean_routing import training as tr
from ocean_memory import select as ms
from ocean import select as legacy
from scripts import memory_members as mm

MODELS = ("C", "E0", "E1", "E2")
BANDS = ("2-23", "8-19", "13-23", "JAS_8-19")
BAND_FIELDS = (
    "model",
    "mode",
    "step",
    "neutral",
    "band",
    "n_cells",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "mean_member_rmse",
    "mean_fit_rmse",
    "n_fit_down_val_up_prev",
)
CELL_FIELDS = ("model", "season", "lead", "origin_month", "r", "rmse", "bias", "sd_ratio")
CONTRAST_FIELDS = (
    "mode",
    "contrast",
    "band",
    "delta_r",
    "r_low",
    "r_high",
    "r_undefined_draws",
    "delta_rmse",
    "rmse_low",
    "rmse_high",
    "rmse_undefined_draws",
)


def mask_for(band):
    season = np.arange(1, 13)[:, None]
    lead = np.arange(2, 24)[None, :]
    origin = (season - lead) % 12 + 1
    if band == "2-23":
        return np.ones((12, 22), dtype=bool)
    mask = np.broadcast_to(
        (lead >= (13 if band == "13-23" else 8)) & (lead <= (23 if band == "13-23" else 19)), (12, 22)
    ).copy()
    if band == "JAS_8-19":
        mask &= np.isin(origin, (7, 8, 9))
    return mask


def metrics(p, y):
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    p0, y0 = p - np.take(p, [0], axis=-3), y - np.take(y, [0], axis=-3)
    pc, yc = p0 - p0.mean(axis=-3, keepdims=True), y0 - y0.mean(axis=-3, keepdims=True)
    ps, ys = np.sqrt(np.mean(pc * pc, axis=-3)), np.sqrt(np.mean(yc * yc, axis=-3))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "r": np.clip(np.mean(pc * yc, axis=-3) / (ps * ys), -1.0, 1.0),
            "rmse": np.sqrt(np.mean((p - y) ** 2, axis=-3)),
            "bias": np.mean(p - y, axis=-3),
            "sd_ratio": np.where(ys > 0, ps / ys, np.nan),
        }


def band_stats(p, y, mask):
    vals = metrics(p, y)
    return {key: float(np.mean(value[mask])) for key, value in vals.items()}


def indices(draws=10000):
    starts = np.random.default_rng(20261226).integers(0, 23, size=(draws, 8))
    return ((starts[:, :, None] + np.arange(3)) % 23).reshape(draws, 24)[:, :23]


def bootstrap(a, b, y, mask, idx, batch=128):
    values = {"r": [], "rmse": []}
    for start in range(0, len(idx), batch):
        ix = idx[start : start + batch]
        am, bm = metrics(a[ix], y[ix]), metrics(b[ix], y[ix])
        for key in values:
            values[key].append(np.mean((am[key] - bm[key])[:, mask], axis=1))
    result = {}
    for key, chunks in values.items():
        draws = np.concatenate(chunks)
        valid = draws[np.isfinite(draws)]
        result[key] = (
            float(np.percentile(valid, 2.5)) if len(valid) else None,
            float(np.percentile(valid, 97.5)) if len(valid) else None,
            int(len(draws) - len(valid)),
        )
    return result


def signed_arrays(path, expected, shapes):
    ms.check_file(path)
    payload = path.read_bytes()
    mm._require(hashlib.sha256(payload).hexdigest() == expected, "NPZ signature mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        mm._require(
            len(archive.files) == len(shapes) and set(archive.files) == set(shapes), "Invalid NPZ keys"
        )
        return {k: ms.exact_array(archive, k, shape) for k, shape in shapes.items()}


def validate(root, reference):
    root, reference = Path(root), Path(reference)
    mm._require(not root.is_symlink() and not reference.is_symlink(), "Linked root")
    root, reference = mm._roots(root, reference)
    run = ms.strict_json(root / "run.json")
    for key, expected in (
        ("config", tr.CONFIG.to_dict()),
        ("epoch", tr.EPOCH),
        ("modes", list(tr.MODES)),
        ("steps", list(tr.STEPS)),
        ("code_sha256", tr._code_digests()),
    ):
        mm._matches(run[key], expected, "Run " + key)
    mm._require(type(run["threads"]) is int and run["threads"] > 0, "Invalid thread count")
    data = legacy.validate_data_digest(
        run["data_digest"],
        "routing development",
        expected_archives=legacy.DEV_ARCHIVE_NAMES,
        expected_issue_keys=legacy.DEV_ISSUE_COUNT_KEYS,
    )
    mm._matches(data["issue_counts"], tr.ISSUE_COUNTS, "Issue counts")
    selection_sha = ms.digest(reference / "selection.json", run["reference_selection_sha256"])
    ms.exact_dirs(root / "dev", tr.MODELS)
    for model in tr.MODELS:
        ms.exact_dirs(root / "dev" / model, [str(seed) for seed in tr.SEEDS])
    selection, selected_sha = tr._reference_json(reference / "selection.json")
    mm._matches(selected_sha, selection_sha, "Reference selection payload")
    records, truth = {}, None
    c_params = None
    for seed in tr.SEEDS:
        ref_data, ref_sha, freeze_sha, ref_truth, ref_params = tr._reference(
            reference, seed, run["threads"]
        )
        mm._matches(ref_data, data, "Reference data")
        mm._matches(ref_sha, selection_sha, "Reference selection")
        mm._matches(freeze_sha, run["reference_freeze_sha256"], "Reference freeze")
        if c_params is None:
            c_params = ref_params
        mm._matches(ref_params, 289245, "Fixed C parameter count")
        mm._matches(ref_params, c_params, "C parameter count")
        cdir = mm._directory(reference, "dev", "C", str(seed))
        arrays = signed_arrays(
            cdir / "dev.npz",
            selection["dev_artifacts"]["C"][str(seed)]["dev_sha256"],
            {"pred": (1, 2, 5) + tr.CUBE, "truth": tr.CUBE, "fit_rmse": (1, 2, 5), "val_rmse": (1, 2, 5)},
        )
        mm._require(np.array_equal(arrays["truth"], ref_truth), "Reference NPZ truth mismatch")
        records[("C", seed)] = {k: (v[0] if k != "truth" else v) for k, v in arrays.items()}
        if truth is None:
            truth = ref_truth
        mm._require(np.array_equal(truth, ref_truth), "Reference truth mismatch")
    for model in tr.MODELS:
        for seed in tr.SEEDS:
            directory = mm._directory(root, "dev", model, str(seed))
            done = ms.strict_json(directory / "done.json")
            for k, v in dict(run, model=model, seed=seed).items():
                mm._matches(done[k], v, "Member " + k)
            mm._matches(done["params"], c_params + tr.EXTRA_PARAMS[model], "Model parameters")
            mm._matches(
                done["mode_trainable"],
                {"full": c_params + tr.EXTRA_PARAMS[model], "head": 29201 + tr.EXTRA_PARAMS[model]},
                "Transfer parameters",
            )
            mm._require(set(done["artifacts"]) == set(tr.ARTIFACTS), "Invalid artifacts")
            for name in tr.ARTIFACTS:
                ms.digest(directory / name, done["artifacts"][name])
            arr = signed_arrays(
                directory / "dev.npz",
                done["artifacts"]["dev.npz"],
                {
                    "pred": (2, 5) + tr.CUBE,
                    "neutral": (2,) + tr.CUBE,
                    "truth": tr.CUBE,
                    "fit_rmse": (2, 5),
                    "val_rmse": (2, 5),
                },
            )
            mm._require(np.array_equal(arr["truth"], truth), "Validation truth mismatch")
            mm._require(
                np.array_equal(arr["pred"][0, 0], arr["pred"][1, 0])
                and arr["fit_rmse"][0, 0] == arr["fit_rmse"][1, 0]
                and arr["val_rmse"][0, 0] == arr["val_rmse"][1, 0],
                "Step zero mismatch",
            )
            rmse = np.sqrt(np.mean((arr["pred"] - truth) ** 2, axis=2)).mean(axis=(-2, -1))
            mm._require(
                (arr["fit_rmse"] >= 0).all()
                and (arr["val_rmse"] >= 0).all()
                and np.allclose(rmse, arr["val_rmse"], rtol=0, atol=ms.RMSE_TOL),
                "Validation RMSE mismatch",
            )
            records[(model, seed)] = arr
    ms.digest(reference / "selection.json", selection_sha)
    ms.digest(reference / "freeze.json", run["reference_freeze_sha256"])
    return records, truth, selection_sha, run["reference_freeze_sha256"]


def calculate(records, truth, idx):
    bands, cells, contrasts, ensembles = [], [], [], {}
    for model in MODELS:
        for mi, mode in enumerate(tr.MODES):
            for si, step in enumerate(tr.STEPS):
                for neutral in (False, True) if model != "C" and step == 72 else (False,):
                    members = np.stack(
                        [
                            records[(model, s)]["neutral"][mi]
                            if neutral
                            else records[(model, s)]["pred"][mi, si]
                            for s in tr.SEEDS
                        ]
                    )
                    pred = members.mean(axis=0, dtype=np.float64)
                    ensembles[(model, mode, step, neutral)] = pred
                    for band in BANDS:
                        mask = mask_for(band)
                        row = dict(
                            model=model,
                            mode=mode,
                            step=step,
                            neutral=int(neutral),
                            band=band,
                            n_cells=int(mask.sum()),
                            **band_stats(pred, truth, mask),
                        )
                        row["mean_member_rmse"] = float(
                            np.mean([band_stats(p, truth, mask)["rmse"] for p in members])
                        )
                        row["mean_fit_rmse"] = row["n_fit_down_val_up_prev"] = ""
                        if band == "2-23" and not neutral:
                            row["mean_fit_rmse"] = float(
                                np.mean([records[(model, s)]["fit_rmse"][mi, si] for s in tr.SEEDS])
                            )
                            if si:
                                row["n_fit_down_val_up_prev"] = sum(
                                    records[(model, s)]["fit_rmse"][mi, si]
                                    < records[(model, s)]["fit_rmse"][mi, si - 1]
                                    and records[(model, s)]["val_rmse"][mi, si]
                                    > records[(model, s)]["val_rmse"][mi, si - 1]
                                    for s in tr.SEEDS
                                )
                        bands.append(row)
                    if mode == "full" and step == 72 and not neutral:
                        met = metrics(pred, truth)
                        for season in range(1, 13):
                            for lead in range(2, 24):
                                cells.append(
                                    dict(
                                        model=model,
                                        season=season,
                                        lead=lead,
                                        origin_month=(season - lead) % 12 + 1,
                                        **{k: float(v[season - 1, lead - 2]) for k, v in met.items()},
                                    )
                                )
    for mode in tr.MODES:
        for a, b in [
            ("E0", "C"),
            ("E1", "C"),
            ("E2", "C"),
            ("E1", "E0"),
            ("E2", "E1"),
            ("E0_off", "E0"),
            ("E1_off", "E1"),
            ("E2_off", "E2"),
        ]:
            pa = ensembles[(a.replace("_off", ""), mode, 72, a.endswith("_off"))]
            pb = ensembles[(b, mode, 72, False)]
            for band in BANDS:
                mask = mask_for(band)
                ma, mb = band_stats(pa, truth, mask), band_stats(pb, truth, mask)
                ci = bootstrap(pa, pb, truth, mask, idx)
                contrasts.append(
                    dict(
                        mode=mode,
                        contrast=a + "-" + b,
                        band=band,
                        delta_r=ma["r"] - mb["r"],
                        r_low=ci["r"][0],
                        r_high=ci["r"][1],
                        r_undefined_draws=ci["r"][2],
                        delta_rmse=ma["rmse"] - mb["rmse"],
                        rmse_low=ci["rmse"][0],
                        rmse_high=ci["rmse"][1],
                        rmse_undefined_draws=ci["rmse"][2],
                    )
                )
    return bands, cells, contrasts


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(root, reference, out):
    root, reference, out = Path(root), Path(reference), Path(out)
    mm._require(
        not out.is_symlink() and out.resolve() == root.resolve() / "scores", "Output must be RUN/scores"
    )
    mm._require(not out.exists(), "Output already exists")
    records, truth, selection_sha, freeze_sha = validate(root, reference)
    bands, cells, contrasts = calculate(records, truth, indices())
    primary = [
        r for r in contrasts if r["mode"] == "full" and r["contrast"] == "E2-C" and r["band"] in BANDS[:3]
    ]
    mm._require(
        len(primary) == 3 and {r["band"] for r in primary} == set(BANDS[:3]), "Missing primary bands"
    )
    eligible = all(
        np.isfinite(r["delta_r"])
        and np.isfinite(r["delta_rmse"])
        and r["delta_r"] > 0
        and r["delta_rmse"] < 0
        for r in primary
    )
    summary = {
        "primary": {
            "comparison": "E2-C",
            "mode": "full",
            "step": 72,
            "bands": primary,
            "historical_review_basis": bool(eligible),
        },
        "scope": "SODA development only; no deployment or model selection",
        "receipt": {
            "reference_selection_sha256": selection_sha,
            "reference_freeze_sha256": freeze_sha,
            "members": 15,
            "reference_members": 5,
        },
        "bootstrap": {"draws": 10000, "seed": 20261226, "block_years": 3},
    }

    # Undefined point values remain blank in CSV and null in JSON.
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        return value

    out.mkdir()
    write_csv(out / "bands.csv", BAND_FIELDS, [clean(r) for r in bands])
    write_csv(out / "cells.csv", CELL_FIELDS, [clean(r) for r in cells])
    write_csv(out / "contrasts.csv", CONTRAST_FIELDS, [clean(r) for r in contrasts])
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(clean(summary), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.root, args.reference, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
