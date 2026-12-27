"""Read-only, independent replay of the frozen ocean-memory member ensemble."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from validation import replay_memory as base

SEEDS = tuple(range(42, 82))
SHAPE = (34, 12, 22)
BANDS = (
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("8-12", 8, 12),
    ("8-19", 8, 19),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
    ("13-23", 13, 23),
    ("2-23", 2, 23),
)


def masks():
    lead = np.arange(2, 24)[None, :]
    season = np.arange(1, 13)[:, None]
    result = {name: np.broadcast_to((lead >= lo) & (lead <= hi), (12, 22)) for name, lo, hi in BANDS}
    origin = (season - lead) % 12 + 1
    for name, lo, hi in (("JAS_8-19", 8, 19), ("JAS_13-18", 13, 18)):
        result[name] = (lead >= lo) & (lead <= hi) & (origin >= 7) & (origin <= 9)
    return result


def stats(pred, truth, axis=0):
    # Use first-value centering to preserve exactly constant samples.
    p = pred - np.expand_dims(np.take(pred, 0, axis=axis), axis)
    t = truth - np.expand_dims(np.take(truth, 0, axis=axis), axis)
    p = p - p.mean(axis=axis, keepdims=True)
    t = t - t.mean(axis=axis, keepdims=True)
    den = np.sqrt(np.mean(p * p, axis=axis) * np.mean(t * t, axis=axis))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(den > 0, np.clip(np.mean(p * t, axis=axis) / den, -1, 1), np.nan)
    error = np.sqrt(np.mean((pred - truth) ** 2, axis=axis))
    return corr, error


def aggregate(values, mask):
    v = values[mask]
    return float(v.mean()), int((~np.isfinite(v)).sum())


def bootstrap(a, b, truth, band_masks, indices, batch=32):
    collected = {name: [[], []] for name in band_masks}
    for start in range(0, len(indices), batch):
        idx = indices[start : start + batch]
        ar, ae = stats(a[idx], truth[idx], axis=1)
        br, be = stats(b[idx], truth[idx], axis=1)
        for name, mask in band_masks.items():
            for dest, vals in zip(collected[name], (ar - br, ae - be)):
                dest.extend(vals[:, mask].mean(axis=1))
    result = {}
    for name, values in collected.items():
        out = []
        for v in values:
            v = np.asarray(v)
            good = v[np.isfinite(v)]
            bounds = np.percentile(good, [2.5, 97.5]) if good.size else (np.nan, np.nan)
            out.append((bounds, int(len(v) - len(good))))
        result[name] = out
    return result


def expected_tables(arrays, n_boot=10000, seed=20261226):
    truth, ham = arrays["truth"], arrays["Ham"]
    masks_ = masks()
    hs = stats(ham, truth)
    groups, signs, sizes, leads, comparisons = [], [], [], [], []
    for k in (1, 5, 10, 20, 40):
        per = {
            m: [stats(arrays[m][i : i + k].mean(axis=0), truth) for i in range(0, 40, k)]
            for m in ("B", "C")
        }
        baseline = {
            m: [stats(arrays[m][i : i + 5].mean(axis=0), truth) for i in range(0, 40, 5)]
            for m in ("B", "C")
        }
        for band, mask in masks_.items():
            for model in ("B", "C"):
                for metric, ix in (("r", 0), ("rmse", 1)):
                    agg = [aggregate(s[ix], mask) for s in per[model]]
                    vals = np.array([v for v, _ in agg])
                    bs = np.array([aggregate(s[ix], mask)[0] for s in baseline[model]])
                    sizes.append(
                        dict(
                            model=model,
                            band=band,
                            k=k,
                            metric=metric,
                            n_groups=len(vals),
                            mean=float(vals.mean()),
                            minimum=float(vals.min()),
                            maximum=float(vals.max()),
                            delta_vs_5_mean=float(vals.mean() - bs.mean()),
                            n_undefined=int((~np.isfinite(vals)).sum()),
                            n_cell_undefined=sum(n for _, n in agg),
                        )
                    )
            if k == 5:
                for pair in ("B-Ham", "C-B"):
                    deltas = []
                    for i in range(8):
                        x = per["B" if pair == "B-Ham" else "C"][i]
                        y = hs if pair == "B-Ham" else per["B"][i]
                        dr, nr = aggregate(x[0] - y[0], mask)
                        de, ne = aggregate(x[1] - y[1], mask)
                        groups.append(
                            dict(
                                pair=pair,
                                band=band,
                                group=i + 1,
                                seed_start=42 + 5 * i,
                                seed_end=46 + 5 * i,
                                delta_r=dr,
                                delta_rmse=de,
                                n_cells=int(mask.sum()),
                                n_r_undefined=nr,
                                n_rmse_undefined=ne,
                            )
                        )
                        deltas.append((dr, de))
                    both_better = sum(r > 0 and e < 0 for r, e in deltas)
                    both_worse = sum(r < 0 and e > 0 for r, e in deltas)
                    for j, metric in enumerate(("delta_r", "delta_rmse")):
                        x = np.array([v[j] for v in deltas])
                        signs.append(
                            dict(
                                pair=pair,
                                band=band,
                                metric=metric,
                                positive=int((x > 0).sum()),
                                negative=int((x < 0).sum()),
                                zero=int((x == 0).sum()),
                                undefined=int((~np.isfinite(x)).sum()),
                                minimum=float(x.min()),
                                maximum=float(x.max()),
                                mean=float(x.mean()),
                                both_better=both_better,
                                both_worse=both_worse,
                            )
                        )
    forecasts = {m + str(k): arrays[m][:k].mean(axis=0) for m in ("B", "C") for k in (5, 40)}
    forecasts["Ham"] = ham
    cell = {name: stats(pred, truth) for name, pred in forecasts.items()}
    for name in ("B40", "C40", "Ham"):
        for lead in range(2, 24):
            mask = np.zeros((12, 22), dtype=bool)
            mask[:, lead - 2] = True
            r, nr = aggregate(cell[name][0], mask)
            e, ne = aggregate(cell[name][1], mask)
            leads.append(
                dict(model=name, lead=lead, r=r, rmse=e, n_cells=12, n_r_undefined=nr, n_rmse_undefined=ne)
            )
    starts = np.random.default_rng(seed).integers(0, 34, size=(n_boot, 12))
    indices = ((starts[:, :, None] + np.arange(3)) % 34).reshape(n_boot, 36)[:, :34]
    for a, b in (("B40", "Ham"), ("C40", "B40"), ("B40", "B5"), ("C40", "C5")):
        ar, ae = cell[a]
        br, be = cell[b]
        intervals = bootstrap(forecasts[a], forecasts[b], truth, masks_, indices)
        for band, mask in masks_.items():
            dr, nr = aggregate(ar - br, mask)
            de, ne = aggregate(ae - be, mask)
            (ri, rn), (ei, en) = intervals[band]
            wins = mask & (ar > br) & (ae < be)
            lead_wins = sum(
                bool(
                    mask[:, c].any()
                    and np.mean(ar[mask[:, c], c]) > np.mean(br[mask[:, c], c])
                    and np.mean(ae[mask[:, c], c]) < np.mean(be[mask[:, c], c])
                )
                for c in range(22)
            )
            comparisons.append(
                dict(
                    model=a,
                    reference=b,
                    band=band,
                    delta_r=dr,
                    delta_rmse=de,
                    r_lo=float(ri[0]),
                    r_hi=float(ri[1]),
                    rmse_lo=float(ei[0]),
                    rmse_hi=float(ei[1]),
                    n_boot=n_boot,
                    r_undefined_boot=rn,
                    rmse_undefined_boot=en,
                    lead_wins=lead_wins,
                    lead_total=int(mask.any(axis=0).sum()),
                    cell_wins=int(wins.sum()),
                    n_cells=int(mask.sum()),
                    n_r_undefined=nr,
                    n_rmse_undefined=ne,
                )
            )
    return dict(groups=groups, signs=signs, sizes=sizes, leads=leads, comparisons=comparisons)


def check_tables(directory, tables):
    keys = dict(
        groups=("pair", "band", "group"),
        signs=("pair", "band", "metric"),
        sizes=("model", "band", "k", "metric"),
        leads=("model", "lead"),
        comparisons=("model", "reference", "band"),
    )
    checksums = {}
    for name, expected in tables.items():
        path = directory / (name + ".csv")
        actual = base.rows_by(path, keys[name])
        wanted = {tuple(str(row[k]) for k in keys[name]): row for row in expected}
        base.need(
            len(wanted) == len(expected) and set(actual) == set(wanted), "incorrect table row keys: " + name
        )
        for key, row in wanted.items():
            got = actual[key]
            base.need(set(got) == set(row), "incorrect table columns: " + name)
            for field, value in row.items():
                if isinstance(value, float):
                    if math.isnan(value):
                        base.need(got[field] == "", "incorrect undefined value")
                    else:
                        base.close(got[field], value, "incorrect numeric table value", tol=1e-8)
                else:
                    base.need(got[field] == str(value), "incorrect table value")
        checksums[name] = base.hash_file(path)
    return checksums


def verify_manifests(root, previous):
    member = root / "members"
    freeze = base.json_file(member / "freeze.json")
    summary = base.json_file(member / "eval" / "summary.json")
    audit = base.json_file(previous / "metadata" / "audit.json")
    base.need(
        set(freeze)
        == {
            "version",
            "models",
            "seeds",
            "weights",
            "receipts",
            "replay42",
            "original",
            "previous",
            "data_digest",
            "config",
            "code_sha256",
            "legacy_code_digest",
            "runtime",
            "frozen_utc",
        },
        "invalid freeze fields",
    )
    base.need(
        set(summary)
        == {
            "seeds",
            "models",
            "weights",
            "freeze_sha256",
            "previous_audit_sha256",
            "previous_predictions_sha256",
            "godas_source_hashes",
            "godas_data_sha256",
            "predictions_sha256",
            "code_sha256",
            "probe_weights",
            "shapes",
            "replay",
            "replay_tolerance",
            "threads",
            "batch_size",
        },
        "invalid evaluation fields",
    )
    base.need(
        all(type(summary[k]) is int and summary[k] > 0 for k in ("threads", "batch_size")),
        "invalid evaluation execution size",
    )
    base.same(freeze["models"], ["B", "C"], "freeze models")
    base.same(freeze["seeds"], list(SEEDS), "freeze seeds")
    base.same(summary["models"], ["B", "C"], "evaluation models")
    base.same(summary["seeds"], list(SEEDS), "evaluation seeds")
    base.same(summary["weights"], freeze["weights"], "evaluation weights")
    base.signed(member / "freeze.json", summary["freeze_sha256"])
    base.signed(previous / "metadata" / "audit.json", summary["previous_audit_sha256"])
    base.same(audit["seeds"], list(range(42, 47)), "old audit seeds")
    base.need(
        all(
            audit["reviews"][k] is True
            for k in ("selection_passed", "final_passed", "scores_pass", "physics_pass")
        ),
        "old audit failed",
    )
    for filename, key in (("freeze.json", "freeze_sha256"), ("selection.json", "selection_sha256")):
        base.signed(previous / filename, freeze["previous"][key])
        base.same(freeze["previous"][key], audit["artifact_digests"][key], "old signature mismatch")
    base.signed(previous / "eval" / "predictions.npz", audit["artifact_digests"]["predictions_sha256"])
    base.same(
        summary["previous_predictions_sha256"],
        audit["artifact_digests"]["predictions_sha256"],
        "old predictions signature",
    )
    base.signed(member / "eval" / "predictions.npz", summary["predictions_sha256"])
    old_freeze = base.json_file(previous / "freeze.json")
    old_selection = base.json_file(previous / "selection.json")
    base.same(freeze["version"], 1, "member schema")
    expected_config = base.config((4,))
    expected_config["ft_steps"] = [72]
    base.same(freeze["config"], expected_config, "member training configuration")
    core = {k: freeze["code_sha256"][k] for k in base.CORE}
    core_digest = base.hash_lines(f"{k}:{core[k]}\n" for k in sorted(core))
    base.same(freeze["legacy_code_digest"], core_digest, "core digest mismatch")
    base.same(audit["code_fingerprints"]["core_code_digest"], core_digest, "old audit core digest")
    base.same(old_selection["digests"]["code_digest"], core_digest, "old selection core digest")
    for key in core:
        base.same(old_selection["digests"]["code"][key], core[key], "old source mismatch")
        base.same(old_freeze["code"][key], core[key], "old freeze source mismatch")
    base.same(
        old_freeze["selection"]["sha256"], freeze["previous"]["selection_sha256"], "old selection signature"
    )
    base.same(old_selection["seeds"], list(range(42, 47)), "old selection seeds")
    base.need(set(freeze["data_digest"]) == {"develop", "refit"}, "invalid data manifest")
    base.data_check(freeze["data_digest"]["develop"], base.DEV_COUNTS, ("CMIP5", "SODA"))
    base.data_check(freeze["data_digest"]["refit"], {"soda_refit": 1197}, ("SODA",))
    base.same(
        freeze["data_digest"]["develop"], old_selection["digests"]["data"], "old training data mismatch"
    )
    base.same(
        old_selection["digests"]["data"]["sha256"],
        audit["artifact_digests"]["data_digest_sha256"],
        "old training data signature",
    )
    base.same(
        freeze["data_digest"]["develop"]["archives"]["SODA"],
        freeze["data_digest"]["refit"]["archives"]["SODA"],
        "SODA data mismatch",
    )
    for key in ("weights", "receipts", "replay42", "original"):
        base.need(set(freeze[key]) == {"B", "C"}, "invalid model mapping")
    for key in ("replay", "probe_weights"):
        base.need(set(summary[key]) == {"B", "C"}, "invalid evaluation model mapping")
    for path, digest in freeze["code_sha256"].items():
        base.need(
            path
            in (
                "scripts/memory_members.py",
                "ocean/select.py",
                "ocean/__init__.py",
                "ocean/data.py",
                "ocean/models.py",
                "ocean/train.py",
            ),
            "unknown fit source",
        )
        base.signed(base.REPO / path, digest)
    base.need(len(freeze["code_sha256"]) == 6, "incomplete fit source signature")
    for model in ("B", "C"):
        base.same(old_selection["chosen"][model]["epoch"], 4, "old epoch")
        base.same(old_selection["chosen"][model]["step"], 72, "old step")
        base.need(set(freeze["original"][model]) == set(map(str, range(42, 47))), "old receipt seeds")
        for seed in range(42, 47):
            key = str(seed)
            rec = freeze["original"][model][key]
            old_rec = old_freeze["refit"][model][key]
            dev = previous / "dev" / model / key
            refit = previous / "refit" / model / key
            for directory, filename, sha in (
                (dev, "pre04.pt", rec["pre_sha256"]),
                (dev, "done.json", rec["dev_done_sha256"]),
                (refit, "done.json", rec["done_sha256"]),
                (refit, "model.pt", rec["model_sha256"]),
            ):
                base.signed(directory / filename, sha)
            for field in ("pre_sha256", "model_sha256", "dev_done_sha256", "done_sha256"):
                base.same(rec[field], old_rec[field], "old receipt mismatch")
            base.same(rec["model_sha256"], freeze["weights"][model][key], "old weight mismatch")
            base.same(
                old_rec["selection_sha256"], freeze["previous"]["selection_sha256"], "old lineage mismatch"
            )
            base.same(old_rec["epoch"], 4, "old refit epoch")
            base.same(old_rec["step"], 72, "old refit step")
            old_dev = base.json_file(dev / "done.json")
            base.same(
                old_dev["data_digest"], freeze["data_digest"]["develop"], "old development data mismatch"
            )
            base.same(
                base.json_file(refit / "done.json")["data_digest"],
                freeze["data_digest"]["refit"],
                "old refit data mismatch",
            )
            for filename, digest in (
                ("pre04.pt", rec["pre_sha256"]),
                ("done.json", rec["dev_done_sha256"]),
                ("dev.npz", old_dev["sha256"]),
            ):
                base.same(
                    old_selection["digests"]["dev"][f"dev/{model}/{seed}/{filename}"],
                    digest,
                    "old development signature",
                )
        base.need(set(freeze["weights"][model]) == set(map(str, SEEDS)), "invalid seeds")
        base.need(
            set(freeze["receipts"][model]) == set(map(str, (42,) + tuple(range(47, 82)))),
            "invalid receipt seeds",
        )
        for seed in SEEDS:
            path = (
                previous / "refit" / model / str(seed) if seed <= 46 else member / "fit" / model / str(seed)
            )
            base.signed(path / "model.pt", freeze["weights"][model][str(seed)])
        for seed in (42,) + tuple(range(47, 82)):
            path = member / "fit" / model / str(seed)
            receipt = freeze["receipts"][model][str(seed)]
            for filename, key in (
                ("model.pt", "model_sha256"),
                ("pre04.pt", "pre_sha256"),
                ("done.json", "done_sha256"),
            ):
                base.signed(path / filename, receipt[key])
            done = base.json_file(path / "done.json")
            for key, value in (
                ("model", model),
                ("seed", seed),
                ("epoch", 4),
                ("step", 72),
                ("model_sha256", receipt["model_sha256"]),
                ("pre_sha256", receipt["pre_sha256"]),
                ("previous", freeze["previous"]),
                ("config", freeze["config"]),
                ("data_digest", freeze["data_digest"]),
                ("code_sha256", freeze["code_sha256"]),
                ("legacy_code_digest", freeze["legacy_code_digest"]),
                ("runtime", freeze["runtime"]),
            ):
                base.same(done[key], value, "fit receipt mismatch: " + key)
            if seed != 42:
                base.same(
                    receipt["model_sha256"], freeze["weights"][model][str(seed)], "weight receipt mismatch"
                )
        base.same(freeze["replay42"][model], freeze["receipts"][model]["42"], "probe receipt mismatch")
        base.same(
            summary["probe_weights"][model],
            freeze["replay42"][model]["model_sha256"],
            "probe signature mismatch",
        )
    for path, sha in summary["code_sha256"].items():
        base.need(
            path
            in (
                "scripts/score_memory_members.py",
                "scripts/memory_members.py",
                "ocean_memory/evaluate.py",
                "ocean_memory/select.py",
                "ocean_memory/controls.py",
                "ocean/train.py",
                "ocean/data.py",
                "ocean/models.py",
            ),
            "unknown source path",
        )
        base.signed(base.REPO / path, sha)
    base.need(len(summary["code_sha256"]) == 8, "incomplete source signature")
    return freeze, summary


def bitwise_equal(left, right):
    import torch

    a = torch.load(left, map_location="cpu", weights_only=True)
    b = torch.load(right, map_location="cpu", weights_only=True)
    base.need(isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b), "probe state keys")
    for key in a:
        x, y = a[key], b[key]
        base.need(
            torch.is_tensor(x)
            and torch.is_tensor(y)
            and x.shape == y.shape
            and x.dtype == y.dtype
            and torch.equal(
                x.contiguous().reshape(-1).view(torch.uint8), y.contiguous().reshape(-1).view(torch.uint8)
            ),
            "probe tensor mismatch",
        )


def run(root, previous, data, threads, batch_size):
    import torch
    from ocean import data as ocean_data

    base.need(threads > 0 and batch_size > 0 and root.resolve() != previous.resolve(), "invalid input")
    torch.set_num_threads(threads)
    freeze, summary = verify_manifests(root, previous)
    shape = {"B": (40,) + SHAPE, "C": (40,) + SHAPE, "Ham": SHAPE, "truth": SHAPE}
    current = base.arrays(root / "members" / "eval" / "predictions.npz", shape)
    audit = base.json_file(previous / "metadata" / "audit.json")
    names = audit["models"]
    base.need(
        isinstance(names, list) and len(names) == len(set(names)) and {"B", "C"} <= set(names), "old models"
    )
    old_shape = {name: (5,) + SHAPE for name in names}
    old_shape.update({"Ham": SHAPE, "truth": SHAPE})
    old = base.arrays(previous / "eval" / "predictions.npz", old_shape)
    for name in ("Ham", "truth"):
        base.need(np.array_equal(current[name], old[name]), "historical truth or Ham mismatch")
    for name in ("B", "C"):
        base.need(np.array_equal(current[name][:5], old[name]), "historical first five mismatch")
    base.same(summary["shapes"], {k: list(v) for k, v in shape.items()}, "evaluation shapes")
    base.same(summary["replay_tolerance"], 1e-4, "replay tolerance")
    base.same(
        summary["godas_source_hashes"], base.verify_raw_sources(data, base.REPO), "source digest mismatch"
    )
    archive = ocean_data.load_archive(data, "GODAS")
    base.same(summary["godas_data_sha256"], base.raw_data_hash(archive), "archive digest mismatch")
    truth = np.repeat(archive.labels[0, 2:36, :, None], 22, axis=2)
    base.need(np.array_equal(truth, old["truth"]), "raw label mismatch")
    origins, slots = base.calendar_indices()
    maxerr = 0.0
    for name in ("B", "C"):
        probe = root / "members" / "fit" / name / "42"
        bitwise_equal(probe / "pre04.pt", previous / "dev" / name / "42" / "pre04.pt")
        bitwise_equal(probe / "model.pt", previous / "refit" / name / "42" / "model.pt")
        errors = []
        for i, seed in enumerate(SEEDS):
            path = (
                previous / "refit" / name / str(seed) / "model.pt"
                if seed <= 46
                else root / "members" / "fit" / name / str(seed) / "model.pt"
            )
            pred = base.raw_forecast(
                base.load_model(path, name, "full"), archive, origins, slots, batch_size
            )
            err = float(np.max(np.abs(pred.astype("float64") - current[name][i].astype("float64"))))
            base.need(np.isfinite(err) and err <= 1e-4, "forecast mismatch")
            errors.append(err)
        probe_pred = base.raw_forecast(
            base.load_model(probe / "model.pt", name, "full"), archive, origins, slots, batch_size
        )
        probe_error = float(np.max(np.abs(probe_pred.astype("float64") - old[name][0].astype("float64"))))
        base.need(probe_error <= 1e-4, "probe forecast mismatch")
        for value in summary["replay"][name].values():
            base.need(
                type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1e-4,
                "invalid replay receipt",
            )
        base.need(set(summary["replay"][name]) == {"old_max_abs", "probe_max_abs"}, "replay receipt keys")
        base.close(
            summary["replay"][name]["old_max_abs"], max(errors[:5]), "historical replay receipt", tol=1e-4
        )
        base.close(summary["replay"][name]["probe_max_abs"], probe_error, "probe replay receipt", tol=1e-4)
        maxerr = max(maxerr, max(errors), probe_error)
    values = {k: v.astype("float64") for k, v in current.items()}
    checksums = check_tables(root / "member_scores", expected_tables(values))
    return {
        "models": 2,
        "members": 80,
        "probe_models": 2,
        "tables": len(checksums),
        "bootstrap_draws_per_comparison": 10000,
        "max_abs_error": maxerr,
        "checksums": checksums,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "data"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    try:
        result = run(args.root, args.previous, args.data, args.threads, args.batch_size)
    except Exception as exc:
        message = str(exc)
        safe = message if re.fullmatch(r"[A-Za-z0-9_ :.-]{1,120}", message) else "validation failed"
        print(json.dumps({"ok": False, "error_type": type(exc).__name__, "error": safe}, sort_keys=True))
        raise SystemExit(1)
    result["ok"] = True
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
