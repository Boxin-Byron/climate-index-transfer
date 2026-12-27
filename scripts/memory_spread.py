"""Read-only ensemble spread decomposition of frozen Niño3.4 forecasts."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from validation import replay_memory as audit
from validation import replay_memory_members as member_audit

MODELS = ("B", "C", "D0", "D1", "D2", "D3")
SIZES = (1, 5, 10, 20, 40)


def masks():
    lead = np.arange(2, 24)[None, :]
    season = np.arange(1, 13)[:, None]
    for name, lo, hi in (("2-23", 2, 23), ("8-19", 8, 19), ("13-23", 13, 23)):
        yield name, np.broadcast_to((lead >= lo) & (lead <= hi), (12, 22))
    origin = (season - lead) % 12 + 1
    yield "JAS_8-19", (lead >= 8) & (lead <= 19) & (origin >= 7) & (origin <= 9)


def decompose(pred, truth, mask):
    """Average over years first, then grid cells and members, all equally weighted."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    mask = np.asarray(mask)
    if (
        pred.ndim != 4
        or truth.ndim != 3
        or pred.shape[1:] != truth.shape
        or pred.shape[0] < 1
        or truth.shape[0] < 2
        or mask.shape != truth.shape[1:]
        or mask.dtype != np.bool_
        or not mask.any()
        or not np.isfinite(pred).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError("invalid forecasts, truth or mask")
    ensemble = pred.mean(axis=0)
    err = pred - truth[None]
    ens_err = ensemble - truth
    member_cell_mse = np.mean(err * err, axis=1)
    ensemble_cell_mse = np.mean(ens_err * ens_err, axis=0)
    spread_cell = np.mean((pred - ensemble[None]) ** 2, axis=(0, 1))
    pc = ensemble - ensemble[:1]
    tc = truth - truth[:1]
    pc = pc - pc.mean(axis=0)
    tc = tc - tc.mean(axis=0)
    psd = np.sqrt(np.mean(pc * pc, axis=0))
    tsd = np.sqrt(np.mean(tc * tc, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(tsd > 0, psd / tsd, np.nan)
        r = np.where((psd > 0) & (tsd > 0), np.mean(pc * tc, axis=0) / (psd * tsd), np.nan)
    r = np.clip(r, -1, 1)
    mmse = float(member_cell_mse[:, mask].mean())
    emse = float(ensemble_cell_mse[mask].mean())
    spread = float(spread_cell[mask].mean())
    n = pred.shape[0]
    result = dict(
        n_members=n,
        n_cells=int(mask.sum()),
        mean_member_mse=mmse,
        ensemble_mse=emse,
        spread_mse=spread,
        mean_member_rmse=float(np.sqrt(member_cell_mse[:, mask]).mean()),
        ensemble_rmse=float(np.sqrt(ensemble_cell_mse[mask]).mean()),
        mean_bias=float(ens_err[:, mask].mean()),
        pred_sd=float(psd[mask].mean()),
        obs_sd=float(tsd[mask].mean()),
        sd_ratio=float(ratio[mask].mean()),
        r=float(r[mask].mean()),
        n_sd_ratio_undefined=int((~np.isfinite(ratio[mask])).sum()),
        n_r_undefined=int((~np.isfinite(r[mask])).sum()),
    )
    for k in SIZES:
        result["expected_mse_k%d" % k] = (
            emse + (n - k) / (k * (n - 1)) * spread
            if n > 1 and k <= n
            else (emse if n == k == 1 else float("nan"))
        )
    return result


def signed_arrays(path, sha, shapes):
    """Check and decode the same archive bytes after receipt verification."""
    audit.regular(path)
    payload = path.read_bytes()
    audit.need(hashlib.sha256(payload).hexdigest() == sha, "archive digest mismatch")
    result = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        audit.need(
            len(data.files) == len(shapes) and set(data.files) == set(shapes), "invalid archive keys"
        )
        for key, shape in shapes.items():
            value = data[key]
            audit.need(
                value.shape == shape and value.dtype.kind == "f" and np.isfinite(value).all(),
                "invalid archive array",
            )
            result[key] = value
    return result


def development(root, previous):
    selection, _ = audit.selection_audit(root, previous)
    shared_truth = None
    for model in MODELS:
        epochs, modes = audit.schedule(model)
        jobs = []
        truth = None
        for seed in audit.SEEDS:
            path = root / "dev" / model / str(seed) / "dev.npz"
            shape = (len(epochs), len(modes), len(audit.STEPS))
            sha = selection["files"]["dev/%s/%s/dev.npz" % (model, seed)]
            data = signed_arrays(
                path,
                sha,
                dict(pred=shape + audit.DEV_SHAPE, truth=audit.DEV_SHAPE, fit_rmse=shape, val_rmse=shape),
            )
            if truth is None:
                truth = data["truth"]
            if shared_truth is None:
                shared_truth = data["truth"]
            audit.need(
                np.array_equal(truth, data["truth"]) and np.array_equal(shared_truth, data["truth"]),
                "development truth mismatch",
            )
            jobs.append(data["pred"])
        values = np.stack(jobs)
        for mi, mode in enumerate(modes):
            for si, step in enumerate(audit.STEPS):
                yield model, 4, mode, step, values[:, epochs.index(4), mi, si], truth


def members(root, previous):
    _, summary = member_audit.verify_manifests(root, previous)
    shape = {
        "B": (40,) + audit.FINAL_SHAPE,
        "C": (40,) + audit.FINAL_SHAPE,
        "Ham": audit.FINAL_SHAPE,
        "truth": audit.FINAL_SHAPE,
    }
    current = signed_arrays(
        root / "members" / "eval" / "predictions.npz", summary["predictions_sha256"], shape
    )
    old_audit = audit.json_file(previous / "metadata" / "audit.json")
    names = old_audit["models"]
    audit.need(
        isinstance(names, list) and len(names) == len(set(names)) and {"B", "C"} <= set(names),
        "invalid historical models",
    )
    old_shape = {name: (5,) + audit.FINAL_SHAPE for name in names}
    old_shape.update({"Ham": audit.FINAL_SHAPE, "truth": audit.FINAL_SHAPE})
    old = signed_arrays(
        previous / "eval" / "predictions.npz",
        old_audit["artifact_digests"]["predictions_sha256"],
        old_shape,
    )
    audit.same(summary["shapes"], {k: list(v) for k, v in shape.items()}, "evaluation shapes")
    for name in ("truth", "Ham"):
        audit.need(np.array_equal(current[name], old[name]), "historical archive mismatch")
    for model in ("B", "C"):
        audit.need(np.array_equal(current[model][:5], old[model]), "historical first five mismatch")
        for n in (40, 5):
            yield model, 4, "full", 72, current[model][:n], current["truth"]


def run(root, previous, stage, out):
    root_path, old_path = root.resolve(), previous.resolve()
    if stage not in ("development", "members"):
        raise ValueError("invalid stage")
    if root_path == old_path or old_path in root_path.parents:
        raise ValueError("run directories overlap")
    expected = root / ("development_spread.csv" if stage == "development" else "member_spread.csv")
    if out.name != expected.name or out.parent.resolve() != root_path or out.is_symlink() or out.exists():
        raise ValueError("invalid or existing output")
    source = development(root, previous) if stage == "development" else members(root, previous)
    rows = []
    for model, epoch, mode, step, pred, truth in source:
        for band, mask in masks():
            row = dict(model=model, epoch=epoch, mode=mode, step=step, band=band)
            row.update(decompose(pred, truth, mask))
            rows.append(row)
    with out.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: ("" if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("development", "members"))
    args = parser.parse_args()
    run(args.root, args.previous, args.stage, args.out)


if __name__ == "__main__":
    main()
