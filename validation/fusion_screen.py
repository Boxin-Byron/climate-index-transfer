"""Audit completed Fusion CMIP5 source batches without computing or publishing skill."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import netcdf_file

from ocean.data import load_archive
from ocean.train import archive_digest, configure_cpu
from ocean_cell.contract import checked_bytes, digest, read_seal, runtime, seal, valid_hash
from ocean_fusion.model import build
from validation.fusion_pilot import (AuditError, FILES, calibration_factors, need, nonnegative,
                                     paired_state, same_layout, state_signature)


REPO = Path(__file__).resolve().parents[1]
LEADS = (4, 10, 16, 22)
SEASONS = (12, *range(1, 12))
SEEDS = tuple(range(42, 47))
EPOCHS = (1, 2, 4, 8, 12, 16, 24, 32)
MEMBERS = tuple(i for i in range(21) if i not in (6, 13, 20))
FOLDS = {"fit": (2, 111), "late": (116, 141)}
TOL = 2e-5  # absolute Celsius for checkpoint replay; absolute for orthogonality
SCALE_TOL = 1e-6
FILES = (*FILES, "scripts/cell_batch.py", "ocean_fusion/source.py", "ocean_fusion/selection.py")
ARTIFACTS = {"initial.pt", "trajectory.npz", *(f"state-{e:02d}.pt" for e in EPOCHS)}


def arms(lead):
    return ("U", "T", "CNN", "local", "static") + (("cut",) if lead >= 16 else ())


def protocol(root, ph):
    doc, sha = read_seal(root, "protocol")
    code = {name: digest(REPO / name) for name in FILES}
    expected = dict(code=code, version=1, epochs=list(EPOCHS), runtime=runtime(),
                    groups={str(k): list(arms(k)) for k in LEADS}, seeds=list(SEEDS),
                    seasons=list(SEASONS), threads=1,
                    gaps=dict.fromkeys(("source", "inner_fit", "outer_fit"), 34))
    need(sha == ph and all(doc.get(k) == v for k, v in expected.items()),
         "Source protocol or training implementation differs")
    need(set(doc) == set(expected) | {"audit", "archives"} and valid_hash(doc["audit"])
         and set(doc["archives"]) == {"CMIP5"}, "Invalid source protocol scope")
    return doc


def row_months(lead, season):
    """Zero-based month coordinates in the original 36-month January-start row."""
    target = 24 + season - 1
    first = target - (lead - 1) - 2
    need(0 <= first and first + 2 < target and target - (first + 2) == lead - 1,
         "Invalid issue calendar")
    return np.arange(first, first + 3), target


def read_fold(inputs, labels, archive, lead, season, bounds, members=MEMBERS, stride=141, compute_scale=True):
    """Direct original 36-month rows, checked against the sealed monthly archive."""
    months, _ = row_months(lead, season)
    first, stop = bounds
    frames, masks, truths, energies = [], [], [], []
    for member in members:
        offset = member * stride
        head = [np.asarray(v[offset, :12]) for v in inputs]
        wet = np.stack([np.any(v != 0, axis=0) for v in head])
        x = np.stack([np.asarray(v[offset + first:offset + stop, months[0]:months[-1] + 1],
                                 dtype=np.float32) for v in inputs], axis=2)
        y = np.asarray(labels[offset + first:offset + stop, season - 1], dtype=np.float32).reshape(-1)
        timeline = np.arange(first, stop)[:, None] * 12 + months
        need(x.shape == (stop - first, 3, 2, 24, 72) and y.shape == (stop - first,),
             "Invalid independent fold dimensions")
        need(np.isfinite(x).all() and np.isfinite(y).all() and wet.any((1, 2)).all()
             and all(np.isfinite(v).all() for v in head) and not np.any(x[:, :, ~wet]),
             "Nonfinite or unexpected dry-cell source values")
        need(np.array_equal(x, archive.fields[member, timeline]) and
             np.array_equal(y, archive.labels[member, first:stop, season - 1]) and
             np.array_equal(wet, archive.wet[member]), "Original rows disagree with sealed calendar archive")
        frames.append(x)
        masks.append(np.broadcast_to(wet, (len(x), *wet.shape)))
        truths.append(y)
        if compute_scale:
            energy = np.square(x.astype(np.float64)).sum(axis=(0, 1, 3, 4))
            energies.append(energy / (3 * len(x) * wet.sum((1, 2))))
    scale = np.sqrt(np.mean(energies, axis=0)).astype(np.float32) if compute_scale else None
    return (torch.from_numpy(np.concatenate(frames)), torch.from_numpy(np.concatenate(masks)),
            np.stack(truths), scale)


def trajectory(folder, ph, identity):
    doc, sha = read_seal(folder, "done")
    need(doc["id"] == identity and doc["protocol"] == ph and doc["epochs"] == list(EPOCHS)
         and doc["updates"] == 32 * 92, "Wrong receipt identity or source budget")
    need(set(doc["artifacts"]) == ARTIFACTS and
         {p.name for p in folder.iterdir()} == ARTIFACTS | {"done.json", "done.sha256"},
         "Missing or unexpected source artifacts")
    history = doc["history"]
    need([row["epoch"] for row in history] == list(EPOCHS), "Incomplete epoch history")
    times = [row["wall_seconds"] for row in history]
    need(all(nonnegative(v) for v in [*times, doc["elapsed"], doc["peak_mib"]]) and
         0 < times[0] < doc["elapsed"] and all(a < b for a, b in zip(times, times[1:])) and
         times[-1] <= doc["elapsed"] and doc["peak_mib"] > 0, "Invalid source resource history")
    need(all(nonnegative(row[k]) for row in history for k in ("fit_mse", "late_mse")),
         "Nonfinite or negative recorded objective")
    shapes = {"fit": (8, 18, 109), "late": (8, 18, 25), "fit_truth": (18, 109),
              "truth": (18, 25), "optimization_loss": (32,), "probe": (2, 4)}
    with np.load(io.BytesIO(checked_bytes(folder / "trajectory.npz", doc["artifacts"]["trajectory.npz"])),
                 allow_pickle=False) as z:
        need(len(z.files) == len(shapes) and set(z.files) == set(shapes), "Incomplete trajectory arrays")
        arrays = {k: z[k] for k in shapes}
    for name, shape in shapes.items():
        value = arrays[name]
        need(value.dtype.kind == "f" and value.shape == shape and np.isfinite(value).all(),
             "Invalid source trajectory array")
    need(np.all(arrays["optimization_loss"] >= 0), "Negative optimizer objective")
    # Recompute recorded objective values only to verify receipt/array correspondence.
    for fold, label in (("fit", "fit_truth"), ("late", "truth")):
        for i, row in enumerate(history):
            prediction = arrays[fold][i].reshape(-1).astype(np.float64)
            value = float(np.mean((prediction - arrays[label].reshape(-1)) ** 2))
            need(value == row[fold + "_mse"], "Recorded objective disagrees with trajectory")
    return doc, sha, arrays


def init_seed(lead, season, seed):
    payload = f"{seed}::fusion-v1::{lead}::{season}::init".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


@torch.no_grad()
def expected_initial(kind, lead, season, seed, calibration):
    """Recreate the deterministic initialization and stored calibration multipliers."""
    model = build("U" if kind in ("T", "cut") else kind, init_seed(lead, season, seed))
    need(calibration["n_samples"] == 1962 and set(calibration) ==
         ({"n_samples", "joint"} if kind == "CNN" else {"n_samples", "joint", "lift", "spectrum"}),
         "Incorrect calibration scope")
    if kind == "CNN":
        joint = calibration["joint"]
        rms = joint["rms"]
        need(nonnegative(rms) and joint["zero"] is (rms == 0) and
             joint["factor"] == (min(2, max(.5, .5 / rms)) if rms else 1),
             "Incorrect CNN calibration multiplier")
        model.first.weight.mul_(joint["factor"])
    else:
        factors = calibration_factors(calibration)
        model.lift.weight.mul_(calibration["lift"]["factor"])
        weight = model.local2.weight if kind == "local" else model.spectral
        weight.mul_(torch.as_tensor(factors, dtype=weight.dtype).reshape(16, *([1] * (weight.ndim - 1))))
        model.joint.weight.mul_(calibration["joint"]["factor"])
    return model.state_dict()


def sample_probe(lead, season, seed, index):
    """One complete original 16-row evaluation batch per checkpoint; no score-based choices."""
    fold = "fit" if index % 2 == 0 else "late"
    count = 18 * (FOLDS[fold][1] - FOLDS[fold][0])
    parts = (count + 15) // 16
    full_batches = count - 15 * parts  # tensor_split distributes its larger batches first
    batch = (31 * (seed - 42) + 7 * LEADS.index(lead) + season + 13 * (index // 2)) % full_batches
    return fold, slice(batch * 16, (batch + 1) * 16)


def read_state(folder, name, doc, layout):
    raw = checked_bytes(folder / name, doc["artifacts"][name])
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    need(isinstance(state, dict) and same_layout(layout, state), "Unexpected checkpoint layout")
    signature = state_signature(state)
    return state, signature


@torch.no_grad()
def audit_arm(folder, ph, lead, season, seed, kind, scaled, scale):
    identity = f"L{lead:02d}/S{season:02d}/{seed}/{kind}"
    doc, sha, arrays = trajectory(folder, ph, identity)
    logged_scale = np.asarray(doc["scale"])
    need(logged_scale.shape == (2,) and np.isfinite(logged_scale).all() and (logged_scale > 0).all()
         and np.allclose(logged_scale, scale, rtol=SCALE_TOL, atol=1e-7), "Independent source RMS mismatch")
    need(np.array_equal(arrays["fit_truth"], scaled["fit"][2]) and
         np.array_equal(arrays["truth"], scaled["late"][2]), "Incorrect source labels or member order")
    model = build(kind, 0).eval()
    layout = model.state_dict()
    initial, signature = read_state(folder, "initial.pt", doc, layout)
    expected = expected_initial(kind, lead, season, seed, doc["calibration"])
    need(signature == doc["initialization"], "Wrong source initial tensor signature")
    # QR/LAPACK can round differently across CPU types even within the same runtime.
    initial_error = paired_state(initial, expected)["max_abs_tensor_difference"]
    if kind != "CNN":
        basis = initial["basis"]
        need(float((basis @ basis.mT - torch.eye(32)).abs().max()) <= TOL,
             "Invalid initial basis orthogonality")
    signatures = {signature}
    errors = []
    for i, epoch in enumerate(EPOCHS):
        state, signature = read_state(folder, f"state-{epoch:02d}.pt", doc, layout)
        need(signature not in signatures, "Repeated or untrained checkpoint state")
        signatures.add(signature)
        model.load_state_dict(state, strict=True)
        if kind != "CNN":
            logged = doc["history"][i]["orthogonality"]
            error = float((model.basis @ model.basis.mT - torch.eye(32)).abs().max())
            need(nonnegative(logged) and logged <= TOL and error <= TOL and abs(error - logged) <= TOL,
                 "Invalid checkpoint basis orthogonality")
        fold, indices = sample_probe(lead, season, seed, i)
        x, wet, _ = scaled[fold]
        actual = model(x[indices], wet[indices]).numpy()
        before = arrays[fold][i].reshape(-1)[indices]
        need(actual.shape == before.shape == (16,) and np.isfinite(actual).all(), "Nonfinite checkpoint replay")
        error = float(np.max(np.abs(actual - before)))
        need(error <= TOL, "Checkpoint forecast replay mismatch")
        errors.append(error)
    return doc, sha, max(errors), float(np.max(np.abs(logged_scale - scale))), initial_error


def run(root, data, ph, seasons, out):
    root, data, out = map(Path, (root, data, out))
    resolved = out.resolve()
    need(all(resolved != p.resolve() and resolved not in p.resolve().parents and
             p.resolve() not in resolved.parents for p in (root, data)), "Audit output must be separate")
    need(valid_hash(ph), "Invalid protocol digest")
    need(len(seasons) == len(set(seasons)) > 0 and set(seasons).issubset(SEASONS), "Invalid season batch")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    summary = dict(version=1, scope="CMIP5 source technical batch only", seasons=list(seasons),
                   selection_eligible=False, protocol=ph, audit_runtime=runtime(),
                   audit_code_sha256=digest(Path(__file__)), replay_abs_tolerance=TOL,
                   expected_trajectories=110 * len(seasons), trajectories=0, groups=0,
                   archive_verified=False, updates=0, checkpoint_replays=0, replayed_points=0,
                   paired_groups=0, arm_wall_seconds_sum=0., arm_wall_seconds_max=0., peak_training_mib_max=0.,
                   replay_max_abs=0., scale_max_abs=0., initial_reconstruction_max_abs=0.)
    check = "protocol"
    receipt_hash = hashlib.sha256()
    try:
        configure_cpu(1)
        torch.use_deterministic_algorithms(True)
        doc = protocol(root, ph)
        check = "CMIP5 archive digest"
        archive = load_archive(data, "CMIP5")
        need(archive_digest(archive) == doc["archives"]["CMIP5"], "CMIP5 archive differs from protocol")
        summary["archive_verified"] = True
        summary["model_sha256"] = doc["code"]["ocean_fusion/model.py"]
        with netcdf_file(str(data / "CMIP5.input.36mon.1861_2001.nc"), "r", mmap=True) as nc, \
                netcdf_file(str(data / "CMIP5.label.12mon.1863_2003.nc"), "r", mmap=True) as lc:
            for season, lead in itertools.product(seasons, LEADS):
                check = "independent raw rows, calendar and scales"
                scaled, scale = {}, None
                for fold, bounds in FOLDS.items():
                    x, wet, y, rms = read_fold((nc.variables["sst1"], nc.variables["t300"]),
                                               lc.variables["pr"], archive, lead, season, bounds,
                                               compute_scale=fold == "fit")
                    if fold == "fit":
                        scale = rms
                        need(np.isfinite(scale).all() and (scale > 0).all(), "Invalid fitting RMS")
                    x.div_(torch.from_numpy(scale)[None, None, :, None, None])
                    scaled[fold] = x, wet, y
                months, target = row_months(lead, season)
                need(12 * 110 + target + 2 < 12 * 116 + months[0], "Source folds overlap")
                common_scale = None
                for seed in SEEDS:
                    paired = None
                    summary["failed_cell"] = dict(lead=lead, season=season, seed=seed)
                    check = "completed source group directories"
                    group = root
                    for component in ("source", f"L{lead:02d}", f"S{season:02d}", str(seed)):
                        group = group / component
                        need(group.is_dir() and not group.is_symlink(), "Missing or linked source directory")
                    need({p.name for p in group.iterdir() if not p.name.startswith(".")} == set(arms(lead)),
                         "Missing or unexpected published source arm")
                    for kind in arms(lead):
                        summary["failed_cell"] = dict(lead=lead, season=season, seed=seed, kind=kind)
                        folder = group / kind
                        check = "source receipt, initial state and checkpoint replay"
                        need(folder.is_dir() and not folder.is_symlink(), "Missing or linked source directory")
                        arm, sha, replay_err, scale_err, initial_err = audit_arm(
                            folder, ph, lead, season, seed, kind, scaled, scale)
                        check = "paired source inputs and initial states"
                        if common_scale is None:
                            common_scale = arm["scale"]
                        need(arm["scale"] == common_scale, "Source scales differ across paired methods or seeds")
                        if kind in ("U", "T", "cut"):
                            pair = (arm["initialization"], arm["calibration"])
                            if paired is None:
                                paired = pair
                            need(paired == pair, "Different paired U/T/cut initialization or calibration")
                        receipt_hash.update(sha.encode("ascii"))
                        summary["trajectories"] += 1
                        summary["updates"] += arm["updates"]
                        summary["checkpoint_replays"] += len(EPOCHS)
                        summary["replayed_points"] += 16 * len(EPOCHS)
                        summary["arm_wall_seconds_sum"] += arm["elapsed"]
                        for k, value in (("arm_wall_seconds_max", arm["elapsed"]), ("peak_training_mib_max", arm["peak_mib"]),
                                         ("replay_max_abs", replay_err), ("scale_max_abs", scale_err),
                                         ("initial_reconstruction_max_abs", initial_err)):
                            summary[k] = max(summary[k], value)
                    summary["groups"] += 1
                    summary["paired_groups"] += 1
                del scaled, x, wet, y
                summary.pop("failed_cell", None)
        check = "source batch completeness and unchanged protocol"
        need(summary["trajectories"] == summary["expected_trajectories"] and summary["groups"] == 20 * len(seasons)
             and protocol(root, ph) == doc, "Incomplete source batch or changed run")
        summary.update(status="passed", source_receipt_batch_sha256=receipt_hash.hexdigest(),
                       fit_members=18, fit_rows_per_member=109, late_rows_per_member=25,
                       receipt_objectives_checked=True,
                       updates_scope="recorded in sealed source receipts; optimizer steps not replayed",
                       calibration_scope="stored factor arithmetic and initial tensor reconstruction",
                       sampling="one original 16-row eval batch per checkpoint, alternating fit and late")
    except Exception as exc:
        summary.update(status="failed", failed_check=check,
                       failure=str(exc) if isinstance(exc, AuditError) else type(exc).__name__)
        summary["audit_wall_seconds"] = time.perf_counter() - start
        seal(out, "audit", summary)
        raise
    summary["audit_wall_seconds"] = time.perf_counter() - start
    seal(out, "audit", summary)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--protocol", required=True)
    cli.add_argument("--seasons", required=True, nargs="+", type=int, choices=SEASONS)
    args = cli.parse_args()
    try:
        report = run(args.root, args.data, args.protocol, args.seasons, args.out)
    except Exception:
        cli.exit(1, "Fusion source audit failed; inspect the sealed audit summary if available.\n")
    print("Fusion source audit:", report["status"], report["trajectories"], "trajectories", flush=True)


if __name__ == "__main__":
    main()
