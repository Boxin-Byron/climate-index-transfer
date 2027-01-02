"""CMIP5 screening. One Slurm supervisor packs full, paired cell groups."""

from __future__ import annotations

import argparse
import io
import itertools
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ocean import data as ocean
from ocean import train
from ocean_cell import contract as c
from ocean_cell.training import _prepare_cell, load_verified_archive, predict
from scripts.cell_batch import THREAD_VARS, resources

from . import pilot
from .model import KINDS, build
from .optimization import calibrate, make_optimizer, train_epoch
from .selection import BANDS, EPOCHS, select_source
from .windows import Cell, check_windows, examples, normalized, source_rms

LEADS = tuple(itertools.chain.from_iterable(BANDS.values()))
SEASONS = (12, *range(1, 12))
SEEDS = tuple(range(42, 47))
LOG_STEPS = (23, 46)
SAMPLES = 4
SOURCE_FILES = ("scripts/cell_batch.py", "ocean_fusion/source.py", "ocean_fusion/selection.py")


def arms(lead):
    c.require(lead in LEADS, "Not a screening lead")
    return KINDS if lead in BANDS["long"] else tuple(k for k in KINDS if k != "cut")


def groups(seasons=SEASONS):
    c.require(len(seasons) > 0 and len(seasons) == len(set(seasons))
              and set(seasons).issubset(SEASONS), "Invalid season list")
    # Rotate the lead order so a worker partition does not own a single lead.
    return [Cell(LEADS[(i + seed + season) % len(LEADS)], season, seed)
            for season, seed, i in itertools.product(seasons, SEEDS, range(len(LEADS)))]


def key(cell, kind):
    c.require(kind in arms(cell.lead), "Architecture outside screening scope")
    return f"L{cell.lead:02d}/S{cell.season:02d}/{cell.seed}/{kind}"


def definition():
    code = pilot.sources()
    code.update({k: c.digest(c.REPO / k) for k in SOURCE_FILES})
    return dict(code=code, runtime=c.runtime(), version=1, epochs=list(EPOCHS),
                groups={str(k): list(arms(k)) for k in LEADS}, seeds=list(SEEDS),
                seasons=list(SEASONS), gaps=check_windows(), threads=1)


def load_protocol(root, expected):
    protocol, sha = c.read_seal(root, "protocol")
    c.require(sha == expected, "Wrong run protocol")
    for field, value in definition().items():
        c.require(protocol[field] == value, f"Changed protocol: {field}")
    return protocol


def read_arrays(path, sha):
    with np.load(io.BytesIO(c.checked_bytes(path, sha)), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    shapes = {"late": (8, 18, 25), "truth": (18, 25), "fit": (8, 18, 109),
              "fit_truth": (18, 109), "optimization_loss": (32,), "probe": (2, SAMPLES)}
    c.require(set(arrays) == set(shapes), "Incomplete trajectory")
    for name, shape in shapes.items():
        a = arrays[name]
        c.require(a.dtype.kind == "f" and a.shape == shape and np.isfinite(a).all(),
                  f"Invalid {name} array")
    return arrays


def receipt(target, ph, cell, kind):
    record, h = c.read_seal(target, "done")
    c.require(record["id"] == key(cell, kind) and record["protocol"] == ph
              and record["epochs"] == list(EPOCHS) and record["updates"] == 32 * 92,
              "Mismatched trajectory receipt")
    expected = {"initial.pt", "trajectory.npz"} | {f"state-{e:02d}.pt" for e in EPOCHS}
    c.require(set(record["artifacts"]) == expected, "Missing state")
    for filename, sha in record["artifacts"].items():
        c.require(sha == c.digest(target / filename), f"Changed checkpoint {filename}")
    initial = build(kind, 0)
    initial.load_state_dict(torch.load(target / "initial.pt", map_location="cpu", weights_only=True))
    c.require(pilot.signature(initial) == record["initialization"], "Initial tensor mismatch")
    arrays = read_arrays(target / "trajectory.npz", record["artifacts"]["trajectory.npz"])
    return record, h, arrays


def fit_arm(work, kind, cell, fit, late, scale, initial, calibration, ph):
    start = time.perf_counter()
    net = build(kind, cell.rng("init"))
    net.load_state_dict(initial, strict=True)
    init_hash = pilot.signature(net)
    train._atomic_save_torch(work / "initial.pt", net.state_dict())
    opt = make_optimizer(net, True)
    loss, fitted, validation, probe, logs = [], [], [], {}, []

    @torch.no_grad()
    def inspect(step, current):
        current.eval()
        probe[step] = current(fit.x[:SAMPLES], fit.wet[:SAMPLES]).detach().numpy()

    for epoch in range(1, EPOCHS[-1] + 1):
        result = train_epoch(net, opt, fit.x, fit.wet, fit.y, fit.member, True,
                             cell.rng("source", epoch), callback=inspect if epoch == 1 else None)
        c.require(result["steps"] == 92, "Incomplete source epoch")
        loss.append(result["loss"])
        if epoch not in EPOCHS:
            continue
        filename = work / f"state-{epoch:02d}.pt"
        restored = pilot.checkpoint(net, filename)
        # No inference_mode: T uses forward-mode AD even during evaluation.
        fit_output, fit_mse = predict(net, fit, 16)
        late_output, late_mse = predict(restored, late, 16)
        fitted.append(fit_output.reshape(18, 109))
        validation.append(late_output.reshape(18, 25))
        diagnostic = dict(epoch=epoch, fit_mse=fit_mse, late_mse=late_mse,
                          wall_seconds=time.perf_counter() - start)
        if kind != "CNN":
            with torch.no_grad():
                diagnostic["orthogonality"] = pilot.max_error(
                    net.basis @ net.basis.mT, torch.eye(32), "Basis drift", pilot.ORTHO_TOL)
        logs.append(diagnostic)
        # Keep individual errors private until the complete selection table exists.
        print(key(cell, kind), "epoch", epoch, "seconds", round(diagnostic["wall_seconds"]), flush=True)
    arrays = dict(fit=np.stack(fitted), late=np.stack(validation), optimization_loss=np.array(loss),
                  truth=late.y.numpy().reshape(18, 25), fit_truth=fit.y.numpy().reshape(18, 109),
                  probe=np.stack([probe[i] for i in LOG_STEPS]))
    train._atomic_save_npz(work / "trajectory.npz", arrays)
    artifacts = {p.name: c.digest(p) for p in work.iterdir()}
    c.seal(work, "done", dict(id=key(cell, kind), protocol=ph, scale=scale.tolist(),
                               initialization=init_hash, calibration=calibration, updates=32 * 92,
                               epochs=list(EPOCHS), history=logs, artifacts=artifacts,
                               elapsed=time.perf_counter() - start, peak_mib=train.get_peak_rss_mb()))
    receipt(work, ph, cell, kind)


def fit_group(root, ph, archive, cell, resume):
    raw = examples(archive, "source", cell)
    scale = source_rms(raw)
    fit = normalized(raw, scale)
    del raw
    late = normalized(examples(archive, "late", cell), scale)
    shared = {}
    for kind in arms(cell.lead):
        target = root / "source" / key(cell, kind)
        def verify():
            return receipt(target, ph, cell, kind)[1]

        with _prepare_cell(target, resume, verify, root, "develop") as (work, completed):
            if completed is not None:
                continue
            init_kind = "U" if kind in ("U", "T", "cut") else kind
            if init_kind not in shared:
                network = build(init_kind, cell.rng("init"))
                calibration = calibrate(network, fit.x, fit.wet)
                shared[init_kind] = network.state_dict(), calibration
            state, calibration = shared[init_kind]
            fit_arm(work, kind, cell, fit, late, scale, state, calibration, ph)
            c.require(load_protocol(root, ph)["runtime"] == c.runtime(), "Runtime changed")
            c.require(not (root / "selection.json").exists(), "Selection already locked")
            work.rename(target)
    return cell


def choose(root, ph):
    """No selection or partial rankings from an incomplete set of 1,320 fits."""
    load_protocol(root, ph)
    c.require(not (root / "selection.json").exists(), "Already locked")
    decisions, index, inputs, inits = {}, {}, {}, {}
    for band, leads in BANDS.items():
        decisions[band] = {}
        for kind in arms(leads[0]):
            predicted, truth = [], []
            for lead, season in itertools.product(leads, SEASONS):
                row = []
                for seed in SEEDS:
                    cell = Cell(lead, season, seed)
                    tag = key(cell, kind)
                    doc, index[tag], arrays = receipt(root / "source" / tag, ph, cell, kind)
                    payload = (doc["scale"], arrays["truth"], arrays["fit_truth"])
                    compare = inputs.setdefault((lead, season), payload)
                    c.require(all(np.array_equal(x, y) for x, y in zip(payload, compare)),
                              "Data differ across paired runs")
                    if kind in ("U", "T", "cut"):
                        init = inits.setdefault(cell, doc["initialization"])
                        c.require(init == doc["initialization"], "Unpaired initial states")
                    row.append(arrays["late"])
                predicted.append(np.stack(row))
                truth.append(compare[1])
            decisions[band][kind] = select_source(np.stack(predicted), np.stack(truth))
    c.require(len(index) == 1320, "Incomplete screening")
    load_protocol(root, ph)
    return c.seal(root, "selection", dict(protocol=ph, schedules=decisions, source=index))


def init_worker(root, data, ph, resume):
    global _worker
    train.configure_cpu(1)
    torch.use_deterministic_algorithms(True)
    doc = load_protocol(root, ph)
    archive = load_verified_archive(data, doc, "CMIP5")
    _worker = root, ph, archive, resume


def _run(cell):
    root, ph, archive, resume = _worker
    return fit_group(root, ph, archive, cell, resume)


def launch(args):
    resources(args.workers, os.environ)
    load_protocol(args.root, args.protocol)
    work = groups(args.seasons)
    c.require(0 <= args.part < args.parts <= len(work), "Invalid partition")
    assigned = work[args.part::args.parts]
    c.require(args.workers <= len(assigned), "More workers than assigned groups")
    for env in THREAD_VARS:
        os.environ[env] = "1"
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.root, args.data, args.protocol, args.resume),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        c.require(list(pool.map(_run, assigned)) == assigned, "Incomplete partition")
    print("Completed groups", len(assigned), flush=True)


def prepare(root, data, pilot_root, proof):
    """Bind this screen to the independently accepted pilot and to the same code."""
    train.configure_cpu(1)
    audit, ah = c.read_seal(proof, "audit")
    c.require(audit["status"] == "passed" and not audit["flags"]
              and audit["selection_eligible"] is False and audit["cell"] == vars(pilot.PILOT)
              and audit["audit_code_sha256"] == c.digest(c.REPO / "validation/fusion_pilot.py")
              and audit["audit_runtime"] == c.runtime(), "No matching technical acceptance")
    doc = definition()
    files = ocean.verify_dev_checksums(data)
    for kind in ("U", "T"):
        p, sha = c.read_seal(pilot_root / kind, "pilot")
        c.require(sha == audit["pilot_receipts"][kind] and p["kind"] == kind
                  and p["archives"] == files and p["status"] == "passed" and not p["flags"]
                  and p["runtime"] == c.runtime() and p["code"] == pilot.sources(),
                  "Pilot has changed since technical acceptance")
    c.require(not root.exists() and not root.is_symlink() and
              data.resolve() not in root.resolve().parents, "A new, separate run is required")
    doc.update(audit=ah, archives={"CMIP5": train.archive_digest(ocean.load_archive(data, "CMIP5"))})
    root.mkdir(parents=True, exist_ok=False)
    ph = c.seal(root, "protocol", doc)
    load_protocol(root, ph)
    return ph


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "train", "select"):
        p = stages.add_parser(stage)
        p.add_argument("--root", required=True, type=Path)
        if stage != "select":
            p.add_argument("--data", required=True, type=Path)
        if stage == "prepare":
            p.add_argument("--pilot", required=True, type=Path)
            p.add_argument("--proof", required=True, type=Path)
        else:
            p.add_argument("--protocol", required=True)
        if stage == "train":
            p.add_argument("--workers", required=True, type=int)
            p.add_argument("--part", required=True, type=int)
            p.add_argument("--parts", required=True, type=int)
            p.add_argument("--seasons", required=True, type=int, nargs="+", choices=SEASONS)
            p.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.stage == "prepare":
        print("protocol", prepare(args.root, args.data, args.pilot, args.proof))
    elif args.stage == "train":
        launch(args)
    else:
        print("selection", choose(args.root, args.protocol))


if __name__ == "__main__":
    main()
