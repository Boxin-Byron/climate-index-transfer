"""Matched four-arm source experiments. The long run reads CMIP5 only."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import io
import itertools
import math
from pathlib import Path
import time

import numpy as np
import torch

from ocean import train as store
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo, grid, train as old
from ocean_rank import train as rank
from ocean_rank.model import expanded
from ocean_shift import drift, model, perturb, profile

ARMS = ("R", "S", "P", "SP")
HELD = (6, 13, 20)
PROBE = (2, 7, 10, 13, 18, 23)
SETS = {"main": ARMS[1:], "members": ARMS}
CORE = (
    "ocean_shift/PLAN.md",
    "ocean_shift/experiment.py",
    "ocean_shift/model.py",
    "ocean_shift/perturb.py",
)
_CTX = None


def runs(group):
    leads = geo.LEADS if group == "main" else PROBE
    return itertools.product(geo.MODELS, leads, geo.SEASONS, geo.SEEDS)


def ready(root):
    from validation.replay_shift_drift import DEPENDENCIES

    before = profile.verified(root)
    doc, h = base.read_seal(root, "drift")
    review, dh = base.read_seal(root, "drift_review")
    require(
        doc
        == dict(
            version=1,
            profile_review=before,
            reference=drift.REFERENCE,
            code=geo.hashes(drift.CODE),
            archive=base.digest(root / "drift.npz"),
            table=base.digest(root / "drift.csv"),
            rows=546,
        )
        and review
        == dict(
            version=1,
            drift=h,
            checker=base.digest(base.REPO / "validation/replay_shift_drift.py"),
            states=3960,
            rows=546,
            max_abs=review["max_abs"],
            dependencies=geo.hashes(DEPENDENCIES),
        )
        and 0 <= review["max_abs"] <= 1e-5,
        "Unverified diagnosis",
    )
    return dh


def definition(ticket):
    return dict(
        version=1,
        diagnosis=ticket,
        reference=drift.REFERENCE,
        source=rank.BASELINE["protocol"],
        arms=list(ARMS),
        held=list(HELD),
        probe=list(PROBE),
        runtime=base.runtime(),
        code=geo.hashes(CORE),
    )


def design(root):
    doc, h = base.read_seal(root, "design")
    require(
        doc == definition(doc["diagnosis"]) and doc["diagnosis"] == base.read_seal(root, "drift_review")[1],
        "Frozen design differs",
    )
    return h


def setup(root, previous, reference):
    ticket = ready(root)
    drift.reference(previous, reference)
    require(
        not any((root / x).exists() for x in ("main", "members", "selection.json")), "Fit already started"
    )
    return base.seal(root, "design", definition(ticket))


def cmip(previous, data):
    old.configure()
    data_doc, ph = geo.protocol(previous)
    require(ph == rank.BASELINE["protocol"], "Unexpected source")
    a = cells.load_verified_archive(data, data_doc, "CMIP5")
    return a, grid.compile_grid(torch.from_numpy(a.wet))


def source_sample(archive, key, group):
    data = cells.extract_cell(archive, tuple(geo.SPLITS["CMIP5"]), key)
    require(
        group in SETS
        and len(data) == 2919
        and np.array_equal(data.member, np.repeat(np.arange(21), 139))
        and np.array_equal(data.row, np.tile(np.arange(2, 141), 21)),
        "Unexpected source calendar",
    )
    if group == "main":
        return data
    ids = np.flatnonzero(~np.isin(data.member, HELD))
    return cells.CellData(*(getattr(data, k)[ids] for k in ("x", "wet", "y", "member", "row", "origin")))


def instantiate(key):
    return expanded(key, 4)


class Encoder(torch.nn.Module):
    def __init__(self, key, separate):
        super().__init__()
        self.net = instantiate(key)
        self.separate = separate

    def forward(self, x, g):
        return model.predict(self.net, x, g, self.separate)


def model_size(key):
    return geo.PARAMS[key.model] + 64


def prediction_state(net, path, sha):
    weights = torch.load(io.BytesIO(base.checked_bytes(path, sha)), map_location="cpu", weights_only=True)
    state = net.state_dict()
    require(set(state) == set(weights), "Unexpected checkpoint keys")
    for k, p in state.items():
        w = weights[k]
        require(
            torch.is_tensor(w)
            and p.shape == w.shape
            and w.dtype == p.dtype
            and torch.isfinite(w).all().item(),
            "Invalid checkpoint tensor",
        )
    net.load_state_dict(weights, strict=True)
    return net.eval()


def path_for(root, group, key):
    require(group in SETS and (group == "main" or key.lead in PROBE), "Unknown experiment")
    return geo.cell(root / group, "develop", key)


def n_examples(group):
    return 2919 if group == "main" else 18 * 139


def metadata(group, key, dh):
    n = n_examples(group)
    return dict(
        version=1,
        design=dh,
        id=geo.identifier(key),
        group=group,
        arms=list(SETS[group]),
        params=model_size(key),
        samples=n,
        updates=4 * math.ceil(n / 32),
    )


def files(group):
    return ("summary.npz",) + tuple(f"{k}{epoch}.pt" for k in SETS[group] for epoch in geo.PRE)


def receipt(root, group, key, dh, expected=None):
    d = path_for(root, group, key)
    doc, rh = base.read_record(d / "done.json", expected)
    paths = doc["files"]
    require(
        {p.name for p in d.iterdir()} == set(files(group)) | {"done.json"}
        and set(paths) == set(files(group))
        and {k: v for k, v in doc.items() if k not in ("files", "initial", "draws")}
        == metadata(group, key, dh)
        and all(base.valid_hash(doc[k]) for k in ("initial", "draws"))
        and all(base.digest(d / k) == sha for k, sha in paths.items()),
        "Invalid fit receipt",
    )
    summary = geo.read_arrays(
        d / "summary.npz",
        paths["summary.npz"],
        {"train_mse": (len(SETS[group]), 4), "input_rms": (4, 2, 3), "active": (4,), "initial_rms": (1,)},
    )
    require(
        all((v >= 0).all() for v in summary.values())
        and (summary["active"] <= n_examples(group)).all()
        and not summary["input_rms"][:, :, 0].any(),
        "Bad training statistics",
    )
    return doc, rh, summary


def perturbation(sample, bank, draws):
    a = perturb.apply(sample.x, bank, draws, torch.arange(len(sample)))
    delta = a[:, 0] - sample.x[:, 0]
    region = torch.from_numpy(perturb.groups()).double().flatten(1)
    count = sample.wet.sum(0).double().flatten(1) @ region.T
    energy = delta.double().square().sum(0).flatten(1) @ region.T
    require((count > 0).all() and not energy[:, 0].any(), "Missing or altered protected region")
    rms = (energy / count).sqrt().numpy()
    return replace(sample, x=a), rms


def train_cell(d, group, key, dh, sample, geom, bank, draws):
    require(
        len(sample) == n_examples(group) and draws.shape == (4, len(sample), 2),
        "Incomplete training sample or augmentation schedule",
    )
    names = SETS[group]
    networks = [Encoder(key, "S" in arm) for arm in names]
    initial = rank.signature(networks[0].net)
    require(
        all(rank.signature(n.net) == initial and base.param_count(n) == model_size(key) for n in networks),
        "Unequal initial states",
    )
    cfg = geo.CONFIG
    opts = [
        torch.optim.AdamW(n.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]) for n in networks
    ]
    idx = cells.batch_indices(len(sample), cfg["batch"], key.random_seed("geo", "order", 1))[0]
    with torch.no_grad():
        net = networks[0].net.eval()
        g = geom.take(torch.from_numpy(sample.member)[idx])
        x = sample.x[idx]
        delta = model.predict(net, x, g, True) - net(x, g)
        first_rms = np.array([float(delta.double().square().mean().sqrt())])
    history = np.empty((len(names), 4))
    rms = np.empty((4, 2, 3))
    for j in range(4):
        changed, rms[j] = perturbation(sample, bank, draws[j])
        for i, (arm, net, opt) in enumerate(zip(names, networks, opts)):
            history[i, j], steps = old.epoch_step(
                net, opt, changed if "P" in arm else sample, geom, key, j + 1
            )
            require(steps == math.ceil(len(sample) / cfg["batch"]), "Incorrect update count")
            if j + 1 in geo.PRE:
                cells.save_state(d / f"{arm}{j + 1}.pt", net.net)
        del changed
    store._atomic_save_npz(
        d / "summary.npz",
        dict(
            train_mse=history,
            input_rms=rms,
            active=(draws[:, :, 0] >= 0).sum(1).astype(float),
            initial_rms=first_rms,
        ),
    )
    rec = dict(
        **metadata(group, key, dh),
        initial=initial,
        draws=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),
        files={name: base.digest(d / name) for name in files(group)},
    )
    base.publish(d / "done.json", base.encode(rec))


def prepare(sample, key):
    bank = perturb.templates(sample.x, sample.member, sample.wet)
    draws = np.stack([perturb.plan(key, j, sample.member) for j in range(1, 5)])
    return bank, draws


def fit_group(root, group, key0, dh, archive, geom, resume):
    sample = source_sample(archive, key0, group)
    bank, draws = prepare(sample, key0)
    for name in geo.MODELS:
        key = cells.CellKey(name, key0.lead, key0.season, key0.seed)
        start = time.monotonic()
        target = path_for(root, group, key)

        def verify():
            return receipt(root, group, key, dh)

        cells._guard_writes(root, "develop")
        with cells._prepare_cell(target, resume, verify, root, "develop") as (d, _):
            if d is not None:
                train_cell(d, group, key, dh, sample, geom, bank, draws)
                require(design(root) == dh, "Training definition changed")
                cells._guard_writes(root, "develop")
                d.rename(target)
                verify()
        print(f"Verified {group}/{geo.identifier(key)} {time.monotonic() - start:.2f}s", flush=True)


def init(root, previous, data, dh, resume, group):
    global _CTX
    require(design(root) == dh, "Wrong design")
    _CTX = (root, dh, resume, group, *cmip(previous, data))


def worker(item):
    seed, s, l = item
    root, dh, resume, group, archive, g = _CTX
    if group == "main" or l in PROBE:
        fit_group(root, group, cells.CellKey("A", l, s, seed), dh, archive, g, resume)
    return item


def calibration(root, previous, reference, data, copy):
    cells._guard_writes(root, "develop")
    require(copy in (0, 1), "Unknown calibration copy")
    dh = design(root)
    lock, _, _ = drift.reference(previous, reference)
    archive, g = cmip(previous, data)
    hashes = {}
    for name in geo.MODELS:
        key = cells.CellKey(name, 13, 12, 42)
        tag = geo.identifier(key)
        entry, _, _ = rank.read_fit(reference, lock.control["protocol"], 4, key, lock.index["r4/" + tag])
        dest = root / "checks" / str(copy) / name
        require(
            not any(p.is_symlink() for p in (dest, dest.parent, dest.parent.parent)),
            "Linked control directory",
        )
        files = {f"pre{v:02d}.pt" for v in geo.PRE}
        if dest.is_dir() and {p.name for p in dest.iterdir()} == files:
            for frozen in files:
                expected = prediction_state(
                    instantiate(key), rank.folder(reference, 4, key) / frozen, entry["artifacts"][frozen]
                )
                digest = base.digest(dest / frozen)
                current = prediction_state(instantiate(key), dest / frozen, digest)
                require(rank.signature(expected) == rank.signature(current), "Changed R4 calibration")
                hashes[f"{name}/{frozen}"] = digest
            continue
        require(
            not any((root / f"check_{copy}.{ext}").exists() for ext in ("json", "sha256")),
            "Cannot alter signed controls",
        )
        if dest.exists():
            require(
                dest.is_dir()
                and all(
                    not f.is_symlink() and f.is_file() and (f.name in files or f.name.startswith(".pre"))
                    for f in dest.iterdir()
                ),
                "Unexpected control path",
            )
            cells._archive_failed(dest)
        dest.mkdir(parents=True)
        net = instantiate(key)
        require(rank.signature(net) == entry["initial"], "Changed initialization")
        opt = torch.optim.AdamW(
            net.parameters(), lr=geo.CONFIG["lr"], weight_decay=geo.CONFIG["weight_decay"]
        )
        data_cell = source_sample(archive, key, "main")
        for epoch in range(1, 5):
            _, steps = old.epoch_step(net, opt, data_cell, g, key, epoch)
            require(steps == 92, "Unexpected reference step count")
            if epoch in geo.PRE:
                frozen = f"pre{epoch:02d}.pt"
                baseline = prediction_state(
                    instantiate(key), rank.folder(reference, 4, key) / frozen, entry["artifacts"][frozen]
                )
                require(rank.signature(net) == rank.signature(baseline), "R4 calibration did not reproduce")
                cells.save_state(dest / frozen, net)
                hashes[f"{name}/{frozen}"] = base.digest(dest / frozen)
        print("Exact R4 control", name, flush=True)
    cells._guard_writes(root, "develop")
    require(design(root) == dh, "Design changed")
    return base.seal(root, f"check_{copy}", dict(design=dh, files=hashes))


def calibrated(root, dh):
    hashes = []
    for j in (0, 1):
        doc, h = base.read_seal(root, f"check_{j}")
        files = {f"{m}/pre{e:02d}.pt" for m in geo.MODELS for e in geo.PRE}
        require(
            doc == dict(design=dh, files={p: base.digest(root / "checks" / str(j) / p) for p in files}),
            "Changed control weights",
        )
        hashes.append(h)
    return hashes


def freeze(root):
    import os, re

    dh = design(root)
    checks = calibrated(root, dh)
    index = {}
    seen = set()

    for group in SETS:
        # The member experiment uses only six of the 22 leads.
        folder = root / group / "dev"
        require(folder.is_dir() and not folder.is_symlink(), "Linked run directory")
        expected = {base.key(*k) for k in runs(group)}
        observed = set()
        for parent, dirs, children in os.walk(folder):
            d = Path(parent)
            require(not any((d / name).is_symlink() for name in dirs + children), "Linked worker path")
            dirs[:] = [name for name in dirs if not re.fullmatch(r"\.4[2-6](?:\.work)?\.failed\.\d+", name)]
            if "done.json" in children:
                observed.add(d.relative_to(folder).as_posix())
            else:
                require(
                    all(re.fullmatch(r"\.4[2-6]\.lock", name) for name in children),
                    "Unexpected worker artifact",
                )
        require(observed == expected, "Mismatched cell membership")
        for task in runs(group):
            key = cells.CellKey(*task)
            rec, h, _ = receipt(root, group, key, dh)
            index[group + "/" + geo.identifier(key)] = h
            for name, sha in rec["files"].items():
                if name.endswith(".pt"):
                    require(sha not in seen, "Duplicated checkpoint")
                    seen.add(sha)
    require(
        len(index) == 5040
        and len(seen) == 32400
        and design(root) == dh
        and ready(root) == base.read_seal(root, "design")[0]["diagnosis"],
        "Incomplete fit or changed inputs",
    )
    return base.seal(root, "selection", dict(design=dh, checks=checks, index=index))


def selected(root):
    dh = design(root)
    doc, sh = base.read_seal(root, "selection")
    expected = {g + "/" + base.key(*t) for g in SETS for t in runs(g)}
    index = doc["index"]
    require(
        doc == dict(design=dh, checks=calibrated(root, dh), index=index)
        and set(index) == expected
        and len(set(index.values())) == 5040
        and all(base.valid_hash(h) for h in index.values()),
        "Selection incomplete or changed",
    )
    return dh, index, sh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("init", "control", "fit", "freeze"):
        q = sub.add_parser(stage)
        q.add_argument("--root", type=Path, required=True)
        if stage != "freeze":
            q.add_argument("--previous", type=Path, required=True)
        if stage in ("init", "control"):
            q.add_argument("--reference", type=Path, required=True)
        if stage in ("control", "fit"):
            q.add_argument("--data", type=Path, required=True)
        if stage == "control":
            q.add_argument("--copy", type=int, choices=(0, 1), required=True)
        if stage == "fit":
            rank.batch_options(q)
            q.add_argument("--group", choices=tuple(SETS), required=True)
            q.add_argument("--design", required=True)
    a = parser.parse_args()
    if a.stage == "init":
        print("Design", setup(a.root, a.previous, a.reference))
    elif a.stage == "control":
        print("Control", calibration(a.root, a.previous, a.reference, a.data, a.copy))
    elif a.stage == "freeze":
        print("Selection", freeze(a.root))
    else:
        cells._guard_writes(a.root, "develop")
        require(design(a.root) == a.design, "Wrong design")
        checks = calibrated(a.root, a.design)
        rank.distribute(a, init, (a.root, a.previous, a.data, a.design, a.resume, a.group), worker)
        require(calibrated(a.root, design(a.root)) == checks, "Control changed")


if __name__ == "__main__":
    main()
