"""Fit one matched family at a time, with a fixed source-only ridge state."""

from __future__ import annotations

import argparse
import itertools
import math
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch
from ocean import train as io
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo, train as old
from ocean_rank import train as rank
from ocean_shift import experiment as prev
from ocean_state import model, probe, samples

ARMS = ("R", "U", "UG", "V", "VG")
GROUPS = tuple(samples.RUNS)
LEADS = (2, 7, 10, 13, 18, 23)
PILOT = "a8b59d7a1f22f633d54be0c2531ee210adba5e396b59148cee0d98f54aaac1b7"
CORE = (
    *probe.CODE,
    "ocean_state/PLAN.md",
    "ocean_state/samples.py",
    "ocean_state/model.py",
    "ocean_state/training.py",
    "ocean_rank/model.py",
    "ocean_shift/experiment.py",
    "ocean_geo/train.py",
    "ocean_geo/models.py",
    "ocean_geo/grid.py",
    "ocean_cell/contract.py",
    "ocean/train.py",
    "scripts/cell_batch.py",
)
_CTX = None


def definition():
    return dict(
        version=1,
        protocol=rank.BASELINE["protocol"],
        probe_review=PILOT,
        code=geo.hashes(CORE),
        runtime=base.runtime(),
        groups={k: [list(ids), list(span)] for k, (ids, span) in samples.RUNS.items()},
        arms=list(ARMS),
        leads=list(LEADS),
        epochs=list(geo.PRE),
        seeds=list(geo.SEEDS),
        config=geo.CONFIG,
    )


def design(root):
    doc, h = base.read_seal(root, "design")
    require(
        doc == definition() and base.read_seal(root, "probe_review")[1] == PILOT, "Training design changed"
    )
    return h


def setup(root, previous, data):
    doc, h = base.read_seal(root, "probe")
    review, rh = base.read_seal(root, "probe_review")
    require(
        rh == PILOT
        and review["probe"] == h
        and doc["code"] == geo.hashes(probe.CODE)
        and base.digest(root / "probe.csv") == doc["files"]["probe.csv"]
        and base.digest(root / "probe.npz") == doc["archive"]
        and base.digest(base.REPO / "validation/check_state_probe.py") == review["checker"]
        and all(base.digest(base.REPO / k) == v for k, v in review["dependencies"].items()),
        "Invalid physics probe",
    )
    prev.cmip(previous, data)
    require(not any((root / g).exists() for g in GROUPS), "Training already present")
    return base.seal(root, "design", definition())


def arms(group):
    require(group in GROUPS, "Unknown group")
    return ("VG",) if group == "inner" else ARMS


def tasks(group):
    return itertools.product(geo.MODELS, LEADS if group == "members" else geo.LEADS, geo.SEASONS, geo.SEEDS)


def path(root, group, key):
    require(group in GROUPS and not (root / group).is_symlink(), "Invalid group path")
    return geo.cell(root / group, "develop", key)


def fields(group):
    return ("summary.npz",) + tuple(f"{a}{ep}.pt" for a in arms(group) for ep in geo.PRE)


def meta(group, key, dh):
    ids, span = samples.RUNS[group]
    n = len(ids) * (span[1] - span[0])
    return dict(
        version=1,
        design=dh,
        id=geo.identifier(key),
        group=group,
        arms=list(arms(group)),
        samples=n,
        updates=4 * math.ceil(n / 32),
    )


def receipt(root, group, key, dh, expected=None):
    folder = path(root, group, key)
    info, h = base.read_record(folder / "done.json", expected)
    files = info["files"]
    initial = info["initial"]
    require(
        info == dict(**meta(group, key, dh), initial=initial, files=files)
        and set(initial) == set(arms(group))
        and all(base.valid_hash(v) for v in initial.values())
        and set(files) == set(fields(group))
        and {p.name for p in folder.iterdir()} == set(files) | {"done.json"}
        and all(base.digest(folder / f) == sha for f, sha in files.items()),
        "Training receipt mismatch",
    )
    n = len(samples.RUNS[group][0])
    stats = geo.read_arrays(
        folder / "summary.npz",
        files["summary.npz"],
        dict(theta=(7,), reference=(2,), moments=(n, 5, 2), loss=(len(arms(group)), 4)),
    )
    require(
        all(x.dtype == np.float64 for x in stats.values())
        and (stats["loss"] >= 0).all()
        and stats["reference"][1] > 0,
        "Invalid fit summary",
    )
    return info, h, stats


def create(key, a):
    require(a in ARMS, "Invalid arm")
    return rank.expanded(key, 4) if a == "R" else model.Residual(key, a in ("UG", "VG"))


def epoch(net, arm, optimizer, obs, geom, anchor, key, number):
    net.train()
    order = key.random_seed("geo", "order", number)
    torch.manual_seed(key.random_seed("geo", "dropout", number))
    x = samples.inputs(obs, arm)
    err = 0.0
    for idx in cells.batch_indices(len(obs), 32, order):
        optimizer.zero_grad(set_to_none=True)
        g = geom.take(obs.member[idx])
        pred = net(x[idx], g) if arm == "R" else anchor[idx] + net(x[idx], obs.coords[idx], g)
        loss = torch.nn.functional.mse_loss(pred, obs.y[idx])
        require(pred.shape == obs.y[idx].shape and torch.isfinite(loss), "Invalid training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), geo.CONFIG["clip"], error_if_nonfinite=True)
        optimizer.step()
        err += float(loss.detach()) * len(idx)
    return err / len(obs)


def training_set(source, geom, group, key):
    ids, span = samples.RUNS[group]
    obs = samples.extract(source, geom, ids, span, key.lead, key.season)
    theta = samples.ridge(obs)
    p = samples.anchor(obs, theta)
    stats = dict(
        theta=theta,
        reference=np.array([obs.y.double().mean().item(), p.std(unbiased=False).item()]),
        moments=samples.summary(obs),
    )
    return obs, p.float(), stats


def train_one(folder, group, key, dh, pack, geom):
    obs, p, stats = pack
    names = arms(group)
    require(len(obs) == meta(group, key, dh)["samples"], "Wrong training support")
    history = np.empty((len(names), 4))
    initial = {}
    for j, a in enumerate(names):
        net = create(key, a)
        initial[a] = rank.signature(net)
        require(
            base.param_count(net) == geo.PARAMS[key.model] + 64 + (5 if a.endswith("G") else 0),
            "Unexpected model size",
        )
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=geo.CONFIG["lr"], weight_decay=geo.CONFIG["weight_decay"]
        )
        for ep in range(1, 5):
            history[j, ep - 1] = epoch(net, a, optimizer, obs, geom, p, key, ep)
            if ep in geo.PRE:
                cells.save_state(folder / f"{a}{ep}.pt", net)
    if group != "inner":
        require(initial["U"] == initial["V"] and initial["UG"] == initial["VG"], "Unpaired residual starts")
    io._atomic_save_npz(folder / "summary.npz", dict(loss=history, **stats))
    rec = dict(
        **meta(group, key, dh),
        initial=initial,
        files={name: base.digest(folder / name) for name in fields(group)},
    )
    base.publish(folder / "done.json", base.encode(rec))


def init(root, previous, data, dh, resume, group):
    global _CTX
    require(design(root) == dh, "Worker training definition differs")
    _CTX = (root, dh, resume, group, *prev.cmip(previous, data))


def worker(item):
    seed, s, l = item
    root, dh, resume, group, source, geom = _CTX
    if group == "members" and l not in LEADS:
        return item
    pack = training_set(source, geom, group, cells.CellKey("A", l, s, seed))
    for m in geo.MODELS:
        key = cells.CellKey(m, l, s, seed)
        start = time.monotonic()
        target = path(root, group, key)

        def verify():
            return receipt(root, group, key, dh)

        with cells._prepare_cell(target, resume, verify, root, "develop") as (d, _):
            if d is not None:
                train_one(d, group, key, dh, pack, geom)
                cells._guard_writes(root, "develop")
                d.rename(target)
                verify()
        print(f"Verified {group}/{geo.identifier(key)} {time.monotonic() - start:.2f}s", flush=True)
    return item


def freeze(root):
    dh = design(root)
    index = {}
    states = set()
    for group in GROUPS:
        trunk = root / group / "dev"
        require(trunk.is_dir() and not trunk.is_symlink(), "Untrusted training tree")
        actual = set()
        for parent, dirs, files in os.walk(trunk):
            d = Path(parent)
            require(not any((d / name).is_symlink() for name in dirs + files), "Linked training artifact")
            dirs[:] = [n for n in dirs if not re.fullmatch(r"\.4[2-6](?:\.work)?\.failed\.\d+", n)]
            if "done.json" in files:
                actual.add(d.relative_to(trunk).as_posix())
            else:
                require(all(re.fullmatch(r"\.4[2-6]\.lock", n) for n in files), "Unexpected training file")
        require(actual == {base.key(*v) for v in tasks(group)}, "Missing or extra training cells")
        for t in tasks(group):
            key = cells.CellKey(*t)
            info, rh, _ = receipt(root, group, key, dh)
            index[group + "/" + base.key(*t)] = rh
            states.update(h for n, h in info["files"].items() if n.endswith(".pt"))
    require(len(index) == 9000 and len(states) == 58320 and design(root) == dh, "Mismatched fit coverage")
    return base.seal(root, "selection", dict(version=1, design=dh, index=index, states=len(states)))


def frozen(root):
    dh = design(root)
    doc, sh = base.read_seal(root, "selection")
    index = doc["index"]
    require(
        doc == dict(version=1, design=dh, index=index, states=58320)
        and set(index) == {g + "/" + base.key(*t) for g in GROUPS for t in tasks(g)}
        and len(set(index.values())) == 9000
        and all(base.valid_hash(h) for h in index.values()),
        "Unverified training set",
    )
    return dh, index, sh


def replay(task):
    group, name = task
    root, dh, _, _, source, geom = _CTX
    key = cells.CellKey(name, 13, 12, 42)
    info, _, old_stats = receipt(root, group, key, dh)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        d = Path(folder)
        train_one(d, group, key, dh, training_set(source, geom, group, key), geom)
        with np.load(d / "summary.npz", allow_pickle=False) as z:
            require(
                all(np.array_equal(z[k], v) for k, v in old_stats.items()),
                "Optimization trajectory changed",
            )
        for a, ep in itertools.product(arms(group), geo.PRE):
            filename = f"{a}{ep}.pt"
            net = create(key, a)
            prev.prediction_state(net, path(root, group, key) / filename, info["files"][filename])
            other = cells.load_state(d / filename)
            require(
                all(torch.equal(param, other[k]) for k, param in net.state_dict().items()),
                "Training replay failed",
            )
    print("Reproduced", group, name, flush=True)
    return len(arms(group))


def repeat(args):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from scripts.cell_batch import resources, THREAD_VARS

    resources(args.workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    dh, index, sh = frozen(args.root)
    params = (args.root, args.previous, args.data, dh, False, None)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init,
        initargs=params,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        n = sum(pool.map(replay, itertools.product(GROUPS, geo.MODELS)))
    require(n == 33 and frozen(args.root) == (dh, index, sh), "Incomplete repeat")
    return base.seal(args.root, "repeat_review", dict(version=1, selection=sh, fits=n, states=2 * n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("init", "fit", "freeze", "repeat"):
        p = stages.add_parser(stage)
        for name in ("root", "data", "previous"):
            p.add_argument("--" + name, required=True, type=Path)
        if stage == "fit":
            rank.batch_options(p)
            p.add_argument("--group", choices=GROUPS, required=True)
            p.add_argument("--design", required=True)
        if stage == "repeat":
            p.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    if args.stage == "init":
        print("Design", setup(args.root, args.previous, args.data))
    elif args.stage == "freeze":
        print("Selection", freeze(args.root))
    elif args.stage == "repeat":
        print("Repeat", repeat(args))
    else:
        cells._guard_writes(args.root, "develop")
        require(design(args.root) == args.design, "Stale design")
        rank.distribute(
            args, init, (args.root, args.previous, args.data, args.design, args.resume, args.group), worker
        )
        require(design(args.root) == args.design, "Training sources changed")
