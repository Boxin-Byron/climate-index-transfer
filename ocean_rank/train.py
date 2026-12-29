"""Matched fits using the frozen geographic model's calendar, optimizer and batches."""

from __future__ import annotations

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
import hashlib
import numpy as np
from pathlib import Path
import time
import torch

from ocean import data as source, train as io
from ocean_cell import contract as b, training as cells
from ocean_cell.contract import require
from ocean_geo import assess, contract as geo, grid, train as original
from .model import expanded
from scripts.cell_batch import resources, THREAD_VARS

RANKS = (4, 8)
BASELINE = {
    "protocol": "61b9c8a9a732f71ccc52af06b635e844d8678c3be5afb556e9abaaf3c74b881a",
    "selection": "fb08e95682e44d43d8fbf86e65b07358dd36cce5f2248a40727546c6766f92c9",
    "inner_review": "2a3527af9fa1ad40f0593c6763cdb97ee494d3211136dbcea7120642722eb4c9",
    "freeze": "422b0927e3a27f7ca88c9ab8540efdf0fe63e7963ebc9ddb72efe8e01a11ef09",
    "forecasts": "e3c7fb84dcee621c69abb6d82b9e586b88dedc32f3e088b743a7ff6e92e2c0c9",
    "outer_review": "8fda3abe34a94c98ecc4be9a9a4b3ddf46e0a92d67f45ef312fc3d066a6487b1",
    "report": "6a3edcbef311e9ed9c281d167e083dfdddf7c7caba6f3db5938bc13766cf068f",
}
CORE = ("ocean_rank/__init__.py", "ocean_rank/model.py", "ocean_rank/train.py", "ocean_rank/PLAN.md")
SHAPES = {"truth": (65,), "forecast": (2, 65), "epoch_mse": (4,)}
_CTX = None


def target_epoch(key):
    return 4 if key.lead <= 6 and key.model in ("B", "C") else 1


def reference(previous):
    doc, selected, meta = assess.signed_inner(previous)
    require(
        all(meta[k] == BASELINE[k] for k in ("protocol", "selection", "inner_review")),
        "Different reference",
    )
    for task in b.tasks():
        key = cells.CellKey(*task)
        require(
            assess.schedule(selected, key) == dict(pre_epoch=target_epoch(key), mode="source"),
            "Schedule changed",
        )
    return doc, selected


def setup(root, previous, data):
    require(not root.exists() and not root.is_symlink(), "Expected new run")
    require(
        root.resolve().parent == previous.resolve().parent
        and data.resolve() not in root.resolve().parents
        and root.resolve() not in data.resolve().parents
        and root.resolve() != data.resolve(),
        "Invalid output root",
    )
    doc, _ = reference(previous)
    require(source.verify_dev_checksums(data) == doc["raw"], "Source identity mismatch")
    for name in ("CMIP5", "SODA"):
        cells.load_verified_archive(data, doc, name)
    root.mkdir()
    return b.seal(
        root,
        "protocol",
        dict(version=1, reference=BASELINE, ranks=list(RANKS), code=geo.hashes(CORE), runtime=b.runtime()),
    )


def protocol(root):
    doc, ph = b.read_seal(root, "protocol")
    require(
        doc
        == dict(
            version=1, reference=BASELINE, ranks=list(RANKS), code=geo.hashes(CORE), runtime=b.runtime()
        ),
        "Protocol changed",
    )
    return ph


def signature(net):
    h = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def control(root, previous, data, group):
    """Reproduce the signed rank-two checkpoints before any wider model is fit."""
    original.configure()
    ph = protocol(root)
    doc, selected = reference(previous)
    cmip = cells.load_verified_archive(data, doc, "CMIP5")
    geom = grid.compile_grid(torch.from_numpy(cmip.wet))
    for name in geo.MODELS:
        key = cells.CellKey(name, 13, 12, 42)
        tag = geo.identifier(key)
        record, _, _ = geo.inner_receipt(previous, key, BASELINE["protocol"], selected["development"][tag])
        sample = cells.extract_cell(cmip, tuple(geo.SPLITS["CMIP5"]), key)
        folder = root / "checks" / str(group) / name
        seal = f"check_{group}_{name}"
        if (root / (seal + ".sha256")).exists():
            check_control(root, group, name, ph)
            continue
        if (root / (seal + ".json")).exists():
            steps = b.read_record(root / (seal + ".json"))[0]["steps"]
        else:
            if folder.exists():
                cells._archive_failed(folder)
            folder.mkdir(parents=True)
            _, steps = original.source_training(sample, geom, key, folder)
        require(steps == 368, "Missing updates")
        states = {}
        for epoch in geo.PRE:
            filename = f"pre{epoch:02d}.pt"
            expected = assess.strict_net(previous, key, record["artifacts"][filename], epoch)
            got = cells.load_state(folder / filename)
            states[filename] = b.digest(folder / filename)
            require(
                set(got) == set(expected.state_dict())
                and all(torch.equal(got[k], v) for k, v in expected.state_dict().items()),
                "Unmatched reference state",
            )
        b.seal(root, seal, dict(id=tag, protocol=ph, epochs=list(geo.PRE), steps=steps, states=states))
        print("Exact rank-two control", tag, steps, flush=True)


def check_control(root, group, name, ph):
    record, _ = b.read_seal(root, f"check_{group}_{name}")
    d = root / "checks" / str(group) / name
    require(
        record
        == dict(
            id=b.key(name, 13, 12, 42),
            protocol=ph,
            epochs=list(geo.PRE),
            steps=368,
            states={x: b.digest(d / x) for x in ("pre01.pt", "pre04.pt")},
        ),
        "Missing calibration",
    )


def checks(root, ph):
    for name in geo.MODELS:
        for group in (0, 1):
            check_control(root, group, name, ph)


def folder(root, rank, key):
    require(rank in RANKS, "Unexpected width")
    return geo.cell(root / f"r{rank}", "develop", key)


def read_fit(root, ph, rank, key, signed=None):
    d = folder(root, rank, key)
    receipt, rh = b.read_record(d / "done.json", signed)
    require(
        set(z.name for z in d.iterdir()) == set(geo.INNER_NAMES) | {"done.json"}
        and receipt["id"] == geo.identifier(key)
        and receipt["rank"] == rank
        and receipt["protocol"] == ph
        and receipt["updates"] == 368
        and receipt["params"] == geo.PARAMS[key.model] + 32 * (rank - 2)
        and b.valid_hash(receipt["initial"])
        and 0 <= receipt["initial_error"] <= 1e-5,
        "Incorrect training receipt",
    )
    files = receipt["artifacts"]
    require(
        set(files) == set(geo.INNER_NAMES) and all(b.digest(d / f) == h for f, h in files.items()),
        "Changed fit",
    )
    arrays = geo.read_arrays(d / "inner.npz", files["inner.npz"], SHAPES)
    require((arrays["epoch_mse"] >= 0).all(), "Negative MSE")
    return receipt, rh, arrays


def run_epochs(net, sample, geom, key, d):
    cfg = geo.CONFIG
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history = []
    updates = 0
    for epoch in range(1, max(geo.PRE) + 1):
        mse, n = original.epoch_step(net, opt, sample, geom, key, epoch)
        history.append(mse)
        updates += n
        if epoch in geo.PRE:
            cells.save_state(d / f"pre{epoch:02d}.pt", net)
    return np.asarray(history), updates


def fit(root, ph, rank, key, sample, geom, soda, sg, resume):
    cells._guard_writes(root, "develop")
    d = folder(root, rank, key)

    def verify():
        return read_fit(root, ph, rank, key)

    with cells._prepare_cell(d, resume, verify, root, "develop") as (work, _):
        if work is None:
            return
        net = expanded(key, rank)
        npar = b.param_count(net)
        require(
            npar == geo.PARAMS[key.model] + 32 * (rank - 2) and len(sample) == 2919,
            "Wrong model or input count",
        )
        init = signature(net)
        idx = cells.batch_indices(len(sample), 32, key.random_seed("geo", "order", 1))[0]
        with torch.no_grad():
            g = geom.take(torch.from_numpy(sample.member)[idx])
            x = sample.x[idx]
            error = float((net.eval()(x, g) - original.fresh(key).eval()(x, g)).abs().max())
        require(error <= 1e-5, "Different initial forecast")
        history, steps = run_epochs(net, sample, geom, key, work)
        require(steps == 368 and soda.labels.shape[1] == 72, "Bad schedule or source prefix")
        spans = [cells.extract_cell(soda, tuple(geo.SPLITS[k]), key) for k in ("inner_fit", "inner_val")]
        responses = []
        with torch.no_grad():
            for epoch in geo.PRE:
                net.load_state_dict(cells.load_state(work / f"pre{epoch:02d}.pt"), strict=True)
                net.eval()
                responses.append(
                    torch.cat([net(z.x, sg.take(torch.from_numpy(z.member))) for z in spans]).numpy()
                )
        io._atomic_save_npz(
            work / "inner.npz",
            dict(
                epoch_mse=history,
                forecast=np.stack(responses),
                truth=np.concatenate([v.y.numpy() for v in spans]),
            ),
        )
        rec = dict(
            id=geo.identifier(key),
            rank=rank,
            protocol=ph,
            updates=steps,
            params=npar,
            initial=init,
            initial_error=error,
            artifacts={k: b.digest(work / k) for k in geo.INNER_NAMES},
        )
        require(protocol(root) == ph, "Training input changed")
        cells._guard_writes(root, "develop")
        b.publish(work / "done.json", b.encode(rec))
        work.rename(d)
        verify()


def init_worker(root, previous, data, ph, resume):
    global _CTX
    original.configure()
    require(protocol(root) == ph, "Changed training definition")
    checks(root, ph)
    docs, digest = geo.protocol(previous)
    require(digest == BASELINE["protocol"], "Changed source")
    cmip = cells.load_verified_archive(data, docs, "CMIP5")
    soda = geo.inner_source(cells.load_verified_archive(data, docs, "SODA"))
    _CTX = (
        root,
        ph,
        cmip,
        grid.compile_grid(torch.from_numpy(cmip.wet)),
        soda,
        grid.compile_grid(torch.from_numpy(soda.wet)),
        resume,
    )


def worker(item):
    seed, season, lead = item
    root, ph, cmip, cg, soda, sg, resume = _CTX
    key = cells.CellKey("A", lead, season, seed)
    sample = cells.extract_cell(cmip, tuple(geo.SPLITS["CMIP5"]), key)
    for name in geo.MODELS:
        key = cells.CellKey(name, lead, season, seed)
        for rank in RANKS:
            start = time.monotonic()
            fit(root, ph, rank, key, sample, cg, soda, sg, resume)
            print(f"Verified r{rank}/{geo.identifier(key)} {time.monotonic() - start:.2f}s", flush=True)
    return item


def distribute(args, initializer, params, fn):
    resources(args.workers, os.environ)
    items = original.jobs(args.part, args.parts)
    for var in THREAD_VARS:
        os.environ[var] = "1"
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initializer,
        initargs=params,
    ) as pool:
        require(tuple(pool.map(fn, items, chunksize=1)) == items, "Incomplete partition")
    print("Complete", args.part, len(items), "groups")


def freeze(root, previous):
    ph = protocol(root)
    checks(root, ph)
    _, sel = reference(previous)
    index = {}
    seen = set()
    for rank in RANKS:
        assess.check_tree(root / f"r{rank}" / "dev")
    for task in b.tasks():
        key = cells.CellKey(*task)
        tag = geo.identifier(key)
        _, _, old = geo.inner_receipt(previous, key, BASELINE["protocol"], sel["development"][tag])
        for rank in RANKS:
            rec, h, arrays = read_fit(root, ph, rank, key)
            require(np.array_equal(arrays["truth"], old["truth"]), "Different evaluation targets")
            for f in ("pre01.pt", "pre04.pt"):
                sha = rec["artifacts"][f]
                require(sha not in seen, "Duplicate checkpoint")
                seen.add(sha)
            index[f"r{rank}/{tag}"] = h
    require(len(index) == 7920 and protocol(root) == ph, "Wrong frozen count")
    return b.seal(root, "selection", dict(protocol=ph, development=index, chosen=sel["chosen"]))


def batch_options(p):
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--resume", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("init", "control", "fit", "freeze"):
        q = sub.add_parser(stage)
        q.add_argument("--root", type=Path, required=True)
        q.add_argument("--previous", type=Path, required=True)
        if stage != "freeze":
            q.add_argument("--data", type=Path, required=True)
        if stage == "control":
            q.add_argument("--group", type=int, choices=(0, 1), required=True)
        if stage == "fit":
            q.add_argument("--protocol", required=True)
            batch_options(q)
    args = parser.parse_args()
    root, prior = args.root, args.previous
    if args.stage == "init":
        print("Protocol", setup(root, prior, args.data))
    elif args.stage == "control":
        control(root, prior, args.data, args.group)
    elif args.stage == "freeze":
        print("Frozen", freeze(root, prior))
    else:
        cells._guard_writes(root, "develop")
        distribute(args, init_worker, (root, prior, args.data, args.protocol, args.resume), worker)
        require(protocol(root) == args.protocol, "Changed training code")


if __name__ == "__main__":
    main()
