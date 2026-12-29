"""Re-run a fixed sample of six paired fits and compare every saved tensor."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo
from ocean_rank import train as source
from ocean_shift import experiment as ex

CODE = ("ocean_shift/repeat.py",)


def compare(a, b, group, key, dh, sha):
    left, _, old = ex.receipt(a, group, key, dh, sha)
    right, rh, new = ex.receipt(b, group, key, dh)
    require(all(left[k] == right[k] for k in left if k != "files"), "Repeat metadata mismatch")
    require(all(np.array_equal(v, new[k]) for k, v in old.items()), "Training trace did not reproduce")
    for f in ex.files(group):
        if f.endswith(".pt"):
            u, v = (
                ex.prediction_state(ex.instantiate(key), ex.path_for(d, group, key) / f, rec["files"][f])
                for d, rec in ((a, left), (b, right))
            )
            require(source.signature(u) == source.signature(v), "Repeated tensor mismatch")
    return rh


def evidence(root, dh, index, sh):
    copies = {}
    for group in ex.SETS:
        for model in geo.MODELS:
            key = cells.CellKey(model, 13, 12, 42)
            tag = group + "/" + geo.identifier(key)
            copies[tag] = compare(root, root / "repeat", group, key, dh, index[tag])
    return dict(
        version=1,
        design=dh,
        selection=sh,
        code=geo.hashes(CODE),
        fits=21,
        states=42,
        receipts={tag: index[tag] for tag in copies},
        copies=copies,
    )


def initialize(root, previous, data):
    global _CTX
    _CTX = (root, *ex.selected(root), *ex.cmip(previous, data))


def rerun(item):
    root, dh, index, _, archive, geom = _CTX
    group, name = item
    key = cells.CellKey(name, 13, 12, 42)
    copy = root / "repeat"
    tag = group + "/" + geo.identifier(key)
    dest = ex.path_for(copy, group, key)

    def verify():
        compare(root, copy, group, key, dh, index[tag])

    with cells._prepare_cell(dest, True, verify, copy, "develop") as (work, _):
        if work is not None:
            sample = ex.source_sample(archive, key, group)
            ex.train_cell(work, group, key, dh, sample, geom, *ex.prepare(sample, key))
            work.rename(dest)
            verify()
    print("Reproduced", tag, flush=True)
    return tag


def run(args):
    import os, multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from scripts.cell_batch import resources, THREAD_VARS

    resources(args.workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    code = geo.hashes(CODE)
    dh, index, sh = ex.selected(args.root)
    items = [(group, m) for group in ex.SETS for m in geo.MODELS]
    require(
        not (args.root / "repeat").is_symlink() and not (args.root / "repeat_review.sha256").exists(),
        "Invalid or sealed repeat directory",
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(args.root, args.previous, args.data),
    ) as pool:
        tags = list(pool.map(rerun, items))
    require(
        len(set(tags)) == 6 and ex.selected(args.root)[2] == sh and code == geo.hashes(CODE),
        "Repeat coverage or definition changed",
    )
    return base.seal(args.root, "repeat_review", evidence(args.root, dh, index, sh))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "data"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 7), required=True)
    print("Repeat", run(parser.parse_args()))
