"""Pack logically independent forecast jobs into a bounded single-node allocation.

The launcher never submits jobs. Submit one copy per chosen node, giving each a
disjoint interval of worker slots. Each worker keeps one read-only source archive
in memory and creates fresh models and optimizer states at every grid cell.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from ocean_cell import contract as c

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
MAX_LOCAL_WORKERS = 16


def shards(stage):
    if stage == "refit":
        return tuple((m, lead, seed) for m in c.MODELS for seed in c.SEEDS for lead in c.LEADS)
    if stage == "extra":
        return tuple((lead, seed) for seed in range(47, 82) for lead in c.LEADS)
    if stage == "copy":
        return ((2, 42), (13, 42), (23, 42))
    raise ValueError("Unknown cell phase")


def partition(stage, first, workers, total):
    work = shards(stage)
    c.require(all(type(k) is int for k in (first, workers, total)), "Worker coordinates must be integers")
    c.require(
        0 <= first and 1 <= workers <= MAX_LOCAL_WORKERS and first + workers <= total <= len(work),
        "Invalid worker interval",
    )
    return {i: work[i::total] for i in range(first, first + workers)}


def resources(workers, environ):
    c.require(1 <= workers <= MAX_LOCAL_WORKERS, "Local worker cap exceeded")
    c.require(bool(environ.get("SLURM_JOB_ID")), "Run inside a Slurm allocation")
    c.require(
        int(environ.get("SLURM_NNODES", "1")) == 1 and int(environ.get("SLURM_NTASKS", "1")) == 1,
        "One supervisor per node allocation",
    )
    c.require(workers <= int(environ.get("SLURM_CPUS_PER_TASK", "1")), "Allocation too small")
    if hasattr(os, "sched_getaffinity"):
        c.require(workers <= len(os.sched_getaffinity(0)), "Insufficient CPU affinity")


def inputs(root, expected):
    doc, ph = c.read_protocol(root)
    sel, sh = c.read_selection(root, ph)
    c.require(c.valid_hash(expected) and sh == expected, "Selected training schedule changed")
    c.require(
        c.digest(root / "dev_pretrain.csv") == sel["dev_pretrain_sha256"]
        and c.digest(c.REPO / "ocean_cell/select.py") == sel["selector_sha256"],
        "Development curve or selection source changed",
    )
    return doc, ph, sel, sh


def refit(root, data, jobs, verified, resume):
    from ocean_cell import training as t
    from ocean.train import configure_cpu
    import torch

    doc, ph, sel, sh = verified
    configure_cpu(1)
    torch.use_deterministic_algorithms(True)
    t._guard_writes(root, "refit")
    soda = t.load_verified_archive(data, doc, "SODA")
    for model, lead, seed in jobs:
        for season in c.SEASONS:
            key = t.CellKey(model, lead, season, seed)
            start = time.monotonic()
            t.train_refit_cell(root, doc, ph, sel, sh, key, soda, resume=resume)
            print(
                f"refit {c.key(model, lead, season, seed)} verified {time.monotonic() - start:.2f}s",
                flush=True,
            )


def worker(stage, slot, jobs, root, data, out, selection, lock, resume):
    tick = time.monotonic()
    print(f"Starting {stage} slot {slot} with {len(jobs)} shards", flush=True)
    verified = inputs(root, selection)
    if stage == "refit":
        refit(root, data, jobs, verified, resume)
    else:
        from scripts import cell_members as cm

        c.require(c.valid_hash(lock) and c.read_seal(out, "lock")[1] == lock, "Member lock changed")
        cm.train_many(root, out, data, jobs, threads=1, resume=resume)
        c.require(c.read_seal(out, "lock")[1] == lock, "Member lock changed")
    inputs(root, selection)
    print(
        f"Finished {stage} slot {slot} with {len(jobs)} shards in {time.monotonic() - tick:.2f}s",
        flush=True,
    )
    return len(jobs) * len(c.SEASONS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("refit", "copy", "extra"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--selection", required=True, help="Expected SHA-256 of signed model selection")
    p.add_argument("--lock", help="Expected SHA-256 of supplemental lock")
    p.add_argument("--first-slot", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--total-slots", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if not c.valid_hash(a.selection):
        p.error("Invalid selection hash")
    if a.stage == "refit" and (a.out is not None or a.lock is not None):
        p.error("Refits have no supplement")
    if a.stage != "refit" and (a.out is None or not c.valid_hash(a.lock)):
        p.error("Supplemental jobs require --out and --lock")
    plan = partition(a.stage, a.first_slot, a.workers, a.total_slots)
    resources(a.workers, os.environ)
    for key in THREAD_VARS:
        os.environ[key] = "1"
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        registered = [
            (
                jobs,
                pool.submit(
                    worker, a.stage, slot, jobs, a.root, a.data, a.out, a.selection, a.lock, a.resume
                ),
            )
            for slot, jobs in plan.items()
        ]
        for jobs, submitted in registered:
            c.require(submitted.result() == len(jobs) * len(c.SEASONS), "Unfinished worker")
    print(
        "Complete",
        a.stage,
        len(plan),
        "workers",
        sum(map(len, plan.values())) * len(c.SEASONS),
        "cells",
        flush=True,
    )


if __name__ == "__main__":
    main()
