"""Frozen, within-checkpoint test of heat-state interactions with ocean features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import itertools
import multiprocessing
import os
from pathlib import Path
import numpy as np
import torch

from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import attribution, contract as geo, report as csv
from ocean_rank import evaluate as ev, train as rank
from ocean_shift import (
    coupling_stats as stats,
    experiment as ex,
    model,
    predict,
    profile,
    report,
    uncertainty,
)
from scripts.cell_batch import resources, THREAD_VARS

SOURCES = (
    "ocean_shift/COUPLING.md",
    "ocean_shift/coupling.py",
    "ocean_shift/coupling_stats.py",
    *uncertainty.SOURCES,
)
SHAPES = dict(joint=(88,), k=(88,), exchange=(38,), corners=(2, 4, 23), held=(3, 139))


def split(x, grid):
    d, m = model.split(x, grid)
    equator = grid.region_membership[:2].any(0)
    clean = torch.where(grid.wet[:, None], x, 0.0)
    u = torch.where(equator, 0.0, clean.double().mean(1, keepdim=True).float())
    t = d - u
    require(
        not u[..., equator].any()
        and abs(t[..., ~equator].mean(1)).max() < 1e-5
        and abs(m + u + t - clean).max() < 1e-5,
        "Nonconservative temperature split",
    )
    return clean, d, m, clean - u, t


def corners(pair, patterns):
    h, w = (torch.from_numpy(patterns[v]) for v in ("heat", "tilt"))
    samples = []
    for x in pair:
        for a, b in itertools.product((1, -1), repeat=2):
            v = x.clone()
            v[:, :, 1] = (v[:, :, 1].double() + attribution.HEAT * (a * h + b * w)).float()
            samples.append(v)
    return torch.cat(samples)


def inputs(c, group, key):
    if group == "members":
        data = cells.extract_cell(c.cmip, tuple(geo.SPLITS["CMIP5"]), key)
        idx = np.flatnonzero(np.isin(data.member, ex.HELD))
        require(np.array_equal(data.member[idx], np.repeat(ex.HELD, 139)), "Wrong held member order")
        members = torch.from_numpy(data.member[idx])
        _, d, _, mt, t = split(data.x[idx], c.cg.take(members))
        return (d, mt, t), c.cg, members
    x = torch.cat([cells.extract_cell(c.soda, tuple(geo.SPLITS[k]), key).x for _, k in profile.PERIODS])
    g = c.sg.take(torch.zeros(len(x), dtype=torch.long))
    clean, d, m, mt, t = split(x, g)
    # At fixed M and T the entire response of K to a static peripheral shift is in F(D).
    swapped = predict.exchange(clean, c.soda)[0]
    return (d, mt, t, clean, swapped - m[50:], corners((clean[65:], mt[65:]), c.patterns[0])), c.sg, None


def evaluate(net, prepared):
    xs, g, members = prepared
    values = [predict.batch(net, v, g, False, members) for v in xs]
    d, mt, t = values[:3]
    k = d + (mt - t)
    if members is not None:
        return dict(held=k.reshape(3, 139))
    joint, swapped, thermal = values[3:]
    return dict(joint=joint, k=k, exchange=swapped + (mt - t)[50:], corners=thermal.reshape(2, 4, 23))


def states(c, group, key):
    tag = geo.identifier(key)
    seal = c.index[group + "/" + tag]
    rec = ex.receipt(c.root, group, key, c.control["design"], seal)[0]
    net = ex.instantiate(key)
    require(rank.signature(net) == rec["initial"], "Wrong initialization")
    epoch = rank.target_epoch(key)
    for arm in ex.ARMS:
        if group == "main" and arm == "R":
            path = rank.folder(c.reference, 4, key) / f"pre{epoch:02d}.pt"
            sha = ev.spec(c.reference, c.prior, key)["weights"][1]
        else:
            path = ex.path_for(c.root, group, key) / f"{arm}{epoch}.pt"
            sha = rec["files"][path.name]
        yield ex.prediction_state(net, path, sha)


@torch.no_grad()
def run_cell(job):
    season, lead = job
    c = predict._CTX
    result = {}
    for group in ("main", "members"):
        if group == "members" and lead not in ex.PROBE:
            continue
        prepared = inputs(c, group, cells.CellKey("A", lead, season, 42))
        for i, m in enumerate(geo.MODELS):
            for seed_id, seed in enumerate(geo.SEEDS):
                key = cells.CellKey(m, lead, season, seed)
                for j, net in enumerate(states(c, group, key)):
                    for name, v in evaluate(net, prepared).items():
                        if name not in result:
                            result[name] = np.full((3, 4, 5, *SHAPES[name]), np.nan)
                        result[name][i, j, seed_id] = v
    return job, result


def collect(args):
    control = predict.frozen(args.root, args.previous, args.reference)[0]
    result = {k: np.full((3, 4, 5, *v, 12, 6 if k == "held" else 22), np.nan) for k, v in SHAPES.items()}
    jobs = list(itertools.product(geo.SEASONS, geo.LEADS))
    init = (args.root, args.previous, args.reference, args.data, control, False)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=predict.init,
        initargs=init,
    ) as pool:
        for i, (job, data) in enumerate(pool.map(run_cell, jobs)):
            require(job == jobs[i], "Unexpected job order")
            s, l = job
            for name, v in data.items():
                j = ex.PROBE.index(l) if name == "held" else l - 2
                result[name][..., s - 1, j] = v
            if (i + 1) % 12 == 0:
                print("Replayed", i + 1, "of", len(jobs), flush=True)
    require(all(np.isfinite(v).all() for v in result.values()), "Missing frozen network output")
    return result


def check(main, probe):
    for j, arm in enumerate(ex.ARMS):

        def get(name):
            return main[name][:, j]

        add = get("rest") + get("level") - get("null")[:, :, None]
        joint = probe["joint"][:, j]
        ref = add if "S" in arm else joint
        require(abs(ref - get("forecast")).max() <= 1e-5, "Anchor failed")
        if "S" in arm:
            new = probe["exchange"][:, j] - probe["k"][:, j, :, 50:]
            old = get("exchange")[:, :, 0] - ref[:, :, 50:]
            require(abs(new - old).max() <= 1e-5, "Changed additive static response")


def run(args):
    root = args.root
    resources(args.workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    ticket = uncertainty.reviewed(root)
    code = geo.hashes(SOURCES)
    main, inputs_signed = report.collect(root, args.previous, args.reference)
    require(inputs_signed == ticket[1], "Unverified original forecasts")
    result = collect(args)
    check(main, result)
    rows = stats.tables(main, result)
    require(
        uncertainty.reviewed(root) == ticket
        and geo.hashes(SOURCES) == code
        and report.verified(root, args.previous, args.reference)[3] == inputs_signed,
        "Frozen inputs changed",
    )
    f = io.BytesIO()
    np.savez(f, **result)
    archive = root / "coupling.npz"
    base.keep_or_publish(archive, f.getvalue())
    files = {}
    for name, table in rows.items():
        path = root / (name + ".csv")
        base.keep_or_publish(path, csv.csv_bytes(table))
        files[path.name] = base.digest(path)
    return base.seal(
        root,
        "coupling",
        dict(
            version=1,
            score_review=ticket[0],
            code=code,
            archive=base.digest(archive),
            rows=stats.COUNTS,
            files=files,
            states=20160,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    print("Interaction check", run(parser.parse_args()))
