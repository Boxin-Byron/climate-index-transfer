"""Rebuild each pilot background map after removing consecutive target years."""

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
from ocean_geo import contract as geo, report as csv
from ocean_rank import evaluate as ev
from ocean_shift import drift, experiment as ex, profile, uncertainty
from scripts.cell_batch import resources, THREAD_VARS

SOURCES = (
    "ocean_shift/SENSITIVITY.md",
    "ocean_shift/omissions.py",
    *drift.CODE,
    "ocean_shift/uncertainty.py",
)
SHAPE = (36, 3, 5, 32, 12, 11)


def cases(y):
    require(y.shape == (38, 12) and np.isfinite(y).all(), "Incomplete target calendar")
    a, b = np.arange(15), np.arange(15, 38)

    def drop(ix, t):
        return np.delete(ix, np.s_[t : t + 3])

    def extreme(ix):
        return drop(ix, int(np.argmax([np.mean(y[ix[t : t + 3]] ** 2) for t in range(len(ix) - 2)])))

    yield a, b
    for t in range(13):
        yield drop(a, t), b
    for t in range(21):
        yield a, drop(b, t)
    yield extreme(a), extreme(b)


def endpoints(p, expected, n):
    for v, q in ((p[0, :n], expected[:n]), (p[-1, n:], expected[n:])):
        require(abs(v - q).max() <= 1e-5, "Unchanged forecast mismatch")
        v[:] = q
    return np.concatenate((p[:, :n].mean(1), p[:, n:].mean(1)))


@torch.no_grad()
def measure(job):
    season, lead = job
    previous, ref, lock, saved, truth, soda, geom = drift._CTX
    first = cells.CellKey("A", lead, season, 42)
    data = [cells.extract_cell(soda, tuple(geo.SPLITS[span]), first) for _, span in profile.PERIODS[1:]]
    x = np.concatenate([w.x.numpy() for w in data])
    y = truth[50:, :, 11]
    require(
        np.array_equal(np.concatenate([w.y.numpy() for w in data]), y[:, season - 1]), "Target mismatch"
    )
    nets = []
    for m, seed in itertools.product(geo.MODELS, geo.SEEDS):
        key = cells.CellKey(m, lead, season, seed)
        nets.append(ev.load_net(ref, previous, key, 4, ev.spec(ref, lock, key)["weights"][1]))
    anchor = saved[:, :, 50:, season - 1, lead - 2].reshape(15, 38)
    result = np.empty((36, 15, 32))
    masks = {}
    for case, (a, b) in enumerate(cases(y)):
        index = np.concatenate((a, b))
        batch = torch.from_numpy(np.concatenate(list(drift.hybrids(x[a], x[b], soda))))
        size = len(batch)
        if size not in masks:
            masks[size] = [geom.take(torch.zeros(len(u), dtype=torch.long)) for u in batch.split(32)]
        for i, net in enumerate(nets):
            forecast = torch.cat([net(u, g) for u, g in zip(batch.split(32), masks[size])])
            result[case, i] = endpoints(
                forecast.double().numpy().reshape(16, len(index)), anchor[i, index], len(a)
            )
    return job, result.reshape(SHAPE[:-2])


def tables(values, y):
    require(values.shape == SHAPE and np.isfinite(values).all(), "Incomplete omission grid")
    for k, (a, b) in enumerate(cases(y)):
        dy = y[b].mean() - y[a].mean()
        for j, m in enumerate(geo.MODELS):
            v = values[k, j].mean((0, 2, 3))
            change = v[-1] - v[0]
            yield dict(
                case=k,
                model=m,
                n_middle=len(a),
                n_late=len(b),
                forecast_change=change,
                target_change=dy,
                bias_change=change - dy,
                **dict(zip(drift.FACTORS, drift.decompose(v))),
            )


def run(args):
    resources(args.workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    root = args.root
    ticket = ex.ready(root)
    score = uncertainty.reviewed(root)[0]
    code = geo.hashes(SOURCES)
    doc, _ = base.read_seal(root, "drift")
    old = geo.read_arrays(
        root / "drift.npz", doc["archive"], dict(pred=(3, 5, 16, 103, 12, 22), truth=(88, 12, 22))
    )
    times = old["truth"][50:]
    require(np.array_equal(times, np.broadcast_to(times[:, :, :1], times.shape)), "Targets vary by lead")
    pilot = old["pred"][:, :, :, 65:, :, 11:]
    full = np.concatenate([pilot[:, :, :, :15].mean(3), pilot[:, :, :, 15:].mean(3)], axis=2)
    values = np.full(SHAPE, np.nan)
    jobs = list(itertools.product(geo.SEASONS, range(13, 24)))
    init = (root, args.previous, args.reference, args.data, profile.verified(root))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=drift.init,
        initargs=init,
    ) as pool:
        for i, (job, v) in enumerate(pool.map(measure, jobs)):
            require(job == jobs[i], "Wrong omission job")
            s, l = job
            values[..., s - 1, l - 13] = v
            if (i + 1) % 6 == 0:
                print("Rebuilt", i + 1, "of", len(jobs), flush=True)
    require(abs(values[0] - full).max() <= 1e-5, "Pilot not reproduced")
    rows = list(tables(values, times[:, :, 0]))
    require(
        len(rows) == 108
        and ex.ready(root) == ticket
        and uncertainty.reviewed(root)[0] == score
        and geo.hashes(SOURCES) == code,
        "Omission inputs changed",
    )
    drift.reference(args.previous, args.reference)
    f = io.BytesIO()
    np.savez(f, coalitions=values)
    archive = root / "omissions.npz"
    path = root / "omissions.csv"
    base.keep_or_publish(archive, f.getvalue())
    base.keep_or_publish(path, csv.csv_bytes(rows))
    return base.seal(
        root,
        "omissions",
        dict(
            version=1,
            drift_review=ticket,
            score_review=score,
            code=code,
            archive=base.digest(archive),
            files={path.name: base.digest(path)},
            rows=len(rows),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "reference", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    print("Omissions", run(parser.parse_args()))
