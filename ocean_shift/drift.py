"""Decompose the R4 period-mean drift with all 32 combinations of four maps and one distribution."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import itertools
from math import comb
import multiprocessing
import os
from pathlib import Path
import numpy as np
import torch

from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo, grid, report as output, skill
from ocean_rank import evaluate as ev, offsets, origin, train
from ocean_shift import profile
from scripts.cell_batch import resources, THREAD_VARS

CODE = (
    "ocean_shift/DIAGNOSIS.md",
    "ocean_shift/__init__.py",
    "ocean_shift/profile.py",
    "ocean_shift/drift.py",
    "ocean_rank/offsets.py",
    "ocean_rank/evaluate.py",
)
REFERENCE = "6d116a162f04f88a42f1f680e1b07ced428f931735760249fdb82bdbb87097c4"
FACTORS = ("mean", "pattern", "flanks", "outside", "variability")
BANDS = (*geo.BANDS, (2, 23), (2, 13), (12, 23), (19, 23))
TRANSITIONS = (("early-middle", slice(0, 50), slice(50, 65)), ("middle-late", slice(50, 65), slice(65, 88)))
_CTX = None


def reference(previous, ref):
    lock, index, h = offsets.context(ref, previous)
    doc, oh = base.read_seal(ref, "offsets")
    review, review_h = base.read_seal(ref, "offsets_review")
    require(
        review_h == REFERENCE
        and review["offsets"] == oh
        and doc["origin_review"] == h
        and doc["code"] == geo.hashes(offsets.CODE),
        "Wrong reference or changed definitions",
    )
    return lock, index, doc["archive"]


def targets(ref, sha):
    data = geo.read_arrays(
        ref / "offsets.npz",
        sha,
        dict(pred=(3, 3, 5, 4, 88, 12, 22), truth=(88, 12, 22), intercept=(3, 3, 5, 12, 22)),
    )
    return data["pred"][1, :, :, 3].copy(), data["truth"]


def parts(first, last, soda):
    wet = soda.wet[0]
    delta = (last.mean(0, dtype=float) - first.mean(0, dtype=float)) * wet
    e, p, z = profile.masks(soda.lat, soda.lon)
    w = e * wet * np.cos(np.deg2rad(soda.lat.astype(float)))[:, None]
    denom = w.sum((-2, -1), keepdims=True)
    require((denom > 0).all(), "Empty equatorial support")
    mean = ((delta * w).sum((-2, -1), keepdims=True) / denom) * e * wet
    maps = np.stack((mean, delta * e - mean, delta * p, delta * z))
    require(
        np.max(abs((maps[1] * w).sum((-2, -1)))) <= 1e-10 and np.max(abs(maps.sum(0) - delta)) <= 1e-10,
        "Period difference did not close",
    )
    return maps


def hybrids(first, last, soda):
    first, last = (np.where(soda.wet[0], v, 0.0) for v in (first, last))
    maps = parts(first, last, soda)
    shift = maps.sum(0)
    for k in range(16):
        d = sum((v for j, v in enumerate(maps) if k & (1 << j)), np.zeros_like(shift))
        yield np.concatenate((first + d, last + (d - shift))).astype(np.float32)


def init(root, previous, ref, data, expected):
    global _CTX
    train.original.configure()
    require(profile.verified(root) == expected, "Profile changed")
    lock, _, sha = reference(previous, ref)
    saved, truth = targets(ref, sha)
    soda = cells.load_verified_archive(data, lock.doc, "SODA")
    geom = grid.compile_grid(torch.from_numpy(soda.wet))
    _CTX = previous, ref, lock, saved, truth, soda, geom


@torch.no_grad()
def measure(job):
    season, lead = job
    previous, ref, lock, saved, truth, soda, geom = _CTX
    first = cells.CellKey("A", lead, season, 42)
    data = [cells.extract_cell(soda, tuple(geo.SPLITS[span]), first) for _, span in profile.PERIODS]
    x = np.concatenate([u.x.numpy() for u in data])
    y = np.concatenate([u.y.numpy() for u in data])
    require(np.array_equal(y, truth[:, season - 1, lead - 2]), "Targets changed")
    nets = []
    for model, seed in itertools.product(geo.MODELS, geo.SEEDS):
        key = cells.CellKey(model, lead, season, seed)
        net = ev.load_net(ref, previous, key, 4, ev.spec(ref, lock, key)["weights"][1])
        nets.append(net)
    pred = np.empty((15, 16, 103))
    normal = saved[:, :, :, season - 1, lead - 2].reshape(15, 88)
    start = 0
    for _, before, after in TRANSITIONS:
        a, b = x[before], x[after]
        n = len(a) + len(b)
        batches = [slice(j, min(j + 32, n)) for j in range(0, n, 32)]
        masks = [geom.take(torch.zeros(sl.stop - sl.start, dtype=torch.long)) for sl in batches]
        for k, z in enumerate(hybrids(a, b, soda)):
            inp = torch.from_numpy(z)
            for i, net in enumerate(nets):
                pred[i, k, start : start + n] = torch.cat(
                    [net(inp[sl], g) for sl, g in zip(batches, masks)]
                ).numpy()
        for code, span, part in (
            (0, before, slice(start, start + len(a))),
            (15, after, slice(start + len(a), start + n)),
        ):
            require(
                abs(pred[:, code, part] - normal[:, span]).max() <= 1e-5, "Unchanged network replay differs"
            )
            pred[:, code, part] = normal[:, span]
        start += n
    return job, pred.reshape(3, 5, 16, 103), y


def decompose(v):
    require(v.shape[0] == 32 and np.isfinite(v).all(), "Incomplete coalition values")
    contribution = np.zeros((5, *v.shape[1:]))
    for j in range(5):
        bit = 1 << j
        for k in range(32):
            if not k & bit:
                contribution[j] += (v[k + bit] - v[k]) / (5 * comb(4, bin(k).count("1")))
    require(abs(contribution.sum(0) - (v[-1] - v[0])).max() < 1e-10, "Drift attribution did not close")
    return contribution


def tables(arrays):
    raw, y = arrays["pred"], arrays["truth"]
    require(
        raw.shape == (3, 5, 16, 103, 12, 22)
        and y.shape == (88, 12, 22)
        and np.isfinite(y).all()
        and (y == y[:, :, :1]).all(),
        "Drift cube",
    )
    pred = raw.mean(1)
    rows = []
    pos = 0
    for label, a, b in TRANSITIONS:
        mid = pos + len(y[a])
        end = mid + len(y[b])
        dy = y[b].mean(0) - y[a].mean(0)
        for i, m in enumerate(geo.MODELS):
            v = np.concatenate([pred[i, :, s].mean(1) for s in (slice(pos, mid), slice(mid, end))])
            phi = decompose(v)
            change = v[-1] - v[0]
            stats = dict(
                before=v[0],
                after=v[-1],
                forecast_change=change,
                target_change=dy,
                bias_change=change - dy,
                **dict(zip(FACTORS, phi)),
                **{key + "_abs": abs(q) for key, q in zip(FACTORS, phi)},
            )
            for band in BANDS:
                for month in range(13):
                    use = (
                        origin.season_lead(month, band) if month else (slice(None), skill._band_slice(band))
                    )
                    rows.append(
                        dict(
                            transition=label,
                            model=m,
                            band=skill._band_name(band),
                            month=month,
                            n_cells=dy[use].size,
                            **{k: float(q[use].mean()) for k, q in stats.items()},
                        )
                    )
        pos = end
    return rows


def run(args):
    root = args.root
    resources(args.workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    ticket = profile.verified(root)
    code = geo.hashes(CODE)
    reference(args.previous, args.reference)
    pred = np.full((3, 5, 16, 103, 12, 22), np.nan)
    truth = np.full((88, 12, 22), np.nan)
    jobs = list(itertools.product(geo.SEASONS, geo.LEADS))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init,
        initargs=(root, args.previous, args.reference, args.data, ticket),
    ) as pool:
        for i, (job, x, y) in enumerate(pool.map(measure, jobs)):
            require(job == jobs[i], "Out of order")
            s, l = job
            pred[..., s - 1, l - 2] = x
            truth[:, s - 1, l - 2] = y
            if (i + 1) % 22 == 0:
                print("Measured", i + 1, "of", len(jobs), flush=True)
    arrays = dict(pred=pred, truth=truth)
    rows = tables(arrays)
    require(
        len(rows) == 546 and profile.verified(root) == ticket and geo.hashes(CODE) == code, "Changed inputs"
    )
    reference(args.previous, args.reference)
    f = io.BytesIO()
    np.savez(f, **arrays)
    base.keep_or_publish(root / "drift.npz", f.getvalue())
    base.keep_or_publish(root / "drift.csv", output.csv_bytes(rows))
    return base.seal(
        root,
        "drift",
        dict(
            version=1,
            profile_review=ticket,
            reference=REFERENCE,
            code=code,
            archive=base.digest(root / "drift.npz"),
            table=base.digest(root / "drift.csv"),
            rows=len(rows),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "reference", "data"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int, choices=range(1, 9))
    print("Drift", run(parser.parse_args()))
