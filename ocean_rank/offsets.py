"""Decompose changes in squared mean error on the already locked forecast grid."""

from __future__ import annotations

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
from ocean_geo import contract as geo, grid, report as output, skill
from ocean_rank import evaluate as ev, origin, report, train
from scripts.cell_batch import resources, THREAD_VARS

CODE = (
    "ocean_rank/OFFSETS.md",
    "ocean_rank/offsets.py",
    "ocean_rank/origin.py",
    "ocean_rank/report.py",
    "ocean_geo/report.py",
)
PERIODS = (("1875-1924", slice(50)), ("1930-1944", slice(50, 65)), ("1950-1972", slice(65, 88)))
_CTX = None


def context(root, previous):
    from validation.check_rank_origin import DEPENDENCIES

    lock, outer, primary = report.verified(root, previous)
    observed = origin.inputs(root, primary)
    doc, h = base.read_seal(root, "origin")
    review, oh = base.read_seal(root, "origin_review")
    require(
        doc
        == dict(
            version=1,
            **observed,
            code=geo.hashes(origin.CODE),
            rows=864,
            csv=base.digest(root / "origin.csv"),
        )
        and review
        == dict(
            version=1,
            origin=h,
            checker=base.digest(base.REPO / "validation/check_rank_origin.py"),
            rows=864,
            draws=10000,
            dependencies=geo.hashes(DEPENDENCIES),
        ),
        "Incomplete calendar audit",
    )
    return lock, outer, oh


def init(root, previous, data, ticket):
    global _CTX
    train.original.configure()
    lock, outer, h = context(root, previous)
    require(h == ticket, "Prior evidence changed")
    soda = cells.load_verified_archive(data, lock.doc, "SODA")
    geom = grid.compile_grid(torch.from_numpy(soda.wet))
    _CTX = root, previous, lock, outer, soda, geom


@torch.no_grad()
def response(net, x, geom):
    require(not net.training and len(x) == 88 and len(geom.wet) == 1, "Expected a frozen SODA network")
    out = np.empty((4, len(x)))
    for start in range(0, len(x), 32):
        sl = slice(start, start + 32)
        pair = x[sl]
        g = geom.take(torch.zeros(len(pair), dtype=torch.long))
        for k, mask in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            simulated = pair * pair.new_tensor(mask)[None, None, :, None, None]
            out[k, sl] = net(simulated, g).double().numpy()
    require(np.isfinite(out).all() and np.ptp(out[0]) <= 1e-5, "Nonconstant null response")
    return out


def measure(job):
    season, lead = job
    root, previous, lock, index, soda, geom = _CTX
    ref = cells.CellKey("A", lead, season, 42)
    spans = [
        cells.extract_cell(soda, tuple(geo.SPLITS[k]), ref) for k in ("inner_fit", "inner_val", "outer_val")
    ]
    x = torch.cat([v.x for v in spans])
    y = torch.cat([v.y for v in spans]).double().numpy()
    pred = np.empty((3, 3, 5, 4, len(y)))
    bias = np.empty((3, 3, 5))
    for i, name in enumerate(geo.MODELS):
        for j, seed in enumerate(geo.SEEDS):
            key = cells.CellKey(name, lead, season, seed)
            spec = ev.spec(root, lock, key)
            tag = spec["id"]
            outer, _ = ev.read(root, key, spec, index[tag])
            epoch = geo.PRE.index(spec["epoch"])
            for k, w in enumerate(ev.WIDTHS):
                if w == 2:
                    inner = geo.inner_receipt(
                        previous, key, train.BASELINE["protocol"], lock.heads[tag]["origin"]
                    )[2]
                    first = inner["base"][epoch]
                else:
                    inner = train.read_fit(
                        root, lock.control["protocol"], w, key, lock.index[f"r{w}/{tag}"]
                    )[2]
                    first = inner["forecast"][epoch]
                require(np.array_equal(y, np.r_[inner["truth"], outer["truth"]]), "Target mismatch")
                net = ev.load_net(root, previous, key, w, spec["weights"][k])
                bias[k, i, j] = net.readout.bias.item()
                raw = response(net, x, geom)
                saved = np.r_[first, outer["forecast"][k]]
                require(abs(raw[3] - saved).max() <= 1e-5, "Full response does not replay")
                # Use the sealed values, including their original floating point rounding.
                raw[3] = saved
                pred[k, i, j] = raw
    return job, pred, bias, y


def collect(args, ticket):
    resources(args.workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    pred = np.full((3, 3, 5, 4, 88, 12, 22), np.nan)
    intercept = np.full((3, 3, 5, 12, 22), np.nan)
    y = np.full((88, 12, 22), np.nan)
    jobs = list(itertools.product(geo.SEASONS, geo.LEADS))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init,
        initargs=(args.root, args.previous, args.data, ticket),
    ) as workers:
        for i, (job, p, b, z) in enumerate(workers.map(measure, jobs)):
            require(job == jobs[i], "Unexpected cell")
            s, l = job
            pred[..., s - 1, l - 2] = p
            intercept[..., s - 1, l - 2] = b
            y[:, s - 1, l - 2] = z
            if (i + 1) % 22 == 0:
                print("Verified", i + 1, "cells", flush=True)
    return dict(pred=pred, intercept=intercept, truth=y)


def tables(arrays):
    require(
        arrays["pred"].shape == (3, 3, 5, 4, 88, 12, 22)
        and arrays["intercept"].shape == (3, 3, 5, 12, 22)
        and all(np.isfinite(v).all() for v in arrays.values()),
        "Missing responses",
    )
    pred = arrays["pred"].mean(2)
    intercept = arrays["intercept"].mean(2)
    y = arrays["truth"]
    require(
        y.shape == (88, 12, 22)
        and (y == y[:, :, :1]).all()
        and np.ptp(arrays["pred"][:, :, :, 0], axis=3).max() <= 1e-5,
        "Invalid responses",
    )
    rows = []
    for period, span in PERIODS:
        target = y[span].mean(0)
        for i, m in enumerate(geo.MODELS):
            null, s, t, full = pred[:, i, :, span].mean(2).transpose(1, 0, 2, 3)
            interaction = full - s - t + null
            bias = full - target
            components = dict(null=null, sst=s - null + interaction / 2, t300=t - null + interaction / 2)
            cost = {k + "_cost": (v - v[:1]) * (bias + bias[:1]) for k, v in components.items()}
            change = bias**2 - bias[:1] ** 2
            require(
                abs(sum(components.values()) - full).max() < 1e-10
                and abs(sum(cost.values()) - change).max() < 1e-10,
                "Contribution identity does not close",
            )
            stats = dict(
                intercept=intercept[:, i],
                null=null,
                sst_only=s,
                t300_only=t,
                full=full,
                truth=np.broadcast_to(target, bias.shape),
                sst=components["sst"],
                t300=components["t300"],
                interaction=interaction,
                mean_abs_interaction=abs(interaction),
                bias=bias,
                bias2=bias**2,
                delta_bias2=change,
                **cost,
            )
            for k, w in enumerate(ev.WIDTHS):
                for band in origin.BANDS:
                    for month in range(13):
                        selection = (
                            origin.season_lead(month, band)
                            if month
                            else (slice(None), skill._band_slice(band))
                        )
                        rows.append(
                            dict(
                                period=period,
                                model=m,
                                width=w,
                                band=skill._band_name(band),
                                month=month,
                                years=len(y[span]),
                                n_cells=target[selection].size,
                                **{field: float(v[k][selection].mean()) for field, v in stats.items()},
                            )
                        )
    return rows


def run(args):
    root = args.root
    code = geo.hashes(CODE)
    ticket = context(root, args.previous)[2]
    arrays = collect(args, ticket)
    rows = tables(arrays)
    require(
        len(rows) == 1404 and code == geo.hashes(CODE) and context(root, args.previous)[2] == ticket,
        "Changed input",
    )
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    base.keep_or_publish(root / "offsets.npz", buf.getvalue())
    base.keep_or_publish(root / "offsets.csv", output.csv_bytes(rows))
    return base.seal(
        root,
        "offsets",
        dict(
            version=1,
            origin_review=ticket,
            code=code,
            rows=len(rows),
            archive=base.digest(root / "offsets.npz"),
            table=base.digest(root / "offsets.csv"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    print("Offsets", run(parser.parse_args()))
