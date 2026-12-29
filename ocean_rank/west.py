"""Frozen within-region contrast. Its coefficients can never feed the primary forecasts."""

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
from ocean_geo import contract as geo, branch_stats as bs, grid, report as old, skill
from ocean_rank import evaluate as ev, probes, report, train
from ocean_rank.model import matrix
from scripts.cell_batch import resources, THREAD_VARS

SOURCES = (
    "ocean_rank/WEST.md",
    "ocean_rank/west.py",
    "ocean_rank/report.py",
    "ocean_geo/skill.py",
    "ocean_geo/branch_stats.py",
    "ocean_geo/report.py",
)
CHECKERS = (
    "validation/check_rank_west.py",
    "validation/replay_rank_west.py",
    "validation/check_rank_scores.py",
    "validation/check_geo_scores.py",
)
MODELS = ("basic", "plus", "bias", "bias_z", "raw")
PAIRS = ((1, 0), (3, 2), (0, 4), (2, 4), (1, 4))
BETA = (3, 3, 6, 4, 4, 12, 22)
_CTX = None


def weights(soda, geom):
    native = probes.patterns(soda)["west"].ravel()
    area = geom.common[0].numpy().ravel() * geom.area.double().numpy().ravel()
    member = geom.region_membership.numpy().reshape(8, -1)
    support = native != 0
    require(member[0, support].all() and not member[1:, support].any(), "Contrast overlaps another region")
    by_block = np.bincount(geom.block_index.numpy(), weights=area * native, minlength=302)
    total = geom.block_area[0].double().numpy()
    d = np.divide(by_block, total, out=np.zeros_like(by_block), where=total > 0)
    area = geom.region_block_area[0].double().numpy()
    sums = area.sum(1, keepdims=True)
    g = np.divide(area, sums, out=np.zeros_like(area), where=sums > 0)
    q = g[0] * d
    require(abs(g @ d).max() <= 1e-6 and q @ d > 0 and not g[1:, d != 0].any(), "Invalid hidden contrast")
    return np.stack((g[0], q))


@torch.no_grad()
def signals(net, sample, geom, pool):
    """Evaluate F, W and z in forecast units on the exact same token state."""
    require(not net.training and not np.any(sample.member), "Frozen SODA network required")
    rows = []
    for offset in range(0, len(sample), 32):
        sl = slice(offset, offset + 32)
        g = geom.take(torch.from_numpy(sample.member[sl]))
        local, second = net.branches(sample.x[sl], g)
        tokens = net.attention(net.temporal(local, second) * g.block_valid.unsqueeze(-1), g)
        f = net.readout(g.readout(net.location_projection(tokens)).flatten(1))[:, 0]
        moments = (pool @ tokens.double().numpy()) @ matrix(net)[0]
        rows.append(np.column_stack((f.numpy(), moments)))
    return np.concatenate(rows)


def initialize(root, previous, data, split, expected):
    global _CTX
    train.original.configure()
    lock, index, inputs = report.verified(root, previous)
    require(inputs == expected, "Different primary freeze")
    soda = cells.load_verified_archive(data, lock.doc, "SODA")
    if split == "fit":
        soda = geo.inner_source(soda)
    geom = grid.compile_grid(torch.from_numpy(soda.wet))
    _CTX = root, previous, lock, index, soda, geom, weights(soda, geom), split


def one(job):
    season, lead = job
    root, previous, lock, index, soda, geom, pool, split = _CTX
    sample = cells.extract_cell(
        soda, tuple(geo.SPLITS["outer_" + split]), cells.CellKey("A", lead, season, 42)
    )
    out = np.empty((3, 3, 5, len(sample), 3))
    for m, name in enumerate(geo.MODELS):
        for j, seed in enumerate(geo.SEEDS):
            key = cells.CellKey(name, lead, season, seed)
            spec = ev.spec(root, lock, key)
            for w, width in enumerate(ev.WIDTHS):
                net = ev.load_net(root, previous, key, width, spec["weights"][w])
                out[w, m, j] = signals(net, sample, geom, pool)
            if split == "val":
                a, _ = ev.read(root, key, spec, index[spec["id"]])
                require(
                    np.array_equal(sample.y.numpy(), a["truth"])
                    and abs(out[:, m, j, :, 0] - a["forecast"]).max() <= 1e-5,
                    "Primary forecast mismatch",
                )
    return job, out, sample.y.double().numpy()


def collect(root, previous, data, workers, split, inputs):
    resources(workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    n = {"fit": 70, "val": 23}[split]
    x = np.full((3, 3, 5, n, 3, 12, 22), np.nan)
    y = np.full((n, 12, 22), np.nan)
    jobs = list(itertools.product(geo.SEASONS, geo.LEADS))
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(root, previous, data, split, inputs),
    ) as pool:
        for n, (job, a, b) in enumerate(pool.map(one, jobs, chunksize=1)):
            require(jobs[n] == job, "Misplaced forecast")
            s, l = job
            x[..., s - 1, l - 2] = a
            y[:, s - 1, l - 2] = b
            if (n + 1) % 22 == 0:
                print("Verified", split, n + 1, "cells", flush=True)
    require(np.isfinite(x).all() and np.isfinite(y).all() and (y == y[..., :1]).all(), "Bad ensemble")
    return dict(x=x, truth=y)


def solve(x, y):
    """Return four fitted models in original units and the primary design diagnostics."""
    mu, sd = x.mean(0), x.std(0)
    inverse = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-6)
    design = np.column_stack((np.ones(len(y)), (x - mu) * inverse))
    beta = np.zeros((4, 4))
    ranks = []
    cond = []
    for i, cols in enumerate(([0, 1, 2], [0, 1, 2, 3], [0], [0, 3])):
        rhs = y if i < 2 else y - x[:, 0]
        if i == 0:
            rhs = np.column_stack((y, x[:, 2]))
        b, _, rank, s = np.linalg.lstsq(design[:, cols], rhs, rcond=1e-10)
        if i == 0:
            residual = x[:, 2] - design[:, cols] @ b[:, 1]
            b = b[:, 0]
        if i < 2:
            ranks.append(rank)
            cond.append(s[0] / s[rank - 1])
        beta[i, cols] = b
        beta[i, 1:] *= inverse
        beta[i, 0] -= mu @ beta[i, 1:]
        if i >= 2:
            beta[i, 1] += 1
    change = (beta[1, 0] - beta[0, 0]) + x @ (beta[1, 1:] - beta[0, 1:])
    return beta, (*ranks, *cond, sd[2], np.sqrt((residual**2).mean()), np.sqrt((change**2).mean()))


def means(x):
    require(len(x) == 5, "Five matched initializations required")
    return np.concatenate([x.mean(0, keepdims=True), (x.sum(0, keepdims=True) - x) / 4])


def fit(x, y):
    require(
        x.shape == (3, 3, 5, 70, 3, 12, 22)
        and y.shape == (70, 12, 22)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Wrong fitting sample",
    )
    beta = np.empty(BETA)
    design = np.empty((3, 3, 7, 12, 22))
    for k, m in itertools.product(range(3), repeat=2):
        for j, a in enumerate(means(x[k, m])):
            for s, l in np.ndindex(12, 22):
                b, info = solve(a[:, :, s, l], y[:, s, l])
                beta[k, m, j, :, :, s, l] = b
                if j == 0:
                    design[k, m, :, s, l] = info
    require(np.isfinite(beta).all() and np.isfinite(design).all(), "Nonfinite western probe")
    return beta, design


def predict(x, beta):
    a = means(x)
    y = beta[:, :, 0, None] + np.einsum("gvcij,gncij->gvnij", beta[:, :, 1:], a)
    return np.concatenate([y, a[:, None, :, 0]], axis=1)


def tables(train_data, val, draws=10000):
    beta, diagnostics = fit(train_data["x"], train_data["truth"])
    require(np.allclose(train_data["beta"], beta, rtol=1e-10, atol=1e-10), "Frozen coefficients differ")
    weights = bs._weights(bs.bootstrap_indices(draws))
    rows, design = [], []
    for k, width in enumerate(ev.WIDTHS):
        for m, name in enumerate(geo.MODELS):
            meta = dict(width=width, model=name)
            stored = train_data["beta"][k, m]
            pred = predict(val["x"][k, m], stored)
            truth = val["truth"]
            rmse = np.sqrt(((pred - truth) ** 2).mean(2))
            early = predict(train_data["x"][k, m], stored)[0]
            err = np.sqrt(((early - train_data["truth"]) ** 2).mean(1))
            require(
                (err[1] <= err[0] + 1e-9).all() and (err[3] <= err[2] + 1e-9).all(),
                "Nested fit increased RMSE",
            )
            score = [skill._metrics(f, truth) for f in pred[0]]
            boot = [skill._bootstrap_bands(f, truth, weights) for f in pred[0]]
            for a, b in PAIRS:
                change = bs._rmse(pred[0, a], pred[0, b])
                for band in bs.BANDS:
                    r = skill._comparison(a, b, band, score, boot, draws)
                    sl = skill._band_slice(band)
                    lo, hi = np.nan, np.nan
                    if (a, b) == (1, 0) and band == report.LONG:
                        lo, hi, _ = bs._interval(boot[a][band]["rmse"] - boot[b][band]["rmse"], 0.025 / 9)
                    leave = (rmse[1:, a, :, sl] - rmse[1:, b, :, sl]).mean((1, 2))
                    rows.append(
                        dict(
                            **meta,
                            variant=MODELS[a],
                            reference=MODELS[b],
                            band=r["band"],
                            n_cells=r["cell_total"],
                            fit_rmse=err[a, :, sl].mean(),
                            fit_ref_rmse=err[b, :, sl].mean(),
                            rmse=rmse[0, a, :, sl].mean(),
                            ref_rmse=rmse[0, b, :, sl].mean(),
                            r=score[a]["r"][:, sl].mean(),
                            ref_r=score[b]["r"][:, sl].mean(),
                            **{
                                v: r[v]
                                for v in (
                                    "delta_rmse",
                                    "delta_rmse_lo",
                                    "delta_rmse_hi",
                                    "delta_r",
                                    "delta_r_lo",
                                    "delta_r_hi",
                                )
                            },
                            family_lo=lo,
                            family_hi=hi,
                            change_rms=change[:, sl].mean(),
                            leave_one_min=leave.min(),
                            leave_one_max=leave.max(),
                            cell_wins=r["cell_wins"],
                            rmse_cell_wins=r["rmse_cell_wins"],
                        )
                    )
            for band in bs.BANDS:
                r, t, c, h, z, u, d = diagnostics[k, m, :, :, skill._band_slice(band)]
                design.append(
                    dict(
                        **meta,
                        band=skill._band_name(band),
                        n_cells=r.size,
                        rank_basic_min=int(r.min()),
                        rank_plus_min=int(t.min()),
                        rank_gain_cells=int((t > r).sum()),
                        condition_basic_max=c.max(),
                        condition_plus_max=h.max(),
                        z_sd=z.mean(),
                        z_residual_sd=u.mean(),
                        z_added_rms=d.mean(),
                    )
                )
    return rows, design


def archive(root, split, arrays):
    path = root / f"west_{split}.npz"
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    base.keep_or_publish(path, buf.getvalue())
    return base.digest(path)


def signed_fit(root, inputs, code):
    doc, fh = base.read_seal(root, "west_fit")
    require(doc == dict(version=1, inputs=inputs, sources=code, fit=doc["fit"]), "Changed western fit")
    data = geo.read_arrays(
        root / "west_fit.npz", doc["fit"], dict(x=(3, 3, 5, 70, 3, 12, 22), truth=(70, 12, 22), beta=BETA)
    )
    review, rh = base.read_seal(root, "west_fit_review")
    require(
        review["version"] == 1
        and review["west_fit"] == fh
        and review["code"] == geo.hashes(CHECKERS)
        and 0 <= review["max_abs"] <= 1e-5
        and 0 <= review["max_beta_scaled"] <= 1e-6
        and 0 <= review["max_fitted"] <= 1e-5,
        "Fit not independently verified",
    )
    return data, fh, rh


def run(args):
    root, previous = args.root, args.previous
    inputs = report.verified(root, previous)[2]
    code = geo.hashes(SOURCES)

    def check():
        require(
            report.verified(root, previous)[2] == inputs and geo.hashes(SOURCES) == code,
            "Primary forecast or probe changed",
        )

    if args.stage == "fit":
        require(not (root / "west_val.npz").exists(), "Assessment already started")
        data = collect(root, previous, args.data, args.workers, "fit", inputs)
        data["beta"], _ = fit(data["x"], data["truth"])
        check()
        return base.seal(
            root, "west_fit", dict(version=1, inputs=inputs, sources=code, fit=archive(root, "fit", data))
        )
    data, fh, rh = signed_fit(root, inputs, code)
    val = collect(root, previous, args.data, args.workers, "val", inputs)
    rows, design = tables(data, val)
    require(
        len(rows) == 180 and len(design) == 36 and signed_fit(root, inputs, code)[1:] == (fh, rh),
        "Changed fit or missing groups",
    )
    check()
    base.keep_or_publish(root / "west.csv", old.csv_bytes(rows))
    base.keep_or_publish(root / "west_design.csv", old.csv_bytes(design))
    return base.seal(
        root,
        "west",
        dict(
            version=1,
            west_fit=fh,
            west_fit_review=rh,
            val=archive(root, "val", val),
            table=base.digest(root / "west.csv"),
            design=base.digest(root / "west_design.csv"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "score"))
    for key in ("root", "previous", "data"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    args = p.parse_args()
    print("Western probe", args.stage, run(args))
