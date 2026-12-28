"""Independent training and strictly inner-period selection inputs for the geographic models."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import itertools
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import torch

from ocean import train as io
from ocean_cell import contract as base, training as cell
from ocean_geo import contract as c, grid, models
from scripts.cell_batch import resources, THREAD_VARS

from ocean_cell.contract import require

_TASK_CONTEXT = None


def configure():
    io.configure_cpu(1)
    torch.use_deterministic_algorithms(True)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "Expected one CPU thread")


def jobs(part, parts):
    require(type(part) is int and type(parts) is int and 0 <= part < parts <= 1320, "Invalid batch index")
    # Pair the three architectures in each worker item. No model or optimizer is reused.
    all_jobs = tuple(itertools.product(c.SEEDS, c.SEASONS, c.LEADS))
    return all_jobs[part::parts]


def source_features(net, samples, geom, batch=32):
    net.eval()
    features = []
    original = []
    with torch.no_grad():
        for idx in cell.batch_indices(len(samples), batch):
            g = geom.take(torch.from_numpy(samples.member)[idx])
            x = samples.x[idx]
            h = net.features(*net.branches(x, g), g)
            f = net.readout(h).squeeze(-1)
            require(h.shape == (len(idx), 16) and f.shape == (len(idx),), "Invalid head shape")
            features.append(h.numpy().copy())
            original.append(f.numpy().copy())
    return np.concatenate(original).astype(np.float64), np.concatenate(features).astype(np.float64)


@dataclass(frozen=True)
class Correction:
    center: np.ndarray
    scale: np.ndarray
    theta: np.ndarray

    def standardized(self, z):
        x = np.asarray(z, dtype=np.float64) - self.center
        return np.divide(x, self.scale, out=np.zeros_like(x), where=self.scale > c.CONFIG["scale_floor"])

    def apply(self, base_pred, features):
        z = self.standardized(features)
        require(z.shape[-1] == 16 and z.shape[:-1] == np.shape(base_pred), "Invalid transfer features")
        return np.asarray(base_pred, dtype=np.float64) + z @ self.theta[:16] + self.theta[16]


def fit_correction(x, base_pred, y):
    """Fit all 17 residual coefficients with the source prediction as offset."""
    n = len(y)
    x = np.asarray(x, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64) - np.asarray(base_pred, dtype=np.float64)
    require(
        n > 1
        and x.shape == (n, 16)
        and target.shape == (n,)
        and np.isfinite(x).all()
        and np.isfinite(target).all(),
        "Bad fitted features",
    )
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    candidate = Correction(center, scale, np.zeros(17))
    z = np.c_[candidate.standardized(x), np.ones(n)]
    theta = np.linalg.solve(z.T @ z / n + c.CONFIG["ridge"] * np.eye(17), z.T @ target / n)
    require(np.isfinite(theta).all(), "Nonfinite readout")
    return Correction(center, scale, theta)


def epoch_step(net, opt, samples, geom, key, epoch):
    cfg = c.CONFIG
    net.train()
    order = key.random_seed("geo", "order", epoch)
    torch.manual_seed(key.random_seed("geo", "dropout", epoch))
    mse = 0.0
    n_updates = 0
    member = torch.from_numpy(samples.member)
    for idx in cell.batch_indices(len(samples), cfg["batch"], order):
        batch_grid = geom.take(member[idx])
        x, y = samples.x[idx], samples.y[idx]
        opt.zero_grad(set_to_none=True)
        prediction = net(x, batch_grid)
        require(prediction.shape == y.shape, "Expected one value per target")
        loss = torch.nn.functional.mse_loss(prediction, y)
        require(bool(torch.isfinite(loss)), "Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"], error_if_nonfinite=True)
        opt.step()
        n_updates += 1
        mse += float(loss.detach()) * len(idx)
    return mse / len(samples), n_updates


def fresh(key):
    torch.manual_seed(key.random_seed("geo", "init"))
    model = models.build(key.model)
    require(base.param_count(model) == c.PARAMS[key.model], "Parameter count differs")
    return model


def source_training(cmip, geom, key, folder):
    cfg = c.CONFIG
    net = fresh(key)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    update_count = 0
    history = []
    for epoch in range(1, max(c.PRE) + 1):
        mse, n = epoch_step(net, opt, cmip, geom, key, epoch)
        history.append(mse)
        update_count += n
        if epoch in c.PRE:
            cell.save_state(folder / f"pre{epoch:02d}.pt", net)
    return np.array(history), update_count


def inner_features(soda, geom, key, folder):
    require(soda.labels.shape[1] == c.SPLITS["inner_val"][1], "Only the inner SODA span is available")
    fit = cell.extract_cell(soda, tuple(c.SPLITS["inner_fit"]), key)
    val = cell.extract_cell(soda, tuple(c.SPLITS["inner_val"]), key)
    y = fit.y.numpy().astype(np.float64)
    r = {"truth": np.r_[y, val.y.numpy()]}
    fields = ("base", "features", "fit_pred", "pred", "center", "scale", "theta")
    stacked = {k: [] for k in fields}
    for epoch in c.PRE:
        net = fresh(key)
        net.load_state_dict(cell.load_state(folder / f"pre{epoch:02d}.pt"), strict=True)
        f0, z0 = source_features(net, fit, geom)
        adjustment = fit_correction(z0, f0, y)
        f1, z1 = source_features(net, val, geom)
        payload = (
            np.r_[f0, f1],
            np.vstack((z0, z1)),
            np.stack((f0, adjustment.apply(f0, z0))),
            np.stack((f1, adjustment.apply(f1, z1))),
            adjustment.center,
            adjustment.scale,
            adjustment.theta,
        )
        for name, item in zip(fields, payload):
            stacked[name].append(item)
    r.update({name: np.stack(items) for name, items in stacked.items()})
    return r


def train_one(root, ph, cmip, cmip_grid, soda, soda_grid, key, resume=False):
    cell._guard_writes(root, "develop")
    target = c.cell(root, "develop", key)

    def verify():
        return c.inner_receipt(root, key, ph)

    with cell._prepare_cell(target, resume, verify, root, "develop") as (folder, done):
        if folder is None:
            return False
        start = time.monotonic()
        source = cell.extract_cell(cmip, tuple(c.SPLITS["CMIP5"]), key)
        require(len(source) == 2919, "Missing CMIP5 training windows")
        history, updates = source_training(source, cmip_grid, key, folder)
        del source
        require(updates == 368, "Wrong update count")
        arrays = inner_features(soda, soda_grid, key, folder)
        io._atomic_save_npz(folder / "inner.npz", dict(arrays, epoch_mse=history))
        receipt = dict(
            id=c.identifier(key),
            stage="develop",
            params=c.PARAMS[key.model],
            protocol=ph,
            n_pre=2919,
            n_fit=50,
            n_val=15,
            updates=updates,
            elapsed=time.monotonic() - start,
            artifacts={k: base.digest(folder / k) for k in c.INNER_NAMES},
        )
        require(c.protocol(root)[1] == ph, "Changed protocol")
        cell._guard_writes(root, "develop")
        base.publish(folder / "done.json", base.encode(receipt))
        folder.rename(target)
        verify()
    return True


def initialize(root, data, expected, resume):
    global _TASK_CONTEXT
    configure()
    doc, ph = c.protocol(root)
    require(ph == expected, "Protocol changed at launch")
    cell._guard_writes(root, "develop")
    cmip = cell.load_verified_archive(data, doc, "CMIP5")
    soda = c.inner_source(cell.load_verified_archive(data, doc, "SODA"))
    grids = []
    for source in (cmip, soda):
        grids.append(grid.compile_grid(torch.from_numpy(source.wet)))
        for arr in (source.fields, source.labels, source.wet):
            arr.setflags(write=False)
    _TASK_CONTEXT = (root, ph, cmip, grids[0], soda, grids[1], resume)


def worker(item):
    root, ph, cmip, cg, soda, sg, resume = _TASK_CONTEXT
    seed, season, lead = item
    for name in c.MODELS:
        key = cell.CellKey(name, lead, season, seed)
        started = time.monotonic()
        changed = train_one(root, ph, cmip, cg, soda, sg, key, resume)
        tag = "trained" if changed else "kept"
        print(f"Verified {c.identifier(key)} {tag} {time.monotonic() - started:.3f}s", flush=True)
    return item


def launch(root, data, expected, workers, part, parts, resume):
    require(base.valid_hash(expected) and c.protocol(root)[1] == expected, "Protocol mismatch")
    cell._guard_writes(root, "develop")
    items = jobs(part, parts)
    resources(workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(root, data, expected, resume),
    ) as pool:
        finished = tuple(pool.map(worker, items, chunksize=1))
    require(finished == items and c.protocol(root)[1] == expected, "Incomplete run partition")
    print(f"Batch complete part={part} cells={3 * len(finished)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    launch(a.root, a.data, a.protocol, a.workers, a.part, a.parts, a.resume)


if __name__ == "__main__":
    main()
