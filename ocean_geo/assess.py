"""Fit the selected small correction on 70 years, freeze, then audit the 23 development years."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import io
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import torch

from ocean import train as io_train
from ocean_cell import contract as base, training as t
from ocean_cell.contract import require
from ocean_geo import attribution as a, contract as c, grid, models, train
from ocean_geo.select import read_selection
from scripts.cell_batch import resources, THREAD_VARS


OUTER_CODE = (
    "ocean_geo/assess.py",
    "ocean_geo/attribution.py",
    "ocean_geo/select.py",
    "validation/replay_geo_inner.py",
    "ocean/perturb.py",
)
HEAD_SHAPES = {
    "truth": (70,),
    "source": (70,),
    "features": (70, 16),
    "center": (16,),
    "scale": (16,),
    "theta": (17,),
    "fit_pred": (70,),
}
FORECAST_SHAPES = {
    "truth": (23,),
    "source": (23,),
    "features": (23, 16),
    "forecast": (23,),
    "persistence": (23,),
    "interventions": (8, 4, 23),
    "thermal": (4, 23),
    "projection_ss": (2, 2),
}
_CTX = None


def signed_inner(root):
    doc, ph = c.protocol(root)
    selection, sh = read_selection(root, ph)
    evidence, eh = base.read_seal(root, "inner_review")
    expected = dict(
        version=1,
        protocol_sha256=ph,
        selection_sha256=sh,
        states=7920,
        rows=36,
        learning=12,
        checker_sha256=base.digest(base.REPO / "validation/replay_geo_inner.py"),
    )
    require(
        set(evidence) == set(expected) | {"max_abs"}
        and all(base.encode(evidence.get(k)) == base.encode(v) for k, v in expected.items())
        and type(evidence["max_abs"]) in (float, int)
        and 0 <= evidence["max_abs"] <= 1e-4,
        "Inner review missing or inconsistent",
    )
    return doc, selection, dict(protocol=ph, selection=sh, inner_review=eh, code=c.hashes(OUTER_CODE))


def schedule(selection, key):
    tag = next(f"{lo}-{hi}" for lo, hi in c.BANDS if lo <= key.lead <= hi)
    return selection["chosen"][key.model][tag]


def strict_net(root, key, sha, epoch):
    path = c.cell(root, "develop", key) / f"pre{epoch:02d}.pt"
    weights = torch.load(io.BytesIO(base.checked_bytes(path, sha)), map_location="cpu", weights_only=True)
    net = models.build(key.model)
    template = net.state_dict()
    require(
        set(weights) == set(template) and base.param_count(net) == c.PARAMS[key.model], "Unexpected network"
    )
    for k, tensor in weights.items():
        w = template[k]
        require(
            tensor.shape == w.shape and tensor.dtype == w.dtype and bool(torch.isfinite(tensor).all()),
            "Invalid state tensor",
        )
    net.load_state_dict(weights, strict=True)
    return net.eval()


def original_entry(root, key, selection, meta):
    token = c.identifier(key)
    sha = selection["development"][token]
    receipt, _, _ = c.inner_receipt(root, key, meta["protocol"], sha)
    choice = schedule(selection, key)
    weight = receipt["artifacts"]["pre%02d.pt" % choice["pre_epoch"]]
    return dict(id=token, origin=sha, pre_sha256=weight, **choice)


def refit_arrays(net, fit, geom, mode):
    require(len(fit) == 70 and mode in c.MODES, "Expected a locked fit on 70 years")
    source, x = train.source_features(net, fit, geom)
    y = fit.y.numpy().astype(np.float64)
    if mode == "ridge":
        adj = train.fit_correction(x, source, y)
    else:
        adj = train.Correction(x.mean(0), x.std(0), np.zeros(17))
    return dict(
        truth=y,
        source=source,
        features=x,
        center=adj.center,
        scale=adj.scale,
        theta=adj.theta,
        fit_pred=adj.apply(source, x),
    )


def validate_head(head, mode):
    z = head["features"]
    require(
        all(
            np.allclose(calc, head[k], atol=1e-10, rtol=0)
            for k, calc in (("center", z.mean(0)), ("scale", z.std(0)))
        ),
        "Invalid fitting statistics",
    )
    adj = train.Correction(head["center"], head["scale"], head["theta"])
    pred = adj.apply(head["source"], z)
    require(np.allclose(pred, head["fit_pred"], atol=1e-8, rtol=0), "Mismatched correction predictions")
    if mode == "ridge":
        design = np.c_[adj.standardized(z), np.ones(len(z))]
        need = design.T @ (pred - head["truth"]) / len(z) + c.CONFIG["ridge"] * adj.theta
        require(np.max(np.abs(need)) < 1e-8, "Wrong optimality condition")
    else:
        require(mode == "source" and not np.any(adj.theta), "Unexpected source adaptation")
    return adj


def read_head(root, key, metadata, expected, signed=None):
    receipt, rh = c.check(root, "refit", key, metadata["protocol"], ("head.npz",), signed)
    require(receipt["control"] == metadata and receipt["input"] == expected, "Unexpected selected state")
    fsha = receipt["artifacts"]["head.npz"]
    data = c.read_arrays(c.cell(root, "refit", key) / "head.npz", fsha, HEAD_SHAPES)
    adj = validate_head(data, expected["mode"])
    return data, adj, dict(done=rh, head=fsha, **expected)


def fit_one(root, key, selection, meta, soda, geom, resume=False):
    require(soda.labels.shape == (1, 72, 12), "Fitting worker cannot handle the later years")
    destination = c.cell(root, "refit", key)
    expected = original_entry(root, key, selection, meta)

    def verify():
        return read_head(root, key, meta, expected)

    with t._prepare_cell(destination, resume, verify, root, "refit") as (folder, done):
        if folder is None:
            return False
        sample = t.extract_cell(soda, tuple(c.SPLITS["outer_fit"]), key)
        net = strict_net(root, key, expected["pre_sha256"], expected["pre_epoch"])
        arrays = refit_arrays(net, sample, geom, expected["mode"])
        validate_head(arrays, expected["mode"])
        io_train._atomic_save_npz(folder / "head.npz", arrays)
        receipt = dict(
            stage="refit",
            protocol=meta["protocol"],
            id=c.identifier(key),
            params=c.PARAMS[key.model],
            control=meta,
            input=expected,
            artifacts={"head.npz": base.digest(folder / "head.npz")},
        )
        base.publish(folder / "done.json", base.encode(receipt))
        t._guard_writes(root, "refit")
        folder.rename(destination)
        verify()
    return True


def check_tree(path):
    """The top-level membership is exactly the registered 3960 cells."""
    import re

    def dirs(p, names, sidecars=False):
        require(p.is_dir() and not p.is_symlink(), "Invalid directory")
        children = list(p.iterdir())
        found = set()
        for q in children:
            require(not q.is_symlink(), "Linked path")
            if q.is_dir() and q.name in names:
                found.add(q.name)
            elif sidecars and q.is_file() and re.fullmatch(r"\.4[2-6]\.lock", q.name):
                continue
            elif sidecars and q.is_dir() and re.fullmatch(r"\.4[2-6](?:\.work)?\.failed\.\d+", q.name):
                continue
            else:
                raise ValueError("Unexpected worker path or uncommitted cell")
        require(found == set(names), "Missing registered tasks")

    dirs(path, set(c.MODELS))
    for m in c.MODELS:
        dirs(path / m, {f"L{i:02d}" for i in c.LEADS})
        for lead in c.LEADS:
            d = path / m / f"L{lead:02d}"
            dirs(d, {f"S{i:02d}" for i in c.SEASONS})
            for season in c.SEASONS:
                dirs(d / f"S{season:02d}", {str(i) for i in c.SEEDS}, True)


def freeze(root):
    _, selection, meta = signed_inner(root)
    require(not (root / "outer").exists(), "Outer assessment already started")
    check_tree(root / "refit")
    heads = {}
    for task in base.tasks():
        key = t.CellKey(*task)
        entry = original_entry(root, key, selection, meta)
        _, _, heads[c.identifier(key)] = read_head(root, key, meta, entry)
    require(
        len(heads) == len({v["pre_sha256"] for v in heads.values()}) == 3960, "Duplicated or missing models"
    )
    require(signed_inner(root)[2] == meta, "Changed sources during freeze")
    return base.seal(root, "freeze", dict(version=1, control=meta, heads=heads))


def read_freeze(root, meta):
    doc, fh = base.read_seal(root, "freeze")
    require(
        doc["control"] == meta
        and doc["version"] == 1
        and set(doc["heads"]) == {base.key(*task) for task in base.tasks()},
        "Invalid freeze",
    )
    return doc, fh


def results_dir(root, key):
    path = root
    for token in ("outer", *c.identifier(key).split("/")):
        path = path / token
        require(not path.is_symlink(), "Linked results")
    return path


def read_result(root, key, fh, head, expected=None):
    d = results_dir(root, key)
    require({x.name for x in d.iterdir()} == {"predictions.npz", "done.json"}, "Unexpected prediction file")
    receipt, rh = base.read_record(d / "done.json", expected)
    require(
        receipt["freeze"] == fh and receipt["id"] == c.identifier(key) and receipt["head"] == head,
        "Incorrect forecast receipt",
    )
    sha = receipt["predictions"]
    arrays = c.read_arrays(d / "predictions.npz", sha, FORECAST_SHAPES)
    require((arrays["projection_ss"] >= 0).all(), "Negative projection residual sum")
    trained = c.read_arrays(c.cell(root, "refit", key) / "head.npz", head["head"], HEAD_SHAPES)
    correction = validate_head(trained, head["mode"])
    require(
        np.allclose(
            correction.apply(arrays["source"], arrays["features"]), arrays["forecast"], rtol=0, atol=1e-8
        ),
        "Frozen correction was not applied to outer features",
    )
    if head["mode"] == "source":
        require(np.array_equal(arrays["source"], arrays["forecast"]), "Source forecast changed")
    return arrays, rh


def close_forecasts(root):
    _, _, meta = signed_inner(root)
    frozen, fh = read_freeze(root, meta)
    check_tree(root / "outer")
    index = {}
    for task in base.tasks():
        key = t.CellKey(*task)
        token = c.identifier(key)
        _, index[token] = read_result(root, key, fh, frozen["heads"][token])
    require(read_freeze(root, signed_inner(root)[2])[1] == fh, "Frozen inputs changed")
    return base.seal(
        root,
        "forecasts",
        dict(
            version=1,
            control=meta,
            freeze=fh,
            outer=index,
            paths=list(a.PATHS),
            shifts=list(a.SHIFTS),
            thermal=list(a.THERMAL),
            projection_ridge=a.PROJECTION_RIDGE,
            heat=a.HEAT,
        ),
    )


def validate_fit_input(net, fit_pair, geom, fit, head):
    require(np.array_equal(fit.y.numpy(), head["truth"]), "Changed fit labels")
    g = geom.take(torch.from_numpy(fit.member))
    z = net.features(*fit_pair, g)
    x = z.numpy().astype(np.float64)
    f = net.readout(z).squeeze(-1).numpy().astype(np.float64)
    require(
        np.max(abs(x - head["features"])) <= 1e-4 and np.max(abs(f - head["source"])) <= 1e-4,
        "Frozen feature mismatch",
    )


@torch.no_grad()
def measure(net, geom, fit, sample, head, correction, proxies):
    require(len(sample) == 23 and len(fit) == 70 and not net.training, "Frozen outer data required")
    net.eval()
    fit_pair = a.paired_inputs(net, fit, geom)
    validate_fit_input(net, fit_pair, geom, fit, head)
    g = geom.take(torch.from_numpy(sample.member))
    pair = net.branches(sample.x, g)
    z = net.features(*pair, g)
    f0 = net.readout(z).squeeze(-1).numpy().astype(np.float64)
    z = z.numpy().astype(np.float64)
    controlled, quality = a.diagnostics(net, fit_pair, pair, g, correction)
    patterns, weight = proxies
    thermal = a.controlled_temperature(net, sample.x, g, patterns, correction)
    last = sample.x[:, -1, 0].numpy().astype(np.float64)
    persistent = np.sum(last * weight, axis=(1, 2))
    return dict(
        source=f0,
        truth=sample.y.numpy().astype(np.float64),
        features=z,
        forecast=correction.apply(f0, z),
        persistence=persistent,
        interventions=controlled,
        projection_ss=quality,
        thermal=thermal,
    )


def ensure_open(root):
    for suffix in ("json", "sha256"):
        p = root / ("forecasts." + suffix)
        require(not p.exists() and not p.is_symlink(), "Development assessment is already closed")


def assess_one(root, key, selection, meta, frozen, fh, soda, geom, proxies, resume=False):
    ensure_open(root)
    token = c.identifier(key)
    destination = results_dir(root, key)
    entry = frozen["heads"][token]

    def check():
        return read_result(root, key, fh, entry)

    with t._prepare_cell(destination, resume, check, root, "outer") as (folder, done):
        if folder is None:
            return False
        expected = {k: entry[k] for k in ("id", "origin", "pre_sha256", "pre_epoch", "mode")}
        require(
            expected["id"] == token
            and expected["origin"] == selection["development"][token]
            and all(expected[k] == v for k, v in schedule(selection, key).items()),
            "Schedule mismatch",
        )
        head, adj, readback = read_head(root, key, meta, expected, entry["done"])
        require(readback == entry, "Frozen fit changed")
        net = strict_net(root, key, entry["pre_sha256"], entry["pre_epoch"])
        fit = t.extract_cell(soda, tuple(c.SPLITS["outer_fit"]), key)
        val = t.extract_cell(soda, tuple(c.SPLITS["outer_val"]), key)
        arrays = measure(net, geom, fit, val, head, adj, proxies)
        io_train._atomic_save_npz(folder / "predictions.npz", arrays)
        receipt = dict(freeze=fh, id=token, head=entry, predictions=base.digest(folder / "predictions.npz"))
        base.publish(folder / "done.json", base.encode(receipt))
        ensure_open(root)
        folder.rename(destination)
        check()
    return True


@dataclass
class Context:
    root: Path
    stage: str
    selection: dict
    control: dict
    soda: object
    geom: object
    resume: bool
    frozen: object = None
    fh: object = None
    proxies: object = None


def initialize(root, data, stage, expected, freeze_sha, resume):
    global _CTX
    train.configure()
    doc, selection, meta = signed_inner(root)
    require(meta["selection"] == expected, "Selection changed at launch")
    if stage == "refit":
        t._guard_writes(root, "refit")
    else:
        ensure_open(root)
        frozen, fh = read_freeze(root, meta)
        require(fh == freeze_sha, "Freeze changed at launch")
    soda = t.load_verified_archive(data, doc, "SODA")
    if stage == "refit":
        soda = c.inner_source(soda)
    geom = grid.compile_grid(torch.from_numpy(soda.wet))
    for x in (soda.fields, soda.labels, soda.wet):
        x.setflags(write=False)
    _CTX = Context(root, stage, selection, meta, soda, geom, resume)
    if stage == "predict":
        _CTX.frozen, _CTX.fh = frozen, fh
        _CTX.proxies = a.thermal_patterns(soda)


def worker(item):
    seed, season, lead = item
    d = _CTX
    for name in c.MODELS:
        key = t.CellKey(name, lead, season, seed)
        started = time.monotonic()
        args = (d.root, key, d.selection, d.control)
        if d.stage == "refit":
            changed = fit_one(*args, d.soda, d.geom, d.resume)
        else:
            changed = assess_one(*args, d.frozen, d.fh, d.soda, d.geom, d.proxies, d.resume)
        status = d.stage if changed else "kept"
        print(f"Verified {c.identifier(key)} {status} {time.monotonic() - started:.3f}s", flush=True)
    return item


def launch(args):
    root = args.root
    _, _, meta = signed_inner(root)
    require(meta["selection"] == args.selection, "Selection changed")
    if args.stage == "predict":
        require(read_freeze(root, meta)[1] == args.freeze, "Frozen state changed")
        ensure_open(root)
    else:
        require(args.freeze is None, "Only prediction uses a frozen head")
        t._guard_writes(root, "refit")
    resources(args.workers, os.environ)
    items = train.jobs(args.part, args.parts)
    for key in THREAD_VARS:
        os.environ[key] = "1"
    params = (root, args.data, args.stage, args.selection, args.freeze, args.resume)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=params,
    ) as pool:
        finished = tuple(pool.map(worker, items, chunksize=1))
    require(finished == items and signed_inner(root)[2] == meta, "Batch validation failed")
    print(f"Batch complete part={args.part} cells={len(items) * 3}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for stage in ("refit", "freeze", "predict", "close"):
        q = sub.add_parser(stage)
        q.add_argument("--root", type=Path, required=True)
        if stage in ("refit", "predict"):
            q.add_argument("--data", type=Path, required=True)
            q.add_argument("--workers", type=int, required=True)
            q.add_argument("--part", type=int, required=True)
            q.add_argument("--parts", type=int, required=True)
            q.add_argument("--selection", required=True)
            q.add_argument("--freeze")
            q.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.stage == "freeze":
        print("Frozen correction coefficients", freeze(args.root))
    elif args.stage == "close":
        print("Closed outer forecasts", close_forecasts(args.root))
    else:
        launch(args)


if __name__ == "__main__":
    main()
