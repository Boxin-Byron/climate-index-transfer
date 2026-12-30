"""Forecast all conditions from authenticated R4, residual and calibration fits."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
import itertools
import multiprocessing
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np
import torch

from ocean import train as storage
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import attribution, contract as geo, grid
from ocean_rank import train as rank
from ocean_shift.experiment import prediction_state
from ocean_state import training as tr, samples

CODE = ("ocean_state/predict.py", "ocean_geo/attribution.py")
JOBS = tuple(itertools.product(geo.LEADS, geo.SEASONS))
MAIN = dict(
    truth=(79,),
    fit_truth=(70,),
    persistence=(23,),
    coords=(79, 6),
    p=(79,),
    reference=(2,),
    components=(3, 5, 5, 2, 3, 79),
    thermal=(3, 5, 5, 2, 4, 23),
    exchange=(3, 5, 5, 2, 38),
    alpha=(3, 5, 5),
    cal_y=(6, 88),
    cal_p=(6, 88),
    cal=(3, 5, 2, 6, 88),
)
EXTRA = dict(src_y=(21, 115), src_p=(21, 115), src=(3, 5, 5, 2, 21, 115))
_CTX = None


def context(root):
    from validation.check_state_fit import DEPENDENCIES

    dh, index, sh = tr.frozen(root)
    doc, fh = base.read_seal(root, "fit_review")
    rep, rh = base.read_seal(root, "repeat_review")
    require(
        rep == dict(version=1, selection=sh, fits=33, states=66)
        and doc
        == dict(
            version=1,
            design=dh,
            selection=sh,
            checker=base.digest(base.REPO / "validation/check_state_fit.py"),
            dependencies=geo.hashes(DEPENDENCIES),
            cells=9000,
            states=58320,
            max_abs=doc["max_abs"],
        )
        and 0 <= doc["max_abs"] <= 1e-6,
        "Unaudited source fits",
    )
    return dict(design=dh, selection=sh, fit_review=fh, repeat_review=rh, code=geo.hashes(CODE)), index


def shapes(lead):
    return {**MAIN, **(EXTRA if lead in tr.LEADS else {})}


def tag(job):
    l, s = job
    require(l in geo.LEADS and s in geo.SEASONS, "Invalid forecast condition")
    return f"L{l:02d}/S{s:02d}"


def directory(root, job):
    dest = root / "outputs"
    for child in ("", *tag(job).split("/")):
        dest = dest / child
        require(not dest.is_symlink(), "Linked forecasts")
    return dest


def contrast(corners):
    return corners[..., 0, :] - corners[..., 1, :] - corners[..., 2, :] + corners[..., 3, :]


def verify(a, lead):
    require(
        set(a) == set(shapes(lead))
        and all(
            v.shape == shapes(lead)[k] and v.dtype == np.float64 and np.isfinite(v).all()
            for k, v in a.items()
        ),
        "Nonfinite or incomplete forecast archive",
    )
    require(
        np.array_equal(a["truth"][:56], a["fit_truth"][np.r_[9:50, 55:70]]) and a["reference"][1] > 0,
        "Wrong anchor or target",
    )
    static, dynamic = np.moveaxis(contrast(a["thermal"]), 3, 0)
    heat = a["coords"][56:, 1]
    expected = a["alpha"][..., None] * (np.tanh(heat + 0.2) - np.tanh(heat - 0.2)) * 0.4
    require(
        abs(static[:, 1:]).max() <= 1e-5 and abs(dynamic[:, 1:] - expected[:, 1:]).max() <= 1e-5,
        "Static or dynamic heat sensitivity check failed",
    )
    require(
        not a["alpha"][:, [0, 1, 3]].any() and not a["components"][:, [0, 1, 3], :, :, 1:].any(),
        "Unexpected conditional term",
    )
    for i, m in enumerate(geo.MODELS):
        j = geo.PRE.index(rank.target_epoch(cells.CellKey(m, lead, 1, 42)))
        normal = a["p"][41:] + a["components"][i, 3:, :, j, :, 41:].sum(2)
        require(
            abs(a["exchange"][i, 3:, :, 1] - normal).max() <= 1e-5,
            "Static paired shift changed relative inputs",
        )


def read_result(root, control, job, signed=None):
    folder = directory(root, job)
    doc, h = base.read_record(folder / "done.json", signed)
    require(
        {p.name for p in folder.iterdir()} == {"done.json", "pred.npz"}
        and doc == dict(version=1, id=tag(job), control=control, pred=doc["pred"]),
        "Wrong forecast binding",
    )
    a = geo.read_arrays(folder / "pred.npz", doc["pred"], shapes(job[0]))
    verify(a, job[0])
    return a, h


def restore(sample, geom, dx, db=0):
    x, b = sample.x + dx, sample.background + db
    return samples.Sample(x, b, sample.member, sample.y, *samples.parts(x, b, sample.member, geom))


def section(sample, start):
    return samples.Sample(*(getattr(sample, k.name)[start:] for k in fields(samples.Sample)))


def join(items):
    return samples.Sample(*(torch.cat([getattr(v, k.name) for v in items]) for k in fields(samples.Sample)))


def interventions(obs, g, patterns):
    recent = section(obs, 41)
    # The relative branch should cancel an offset present in both the window and its history.
    delta = recent.raw[15:].double().mean((0, 1)) - recent.raw[:15].double().mean((0, 1))
    require(float(delta.abs().max()) < 100, "Bad temperature difference")
    offset = torch.cat((delta.expand(15, -1, -1, -1), -delta.expand(23, -1, -1, -1))).float()
    paired = [restore(recent, g, offset[:, None], z) for z in (0, offset)]
    require(
        abs(paired[1].relative - recent.relative).max() < 1e-5,
        "Relative field changed under paired offsets",
    )
    hot = section(obs, 56)
    corners = []
    heat, tilt = [torch.from_numpy(patterns[k]) for k in ("heat", "tilt")]
    for mode in (
        torch.full((3, 1, 1), 0.2, dtype=torch.float64),
        torch.tensor([-0.1, 0.0, 0.1], dtype=torch.float64)[:, None, None],
    ):
        for h, d in itertools.product((1, -1), repeat=2):
            dx = torch.zeros_like(hot.x)
            dx[:, :, 1] = (0.2 * h * heat + d * mode * tilt).float()
            corners.append(restore(hot, g, dx))
    return join([*corners, *paired])


@torch.no_grad()
def predict(net, arm, sample, g):
    x = samples.inputs(sample, arm)
    parts = []
    for i in range(0, len(x), 32):
        sl = slice(i, i + 32)
        masks = g.take(sample.member[sl])
        if arm == "R":
            result = net(x[sl], masks)
            zeros = torch.zeros_like(result)
            component = (result, zeros, zeros)
        else:
            component = net.components(x[sl], sample.coords[sl], masks)
        parts.append(torch.stack(component))
    return torch.cat(parts, 1).double().numpy()


def loads(ctx, group, key, cache):
    info, _, stats = tr.receipt(
        ctx.root, group, key, ctx.control["design"], ctx.index[group + "/" + geo.identifier(key)]
    )
    pair = (stats["theta"], stats["reference"])
    if group not in cache:
        cache[group] = pair
    require(all(np.array_equal(a, b) for a, b in zip(cache[group], pair)), "Unpaired linear state")
    for arm in tr.arms(group):
        net = tr.create(key, arm)
        require(info["initial"][arm] == rank.signature(net), "Unexpected fit start")
        for t, e in enumerate(geo.PRE):
            name = f"{arm}{e}.pt"
            prediction_state(net, tr.path(ctx.root, group, key) / name, info["files"][name])
            yield arm, t, e, net


def extract_inputs(ctx, job):
    l, s = job
    normal = join([samples.extract(ctx.soda, ctx.sg, (0,), span, l, s) for span in samples.SODA])
    experiments = interventions(normal, ctx.sg, ctx.patterns[0])
    others = {"inner": samples.extract(ctx.source, ctx.cg, *samples.EVAL["cal"], l, s)}
    if l in tr.LEADS:
        # Keep years contiguous within each member, with no windows crossing the gap.
        early, late = [
            samples.extract(ctx.source, ctx.cg, *samples.EVAL[k], l, s) for k in ("early", "late")
        ]

        def combine(a, b):
            return torch.cat((a.reshape(21, 88, *a.shape[1:]), b.reshape(21, 27, *b.shape[1:])), 1).flatten(
                0, 1
            )

        others["members"] = samples.Sample(
            *(combine(getattr(early, k.name), getattr(late, k.name)) for k in fields(samples.Sample))
        )
    return normal, experiments, others


def calculate(ctx, job):
    l, s = job
    normal, experiments, others = extract_inputs(ctx, job)
    a = {k: np.full(v, np.nan) for k, v in shapes(l).items()}
    a["truth"][:] = normal.y.numpy()
    a["fit_truth"][:] = ctx.soda.labels[0, 2:72, s - 1]
    a["persistence"][:] = (normal.x[56:, -1, 0].double().numpy() * ctx.patterns[1]).sum((1, 2))
    a["coords"][:] = normal.coords.numpy()
    cache = {}
    for i, m in enumerate(geo.MODELS):
        for j, seed in enumerate(geo.SEEDS):
            key = cells.CellKey(m, l, s, seed)
            for arm, t, e, net in loads(ctx, "main", key, cache):
                theta, ref = cache["main"]
                if i == j == t == 0 and arm == "R":
                    a["p"][:] = samples.anchor(normal, theta).numpy()
                    a["reference"][:] = ref
                    counter_anchor = samples.anchor(experiments, theta).numpy()
                k = tr.ARMS.index(arm)
                a["components"][i, k, j, t] = predict(net, arm, normal, ctx.sg)
                if e == rank.target_epoch(key):
                    a["alpha"][i, k, j] = float(net.gate[0].detach()) if arm.endswith("G") else 0.0
                    v = predict(net, arm, experiments, ctx.sg).sum(0)
                    if arm != "R":
                        v += counter_anchor
                    a["thermal"][i, k, j] = v[:184].reshape(2, 4, 23)
                    a["exchange"][i, k, j] = v[184:].reshape(2, 38)
            for group, obs in others.items():
                name = "cal" if group == "inner" else "src"
                shape = a[name + "_y"].shape
                for arm, t, e, net in loads(ctx, group, key, cache):
                    if i == j == t == 0 and arm == tr.arms(group)[0]:
                        a[name + "_p"][:] = samples.anchor(obs, cache[group][0]).numpy().reshape(shape)
                        a[name + "_y"][:] = obs.y.numpy().reshape(shape)
                    v = predict(net, arm, obs, ctx.cg).sum(0).reshape(shape)
                    if group == "inner":
                        a[name][i, j, t] = v
                    else:
                        a[name][i, tr.ARMS.index(arm), j, t] = v + (0 if arm == "R" else a["src_p"])
    verify(a, l)
    return a


def setup(root, previous, data, control, resume):
    global _CTX
    current, index = context(root)
    require(current == control, "Forecast environment differs")
    source, geom = tr.prev.cmip(previous, data)
    protocol, _ = geo.protocol(previous)
    soda = cells.load_verified_archive(data, protocol, "SODA")
    _CTX = SimpleNamespace(
        root=root,
        control=control,
        index=index,
        source=source,
        cg=geom,
        soda=soda,
        sg=grid.compile_grid(torch.from_numpy(soda.wet)),
        patterns=attribution.thermal_patterns(soda),
        resume=resume,
    )


def check_open(root):
    require(
        not (root / "forecasts.json").exists() and not (root / "forecasts.sha256").exists(),
        "Predictions already sealed",
    )


def worker(job):
    ctx = _CTX
    check_open(ctx.root)
    start = time.monotonic()
    target = directory(ctx.root, job)

    def check():
        return read_result(ctx.root, ctx.control, job)

    with cells._prepare_cell(target, ctx.resume, check, ctx.root, "outer") as (folder, _):
        if folder is not None:
            data = calculate(ctx, job)
            storage._atomic_save_npz(folder / "pred.npz", data)
            doc = dict(version=1, id=tag(job), control=ctx.control, pred=base.digest(folder / "pred.npz"))
            base.publish(folder / "done.json", base.encode(doc))
            check_open(ctx.root)
            folder.rename(target)
            check()
    print(f"Verified {tag(job)} {time.monotonic() - start:.2f}s", flush=True)
    return job


def check_tree(root):
    directory_root = root / "outputs"
    require(
        not directory_root.is_symlink()
        and {p.name for p in directory_root.iterdir()} == {f"L{l:02d}" for l in geo.LEADS},
        "Unexpected lead set",
    )
    for folder in directory_root.iterdir():
        require(folder.is_dir() and not folder.is_symlink(), "Linked lead directory")
        for item in folder.iterdir():
            require(not item.is_symlink(), "Linked output")
            if item.name.startswith("."):
                require(
                    (item.is_file() and re.fullmatch(r"\.S(?:0[1-9]|1[0-2])\.lock", item.name))
                    or (
                        item.is_dir()
                        and re.fullmatch(r"\.S(?:0[1-9]|1[0-2])(?:\.work)?\.failed\.\d+", item.name)
                    ),
                    "Unexpected hidden forecast artifact",
                )
        require(
            {p.name for p in folder.iterdir() if not p.name.startswith(".")}
            == {f"S{s:02d}" for s in geo.SEASONS},
            "Unexpected season set",
        )


def close(root):
    control, _ = context(root)
    check_tree(root)
    index = {tag(job): read_result(root, control, job)[1] for job in JOBS}
    require(len(set(index.values())) == 264 and context(root)[0] == control, "Missing paired outputs")
    return base.seal(root, "forecasts", dict(version=1, control=control, index=index))


def run(args):
    from scripts.cell_batch import resources, THREAD_VARS

    resources(args.workers, os.environ)
    for k in THREAD_VARS:
        os.environ[k] = "1"
    check_open(args.root)
    control = context(args.root)[0]
    jobs = JOBS[args.part :: args.parts]
    params = args.root, args.previous, args.data, control, args.resume
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=setup,
        initargs=params,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        require(
            tuple(pool.map(worker, jobs)) == jobs and context(args.root)[0] == control, "Wrong partition"
        )
    print("Complete", args.part, len(jobs), "conditions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("run", "close"):
        p = sub.add_parser(stage)
        for name in ("root", "previous", "data"):
            p.add_argument("--" + name, type=Path, required=True)
        if stage == "run":
            p.add_argument("--workers", type=int, required=True)
            p.add_argument("--parts", type=int, choices=(4,), required=True)
            p.add_argument("--part", type=int, choices=range(4), required=True)
            p.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == "close":
        print("Closed", close(args.root))
    else:
        run(args)
