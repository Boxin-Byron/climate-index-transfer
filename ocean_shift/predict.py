"""Frozen member holdouts and paired SODA forecasts. No model fitting or selection."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from ocean import train as storage
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import assess, attribution, contract as geo, grid
from ocean_rank import evaluate as ev, train as rank
from ocean_shift import drift, experiment as ex, model, profile, repeat

CODE = ("ocean_shift/predict.py", "ocean_geo/attribution.py", "ocean/perturb.py")
SHAPES = {
    "main": dict(
        truth=(88,),
        fit_truth=(70,),
        persistence=(23,),
        forecast=(4, 88),
        inner=(4, 2, 65),
        null=(4,),
        level=(4, 88),
        rest=(4, 88),
        thermal=(4, 4, 23),
        permutation=(4, 2, 4, 23),
        exchange=(4, 3, 38),
    ),
    "members": dict(truth=(21, 139), forecast=(4, 2, 21, 139)),
}
_CTX = None


def frozen(root, previous, reference):
    from validation.check_shift_fit import DEPENDENCIES

    dh, index, sh = ex.selected(root)
    require(
        base.read_seal(root, "repeat_review")[0] == repeat.evidence(root, dh, index, sh),
        "Unverified repeated fits",
    )
    review, rh = base.read_seal(root, "fit_review")
    require(
        review
        == dict(
            version=1,
            design=dh,
            selection=sh,
            checker=base.digest(base.REPO / "validation/check_shift_fit.py"),
            dependencies=geo.hashes(DEPENDENCIES),
            main=3960,
            members=1080,
            states=32400,
            controls=12,
            max_abs=review["max_abs"],
        )
        and 0 <= review["max_abs"] <= 1e-5,
        "Training review not verified",
    )
    prior, old_index, _ = drift.reference(previous, reference)
    return dict(design=dh, selection=sh, fit_review=rh, code=geo.hashes(CODE)), index, prior, old_index


def forecast_path(root, group, key):
    require(group in ex.SETS, "Unknown group")
    path = root
    for name in ("outputs", group, *geo.identifier(key).split("/")):
        path = path / name
        require(not path.is_symlink(), "Linked forecast directory")
    return path


def read_result(root, group, key, control, index, signed=None):
    folder = forecast_path(root, group, key)
    require({v.name for v in folder.iterdir()} == {"done.json", "pred.npz"}, "Unexpected prediction files")
    tag = geo.identifier(key)
    rec, h = base.read_record(folder / "done.json", signed)
    require(
        rec == dict(id=tag, group=group, control=control, fit=index[group + "/" + tag], pred=rec["pred"]),
        "Wrong model or closure",
    )
    arrays = geo.read_arrays(folder / "pred.npz", rec["pred"], SHAPES[group])
    require(all(v.dtype == np.float64 for v in arrays.values()), "Expected float64 forecast archives")
    if group == "main":
        pred, level, rest = (arrays[k] for k in ("forecast", "level", "rest"))
        require(
            np.array_equal(pred[:, :65], arrays["inner"][:, geo.PRE.index(rank.target_epoch(key))])
            and np.array_equal(arrays["truth"][:65], arrays["fit_truth"][np.r_[:50, 55:70]])
            and abs((pred - rest - level + arrays["null"][:, None])[[1, 3]]).max() <= 1e-5,
            "Mismatched forecast or state decomposition",
        )
    return arrays, h


@torch.no_grad()
def batch(net, x, g, separate, members=None):
    require(len(x) > 0 and not net.training, "Expected nonempty frozen input")
    if members is None:
        members = torch.zeros(len(x), dtype=torch.long)
    chunks = []
    for j in range(0, len(x), 32):
        sl = slice(j, j + 32)
        chunks.append(model.predict(net, x[sl], g.take(members[sl]), separate))
    return torch.cat(chunks).double().numpy()


def exchange(x, soda):
    """Move only the static, unprotected component between the two later periods."""
    taper = ex.perturb.taper()
    e, side, outside = torch.from_numpy(ex.perturb.groups())
    mid, late = x[50:65], x[65:]
    d = late.double().mean((0, 1)) - mid.double().mean((0, 1))
    delta = (d * torch.from_numpy(taper * soda.wet[0])).float()
    require(not delta[:, e].any(), "Equatorial state changed during background exchange")
    return torch.stack([torch.cat((mid + v, late - v)) for v in (delta, delta * side, delta * outside)])


def main_inputs(soda, g, key, patterns):
    frames = [cells.extract_cell(soda, tuple(geo.SPLITS[split]), key) for _, split in profile.PERIODS]
    x = torch.cat([v.x for v in frames])
    truth = torch.cat([v.y for v in frames]).double().numpy()
    fit = soda.labels[0, 2:72, key.season - 1].astype(float)
    perturbations, w = patterns
    persistence = (x[65:, -1, 0].double().numpy() * w).sum((1, 2))
    rest, level = model.split(x, g.take(torch.zeros(len(x), dtype=torch.long)))
    clean = torch.where(g.wet[0], x, 0.0)
    require(float(abs(rest + level - clean).max()) <= 1e-5, "Changed support or decomposition")
    thermal = attribution.thermal_inputs(x[65:], perturbations)
    return (
        dict(truth=truth, fit_truth=fit, persistence=persistence),
        x,
        rest,
        level,
        thermal,
        exchange(x, soda),
    )


def diagnostics(net, separate, g, x, rest, level, thermal, switched):
    zero = float(batch(net, torch.zeros_like(x[:1]), g, False)[0])
    h, d = (batch(net, v, g, False) for v in (level, rest))
    pred = batch(net, x, g, separate)
    require(not separate or abs(pred - (d + h - zero)).max() <= 1e-5, "Nonadditive separated response")
    shifted = np.empty((2, 4, 23))
    for j, lag in enumerate(attribution.SHIFTS):
        if separate:
            shifted[0, j] = np.roll(h[65:], lag) + d[65:] - zero
            shifted[1, j] = np.roll(d[65:], lag) + h[65:] - zero
        else:
            shifted[0, j] = batch(net, torch.roll(level[65:], lag, 0) + rest[65:], g, False)
            shifted[1, j] = batch(net, torch.roll(rest[65:], lag, 0) + level[65:], g, False)
    return dict(
        forecast=pred,
        null=zero,
        level=h,
        rest=d,
        thermal=np.stack([batch(net, v, g, separate) for v in thermal]),
        permutation=shifted,
        exchange=np.stack([batch(net, v, g, separate) for v in switched]),
    )


def check_control(arrays, earlier, later, epoch):
    require(np.array_equal(arrays["truth"], np.r_[earlier["truth"], later["truth"]]), "R4 labels changed")
    pairs = (
        (arrays["forecast"][0], np.r_[earlier["forecast"][geo.PRE.index(epoch)], later["forecast"][1]]),
        (arrays["inner"][0], earlier["forecast"]),
        (arrays["thermal"][0], later["thermal"][1, :4]),
        (arrays["persistence"], later["persistence"]),
    )
    for now, old in pairs:
        require(abs(now - old).max() <= 1e-5, "Not the same R4 control")
        now[:] = old


@dataclass
class Worker:
    root: Path
    reference: Path
    control: dict
    index: dict
    prior: object
    old_index: dict
    soda: object
    cmip: object
    sg: object
    cg: object
    patterns: tuple
    resume: bool


def measure(c, group, key, inputs):
    tag = geo.identifier(key)
    folder = ex.path_for(c.root, group, key)
    rec = ex.receipt(c.root, group, key, c.control["design"], c.index[group + "/" + tag])[0]
    net = ex.instantiate(key)
    require(rank.signature(net) == rec["initial"], "Changed initial state")
    arrays = {k: np.full(shape, np.nan) for k, shape in SHAPES[group].items()}
    if group == "main":
        chosen = rank.target_epoch(key)
        earlier, _, first = rank.read_fit(
            c.reference, c.prior.control["protocol"], 4, key, c.prior.index["r4/" + tag]
        )
        expected = ev.spec(c.reference, c.prior, key)
        later, _ = ev.read(c.reference, key, expected, c.old_index[tag])
        require(earlier["initial"] == rec["initial"] and expected["epoch"] == chosen, "Unpaired reference")
        arrays.update({k: v.copy() for k, v in inputs[0].items()})
    else:
        arrays["truth"] = inputs.y.double().numpy().reshape(21, 139)
        members = torch.from_numpy(inputs.member)
    for i, arm in enumerate(ex.ARMS):
        separate = "S" in arm
        for j, epoch in enumerate(geo.PRE):
            if group == "main" and arm == "R":
                filename = f"pre{epoch:02d}.pt"
                path = rank.folder(c.reference, 4, key) / filename
                sha = earlier["artifacts"][filename]
            else:
                path = folder / f"{arm}{epoch}.pt"
                sha = rec["files"][path.name]
            ex.prediction_state(net, path, sha)
            if group == "members":
                arrays["forecast"][i, j] = batch(net, inputs.x, c.cg, separate, members).reshape(21, 139)
            elif epoch == chosen:
                for k, v in diagnostics(net, separate, c.sg, *inputs[1:]).items():
                    arrays[k][i] = v
                arrays["inner"][i, j] = arrays["forecast"][i, :65]
            else:
                arrays["inner"][i, j] = batch(net, inputs[1][:65], c.sg, separate)
    if group == "main":
        check_control(arrays, first, later, chosen)
    return arrays


def init(root, previous, reference, data, control, resume):
    global _CTX
    rank.original.configure()
    current, index, prior, old_index = frozen(root, previous, reference)
    require(current == control, "Different forecast inputs")
    soda = cells.load_verified_archive(data, prior.doc, "SODA")
    cmip = cells.load_verified_archive(data, prior.doc, "CMIP5")
    _CTX = Worker(
        root,
        reference,
        control,
        index,
        prior,
        old_index,
        soda,
        cmip,
        grid.compile_grid(torch.from_numpy(soda.wet)),
        grid.compile_grid(torch.from_numpy(cmip.wet)),
        attribution.thermal_patterns(soda),
        resume,
    )


def worker(item):
    seed, season, lead = item
    c = _CTX
    sample = cells.CellKey("A", lead, season, seed)
    for group in SHAPES:
        if group == "members" and lead not in ex.PROBE:
            continue
        inputs = (
            main_inputs(c.soda, c.sg, sample, c.patterns)
            if group == "main"
            else cells.extract_cell(c.cmip, tuple(geo.SPLITS["CMIP5"]), sample)
        )
        for name in geo.MODELS:
            assess.ensure_open(c.root)
            key = cells.CellKey(name, lead, season, seed)
            tag = geo.identifier(key)
            dest = forecast_path(c.root, group, key)

            def verify():
                return read_result(c.root, group, key, c.control, c.index)

            with cells._prepare_cell(dest, c.resume, verify, c.root, "outer") as (d, _):
                if d is not None:
                    arrays = measure(c, group, key, inputs)
                    storage._atomic_save_npz(d / "pred.npz", arrays)
                    rec = dict(
                        id=tag,
                        group=group,
                        control=c.control,
                        fit=c.index[group + "/" + tag],
                        pred=base.digest(d / "pred.npz"),
                    )
                    base.publish(d / "done.json", base.encode(rec))
                    assess.ensure_open(c.root)
                    d.rename(dest)
                    verify()
            print(f"Verified {group}/{tag}", flush=True)
    return item


def close(root, previous, reference):
    control, index, _, _ = frozen(root, previous, reference)
    received = {}
    for group in SHAPES:
        for task in ex.runs(group):
            key = cells.CellKey(*task)
            _, received[group + "/" + geo.identifier(key)] = read_result(root, group, key, control, index)
    require(
        set(received) == set(index)
        and len(set(received.values())) == 5040
        and frozen(root, previous, reference)[0] == control,
        "Incomplete paired forecasts",
    )
    return base.seal(root, "forecasts", dict(version=1, control=control, index=received))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("run", "close"):
        q = sub.add_parser(stage)
        for name in ("root", "previous", "reference"):
            q.add_argument("--" + name, type=Path, required=True)
        if stage == "run":
            q.add_argument("--data", type=Path, required=True)
            rank.batch_options(q)
    args = parser.parse_args()
    if args.stage == "close":
        print("Closed", close(args.root, args.previous, args.reference))
    else:
        assess.ensure_open(args.root)
        ctrl = frozen(args.root, args.previous, args.reference)[0]
        rank.distribute(
            args, init, (args.root, args.previous, args.reference, args.data, ctrl, args.resume), worker
        )
        require(frozen(args.root, args.previous, args.reference)[0] == ctrl, "Source changed")
