"""Evaluate the three locked ranks on identical development cells. No fitting or selection."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np
import torch

from ocean import train as storage
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import assess, attribution, contract as geo, grid, report
from ocean_rank import probes, train
from ocean_rank.model import expanded

CODE = ("ocean_rank/evaluate.py", "ocean_rank/probes.py", "validation/replay_rank_inner.py")
WIDTHS = (2, *train.RANKS)
SHAPES = dict(
    truth=(23,),
    persistence=(23,),
    forecast=(3, 23),
    truncated=(3, 23),
    singular=(3, 8),
    interventions=(3, 8, 4, 23),
    projection_ss=(3, 2, 2),
    thermal=(3, 6, 23),
    thermal_cut=(3, 6, 23),
    checks=(3, 3),
)
_CTX = None


def verified(root, previous):
    ph = train.protocol(root)
    selection, sh = base.read_seal(root, "selection")
    evidence, ih = base.read_seal(root, "inner_review")
    code = geo.hashes(CODE)
    expected = dict(
        version=1,
        protocol=ph,
        selection=sh,
        checker=code[CODE[-1]],
        models=7920,
        states=15840,
        predictions=1029600,
    )
    require(
        base.encode({k: v for k, v in evidence.items() if k != "max_abs"}) == base.encode(expected)
        and type(evidence.get("max_abs")) in (int, float)
        and 0 <= evidence["max_abs"] <= 1e-4,
        "Independent inner replay required",
    )
    doc, prior = train.reference(previous)
    index = selection["development"]
    require(
        selection["protocol"] == ph
        and selection["chosen"] == prior["chosen"]
        and set(index) == {f"r{r}/{base.key(*k)}" for r in train.RANKS for k in base.tasks()}
        and all(base.valid_hash(h) for h in index.values())
        and len(set(index.values())) == 7920,
        "Incomplete or changed selection",
    )
    return dict(protocol=ph, selection=sh, inner_review=ih, code=code), index, doc, prior


@dataclass
class Frozen:
    control: dict
    index: dict
    doc: dict
    heads: dict
    original: dict


def frozen(root, previous):
    control, index, doc, _ = verified(root, previous)
    _, _, meta = assess.signed_inner(previous)
    ref, fh = assess.read_freeze(previous, meta)
    original, oh, rh = report.verify_review(previous, meta, fh)
    for field, h in (
        ("freeze", fh),
        ("forecasts", oh),
        ("outer_review", rh),
        ("report", base.read_seal(previous, "report")[1]),
    ):
        require(h == train.BASELINE[field], "Different geographic reference")
    return Frozen(control, index, doc, ref["heads"], original)


def spec(root, lock, key):
    tag = geo.identifier(key)
    head = lock.heads[tag]
    epoch = train.target_epoch(key)
    require(
        head["mode"] == "source" and head["pre_epoch"] == epoch and head["id"] == tag,
        "Reference schedule differs",
    )
    weights = [head["pre_sha256"]]
    for width in train.RANKS:
        folder = train.folder(root, width, key)
        rec, _ = base.read_record(folder / "done.json", lock.index[f"r{width}/{tag}"])
        require(
            rec["protocol"] == lock.control["protocol"] and rec["id"] == tag and rec["rank"] == width,
            "Mismatched fit",
        )
        weights.append(rec["artifacts"][f"pre{epoch:02d}.pt"])
    require(
        len(set(weights)) == 3 and all(base.valid_hash(h) for h in weights), "Invalid checkpoint hashes"
    )
    return dict(id=tag, control=lock.control, epoch=epoch, weights=weights)


def load_net(root, previous, key, width, digest):
    epoch = train.target_epoch(key)
    if width == 2:
        return assess.strict_net(previous, key, digest, epoch)
    path = train.folder(root, width, key) / f"pre{epoch:02d}.pt"
    state = torch.load(io.BytesIO(base.checked_bytes(path, digest)), map_location="cpu", weights_only=True)
    net = expanded(key, width)
    for k, v in net.state_dict().items():
        item = state[k]
        require(
            item.dtype == v.dtype and item.shape == v.shape and bool(torch.isfinite(item).all()),
            "Invalid checkpoint tensor",
        )
    net.load_state_dict(state, strict=True)
    return net.eval()


def read(root, key, expected, signed=None):
    folder = assess.results_dir(root, key)
    require(
        {f.name for f in folder.iterdir()} == {"done.json", "predictions.npz"}, "Unexpected result files"
    )
    rec, h = base.read_record(folder / "done.json", signed)
    sha = rec.pop("predictions")
    require(base.encode(rec) == base.encode(expected), "Forecast does not match the frozen model")
    a = geo.read_arrays(folder / "predictions.npz", sha, SHAPES)
    singular = a["singular"]
    require(
        all(v.dtype == np.float64 for v in a.values())
        and (a["projection_ss"] >= 0).all()
        and (singular >= 0).all()
        and (np.diff(singular, axis=1) <= 0).all()
        and (singular[:, 0] > 0).all()
        and (a["checks"] >= 0).all()
        and (a["checks"] <= [1e-5, 1e-6, 1e-5]).all()
        and np.max(abs(a["truncated"][0] - a["forecast"][0])) <= 1e-5
        and np.max(abs(a["thermal_cut"][0] - a["thermal"][0])) <= 1e-5,
        "Invalid rank diagnostics",
    )
    return a, h


def paired(root, previous, key, expected, fit, val, geom, patterns, weight, old):
    truth = val.y.double().numpy()
    persistence = (val.x[:, -1, 0].double().numpy() * weight).sum((1, 2))
    require(
        np.array_equal(truth, old["truth"]) and np.array_equal(persistence, old["persistence"]),
        "Target or persistence changed",
    )
    outputs = [
        probes.measure(load_net(root, previous, key, w, h), fit, val, geom, patterns)
        for w, h in zip(WIDTHS, expected["weights"])
    ]
    ss = old["projection_ss"]
    require(
        np.max(abs(outputs[0]["projection_ss"] - ss) / np.maximum(1.0, ss)) <= 1e-6,
        "Rank-two conditional projection differs",
    )
    for name in ("forecast", "interventions", "thermal"):
        v = outputs[0][name]
        if name == "thermal":
            v = v[:4]
        require(np.allclose(v, old[name], rtol=0, atol=1e-5), "Rank-two replay differs: " + name)
    return dict(
        truth=truth, persistence=persistence, **{k: np.stack([o[k] for o in outputs]) for k in outputs[0]}
    )


def init(root, previous, data, control, resume):
    global _CTX
    train.original.configure()
    lock = frozen(root, previous)
    require(lock.control == control, "Changed evaluation code or inputs")
    assess.ensure_open(root)
    soda = cells.load_verified_archive(data, lock.doc, "SODA")
    geom = grid.compile_grid(torch.from_numpy(soda.wet))
    for arr in (soda.wet, soda.fields, soda.labels):
        arr.setflags(write=False)
    _, weight = attribution.thermal_patterns(soda)
    _CTX = root, previous, lock, soda, geom, probes.patterns(soda), weight, resume


def worker(job):
    seed, season, lead = job
    root, previous, lock, soda, geom, patterns, weight, resume = _CTX
    key = cells.CellKey("A", lead, season, seed)
    fit, val = (cells.extract_cell(soda, tuple(geo.SPLITS[s]), key) for s in ("outer_fit", "outer_val"))
    for name in geo.MODELS:
        assess.ensure_open(root)
        key = cells.CellKey(name, lead, season, seed)
        expected = spec(root, lock, key)
        dest = assess.results_dir(root, key)
        tag = expected["id"]

        def verify():
            return read(root, key, expected)

        with cells._prepare_cell(dest, resume, verify, root, "outer") as (work, _):
            if work is not None:
                old, _ = assess.read_result(
                    previous, key, train.BASELINE["freeze"], lock.heads[tag], lock.original[tag]
                )
                data = paired(root, previous, key, expected, fit, val, geom, patterns, weight, old)
                storage._atomic_save_npz(work / "predictions.npz", data)
                rec = dict(**expected, predictions=base.digest(work / "predictions.npz"))
                base.publish(work / "done.json", base.encode(rec))
                assess.ensure_open(root)
                work.rename(dest)
                verify()
        print("Verified", tag, flush=True)
    return job


def close(root, previous):
    lock = frozen(root, previous)
    assess.check_tree(root / "outer")
    index = {}
    for task in base.tasks():
        key = cells.CellKey(*task)
        _, index[geo.identifier(key)] = read(root, key, spec(root, lock, key))
    require(
        len(set(index.values())) == 3960 and frozen(root, previous).control == lock.control,
        "Incomplete or changed forecast set",
    )
    return base.seal(root, "forecasts", dict(version=1, control=lock.control, outer=index))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for stage in ("run", "close"):
        q = sub.add_parser(stage)
        q.add_argument("--root", required=True, type=Path)
        q.add_argument("--previous", required=True, type=Path)
        if stage == "run":
            q.add_argument("--data", required=True, type=Path)
            train.batch_options(q)
    args = p.parse_args()
    if args.stage == "close":
        print("Closed", close(args.root, args.previous))
    else:
        control = frozen(args.root, args.previous).control
        assess.ensure_open(args.root)
        train.distribute(args, init, (args.root, args.previous, args.data, control, args.resume), worker)
        require(frozen(args.root, args.previous).control == control, "Changed evaluation code or inputs")


if __name__ == "__main__":
    main()
