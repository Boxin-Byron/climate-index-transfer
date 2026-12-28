"""Immutable experiment definition and per-cell receipts for single-target training."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import tempfile

REPO = Path(__file__).resolve().parents[1]
MODELS = ("A", "B", "C")
LEADS = tuple(range(2, 24))
SEASONS = tuple(range(1, 13))
SEEDS = (42, 43, 44, 45, 46)
SPLITS = {"CMIP5": [2, 141], "fit": [2, 72], "validation": [77, 100], "refit": [2, 100]}
CONFIG = dict(
    pre_epochs=[1, 2, 4, 8, 12, 16],
    ft_epochs=[0, 1, 3, 6, 12, 24],
    batch_pre=32,
    batch_ft=32,
    lr_pre=0.001,
    lr_head=0.0003,
    lr_body=0.000075,
    weight_decay=0.01,
    clip=1.0,
)
CORE = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/train.py",
    "ocean_cell/__init__.py",
    "ocean_cell/models.py",
    "ocean_cell/training.py",
    "ocean_cell/contract.py",
    "ocean_cell/PLAN.md",
    "docs/zenodo-4646653.json",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def param_count(net):
    return sum(t.numel() * (2 if t.is_complex() else 1) for t in net.parameters())


def key(model, lead, season, seed):
    require(
        model in MODELS
        and type(lead) is int
        and lead in LEADS
        and type(season) is int
        and season in SEASONS
        and type(seed) is int
        and seed in SEEDS,
        "Invalid cell identity",
    )
    return f"{model}/L{lead:02d}/S{season:02d}/{seed}"


def tasks():
    return itertools.product(MODELS, LEADS, SEASONS, SEEDS)


def cell_dir(root, stage, model, lead, season, seed):
    require(stage in ("develop", "refit"), "Invalid cell stage")
    p = Path(root)
    require(not p.is_symlink(), "Linked run root")
    for part in ["dev" if stage == "develop" else "refit", *key(model, lead, season, seed).split("/")]:
        p = p / part
        require(not p.is_symlink(), "Linked experiment subtree")
    return p


def regular(path):
    p = Path(path)
    require(not p.is_symlink() and p.is_file() and p.stat().st_size > 0, f"Invalid file {p.name}")
    return p


def digest(path):
    with regular(path).open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
        return h.hexdigest()


def checked_bytes(path, expected):
    b = regular(path).read_bytes()
    require(valid_hash(expected) and hashlib.sha256(b).hexdigest() == expected, "Artifact digest mismatch")
    return b


def _unique(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "Duplicate JSON key")
        out[k] = v
    return out


def encode(doc):
    return (json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8")


def read_record(path, expected=None):
    b = regular(path).read_bytes()
    h = hashlib.sha256(b).hexdigest()
    if expected is not None:
        require(valid_hash(expected) and expected == h, "Receipt digest mismatch")
    doc = json.loads(b, object_pairs_hook=_unique)
    require(isinstance(doc, dict), "Expected a JSON object")
    encode(doc)  # reject nonfinite constants and floating-point overflow
    return doc, h


def publish(path, payload):
    """Install one new file atomically. A pre-existing target is never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + "-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt":
            os.rename(temp, path)
        else:
            os.link(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def seal(root, name, doc):
    b = encode(doc)
    h = hashlib.sha256(b).hexdigest()
    for ext, payload in ((".json", b), (".sha256", (h + "\n").encode("ascii"))):
        keep_or_publish(root / (name + ext), payload)
    return h


def keep_or_publish(path, payload):
    """Allow recovery after interruption but never replace conflicting content."""
    try:
        publish(path, payload)
    except FileExistsError:
        require(regular(path).read_bytes() == payload, "Conflicting sealed artifact")


def runtime():
    import numpy as np
    import torch

    return {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}


def read_seal(root, name):
    require(root.is_dir() and not root.is_symlink(), "Invalid run root")
    expected = regular(root / (name + ".sha256")).read_text(encoding="ascii").strip()
    return read_record(root / (name + ".json"), expected)


def sources():
    return {k: digest(REPO / k) for k in CORE}


def definition():
    return dict(
        version=1,
        models=list(MODELS),
        leads=list(LEADS),
        seasons=list(SEASONS),
        seeds=list(SEEDS),
        months=3,
        splits=SPLITS,
        config=CONFIG,
        threads=1,
    )


def read_protocol(root):
    doc, sha = read_seal(Path(root), "protocol")
    for k, value in definition().items():
        require(encode(doc.get(k)) == encode(value), f"Protocol mismatch: {k}")
    require(doc["code_sha256"] == sources(), "Core source changed")
    require(doc["runtime"] == runtime(), "Numerical runtime changed")
    require(set(doc["archives"]) == {"CMIP5", "SODA"}, "Unexpected development archives")
    for k, a in doc["archives"].items():
        require(a["name"] == k and valid_hash(a.get("sha256")), "Invalid archive receipt")
    require(
        set(doc["params"]) == set(MODELS) and all(type(v) is int and v > 0 for v in doc["params"].values()),
        "Invalid parameter count",
    )
    return doc, sha


def read_selection(root, protocol_sha):
    root = Path(root)
    sel, sha = read_seal(root, "selection")
    require(
        valid_hash(protocol_sha) and sel["protocol_sha256"] == protocol_sha, "Selection protocol changed"
    )
    require(sel["dev_summary_sha256"] == digest(root / "dev_summary.csv"), "Development table changed")
    require(sel["primary"] in MODELS and set(sel["chosen"]) == set(MODELS), "Invalid selection scope")
    for row in sel["chosen"].values():
        require(
            set(row) == {"pre_epoch", "ft_epoch"}
            and all(type(v) is int for v in row.values())
            and row["pre_epoch"] in CONFIG["pre_epochs"]
            and row["ft_epoch"] in CONFIG["ft_epochs"],
            "Invalid schedule",
        )
    require(
        set(sel["development"]) == {key(*t) for t in tasks()}
        and all(valid_hash(v) for v in sel["development"].values()),
        "Incomplete development index",
    )
    return sel, sha


def _check(directory, stage, doc, protocol_sha, task, filenames, expected=None):
    model, lead, season, seed = task
    done, _ = read_record(directory / "done.json", expected)
    identity = dict(
        model=model,
        lead=lead,
        season=season,
        seed=seed,
        stage=stage,
        params=doc["params"][model],
        threads=doc["threads"],
        protocol_sha256=protocol_sha,
    )
    require(
        valid_hash(protocol_sha) and all(encode(done.get(k)) == encode(v) for k, v in identity.items()),
        "Cell identity mismatch",
    )
    sec = done["elapsed_sec"]
    require(type(sec) in (float, int) and math.isfinite(sec) and sec >= 0, "Invalid elapsed time")
    require(set(done["artifacts"]) == set(filenames), "Unexpected cell artifact list")
    for k in filenames:
        require(
            valid_hash(done["artifacts"][k]) and digest(directory / k) == done["artifacts"][k],
            f"Cell artifact changed: {k}",
        )
    return done


def dev_arrays(path, sha, config, years=23):
    import numpy as np

    p, f = len(config["pre_epochs"]), len(config["ft_epochs"])
    shapes = dict(
        pred=(p, f, years),
        truth=(years,),
        fit_rmse=(p, f),
        val_rmse=(p, f),
        cmip_mse=(max(config["pre_epochs"]),),
    )
    with np.load(io.BytesIO(checked_bytes(path, sha)), allow_pickle=False) as z:
        require(len(z.files) == len(shapes) and set(z.files) == set(shapes), "Invalid dev table fields")
        arrays = {}
        for k, expected in shapes.items():
            a = z[k]
            require(
                a.dtype.kind == "f" and a.shape == expected and np.isfinite(a).all(),
                f"Invalid development array: {k}",
            )
            arrays[k] = a.astype(np.float64, copy=False)
    require(all((arrays[k] >= 0).all() for k in ("fit_rmse", "val_rmse", "cmip_mse")), "Negative error")
    err = np.sqrt(np.mean((arrays["pred"] - arrays["truth"]) ** 2, axis=-1))
    require(np.allclose(err, arrays["val_rmse"], rtol=0, atol=1e-7), "Validation errors disagree")
    return arrays


def check_dev(root, doc, protocol_sha, model, lead, season, seed, expected_sha=None):
    task = (model, lead, season, seed)
    files = ["dev.npz"] + [f"pre{epoch:02d}.pt" for epoch in doc["config"]["pre_epochs"]]
    directory = cell_dir(root, "develop", *task)
    done = _check(directory, "develop", doc, protocol_sha, task, files, expected_sha)
    start, stop = doc["splits"]["validation"]
    dev_arrays(directory / "dev.npz", done["artifacts"]["dev.npz"], doc["config"], stop - start)
    return done


def check_refit(root, doc, protocol_sha, sel, sel_sha, model, lead, season, seed):
    task = (model, lead, season, seed)
    done = _check(cell_dir(root, "refit", *task), "refit", doc, protocol_sha, task, ["model.pt"])
    chosen = sel["chosen"][model]
    source = sel["development"][key(*task)]
    dev = cell_dir(root, "develop", *task)
    prior, _ = read_record(dev / "done.json", source)
    pre = f"pre{chosen['pre_epoch']:02d}.pt"
    require(
        valid_hash(sel_sha)
        and done["selection_sha256"] == sel_sha
        and done["dev_done_sha256"] == source
        and done["pre_sha256"] == prior["artifacts"][pre] == digest(dev / pre)
        and all(encode(done[k]) == encode(v) for k, v in chosen.items()),
        "Refit provenance mismatch",
    )
    return done


def prepare(root, data_dir):
    from ocean import data, train
    from ocean_cell import models

    root, data_dir = Path(root), Path(data_dir)
    a, b = root.resolve(), data_dir.resolve()
    require(a != b and a not in b.parents and b not in a.parents, "Run and input directories overlap")
    require(not root.exists() and not root.is_symlink(), "Use a new run directory")
    settings = definition()
    train.configure_cpu(settings["threads"])
    code = sources()
    raw = data.verify_dev_checksums(data_dir)
    archives = {}
    for name in ("CMIP5", "SODA"):
        archive = data.load_archive(data_dir, name)
        archives[name] = train.archive_digest(archive)
        del archive
    params = {m: param_count(models.build(m)) for m in MODELS}
    require(sources() == code, "Core changed during preparation")
    settings.update(params=params, archives=archives, code_sha256=code, data_files=raw, runtime=runtime())
    root.mkdir(parents=True, exist_ok=False)
    h = seal(root, "protocol", settings)
    require(read_protocol(root)[1] == h, "Protocol readback failed")
    return h, params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    args = p.parse_args()
    h, params = prepare(args.root, args.data)
    print("Protocol prepared", h, params)


if __name__ == "__main__":
    main()
