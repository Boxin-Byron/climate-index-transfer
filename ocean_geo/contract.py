"""Bind the geographic experiment to its code and two development sources."""

from __future__ import annotations

import argparse
from dataclasses import replace
import io
from pathlib import Path

from ocean_cell import contract as base
from ocean_cell.contract import require

MODELS, SEEDS, LEADS, SEASONS = base.MODELS, base.SEEDS, base.LEADS, base.SEASONS
PRE = (1, 4)
MODES = ("source", "ridge")
BANDS = ((2, 6), (7, 12), (13, 23))
PARAMS = {"A": 3057, "B": 2865, "C": 3041}
SPLITS = {
    "CMIP5": [2, 141],
    "inner_fit": [2, 52],
    "inner_val": [57, 72],
    "outer_fit": [2, 72],
    "outer_val": [77, 100],
}
CONFIG = dict(
    batch=32,
    lr=0.003,
    weight_decay=0.01,
    clip=1.0,
    dropout=0.1,
    ridge=1.0,
    scale_floor=1e-6,
    draws=10000,
    block_years=3,
    bootstrap_seed=20261228,
)
CORE = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/train.py",
    "ocean_cell/__init__.py",
    "ocean_cell/training.py",
    "ocean_cell/contract.py",
    "ocean_cell/DESIGN.md",
    "scripts/cell_batch.py",
    "docs/zenodo-4646653.json",
    "ocean_geo/__init__.py",
    "ocean_geo/grid.py",
    "ocean_geo/models.py",
    "ocean_geo/contract.py",
    "ocean_geo/train.py",
    "ocean_geo/PLAN.md",
)
INNER_NAMES = ("pre01.pt", "pre04.pt", "inner.npz")


def definition():
    return dict(
        name="independent-ocean-geography-v1",
        models=list(MODELS),
        seeds=list(SEEDS),
        leads=list(LEADS),
        seasons=list(SEASONS),
        pre_epochs=list(PRE),
        modes=list(MODES),
        bands=[list(x) for x in BANDS],
        points_per_member=264,
        months=3,
        threads=1,
        params=PARAMS,
        config=CONFIG,
        splits=SPLITS,
    )


def hashes(names=CORE):
    return {name: base.digest(base.REPO / name) for name in names}


def protocol(root):
    doc, ph = base.read_seal(Path(root), "protocol")
    for k, v in definition().items():
        require(base.encode(v) == base.encode(doc.get(k)), f"Wrong experimental definition: {k}")
    require(doc["code"] == hashes() and doc["runtime"] == base.runtime(), "Source or environment changed")
    require(
        set(doc["archives"]) == {"CMIP5", "SODA"}
        and all(base.valid_hash(x["sha256"]) for x in doc["archives"].values()),
        "Expected only development archives",
    )
    return doc, ph


def setup(root, data):
    from ocean import train
    from ocean import data as source
    from ocean_geo.models import build

    root, data = Path(root), Path(data)
    a, b = root.resolve(), data.resolve()
    require(a != b and a not in b.parents and b not in a.parents, "Input and output overlap")
    require(not root.exists() and not root.is_symlink(), "Use a new run directory")
    train.configure_cpu(1)
    doc = definition()
    code = hashes()
    raw = source.verify_dev_checksums(data)
    archives = {}
    for name in ("CMIP5", "SODA"):
        x = source.load_archive(data, name)
        archives[name] = train.archive_digest(x)
        del x
    require({m: base.param_count(build(m)) for m in MODELS} == PARAMS, "Architecture budget changed")
    require(hashes() == code, "Code changed")
    doc.update(archives=archives, raw=raw, code=code, runtime=base.runtime())
    root.mkdir(parents=True)
    ph = base.seal(root, "protocol", doc)
    require(protocol(root)[1] == ph, "Unreadable protocol")
    return ph


def inner_source(soda):
    # Stricter than using row bounds alone: no later targets or frames are
    # available to the fitting code once the source has been authenticated.
    stop = SPLITS["inner_val"][1]
    require(soda.name == "SODA" and soda.labels.shape == (1, 100, 12), "Expected full SODA archive")
    return replace(
        soda, labels=soda.labels[:, :stop].copy(), fields=soda.fields[:, : stop * 12 + 24].copy()
    )


def cell(root, stage, key):
    return base.cell_dir(root, stage, key.model, key.lead, key.season, key.seed)


def identifier(key):
    return base.key(key.model, key.lead, key.season, key.seed)


def check(root, stage, key, ph, names, signed=None):
    path = cell(root, stage, key)
    require(set(z.name for z in path.iterdir()) == set(names) | {"done.json"}, "Unexpected files in cell")
    record, h = base.read_record(path / "done.json", signed)
    expected = dict(id=identifier(key), stage=stage, protocol=ph, params=PARAMS[key.model])
    require(
        all(base.encode(record.get(k)) == base.encode(v) for k, v in expected.items()),
        "Record belongs to a different task",
    )
    require(set(record["artifacts"]) == set(names), "Wrong artifact list")
    require(
        all(base.digest(path / name) == value for name, value in record["artifacts"].items()),
        "Artifact mismatch",
    )
    return record, h


def read_arrays(path, digest, shapes):
    import numpy as np

    with np.load(io.BytesIO(base.checked_bytes(path, digest)), allow_pickle=False) as a:
        require(len(a.files) == len(shapes) and set(a.files) == set(shapes), "Wrong NPZ keys")
        entries = {n: a[n] for n in a.files}
    for n, q in entries.items():
        require(
            q.shape == shapes[n] and q.dtype.kind == "f" and np.isfinite(q).all(), f"Invalid array: {n}"
        )
    return entries


def inner_receipt(root, key, ph, signed=None):
    import numpy as np

    record, h = check(root, "develop", key, ph, INNER_NAMES, signed)
    require(
        record["n_pre"] == 2919
        and record["n_fit"] == 50
        and record["n_val"] == 15
        and record["updates"] == 368,
        "Wrong example counts",
    )
    shapes = dict(
        truth=(65,),
        base=(2, 65),
        features=(2, 65, 16),
        fit_pred=(2, 2, 50),
        pred=(2, 2, 15),
        center=(2, 16),
        scale=(2, 16),
        theta=(2, 17),
        epoch_mse=(4,),
    )
    a = read_arrays(cell(root, "develop", key) / "inner.npz", record["artifacts"]["inner.npz"], shapes)
    require(
        (a["scale"] >= 0).all() and (a["epoch_mse"] >= 0).all(), "Invalid feature scales or training losses"
    )
    for i in range(2):
        full = np.concatenate([a["fit_pred"][i], a["pred"][i]], axis=-1)
        require(np.array_equal(a["base"][i], full[0]), "Changed source prediction")
        y = a["truth"][:50]
        xx = a["features"][i].astype(np.float64)
        mu, sd = xx[:50].mean(0), xx[:50].std(0)
        require(
            np.allclose(mu, a["center"][i], rtol=0, atol=1e-10)
            and np.allclose(sd, a["scale"][i], rtol=0, atol=1e-10),
            "Coefficients fitted outside inner fitting years",
        )
        z = np.divide(xx - mu, sd, out=np.zeros_like(xx), where=sd > CONFIG["scale_floor"])
        aug = np.c_[z, np.ones(len(z))]
        theta = a["theta"][i]
        require(np.allclose(full[0] + aug @ theta, full[1], rtol=0, atol=1e-8), "Wrong transfer prediction")
        first_order = aug[:50].T @ (full[1, :50] - y) / 50 + CONFIG["ridge"] * theta
        require(np.max(np.abs(first_order)) < 1e-8, "Ridge residual normal equations fail")
    return record, h, a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    a = p.parse_args()
    print("Sealed protocol", setup(a.root, a.data))


if __name__ == "__main__":
    main()
