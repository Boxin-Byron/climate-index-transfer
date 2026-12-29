"""Audit masks, calendars and the physical distribution of the locked development inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from ocean import data as source
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import branch_stats as bs, contract as geo, report
from ocean_rank.train import BASELINE

CODE = ("ocean_shift/__init__.py", "ocean_shift/profile.py", "ocean_shift/DIAGNOSIS.md")
VARS = ("SSTa", "T300a")
REGIONS = ("equator", "flanks", "outside", "nino34", "tilt")
PERIODS = (("1875-1924", "inner_fit"), ("1930-1944", "inner_val"), ("1950-1972", "outer_val"))
SIZES = {"support.csv": 4, "fields.csv": 10560, "alignment.csv": 144}


def masks(lat, lon):
    lat, lon = np.abs(lat[:, None]), lon[None, :] % 360
    e = (lat <= 5) & (lon >= 120) & (lon <= 280)
    flank = (lat > 5) & (lat <= 20) & (lon >= 120) & (lon <= 280)
    return e, flank, ~(e | flank)


def proxies(a):
    e, p, z = masks(a.lat, a.lon)
    lon = a.lon[None, :]
    zones = np.stack([e, p, z, e & (lon >= 190) & (lon <= 240), e & (lon < 200), e & (lon >= 200)])
    area = np.cos(np.deg2rad(a.lat.astype(float)))[:, None]
    w = a.wet[:, :, None] * zones * area
    total = w.sum((-2, -1), keepdims=True)
    require((total > 0).all(), "Empty wet area")
    w = w / total
    w[:, :, 4] -= w[:, :, 5]
    return np.einsum("mtcij,mcrij->crmt", a.fields, w[:, :, :5], dtype=np.float64, optimize=False)


def summarize(a):
    support, fields, alignment = [], [], []
    m, n = a.fields.shape[:2]
    for i, var in enumerate(VARS):
        v = a.fields[:, :, i]
        wet = a.wet[:, i]
        count = np.count_nonzero(v == 0, axis=1)
        support.append(
            dict(
                source=a.name,
                variable=var,
                members=m,
                months=n,
                wet_cells=int(wet.sum()),
                dry_to_active=int(((count < n) & ~wet).sum()),
                wet_with_zero=int(((count > 0) & wet).sum()),
                zero_fraction=count[wet].sum() / (n * wet.sum()),
                max_abs=float(np.max(np.abs(v))),
            )
        )
    x = proxies(a)
    for period, split in (("CMIP5", "CMIP5"),) if a.name == "CMIP5" else PERIODS:
        rows = np.arange(*geo.SPLITS[split])
        y = a.labels[:, rows].astype(np.float64)
        center = 12 * rows[:, None] + 25 + np.arange(12)[None, :]
        for ch, var in enumerate(VARS):
            for k, key in enumerate(REGIONS):
                for lead in geo.LEADS:
                    last = center - lead
                    require(last.min() >= 2 and last.max() < n, "Window crosses archive")
                    v = x[ch, k][:, last[..., None] + np.arange(-2, 1)]
                    mean = v.mean(-1).reshape(-1, 12)
                    step = (v[..., -1] - v[..., 0]).reshape(-1, 12)
                    truth = y.reshape(-1, 12)
                    r = bs._correlation(mean, truth)
                    for j in range(12):
                        z, d, t = mean[:, j], step[:, j], truth[:, j]
                        fields.append(
                            dict(
                                period=period,
                                variable=var,
                                region=key,
                                lead=lead,
                                season=j + 1,
                                month=int(last[0, j] % 12 + 1),
                                n=len(t),
                                mean=z.mean(),
                                sd=z.std(),
                                change=d.mean(),
                                change_sd=d.std(),
                                latest_mean=v[:, :, j, -1].mean(),
                                latest_sd=v[:, :, j, -1].std(),
                                target_mean=t.mean(),
                                target_sd=t.std(),
                                r=r[j],
                            )
                        )
        for j in range(12):
            for shift in (-1, 0, 1):
                seq = center[:, j, None] + shift + np.arange(-1, 2)
                valid = (center[:, j] >= 2) & (center[:, j] + 2 < n)
                z = x[0, 3][:, seq[valid]].mean(-1).ravel()
                t = y[:, valid, j].ravel()
                alignment.append(
                    dict(
                        period=period,
                        season=j + 1,
                        shift=shift,
                        n=len(z),
                        proxy_mean=z.mean(),
                        target_mean=t.mean(),
                        bias=(z - t).mean(),
                        rmse=bs._rmse(z, t),
                        r=bs._correlation(z, t),
                    )
                )
    return support, fields, alignment


def verified(root):
    meta, h = base.read_seal(root, "profile")
    check, review = base.read_seal(root, "profile_review")
    require(
        meta["version"] == 1
        and meta["baseline"] == BASELINE["protocol"]
        and meta["code"] == geo.hashes(CODE)
        and meta["files"] == {f: base.digest(root / f) for f in SIZES}
        and check
        == dict(
            version=1,
            profile=h,
            checker=base.digest(base.REPO / "validation/check_shift_profile.py"),
            rows=SIZES,
        ),
        "Input review differs",
    )
    return review


def run(root, previous, data):
    require(
        not root.exists()
        and not root.is_symlink()
        and root.resolve().parent == previous.resolve().parent
        and data.resolve() != root.resolve()
        and data.resolve() not in root.resolve().parents,
        "Use a fresh sibling analysis directory",
    )
    doc, ph = geo.protocol(previous)
    code = geo.hashes(CODE)
    require(
        ph == BASELINE["protocol"] and source.verify_dev_checksums(data) == doc["raw"], "Raw inputs changed"
    )
    tables = {name: [] for name in SIZES}
    for name in ("CMIP5", "SODA"):
        audit = summarize(cells.load_verified_archive(data, doc, name))
        for rows, part in zip(tables.values(), audit):
            rows.extend(part)
    require(
        {name: len(v) for name, v in tables.items()} == SIZES and geo.hashes(CODE) == code,
        "Profile coverage or code changed",
    )
    root.mkdir()
    for name, rows in tables.items():
        for row in rows:
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    row[k] = round(float(v), 12)
        base.publish(root / name, report.csv_bytes(rows))
        print(name, len(rows), flush=True)
    return base.seal(
        root,
        "profile",
        dict(version=1, baseline=ph, code=code, files={k: base.digest(root / k) for k in SIZES}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "data"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    print("Profile", run(a.root, a.previous, a.data))
