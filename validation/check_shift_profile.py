"""Independently reproduce the development-only input profile and seal its review."""

import argparse
import os
from pathlib import Path
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

from validation import replay_cell as raw
from validation import replay_geo_inner as geo
from validation import replay_memory as audit
from validation.check_geo_scores import check_table
from ocean_cell import contract as seal_contract

BASELINE = "61b9c8a9a732f71ccc52af06b635e844d8678c3be5afb556e9abaaf3c74b881a"
CODE = ("ocean_shift/__init__.py", "ocean_shift/profile.py", "ocean_shift/DIAGNOSIS.md")
FILES = ("support.csv", "fields.csv", "alignment.csv")
PERIODS = (
    ("CMIP5", "CMIP5", 2, 141),
    ("1875-1924", "SODA", 2, 52),
    ("1930-1944", "SODA", 57, 72),
    ("1950-1972", "SODA", 77, 100),
)
REGIONS = ("equator", "flanks", "outside", "nino34", "tilt")
need = audit.need


def corr(x, y):
    x, y = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return ""
    x, y = x - x[0], y - y[0]
    x, y = x - x.mean(), y - y.mean()
    denom = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denom) if denom else ""


def support(source):
    result = []
    members, months = source.fields.shape[:2]
    for ch, variable in enumerate(("SSTa", "T300a")):
        wet_cells = dry_active = wet_zero = zeros = 0
        maximum = 0.0
        for m in range(members):
            block = source.fields[m, :, ch]
            wet = source.wet[m, ch]
            wet_cells += int(wet.sum())
            dry_active += int(((block != 0).any(axis=0) & ~wet).sum())
            wet_zero += int(((block == 0).any(axis=0) & wet).sum())
            zeros += int((block[:, wet] == 0).sum())
            maximum = max(maximum, float(np.max(np.abs(block))))
        need(wet_cells > 0, "empty wet mask")
        result.append(
            dict(
                source=source.name,
                variable=variable,
                members=members,
                months=months,
                wet_cells=wet_cells,
                dry_to_active=dry_active,
                wet_with_zero=wet_zero,
                zero_fraction=zeros / (wet_cells * months),
                max_abs=maximum,
            )
        )
    return result


def regional_series(source, ch):
    lat, lon = np.asarray(source.lat), np.asarray(source.lon)
    latitude = np.abs(lat[:, None])
    longitude = lon[None, :]
    pacific = (longitude >= 120) & (longitude <= 280)
    equator = pacific & (latitude <= 5)
    flanks = pacific & (latitude > 5) & (latitude <= 20)
    masks = (
        equator,
        flanks,
        ~(equator | flanks),
        (longitude >= 190) & (longitude <= 240) & (latitude <= 5),
        equator & (longitude < 200),
        equator & (longitude >= 200),
    )
    weight = np.broadcast_to(np.cos(np.deg2rad(lat.astype(np.float64)))[:, None], (len(lat), len(lon)))
    series = np.empty((len(masks), source.fields.shape[0], source.fields.shape[1]), dtype=np.float64)
    for m in range(source.fields.shape[0]):
        # Per-member conversion avoids allocating another full CMIP5 archive.
        values = source.fields[m, :, ch].reshape(source.fields.shape[1], -1).astype(np.float64)
        for i, mask in enumerate(masks):
            w = (weight * mask * source.wet[m, ch]).ravel()
            need(w.sum() > 0, "empty regional wet mask")
            series[i, m] = values @ w / w.sum()
    return np.concatenate((series[:4], (series[4] - series[5])[None]), axis=0)


def fields_rows(source, period, first, stop, ch, series):
    result = []
    for region, region_series in zip(REGIONS, series):
        for lead in range(2, 24):
            for season in range(1, 13):
                rows = np.arange(first, stop)
                target = 24 + 12 * rows + season - 1
                indexes = target[:, None] - lead + np.arange(-1, 2)
                need(
                    indexes.min() >= 0 and indexes.max() < region_series.shape[1],
                    "input calendar outside member",
                )
                z = region_series[:, indexes].mean(axis=-1).ravel()
                delta = (region_series[:, indexes[:, 2]] - region_series[:, indexes[:, 0]]).ravel()
                latest = region_series[:, indexes[:, 2]].ravel()
                y = source.labels[:, rows, season - 1].astype(np.float64).ravel()
                result.append(
                    dict(
                        period=period,
                        variable=("SSTa", "T300a")[ch],
                        region=region,
                        lead=lead,
                        season=season,
                        month=int(indexes[0, 2] % 12 + 1),
                        n=len(z),
                        mean=float(z.mean()),
                        sd=float(z.std()),
                        change=float(delta.mean()),
                        change_sd=float(delta.std()),
                        latest_mean=float(latest.mean()),
                        latest_sd=float(latest.std()),
                        target_mean=float(y.mean()),
                        target_sd=float(y.std()),
                        r=corr(z, y),
                    )
                )
    return result


def alignment_rows(source, period, first, stop, series):
    result = []
    for season in range(1, 13):
        rows = np.arange(first, stop)
        unshifted = 24 + 12 * rows + season - 1
        valid = (unshifted - 1 >= 0) & (unshifted + 3 < series.shape[1])
        rows, unshifted = rows[valid], unshifted[valid]
        need(len(rows) > 0, "empty common alignment support")
        for shift in (-1, 0, 1):
            start = unshifted + shift
            x = series[:, start[:, None] + np.arange(3)].mean(axis=-1).ravel()
            y = source.labels[:, rows, season - 1].astype(np.float64).ravel()
            d = x - y
            result.append(
                dict(
                    period=period,
                    season=season,
                    shift=shift,
                    n=len(x),
                    proxy_mean=float(x.mean()),
                    target_mean=float(y.mean()),
                    bias=float(d.mean()),
                    rmse=float(np.sqrt(np.mean(d * d))),
                    r=corr(x, y),
                )
            )
    return result


def read_profile(root):
    doc, sha = geo.seal(root, "profile")
    need(
        set(doc) == {"version", "baseline", "code", "files"}
        and type(doc["version"]) is int
        and doc["version"] == 1
        and doc["baseline"] == BASELINE,
        "profile metadata differs",
    )
    need(set(doc["code"]) == set(CODE) and set(doc["files"]) == set(FILES), "profile manifest differs")
    for name in CODE:
        audit.signed(geo.REPO / name, doc["code"][name])
    payloads = {name: geo.signed_payload(root / name, doc["files"][name]) for name in FILES}
    return doc, sha, payloads


def run(root, previous, data):
    root, previous, data = map(Path, (root, previous, data))
    paths = [p.resolve() for p in (root, previous, data)]
    need(
        all(
            a != b and a not in b.parents and b not in a.parents
            for i, a in enumerate(paths)
            for b in paths[i + 1 :]
        ),
        "directories overlap",
    )
    checker_sha = audit.hash_file(Path(__file__))
    profile, sha, payloads = read_profile(root)
    protocol, ph = geo.seal(previous, "protocol")
    need(ph == BASELINE, "unexpected baseline protocol")
    sources = raw.verify_sources(data, geo.REPO, ("CMIP5", "SODA"))
    audit.same(
        protocol["raw"],
        {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in sources.items()},
        "source receipts differ",
    )
    output = {name: [] for name in FILES}
    for name in ("CMIP5", "SODA"):
        source = geo.load_source(data, name)
        audit.same(
            raw.archive_fingerprint(source, name), protocol["archives"][name], "source archive differs"
        )
        output["support.csv"].extend(support(source))
        series = [regional_series(source, ch) for ch in range(2)]
        for period, archive, first, stop in PERIODS:
            if archive == name:
                for ch in range(2):
                    output["fields.csv"].extend(fields_rows(source, period, first, stop, ch, series[ch]))
                output["alignment.csv"].extend(alignment_rows(source, period, first, stop, series[0][3]))
        del source, series
    for name in FILES:
        check_table(payloads[name], output[name], name)
    need(
        read_profile(root) == (profile, sha, payloads)
        and geo.seal(previous, "protocol")[1] == ph
        and audit.hash_file(Path(__file__)) == checker_sha,
        "artifacts changed during review",
    )
    return dict(
        version=1, profile=sha, checker=checker_sha, rows={name: len(output[name]) for name in FILES}
    )


def publish(root, doc):
    sha = seal_contract.seal(root, "profile_review", doc)
    need(geo.seal(root, "profile_review") == (doc, sha), "review readback differs")
    return sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "previous", "data"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        doc = run(args.root, args.previous, args.data)
        print("profile review PASS", publish(args.root, doc))
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        TypeError,
        IndexError,
        EOFError,
    ) as exc:
        print(f"profile review FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
