"""Create *proxy* seasonal labels from the preprocessed Ham-style 5° SST files.

Usage: python build_labels.py --data path/to/netcdf [--out path/to/labels]
Without --out all processing is read-only. No network calls are made.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from climate_indices import BOXES, NAMES, area_weights, climate_indices, seasonal_labels


# Per-source member length is tied to these files, not inferred from the
# monotonically increasing time coordinate of the concatenated CMIP5 file.
DATASETS = {
    "CMIP5": ("sst1", 21, 141, 1861),
    "SODA": ("sst", 1, 100, 1871),
    "GODAS": ("sst", 1, 36, 1980),
}


def stitch(member):
    """Check exact 24-month overlaps; retain each physical month only once."""
    if member.ndim != 4 or member.shape[1] != 36 or not member.shape[0]:
        raise ValueError("Expected [year, 36, latitude, longitude] windows")
    if not np.isfinite(member).all() or np.any(np.abs(member) > 100):
        raise ValueError("Unexpected missing value or implausible SST anomaly")
    if not np.array_equal(member[1:, :24], member[:-1, 12:]):
        raise ValueError("Discontinuous 24-month SST overlap within a member")
    n, _, ny, nx = member.shape
    return np.concatenate([member[:, :12].reshape(n * 12, ny, nx), member[-1, 12:]])


def _support(lat, lon, ocean):
    support = {}
    for name, box in BOXES.items():
        w = area_weights(lat, lon, box)
        support[name] = {
            "intersecting_cells": int((w > 0).sum()),
            "used_cells": int(((w > 0) & ocean).sum()),
            "retained_box_area": float(w[ocean].sum() / w.sum()),
        }
    return support


def build(data_dir, source):
    var, n_member, rows, start = DATASETS[source]
    matches = list(data_dir.glob(f"{source}.input.36mon.{start}_{start + rows - 1}.nc"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {source} input under {data_dir}, got {len(matches)}")
    path = matches[0]
    y = {name: np.full((n_member * rows, 12), np.nan, dtype="<f4") for name in NAMES}
    audit = dict(file=path.name, input_start_year=start, variable=var, rows_per_member=rows,
                 target_start_year=start + 2, target_last_year=start + rows + 1, members=[])
    with netcdf_file(str(path), "r", mmap=True) as ds:
        lat = ds.variables["lat"][:].copy()
        lon = ds.variables["lon"][:].copy()
        if not np.array_equal(lat, np.arange(-55, 61, 5)) or not np.array_equal(lon, np.arange(0, 360, 5)):
            raise ValueError(f"{source} grid does not match the audited 5-degree file")
        if ds.variables[var].dimensions != ("time", "lev", "lat", "lon"):
            raise ValueError(f"{source} unexpected SST dimension order")
        if ds.variables[var].shape != (n_member * rows, 36, len(lat), len(lon)):
            raise ValueError(f"{source} unexpected SST shape")
        if not np.array_equal(ds.variables["lev"][:], np.arange(1, 37)):
            raise ValueError(f"{source} unexpected month sequence")
        previous_tail = None
        for k in range(n_member):
            section = slice(k * rows, (k + 1) * rows)
            block = ds.variables[var][section].astype(np.float32, copy=True)
            if previous_tail is not None and np.array_equal(previous_tail, block[0, :24]):
                raise ValueError(f"{source} member break missing before row {section.start}")
            previous_tail = block[-1, 12:].copy()
            ssta = stitch(block)
            del block
            # Freeze support from the first year alone. Later observations can
            # fail the audit, but never update the mask or tune the labels.
            ocean = np.any(ssta[:12] != 0, axis=0)
            if np.any(ssta[:, ~ocean] != 0):
                raise ValueError(f"{source} member {k}: initially zero cells change over time")
            audit["members"].append(dict(segment=k, row_start=section.start,
                                         row_stop_exclusive=section.stop,
                                         zero_cells=int((~ocean).sum()),
                                         box_support=_support(lat, lon, ocean)))
            for name, series in climate_indices(ssta, lat, lon, ocean_mask=ocean).items():
                labels = seasonal_labels(series)
                if (labels.shape != (rows, 12) or not np.isnan(labels[-1, -2:]).all()
                        or not np.isfinite(labels.ravel()[:-2]).all()):
                    raise ValueError(f"{source} member {k}: unexpected missing {name} season")
                y[name][section] = labels
    audit["finite_seasons_per_index"] = int(np.isfinite(y["ATL3"]).sum())
    return y, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory of NetCDF input files")
    parser.add_argument("--out", type=Path, help="Server output directory. Omit for read-only audit")
    args = parser.parse_args()
    audit = dict(
        kind="5-degree SST proxy, no observational rebasing",
        bounds_south_north_west_east=BOXES,
        months="First target month identifies year and column, JFM=0 ... DJF=11",
        support="Exclude cells identically zero in initial 12 months of each segment",
        sources={},
    )
    outputs = {}
    for source in DATASETS:
        y, info = build(args.data, source)
        audit["sources"][source] = info
        outputs[source] = y
        print(source, y["ATL3"].shape, f"{info['finite_seasons_per_index']} valid seasons per index")
        for box in BOXES:
            keep = [m["box_support"][box]["retained_box_area"] for m in info["members"]]
            print(f"  {box} retained box area = {min(keep):.4%} ... {max(keep):.4%}")
    if args.out is not None:
        files = {args.out / name / f"{src}.npy": values[name]
                 for src, values in outputs.items() for name in NAMES}
        manifest = args.out / "label_audit.json"
        if manifest.exists() or any(f.exists() for f in files):
            raise FileExistsError("Choose a new output location to preserve existing labels")
        for path, values in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.save(stream, values, allow_pickle=False)
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(audit, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
