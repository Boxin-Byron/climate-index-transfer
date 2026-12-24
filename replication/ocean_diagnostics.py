"""Read-only diagnostics for the April–June GODAS fields and archived DJF predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from _archive import ARCHIVE, DATA, new_directory, observed_labels, read_members, unique


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, help="New directory for ocean_diagnostics.json")
    args = parser.parse_args()
    from scipy.io import netcdf_file

    winter = observed_labels(args.data_dir)[2:, 11]
    with netcdf_file(unique(args.data_dir, "GODAS.input*.nc"), mmap=False) as nc:
        ds = nc.variables
        lat = ds["lat"][10:13]
        lon = ds["lon"][28:55]
        np.testing.assert_array_equal(lat, [-5, 0, 5])
        np.testing.assert_array_equal(lon, np.arange(140, 271, 5))
        result = dict(lon=lon.tolist(), truth=winter.tolist(), regions={})
        for var in ("sst", "t300"):
            temp = ds[var][2:, 27:30, 10:13, 28:55].astype(float)
            assert temp.shape == (34, 3, 3, 27) and np.max(abs(temp)) < 100
            field = np.average(temp.mean(1), axis=1, weights=np.cos(np.deg2rad(lat)))
            result[var] = [np.corrcoef(a, winter)[0, 1] for a in field.T]
            region = field[:, (lon >= 190) & (lon <= 240)].mean(1)
            result["regions"][var] = np.corrcoef(region, winter)[0, 1]
            np.testing.assert_allclose(ds[var][2:-1, 27:30, 10:13, 28:55], ds[var][3:, 15:18, 10:13, 28:55])
    members, truth = read_members(args.archive)
    np.testing.assert_array_equal(truth[-1], winter)
    for key, values in zip(("CMIP5", "SODA"), members.mean((1, 2))):
        result[key] = values[-1].tolist()
    assert np.isfinite(np.array([result["sst"], result["t300"]])).all()
    print(result["regions"])
    print("DJF correlation", np.corrcoef(winter, result["SODA"])[0, 1])
    if args.out:
        (new_directory(args.out) / "ocean_diagnostics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
