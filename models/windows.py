"""Lag-7 seasonal windows from the archived DL_ENSO files. No downloads."""
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file
import torch


LEAD = 7
SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()
FIRST = 23 - LEAD
INPUT_FILES = {
    "CMIP5": "CMIP5.input.36mon.1861_2001.nc",
    "SODA": "SODA.input.36mon.1871_1970.nc",
    "GODAS": "GODAS.input.36mon.1980_2015.nc",
}
LABEL_FILES = {
    "CMIP5": "CMIP5.label.12mon.1863_2003.nc",
    "SODA": "SODA.label.12mon.1873_1972.nc",
    "GODAS": "GODAS.label.12mn_3mv.1982_2017.nc",
}
ROWS = {"CMIP5": 2961, "SODA": 100, "GODAS": 36}


def load_labels(data, source, target_dir=None):
    """Accept aligned external labels [original record, JFM ... DJF], NaN=missing."""
    if target_dir is not None:
        y = np.load(Path(target_dir) / f"{source}.npy", allow_pickle=False)
        y = np.asarray(y, dtype=np.float32)
    else:
        with netcdf_file(Path(data) / LABEL_FILES[source], mmap=True) as ds:
            np.testing.assert_array_equal(ds.variables["lev"].data, np.arange(1, 13))
            y = ds.variables["pr"].data[:, :, 0, 0].astype("f4")
        alternate = Path(data) / "GODAS.label.12mon.1982_2017.nc"
        if source == "GODAS" and alternate.exists():
            with netcdf_file(alternate, mmap=True) as ds:
                np.testing.assert_array_equal(y, ds.variables["pr"].data[:, :, 0, 0])
        if not np.isfinite(y).all():
            raise ValueError(f"Unexpected missing reference labels for {source}")
    if y.shape != (ROWS[source], 12) or np.isinf(y).any() or (np.abs(y) > 100).any():
        raise ValueError(f"Invalid {source} labels: expected [{ROWS[source]}, 12] in degC")
    return y


def load_fields(data, source, rows):
    """Read just 14 input months once. Return [record, season, step, field, lat, lon]."""
    with netcdf_file(Path(data) / INPUT_FILES[source], mmap=True) as ds:
        np.testing.assert_array_equal(ds.variables["lev"].data, np.arange(1, 37))
        np.testing.assert_array_equal(ds.variables["lat"].data, np.arange(-55, 61, 5))
        np.testing.assert_array_equal(ds.variables["lon"].data, np.arange(0, 360, 5))
        keys = ("sst1" if source == "CMIP5" else "sst", "t300")
        n = len(range(*rows.indices(ROWS[source])))
        x = np.empty((n, 14, 2, 24, 72), dtype=np.float32)
        for channel, key in enumerate(keys):
            if ds.variables[key].shape != (ROWS[source], 36, 24, 72):
                raise ValueError(f"Incorrect {source} shape for {key}")
            x[:, :, channel] = ds.variables[key].data[rows, FIRST:FIRST + 14]
    if not np.isfinite(x).all() or x.min() < -100 or x.max() > 100:
        raise ValueError(f"Nonfinite or invalid field in {source}")
    return torch.from_numpy(x).unfold(1, 3, 1).movedim(-1, 2)


def samples(data, source, target_dir=None, smoke=False):
    """Return overlapping views. Row and target month indices always travel together."""
    if source == "GODAS" and smoke:
        raise ValueError("Smoke tests must not read GODAS")
    rows = slice(2, 36) if source == "GODAS" else slice(0, 8 if smoke else None)
    y = torch.from_numpy(load_labels(data, source, target_dir)[rows])
    valid = torch.isfinite(y).nonzero(as_tuple=False)
    if not len(valid):
        raise ValueError(f"No valid {source} targets")
    return load_fields(data, source, rows), y, valid
