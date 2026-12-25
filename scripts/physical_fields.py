"""Build, validate, and fold-standardize daily wind and EN4 salinity fields.

Design invariants:
- Python 3.9 compatible; module top level imports only the standard library so
  both package imports (``scripts.physical_fields``) and direct execution
  (``python -B scripts/physical_fields.py``) work with zero extra dependencies.
- Third-party libraries (``numpy``, ``netCDF4``) are imported lazily inside
  functions.
- All 70 annual source archives (NCEP/NCAR R1 daily 10m U-wind and Met Office
  EN4.2.2 g10 annual zips for 1983..2017) are verified against sibling
  ``<filename>.sha256`` sidecars before any scientific data are read.
- Lead-7 calendar covers target starts 1984-01..2017-12 (408 samples). For
  target stamp ``t`` and last ocean month ``o = t - 6``, wind covers
  ``(o-3, o-2, o-1)`` (1983-04..2017-05, 410 months, 12,480 valid days) and
  salinity uses a conservative lag ``(o-4, o-3, o-2)`` (1983-03..2017-04,
  410 months).
- ``fields.npz`` keeps trailing invalid day slots strictly ``NaN``;
  ``make_physical_fold`` pools valid days directly per calendar month across
  deduplicated training months and zeroes invalid trailing slots only in the
  returned fold tensor while preserving true month lengths in ``days``.
- ``run.json`` and ``qc.csv`` contain no machine paths and no monthly/daily
  series or single-point dumps.
"""

import argparse
import calendar
import csv
import datetime
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import zipfile


SCHEMA_VERSION = "physical_fields_v1"

LEAD = 7
OCEAN_LAG = 6
RELEASE_DELAY_MONTHS = 1

FIRST_TARGET_YEAR = 1984
LAST_TARGET_YEAR = 2017
N_YEARS = 34
N_MONTHS = 12
N_SAMPLES = 408

SOURCE_FIRST_YEAR = 1983
SOURCE_LAST_YEAR = 2017
N_SOURCE_YEARS = 35

EVAL_FIRST_YEAR = 2000
EVAL_LAST_YEAR = 2017

EXPECTED_NPZ_KEYS: Tuple[str, ...] = (
    "wind",
    "days",
    "salt",
    "weight",
    "wind_stamps",
    "salt_stamps",
    "window",
)

N_MONTHS_SERIES = 410
MAX_DAYS = 31
EXPECTED_TOTAL_WIND_DAYS = 12480
N_WIND_BANDS = 8
MAX_ABS_WIND = 100.0

WIND_LAT_LEN = 94
WIND_LON_LEN = 192
WIND_LAT_SOUTH = -5.0
WIND_LAT_NORTH = 5.0
WIND_BAND_EDGES: Tuple[Tuple[float, float], ...] = tuple(
    (float(130 + 10 * b), float(140 + 10 * b)) for b in range(N_WIND_BANDS)
)

EN4_MEMBER_RE = re.compile(r"^EN\.4\.2\.2\.f\.analysis\.g10\.(\d{4})(\d{2})\.nc$")
EN4_DEPTH_LEN = 42
EN4_LAT_LEN = 173
EN4_LON_LEN = 360
EN4_LAT_NORTH = 5.0
EN4_LAT_SOUTH = -5.0
EN4_LON_WEST = 150.0
EN4_LON_EAST = 180.0
EN4_TARGET_LAT_LEN = 11
EN4_TARGET_LON_LEN = 31
EN4_SURF_DEPTH_IDX = 0
EN4_DEEP_DEPTH_IDX = 4
EN4_EXPECTED_SURF_DEPTH_M = 5.02159
EN4_EXPECTED_DEEP_DEPTH_M = 45.44776
EN4_DEPTH_UNITS: Set[str] = {"m", "meter", "meters", "metre", "metres"}
EN4_SALT_MIN = 0.0
EN4_SALT_MAX = 50.0

ALLOWED_CALENDARS: Set[str] = {"standard", "gregorian", "proleptic_gregorian"}
HEX_CHARS = set("0123456789abcdef")

QC_HEADER: Tuple[str, ...] = (
    "product",
    "variable",
    "level",
    "period",
    "n_months",
    "n_values",
    "coverage_start",
    "coverage_end",
    "unit",
    "mean",
    "std",
    "median",
    "min",
    "max",
)

WEIGHT_QC_PERIODS: Tuple[Tuple[str, int, int], ...] = (
    ("1983-1999", 1983, 1999),
    ("2000-2006", 2000, 2006),
    ("2007-2017", 2007, 2017),
)

DEFAULT_DATA_DIR = Path("data/external")


def _import_numpy() -> Any:
    import numpy as np

    return np


def _import_netcdf4() -> Any:
    import netCDF4 as nc

    return nc


def _validate_non_bool_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def stamp(year: int, month: int) -> int:
    """Convert calendar (year, month) to a monotonic integer month index."""
    y = _validate_non_bool_int("year", year)
    m = _validate_non_bool_int("month", month)
    if not (1 <= m <= 12):
        raise ValueError(f"month out of range 1..12: {(y, m)!r}")
    return 12 * y + m - 1


def stamp_to_ym(st: int) -> Tuple[int, int]:
    """Convert a monotonic integer month index back to (year, month)."""
    s = _validate_non_bool_int("st", st)
    y, m0 = divmod(s, 12)
    return y, m0 + 1


def month_label(st: int) -> str:
    """Format a monotonic month stamp as YYYY-MM."""
    y, m = stamp_to_ym(st)
    return f"{y:04d}-{m:02d}"


FIRST_WIND_STAMP = stamp(1983, 4)
LAST_WIND_STAMP = stamp(2017, 5)
FIRST_SALT_STAMP = stamp(1983, 3)
LAST_SALT_STAMP = stamp(2017, 4)


def _is_hex_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in HEX_CHARS for ch in value)
    )


def _atomic_write_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Atomically write raw bytes via a sibling temporary file."""
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
        try:
            os.chmod(str(path), mode)
        except OSError:
            pass
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest using 1 MiB streaming reads."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256_sidecar(sidecar_path: Path, expected_filename: str) -> str:
    """Parse and validate a single-entry ``<filename>.sha256`` sidecar file."""
    sc_path = Path(sidecar_path)
    if not sc_path.is_file():
        raise ValueError(f"Missing SHA-256 sidecar file: {sc_path.name}")
    try:
        text = sc_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Failed to read SHA-256 sidecar {sc_path.name}: {exc}"
        ) from exc

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(
            f"Expected exactly 1 non-empty line in {sc_path.name}, got {len(lines)}"
        )
    parts = lines[0].split()
    if len(parts) not in (1, 2):
        raise ValueError(
            f"Malformed SHA-256 sidecar line in {sc_path.name}: expected 1 or 2 fields"
        )
    digest = parts[0].lower()
    if not _is_hex_sha256(digest):
        raise ValueError(f"Invalid SHA-256 hex digest in {sc_path.name}")
    if len(parts) == 2:
        raw_name = parts[1].lstrip("*")
        norm_name = raw_name.replace("\\", "/")
        if (
            not norm_name
            or norm_name.endswith("/")
            or PurePosixPath(norm_name).name != expected_filename
        ):
            raise ValueError(
                f"Sidecar filename mismatch in {sc_path.name}: "
                f"expected {expected_filename!r}, got {parts[1]!r}"
            )
    return digest


def verify_source_sha256(file_path: Path) -> str:
    """Verify a source archive against its sibling ``<filename>.sha256`` sidecar."""
    src_path = Path(file_path)
    if not src_path.is_file():
        raise ValueError(f"Missing required source file: {src_path.name}")
    sidecar_path = src_path.parent / f"{src_path.name}.sha256"
    expected = parse_sha256_sidecar(sidecar_path, src_path.name)
    actual = sha256_file(src_path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {src_path.name}: "
            f"expected {expected}, got {actual}"
        )
    return actual


def _check_unmasked_finite_1d(values: Any, name: str) -> Any:
    np = _import_numpy()
    if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
        raise ValueError(f"{name} contains masked values")
    arr = np.asarray(np.ma.getdata(values), dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 1-D array")
    return arr


def _expected_gaussian_lat() -> Any:
    np = _import_numpy()
    nodes, _ = np.polynomial.legendre.leggauss(WIND_LAT_LEN)
    return np.rad2deg(np.arcsin(nodes))[::-1]


def compute_wind_band_weights(lat: Any, lon: Any) -> Tuple[Any, Any]:
    """Validate T62 Gaussian grid and compute spherical overlap weights (w_lat, w_lon)."""
    np = _import_numpy()
    lat_arr = _check_unmasked_finite_1d(lat, "wind lat")
    lon_arr = _check_unmasked_finite_1d(lon, "wind lon")

    if lat_arr.size != WIND_LAT_LEN:
        raise ValueError(
            f"Expected wind lat length {WIND_LAT_LEN}, got {lat_arr.size}"
        )
    if not np.all(np.diff(lat_arr) < 0.0):
        raise ValueError("wind lat must be strictly decreasing (north to south)")
    exp_lat = _expected_gaussian_lat()
    if not np.allclose(lat_arr, exp_lat, atol=1e-3, rtol=0.0):
        raise ValueError("wind lat does not match T62 Gaussian latitudes")

    if lon_arr.size != WIND_LON_LEN:
        raise ValueError(
            f"Expected wind lon length {WIND_LON_LEN}, got {lon_arr.size}"
        )
    exp_lon = np.arange(WIND_LON_LEN, dtype=np.float64) * 1.875
    if not np.allclose(lon_arr, exp_lon, atol=1e-5, rtol=0.0):
        raise ValueError("wind lon does not match 0..358.125 step 1.875")

    lat_mids = 0.5 * (lat_arr[:-1] + lat_arr[1:])
    north_edge = np.concatenate(([90.0], lat_mids))
    south_edge = np.concatenate((lat_mids, [-90.0]))
    ov_s = np.maximum(WIND_LAT_SOUTH, south_edge)
    ov_n = np.minimum(WIND_LAT_NORTH, north_edge)
    lat_strip = np.maximum(
        0.0,
        np.sin(np.deg2rad(ov_n)) - np.sin(np.deg2rad(ov_s)),
    )
    expected_lat_area = float(
        np.sin(np.deg2rad(WIND_LAT_NORTH)) - np.sin(np.deg2rad(WIND_LAT_SOUTH))
    )
    lat_total = float(lat_strip.sum())
    if not np.isclose(lat_total, expected_lat_area, rtol=1e-7, atol=0.0):
        raise ValueError("Gaussian latitude overlap does not cover [-5, 5]")
    w_lat = lat_strip / lat_total

    lon_ext = np.concatenate(([lon_arr[-1] - 360.0], lon_arr, [lon_arr[0] + 360.0]))
    west_edge = 0.5 * (lon_ext[:-2] + lon_ext[1:-1])
    east_edge = 0.5 * (lon_ext[1:-1] + lon_ext[2:])
    w_lon = np.zeros((N_WIND_BANDS, WIND_LON_LEN), dtype=np.float64)
    for b, (west, east) in enumerate(WIND_BAND_EDGES):
        arc = np.zeros((WIND_LON_LEN,), dtype=np.float64)
        for shift in (-360.0, 0.0, 360.0):
            arc += np.maximum(
                0.0,
                np.minimum(east_edge + shift, east)
                - np.maximum(west_edge + shift, west),
            )
        arc[arc < 1e-10] = 0.0
        arc_total = float(arc.sum())
        if not np.isclose(arc_total, 10.0, rtol=1e-7, atol=0.0):
            raise ValueError(
                f"Gaussian longitude overlap does not cover [{west}, {east}]"
            )
        w_lon[b] = arc / arc_total

    return w_lat, w_lon


def _assert_contiguous_indices(indices: Any, label: str) -> Tuple[int, int]:
    np = _import_numpy()
    if indices.size == 0:
        raise ValueError(f"Empty positive-weight index set for {label}")
    start = int(indices[0])
    stop = int(indices[-1]) + 1
    if not np.array_equal(indices, np.arange(start, stop, dtype=indices.dtype)):
        raise ValueError(f"Non-contiguous index set for {label}")
    return start, stop


def load_ncep_uwnd_year(
    path: Path,
    expected_year: int,
    required_stamps: Set[int],
) -> Tuple[Dict[int, Any], Any, Any]:
    """Load required monthly blocks of daily band-averaged 10m U-wind for one year."""
    np = _import_numpy()
    nc = _import_netcdf4()
    y_exp = _validate_non_bool_int("expected_year", expected_year)
    file_path = Path(path)

    ds = nc.Dataset(str(file_path), "r")
    try:
        for var_name in ("time", "time_bnds", "lat", "lon", "uwnd"):
            if var_name not in ds.variables:
                raise ValueError(
                    f"Missing variable {var_name!r} in {file_path.name}"
                )

        time_var = ds.variables["time"]
        time_bnds_var = ds.variables["time_bnds"]
        uwnd_var = ds.variables["uwnd"]

        if tuple(getattr(uwnd_var, "dimensions", ())) != ("time", "lat", "lon"):
            raise ValueError(
                f"Unexpected uwnd dimensions in {file_path.name}: "
                f"{getattr(uwnd_var, 'dimensions', None)!r}"
            )
        if getattr(uwnd_var, "units", None) != "m/s":
            raise ValueError(
                f"Unexpected uwnd units in {file_path.name}: "
                f"{getattr(uwnd_var, 'units', None)!r}"
            )

        n_time = len(time_var)
        if uwnd_var.shape != (n_time, WIND_LAT_LEN, WIND_LON_LEN):
            raise ValueError(
                f"Unexpected uwnd shape in {file_path.name}: {uwnd_var.shape}, "
                f"expected ({n_time}, {WIND_LAT_LEN}, {WIND_LON_LEN})"
            )

        raw_lat = ds.variables["lat"][:]
        raw_lon = ds.variables["lon"][:]
        w_lat, w_lon = compute_wind_band_weights(raw_lat, raw_lon)
        lat_vals = np.asarray(np.ma.getdata(raw_lat), dtype=np.float64)
        lon_vals = np.asarray(np.ma.getdata(raw_lon), dtype=np.float64)

        time_units = getattr(time_var, "units", None)
        if not isinstance(time_units, str) or not time_units.lower().startswith(
            "hours since "
        ):
            raise ValueError(
                f"Invalid wind time units in {file_path.name}: {time_units!r}"
            )
        time_bnds_units = getattr(time_bnds_var, "units", None)
        if time_bnds_units is not None and time_bnds_units != time_units:
            raise ValueError(
                f"time_bnds units mismatch in {file_path.name}: "
                f"{time_bnds_units!r} != {time_units!r}"
            )
        calendar_name = str(getattr(time_var, "calendar", "standard")).strip().lower()
        if calendar_name not in ALLOWED_CALENDARS:
            raise ValueError(
                f"Unsupported wind calendar in {file_path.name}: {calendar_name!r}"
            )

        time_arr = _check_unmasked_finite_1d(time_var[:], f"{file_path.name}:time")
        raw_bnds = time_bnds_var[:]
        if np.ma.isMaskedArray(raw_bnds) and np.ma.is_masked(raw_bnds):
            raise ValueError(f"{file_path.name}:time_bnds contains masked values")
        time_bnds = np.asarray(np.ma.getdata(raw_bnds), dtype=np.float64)
        if time_bnds.shape != (time_arr.size, 2) or not np.all(np.isfinite(time_bnds)):
            raise ValueError(
                f"Invalid time_bnds shape or non-finite values in {file_path.name}"
            )

        exp_days = 366 if calendar.isleap(y_exp) else 365
        if time_arr.size != exp_days:
            raise ValueError(
                f"Expected {exp_days} daily steps in {file_path.name}, "
                f"got {time_arr.size}"
            )
        if not np.allclose(np.diff(time_arr), 24.0, atol=1e-6, rtol=0.0):
            raise ValueError(f"Non-24h time step in {file_path.name}")
        if not np.allclose(
            time_bnds[:, 1] - time_bnds[:, 0], 24.0, atol=1e-6, rtol=0.0
        ):
            raise ValueError(f"Non-24h time_bnds interval in {file_path.name}")
        if not np.allclose(time_bnds[1:, 0], time_bnds[:-1, 1], atol=1e-6, rtol=0.0):
            raise ValueError(f"Non-contiguous time_bnds in {file_path.name}")
        if not (
            np.all(time_arr >= time_bnds[:, 0] - 1e-6)
            and np.all(time_arr < time_bnds[:, 1] - 1e-6)
        ):
            raise ValueError(f"time value outside time_bnds in {file_path.name}")

        decoded = np.atleast_1d(
            nc.num2date(time_arr, units=time_units, calendar=calendar_name)
        )
        dates = [
            datetime.date(int(dt.year), int(dt.month), int(dt.day))
            for dt in decoded
        ]
        if dates[0] != datetime.date(y_exp, 1, 1) or dates[-1] != datetime.date(
            y_exp, 12, 31
        ):
            raise ValueError(
                f"Wind dates in {file_path.name} do not span "
                f"{y_exp}-01-01..{y_exp}-12-31"
            )
        one_day = datetime.timedelta(days=1)
        for k in range(1, len(dates)):
            if dates[k] - dates[k - 1] != one_day:
                raise ValueError(
                    f"Non-contiguous wind date sequence in {file_path.name} "
                    f"at index {k}: {dates[k - 1]} -> {dates[k]}"
                )

        day_stamps = [stamp(d.year, d.month) for d in dates]
        req_day_indices = [
            idx for idx, st in enumerate(day_stamps) if st in required_stamps
        ]
        if not req_day_indices:
            return {}, lat_vals, lon_vals

        day_start = req_day_indices[0]
        day_stop = req_day_indices[-1] + 1
        if req_day_indices != list(range(day_start, day_stop)):
            raise ValueError(
                f"Required days in {file_path.name} do not form a contiguous slice"
            )

        lat_idx = np.flatnonzero(w_lat > 0.0)
        lon_idx = np.flatnonzero(np.any(w_lon > 0.0, axis=0))
        lat_start, lat_stop = _assert_contiguous_indices(lat_idx, "wind lat")
        lon_start, lon_stop = _assert_contiguous_indices(lon_idx, "wind lon")

        sub = uwnd_var[day_start:day_stop, lat_start:lat_stop, lon_start:lon_stop]
        if np.ma.isMaskedArray(sub) and np.ma.is_masked(sub):
            raise ValueError(
                f"Masked wind value inside contributing region of {file_path.name}"
            )
        arr = np.asarray(np.ma.getdata(sub), dtype=np.float64)
        expected_sub_shape = (
            day_stop - day_start,
            lat_stop - lat_start,
            lon_stop - lon_start,
        )
        if arr.shape != expected_sub_shape:
            raise ValueError(
                f"Unexpected wind slice shape in {file_path.name}: {arr.shape}, "
                f"expected {expected_sub_shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Non-finite wind value inside contributing region of {file_path.name}"
            )
        if float(np.max(np.abs(arr))) > MAX_ABS_WIND:
            raise ValueError(
                f"Wind value exceeds |u| <= {MAX_ABS_WIND} m/s in {file_path.name}"
            )

        w_lat_sub = w_lat[lat_start:lat_stop]
        w_lon_sub = w_lon[:, lon_start:lon_stop]
        band_means = np.tensordot(arr, w_lat_sub, axes=([-2], [0])) @ w_lon_sub.T
        if band_means.shape != (day_stop - day_start, N_WIND_BANDS):
            raise ValueError(f"Unexpected band_means shape: {band_means.shape}")
        if not np.all(np.isfinite(band_means)):
            raise ValueError(f"Non-finite band-averaged wind in {file_path.name}")
        if float(np.max(np.abs(band_means))) > MAX_ABS_WIND:
            raise ValueError(
                f"Band-averaged wind exceeds |u| <= {MAX_ABS_WIND} m/s in {file_path.name}"
            )

        by_month: Dict[int, List[Tuple[int, int]]] = {}
        for offset, global_idx in enumerate(range(day_start, day_stop)):
            d = dates[global_idx]
            st = day_stamps[global_idx]
            by_month.setdefault(st, []).append((d.day, offset))

        out: Dict[int, Any] = {}
        for st, items in sorted(by_month.items()):
            yy, mm = stamp_to_ym(st)
            ndays = calendar.monthrange(yy, mm)[1]
            day_nums = [item[0] for item in items]
            if day_nums != list(range(1, ndays + 1)):
                raise ValueError(
                    f"Incomplete or unordered days for {month_label(st)} "
                    f"in {file_path.name}"
                )
            offsets = [item[1] for item in items]
            out[st] = np.array(band_means[offsets], dtype=np.float64, copy=True)

        return out, lat_vals, lon_vals
    finally:
        ds.close()


def _format_bad_cells(
    sub: Any,
    arr: Any,
    target_lat: Any,
    target_lon: Any,
    month_str: str,
    var_name: str,
    depth_idx: int,
    depth_m: float,
) -> str:
    np = _import_numpy()
    if np.ma.isMaskedArray(sub):
        bad = np.ma.getmaskarray(sub) | (~np.isfinite(arr))
    else:
        bad = ~np.isfinite(arr)
    coords = np.argwhere(bad)
    sample = [
        f"({float(target_lat[r]):g}, {float(target_lon[c]):g})"
        for r, c in coords[:5]
    ]
    return (
        f"Invalid/masked {var_name} at {month_str}, depth[{depth_idx}]={depth_m:.3f}m: "
        f"{coords.shape[0]} bad cells; first={', '.join(sample)}"
    )


def _extract_en4_level_box(
    var: Any,
    level_idx: int,
    lat_start: int,
    lat_stop: int,
    lon_start: int,
    lon_stop: int,
    reverse_lat: bool,
    target_lat: Any,
    target_lon: Any,
    month_str: str,
    var_name: str,
    depth_m: float,
) -> Any:
    np = _import_numpy()
    sub = var[0, level_idx, lat_start:lat_stop, lon_start:lon_stop]
    if reverse_lat:
        sub = sub[::-1, :]
    is_masked = bool(np.ma.isMaskedArray(sub) and np.ma.is_masked(sub))
    arr = np.asarray(np.ma.getdata(sub), dtype=np.float64)
    if arr.shape != (EN4_TARGET_LAT_LEN, EN4_TARGET_LON_LEN):
        raise ValueError(
            f"Unexpected EN4 slice shape for {var_name} at {month_str}: {arr.shape}"
        )
    if is_masked or not np.all(np.isfinite(arr)):
        raise ValueError(
            _format_bad_cells(
                sub, arr, target_lat, target_lon, month_str, var_name, level_idx, depth_m
            )
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _resolve_en4_subset(lat_vals: Any, lon_vals: Any) -> Tuple[int, int, int, int, bool, Any, Any]:
    np = _import_numpy()
    exp_lat = np.arange(-83.0, 89.1, 1.0, dtype=np.float64)
    exp_lon = np.arange(1.0, 360.1, 1.0, dtype=np.float64)
    if lat_vals.shape != exp_lat.shape or not np.allclose(
        lat_vals, exp_lat, atol=1e-6, rtol=0.0
    ):
        raise ValueError("Unexpected EN4 latitude grid; expected -83..89 step 1")
    if lon_vals.shape != exp_lon.shape or not np.allclose(
        lon_vals, exp_lon, atol=1e-6, rtol=0.0
    ):
        raise ValueError("Unexpected EN4 longitude grid; expected 1..360 step 1")

    target_lat = np.arange(EN4_LAT_NORTH, EN4_LAT_SOUTH - 1e-6, -1.0, dtype=np.float64)
    target_lon = np.arange(EN4_LON_WEST, EN4_LON_EAST + 1e-6, 1.0, dtype=np.float64)

    lat_hits: List[int] = []
    for ty in target_lat:
        hits = np.flatnonzero(np.abs(lat_vals - ty) <= 1e-6)
        if hits.size != 1:
            raise ValueError(f"Expected unique EN4 latitude match for {ty}")
        lat_hits.append(int(hits[0]))

    lon_hits: List[int] = []
    for tx in target_lon:
        hits = np.flatnonzero(np.abs(lon_vals - tx) <= 1e-6)
        if hits.size != 1:
            raise ValueError(f"Expected unique EN4 longitude match for {tx}")
        lon_hits.append(int(hits[0]))

    lat_start = min(lat_hits)
    lat_stop = max(lat_hits) + 1
    if lat_hits == list(range(lat_stop - 1, lat_start - 1, -1)):
        reverse_lat = True
    elif lat_hits == list(range(lat_start, lat_stop)):
        reverse_lat = False
    else:
        raise ValueError("EN4 target latitude indices are not contiguous")

    lon_start, lon_stop = _assert_contiguous_indices(
        np.asarray(lon_hits, dtype=np.int64), "EN4 target lon"
    )
    return lat_start, lat_stop, lon_start, lon_stop, reverse_lat, target_lat, target_lon


def _validate_en4_depth(depth_var: Any, ref_depth: Optional[Any], context: str) -> Any:
    np = _import_numpy()
    depth_units = str(getattr(depth_var, "units", "")).strip().lower()
    if depth_units not in EN4_DEPTH_UNITS:
        raise ValueError(f"Unexpected EN4 depth units in {context}: {depth_units!r}")
    depth = _check_unmasked_finite_1d(depth_var[:], f"{context}:depth")
    if depth.size != EN4_DEPTH_LEN:
        raise ValueError(
            f"Expected {EN4_DEPTH_LEN} EN4 depth levels in {context}, got {depth.size}"
        )
    if not np.all(np.diff(depth) > 0.0):
        raise ValueError(f"EN4 depth levels must be strictly increasing in {context}")
    if abs(float(depth[EN4_SURF_DEPTH_IDX]) - EN4_EXPECTED_SURF_DEPTH_M) > 1e-2:
        raise ValueError(
            f"Unexpected EN4 surface depth level[0]={depth[EN4_SURF_DEPTH_IDX]} in {context}"
        )
    if int(np.argmin(np.abs(depth - 50.0))) != EN4_DEEP_DEPTH_IDX:
        raise ValueError(
            f"Nearest EN4 depth to 50m is not index {EN4_DEEP_DEPTH_IDX} in {context}"
        )
    if abs(float(depth[EN4_DEEP_DEPTH_IDX]) - EN4_EXPECTED_DEEP_DEPTH_M) > 1e-2:
        raise ValueError(
            f"Unexpected EN4 deep depth level[4]={depth[EN4_DEEP_DEPTH_IDX]} in {context}"
        )
    if ref_depth is not None and not np.allclose(depth, ref_depth, atol=1e-5, rtol=0.0):
        raise ValueError(f"EN4 depth levels changed across months at {context}")
    return np.array(depth, dtype=np.float64, copy=True) if ref_depth is None else ref_depth


def load_en4_salinity_year(
    zip_path: Path,
    expected_year: int,
    required_stamps: Set[int],
    ref_depth: Optional[Any] = None,
) -> Tuple[Dict[int, Any], Dict[int, Any], Optional[Any]]:
    """Load required EN4.2.2 salinity and raw weights from an annual zip in memory."""
    np = _import_numpy()
    nc = _import_netcdf4()
    y_exp = _validate_non_bool_int("expected_year", expected_year)
    archive_path = Path(zip_path)

    salt_by_stamp: Dict[int, Any] = {}
    weight_by_stamp: Dict[int, Any] = {}
    seen_months: Set[int] = set()
    seen_basenames: Set[str] = set()

    with zipfile.ZipFile(str(archive_path), "r") as zf:
        file_infos = [info for info in zf.infolist() if not info.is_dir()]
        if len(file_infos) != N_MONTHS:
            raise ValueError(
                f"Expected exactly {N_MONTHS} file entries in {archive_path.name}, "
                f"got {len(file_infos)}"
            )

        for info in file_infos:
            base = PurePosixPath(info.filename.replace("\\", "/")).name
            match = EN4_MEMBER_RE.match(base)
            if match is None:
                raise ValueError(
                    f"Unexpected EN4 archive member {base!r} in {archive_path.name}"
                )
            if base in seen_basenames:
                raise ValueError(
                    f"Duplicate EN4 archive member {base!r} in {archive_path.name}"
                )
            seen_basenames.add(base)
            file_year = int(match.group(1))
            file_month = int(match.group(2))
            if file_year != y_exp or not (1 <= file_month <= 12):
                raise ValueError(
                    f"EN4 member {base!r} year/month out of range for {y_exp}"
                )

            raw_bytes: Optional[bytes] = zf.read(info.filename)
            ds = nc.Dataset("inmem", mode="r", memory=raw_bytes)
            try:
                if "time" not in ds.variables:
                    raise ValueError(f"Missing 'time' variable in {base}")
                time_var = ds.variables["time"]
                if tuple(getattr(time_var, "shape", ())) != (1,):
                    raise ValueError(
                        f"Expected EN4 time shape (1,) in {base}, "
                        f"got {getattr(time_var, 'shape', None)!r}"
                    )
                time_units = getattr(time_var, "units", None)
                if not isinstance(time_units, str) or not time_units.strip():
                    raise ValueError(f"Missing EN4 time units in {base}")
                calendar_name = str(
                    getattr(time_var, "calendar", "standard")
                ).strip().lower()
                if calendar_name not in ALLOWED_CALENDARS:
                    raise ValueError(
                        f"Unsupported EN4 calendar in {base}: {calendar_name!r}"
                    )
                time_arr = _check_unmasked_finite_1d(time_var[:], f"{base}:time")
                decoded = np.atleast_1d(
                    nc.num2date(time_arr, units=time_units, calendar=calendar_name)
                )
                if decoded.size != 1:
                    raise ValueError(f"Expected 1 decoded EN4 timestamp in {base}")
                dt_year = int(decoded[0].year)
                dt_month = int(decoded[0].month)
                if dt_year != y_exp or not (1 <= dt_month <= 12):
                    raise ValueError(
                        f"Decoded EN4 date {dt_year:04d}-{dt_month:02d} in {base} "
                        f"does not match expected year {y_exp}"
                    )
                if dt_month in seen_months:
                    raise ValueError(
                        f"Duplicate decoded month {y_exp:04d}-{dt_month:02d} "
                        f"in {archive_path.name}"
                    )
                seen_months.add(dt_month)

                st = stamp(dt_year, dt_month)
                if st not in required_stamps:
                    continue

                month_str = month_label(st)
                for req_var in (
                    "lat",
                    "lon",
                    "depth",
                    "salinity",
                    "salinity_observation_weights",
                ):
                    if req_var not in ds.variables:
                        raise ValueError(
                            f"Missing variable {req_var!r} in {base} ({month_str})"
                        )

                lat_vals = _check_unmasked_finite_1d(
                    ds.variables["lat"][:], f"{base}:lat"
                )
                lon_vals = _check_unmasked_finite_1d(
                    ds.variables["lon"][:], f"{base}:lon"
                )
                (
                    lat_start,
                    lat_stop,
                    lon_start,
                    lon_stop,
                    reverse_lat,
                    target_lat,
                    target_lon,
                ) = _resolve_en4_subset(lat_vals, lon_vals)
                ref_depth = _validate_en4_depth(
                    ds.variables["depth"], ref_depth, f"{base} ({month_str})"
                )

                sal_var = ds.variables["salinity"]
                w_var = ds.variables["salinity_observation_weights"]
                expected_dims = ("time", "depth", "lat", "lon")
                expected_shape = (1, EN4_DEPTH_LEN, EN4_LAT_LEN, EN4_LON_LEN)
                if tuple(getattr(sal_var, "dimensions", ())) != expected_dims:
                    raise ValueError(
                        f"Unexpected salinity dimensions in {base}: "
                        f"{getattr(sal_var, 'dimensions', None)!r}"
                    )
                if sal_var.shape != expected_shape:
                    raise ValueError(
                        f"Unexpected salinity shape in {base}: {sal_var.shape}"
                    )
                if getattr(sal_var, "units", None) != "1":
                    raise ValueError(
                        f"Unexpected salinity units in {base}: "
                        f"{getattr(sal_var, 'units', None)!r}"
                    )
                if tuple(getattr(w_var, "dimensions", ())) != expected_dims:
                    raise ValueError(
                        f"Unexpected weight dimensions in {base}: "
                        f"{getattr(w_var, 'dimensions', None)!r}"
                    )
                if w_var.shape != expected_shape:
                    raise ValueError(
                        f"Unexpected weight shape in {base}: {w_var.shape}"
                    )

                surf_m = float(ref_depth[EN4_SURF_DEPTH_IDX])
                deep_m = float(ref_depth[EN4_DEEP_DEPTH_IDX])
                sal_surf = _extract_en4_level_box(
                    sal_var,
                    EN4_SURF_DEPTH_IDX,
                    lat_start,
                    lat_stop,
                    lon_start,
                    lon_stop,
                    reverse_lat,
                    target_lat,
                    target_lon,
                    month_str,
                    "salinity",
                    surf_m,
                )
                sal_deep = _extract_en4_level_box(
                    sal_var,
                    EN4_DEEP_DEPTH_IDX,
                    lat_start,
                    lat_stop,
                    lon_start,
                    lon_stop,
                    reverse_lat,
                    target_lat,
                    target_lon,
                    month_str,
                    "salinity",
                    deep_m,
                )
                if not (
                    np.all((sal_surf > EN4_SALT_MIN) & (sal_surf < EN4_SALT_MAX))
                    and np.all((sal_deep > EN4_SALT_MIN) & (sal_deep < EN4_SALT_MAX))
                ):
                    raise ValueError(
                        f"EN4 salinity outside (0, 50) at {month_str} ({base})"
                    )

                w_surf = _extract_en4_level_box(
                    w_var,
                    EN4_SURF_DEPTH_IDX,
                    lat_start,
                    lat_stop,
                    lon_start,
                    lon_stop,
                    reverse_lat,
                    target_lat,
                    target_lon,
                    month_str,
                    "salinity_observation_weights",
                    surf_m,
                )
                w_deep = _extract_en4_level_box(
                    w_var,
                    EN4_DEEP_DEPTH_IDX,
                    lat_start,
                    lat_stop,
                    lon_start,
                    lon_stop,
                    reverse_lat,
                    target_lat,
                    target_lon,
                    month_str,
                    "salinity_observation_weights",
                    deep_m,
                )

                salt_by_stamp[st] = np.stack([sal_surf, sal_deep - sal_surf], axis=0)
                weight_by_stamp[st] = np.stack([w_surf, w_deep], axis=0)
            finally:
                ds.close()
                raw_bytes = None

    if seen_months != set(range(1, N_MONTHS + 1)):
        missing = sorted(set(range(1, N_MONTHS + 1)) - seen_months)
        raise ValueError(
            f"Missing decoded month(s) {missing} in EN4 archive {archive_path.name}"
        )

    return salt_by_stamp, weight_by_stamp, ref_depth


def build_calendars() -> Tuple[Any, Any, Any]:
    """Return (wind_stamps, salt_stamps, window) for the fixed lead-7 schedule."""
    np = _import_numpy()
    wind_stamps = np.arange(FIRST_WIND_STAMP, LAST_WIND_STAMP + 1, dtype=np.int64)
    salt_stamps = np.arange(FIRST_SALT_STAMP, LAST_SALT_STAMP + 1, dtype=np.int64)
    if wind_stamps.size != N_MONTHS_SERIES or salt_stamps.size != N_MONTHS_SERIES:
        raise ValueError("Unexpected wind or salt series length")
    window = (
        np.arange(N_SAMPLES, dtype=np.int64)[:, None]
        + np.arange(3, dtype=np.int64)[None, :]
    )
    target_years = np.repeat(
        np.arange(FIRST_TARGET_YEAR, LAST_TARGET_YEAR + 1, dtype=np.int64),
        N_MONTHS,
    )
    target_months = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_YEARS)
    ocean_last = (12 * target_years + target_months - 1) - OCEAN_LAG
    exp_wind = ocean_last[:, None] + np.array([-3, -2, -1], dtype=np.int64)[None, :]
    exp_salt = ocean_last[:, None] + np.array([-4, -3, -2], dtype=np.int64)[None, :]
    if not np.array_equal(wind_stamps[window], exp_wind):
        raise ValueError("wind_stamps[window] mismatch against (o-3, o-2, o-1)")
    if not np.array_equal(salt_stamps[window], exp_salt):
        raise ValueError("salt_stamps[window] mismatch against (o-4, o-3, o-2)")
    return wind_stamps, salt_stamps, window


def validate_physical_fields(fields: Mapping[str, Any]) -> None:
    """Strictly validate keys, dtypes, shapes, calendars, masks, and physical bounds."""
    np = _import_numpy()
    if not isinstance(fields, Mapping):
        raise ValueError("fields must be a mapping")
    if set(fields.keys()) != set(EXPECTED_NPZ_KEYS):
        raise ValueError(
            f"Unexpected field keys: {sorted(fields.keys())}, "
            f"expected {sorted(EXPECTED_NPZ_KEYS)}"
        )

    expected_specs: Dict[str, Tuple[Any, Tuple[int, ...]]] = {
        "wind": (np.dtype("float64"), (N_MONTHS_SERIES, MAX_DAYS, N_WIND_BANDS)),
        "days": (np.dtype("int64"), (N_MONTHS_SERIES,)),
        "salt": (
            np.dtype("float64"),
            (N_MONTHS_SERIES, 2, EN4_TARGET_LAT_LEN, EN4_TARGET_LON_LEN),
        ),
        "weight": (
            np.dtype("float64"),
            (N_MONTHS_SERIES, 2, EN4_TARGET_LAT_LEN, EN4_TARGET_LON_LEN),
        ),
        "wind_stamps": (np.dtype("int64"), (N_MONTHS_SERIES,)),
        "salt_stamps": (np.dtype("int64"), (N_MONTHS_SERIES,)),
        "window": (np.dtype("int64"), (N_SAMPLES, 3)),
    }

    for key in EXPECTED_NPZ_KEYS:
        arr = fields[key]
        if not isinstance(arr, np.ndarray) or np.ma.isMaskedArray(arr):
            raise ValueError(f"Field {key!r} must be an unmasked numpy.ndarray")
        if arr.dtype.kind == "O":
            raise ValueError(f"Field {key!r} must not have object dtype")
        exp_dtype, exp_shape = expected_specs[key]
        if arr.dtype != exp_dtype:
            raise ValueError(
                f"Field {key!r} must have dtype {exp_dtype}, got {arr.dtype}"
            )
        if arr.shape != exp_shape:
            raise ValueError(
                f"Field {key!r} must have shape {exp_shape}, got {arr.shape}"
            )

    exp_wind_stamps, exp_salt_stamps, exp_window = build_calendars()
    if not np.array_equal(fields["wind_stamps"], exp_wind_stamps):
        raise ValueError("wind_stamps does not match expected 1983-04..2017-05")
    if not np.array_equal(fields["salt_stamps"], exp_salt_stamps):
        raise ValueError("salt_stamps does not match expected 1983-03..2017-04")
    if not np.array_equal(fields["window"], exp_window):
        raise ValueError("window does not match expected [i, i+1, i+2] alignment")

    days = fields["days"]
    exp_days = np.array(
        [
            calendar.monthrange(*stamp_to_ym(int(st)))[1]
            for st in fields["wind_stamps"]
        ],
        dtype=np.int64,
    )
    if not np.array_equal(days, exp_days):
        raise ValueError("days does not match true calendar month lengths")
    if int(days.sum()) != EXPECTED_TOTAL_WIND_DAYS:
        raise ValueError(
            f"Expected total valid wind days {EXPECTED_TOTAL_WIND_DAYS}, "
            f"got {int(days.sum())}"
        )

    wind = fields["wind"]
    valid_mask = np.arange(MAX_DAYS, dtype=np.int64)[None, :] < days[:, None]
    valid_wind = wind[valid_mask]
    if not np.all(np.isfinite(valid_wind)):
        raise ValueError("Valid wind day slots contain non-finite values")
    if float(np.max(np.abs(valid_wind))) > MAX_ABS_WIND:
        raise ValueError(f"Valid wind values exceed |u| <= {MAX_ABS_WIND} m/s")
    if not np.all(np.isnan(wind[~valid_mask])):
        raise ValueError("Trailing invalid wind day slots must all be NaN")

    salt = fields["salt"]
    if not np.all(np.isfinite(salt)):
        raise ValueError("salt contains non-finite values")
    sal_surf = salt[:, 0]
    sal_deep = salt[:, 0] + salt[:, 1]
    if not (
        np.all((sal_surf > EN4_SALT_MIN) & (sal_surf < EN4_SALT_MAX))
        and np.all((sal_deep > EN4_SALT_MIN) & (sal_deep < EN4_SALT_MAX))
    ):
        raise ValueError("Reconstructed EN4 salinity outside (0, 50)")

    weight = fields["weight"]
    if not np.all(np.isfinite(weight)):
        raise ValueError("weight contains non-finite values")


def _fmt_stat(value: float) -> str:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite QC statistic: {value!r}")
    return f"{val:.8g}"


def _stats_row(
    product: str,
    variable: str,
    level: str,
    period: str,
    n_months: int,
    cov_start: str,
    cov_end: str,
    unit: str,
    values: Any,
) -> List[str]:
    np = _import_numpy()
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid QC values for {product}/{variable}/{level}/{period}")
    return [
        product,
        variable,
        level,
        period,
        str(int(n_months)),
        str(int(arr.size)),
        cov_start,
        cov_end,
        unit,
        _fmt_stat(float(np.mean(arr, dtype=np.float64))),
        _fmt_stat(float(np.std(arr, ddof=0, dtype=np.float64))),
        _fmt_stat(float(np.median(arr))),
        _fmt_stat(float(np.min(arr))),
        _fmt_stat(float(np.max(arr))),
    ]


def _build_qc_csv(fields: Mapping[str, Any]) -> str:
    np = _import_numpy()
    days = fields["days"]
    valid_mask = np.arange(MAX_DAYS, dtype=np.int64)[None, :] < days[:, None]
    wind_stamps = fields["wind_stamps"]
    salt_stamps = fields["salt_stamps"]
    salt_years = np.array(
        [stamp_to_ym(int(st))[0] for st in salt_stamps], dtype=np.int64
    )

    rows: List[List[str]] = [
        _stats_row(
            "ncep_r1_uwnd",
            "uwnd_10m",
            "10m",
            "1983-2017",
            int(wind_stamps.size),
            month_label(int(wind_stamps[0])),
            month_label(int(wind_stamps[-1])),
            "m/s",
            fields["wind"][valid_mask],
        ),
        _stats_row(
            "en4_g10",
            "salinity",
            "surface_5m",
            "1983-2017",
            int(salt_stamps.size),
            month_label(int(salt_stamps[0])),
            month_label(int(salt_stamps[-1])),
            "1",
            fields["salt"][:, 0],
        ),
        _stats_row(
            "en4_g10",
            "salinity_diff",
            "deep45m_minus_surface5m",
            "1983-2017",
            int(salt_stamps.size),
            month_label(int(salt_stamps[0])),
            month_label(int(salt_stamps[-1])),
            "1",
            fields["salt"][:, 1],
        ),
    ]

    for level_name, ch in (("surface_5m", 0), ("deep_45m", 1)):
        for period_label, y0, y1 in WEIGHT_QC_PERIODS:
            mask = (salt_years >= y0) & (salt_years <= y1)
            sel_stamps = salt_stamps[mask]
            rows.append(
                _stats_row(
                    "en4_g10",
                    "salinity_observation_weights",
                    level_name,
                    period_label,
                    int(sel_stamps.size),
                    month_label(int(sel_stamps[0])),
                    month_label(int(sel_stamps[-1])),
                    "raw_analysis_weight",
                    fields["weight"][mask, ch],
                )
            )

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(QC_HEADER))
    writer.writerows(rows)
    return buf.getvalue()


def _serialize_npz_bytes(fields: Mapping[str, Any]) -> bytes:
    np = _import_numpy()
    buf = io.BytesIO()
    payload = {key: fields[key] for key in EXPECTED_NPZ_KEYS}
    np.savez(buf, **payload)
    return buf.getvalue()


def _build_run_metadata(
    fields: Mapping[str, Any],
    fields_sha256: str,
    qc_csv_sha256: str,
    sources_sha256: Mapping[str, str],
    ref_depth: Any,
) -> Dict[str, Any]:
    np = _import_numpy()
    shapes = {
        key: [int(dim) for dim in fields[key].shape]
        for key in EXPECTED_NPZ_KEYS
    }
    dtypes = {key: str(fields[key].dtype) for key in EXPECTED_NPZ_KEYS}
    wind_padding_nans = int(np.isnan(fields["wind"]).sum())
    code_sha = sha256_file(Path(__file__).resolve())

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "fields_npz": "fields.npz",
        "fields_sha256": fields_sha256,
        "qc_csv": "qc.csv",
        "qc_csv_sha256": qc_csv_sha256,
        "sources": dict(sorted(sources_sha256.items())),
        "code_sha256": {"physical_fields.py": code_sha},
        "year_coverage": {
            "wind_years": [SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR],
            "wind_n_files": N_SOURCE_YEARS,
            "en4_years": [SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR],
            "en4_n_files": N_SOURCE_YEARS,
            "target_years": [FIRST_TARGET_YEAR, LAST_TARGET_YEAR],
            "n_samples": N_SAMPLES,
        },
        "invalid_counts": {
            "wind_required_invalid": 0,
            "wind_padding_nan_slots": wind_padding_nans,
            "salt_required_invalid": 0,
            "weight_required_invalid": 0,
        },
        "time_summary": {
            "target_start": month_label(stamp(FIRST_TARGET_YEAR, 1)),
            "target_end": month_label(stamp(LAST_TARGET_YEAR, 12)),
            "n_samples": N_SAMPLES,
            "wind_start": month_label(FIRST_WIND_STAMP),
            "wind_end": month_label(LAST_WIND_STAMP),
            "wind_n_months": N_MONTHS_SERIES,
            "wind_n_days": int(fields["days"].sum()),
            "salt_start": month_label(FIRST_SALT_STAMP),
            "salt_end": month_label(LAST_SALT_STAMP),
            "salt_n_months": N_MONTHS_SERIES,
            "lead": LEAD,
            "ocean_lag": OCEAN_LAG,
            "release_delay_months": RELEASE_DELAY_MONTHS,
            "wind_offsets_from_o": [-3, -2, -1],
            "salt_offsets_from_o": [-4, -3, -2],
        },
        "shapes": shapes,
        "dtypes": dtypes,
        "grids": {
            "wind": {
                "lat_south": WIND_LAT_SOUTH,
                "lat_north": WIND_LAT_NORTH,
                "lon_bands_deg": [[w, e] for w, e in WIND_BAND_EDGES],
                "n_bands": N_WIND_BANDS,
                "max_days": MAX_DAYS,
                "source_grid": [WIND_LAT_LEN, WIND_LON_LEN],
            },
            "en4": {
                "lat_north": EN4_LAT_NORTH,
                "lat_south": EN4_LAT_SOUTH,
                "lon_west": EN4_LON_WEST,
                "lon_east": EN4_LON_EAST,
                "step_deg": 1.0,
                "n_lat": EN4_TARGET_LAT_LEN,
                "n_lon": EN4_TARGET_LON_LEN,
                "surface_depth_index": EN4_SURF_DEPTH_IDX,
                "surface_depth_m": float(ref_depth[EN4_SURF_DEPTH_IDX]),
                "deep_depth_index": EN4_DEEP_DEPTH_IDX,
                "deep_depth_m": float(ref_depth[EN4_DEEP_DEPTH_IDX]),
                "source_grid": [EN4_DEPTH_LEN, EN4_LAT_LEN, EN4_LON_LEN],
            },
        },
    }


def build_physical_fields(data_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Verify all 70 annual archives, build physical fields, and write outputs."""
    data_path = Path(data_dir)
    out_path = Path(out_dir)

    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")

    np = _import_numpy()

    wind_files: Dict[int, Path] = {
        y: data_path / f"uwnd.10m.gauss.{y:04d}.nc"
        for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1)
    }
    en4_files: Dict[int, Path] = {
        y: data_path / f"EN.4.2.2.analyses.g10.{y:04d}.zip"
        for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1)
    }

    sources_sha256: Dict[str, str] = {}
    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        wf = wind_files[y]
        sources_sha256[wf.name] = verify_source_sha256(wf)
    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        ef = en4_files[y]
        sources_sha256[ef.name] = verify_source_sha256(ef)

    wind_stamps, salt_stamps, window = build_calendars()
    wind_req_all = {int(st) for st in wind_stamps}
    salt_req_all = {int(st) for st in salt_stamps}
    wind_stamp_to_idx = {int(st): idx for idx, st in enumerate(wind_stamps)}
    salt_stamp_to_idx = {int(st): idx for idx, st in enumerate(salt_stamps)}

    wind = np.full(
        (N_MONTHS_SERIES, MAX_DAYS, N_WIND_BANDS), np.nan, dtype=np.float64
    )
    days = np.zeros((N_MONTHS_SERIES,), dtype=np.int64)
    ref_lat: Optional[Any] = None
    ref_lon: Optional[Any] = None

    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        req_y = {st for st in wind_req_all if stamp_to_ym(st)[0] == y}
        monthly, lat_y, lon_y = load_ncep_uwnd_year(wind_files[y], y, req_y)
        if ref_lat is None or ref_lon is None:
            ref_lat = np.array(lat_y, dtype=np.float64, copy=True)
            ref_lon = np.array(lon_y, dtype=np.float64, copy=True)
        else:
            if not np.allclose(lat_y, ref_lat, atol=1e-6, rtol=0.0):
                raise ValueError(f"Wind lat grid mismatch in year {y}")
            if not np.allclose(lon_y, ref_lon, atol=1e-6, rtol=0.0):
                raise ValueError(f"Wind lon grid mismatch in year {y}")
        for st, arr in monthly.items():
            idx = wind_stamp_to_idx[st]
            ndays = int(arr.shape[0])
            wind[idx, :ndays, :] = arr
            days[idx] = ndays

    if not np.all(days > 0) or int(days.sum()) != EXPECTED_TOTAL_WIND_DAYS:
        raise ValueError(
            f"Missing wind months or unexpected total valid days: {int(days.sum())}"
        )

    salt = np.full(
        (N_MONTHS_SERIES, 2, EN4_TARGET_LAT_LEN, EN4_TARGET_LON_LEN),
        np.nan,
        dtype=np.float64,
    )
    weight = np.full(
        (N_MONTHS_SERIES, 2, EN4_TARGET_LAT_LEN, EN4_TARGET_LON_LEN),
        np.nan,
        dtype=np.float64,
    )
    seen_salt_stamps: Set[int] = set()
    ref_depth: Optional[Any] = None

    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        req_y = {st for st in salt_req_all if stamp_to_ym(st)[0] == y}
        salt_y, weight_y, ref_depth = load_en4_salinity_year(
            en4_files[y], y, req_y, ref_depth=ref_depth
        )
        for st in sorted(salt_y.keys()):
            idx = salt_stamp_to_idx[st]
            salt[idx] = salt_y[st]
            weight[idx] = weight_y[st]
            seen_salt_stamps.add(st)

    if seen_salt_stamps != salt_req_all or ref_depth is None:
        raise ValueError("Missing required EN4 salinity months")

    fields: Dict[str, Any] = {
        "wind": wind,
        "days": days,
        "salt": salt,
        "weight": weight,
        "wind_stamps": wind_stamps,
        "salt_stamps": salt_stamps,
        "window": window,
    }
    validate_physical_fields(fields)

    npz_bytes = _serialize_npz_bytes(fields)
    fields_sha = sha256(npz_bytes).hexdigest()
    qc_bytes = _build_qc_csv(fields).encode("utf-8")
    qc_sha = sha256(qc_bytes).hexdigest()
    run_meta = _build_run_metadata(fields, fields_sha, qc_sha, sources_sha256, ref_depth)
    run_bytes = (json.dumps(run_meta, indent=2, allow_nan=False) + "\n").encode("utf-8")

    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")
    out_path.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        os.chmod(str(out_path), 0o700)
    except OSError:
        pass

    _atomic_write_bytes(out_path / "fields.npz", npz_bytes, mode=0o600)
    _atomic_write_bytes(out_path / "run.json", run_bytes, mode=0o600)
    _atomic_write_bytes(out_path / "qc.csv", qc_bytes, mode=0o644)
    return run_meta


def load_physical(path: Path) -> Dict[str, Any]:
    """Verify sibling ``run.json`` and SHA-256, load ``fields.npz``, and validate."""
    np = _import_numpy()
    npz_path = Path(path)
    if not npz_path.is_file():
        raise ValueError(f"Physical fields archive does not exist: {npz_path}")

    run_path = npz_path.parent / "run.json"
    if not run_path.is_file():
        raise ValueError(
            f"Missing sibling run.json for physical archive: {npz_path.name}"
        )

    try:
        meta = json.loads(run_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse run.json: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError("run.json must contain a JSON object")
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected schema_version in run.json: {meta.get('schema_version')!r}"
        )
    if meta.get("status") != "completed":
        raise ValueError(f"Unexpected status in run.json: {meta.get('status')!r}")
    if meta.get("fields_npz") != npz_path.name:
        raise ValueError(
            f"run.json fields_npz {meta.get('fields_npz')!r} "
            f"does not match {npz_path.name!r}"
        )

    expected_sha_raw = meta.get("fields_sha256")
    if not isinstance(expected_sha_raw, str):
        raise ValueError("run.json missing valid fields_sha256 string")
    expected_sha = expected_sha_raw.strip().lower()
    if not _is_hex_sha256(expected_sha):
        raise ValueError("run.json fields_sha256 is not a valid 64-char hex digest")
    actual_sha = sha256_file(npz_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {npz_path.name}: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    try:
        data = np.load(str(npz_path), allow_pickle=False)
    except (zipfile.BadZipFile, EOFError, OSError) as exc:
        raise ValueError(f"Failed to read NPZ archive {npz_path.name}: {exc}") from exc
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError(f"Expected an NPZ archive: {npz_path.name}")
    try:
        if set(data.files) != set(EXPECTED_NPZ_KEYS):
            raise ValueError(
                f"Unexpected NPZ keys: {sorted(data.files)}, "
                f"expected {sorted(EXPECTED_NPZ_KEYS)}"
            )
        fields = {key: np.array(data[key], copy=True) for key in EXPECTED_NPZ_KEYS}
    finally:
        data.close()

    actual_shapes = {
        key: [int(dim) for dim in arr.shape] for key, arr in fields.items()
    }
    if not isinstance(meta.get("shapes"), dict) or meta["shapes"] != actual_shapes:
        raise ValueError("run.json shapes do not match arrays in fields.npz")

    actual_dtypes = {key: str(arr.dtype) for key, arr in fields.items()}
    if not isinstance(meta.get("dtypes"), dict) or meta["dtypes"] != actual_dtypes:
        raise ValueError("run.json dtypes do not match arrays in fields.npz")

    validate_physical_fields(fields)
    return fields


def make_physical_fold(fields: Mapping[str, Any], year: int) -> Dict[str, Any]:
    """Build causal expanding-window fold indices and standardized physical inputs."""
    np = _import_numpy()
    eval_year = _validate_non_bool_int("year", year)
    if not (EVAL_FIRST_YEAR <= eval_year <= EVAL_LAST_YEAR):
        raise ValueError(
            f"year must be in {EVAL_FIRST_YEAR}..{EVAL_LAST_YEAR}, got {eval_year}"
        )

    validate_physical_fields(fields)

    years = np.repeat(
        np.arange(FIRST_TARGET_YEAR, LAST_TARGET_YEAR + 1, dtype=np.int64),
        N_MONTHS,
    )
    months = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_YEARS)
    wind_stamps = fields["wind_stamps"]
    salt_stamps = fields["salt_stamps"]
    window = fields["window"]
    days = fields["days"]
    wind = fields["wind"]
    salt = fields["salt"]

    train = np.flatnonzero(
        (years >= FIRST_TARGET_YEAR) & (years <= eval_year - 2)
    ).astype(np.int64)
    test = np.flatnonzero(years == eval_year).astype(np.int64)
    expected_train = (eval_year - 1 - FIRST_TARGET_YEAR) * N_MONTHS
    if train.size != expected_train or test.size != N_MONTHS:
        raise ValueError(f"Unexpected train/test split sizes for year {eval_year}")

    train_t = 12 * years[train] + (months[train] - 1)
    test_o_min = int(np.min(12 * years[test] + (months[test] - 1) - OCEAN_LAG))
    if int(np.max(train_t + 2 + RELEASE_DELAY_MONTHS)) >= test_o_min:
        raise ValueError("Causal release-delay violation between train and test")
    if int(np.max(wind_stamps[window[train]])) >= int(
        np.min(wind_stamps[window[test]])
    ):
        raise ValueError("Causal overlap between train and test wind windows")
    if int(np.max(salt_stamps[window[train]])) >= int(
        np.min(salt_stamps[window[test]])
    ):
        raise ValueError("Causal overlap between train and test salt windows")
    if int(np.max(wind_stamps[window[train]])) >= test_o_min:
        raise ValueError("Train wind month reaches earliest test ocean cutoff")
    if int(np.max(salt_stamps[window[train]])) >= test_o_min:
        raise ValueError("Train salt month reaches earliest test ocean cutoff")

    unique_train_idx = np.unique(window[train])
    valid_mask = np.arange(MAX_DAYS, dtype=np.int64)[None, :] < days[:, None]

    # Pool all valid days per wind calendar month across unique training months.
    wind_cal_months = wind_stamps % 12
    train_wind_cal = wind_cal_months[unique_train_idx]
    wind_norm = np.zeros_like(wind, dtype=np.float64)
    for m0 in range(N_MONTHS):
        sel = unique_train_idx[train_wind_cal == m0]
        if sel.size < 2:
            raise ValueError(
                f"Fewer than 2 unique training wind months for calendar month {m0 + 1}"
            )
        pooled = wind[sel][valid_mask[sel]]
        if pooled.size == 0 or not np.all(np.isfinite(pooled)):
            raise ValueError(
                f"Invalid pooled wind days for calendar month {m0 + 1}"
            )
        mean = np.mean(pooled, axis=0, dtype=np.float64)
        std = np.std(pooled, axis=0, ddof=0, dtype=np.float64)
        if not (
            np.all(np.isfinite(mean))
            and np.all(np.isfinite(std))
            and np.all(std > 0.0)
        ):
            raise ValueError(
                f"Non-finite mean/std or zero variance in wind calendar month {m0 + 1}"
            )
        m_mask = (wind_cal_months == m0)[:, None] & valid_mask
        wind_norm[m_mask] = (wind[m_mask] - mean) / std

    wind_out = np.array(wind_norm[window], dtype=np.float32, copy=True)
    days_out = np.array(days[window], dtype=np.int64, copy=True)
    if not np.all(np.isfinite(wind_out)):
        raise ValueError("Non-finite float32 wind output after fold standardization")

    # Standardize salinity per channel and grid point using salt_stamps % 12.
    salt_cal_months = salt_stamps % 12
    train_salt_cal = salt_cal_months[unique_train_idx]
    salt_norm = np.empty_like(salt, dtype=np.float64)
    for m0 in range(N_MONTHS):
        sel = unique_train_idx[train_salt_cal == m0]
        if sel.size < 2:
            raise ValueError(
                f"Fewer than 2 unique training salt months for calendar month {m0 + 1}"
            )
        subset = salt[sel]
        mean = np.mean(subset, axis=0, dtype=np.float64)
        std = np.std(subset, axis=0, ddof=0, dtype=np.float64)
        if not (
            np.all(np.isfinite(mean))
            and np.all(np.isfinite(std))
            and np.all(std > 0.0)
        ):
            raise ValueError(
                f"Non-finite mean/std or zero variance in salt calendar month {m0 + 1}"
            )
        month_mask = salt_cal_months == m0
        salt_norm[month_mask] = (salt[month_mask] - mean) / std

    salt_out = np.array(salt_norm[window], dtype=np.float32, copy=True)
    if not np.all(np.isfinite(salt_out)):
        raise ValueError("Non-finite float32 salt output after fold standardization")

    return {
        "train": train,
        "test": test,
        "wind": wind_out,
        "days": days_out,
        "salt": salt_out,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build aligned lead-7 NCEP/NCAR R1 daily 10m U-wind and EN4.2.2 "
            "warm-pool salinity fields (1984-2017 targets)."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing annual wind NetCDF, EN4 zips, and .sha256 sidecars.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory (must not already exist).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    meta = build_physical_fields(args.data, args.out)
    shapes = meta["shapes"]
    ts = meta["time_summary"]
    print(
        "PHYSICAL_FIELDS_OK samples=%d wind_months=%d wind_days=%d "
        "salt_months=%d wind=%s salt=%s weight=%s"
        % (
            ts["n_samples"],
            ts["wind_n_months"],
            ts["wind_n_days"],
            ts["salt_n_months"],
            tuple(shapes["wind"]),
            tuple(shapes["salt"]),
            tuple(shapes["weight"]),
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
