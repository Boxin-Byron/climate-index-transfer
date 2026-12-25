"""Independent read-only numerical audit of raw climate source fields vs NPZ caches.

Compares pre-forecast source files (NOAA daily U10 wind, EN4.2.2 monthly salinity
and observation weights, GODAS ocean inputs/labels, HadSLP2r SLP, SOI, and NOAA
monthly OLR native + 5 deg spherical-area aggregate) against frozen NPZ outputs.

Invariants:
- Python 3.9 compatible; top-level imports are strictly Python stdlib.
- Third-party packages (numpy, netCDF4, scipy.io.netcdf_file) load lazily.
- No imports of repository modules; no writes or archive extraction to disk.
- Zero-leakage stdout/stderr: never emits file paths, filenames, raw OS error
  messages, or per-month / per-day / single-point values.
"""

import argparse
import datetime
import gzip
from hashlib import sha256
import math
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import zipfile


FLOAT64_TOL = 1e-8
FLOAT32_TOL = 1e-6

FIRST_TARGET_YEAR = 1984
LAST_TARGET_YEAR = 2017
SOURCE_FIRST_YEAR = 1983
SOURCE_LAST_YEAR = 2017
OCEAN_LAG = 6
N_MONTHS = 12
N_TARGETS = 408
N_SERIES_MONTHS = 410
EXPECTED_WIND_DAYS = 12480
MAX_DAYS = 31

WIND_LAT_LEN = 94
WIND_LON_LEN = 192
WIND_LAT_START = 44
WIND_LAT_STOP = 50
WIND_LON_START = 69
WIND_LON_STOP = 113
WIND_BAND_STARTS: Tuple[int, ...] = (69, 75, 80, 85, 91, 96, 101, 107)

EN4_MEMBER_RE = re.compile(r"^EN\.4\.2\.2\.f\.analysis\.g10\.(\d{4})(\d{2})\.nc$")
EN4_DEPTH_LEN = 42
EN4_LAT_LEN = 173
EN4_LON_LEN = 360
EN4_LAT_START = 78
EN4_LAT_STOP = 89
EN4_LON_START = 149
EN4_LON_STOP = 180
EN4_SURF_IDX = 0
EN4_DEEP_IDX = 4

ALLOWED_CALENDARS: Set[str] = {"standard", "gregorian", "proleptic_gregorian"}
HEX_CHARS: Set[str] = set("0123456789abcdef")

DAYS_TABLE: Tuple[int, ...] = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

MM_EXPECTED_KEYS: Tuple[str, ...] = (
    "ocean",
    "truth",
    "year",
    "month",
    "stamps",
    "window",
    "slp",
    "olr",
    "olr5",
    "soi",
)
PHYS_EXPECTED_KEYS: Tuple[str, ...] = (
    "wind",
    "days",
    "salt",
    "weight",
    "wind_stamps",
    "salt_stamps",
    "window",
)


class AuditError(Exception):
    """Sanitized audit failure containing no file paths or data values."""

    def __init__(self, tag: str, detail: str) -> None:
        super().__init__(detail)
        self.tag = str(tag)
        self.detail = str(detail)


class _SilentArgParser(argparse.ArgumentParser):
    """ArgumentParser that raises sanitized AuditError instead of echoing paths."""

    def error(self, message: str) -> Any:  # type: ignore[override]
        raise AuditError("cli", "invalid_arguments")


# ---------------------------------------------------------------------------
# Pure-stdlib calendar and causality construction
# ---------------------------------------------------------------------------

def is_leap_year(year: int) -> bool:
    """Return True iff year is a Gregorian leap year."""
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    """Return Gregorian month length for (year, month)."""
    if not (1 <= month <= 12):
        raise AuditError("calendar", "invalid_month")
    if month == 2 and is_leap_year(year):
        return 29
    return DAYS_TABLE[month - 1]


def ym_to_stamp(year: int, month: int) -> int:
    """Convert calendar (year, month) to monotonic month index."""
    if not (1 <= month <= 12):
        raise AuditError("calendar", "invalid_month")
    return 12 * year + (month - 1)


def stamp_to_ym(st: int) -> Tuple[int, int]:
    """Convert monotonic month index to (year, month)."""
    year, month0 = divmod(st, 12)
    return year, month0 + 1


def build_expected_calendar() -> Dict[str, Any]:
    """Construct independent lead-7 calendar, windows, and day counts."""
    years: List[int] = []
    months: List[int] = []
    target_stamps: List[int] = []
    for y in range(FIRST_TARGET_YEAR, LAST_TARGET_YEAR + 1):
        for m in range(1, N_MONTHS + 1):
            years.append(y)
            months.append(m)
            target_stamps.append(ym_to_stamp(y, m))

    wind_start = ym_to_stamp(1983, 4)
    wind_end = ym_to_stamp(2017, 5)
    salt_start = ym_to_stamp(1983, 3)
    salt_end = ym_to_stamp(2017, 4)
    wind_stamps = list(range(wind_start, wind_end + 1))
    salt_stamps = list(range(salt_start, salt_end + 1))
    if len(wind_stamps) != N_SERIES_MONTHS or len(salt_stamps) != N_SERIES_MONTHS:
        raise AuditError("calendar", "unexpected_series_length")

    wind_idx = {st: i for i, st in enumerate(wind_stamps)}
    salt_idx = {st: i for i, st in enumerate(salt_stamps)}
    window: List[Tuple[int, int, int]] = []
    for t in target_stamps:
        o = t - OCEAN_LAG
        w_req = (o - 3, o - 2, o - 1)
        s_req = (o - 4, o - 3, o - 2)
        if any(st not in wind_idx for st in w_req) or any(st not in salt_idx for st in s_req):
            raise AuditError("calendar", "window_out_of_range")
        w_slots = (wind_idx[w_req[0]], wind_idx[w_req[1]], wind_idx[w_req[2]])
        s_slots = (salt_idx[s_req[0]], salt_idx[s_req[1]], salt_idx[s_req[2]])
        if w_slots != s_slots:
            raise AuditError("calendar", "window_index_mismatch")
        for slot in w_slots:
            if not (salt_stamps[slot] < wind_stamps[slot] < o < t):
                raise AuditError("calendar", "causality_violation")
        window.append(w_slots)

    days = [days_in_month(*stamp_to_ym(st)) for st in wind_stamps]
    total_days = sum(days)
    span_days = (datetime.date(2017, 5, 31) - datetime.date(1983, 4, 1)).days + 1
    if total_days != EXPECTED_WIND_DAYS or span_days != EXPECTED_WIND_DAYS:
        raise AuditError("calendar", "unexpected_total_wind_days")

    return {
        "years": years,
        "months": months,
        "target_stamps": target_stamps,
        "wind_stamps": wind_stamps,
        "salt_stamps": salt_stamps,
        "window": window,
        "days": days,
        "total_days": total_days,
    }


# ---------------------------------------------------------------------------
# Array safety helpers (lazy numpy)
# ---------------------------------------------------------------------------

def _import_numpy() -> Any:
    import numpy as np

    return np


def _import_netcdf4() -> Any:
    import netCDF4 as nc

    return nc


def _as_unmasked_finite(arr: Any, dtype: Any, tag: str) -> Any:
    np = _import_numpy()
    if np.ma.isMaskedArray(arr) and np.ma.is_masked(arr):
        raise AuditError(tag, "masked_value")
    out = np.asarray(np.ma.getdata(arr), dtype=dtype)
    if out.dtype.kind == "O":
        raise AuditError(tag, "object_dtype")
    if not np.all(np.isfinite(out)):
        raise AuditError(tag, "non_finite_value")
    return out


def _max_abs_diff(a: Any, b: Any, tag: str) -> float:
    np = _import_numpy()
    if a.shape != b.shape:
        raise AuditError(tag, "shape_mismatch")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise AuditError(tag, "non_finite_comparison")
    return float(np.max(np.abs(a - b)))


# ---------------------------------------------------------------------------
# Strict read-only NPZ loading and structural validation
# ---------------------------------------------------------------------------

def _load_npz_checked(
    path: Path,
    specs: Mapping[str, Tuple[str, Tuple[int, ...]]],
    tag: str,
) -> Dict[str, Any]:
    np = _import_numpy()
    if not path.is_file():
        raise AuditError(tag, "missing_npz")
    try:
        npz = np.load(str(path), allow_pickle=False)
    except Exception:
        raise AuditError(tag, "npz_open_failed")
    try:
        if not isinstance(npz, np.lib.npyio.NpzFile):
            raise AuditError(tag, "not_npz_archive")
        keys = list(npz.files)
        if set(keys) != set(specs.keys()) or len(keys) != len(specs):
            raise AuditError(tag, "unexpected_keys")
        out: Dict[str, Any] = {}
        for key, (dtype_name, exp_shape) in specs.items():
            raw = npz[key]
            if np.ma.isMaskedArray(raw) or not isinstance(raw, np.ndarray):
                raise AuditError(tag, "invalid_array_type")
            if raw.dtype.kind == "O":
                raise AuditError(tag, "object_dtype")
            if raw.dtype != np.dtype(dtype_name):
                raise AuditError(tag, "dtype_mismatch")
            if tuple(raw.shape) != exp_shape:
                raise AuditError(tag, "shape_mismatch")
            out[key] = np.array(raw, copy=True)
        return out
    finally:
        if hasattr(npz, "close"):
            npz.close()


def load_and_validate_npz_pair(
    mm_path: Path,
    phys_path: Path,
    cal: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load and structurally validate both read-only NPZ caches before audits."""
    np = _import_numpy()
    mm_specs: Dict[str, Tuple[str, Tuple[int, ...]]] = {
        "ocean": ("float32", (N_TARGETS, 3, 2, 24, 72)),
        "truth": ("float32", (N_TARGETS,)),
        "year": ("int64", (N_TARGETS,)),
        "month": ("int64", (N_TARGETS,)),
        "stamps": ("int64", (N_SERIES_MONTHS,)),
        "window": ("int64", (N_TARGETS, 3)),
        "slp": ("float64", (N_SERIES_MONTHS, 9, 39)),
        "olr": ("float64", (N_SERIES_MONTHS, 17, 77)),
        "olr5": ("float64", (N_SERIES_MONTHS, 9, 39)),
        "soi": ("float64", (N_SERIES_MONTHS,)),
    }
    phys_specs: Dict[str, Tuple[str, Tuple[int, ...]]] = {
        "wind": ("float64", (N_SERIES_MONTHS, MAX_DAYS, 8)),
        "days": ("int64", (N_SERIES_MONTHS,)),
        "salt": ("float64", (N_SERIES_MONTHS, 2, 11, 31)),
        "weight": ("float64", (N_SERIES_MONTHS, 2, 11, 31)),
        "wind_stamps": ("int64", (N_SERIES_MONTHS,)),
        "salt_stamps": ("int64", (N_SERIES_MONTHS,)),
        "window": ("int64", (N_TARGETS, 3)),
    }
    mm = _load_npz_checked(mm_path, mm_specs, "mm_npz")
    phys = _load_npz_checked(phys_path, phys_specs, "phys_npz")

    for key in ("ocean", "truth", "slp", "olr", "olr5", "soi"):
        if not np.all(np.isfinite(mm[key])):
            raise AuditError("mm_npz", "non_finite_value")
    for key in ("salt", "weight"):
        if not np.all(np.isfinite(phys[key])):
            raise AuditError("phys_npz", "non_finite_value")

    exp_years = np.asarray(cal["years"], dtype=np.int64)
    exp_months = np.asarray(cal["months"], dtype=np.int64)
    exp_w_stamps = np.asarray(cal["wind_stamps"], dtype=np.int64)
    exp_s_stamps = np.asarray(cal["salt_stamps"], dtype=np.int64)
    exp_window = np.asarray(cal["window"], dtype=np.int64)
    exp_days = np.asarray(cal["days"], dtype=np.int64)

    if not np.array_equal(mm["year"], exp_years):
        raise AuditError("calendar", "mm_year_mismatch")
    if not np.array_equal(mm["month"], exp_months):
        raise AuditError("calendar", "mm_month_mismatch")
    if not np.array_equal(mm["stamps"], exp_w_stamps):
        raise AuditError("calendar", "mm_stamps_mismatch")
    if not np.array_equal(mm["window"], exp_window):
        raise AuditError("calendar", "mm_window_mismatch")
    if not np.array_equal(phys["wind_stamps"], exp_w_stamps):
        raise AuditError("calendar", "phys_wind_stamps_mismatch")
    if not np.array_equal(phys["salt_stamps"], exp_s_stamps):
        raise AuditError("calendar", "phys_salt_stamps_mismatch")
    if not np.array_equal(phys["window"], exp_window):
        raise AuditError("calendar", "phys_window_mismatch")
    if not np.array_equal(phys["days"], exp_days):
        raise AuditError("calendar", "phys_days_mismatch")
    if not np.array_equal(mm["stamps"], phys["wind_stamps"]):
        raise AuditError("calendar", "cross_npz_stamps_mismatch")
    if not np.array_equal(mm["window"], phys["window"]):
        raise AuditError("calendar", "cross_npz_window_mismatch")

    valid_mask = np.arange(MAX_DAYS, dtype=np.int64)[None, :] < phys["days"][:, None]
    if not np.all(np.isfinite(phys["wind"][valid_mask])):
        raise AuditError("phys_npz", "non_finite_valid_wind")
    if not np.all(np.isnan(phys["wind"][~valid_mask])):
        raise AuditError("phys_npz", "non_nan_wind_padding")

    return mm, phys


# ---------------------------------------------------------------------------
# Optional 70-file SHA-256 sidecar verification
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = sha256()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        raise AuditError("sha256", "source_read_failed")
    return h.hexdigest()


def parse_sha256_sidecar(sidecar_path: Path, expected_filename: str) -> str:
    """Parse and strictly validate a single-line sibling .sha256 sidecar."""
    if not sidecar_path.is_file():
        raise AuditError("sha256", "missing_sidecar")
    try:
        text = sidecar_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise AuditError("sha256", "sidecar_read_failed")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise AuditError("sha256", "sidecar_line_count")
    parts = lines[0].split()
    if len(parts) not in (1, 2):
        raise AuditError("sha256", "sidecar_field_count")
    digest = parts[0].lower()
    if len(digest) != 64 or any(ch not in HEX_CHARS for ch in digest):
        raise AuditError("sha256", "invalid_digest")
    if len(parts) == 2:
        norm = parts[1].lstrip("*").replace("\\", "/")
        if not norm or norm.endswith("/") or PurePosixPath(norm).name != expected_filename:
            raise AuditError("sha256", "sidecar_filename_mismatch")
    return digest


def verify_sha256_sidecars(external_dir: Path, filenames: Sequence[str]) -> Dict[str, Any]:
    """Verify sibling .sha256 sidecars: allow 0 (skipped) or all present (verified)."""
    total = len(filenames)
    present = sum(1 for name in filenames if (external_dir / (name + ".sha256")).is_file())
    if present == 0:
        return {"status": "skipped", "checked": 0, "total": total}
    if present != total:
        raise AuditError("sha256", "incomplete_sidecar_set")
    for name in filenames:
        src = external_dir / name
        sc = external_dir / (name + ".sha256")
        if not src.is_file():
            raise AuditError("sha256", "missing_source_file")
        expected = parse_sha256_sidecar(sc, name)
        actual = _sha256_file(src)
        if actual != expected:
            raise AuditError("sha256", "digest_mismatch")
    return {"status": "pass", "checked": total, "total": total}


def expected_archive_filenames() -> List[str]:
    """Return the 70 annual wind and EN4 archive filenames for 1983..2017."""
    names: List[str] = []
    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        names.append(f"uwnd.10m.gauss.{y:04d}.nc")
    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        names.append(f"EN.4.2.2.analyses.g10.{y:04d}.zip")
    return names


# ---------------------------------------------------------------------------
# (a) NOAA U10 Daily Wind (streaming year-by-year)
# ---------------------------------------------------------------------------

def wind_lat_weights(lat: Any) -> Any:
    """Validate T62 Gaussian latitudes and return 6 normalized weights for rows 44:50."""
    np = _import_numpy()
    lat_arr = _as_unmasked_finite(lat, np.float64, "wind")
    if lat_arr.ndim != 1 or lat_arr.size != WIND_LAT_LEN:
        raise AuditError("wind", "invalid_lat_shape")
    if not np.all(np.diff(lat_arr) < 0.0):
        raise AuditError("wind", "lat_not_decreasing")
    if not (
        0.5 * (lat_arr[43] + lat_arr[44]) > 5.0
        and 0.5 * (lat_arr[44] + lat_arr[45]) < 5.0
        and 0.5 * (lat_arr[48] + lat_arr[49]) > -5.0
        and 0.5 * (lat_arr[49] + lat_arr[50]) < -5.0
    ):
        raise AuditError("wind", "lat_straddle_mismatch")
    north = np.minimum(5.0, 0.5 * (lat_arr[43:49] + lat_arr[44:50]))
    south = np.maximum(-5.0, 0.5 * (lat_arr[44:50] + lat_arr[45:51]))
    strip = np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south))
    expected_area = math.sin(math.radians(5.0)) - math.sin(math.radians(-5.0))
    total = float(strip.sum())
    if not np.all(strip > 0.0) or abs(total - expected_area) > 1e-12:
        raise AuditError("wind", "lat_weight_area_mismatch")
    return strip / total


def wind_lon_band_weights(lon: Any) -> Tuple[Any, Any, Tuple[int, ...]]:
    """Validate T62 longitudes and return (w_lon_sub [8,44], w_lon_80 [44], starts)."""
    np = _import_numpy()
    lon_arr = _as_unmasked_finite(lon, np.float64, "wind")
    if lon_arr.ndim != 1 or lon_arr.size != WIND_LON_LEN:
        raise AuditError("wind", "invalid_lon_shape")
    exp_lon = np.arange(WIND_LON_LEN, dtype=np.float64) * 1.875
    if not np.allclose(lon_arr, exp_lon, atol=1e-5, rtol=0.0):
        raise AuditError("wind", "invalid_lon_grid")

    west_edge = lon_arr - 0.9375
    east_edge = lon_arr + 0.9375
    n_sub = WIND_LON_STOP - WIND_LON_START
    w_sub = np.zeros((8, n_sub), dtype=np.float64)
    starts: List[int] = []
    patterns = (
        np.array([1.0, 6.0, 6.0, 6.0, 6.0, 6.0, 1.0], dtype=np.float64) / 32.0,
        np.array([5.0, 6.0, 6.0, 6.0, 6.0, 3.0], dtype=np.float64) / 32.0,
        np.array([3.0, 6.0, 6.0, 6.0, 6.0, 5.0], dtype=np.float64) / 32.0,
    )
    for b in range(8):
        west = 130.0 + 10.0 * b
        east = 140.0 + 10.0 * b
        arc = np.zeros((WIND_LON_LEN,), dtype=np.float64)
        for shift in (-360.0, 0.0, 360.0):
            arc += np.maximum(
                0.0,
                np.minimum(east_edge + shift, east) - np.maximum(west_edge + shift, west),
            )
        arc[arc < 1e-12] = 0.0
        pos = np.flatnonzero(arc > 0.0)
        if pos.size == 0 or not np.array_equal(pos, np.arange(pos[0], pos[-1] + 1)):
            raise AuditError("wind", "lon_band_non_contiguous")
        start = int(pos[0])
        starts.append(start)
        pat = patterns[b % 3]
        off = start - WIND_LON_START
        if off < 0 or off + pat.size > n_sub or pos.size != pat.size:
            raise AuditError("wind", "lon_band_span_mismatch")
        w_sub[b, off : off + pat.size] = pat
        if not np.allclose(w_sub[b], arc[WIND_LON_START:WIND_LON_STOP] / 10.0, atol=1e-12, rtol=0.0):
            raise AuditError("wind", "lon_band_weight_mismatch")

    starts_tuple = tuple(starts)
    if starts_tuple != WIND_BAND_STARTS:
        raise AuditError("wind", "lon_band_starts_mismatch")

    w_80 = np.full((n_sub,), 6.0, dtype=np.float64)
    w_80[0] = 1.0
    w_80[-1] = 3.0
    w_80 /= 256.0
    arc_80 = np.zeros((WIND_LON_LEN,), dtype=np.float64)
    for shift in (-360.0, 0.0, 360.0):
        arc_80 += np.maximum(
            0.0,
            np.minimum(east_edge + shift, 210.0) - np.maximum(west_edge + shift, 130.0),
        )
    arc_80[arc_80 < 1e-12] = 0.0
    if not np.allclose(w_80, arc_80[WIND_LON_START:WIND_LON_STOP] / 80.0, atol=1e-12, rtol=0.0):
        raise AuditError("wind", "lon_80_weight_mismatch")
    return w_sub, w_80, starts_tuple


def audit_wind_year_dataset(
    ds: Any,
    year: int,
    phys_wind: Any,
    wind_stamp_to_idx: Mapping[int, int],
    month_counts: Dict[int, int],
) -> Tuple[float, float, int]:
    """Audit one open NOAA daily U10 NetCDF dataset against phys['wind']."""
    np = _import_numpy()
    nc = _import_netcdf4()
    for name in ("time", "lat", "lon", "uwnd"):
        if name not in ds.variables:
            raise AuditError("wind", "missing_variable")

    time_var = ds.variables["time"]
    uwnd_var = ds.variables["uwnd"]
    if tuple(getattr(uwnd_var, "dimensions", ())) != ("time", "lat", "lon"):
        raise AuditError("wind", "invalid_uwnd_dims")
    if getattr(uwnd_var, "units", None) != "m/s":
        raise AuditError("wind", "invalid_uwnd_units")

    exp_year_days = 366 if is_leap_year(year) else 365
    if tuple(uwnd_var.shape) != (exp_year_days, WIND_LAT_LEN, WIND_LON_LEN):
        raise AuditError("wind", "invalid_uwnd_shape")

    w_lat = wind_lat_weights(ds.variables["lat"][:])
    w_lon_sub, w_lon_80, _ = wind_lon_band_weights(ds.variables["lon"][:])

    time_units = getattr(time_var, "units", None)
    if not isinstance(time_units, str) or not time_units.lower().startswith("hours since "):
        raise AuditError("wind", "invalid_time_units")
    cal_name = str(getattr(time_var, "calendar", "standard")).strip().lower()
    if cal_name not in ALLOWED_CALENDARS:
        raise AuditError("wind", "unsupported_calendar")
    time_arr = _as_unmasked_finite(time_var[:], np.float64, "wind")
    if time_arr.ndim != 1 or time_arr.size != exp_year_days:
        raise AuditError("wind", "invalid_time_length")

    decoded = np.atleast_1d(nc.num2date(time_arr, units=time_units, calendar=cal_name))
    dates = [datetime.date(int(dt.year), int(dt.month), int(dt.day)) for dt in decoded]
    if dates[0] != datetime.date(year, 1, 1) or dates[-1] != datetime.date(year, 12, 31):
        raise AuditError("wind", "date_span_mismatch")
    one_day = datetime.timedelta(days=1)
    for k in range(1, len(dates)):
        if dates[k] - dates[k - 1] != one_day:
            raise AuditError("wind", "non_contiguous_dates")

    req_pos = [i for i, d in enumerate(dates) if ym_to_stamp(d.year, d.month) in wind_stamp_to_idx]
    if not req_pos:
        return 0.0, 0.0, 0
    d0, d1 = req_pos[0], req_pos[-1] + 1
    if req_pos != list(range(d0, d1)):
        raise AuditError("wind", "non_contiguous_required_days")

    raw_sub = uwnd_var[d0:d1, WIND_LAT_START:WIND_LAT_STOP, WIND_LON_START:WIND_LON_STOP]
    sub = _as_unmasked_finite(raw_sub, np.float64, "wind")
    band_means = np.einsum("tij,i,bj->tb", sub, w_lat, w_lon_sub)
    direct_80 = np.einsum("tij,i,j->t", sub, w_lat, w_lon_80)

    max_band_diff = 0.0
    max_80_diff = float(np.max(np.abs(np.mean(band_means, axis=1) - direct_80)))
    for offset, g_idx in enumerate(range(d0, d1)):
        d = dates[g_idx]
        m_idx = wind_stamp_to_idx[ym_to_stamp(d.year, d.month)]
        npz_day = phys_wind[m_idx, d.day - 1]
        max_band_diff = max(max_band_diff, _max_abs_diff(npz_day, band_means[offset], "wind"))
        npz_80 = float(np.mean(npz_day))
        max_80_diff = max(max_80_diff, abs(npz_80 - float(direct_80[offset])))
        month_counts[m_idx] = month_counts.get(m_idx, 0) + 1
    return max_band_diff, max_80_diff, d1 - d0


def audit_noaa_wind(
    external_dir: Path,
    phys_wind: Any,
    cal: Mapping[str, Any],
) -> Dict[str, Any]:
    """Stream all 35 NOAA daily U10 files and verify against phys['wind']."""
    nc = _import_netcdf4()
    wind_stamp_to_idx = {st: i for i, st in enumerate(cal["wind_stamps"])}
    month_counts: Dict[int, int] = {}
    max_diff = 0.0
    max_80_diff = 0.0
    total_days = 0
    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        path = external_dir / f"uwnd.10m.gauss.{y:04d}.nc"
        if not path.is_file():
            raise AuditError("wind", "missing_source_file")
        ds = nc.Dataset(str(path), "r")
        try:
            d_band, d_80, n_days = audit_wind_year_dataset(
                ds, y, phys_wind, wind_stamp_to_idx, month_counts
            )
            max_diff = max(max_diff, d_band)
            max_80_diff = max(max_80_diff, d_80)
            total_days += n_days
        finally:
            ds.close()

    if total_days != EXPECTED_WIND_DAYS:
        raise AuditError("wind", "day_count_mismatch")
    for m_idx, exp_len in enumerate(cal["days"]):
        if month_counts.get(m_idx, 0) != exp_len:
            raise AuditError("wind", "month_day_count_mismatch")
    if max_diff > FLOAT64_TOL:
        raise AuditError("wind", "tolerance_exceeded")
    if max_80_diff > FLOAT64_TOL:
        raise AuditError("wind_80deg", "tolerance_exceeded")
    return {
        "days": total_days,
        "max_abs_diff": max_diff,
        "wind_80deg_max_abs_diff": max_80_diff,
    }


# ---------------------------------------------------------------------------
# (b) EN4 Monthly Salinity & Observation Weights (in-memory ZIP)
# ---------------------------------------------------------------------------

def extract_en4_member_arrays(
    raw_bytes: bytes,
    expected_year: int,
    expected_month: int,
) -> Tuple[Any, Any, Any, Any]:
    """Read one EN4 monthly NetCDF payload from memory and return (s5, sdiff, w5, w45)."""
    np = _import_numpy()
    nc = _import_netcdf4()
    ds = nc.Dataset("inmem", mode="r", memory=raw_bytes)
    try:
        for name in ("time", "lat", "lon", "depth", "salinity", "salinity_observation_weights"):
            if name not in ds.variables:
                raise AuditError("en4", "missing_variable")

        time_var = ds.variables["time"]
        if tuple(getattr(time_var, "shape", ())) != (1,):
            raise AuditError("en4", "invalid_time_shape")
        time_units = getattr(time_var, "units", None)
        if not isinstance(time_units, str) or not time_units.strip():
            raise AuditError("en4", "invalid_time_units")
        cal_name = str(getattr(time_var, "calendar", "standard")).strip().lower()
        if cal_name not in ALLOWED_CALENDARS:
            raise AuditError("en4", "unsupported_calendar")
        time_arr = _as_unmasked_finite(time_var[:], np.float64, "en4")
        decoded = np.atleast_1d(nc.num2date(time_arr, units=time_units, calendar=cal_name))
        if decoded.size != 1:
            raise AuditError("en4", "invalid_decoded_time")
        if int(decoded[0].year) != expected_year or int(decoded[0].month) != expected_month:
            raise AuditError("en4", "member_time_mismatch")

        lat = _as_unmasked_finite(ds.variables["lat"][:], np.float64, "en4")
        lon = _as_unmasked_finite(ds.variables["lon"][:], np.float64, "en4")
        depth = _as_unmasked_finite(ds.variables["depth"][:], np.float64, "en4")
        if lat.shape != (EN4_LAT_LEN,) or not np.allclose(
            lat[EN4_LAT_START:EN4_LAT_STOP], np.arange(-5.0, 5.1, 1.0), atol=1e-6, rtol=0.0
        ):
            raise AuditError("en4", "invalid_lat_grid")
        if lon.shape != (EN4_LON_LEN,) or not np.allclose(
            lon[EN4_LON_START:EN4_LON_STOP], np.arange(150.0, 180.1, 1.0), atol=1e-6, rtol=0.0
        ):
            raise AuditError("en4", "invalid_lon_grid")
        if (
            depth.shape != (EN4_DEPTH_LEN,)
            or not np.all(np.diff(depth) > 0.0)
            or abs(float(depth[EN4_SURF_IDX]) - 5.02159) > 0.05
            or abs(float(depth[EN4_DEEP_IDX]) - 45.44776) > 0.05
        ):
            raise AuditError("en4", "invalid_depth_grid")

        exp_dims = ("time", "depth", "lat", "lon")
        exp_shape = (1, EN4_DEPTH_LEN, EN4_LAT_LEN, EN4_LON_LEN)
        s_var = ds.variables["salinity"]
        w_var = ds.variables["salinity_observation_weights"]
        if (
            tuple(getattr(s_var, "dimensions", ())) != exp_dims
            or tuple(s_var.shape) != exp_shape
            or getattr(s_var, "units", None) != "1"
        ):
            raise AuditError("en4", "invalid_salinity_meta")
        if tuple(getattr(w_var, "dimensions", ())) != exp_dims or tuple(w_var.shape) != exp_shape:
            raise AuditError("en4", "invalid_weight_meta")

        s5 = _as_unmasked_finite(
            s_var[0, EN4_SURF_IDX, EN4_LAT_START:EN4_LAT_STOP, EN4_LON_START:EN4_LON_STOP][::-1, :],
            np.float64,
            "en4",
        )
        s45 = _as_unmasked_finite(
            s_var[0, EN4_DEEP_IDX, EN4_LAT_START:EN4_LAT_STOP, EN4_LON_START:EN4_LON_STOP][::-1, :],
            np.float64,
            "en4",
        )
        w5 = _as_unmasked_finite(
            w_var[0, EN4_SURF_IDX, EN4_LAT_START:EN4_LAT_STOP, EN4_LON_START:EN4_LON_STOP][::-1, :],
            np.float64,
            "en4",
        )
        w45 = _as_unmasked_finite(
            w_var[0, EN4_DEEP_IDX, EN4_LAT_START:EN4_LAT_STOP, EN4_LON_START:EN4_LON_STOP][::-1, :],
            np.float64,
            "en4",
        )
        if not (np.all((s5 > 0.0) & (s5 < 50.0)) and np.all((s45 > 0.0) & (s45 < 50.0))):
            raise AuditError("en4", "salinity_out_of_range")
        return s5, s45 - s5, w5, w45
    finally:
        ds.close()


def audit_en4(
    external_dir: Path,
    phys_salt: Any,
    phys_weight: Any,
    cal: Mapping[str, Any],
) -> Dict[str, Any]:
    """Stream all 35 EN4.2.2 annual ZIPs in memory and verify 410 months."""
    salt_idx = {st: i for i, st in enumerate(cal["salt_stamps"])}
    seen_stamps: Set[int] = set()
    d_s5 = 0.0
    d_sd = 0.0
    d_w5 = 0.0
    d_w45 = 0.0

    for y in range(SOURCE_FIRST_YEAR, SOURCE_LAST_YEAR + 1):
        zpath = external_dir / f"EN.4.2.2.analyses.g10.{y:04d}.zip"
        if not zpath.is_file():
            raise AuditError("en4", "missing_source_file")
        with zipfile.ZipFile(str(zpath), "r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(infos) != N_MONTHS:
                raise AuditError("en4", "unexpected_member_count")
            seen_months: Set[int] = set()
            for info in infos:
                base = PurePosixPath(info.filename.replace("\\", "/")).name
                m = EN4_MEMBER_RE.match(base)
                if m is None:
                    raise AuditError("en4", "unexpected_member_name")
                fy, fm = int(m.group(1)), int(m.group(2))
                if fy != y or not (1 <= fm <= 12) or fm in seen_months:
                    raise AuditError("en4", "invalid_or_duplicate_member")
                seen_months.add(fm)
                st = ym_to_stamp(fy, fm)
                if st not in salt_idx:
                    continue
                raw_bytes: Optional[bytes] = zf.read(info.filename)
                try:
                    s5, sdiff, w5, w45 = extract_en4_member_arrays(raw_bytes, fy, fm)
                finally:
                    raw_bytes = None
                idx = salt_idx[st]
                d_s5 = max(d_s5, _max_abs_diff(phys_salt[idx, 0], s5, "en4"))
                d_sd = max(d_sd, _max_abs_diff(phys_salt[idx, 1], sdiff, "en4"))
                d_w5 = max(d_w5, _max_abs_diff(phys_weight[idx, 0], w5, "en4"))
                d_w45 = max(d_w45, _max_abs_diff(phys_weight[idx, 1], w45, "en4"))
                seen_stamps.add(st)

    if len(seen_stamps) != N_SERIES_MONTHS or seen_stamps != set(salt_idx.keys()):
        raise AuditError("en4", "month_count_mismatch")
    if max(d_s5, d_sd, d_w5, d_w45) > FLOAT64_TOL:
        raise AuditError("en4", "tolerance_exceeded")
    return {
        "months": len(seen_stamps),
        "salt_surf_max_abs_diff": d_s5,
        "salt_diff_max_abs_diff": d_sd,
        "weight_surf_max_abs_diff": d_w5,
        "weight_deep_max_abs_diff": d_w45,
    }


# ---------------------------------------------------------------------------
# (c) GODAS Ocean Inputs & pr Labels
# ---------------------------------------------------------------------------

def audit_godas_datasets(
    in_ds: Any,
    lbl_ds: Any,
    mm_ocean: Any,
    mm_truth: Any,
    n_rows: int = 36,
    first_target_year: int = FIRST_TARGET_YEAR,
    last_target_year: int = LAST_TARGET_YEAR,
    skip_rows: int = 2,
) -> Dict[str, Any]:
    """Verify lead-7 GODAS ocean inputs and pr targets against NPZ caches."""
    np = _import_numpy()
    for name in ("lev", "lat", "lon", "sst", "t300"):
        if name not in in_ds.variables:
            raise AuditError("godas", "missing_input_variable")
    for name in ("lev", "pr"):
        if name not in lbl_ds.variables:
            raise AuditError("godas", "missing_label_variable")

    if not np.array_equal(np.asarray(in_ds.variables["lev"].data), np.arange(1, 37)):
        raise AuditError("godas", "invalid_input_lev")
    if not np.array_equal(np.asarray(in_ds.variables["lat"].data), np.arange(-55, 61, 5)):
        raise AuditError("godas", "invalid_input_lat")
    if not np.array_equal(np.asarray(in_ds.variables["lon"].data), np.arange(0, 360, 5)):
        raise AuditError("godas", "invalid_input_lon")
    if not np.array_equal(np.asarray(lbl_ds.variables["lev"].data), np.arange(1, 13)):
        raise AuditError("godas", "invalid_label_lev")

    sst_var = in_ds.variables["sst"]
    t300_var = in_ds.variables["t300"]
    pr_var = lbl_ds.variables["pr"]
    if tuple(sst_var.shape) != (n_rows, 36, 24, 72) or tuple(t300_var.shape) != (n_rows, 36, 24, 72):
        raise AuditError("godas", "invalid_input_shape")
    if tuple(pr_var.shape) != (n_rows, 12, 1, 1):
        raise AuditError("godas", "invalid_label_shape")

    sst = _as_unmasked_finite(sst_var.data, np.float32, "godas")
    t300 = _as_unmasked_finite(t300_var.data, np.float32, "godas")
    pr = _as_unmasked_finite(pr_var.data, np.float32, "godas")

    base_year = first_target_year - skip_rows
    ocean_diff = 0.0
    truth_diff = 0.0
    count = 0
    for y in range(first_target_year, last_target_year + 1):
        row = y - base_year
        for m in range(1, N_MONTHS + 1):
            k = m - 1
            idx = (y - first_target_year) * N_MONTHS + k
            sl = slice(16 + k, 19 + k)
            ocean_i = np.stack([sst[row, sl], t300[row, sl]], axis=1).astype(np.float32, copy=False)
            truth_i = np.float32(pr[row, k, 0, 0])
            ocean_diff = max(ocean_diff, _max_abs_diff(mm_ocean[idx], ocean_i, "godas"))
            truth_diff = max(truth_diff, abs(float(mm_truth[idx]) - float(truth_i)))
            count += 1

    if ocean_diff > FLOAT32_TOL or truth_diff > FLOAT32_TOL:
        raise AuditError("godas", "tolerance_exceeded")
    return {
        "samples": count,
        "ocean_max_abs_diff": ocean_diff,
        "truth_max_abs_diff": truth_diff,
    }


def audit_godas(data_dir: Path, mm_ocean: Any, mm_truth: Any) -> Dict[str, Any]:
    """Open GODAS NetCDF3 files read-only (mmap=False) and audit all 408 samples."""
    from scipy.io import netcdf_file

    in_path = data_dir / "GODAS.input.36mon.1980_2015.nc"
    lbl_path = data_dir / "GODAS.label.12mn_3mv.1982_2017.nc"
    if not in_path.is_file() or not lbl_path.is_file():
        raise AuditError("godas", "missing_source_file")
    with netcdf_file(str(in_path), "r", mmap=False) as in_ds:
        with netcdf_file(str(lbl_path), "r", mmap=False) as lbl_ds:
            res = audit_godas_datasets(in_ds, lbl_ds, mm_ocean, mm_truth)
    if res["samples"] != N_TARGETS:
        raise AuditError("godas", "sample_count_mismatch")
    return res


# ---------------------------------------------------------------------------
# (d) HadSLP2r Regional SLP
# ---------------------------------------------------------------------------

def audit_hadslp2r(
    path: Path,
    mm_slp: Any,
    cal: Mapping[str, Any],
) -> Dict[str, Any]:
    """Stream hadslp2r.asc.gz and verify 410 regional (9, 39) hPa months."""
    np = _import_numpy()
    if not path.is_file():
        raise AuditError("slp", "missing_source_file")
    req_idx = {st: i for i, st in enumerate(cal["wind_stamps"])}
    seen_req: Set[int] = set()
    prev_stamp: Optional[int] = None
    max_diff = 0.0

    with gzip.open(str(path), "rt", encoding="ascii") as src:
        for header in src:
            parts = header.split()
            if len(parts) != 2:
                raise AuditError("slp", "malformed_header")
            try:
                y, m = int(parts[0]), int(parts[1])
            except ValueError:
                raise AuditError("slp", "non_integer_header")
            st = ym_to_stamp(y, m)
            if prev_stamp is not None and st != prev_stamp + 1:
                raise AuditError("slp", "non_contiguous_calendar")
            prev_stamp = st

            rows: List[List[int]] = []
            for _ in range(37):
                line = next(src, None)
                if line is None:
                    raise AuditError("slp", "truncated_grid")
                toks = line.split()
                if len(toks) != 72:
                    raise AuditError("slp", "invalid_row_width")
                try:
                    rows.append([int(tok) for tok in toks])
                except ValueError:
                    raise AuditError("slp", "non_integer_value")

            if st not in req_idx:
                continue
            grid = np.asarray(rows, dtype=np.float64)
            region = np.concatenate([grid[14:23, 54:72], grid[14:23, 0:21]], axis=1) / 100.0
            if not (np.all(np.isfinite(region)) and np.all((region > 800.0) & (region < 1150.0))):
                raise AuditError("slp", "value_out_of_range")
            max_diff = max(max_diff, _max_abs_diff(mm_slp[req_idx[st]], region, "slp"))
            seen_req.add(st)

    if len(seen_req) != N_SERIES_MONTHS or seen_req != set(req_idx.keys()):
        raise AuditError("slp", "month_count_mismatch")
    if max_diff > FLOAT64_TOL:
        raise AuditError("slp", "tolerance_exceeded")
    return {"months": len(seen_req), "max_abs_diff": max_diff}


# ---------------------------------------------------------------------------
# (e) SOI Monthly Index
# ---------------------------------------------------------------------------

def audit_soi(
    path: Path,
    mm_soi: Any,
    cal: Mapping[str, Any],
) -> Dict[str, Any]:
    """Parse soi.long.data and verify all 410 monthly values."""
    if not path.is_file():
        raise AuditError("soi", "missing_source_file")
    req_idx = {st: i for i, st in enumerate(cal["wind_stamps"])}
    monthly: Dict[int, float] = {}
    prev_stamp: Optional[int] = None

    with path.open("r", encoding="latin1") as src:
        header = next(src, None)
        if header is None:
            raise AuditError("soi", "empty_file")
        hparts = header.split()
        if len(hparts) != 2:
            raise AuditError("soi", "malformed_header")
        try:
            first_y, last_y = int(hparts[0]), int(hparts[1])
        except ValueError:
            raise AuditError("soi", "non_integer_header")
        if first_y > last_y:
            raise AuditError("soi", "invalid_year_range")
        for yr in range(first_y, last_y + 1):
            line = next(src, None)
            if line is None:
                raise AuditError("soi", "unexpected_eof")
            toks = line.split()
            if len(toks) != 13:
                raise AuditError("soi", "malformed_row")
            try:
                rec_y = int(toks[0])
            except ValueError:
                raise AuditError("soi", "non_integer_year")
            if rec_y != yr:
                raise AuditError("soi", "year_sequence_mismatch")
            for m_idx, tok in enumerate(toks[1:], 1):
                try:
                    val = float(tok)
                except ValueError:
                    raise AuditError("soi", "non_numeric_value")
                st = ym_to_stamp(yr, m_idx)
                if prev_stamp is not None and st != prev_stamp + 1:
                    raise AuditError("soi", "non_contiguous_calendar")
                prev_stamp = st
                monthly[st] = val
        sent_line = next(src, None)
        if sent_line is None or not sent_line.strip():
            raise AuditError("soi", "missing_sentinel")
        try:
            sentinel = float(sent_line.strip())
        except ValueError:
            raise AuditError("soi", "invalid_sentinel")
        if not math.isfinite(sentinel):
            raise AuditError("soi", "non_finite_sentinel")

    max_diff = 0.0
    for st, idx in req_idx.items():
        if st not in monthly:
            raise AuditError("soi", "missing_required_month")
        val = monthly[st]
        if not math.isfinite(val) or val == sentinel or abs(val) >= 15.0:
            raise AuditError("soi", "value_out_of_range")
        max_diff = max(max_diff, abs(float(mm_soi[idx]) - val))

    if max_diff > FLOAT64_TOL:
        raise AuditError("soi", "tolerance_exceeded")
    return {"months": len(req_idx), "max_abs_diff": max_diff}


# ---------------------------------------------------------------------------
# (f) NOAA OLR Native 17x77 & Independent 5 deg Spherical-Area Aggregate
# ---------------------------------------------------------------------------

def aggregate_olr_2p5_to_5(padded: Any) -> Tuple[Any, Any]:
    """From 19x79 padded 2.5 deg patch (22.5N..-22.5S, 87.5E..282.5E), return (native, olr5)."""
    np = _import_numpy()
    arr = _as_unmasked_finite(padded, np.float64, "olr")
    if arr.shape != (19, 79):
        raise AuditError("olr", "invalid_padded_shape")
    native = np.ascontiguousarray(arr[1:18, 1:78], dtype=np.float64)
    ty = np.array([20.0, 15.0, 10.0, 5.0, 0.0, -5.0, -10.0, -15.0, -20.0], dtype=np.float64)
    w_n = np.sin(np.deg2rad(ty + 2.5)) - np.sin(np.deg2rad(ty + 1.25))
    w_m = np.sin(np.deg2rad(ty + 1.25)) - np.sin(np.deg2rad(ty - 1.25))
    w_s = np.sin(np.deg2rad(ty - 1.25)) - np.sin(np.deg2rad(ty - 2.5))
    denom = np.sin(np.deg2rad(ty + 2.5)) - np.sin(np.deg2rad(ty - 2.5))
    lon_agg = 0.25 * arr[:, 0:77:2] + 0.50 * arr[:, 1:78:2] + 0.25 * arr[:, 2:79:2]
    olr5 = (
        w_n[:, None] * lon_agg[0:17:2]
        + w_m[:, None] * lon_agg[1:18:2]
        + w_s[:, None] * lon_agg[2:19:2]
    ) / denom[:, None]
    return native, np.ascontiguousarray(olr5, dtype=np.float64)


def audit_olr_dataset(
    ds: Any,
    mm_olr: Any,
    mm_olr5: Any,
    cal: Mapping[str, Any],
) -> Dict[str, Any]:
    """Audit an open NOAA monthly OLR NetCDF dataset against mm['olr'] and mm['olr5']."""
    np = _import_numpy()
    nc = _import_netcdf4()
    for name in ("time", "lat", "lon", "olr"):
        if name not in ds.variables:
            raise AuditError("olr", "missing_variable")

    time_var = ds.variables["time"]
    olr_var = ds.variables["olr"]
    if tuple(getattr(olr_var, "dimensions", ())) != ("time", "lat", "lon"):
        raise AuditError("olr", "invalid_olr_dims")
    if getattr(olr_var, "units", None) != "W/m^2":
        raise AuditError("olr", "invalid_olr_units")
    n_time = len(time_var)
    if tuple(olr_var.shape) != (n_time, 73, 144):
        raise AuditError("olr", "invalid_olr_shape")

    lat = _as_unmasked_finite(ds.variables["lat"][:], np.float64, "olr")
    lon = _as_unmasked_finite(ds.variables["lon"][:], np.float64, "olr")
    if lat.shape != (73,) or not np.allclose(lat, np.arange(90.0, -90.1, -2.5), atol=1e-6, rtol=0.0):
        raise AuditError("olr", "invalid_lat_grid")
    if lon.shape != (144,) or not np.allclose(lon, np.arange(0.0, 357.6, 2.5), atol=1e-6, rtol=0.0):
        raise AuditError("olr", "invalid_lon_grid")

    time_units = getattr(time_var, "units", None)
    if not isinstance(time_units, str) or not time_units.strip():
        raise AuditError("olr", "invalid_time_units")
    cal_name = str(getattr(time_var, "calendar", "standard")).strip().lower()
    if cal_name not in ALLOWED_CALENDARS:
        raise AuditError("olr", "unsupported_calendar")
    time_arr = _as_unmasked_finite(time_var[:], np.float64, "olr")
    dates = np.atleast_1d(nc.num2date(time_arr, units=time_units, calendar=cal_name))
    stamps = [ym_to_stamp(int(dt.year), int(dt.month)) for dt in dates]
    if not stamps or stamps != list(range(stamps[0], stamps[0] + len(stamps))):
        raise AuditError("olr", "non_contiguous_calendar")

    req_idx = {st: i for i, st in enumerate(cal["wind_stamps"])}
    stamp_to_t = {st: t_idx for t_idx, st in enumerate(stamps)}
    d_olr = 0.0
    d_olr5 = 0.0
    for st, m_idx in req_idx.items():
        if st not in stamp_to_t:
            raise AuditError("olr", "missing_required_month")
        t_idx = stamp_to_t[st]
        padded = _as_unmasked_finite(olr_var[t_idx, 27:46, 35:114], np.float64, "olr")
        native, olr5 = aggregate_olr_2p5_to_5(padded)
        if not (
            np.all((native >= 0.0) & (native <= 500.0))
            and np.all((olr5 >= 0.0) & (olr5 <= 500.0))
        ):
            raise AuditError("olr", "value_out_of_range")
        d_olr = max(d_olr, _max_abs_diff(mm_olr[m_idx], native, "olr"))
        d_olr5 = max(d_olr5, _max_abs_diff(mm_olr5[m_idx], olr5, "olr"))

    if max(d_olr, d_olr5) > FLOAT64_TOL:
        raise AuditError("olr", "tolerance_exceeded")
    return {
        "months": len(req_idx),
        "olr_max_abs_diff": d_olr,
        "olr5_max_abs_diff": d_olr5,
    }


def audit_noaa_olr(
    path: Path,
    mm_olr: Any,
    mm_olr5: Any,
    cal: Mapping[str, Any],
) -> Dict[str, Any]:
    """Open NOAA OLR NetCDF read-only and verify all 410 months."""
    nc = _import_netcdf4()
    if not path.is_file():
        raise AuditError("olr", "missing_source_file")
    ds = nc.Dataset(str(path), "r")
    try:
        return audit_olr_dataset(ds, mm_olr, mm_olr5, cal)
    finally:
        ds.close()


# ---------------------------------------------------------------------------
# CLI and zero-leakage orchestration
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = _SilentArgParser(
        description="Read-only independent audit of raw source fields vs NPZ caches.",
        add_help=True,
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--fields", type=Path, default=Path("runs/mm-fields-v1/fields.npz"))
    parser.add_argument(
        "--physical-fields",
        type=Path,
        default=Path("runs/physical-fields-v1/fields.npz"),
    )
    return parser


def run_audit(data_dir: Path, mm_path: Path, phys_path: Path) -> List[str]:
    """Execute all audit stages and return sanitized aggregate summary lines."""
    cal = build_expected_calendar()
    lines = [
        f"PASS calendar targets={len(cal['years'])} wind_months={len(cal['wind_stamps'])} "
        f"salt_months={len(cal['salt_stamps'])} wind_days={cal['total_days']}"
    ]

    mm, phys = load_and_validate_npz_pair(mm_path, phys_path, cal)
    lines.append(
        f"PASS npz_schema mm_keys={len(MM_EXPECTED_KEYS)} phys_keys={len(PHYS_EXPECTED_KEYS)}"
    )

    ext_dir = data_dir / "external"
    sha_res = verify_sha256_sidecars(ext_dir, expected_archive_filenames())
    if sha_res["status"] == "skipped":
        lines.append(f"PASS sha256 checked=0/{sha_res['total']} status=skipped")
    else:
        lines.append(
            f"PASS sha256 verified={sha_res['checked']}/{sha_res['total']} status=pass"
        )

    wind_res = audit_noaa_wind(ext_dir, phys["wind"], cal)
    lines.append(
        f"PASS wind days={wind_res['days']} "
        f"max_abs_diff={wind_res['max_abs_diff']:.3e} "
        f"wind_80deg_max_abs_diff={wind_res['wind_80deg_max_abs_diff']:.3e}"
    )

    en4_res = audit_en4(ext_dir, phys["salt"], phys["weight"], cal)
    lines.append(
        f"PASS en4 months={en4_res['months']} "
        f"salt_surf_max_abs_diff={en4_res['salt_surf_max_abs_diff']:.3e} "
        f"salt_diff_max_abs_diff={en4_res['salt_diff_max_abs_diff']:.3e} "
        f"weight_surf_max_abs_diff={en4_res['weight_surf_max_abs_diff']:.3e} "
        f"weight_deep_max_abs_diff={en4_res['weight_deep_max_abs_diff']:.3e}"
    )

    godas_res = audit_godas(data_dir, mm["ocean"], mm["truth"])
    lines.append(
        f"PASS godas samples={godas_res['samples']} "
        f"ocean_max_abs_diff={godas_res['ocean_max_abs_diff']:.3e} "
        f"truth_max_abs_diff={godas_res['truth_max_abs_diff']:.3e}"
    )

    slp_res = audit_hadslp2r(ext_dir / "hadslp2r.asc.gz", mm["slp"], cal)
    lines.append(
        f"PASS slp months={slp_res['months']} max_abs_diff={slp_res['max_abs_diff']:.3e}"
    )

    soi_res = audit_soi(ext_dir / "soi.long.data", mm["soi"], cal)
    lines.append(
        f"PASS soi months={soi_res['months']} max_abs_diff={soi_res['max_abs_diff']:.3e}"
    )

    olr_res = audit_noaa_olr(ext_dir / "noaa-olr.mon.mean.nc", mm["olr"], mm["olr5"], cal)
    lines.append(
        f"PASS olr months={olr_res['months']} "
        f"olr_max_abs_diff={olr_res['olr_max_abs_diff']:.3e} "
        f"olr5_max_abs_diff={olr_res['olr5_max_abs_diff']:.3e}"
    )
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        parser = build_arg_parser()
        args = parser.parse_args(argv)
        for line in run_audit(args.data, args.fields, args.physical_fields):
            print(line)
        print("AUDIT_RESULT=PASS")
        return 0
    except AuditError as exc:
        print(f"FAIL tag={exc.tag} detail={exc.detail}")
        print("AUDIT_RESULT=FAIL")
        return 1
    except Exception as exc:
        print(f"FAIL tag=unexpected error_type={type(exc).__name__}")
        print("AUDIT_RESULT=FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
