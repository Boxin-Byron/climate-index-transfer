"""Build and load aligned multimodal climate fields for lead-7 Niño3.4 experiments.

Design invariants:
- Python 3.9 compatible; module top level uses only the standard library plus
  sibling modules ``grid_aux`` and ``nino_auxiliary`` (both stdlib-only at import).
- Third-party packages (``numpy``, ``netCDF4``, ``torch``, ``scipy``) and
  ``train_grid`` are imported lazily inside functions.
- Only ``hadslp2r.asc.gz``, ``noaa-olr.mon.mean.nc``, and ``soi.long.data`` are
  verified and read from ``data/external``; ``olr.data`` is deliberately excluded.
- Atmospheric calendar spans strictly 1983-04..2017-05 (410 months); no future
  month is ever appended and missing/invalid required months abort immediately.
- GODAS lead-7 ocean inputs and archived 3mv targets are loaded for all 12 target
  start months (1984..2017, year-major then month-minor = 408 samples).
- ``make_fold(fields, year)`` applies causal training cutoffs (1984..year-2),
  checks label release delay against the earliest test ocean cutoff, and fits
  per-calendar-month z-score standardization on deduplicated training-window months.
- Output directories must not already exist; metadata written to ``run.json``
  contains only non-sensitive provenance, shapes, units, digests, and summary counts.
"""

import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import zipfile

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if __package__:
    from . import grid_aux as gaux
    from . import nino_auxiliary as aux
else:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import grid_aux as gaux
    import nino_auxiliary as aux


SCHEMA_VERSION = "multimodal_fields_v1"

LEAD = 7
OCEAN_LAG = 6  # o = t - 6
RELEASE_DELAY_MONTHS = 1

FIRST_YEAR = 1984
LAST_YEAR = 2017
N_YEARS = 34
N_MONTHS = 12
N_SAMPLES = 408

EVAL_FIRST_YEAR = 2000
EVAL_LAST_YEAR = 2017
EVAL_YEARS: Tuple[int, ...] = tuple(range(EVAL_FIRST_YEAR, EVAL_LAST_YEAR + 1))

FIRST_ATM_STAMP = aux.stamp(1983, 4)  # 23799
LAST_ATM_STAMP = aux.stamp(2017, 5)  # 24208
N_ATM_MONTHS = 410

REQUIRED_EXTERNAL_FILES: Tuple[str, ...] = (
    "hadslp2r.asc.gz",
    "noaa-olr.mon.mean.nc",
    "soi.long.data",
)

REGION_LAT_NORTH = 20.0
REGION_LAT_SOUTH = -20.0
REGION_LON_WEST = 90.0
REGION_LON_EAST = 280.0

SLP_SHAPE: Tuple[int, int] = (9, 39)
OLR_SHAPE: Tuple[int, int] = (17, 77)
OLR5_SHAPE: Tuple[int, int] = (9, 39)
OCEAN_SHAPE: Tuple[int, int, int, int, int] = (408, 3, 2, 24, 72)

EXPECTED_NPZ_KEYS: Tuple[str, ...] = (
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

MAX_ABS_OCEAN = 100.0
SLP_MIN_HPA = 800.0
SLP_MAX_HPA = 1150.0
OLR_MIN_WM2 = 0.0
OLR_MAX_WM2 = 500.0
SOI_ABS_LIMIT = 15.0

FIELD_UNITS: Dict[str, str] = {
    "ocean": "standardized_anomaly_archive",
    "truth": "degC_nino34_3mv_anomaly",
    "year": "calendar_year",
    "month": "target_start_month_1_to_12",
    "stamps": "months_since_0000_01",
    "window": "index_into_stamps",
    "slp": "hPa",
    "olr": "W/m^2",
    "olr5": "W/m^2",
    "soi": "standardized_index",
}

DEFAULT_DATA_DIR = Path("data")
DEFAULT_AUDIT_CSV = Path("results/nino34/source_audit.csv")


def _import_train_grid() -> Any:
    if __package__:
        from . import train_grid as tgrid
    else:
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        import train_grid as tgrid
    return tgrid


def _to_float32_array(obj: Any) -> Any:
    np = aux._import_numpy()
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().numpy()
    return np.asarray(obj, dtype=np.float32)


def _is_hex_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _validate_non_bool_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _validate_required_stamps(required_stamps: Sequence[int]) -> List[int]:
    req: List[int] = []
    for item in required_stamps:
        if isinstance(item, bool) or not isinstance(item, (int,)):
            try:
                np = aux._import_numpy()
                if isinstance(item, np.integer) and not isinstance(item, np.bool_):
                    item = int(item)
                else:
                    raise ValueError(f"Invalid stamp value: {item!r}")
            except ImportError as exc:
                raise ValueError(f"Invalid stamp value: {item!r}") from exc
        req.append(int(item))
    if not req:
        raise ValueError("required_stamps must be non-empty")
    if len(set(req)) != len(req):
        raise ValueError("required_stamps contains duplicate month stamps")
    return req


def _validate_regular_axis(values: Any, is_longitude: bool) -> Tuple[Any, float]:
    """Validate a regular 1-D coordinate vector and return (unwrapped_coord, half_step)."""
    np = aux._import_numpy()
    if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
        raise ValueError("Coordinate vector contains masked values")
    coord = np.asarray(np.ma.getdata(values), dtype=np.float64)
    if coord.ndim != 1 or coord.size < 2 or not np.all(np.isfinite(coord)):
        raise ValueError("A finite 1-D coordinate vector with >= 2 centres is required")
    if is_longitude:
        coord = np.rad2deg(np.unwrap(np.deg2rad(coord)))
    elif np.any(np.abs(coord) > 90.0):
        raise ValueError("Latitude lies outside [-90, 90]")
    delta = np.diff(coord)
    step = float((coord[-1] - coord[0]) / (len(coord) - 1))
    if step == 0.0 or not np.allclose(delta, step, atol=1e-8, rtol=1e-6):
        raise ValueError("Grid must be regularly spaced with no gaps or duplicate centres")
    if is_longitude and len(coord) * abs(step) > 360.0 + 1e-7:
        raise ValueError("Longitude grid covers the same meridian more than once")
    return coord, abs(step) / 2.0


def extract_region_field(
    field: Any,
    lat: Any,
    lon: Any,
    lat_north: float = REGION_LAT_NORTH,
    lat_south: float = REGION_LAT_SOUTH,
    lon_west: float = REGION_LON_WEST,
    lon_east: float = REGION_LON_EAST,
    step_lat: float = 5.0,
    step_lon: float = 5.0,
) -> Any:
    """Extract an inclusive N->S, W->E regional grid aligned to exact target coordinates."""
    np = aux._import_numpy()
    if np.ma.isMaskedArray(field) and np.ma.is_masked(field):
        raise ValueError("Field contains masked values")
    arr = np.asarray(np.ma.getdata(field), dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected field with ndim >= 2, got shape {arr.shape}")
    src_lat, _ = _validate_regular_axis(lat, is_longitude=False)
    src_lon, _ = _validate_regular_axis(lon, is_longitude=True)
    if arr.shape[-2:] != (src_lat.size, src_lon.size):
        raise ValueError(
            f"Field spatial shape {arr.shape[-2:]} does not match "
            f"coordinates ({src_lat.size}, {src_lon.size})"
        )
    if step_lat <= 0.0 or step_lon <= 0.0:
        raise ValueError("Target grid steps must be positive")
    if not (lat_north > lat_south and lon_east > lon_west):
        raise ValueError("Invalid target region bounds")

    n_lat_f = (lat_north - lat_south) / step_lat
    n_lon_f = (lon_east - lon_west) / step_lon
    if not np.isclose(n_lat_f, round(n_lat_f), atol=1e-7, rtol=0.0):
        raise ValueError("Latitude span is not an integer multiple of step_lat")
    if not np.isclose(n_lon_f, round(n_lon_f), atol=1e-7, rtol=0.0):
        raise ValueError("Longitude span is not an integer multiple of step_lon")

    tgt_lat = np.arange(
        lat_north, lat_south - step_lat * 1e-6, -step_lat, dtype=np.float64
    )
    tgt_lon = np.arange(
        lon_west, lon_east + step_lon * 1e-6, step_lon, dtype=np.float64
    )
    if (
        tgt_lat.size != int(round(n_lat_f)) + 1
        or not np.isclose(tgt_lat[0], lat_north, atol=1e-8, rtol=0.0)
        or not np.isclose(tgt_lat[-1], lat_south, atol=1e-8, rtol=0.0)
    ):
        raise ValueError("Failed to construct exact target latitude coordinates")
    if (
        tgt_lon.size != int(round(n_lon_f)) + 1
        or not np.isclose(tgt_lon[0], lon_west, atol=1e-8, rtol=0.0)
        or not np.isclose(tgt_lon[-1], lon_east, atol=1e-8, rtol=0.0)
    ):
        raise ValueError("Failed to construct exact target longitude coordinates")

    lat_indices: List[int] = []
    for ty in tgt_lat:
        hits = np.flatnonzero(np.abs(src_lat - ty) <= 1e-6)
        if hits.size != 1:
            raise ValueError(f"Expected unique match for latitude {ty}, found {hits.size}")
        lat_indices.append(int(hits[0]))

    lon_indices: List[int] = []
    for tx in tgt_lon:
        dist = np.abs(((src_lon - tx + 180.0) % 360.0) - 180.0)
        hits = np.flatnonzero(dist <= 1e-6)
        if hits.size != 1:
            raise ValueError(f"Expected unique match for longitude {tx}, found {hits.size}")
        lon_indices.append(int(hits[0]))

    out = np.take(np.take(arr, lat_indices, axis=-2), lon_indices, axis=-1)
    return np.ascontiguousarray(out, dtype=np.float64)


def compute_spherical_regrid_weights(
    src_lat: Any,
    src_lon: Any,
    dst_lat: Any,
    dst_lon: Any,
    dst_dlat: float = 5.0,
    dst_dlon: float = 5.0,
) -> Tuple[Any, Any]:
    """Compute separable spherical-area overlap weights (w_lat, w_lon) in float64."""
    np = aux._import_numpy()
    y, dy = _validate_regular_axis(src_lat, is_longitude=False)
    x, dx = _validate_regular_axis(src_lon, is_longitude=True)

    dst_lat_arr = np.asarray(dst_lat, dtype=np.float64)
    dst_lon_arr = np.asarray(dst_lon, dtype=np.float64)
    if (
        dst_lat_arr.ndim != 1
        or dst_lat_arr.size < 1
        or not np.all(np.isfinite(dst_lat_arr))
    ):
        raise ValueError("dst_lat must be a non-empty finite 1-D vector")
    if (
        dst_lon_arr.ndim != 1
        or dst_lon_arr.size < 1
        or not np.all(np.isfinite(dst_lon_arr))
    ):
        raise ValueError("dst_lon must be a non-empty finite 1-D vector")

    dlat = float(dst_dlat)
    dlon = float(dst_dlon)
    if not (math.isfinite(dlat) and dlat > 0.0):
        raise ValueError(f"dst_dlat must be finite and positive, got {dst_dlat!r}")
    if not (math.isfinite(dlon) and 0.0 < dlon <= 360.0):
        raise ValueError(f"dst_dlon must be in (0, 360], got {dst_dlon!r}")

    s_south = np.maximum(-90.0, y - dy)
    s_north = np.minimum(90.0, y + dy)
    w_lat = np.zeros((dst_lat_arr.size, y.size), dtype=np.float64)
    half_dlat = dlat / 2.0
    for i, ty in enumerate(dst_lat_arr):
        south = float(ty) - half_dlat
        north = float(ty) + half_dlat
        if not (-90.0 <= south < north <= 90.0):
            raise ValueError(f"Target latitude cell [{south}, {north}] outside [-90, 90]")
        overlap_s = np.maximum(south, s_south)
        overlap_n = np.minimum(north, s_north)
        strip = np.maximum(
            0.0,
            np.sin(np.deg2rad(overlap_n)) - np.sin(np.deg2rad(overlap_s)),
        )
        expected = float(np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south)))
        total = float(strip.sum())
        if not (expected > 0.0) or not np.isclose(total, expected, atol=0.0, rtol=1e-7):
            raise ValueError(
                f"Source latitude grid does not fully cover target cell [{south}, {north}]"
            )
        w_lat[i] = strip / total

    w_lon = np.zeros((dst_lon_arr.size, x.size), dtype=np.float64)
    half_dlon = dlon / 2.0
    for j, tx in enumerate(dst_lon_arr):
        west = float(tx) - half_dlon
        centre = (x - west) % 360.0
        arc = np.zeros_like(centre)
        for shift in (-360.0, 0.0, 360.0):
            arc += np.maximum(
                0.0,
                np.minimum(centre + shift + dx, dlon) - np.maximum(centre + shift - dx, 0.0),
            )
        arc[arc < 1e-10] = 0.0
        total = float(arc.sum())
        if not np.isclose(total, dlon, atol=0.0, rtol=1e-7):
            raise ValueError(
                f"Source longitude grid does not fully cover target cell "
                f"[{west}, {west + dlon}]"
            )
        w_lon[j] = arc / total

    return w_lat, w_lon


def regrid_spherical_area(field: Any, w_lat: Any, w_lon: Any) -> Any:
    """Apply separable spherical-area weights to the last two axes of field."""
    np = aux._import_numpy()
    if np.ma.isMaskedArray(field) and np.ma.is_masked(field):
        raise ValueError("Cannot regrid masked field values")
    arr = np.asarray(np.ma.getdata(field), dtype=np.float64)
    wl = np.asarray(w_lat, dtype=np.float64)
    wx = np.asarray(w_lon, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected field with ndim >= 2, got shape {arr.shape}")
    if wl.ndim != 2 or wx.ndim != 2:
        raise ValueError("Regrid weight matrices must be 2-D")
    if arr.shape[-2] != wl.shape[1] or arr.shape[-1] != wx.shape[1]:
        raise ValueError(
            f"Field shape {arr.shape[-2:]} incompatible with weight shapes "
            f"{wl.shape} and {wx.shape}"
        )
    if not (np.all(np.isfinite(arr)) and np.all(np.isfinite(wl)) and np.all(np.isfinite(wx))):
        raise ValueError("Non-finite input encountered in spherical regridding")
    out = np.matmul(np.matmul(wl, arr), wx.T)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite result encountered in spherical regridding")
    return np.ascontiguousarray(out, dtype=np.float64)


def load_required_audit_hashes(audit_csv: Path) -> Dict[str, str]:
    """Read expected SHA256 digests for the 3 required external files (ignoring olr.data)."""
    audit_path = Path(audit_csv)
    if not audit_path.is_file():
        raise ValueError(f"Audit CSV file does not exist: {audit_path}")

    expected: Dict[str, str] = {}
    with audit_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if (
            reader.fieldnames is None
            or "source" not in reader.fieldnames
            or "sha256" not in reader.fieldnames
        ):
            raise ValueError("source_audit.csv must contain 'source' and 'sha256' columns")
        for row in reader:
            name = (row.get("source") or "").strip()
            digest = (row.get("sha256") or "").strip().lower()
            if not name:
                continue
            if name in expected:
                raise ValueError(f"Duplicate source entry in source_audit.csv: {name}")
            if not _is_hex_sha256(digest):
                raise ValueError(f"Invalid SHA256 hex digest in source_audit.csv for {name}")
            expected[name] = digest

    missing = [name for name in REQUIRED_EXTERNAL_FILES if name not in expected]
    if missing:
        raise ValueError(
            f"Missing required sources in source_audit.csv: {', '.join(missing)}"
        )
    return {name: expected[name] for name in REQUIRED_EXTERNAL_FILES}


def verify_required_external_sha256(
    external_dir: Path,
    audit_csv: Path,
) -> Dict[str, str]:
    """Verify SHA256 digests for ONLY the 3 required external files."""
    ext_path = Path(external_dir)
    expected = load_required_audit_hashes(audit_csv)
    verified: Dict[str, str] = {}
    for name in REQUIRED_EXTERNAL_FILES:
        file_path = ext_path / name
        if not file_path.is_file():
            raise ValueError(f"Missing required external file: {name}")
        actual = aux.sha256_file(file_path)
        if actual != expected[name]:
            raise ValueError(
                f"SHA256 mismatch for {name}: expected {expected[name]}, got {actual}"
            )
        verified[name] = actual
    return verified


def build_calendar_and_window() -> Tuple[Any, Any, Any, Any]:
    """Return (year, month, stamps, window) with strict lead-7 lagged alignment."""
    np = aux._import_numpy()
    year = np.repeat(np.arange(FIRST_YEAR, LAST_YEAR + 1, dtype=np.int64), N_MONTHS)
    month = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_YEARS)
    stamps = np.arange(FIRST_ATM_STAMP, LAST_ATM_STAMP + 1, dtype=np.int64)
    if stamps.size != N_ATM_MONTHS:
        raise ValueError(f"Expected {N_ATM_MONTHS} atmospheric months, got {stamps.size}")

    stamp_to_idx = {int(st): idx for idx, st in enumerate(stamps)}
    window = np.empty((N_SAMPLES, 3), dtype=np.int64)
    for i in range(N_SAMPLES):
        t = aux.stamp(int(year[i]), int(month[i]))
        o = t - OCEAN_LAG
        aux_stamps = (o - 3, o - 2, o - 1)
        indices: List[int] = []
        for st in aux_stamps:
            if st not in stamp_to_idx:
                raise ValueError(
                    f"Required atmospheric stamp {gaux.month_label(st)} "
                    f"outside calendar range"
                )
            indices.append(stamp_to_idx[st])
        if indices != [i, i + 1, i + 2]:
            raise ValueError(
                f"Unexpected window indices at sample {i}: {indices}, "
                f"expected {[i, i + 1, i + 2]}"
            )
        window[i] = indices

    if int(window.min()) < 0 or int(window.max()) >= N_ATM_MONTHS:
        raise ValueError("Window indices out of bounds")
    return year, month, stamps, window


def load_godas_l7_all_months(data_dir: Path) -> Tuple[Any, Any, Any, Any]:
    """Load lead-7 GODAS inputs and archived 3mv labels for all 12 start months (1984..2017)."""
    np = aux._import_numpy()
    tgrid = _import_train_grid()
    data_path = Path(data_dir)

    ocean = np.empty(OCEAN_SHAPE, dtype=np.float32)
    truth = np.empty((N_SAMPLES,), dtype=np.float32)
    for m in range(1, N_MONTHS + 1):
        task = tgrid.decode_task(tgrid.encode_task(LEAD, m, tgrid.SEEDS[0]))
        x_raw, y_raw, n_raw = tgrid.load_godas(data_path, task)
        n_m = int(n_raw)
        if n_m != N_YEARS:
            raise ValueError(f"Expected {N_YEARS} GODAS rows for month {m}, got {n_m}")
        x_m = _to_float32_array(x_raw)
        y_m = _to_float32_array(y_raw)
        if x_m.shape != (N_YEARS, 3, 2, 24, 72):
            raise ValueError(f"Unexpected GODAS input shape for month {m}: {x_m.shape}")
        if y_m.shape != (N_YEARS,):
            raise ValueError(f"Unexpected GODAS label shape for month {m}: {y_m.shape}")
        if not np.all(np.isfinite(x_m)) or float(np.max(np.abs(x_m))) > MAX_ABS_OCEAN:
            raise ValueError(f"Non-finite or out-of-range GODAS inputs for month {m}")
        if not np.all(np.isfinite(y_m)) or float(np.max(np.abs(y_m))) > MAX_ABS_OCEAN:
            raise ValueError(f"Non-finite or out-of-range GODAS labels for month {m}")

        row_indices = np.arange(N_YEARS, dtype=np.int64) * N_MONTHS + (m - 1)
        ocean[row_indices] = x_m
        truth[row_indices] = y_m

    year = np.repeat(np.arange(FIRST_YEAR, LAST_YEAR + 1, dtype=np.int64), N_MONTHS)
    month = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_YEARS)
    return ocean, truth, year, month


def load_hadslp2r_fields(
    path: Path,
    required_stamps: Sequence[int],
) -> Tuple[Any, Dict[str, Any]]:
    """Read hadslp2r.asc.gz, validate calendar & ranges, and extract 5 deg regional SLP (hPa)."""
    np = aux._import_numpy()
    file_path = Path(path)
    req_list = _validate_required_stamps(required_stamps)
    req_set = set(req_list)

    lat, lon = aux.hadslp2r_expected_coords()
    all_stamps: List[int] = []
    req_grids: Dict[int, Any] = {}
    outside_invalid = 0

    with gzip.open(str(file_path), "rt", encoding="ascii") as src:
        for header_line in src:
            parts = header_line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Malformed HadSLP2r month header in {file_path.name}: {header_line!r}"
                )
            try:
                y, m = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"Non-integer HadSLP2r month header in {file_path.name}: {header_line!r}"
                ) from exc
            st = aux.stamp(y, m)
            all_stamps.append(st)
            rows = gaux._read_hadslp_rows(src, y, m)
            grid = np.asarray(rows, dtype=np.float64) / 100.0
            valid = bool(
                np.all(np.isfinite(grid))
                and np.all((grid > SLP_MIN_HPA) & (grid < SLP_MAX_HPA))
            )
            if st in req_set:
                if not valid:
                    raise ValueError(
                        f"Invalid or out-of-range HadSLP2r grid at required month "
                        f"{gaux.month_label(st)}"
                    )
                req_grids[st] = grid
            elif not valid:
                outside_invalid += 1

    aux.validate_contiguous_calendar(all_stamps, file_path.name)
    missing = [gaux.month_label(st) for st in req_list if st not in req_grids]
    if missing:
        raise ValueError(
            f"Missing required HadSLP2r months: {', '.join(missing[:5])}"
            f" (total {len(missing)})"
        )

    global_slp = np.stack([req_grids[st] for st in req_list], axis=0)
    slp = extract_region_field(
        global_slp,
        lat,
        lon,
        lat_north=REGION_LAT_NORTH,
        lat_south=REGION_LAT_SOUTH,
        lon_west=REGION_LON_WEST,
        lon_east=REGION_LON_EAST,
        step_lat=5.0,
        step_lon=5.0,
    )
    if slp.shape != (len(req_list),) + SLP_SHAPE:
        raise ValueError(
            f"Unexpected extracted SLP shape {slp.shape}, "
            f"expected {(len(req_list),) + SLP_SHAPE}"
        )
    raw_check = {
        "raw_start": gaux.month_label(all_stamps[0]),
        "raw_end": gaux.month_label(all_stamps[-1]),
        "raw_n_months": len(all_stamps),
        "contiguous": True,
        "required_n_months": len(req_list),
        "required_invalid_count": 0,
        "outside_required_invalid_count": int(outside_invalid),
    }
    return slp, raw_check


def load_noaa_olr_fields(
    path: Path,
    required_stamps: Sequence[int],
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Read noaa-olr.mon.mean.nc and return (olr_2p5deg, olr_5deg, raw_check_dict)."""
    np = aux._import_numpy()
    nc = aux._import_netcdf4()
    file_path = Path(path)
    req_list = _validate_required_stamps(required_stamps)
    req_set = set(req_list)

    exp_lat, exp_lon = aux.olr_expected_coords()
    outside_invalid = 0
    req_grids: Dict[int, Any] = {}

    with nc.Dataset(str(file_path), "r") as ds:
        for var_name in ("time", "lat", "lon", "olr"):
            if var_name not in ds.variables:
                raise ValueError(f"Missing variable {var_name!r} in {file_path.name}")

        time_var = ds.variables["time"]
        data_var = ds.variables["olr"]
        raw_lat = ds.variables["lat"][:]
        raw_lon = ds.variables["lon"][:]
        if np.ma.isMaskedArray(raw_lat) and np.ma.is_masked(raw_lat):
            raise ValueError(f"Masked latitude values in {file_path.name}")
        if np.ma.isMaskedArray(raw_lon) and np.ma.is_masked(raw_lon):
            raise ValueError(f"Masked longitude values in {file_path.name}")
        lat_vals = np.asarray(np.ma.getdata(raw_lat), dtype=np.float64)
        lon_vals = np.asarray(np.ma.getdata(raw_lon), dtype=np.float64)

        units = getattr(data_var, "units", None)
        if units != "W/m^2":
            raise ValueError(f"Unexpected OLR units in {file_path.name}: {units!r}")
        if tuple(getattr(data_var, "dimensions", ())) != ("time", "lat", "lon"):
            raise ValueError(
                f"Unexpected OLR dimensions in {file_path.name}: "
                f"{getattr(data_var, 'dimensions', None)!r}"
            )
        if data_var.shape != (len(time_var), 73, 144):
            raise ValueError(
                f"Unexpected OLR shape in {file_path.name}: {data_var.shape}, "
                f"expected ({len(time_var)}, 73, 144)"
            )
        if lat_vals.shape != exp_lat.shape or not np.allclose(
            lat_vals, exp_lat, atol=1e-6, rtol=0.0
        ):
            raise ValueError("Unexpected OLR latitude grid; expected 90N..90S step 2.5")
        if lon_vals.shape != exp_lon.shape or not np.allclose(
            lon_vals, exp_lon, atol=1e-6, rtol=0.0
        ):
            raise ValueError("Unexpected OLR longitude grid; expected 0..357.5 step 2.5")

        time_units = getattr(time_var, "units", None)
        if not time_units:
            raise ValueError(f"Missing time units in {file_path.name}")
        calendar = getattr(time_var, "calendar", "standard")
        raw_time = time_var[:]
        if np.ma.isMaskedArray(raw_time) and np.ma.is_masked(raw_time):
            raise ValueError(f"Masked time values in {file_path.name}")
        time_arr = np.asarray(np.ma.getdata(raw_time), dtype=np.float64)
        if not np.all(np.isfinite(time_arr)):
            raise ValueError(f"Non-finite time values in {file_path.name}")

        dates = np.atleast_1d(nc.num2date(time_arr, units=time_units, calendar=calendar))
        all_stamps = [aux.stamp(int(dt.year), int(dt.month)) for dt in dates]
        aux.validate_contiguous_calendar(all_stamps, file_path.name)

        stamp_set = set(all_stamps)
        missing = [gaux.month_label(st) for st in req_list if st not in stamp_set]
        if missing:
            raise ValueError(
                f"Missing required NOAA OLR months: {', '.join(missing[:5])}"
                f" (total {len(missing)})"
            )

        for idx, st in enumerate(all_stamps):
            raw_slice = data_var[idx]
            is_masked = bool(np.ma.isMaskedArray(raw_slice) and np.ma.is_masked(raw_slice))
            grid = np.asarray(np.ma.getdata(raw_slice), dtype=np.float64)
            if grid.shape != (73, 144):
                raise ValueError(
                    f"Unexpected OLR slice shape at {gaux.month_label(st)}: {grid.shape}"
                )
            valid = bool(
                not is_masked
                and np.all(np.isfinite(grid))
                and np.all((grid >= OLR_MIN_WM2) & (grid <= OLR_MAX_WM2))
            )
            if st in req_set:
                if not valid:
                    raise ValueError(
                        f"Invalid, masked, or out-of-range OLR grid at required month "
                        f"{gaux.month_label(st)}"
                    )
                req_grids[st] = np.array(grid, dtype=np.float64, copy=True)
            elif not valid:
                outside_invalid += 1

    global_olr = np.stack([req_grids[st] for st in req_list], axis=0)
    olr = extract_region_field(
        global_olr,
        lat_vals,
        lon_vals,
        lat_north=REGION_LAT_NORTH,
        lat_south=REGION_LAT_SOUTH,
        lon_west=REGION_LON_WEST,
        lon_east=REGION_LON_EAST,
        step_lat=2.5,
        step_lon=2.5,
    )
    dst_lat = np.arange(
        REGION_LAT_NORTH, REGION_LAT_SOUTH - 1e-6, -5.0, dtype=np.float64
    )
    dst_lon = np.arange(
        REGION_LON_WEST, REGION_LON_EAST + 1e-6, 5.0, dtype=np.float64
    )
    w_lat, w_lon = compute_spherical_regrid_weights(
        lat_vals, lon_vals, dst_lat, dst_lon, dst_dlat=5.0, dst_dlon=5.0
    )
    olr5 = regrid_spherical_area(global_olr, w_lat, w_lon)

    if olr.shape != (len(req_list),) + OLR_SHAPE:
        raise ValueError(
            f"Unexpected extracted OLR shape {olr.shape}, "
            f"expected {(len(req_list),) + OLR_SHAPE}"
        )
    if olr5.shape != (len(req_list),) + OLR5_SHAPE:
        raise ValueError(
            f"Unexpected regridded OLR5 shape {olr5.shape}, "
            f"expected {(len(req_list),) + OLR5_SHAPE}"
        )
    if not (
        np.all(np.isfinite(olr))
        and np.all((olr >= OLR_MIN_WM2) & (olr <= OLR_MAX_WM2))
        and np.all(np.isfinite(olr5))
        and np.all((olr5 >= OLR_MIN_WM2) & (olr5 <= OLR_MAX_WM2))
    ):
        raise ValueError("Extracted or regridded OLR values outside [0, 500] W/m^2")

    raw_check = {
        "raw_start": gaux.month_label(all_stamps[0]),
        "raw_end": gaux.month_label(all_stamps[-1]),
        "raw_n_months": len(all_stamps),
        "contiguous": True,
        "required_n_months": len(req_list),
        "required_invalid_count": 0,
        "outside_required_invalid_count": int(outside_invalid),
    }
    return olr, olr5, raw_check


def load_soi_series(
    path: Path,
    required_stamps: Sequence[int],
) -> Tuple[Any, Dict[str, Any]]:
    """Read soi.long.data and return (soi_array, raw_check_dict)."""
    np = aux._import_numpy()
    file_path = Path(path)
    req_list = _validate_required_stamps(required_stamps)
    req_set = set(req_list)

    monthly = aux.parse_standard_index_file(file_path)
    all_stamps = sorted(monthly.keys())
    aux.validate_contiguous_calendar(all_stamps, file_path.name)

    outside_invalid = sum(
        1 for st in all_stamps if st not in req_set and monthly[st] is None
    )
    vals: List[float] = []
    for st in req_list:
        if st not in monthly:
            raise ValueError(
                f"Missing required SOI month {gaux.month_label(st)} in {file_path.name}"
            )
        val = monthly[st]
        if val is None or not math.isfinite(val) or abs(val) >= SOI_ABS_LIMIT:
            raise ValueError(
                f"Invalid or sentinel SOI value at required month "
                f"{gaux.month_label(st)} in {file_path.name}"
            )
        vals.append(float(val))

    soi = np.asarray(vals, dtype=np.float64)
    raw_check = {
        "raw_start": gaux.month_label(all_stamps[0]),
        "raw_end": gaux.month_label(all_stamps[-1]),
        "raw_n_months": len(all_stamps),
        "contiguous": True,
        "required_n_months": len(req_list),
        "required_invalid_count": 0,
        "outside_required_invalid_count": int(outside_invalid),
    }
    return soi, raw_check


def validate_fields(fields: Mapping[str, Any]) -> None:
    """Strictly validate keys, dtypes, shapes, calendar, windows, finiteness, and ranges."""
    np = aux._import_numpy()
    if not isinstance(fields, Mapping):
        raise ValueError("fields must be a mapping")
    if set(fields.keys()) != set(EXPECTED_NPZ_KEYS):
        raise ValueError(
            f"Unexpected field keys: {sorted(fields.keys())}, "
            f"expected {sorted(EXPECTED_NPZ_KEYS)}"
        )

    expected_specs: Dict[str, Tuple[Any, Tuple[int, ...]]] = {
        "ocean": (np.dtype("float32"), OCEAN_SHAPE),
        "truth": (np.dtype("float32"), (N_SAMPLES,)),
        "year": (np.dtype("int64"), (N_SAMPLES,)),
        "month": (np.dtype("int64"), (N_SAMPLES,)),
        "stamps": (np.dtype("int64"), (N_ATM_MONTHS,)),
        "window": (np.dtype("int64"), (N_SAMPLES, 3)),
        "slp": (np.dtype("float64"), (N_ATM_MONTHS,) + SLP_SHAPE),
        "olr": (np.dtype("float64"), (N_ATM_MONTHS,) + OLR_SHAPE),
        "olr5": (np.dtype("float64"), (N_ATM_MONTHS,) + OLR5_SHAPE),
        "soi": (np.dtype("float64"), (N_ATM_MONTHS,)),
    }

    for key in EXPECTED_NPZ_KEYS:
        arr = fields[key]
        if not isinstance(arr, np.ndarray) or np.ma.isMaskedArray(arr):
            raise ValueError(f"Field {key!r} must be an unmasked numpy.ndarray")
        if arr.dtype.kind == "O":
            raise ValueError(f"Field {key!r} must not have object dtype")
        exp_dtype, exp_shape = expected_specs[key]
        if arr.dtype != exp_dtype:
            raise ValueError(f"Field {key!r} must have dtype {exp_dtype}, got {arr.dtype}")
        if arr.shape != exp_shape:
            raise ValueError(f"Field {key!r} must have shape {exp_shape}, got {arr.shape}")

    exp_year = np.repeat(np.arange(FIRST_YEAR, LAST_YEAR + 1, dtype=np.int64), N_MONTHS)
    exp_month = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_YEARS)
    exp_stamps = np.arange(FIRST_ATM_STAMP, LAST_ATM_STAMP + 1, dtype=np.int64)
    exp_window = (
        np.arange(N_SAMPLES, dtype=np.int64)[:, None]
        + np.arange(3, dtype=np.int64)[None, :]
    )

    if not np.array_equal(fields["year"], exp_year):
        raise ValueError("Field 'year' does not match expected 1984..2017 year-major order")
    if not np.array_equal(fields["month"], exp_month):
        raise ValueError("Field 'month' does not match expected 1..12 month-minor order")
    if not np.array_equal(fields["stamps"], exp_stamps):
        raise ValueError("Field 'stamps' does not match expected 1983-04..2017-05 calendar")

    window = fields["window"]
    if int(window.min()) < 0 or int(window.max()) >= N_ATM_MONTHS:
        raise ValueError("Field 'window' contains out-of-bounds indices")
    if not np.array_equal(window, exp_window):
        raise ValueError("Field 'window' does not match expected [i, i+1, i+2] alignment")

    expected_win_stamps = (
        ((12 * fields["year"] + fields["month"] - 1) - OCEAN_LAG)[:, None]
        + np.array([-3, -2, -1], dtype=np.int64)[None, :]
    )
    if not np.array_equal(fields["stamps"][window], expected_win_stamps):
        raise ValueError("Field 'window' stamps do not match lagged (o-3, o-2, o-1) rule")

    for key in ("ocean", "truth", "slp", "olr", "olr5", "soi"):
        if not np.all(np.isfinite(fields[key])):
            raise ValueError(f"Field {key!r} contains non-finite values")

    if float(np.max(np.abs(fields["ocean"]))) > MAX_ABS_OCEAN:
        raise ValueError("Field 'ocean' exceeds physical bound |value| <= 100")
    if float(np.max(np.abs(fields["truth"]))) > MAX_ABS_OCEAN:
        raise ValueError("Field 'truth' exceeds physical bound |value| <= 100")
    slp = fields["slp"]
    if not np.all((slp > SLP_MIN_HPA) & (slp < SLP_MAX_HPA)):
        raise ValueError("Field 'slp' contains values outside (800, 1150) hPa")
    for key in ("olr", "olr5"):
        arr = fields[key]
        if not np.all((arr >= OLR_MIN_WM2) & (arr <= OLR_MAX_WM2)):
            raise ValueError(f"Field {key!r} contains values outside [0, 500] W/m^2")
    if not np.all(np.abs(fields["soi"]) < SOI_ABS_LIMIT):
        raise ValueError("Field 'soi' contains values outside (-15, 15)")


def _compute_code_sha256() -> Dict[str, str]:
    rel_paths = {
        "multimodal_fields.py": "scripts/multimodal_fields.py",
        "nino_auxiliary.py": "scripts/nino_auxiliary.py",
        "grid_aux.py": "scripts/grid_aux.py",
        "train_grid.py": "scripts/train_grid.py",
        "train_djf.py": "scripts/train_djf.py",
        "climate_indices.py": "indices/climate_indices.py",
    }
    return {name: aux.sha256_file(REPO_ROOT / rel) for name, rel in rel_paths.items()}


def _serialize_fields_npz(fields: Mapping[str, Any]) -> bytes:
    np = aux._import_numpy()
    buf = io.BytesIO()
    payload = {key: fields[key] for key in EXPECTED_NPZ_KEYS}
    np.savez(buf, **payload)
    return buf.getvalue()


def _build_run_metadata(
    fields: Mapping[str, Any],
    npz_sha256: str,
    input_sha256: Mapping[str, str],
    audit_csv_sha256: str,
    raw_checks: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    shapes = {key: [int(dim) for dim in fields[key].shape] for key in EXPECTED_NPZ_KEYS}
    field_meta = {
        key: {
            "dtype": str(fields[key].dtype),
            "shape": shapes[key],
            "unit": FIELD_UNITS[key],
        }
        for key in EXPECTED_NPZ_KEYS
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "fields_npz": "fields.npz",
        "fields_npz_sha256": npz_sha256,
        "input_sha256": dict(input_sha256),
        "audit_csv_sha256": audit_csv_sha256,
        "code_sha256": _compute_code_sha256(),
        "time_range": {
            "target_years": [FIRST_YEAR, LAST_YEAR],
            "target_months": [1, N_MONTHS],
            "first_target": "JFM1984",
            "last_target": "DJF2017",
            "atm_start": gaux.month_label(FIRST_ATM_STAMP),
            "atm_end": gaux.month_label(LAST_ATM_STAMP),
            "n_atm_months": N_ATM_MONTHS,
            "n_samples": N_SAMPLES,
            "lead": LEAD,
            "ocean_lag": OCEAN_LAG,
            "aux_lag_relative_to_ocean": 1,
        },
        "shapes": shapes,
        "units": dict(FIELD_UNITS),
        "fields": field_meta,
        "spatial_grids": {
            "slp": {
                "lat_north": REGION_LAT_NORTH,
                "lat_south": REGION_LAT_SOUTH,
                "lat_step": -5.0,
                "n_lat": SLP_SHAPE[0],
                "lon_west": REGION_LON_WEST,
                "lon_east": REGION_LON_EAST,
                "lon_step": 5.0,
                "n_lon": SLP_SHAPE[1],
            },
            "olr": {
                "lat_north": REGION_LAT_NORTH,
                "lat_south": REGION_LAT_SOUTH,
                "lat_step": -2.5,
                "n_lat": OLR_SHAPE[0],
                "lon_west": REGION_LON_WEST,
                "lon_east": REGION_LON_EAST,
                "lon_step": 2.5,
                "n_lon": OLR_SHAPE[1],
            },
            "olr5": {
                "lat_north": REGION_LAT_NORTH,
                "lat_south": REGION_LAT_SOUTH,
                "lat_step": -5.0,
                "n_lat": OLR5_SHAPE[0],
                "lon_west": REGION_LON_WEST,
                "lon_east": REGION_LON_EAST,
                "lon_step": 5.0,
                "n_lon": OLR5_SHAPE[1],
            },
            "ocean": {
                "n_months_in_sample": OCEAN_SHAPE[1],
                "n_channels": OCEAN_SHAPE[2],
                "n_lat": OCEAN_SHAPE[3],
                "n_lon": OCEAN_SHAPE[4],
            },
        },
        "raw_calendar_checks": {
            name: dict(check) for name, check in raw_checks.items()
        },
        "summary": {
            "n_samples": N_SAMPLES,
            "n_atm_months": N_ATM_MONTHS,
            "n_years": N_YEARS,
            "n_target_months": N_MONTHS,
            "olr_index_used": False,
            "shapes": shapes,
            "checks_passed": True,
            "anomalies_in_required_range": 0,
        },
    }


def build_multimodal_fields(
    data_dir: Path,
    audit_csv: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Verify inputs, assemble aligned multimodal fields, and write fields.npz + run.json."""
    data_path = Path(data_dir)
    audit_path = Path(audit_csv)
    out_path = Path(out_dir)

    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")

    external_dir = data_path / "external"
    ext_sha = verify_required_external_sha256(external_dir, audit_path)

    year, month, stamps, window = build_calendar_and_window()
    if int(stamps.max()) != LAST_ATM_STAMP:
        raise ValueError("Atmospheric calendar must end strictly at 2017-05")

    ocean, truth, g_year, g_month = load_godas_l7_all_months(data_path)
    np = aux._import_numpy()
    if not np.array_equal(year, g_year) or not np.array_equal(month, g_month):
        raise ValueError("GODAS calendar ordering mismatch")

    req_stamps = [int(st) for st in stamps]
    slp, slp_check = load_hadslp2r_fields(external_dir / "hadslp2r.asc.gz", req_stamps)
    olr, olr5, olr_check = load_noaa_olr_fields(
        external_dir / "noaa-olr.mon.mean.nc", req_stamps
    )
    soi, soi_check = load_soi_series(external_dir / "soi.long.data", req_stamps)

    fields: Dict[str, Any] = {
        "ocean": ocean,
        "truth": truth,
        "year": year,
        "month": month,
        "stamps": stamps,
        "window": window,
        "slp": slp,
        "olr": olr,
        "olr5": olr5,
        "soi": soi,
    }
    validate_fields(fields)

    tgrid = _import_train_grid()
    godas_lay = tgrid.SOURCES["GODAS"]
    godas_input_name = str(godas_lay["input"])
    godas_label_name = str(godas_lay["label"])

    input_sha256: Dict[str, str] = {
        "hadslp2r.asc.gz": ext_sha["hadslp2r.asc.gz"],
        "noaa-olr.mon.mean.nc": ext_sha["noaa-olr.mon.mean.nc"],
        "soi.long.data": ext_sha["soi.long.data"],
        godas_input_name: aux.sha256_file(data_path / godas_input_name),
        godas_label_name: aux.sha256_file(data_path / godas_label_name),
    }
    audit_csv_sha256 = aux.sha256_file(audit_path)

    npz_bytes = _serialize_fields_npz(fields)
    npz_sha256 = sha256(npz_bytes).hexdigest()
    raw_checks = {
        "hadslp2r": slp_check,
        "noaa_olr": olr_check,
        "soi": soi_check,
    }
    run_meta = _build_run_metadata(
        fields, npz_sha256, input_sha256, audit_csv_sha256, raw_checks
    )
    json.dumps(run_meta, indent=2, allow_nan=False)

    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")
    out_path.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        os.chmod(str(out_path), 0o700)
    except OSError:
        pass

    gaux._atomic_write_bytes(out_path / "fields.npz", npz_bytes)
    aux.atomic_write_json(out_path / "run.json", run_meta)
    return run_meta


def load_fields(path: Path) -> Dict[str, Any]:
    """Verify sibling run.json and SHA256, load fields.npz strictly, and validate contents."""
    np = aux._import_numpy()
    npz_path = Path(path)
    if not npz_path.is_file():
        raise ValueError(f"Fields archive does not exist: {npz_path}")

    run_path = npz_path.parent / "run.json"
    if not run_path.is_file():
        raise ValueError(f"Missing sibling run.json for fields archive: {npz_path.name}")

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

    expected_sha_raw = meta.get("fields_npz_sha256")
    if not isinstance(expected_sha_raw, str):
        raise ValueError("run.json missing valid fields_npz_sha256 string")
    expected_sha = expected_sha_raw.strip().lower()
    if not _is_hex_sha256(expected_sha):
        raise ValueError("run.json fields_npz_sha256 is not a valid 64-char hex digest")

    actual_sha = aux.sha256_file(npz_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA256 mismatch for {npz_path.name}: "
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

    if "shapes" in meta:
        actual_shapes = {key: [int(dim) for dim in arr.shape] for key, arr in fields.items()}
        if not isinstance(meta["shapes"], dict) or meta["shapes"] != actual_shapes:
            raise ValueError("run.json shapes do not match arrays in fields.npz")

    validate_fields(fields)
    return fields


def _check_fold_causality(
    years: Any,
    months: Any,
    stamps: Any,
    window: Any,
    train: Any,
    test: Any,
) -> None:
    """Verify training labels and atmospheric inputs strictly precede test ocean cutoff."""
    np = aux._import_numpy()
    train_t = 12 * years[train] + (months[train] - 1)
    train_label_release = train_t + 2 + RELEASE_DELAY_MONTHS
    test_o_min = int(np.min(12 * years[test] + (months[test] - 1) - OCEAN_LAG))
    if int(np.max(train_label_release)) >= test_o_min:
        raise ValueError(
            "Causal release-lag violation: training label release reaches test ocean cutoff"
        )
    if int(np.max(stamps[window[train]])) >= test_o_min:
        raise ValueError(
            "Causal input violation: training atmospheric month reaches test ocean cutoff"
        )


def _standardize_by_unique_month(
    arr: Any,
    unique_train_idx: Any,
    all_cal_months: Any,
    window: Any,
) -> Any:
    """Z-score by unique calendar-month stats from training windows, return float32 windows."""
    np = aux._import_numpy()
    src = np.asarray(arr, dtype=np.float64)
    train_cal_months = all_cal_months[unique_train_idx]
    norm = np.empty_like(src, dtype=np.float64)

    for m0 in range(N_MONTHS):
        sel = unique_train_idx[train_cal_months == m0]
        if sel.size < 2:
            raise ValueError(
                f"Fewer than 2 unique training months for calendar month {m0 + 1}"
            )
        subset = src[sel]
        mean = np.mean(subset, axis=0, dtype=np.float64)
        std = np.std(subset, axis=0, ddof=0, dtype=np.float64)
        if not (
            np.all(np.isfinite(mean))
            and np.all(np.isfinite(std))
            and np.all(std > 0.0)
        ):
            raise ValueError(
                f"Non-finite mean/std or zero variance in calendar month {m0 + 1}"
            )
        month_mask = all_cal_months == m0
        norm[month_mask] = (src[month_mask] - mean) / std

    if not np.all(np.isfinite(norm)):
        raise ValueError("Non-finite value produced during calendar-month standardization")

    out = np.array(norm[window], dtype=np.float32, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite float32 value produced after standardization cast")
    return out


def make_fold(fields: Mapping[str, Any], year: int) -> Dict[str, Any]:
    """Construct causal expanding-window fold indices and standardized atmospheric tensors."""
    np = aux._import_numpy()
    eval_year = _validate_non_bool_int("year", year)
    if not (EVAL_FIRST_YEAR <= eval_year <= EVAL_LAST_YEAR):
        raise ValueError(
            f"year must be in {EVAL_FIRST_YEAR}..{EVAL_LAST_YEAR}, got {eval_year}"
        )

    validate_fields(fields)
    years = fields["year"]
    months = fields["month"]
    stamps = fields["stamps"]
    window = fields["window"]

    train = np.flatnonzero((years >= FIRST_YEAR) & (years <= eval_year - 2)).astype(np.int64)
    expected_train = (eval_year - 1 - FIRST_YEAR) * N_MONTHS
    if train.size != expected_train:
        raise ValueError(
            f"Expected {expected_train} train samples for year {eval_year}, got {train.size}"
        )
    test = np.flatnonzero(years == eval_year).astype(np.int64)
    if test.size != N_MONTHS:
        raise ValueError(
            f"Expected {N_MONTHS} test samples for year {eval_year}, got {test.size}"
        )

    _check_fold_causality(years, months, stamps, window, train, test)

    unique_train_idx = np.unique(window[train])
    all_cal_months = stamps % 12

    slp_norm = _standardize_by_unique_month(
        fields["slp"], unique_train_idx, all_cal_months, window
    )
    olr_norm = _standardize_by_unique_month(
        fields["olr"], unique_train_idx, all_cal_months, window
    )
    olr5_norm = _standardize_by_unique_month(
        fields["olr5"], unique_train_idx, all_cal_months, window
    )
    soi_norm = _standardize_by_unique_month(
        fields["soi"], unique_train_idx, all_cal_months, window
    )[..., None]

    return {
        "train": train,
        "test": test,
        "slp": slp_norm,
        "olr": olr_norm,
        "olr5": olr5_norm,
        "soi": soi_norm,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build aligned lead-7 multimodal atmospheric and GODAS ocean fields "
            "(1984-2017 targets, 1983-04..2017-05 atmosphere)."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Root data directory containing GODAS NetCDF files and external/.",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=DEFAULT_AUDIT_CSV,
        help="Path to source_audit.csv containing SHA256 digests.",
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
    meta = build_multimodal_fields(args.data, args.audit_csv, args.out)
    summary = meta["summary"]
    shapes = summary["shapes"]
    print(
        "MM_FIELDS_OK samples=%d atm_months=%d years=%d months=%d "
        "slp=%s olr=%s olr5=%s soi=%s checks=%s anomalies=%d"
        % (
            summary["n_samples"],
            summary["n_atm_months"],
            summary["n_years"],
            summary["n_target_months"],
            tuple(shapes["slp"]),
            tuple(shapes["olr"]),
            tuple(shapes["olr5"]),
            tuple(shapes["soi"]),
            summary["checks_passed"],
            summary["anomalies_in_required_range"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
