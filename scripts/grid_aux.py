"""Phase-2 lead x target-season atmospheric auxiliary increment (frozen FNO+Transformer grid).

Reuses ``nino_auxiliary`` (parsers, SHA256 audit, ridge, metrics helpers) and the
nine experiments of ``fno_winter_aux`` on all 23 leads x 12 start months.

Input: ``grid.npz`` (keys ``truth``, ``post``; float64 [23, 12, 34]; axes
[L-1, k = month-1, year 1984..2017]; ``post`` is the frozen 3-seed mean).

Timing (absolute month stamps, as in ``nino_auxiliary.stamp``)
- t = 12*Y + k is the first target month (Y = target start year, k = month-1).
  n_t = 2 for L = 1 (two-month label), otherwise 3.  m(L) = max(1, L-1).
- The last ocean input month is o = t - m(L).  Atmospheric inputs are the three
  months o-3, o-2, o-1 (o itself is excluded); each predictor is their arithmetic
  mean, summed in that order and divided by 3 (same as ``extract_mam_series``).
  The names ``soi_mam`` ... ``olr_idx_mam`` are kept so the nine configurations
  stay literally identical to ``fno_winter_aux.EXPERIMENTS``; their meaning here
  is "mean of the three months before the last ocean input month".
  (L=7, DJF: o = June, window = MAM.)  Full-grid range: 1981-12 .. 2017-10.
- A training sample of year y (same L, same k) may be used for test year Y only if
  1984 <= y <= Y-2 and its label is released before the ocean input stops:
  12*y + k + (n_t - 1) + 1 <= o_Y  (one-month release delay).  This gives the
  cutoff Y - max(2, ceil((n_t + m)/12)): Y-3 for L = 23, Y-2 otherwise.
- Ocean feature = the same cell's frozen forecast ``post`` of the sample year.

Missing data: window months with a source gap/sentinel make the window NaN.  The
sample set of a (L, k) cell is common to all nine experiments: a year is available
only if all six windows and post/truth are finite (pairwise deletion, also for
B0_raw and B0_cal).  Unavailable test years keep their calendar position (NaN
prediction, mask False).  Nothing is filled or interpolated.  Fewer than two
training samples raises ValueError.  The negative control rolls the auxiliary
columns by one position inside the (possibly gapped) training fold, i.e. the
common-sample sequence shifts by one; without gaps this is the phase-1 control.

Bootstrap: the unit is the evaluation calendar year (18 positions, 2000..2017).
Three-year circular blocks, 6 blocks, starts uniform on 0..17, first 18 indices.
Generator: numpy ``RandomState([seed, block_len])`` (default seed
``nino_auxiliary.DEFAULT_BOOTSTRAP_SEED``), n_boot = 10000.  One index matrix is
shared by all seasons, leads and experiments.  Missing years stay masked in the
original calendar:  RMSE* = sqrt(C @ (mask*err^2) / (C @ mask)), C = draw counts.
Intervals are the 2.5 / 97.5 percentiles of the paired RMSE differences.

Outputs (new or empty --out only): cells.csv, leads.csv, yearly_arrays.npz
(server only), run_meta.json.  Python 3.9; the module top level uses only the
standard library (numpy / netCDF4 are imported lazily).
"""

import argparse
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from . import nino_auxiliary as aux
else:
    import nino_auxiliary as aux

SCHEMA_VERSION = "grid_aux_v1"

LEADS: Tuple[int, ...] = tuple(range(1, 24))
N_LEADS = len(LEADS)  # 23
N_MONTHS = 12
FIRST_YEAR = aux.FULL_FIRST_YEAR  # 1984
LAST_YEAR = aux.FULL_LAST_YEAR  # 2017
N_YEARS = aux.N_FULL_YEARS  # 34
GRID_SHAPE = (N_LEADS, N_MONTHS, N_YEARS)
EVAL_YEARS: Tuple[int, ...] = tuple(aux.EVAL_YEARS)
N_EVAL = len(EVAL_YEARS)  # 18
EVAL_OFFSET = aux.EVAL_FIRST_YEAR - FIRST_YEAR  # 16
RELEASE_DELAY_MONTHS = 1

# Required month range (inclusive) and the range the audit table counts over.
NEED_FIRST = aux.stamp(1981, 12)
NEED_LAST = aux.stamp(2017, 10)
AUDIT_FIRST = aux.stamp(1983, 1)
AUDIT_LAST = aux.stamp(2017, 12)
LOAD_FIRST = min(NEED_FIRST, AUDIT_FIRST)
LOAD_LAST = max(NEED_LAST, AUDIT_LAST)
AUDIT_COLUMN = "missing_months_1983_2017"

ATM_KEYS: Tuple[str, ...] = (
    "soi_mam",
    "slp_grad_mam",
    "olr_w_mam",
    "olr_c_mam",
    "olr_e_mam",
    "olr_idx_mam",
)
# One representative predictor per source file (the three OLR boxes share validity).
SOURCE_KEYS: Dict[str, str] = {
    "hadslp2r.asc.gz": "slp_grad_mam",
    "soi.long.data": "soi_mam",
    "noaa-olr.mon.mean.nc": "olr_w_mam",
    "olr.data": "olr_idx_mam",
}

B12_PRESSURE = ("B12_pressure", ("ocean", "soi_mam", "slp_grad_mam"), "ridge")
EXPERIMENTS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = tuple(aux.EXPERIMENTS) + (
    B12_PRESSURE,
)
EXP_NAMES: Tuple[str, ...] = tuple(name for name, _, _ in EXPERIMENTS)
N_EXP = len(EXPERIMENTS)  # 9
RAW_IDX = EXP_NAMES.index("B0_raw")
CAL_IDX = EXP_NAMES.index("B0_cal")
NEGCTRL_MODE = "ridge_negctrl_roll1"

BLOCK_LEN = aux.PRIMARY_BLOCK_LEN  # 3
BOOT_CHUNK = 2000
CI_PERCENTILES = (2.5, 97.5)
OVERALL_LABEL = "2-23"

CELLS_HEADER: Tuple[str, ...] = (
    "lead", "month", "experiment", "n", "rmse", "r", "mae", "bias", "delta_raw", "delta_cal",
)
LEADS_HEADER: Tuple[str, ...] = (
    "lead", "experiment", "cells", "n_mean", "rmse", "delta_raw", "raw_lo", "raw_hi",
    "delta_cal", "cal_lo", "cal_hi",
)

DEFAULT_DATA_DIR = Path("data/external")
DEFAULT_AUDIT_CSV = Path("results/nino34/source_audit.csv")


def _np() -> Any:
    return aux._import_numpy()


# ----------------------------------------------------------------------------
# Pure-stdlib month arithmetic and cutoff rules
# ----------------------------------------------------------------------------
def _check_cell(lead: int, k: int) -> None:
    if isinstance(lead, bool) or not isinstance(lead, int) or not 1 <= lead <= N_LEADS:
        raise ValueError(f"lead must be an integer in 1..{N_LEADS}, got {lead!r}")
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= 11:
        raise ValueError(f"k (month-1) must be an integer in 0..11, got {k!r}")


def n_target_months(lead: int) -> int:
    """Number of target months: 2 for L=1 (two-month mean), otherwise 3."""
    _check_cell(lead, 0)
    return 2 if lead == 1 else 3


def ocean_lag(lead: int) -> int:
    """m(L) = max(1, L-1): months from the last ocean input month to the target start."""
    _check_cell(lead, 0)
    return max(1, lead - 1)


def target_start_stamp(year: int, k: int) -> int:
    """t = 12*Y + k, identical to ``aux.stamp(Y, k + 1)``."""
    _check_cell(1, k)
    if isinstance(year, bool) or not isinstance(year, int):
        raise ValueError(f"year must be an integer, got {year!r}")
    return 12 * year + k


def last_ocean_stamp(lead: int, year: int, k: int) -> int:
    """o = t - m(L)."""
    _check_cell(lead, k)
    return target_start_stamp(year, k) - ocean_lag(lead)


def window_stamps(lead: int, year: int, k: int) -> Tuple[int, int, int]:
    """The three atmospheric months (o-3, o-2, o-1); month o itself is never used."""
    o = last_ocean_stamp(lead, year, k)
    return (o - 3, o - 2, o - 1)


def label_released(lead: int, year: int, k: int, ocean_stamp: int) -> bool:
    """True if the sample (year, k) has its label (+1 month delay) out by ``ocean_stamp``."""
    _check_cell(lead, k)
    last_target_month = 12 * year + k + (n_target_months(lead) - 1)
    return last_target_month + RELEASE_DELAY_MONTHS <= ocean_stamp


def train_cutoff_year(lead: int, year: int, k: int = 0) -> int:
    """Largest training year y <= year-2 whose label is released before o_year."""
    _check_cell(lead, k)
    o = last_ocean_stamp(lead, year, k)
    y = year - 2
    while not label_released(lead, y, k, o):
        y -= 1
    return y


def window_has_missing(lead: int, year: int, k: int, missing_stamps: Any) -> bool:
    """True if any of the three window months lies in ``missing_stamps``."""
    return any(st in missing_stamps for st in window_stamps(lead, year, k))


def month_label(st: int) -> str:
    return f"{st // 12:04d}-{st % 12 + 1:02d}"


def count_missing_months(
    monthly: Mapping[int, Optional[float]],
    first: int = AUDIT_FIRST,
    last: int = AUDIT_LAST,
) -> int:
    """Months in [first, last] that are outside the calendar or None (check_nino_sources rule)."""
    return sum(1 for st in range(first, last + 1) if monthly.get(st) is None)


def missing_month_labels(
    monthly: Mapping[int, Optional[float]],
    first: int = NEED_FIRST,
    last: int = NEED_LAST,
) -> List[str]:
    return [month_label(st) for st in range(first, last + 1) if monthly.get(st) is None]


def read_audit_missing_counts(audit_csv: Path) -> Optional[Dict[str, int]]:
    """{source: missing_months_1983_2017} or None if the column is absent."""
    with Path(audit_csv).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or AUDIT_COLUMN not in reader.fieldnames:
            return None
        out: Dict[str, int] = {}
        for row in reader:
            name = (row.get("source") or "").strip()
            if name:
                out[name] = int(str(row[AUDIT_COLUMN]).strip())
    return out


def check_audit_missing(
    monthly: Mapping[str, Mapping[int, Optional[float]]],
    audit_csv: Path,
) -> Tuple[Dict[str, int], bool]:
    """Count missing months per source in 1983-01..2017-12 and cross-check the audit table.

    Returns (counts, crosschecked).  crosschecked is False only when the audit table
    has no ``missing_months_1983_2017`` column (the caller must record and warn);
    a count mismatch raises ValueError.
    """
    counts = {
        src: count_missing_months(monthly[key]) for src, key in SOURCE_KEYS.items()
    }
    expected = read_audit_missing_counts(audit_csv)
    if expected is None:
        return counts, False
    for src, got in counts.items():
        if src not in expected:
            raise ValueError(f"{AUDIT_COLUMN} has no entry for {src}")
        if got != expected[src]:
            raise ValueError(
                f"Missing-month count of {src} is {got} but the audit table "
                f"says {expected[src]}"
            )
    return counts, True


# ----------------------------------------------------------------------------
# Source readers
# ----------------------------------------------------------------------------
def _read_hadslp_rows(src: Any, y: int, m: int) -> List[List[int]]:
    rows: List[List[int]] = []
    for r_idx in range(37):
        row_line = next(src, None)
        if row_line is None:
            raise ValueError(f"Truncated HadSLP2r grid at {y:04d}-{m:02d} (row {r_idx})")
        tokens = row_line.split()
        if len(tokens) != 72:
            raise ValueError(
                f"Expected 72 columns in HadSLP2r grid at {y:04d}-{m:02d}, got {len(tokens)}"
            )
        try:
            rows.append([int(tok) for tok in tokens])
        except ValueError as exc:
            raise ValueError(f"Non-integer HadSLP2r value at {y:04d}-{m:02d}") from exc
    return rows


def load_hadslp2r_monthly(
    path: Path,
    first_stamp: int = LOAD_FIRST,
    last_stamp: int = LOAD_LAST,
) -> Dict[int, Optional[float]]:
    """Monthly east-minus-west equatorial SLP gradient (hPa) for stamps in the range.

    The whole calendar is parsed and checked for contiguity; the grid statistic is
    computed only for stamps in [first_stamp, last_stamp].  A month whose grid is
    non-finite or outside (800, 1150) hPa is None.  Months outside the file
    calendar are absent from the result.
    """
    np = _np()
    lat, lon = aux.hadslp2r_expected_coords()
    w_east, w_west = aux.compute_hadslp2r_weights(lat, lon)
    path = Path(path)
    stamps: List[int] = []
    monthly: Dict[int, Optional[float]] = {}
    with gzip.open(str(path), "rt", encoding="ascii") as src:
        for header_line in src:
            parts = header_line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Malformed HadSLP2r month header in {path.name}: {header_line!r}"
                )
            try:
                y, m = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"Non-integer HadSLP2r month header in {path.name}: {header_line!r}"
                ) from exc
            st = aux.stamp(y, m)
            stamps.append(st)
            rows = _read_hadslp_rows(src, y, m)
            if not first_stamp <= st <= last_stamp:
                continue
            grid = np.asarray(rows, dtype=np.float64) / 100.0
            if np.all(np.isfinite(grid)) and np.all((grid > 800.0) & (grid < 1150.0)):
                monthly[st] = float(np.sum(grid * w_east) - np.sum(grid * w_west))
            else:
                monthly[st] = None
    aux.validate_contiguous_calendar(stamps, path.name)
    return monthly


def load_noaa_olr_monthly(
    path: Path,
    first_stamp: int = LOAD_FIRST,
    last_stamp: int = LOAD_LAST,
) -> Dict[str, Dict[int, Optional[float]]]:
    """Monthly area-weighted OLR box means {olr_w_mam, olr_c_mam, olr_e_mam: {stamp: value}}.

    Same structural checks as ``aux.load_noaa_olr_mam``.  A month whose grid is
    masked, non-finite or outside [0, 500] W/m^2 is None for all three boxes.
    """
    np = _np()
    nc = aux._import_netcdf4()
    path = Path(path)
    with nc.Dataset(str(path), "r") as ds:
        for var_name in ("time", "lat", "lon", "olr"):
            if var_name not in ds.variables:
                raise ValueError(f"Missing variable {var_name!r} in {path.name}")
        time_var = ds.variables["time"]
        data_var = ds.variables["olr"]
        raw_lat = ds.variables["lat"][:]
        raw_lon = ds.variables["lon"][:]
        if np.ma.isMaskedArray(raw_lat) and np.ma.is_masked(raw_lat):
            raise ValueError(f"Masked latitude values in {path.name}")
        if np.ma.isMaskedArray(raw_lon) and np.ma.is_masked(raw_lon):
            raise ValueError(f"Masked longitude values in {path.name}")
        lat_vals = np.asarray(np.ma.getdata(raw_lat), dtype=np.float64)
        lon_vals = np.asarray(np.ma.getdata(raw_lon), dtype=np.float64)

        units = getattr(data_var, "units", None)
        if units != "W/m^2":
            raise ValueError(f"Unexpected OLR units in {path.name}: {units!r}")
        if tuple(getattr(data_var, "dimensions", ())) != ("time", "lat", "lon"):
            raise ValueError(
                f"Unexpected OLR dimensions in {path.name}: "
                f"{getattr(data_var, 'dimensions', None)!r}"
            )
        if data_var.shape != (len(time_var), 73, 144):
            raise ValueError(
                f"Unexpected OLR shape in {path.name}: {data_var.shape}, "
                f"expected ({len(time_var)}, 73, 144)"
            )
        box_weights = aux.compute_olr_box_weights(lat_vals, lon_vals)

        time_units = getattr(time_var, "units", None)
        if not time_units:
            raise ValueError(f"Missing time units in {path.name}")
        calendar = getattr(time_var, "calendar", "standard")
        raw_time = time_var[:]
        if np.ma.isMaskedArray(raw_time) and np.ma.is_masked(raw_time):
            raise ValueError(f"Masked time values in {path.name}")
        time_arr = np.asarray(np.ma.getdata(raw_time), dtype=np.float64)
        if not np.all(np.isfinite(time_arr)):
            raise ValueError(f"Non-finite time values in {path.name}")
        dates = np.atleast_1d(nc.num2date(time_arr, units=time_units, calendar=calendar))
        stamps = [aux.stamp(int(dt.year), int(dt.month)) for dt in dates]
        aux.validate_contiguous_calendar(stamps, path.name)
        stamp_to_idx = {st: idx for idx, st in enumerate(stamps)}

        monthly_boxes: Dict[str, Dict[int, Optional[float]]] = {
            name: {} for name, _ in aux.OLR_BOXES
        }
        for st in range(first_stamp, last_stamp + 1):
            if st not in stamp_to_idx:
                continue
            raw_slice = data_var[stamp_to_idx[st]]
            grid = None
            if not (np.ma.isMaskedArray(raw_slice) and np.ma.is_masked(raw_slice)):
                grid = np.asarray(np.ma.getdata(raw_slice), dtype=np.float64)
                if grid.shape != (73, 144):
                    raise ValueError(
                        f"Unexpected OLR slice shape at {month_label(st)}: {grid.shape}"
                    )
                if not (np.all(np.isfinite(grid)) and np.all((grid >= 0.0) & (grid <= 500.0))):
                    grid = None
            for name, w_norm in box_weights.items():
                monthly_boxes[name][st] = None if grid is None else float(np.sum(grid * w_norm))
    return monthly_boxes


def load_sources(
    data_dir: Path,
    audit_csv: Path,
    first_stamp: int = LOAD_FIRST,
    last_stamp: int = LOAD_LAST,
) -> Tuple[Dict[str, Dict[int, Optional[float]]], Dict[str, str]]:
    """SHA256-verify the four sources, then return ({predictor: {stamp: value|None}}, sha256)."""
    data_dir = Path(data_dir)
    sha = aux.verify_external_sha256(data_dir, Path(audit_csv))
    soi = aux.parse_standard_index_file(data_dir / "soi.long.data")
    olr_idx = aux.parse_standard_index_file(data_dir / "olr.data")
    slp = load_hadslp2r_monthly(data_dir / "hadslp2r.asc.gz", first_stamp, last_stamp)
    boxes = load_noaa_olr_monthly(data_dir / "noaa-olr.mon.mean.nc", first_stamp, last_stamp)
    monthly: Dict[str, Dict[int, Optional[float]]] = {
        "soi_mam": dict(soi),
        "slp_grad_mam": dict(slp),
        "olr_w_mam": dict(boxes["olr_w_mam"]),
        "olr_c_mam": dict(boxes["olr_c_mam"]),
        "olr_e_mam": dict(boxes["olr_e_mam"]),
        "olr_idx_mam": dict(olr_idx),
    }
    return monthly, sha


# ----------------------------------------------------------------------------
# Grid input and window features
# ----------------------------------------------------------------------------
def load_grid(path: Path) -> Tuple[Any, Any]:
    """Load and validate (truth, post), each float64 [23, 12, 34]; other keys are ignored."""
    np = _np()
    with np.load(str(path), allow_pickle=False) as data:
        for key in ("truth", "post"):
            if key not in data.files:
                raise ValueError(f"grid file lacks key {key!r}")
        arrays = {key: data[key] for key in ("truth", "post")}
    for key, arr in arrays.items():
        if arr.dtype != np.float64:
            raise ValueError(f"{key} must be float64, got {arr.dtype}")
        if arr.shape != GRID_SHAPE:
            raise ValueError(f"{key} must have shape {GRID_SHAPE}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{key} contains non-finite values")
    if not float(np.ptp(arrays["truth"])) > 0.0:
        raise ValueError("truth is constant")
    return arrays["truth"], arrays["post"]


def monthly_to_array(
    monthly: Mapping[int, Optional[float]],
    first: int = NEED_FIRST,
    last: int = NEED_LAST,
) -> Any:
    """NaN-filled float64 array over stamps first..last; absent months are a structural error."""
    np = _np()
    out = np.full(last - first + 1, np.nan, dtype=np.float64)
    for i, st in enumerate(range(first, last + 1)):
        if st not in monthly:
            raise ValueError(f"Required month {month_label(st)} is outside the source calendar")
        val = monthly[st]
        if val is not None and math.isfinite(val):
            out[i] = float(val)
    return out


def last_ocean_stamp_array() -> Any:
    """int64 [23, 12, 34] array of o = 12*Y + k - max(1, L-1)."""
    np = _np()
    lead = np.arange(1, N_LEADS + 1, dtype=np.int64)
    lag = np.maximum(1, lead - 1)
    k = np.arange(N_MONTHS, dtype=np.int64)
    year = np.arange(FIRST_YEAR, LAST_YEAR + 1, dtype=np.int64)
    return 12 * year[None, None, :] + k[None, :, None] - lag[:, None, None]


def build_windows(series: Mapping[str, Any], first: int = NEED_FIRST) -> Any:
    """Predictors F[6, 23, 12, 34] = (A[o-3] + A[o-2] + A[o-1]) / 3, NaN if any month is NaN.

    ``series[key]`` is a 1-D array indexed by stamp - first (NaN = missing month).
    """
    np = _np()
    idx = last_ocean_stamp_array() - first
    out = np.empty((len(ATM_KEYS),) + GRID_SHAPE, dtype=np.float64)
    for j, key in enumerate(ATM_KEYS):
        arr = np.asarray(series[key], dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"series {key!r} must be 1-D")
        if int(idx.min()) - 3 < 0 or int(idx.max()) - 1 >= arr.size:
            raise ValueError(f"series {key!r} does not cover the required window range")
        out[j] = (arr[idx - 3] + arr[idx - 2] + arr[idx - 1]) / 3.0
    return out


# ----------------------------------------------------------------------------
# Per-cell modelling
# ----------------------------------------------------------------------------
def predict_cell(
    lead: int,
    k: int,
    truth_c: Any,
    post_c: Any,
    feats_c: Any,
    alpha: float = aux.DEFAULT_RIDGE_ALPHA,
) -> Tuple[Any, Any, Any]:
    """All nine experiments for one (lead, k) cell and the 18 test years.

    truth_c, post_c: [34]; feats_c: [6, 34] (rows in ATM_KEYS order, NaN = missing).
    Returns (pred [9, 18] with NaN for unavailable test years, n_train [18] int64
    (0 if unavailable), avail [18] bool).
    """
    np = _np()
    _check_cell(lead, k)
    truth_c = np.asarray(truth_c, dtype=np.float64)
    post_c = np.asarray(post_c, dtype=np.float64)
    feats_c = np.asarray(feats_c, dtype=np.float64)
    if truth_c.shape != (N_YEARS,) or post_c.shape != (N_YEARS,):
        raise ValueError(f"truth_c and post_c must have shape ({N_YEARS},)")
    if feats_c.shape != (len(ATM_KEYS), N_YEARS):
        raise ValueError(f"feats_c must have shape ({len(ATM_KEYS)}, {N_YEARS})")
    ok = np.isfinite(truth_c) & np.isfinite(post_c) & np.all(np.isfinite(feats_c), axis=0)

    pool: Dict[str, Any] = {"ocean": post_c}
    for j, key in enumerate(ATM_KEYS):
        pool[key] = feats_c[j]
    mats: Dict[str, Any] = {}
    for name, names, mode in EXPERIMENTS:
        if mode == "raw":
            continue
        if mode not in ("ridge", NEGCTRL_MODE):
            raise ValueError(f"Unknown experiment mode: {mode!r}")
        if mode == NEGCTRL_MODE and len(names) < 2:
            raise ValueError("Negative control requires at least one auxiliary column")
        mats[name] = np.column_stack([pool[f] for f in names])

    pred = np.full((N_EXP, N_EVAL), np.nan, dtype=np.float64)
    n_train = np.zeros(N_EVAL, dtype=np.int64)
    for ei, year in enumerate(EVAL_YEARS):
        yi = year - FIRST_YEAR
        if not ok[yi]:
            continue
        cutoff = train_cutoff_year(lead, year, k)
        train = np.asarray(
            [y - FIRST_YEAR for y in range(FIRST_YEAR, cutoff + 1) if ok[y - FIRST_YEAR]],
            dtype=np.int64,
        )
        if train.size < 2:
            raise ValueError(
                f"Fewer than 2 training samples for lead {lead}, month {k + 1}, "
                f"test year {year} (cutoff {cutoff}, available {int(train.size)})"
            )
        n_train[ei] = int(train.size)
        y_train = truth_c[train]
        for xi, (name, _, mode) in enumerate(EXPERIMENTS):
            if mode == "raw":
                pred[xi, ei] = post_c[yi]
                continue
            x_train = mats[name][train].copy()
            if mode == NEGCTRL_MODE:
                # Training fold only: shift all auxiliary columns by one position of the
                # (common-sample, ascending-year) sequence; ocean column, y_train and the
                # test row stay aligned.
                x_train[:, 1:] = np.roll(x_train[:, 1:], shift=1, axis=0)
            pred[xi, ei] = aux.fit_predict_ridge(
                x_train, y_train, mats[name][yi], alpha=alpha
            )[0]
    return pred, n_train, ok[EVAL_OFFSET:].copy()


def run_grid_experiments(
    truth: Any,
    post: Any,
    feats: Any,
    alpha: float = aux.DEFAULT_RIDGE_ALPHA,
) -> Tuple[Any, Any, Any]:
    """Loop predict_cell over all cells -> pred [23,12,9,18], avail [23,12,18], n_train [23,12,18]."""
    np = _np()
    pred = np.full((N_LEADS, N_MONTHS, N_EXP, N_EVAL), np.nan, dtype=np.float64)
    avail = np.zeros((N_LEADS, N_MONTHS, N_EVAL), dtype=bool)
    n_train = np.zeros((N_LEADS, N_MONTHS, N_EVAL), dtype=np.int64)
    for li in range(N_LEADS):
        for k in range(N_MONTHS):
            p, n, a = predict_cell(li + 1, k, truth[li, k], post[li, k], feats[:, li, k, :], alpha)
            pred[li, k] = p
            n_train[li, k] = n
            avail[li, k] = a
    return pred, avail, n_train


def cell_metrics(truth_e: Any, pred_e: Any, avail_e: Any) -> Dict[str, float]:
    """n, rmse, r, mae, bias (ddof=0) on the available test years of one cell/experiment."""
    np = _np()
    mask = np.asarray(avail_e, dtype=bool)
    n = int(mask.sum())
    if n < 2:
        raise ValueError(f"Fewer than 2 available test years ({n}) in a cell")
    t = np.asarray(truth_e, dtype=np.float64)[mask]
    p = np.asarray(pred_e, dtype=np.float64)[mask]
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite prediction on an available test year")
    err = p - t
    return {
        "n": n,
        "rmse": aux._rmse(t, p),
        "r": aux._pearson_r(t, p),
        "mae": float(np.mean(np.abs(err), dtype=np.float64)),
        "bias": float(np.mean(err, dtype=np.float64)),
    }


def compute_cell_table(truth_eval: Any, pred: Any, avail: Any) -> Dict[str, Any]:
    """Metrics for all cells: n [23,12]; rmse, r, mae, bias [23,12,9]."""
    np = _np()
    n_arr = np.zeros((N_LEADS, N_MONTHS), dtype=np.int64)
    tab = {key: np.zeros((N_LEADS, N_MONTHS, N_EXP)) for key in ("rmse", "r", "mae", "bias")}
    for li in range(N_LEADS):
        for k in range(N_MONTHS):
            for e in range(N_EXP):
                m = cell_metrics(truth_eval[li, k], pred[li, k, e], avail[li, k])
                n_arr[li, k] = m["n"]
                for key in tab:
                    tab[key][li, k, e] = m[key]
    out: Dict[str, Any] = dict(tab)
    out["n"] = n_arr
    return out


# ----------------------------------------------------------------------------
# Season-synchronized circular block bootstrap over the 18 test years
# ----------------------------------------------------------------------------
def block_bootstrap_indices(
    n_boot: int,
    seed: int,
    n: int = N_EVAL,
    block_len: int = BLOCK_LEN,
) -> Any:
    """[n_boot, n] positions: circular blocks of block_len, starts uniform on 0..n-1."""
    np = _np()
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError(f"seed must be an integer in 0..2**32-1, got {seed!r}")
    if not 1 <= block_len <= n:
        raise ValueError(f"block_len must be in 1..{n}, got {block_len}")
    rng = np.random.RandomState([seed, block_len])
    n_blocks = (n + block_len - 1) // block_len
    starts = rng.randint(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len, dtype=np.int64)[None, None, :]) % n
    return idx.reshape(n_boot, n_blocks * block_len)[:, :n].astype(np.int64)


def counts_from_indices(idx: Any, n: int = N_EVAL) -> Any:
    """float64 [n_boot, n] draw counts C[d, j] = number of times position j was drawn."""
    np = _np()
    idx = np.asarray(idx, dtype=np.int64)
    if idx.ndim != 2 or idx.size == 0 or int(idx.min()) < 0 or int(idx.max()) >= n:
        raise ValueError("indices must be a non-empty 2-D array with values in 0..n-1")
    n_boot = idx.shape[0]
    flat = (np.arange(n_boot, dtype=np.int64)[:, None] * n + idx).ravel()
    return np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(np.float64)


def squared_errors(pred: Any, truth_eval: Any, avail: Any) -> Any:
    """err^2 [23,12,9,18] with 0 at unavailable test years."""
    np = _np()
    mask = np.asarray(avail, dtype=bool)[:, :, None, :]
    if np.any(mask & ~np.isfinite(pred)):
        raise ValueError("Non-finite prediction on an available test year")
    err = pred - np.asarray(truth_eval, dtype=np.float64)[:, :, None, :]
    return np.where(mask, err * err, 0.0)


def _delta_ci(rm: Any) -> Any:
    """rm [n_boot, 9] mean RMSE per draw -> [9, 2 (raw, cal), 2 (lo, hi)] CIs of the differences."""
    np = _np()
    out = np.empty((N_EXP, 2, 2), dtype=np.float64)
    for r, ref in enumerate((RAW_IDX, CAL_IDX)):
        diff = rm - rm[:, ref:ref + 1]
        lo, hi = np.percentile(diff, list(CI_PERCENTILES), axis=0)
        out[:, r, 0] = lo
        out[:, r, 1] = hi
        out[ref, r, :] = 0.0
    return out


def bootstrap_group_cis(
    sq_err: Any,
    avail: Any,
    counts: Any,
    chunk: int = BOOT_CHUNK,
) -> Any:
    """95% CIs of the equal-weight RMSE differences vs B0_raw / B0_cal.

    sq_err [23,12,9,18] (0 where unavailable), avail [23,12,18] bool, counts
    [n_boot, 18].  Returns ci [24, 9, 2, 2]: group 0..22 = lead 1..23 (12 cells),
    group 23 = leads 2..23 (264 cells); then experiment, reference (raw, cal),
    (lo, hi).  Self-references are exactly 0.
    """
    np = _np()
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != N_EVAL:
        raise ValueError(f"counts must have shape (n_boot, {N_EVAL})")
    if chunk < 1:
        raise ValueError("chunk must be >= 1")
    n_boot = counts.shape[0]
    mask = np.asarray(avail, dtype=np.float64)
    ci = np.empty((N_LEADS + 1, N_EXP, 2, 2), dtype=np.float64)
    total = np.zeros((n_boot, N_EXP), dtype=np.float64)
    for li in range(N_LEADS):
        a = np.moveaxis(sq_err[li], -1, 0).reshape(N_EVAL, N_MONTHS * N_EXP)
        m = mask[li].T  # [18, 12]
        lead_rm = np.empty((n_boot, N_EXP), dtype=np.float64)
        for s in range(0, n_boot, chunk):
            c = counts[s:s + chunk]
            den = c @ m  # [c, 12]
            if np.any(den <= 0.0):
                raise ValueError(
                    f"Bootstrap draw without any available test year (lead {li + 1})"
                )
            num = (c @ a).reshape(-1, N_MONTHS, N_EXP)
            lead_rm[s:s + chunk] = np.sqrt(num / den[:, :, None]).mean(axis=1)
        if li >= 1:
            total += lead_rm
        ci[li] = _delta_ci(lead_rm)
    ci[N_LEADS] = _delta_ci(total / float(N_LEADS - 1))
    return ci


# ----------------------------------------------------------------------------
# Serialization
# ----------------------------------------------------------------------------
def _f(value: Any) -> str:
    text = aux._fmt_float(float(value))
    return "0.00000000" if text == "-0.00000000" else text


def cells_rows(tab: Mapping[str, Any]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    rmse = tab["rmse"]
    for li in range(N_LEADS):
        for k in range(N_MONTHS):
            for e, name in enumerate(EXP_NAMES):
                d_raw = 0.0 if e == RAW_IDX else rmse[li, k, e] - rmse[li, k, RAW_IDX]
                d_cal = 0.0 if e == CAL_IDX else rmse[li, k, e] - rmse[li, k, CAL_IDX]
                rows.append(
                    [
                        li + 1,
                        k + 1,
                        name,
                        int(tab["n"][li, k]),
                        _f(rmse[li, k, e]),
                        _f(tab["r"][li, k, e]),
                        _f(tab["mae"][li, k, e]),
                        _f(tab["bias"][li, k, e]),
                        _f(d_raw),
                        _f(d_cal),
                    ]
                )
    return rows


def lead_groups() -> List[Tuple[str, slice]]:
    groups = [(str(lead), slice(lead - 1, lead)) for lead in LEADS]
    groups.append((OVERALL_LABEL, slice(1, N_LEADS)))
    return groups


def leads_rows(tab: Mapping[str, Any], ci: Any) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for gi, (label, sl) in enumerate(lead_groups()):
        block = tab["rmse"][sl]  # [leads, 12, 9]
        rm = block.reshape(-1, N_EXP).mean(axis=0)
        n_cells = int(block.shape[0] * block.shape[1])
        n_mean = float(tab["n"][sl].mean())
        for e, name in enumerate(EXP_NAMES):
            d_raw = 0.0 if e == RAW_IDX else rm[e] - rm[RAW_IDX]
            d_cal = 0.0 if e == CAL_IDX else rm[e] - rm[CAL_IDX]
            rows.append(
                [
                    label,
                    name,
                    n_cells,
                    _f(n_mean),
                    _f(rm[e]),
                    _f(d_raw),
                    _f(ci[gi, e, 0, 0]),
                    _f(ci[gi, e, 0, 1]),
                    _f(d_cal),
                    _f(ci[gi, e, 1, 0]),
                    _f(ci[gi, e, 1, 1]),
                ]
            )
    return rows


def serialize_yearly_arrays(truth_eval: Any, pred: Any, avail: Any, n_train: Any) -> bytes:
    """npz bytes (written later through a file object, so no suffix is appended)."""
    np = _np()
    buf = io.BytesIO()
    np.savez(
        buf,
        truth=np.asarray(truth_eval, dtype=np.float64),
        pred=np.asarray(pred, dtype=np.float64),
        avail=np.asarray(avail, dtype=bool),
        n_train=np.asarray(n_train, dtype=np.int64),
        eval_years=np.asarray(EVAL_YEARS, dtype=np.int64),
        experiments=np.asarray(EXP_NAMES),
    )
    return buf.getvalue()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def build_run_meta(
    alpha: float,
    n_boot: int,
    seed: int,
    chunk: int,
    grid_sha256: str,
    input_sha256: Mapping[str, str],
    audit_csv_sha256: str,
    monthly: Mapping[str, Mapping[int, Optional[float]]],
    audit_counts: Mapping[str, int],
    audit_crosscheck: bool,
    avail: Any,
    n_cell: Any,
) -> Dict[str, Any]:
    """Non-sensitive metadata only (no paths, user names or environment)."""
    np = _np()
    code = dict(aux.compute_code_sha256())
    code["grid_aux.py"] = aux.sha256_file(Path(__file__).resolve())
    return {
        "schema_version": SCHEMA_VERSION,
        "ridge_alpha": float(alpha),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "bootstrap": {
            "method": "season_synchronized_circular_block_over_test_years",
            "block_len": BLOCK_LEN,
            "n_blocks": (N_EVAL + BLOCK_LEN - 1) // BLOCK_LEN,
            "positions": N_EVAL,
            "generator": "numpy.random.RandomState([seed, block_len]); randint(0, 18)",
            "chunk_draws": int(chunk),
            "ci_percentiles": list(CI_PERCENTILES),
            "missing_years": "kept masked in the original calendar (never dropped or filled)",
        },
        "eval_years": list(EVAL_YEARS),
        "lead_range": [LEADS[0], LEADS[-1]],
        "window_rule": (
            "t = 12*Y + k (k = start month - 1); n_t = 2 if L == 1 else 3; "
            "m = max(1, L-1); last ocean input month o = t - m; atmospheric inputs = "
            "arithmetic mean of months o-3, o-2, o-1 (o excluded); any missing month "
            "makes the window missing; no filling"
        ),
        "train_cutoff_rule": (
            "same (L, k) cell; years 1984 <= y <= Y-2 and 12*y + k + (n_t - 1) + 1 <= o_Y "
            "(one-month release delay), i.e. Y - max(2, ceil((n_t + m)/12)); "
            "common sample of all nine experiments"
        ),
        "negctrl_rule": (
            "auxiliary columns rolled by one position inside the training fold only; "
            "with gaps the common-sample sequence shifts by one"
        ),
        "experiments": {
            name: {"features": list(feats), "mode": mode} for name, feats, mode in EXPERIMENTS
        },
        "input_sha256": dict(input_sha256),
        "audit_csv_sha256": audit_csv_sha256,
        "grid_sha256": grid_sha256,
        "required_range": [month_label(NEED_FIRST), month_label(NEED_LAST)],
        "missing_months": {
            src: missing_month_labels(monthly[key]) for src, key in SOURCE_KEYS.items()
        },
        "missing_months_1983_2017": {src: int(v) for src, v in audit_counts.items()},
        "audit_missing_crosscheck": bool(audit_crosscheck),
        "dropped_cell_years": int(avail.size - int(np.sum(avail))),
        "total_cell_years": int(avail.size),
        "n_min": int(np.min(n_cell)),
        "n_max": int(np.max(n_cell)),
        "code_sha256": code,
        "versions": {"python": platform.python_version(), "numpy": str(np.__version__)},
        "outputs": ["cells.csv", "leads.csv", "yearly_arrays.npz", "run_meta.json"],
    }


# ----------------------------------------------------------------------------
# Pipeline and CLI
# ----------------------------------------------------------------------------
def run(
    grid_path: Path,
    out_dir: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    audit_csv: Path = DEFAULT_AUDIT_CSV,
    alpha: float = aux.DEFAULT_RIDGE_ALPHA,
    n_boot: int = aux.DEFAULT_BOOTSTRAP_N,
    seed: int = aux.DEFAULT_BOOTSTRAP_SEED,
    chunk: int = BOOT_CHUNK,
) -> Dict[str, Any]:
    np = _np()
    grid_path, out_dir = Path(grid_path), Path(out_dir)
    data_dir, audit_csv = Path(data_dir), Path(audit_csv)
    aux.check_output_dir(out_dir)
    boot_idx = block_bootstrap_indices(n_boot, seed)  # validates n_boot / seed early

    truth, post = load_grid(grid_path)
    monthly, input_sha = load_sources(data_dir, audit_csv)
    audit_counts, audit_crosscheck = check_audit_missing(monthly, audit_csv)
    if not audit_crosscheck:
        print(
            f"WARNING: audit table lacks column {AUDIT_COLUMN}; "
            "missing-month cross-check skipped",
            file=sys.stderr,
        )
    series = {key: monthly_to_array(monthly[key], NEED_FIRST, NEED_LAST) for key in ATM_KEYS}
    feats = build_windows(series, NEED_FIRST)

    pred, avail, n_train = run_grid_experiments(truth, post, feats, alpha)
    truth_eval = truth[:, :, EVAL_OFFSET:]
    tab = compute_cell_table(truth_eval, pred, avail)
    sq = squared_errors(pred, truth_eval, avail)
    counts = counts_from_indices(boot_idx)
    ci = bootstrap_group_cis(sq, avail, counts, chunk)

    cells_text = aux.format_csv_text(CELLS_HEADER, cells_rows(tab))
    leads_text = aux.format_csv_text(LEADS_HEADER, leads_rows(tab, ci))
    npz_bytes = serialize_yearly_arrays(truth_eval, pred, avail, n_train)
    meta = build_run_meta(
        alpha, n_boot, seed, chunk, aux.sha256_file(grid_path), input_sha,
        aux.sha256_file(audit_csv), monthly, audit_counts, audit_crosscheck, avail, tab["n"],
    )
    json.dumps(meta, allow_nan=False)  # fail before touching the disk

    aux.check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    aux.atomic_write_text(out_dir / "cells.csv", cells_text)
    aux.atomic_write_text(out_dir / "leads.csv", leads_text)
    _atomic_write_bytes(out_dir / "yearly_arrays.npz", npz_bytes)
    aux.atomic_write_json(out_dir / "run_meta.json", meta)
    return {
        "n_cells_rows": N_LEADS * N_MONTHS * N_EXP,
        "n_leads_rows": (N_LEADS + 1) * N_EXP,
        "run_meta": meta,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Lead x season atmospheric auxiliary increment on the frozen FNO+Transformer "
            "Nino3.4 grid (nine experiments, 2000-2017)."
        )
    )
    parser.add_argument("--grid", type=Path, required=True, help="grid.npz with truth and post.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty directory.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--audit-csv", type=Path, default=DEFAULT_AUDIT_CSV)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run(args.grid, args.out, args.data_dir, args.audit_csv)
    print("GRID_AUX_OK cells=%d leads=%d" % (res["n_cells_rows"], res["n_leads_rows"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
