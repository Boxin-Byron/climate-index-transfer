"""M4 Niño3.4 atmospheric auxiliary increment experiment (DJF, 2000-2017).

Design invariants:
- Python 3.9 compatible; top-level imports use only the standard library so
  pure-stdlib contract tests and CLI parsing run without third-party packages.
- External dependencies are strictly limited to numpy and netCDF4 (deferred
  until numerical/NetCDF operations execute).
- Two frozen ocean backbones (midterm_cnn: 12-member JSON SODA mean;
  factorial_ens: 18-member CSV post mean) are strictly checked on 1984..2017
  and verified against identical truth labels (atol=1e-6).
- All four external atmospheric files in data/external/ are verified by SHA256
  against results/nino34/source_audit.csv before feature extraction.
- Atmospheric predictors use only March-May (MAM) of target winter start year Y;
  missing/sentinel/non-finite/out-of-range required MAM months abort immediately.
- Expanding-window ridge regression evaluates Y in 2000..2017 fitting strictly
  on 1984..Y-2 (never Y-1, Y, or future years), standardizing inputs by train
  fold mean and population std (ddof=0), leaving targets unstandardized, with
  unpenalized intercept and objective (1/n) MSE + 0.1 * ||beta||_2^2.
- Non-empty --out directories are refused with FileExistsError; all outputs are
  written atomically only after all validation and computation succeed.
"""

import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


SCHEMA_VERSION = "nino_auxiliary_v1"

FULL_FIRST_YEAR = 1984
FULL_LAST_YEAR = 2017
FULL_YEARS: Tuple[int, ...] = tuple(range(FULL_FIRST_YEAR, FULL_LAST_YEAR + 1))
N_FULL_YEARS = len(FULL_YEARS)  # 34

EVAL_FIRST_YEAR = 2000
EVAL_LAST_YEAR = 2017
EVAL_YEARS: Tuple[int, ...] = tuple(range(EVAL_FIRST_YEAR, EVAL_LAST_YEAR + 1))
N_EVAL_YEARS = len(EVAL_YEARS)  # 18

SUBPERIOD_1: Tuple[int, int] = (2000, 2008)
SUBPERIOD_2: Tuple[int, int] = (2009, 2017)

SPATIALS: Tuple[str, ...] = ("cnn", "unet", "fno")
TEMPORALS: Tuple[str, ...] = ("lstm", "transformer")
SEEDS: Tuple[int, ...] = (42, 43, 44)
PREDICTIONS_HEADER: Tuple[str, ...] = ("year", "truth", "pre", "post", "scratch")
MIDTERM_EXPECTED_COUNT = 12
FACTORIAL_EXPECTED_COUNT = len(SPATIALS) * len(TEMPORALS) * len(SEEDS)  # 18
TRUTH_ATOL = 1e-6

REQUIRED_EXTERNAL_FILES: Tuple[str, ...] = (
    "hadslp2r.asc.gz",
    "soi.long.data",
    "noaa-olr.mon.mean.nc",
    "olr.data",
)

# (south, north, west, east) in degrees.
HADSLP2R_EAST_BOX: Tuple[float, float, float, float] = (-5.0, 5.0, 230.0, 280.0)
HADSLP2R_WEST_BOX: Tuple[float, float, float, float] = (-5.0, 5.0, 90.0, 140.0)
OLR_BOXES: Tuple[Tuple[str, Tuple[float, float, float, float]], ...] = (
    ("olr_w_mam", (-5.0, 5.0, 120.0, 160.0)),
    ("olr_c_mam", (-5.0, 5.0, 160.0, 200.0)),
    ("olr_e_mam", (-5.0, 5.0, 200.0, 240.0)),
)

DEFAULT_RIDGE_ALPHA = 0.1
DEFAULT_BOOTSTRAP_N = 10000
DEFAULT_BOOTSTRAP_SEED = 20260417
PRIMARY_BLOCK_LEN = 3
SENSITIVITY_BLOCK_LENS: Tuple[int, ...] = (2, 5)

BACKBONE_ORDER: Tuple[str, ...] = ("midterm_cnn", "factorial_ens")
BASELINE_EXPERIMENT = "B0_cal"

# (name, feature_names, mode)
# Note: B4_joint and B4_joint_negctrl intentionally exclude olr_idx_mam to
# avoid duplicating same-source OLR alongside the three OLR box features.
EXPERIMENTS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("B0_raw", (), "raw"),
    ("B0_cal", ("ocean",), "ridge"),
    ("B1_soi", ("ocean", "soi_mam"), "ridge"),
    ("B2_slp", ("ocean", "slp_grad_mam"), "ridge"),
    ("B3_olr_boxes", ("ocean", "olr_w_mam", "olr_c_mam", "olr_e_mam"), "ridge"),
    ("B3_olr_index", ("ocean", "olr_idx_mam"), "ridge"),
    (
        "B4_joint",
        ("ocean", "soi_mam", "slp_grad_mam", "olr_w_mam", "olr_c_mam", "olr_e_mam"),
        "ridge",
    ),
    (
        "B4_joint_negctrl",
        ("ocean", "soi_mam", "slp_grad_mam", "olr_w_mam", "olr_c_mam", "olr_e_mam"),
        "ridge_negctrl_roll1",
    ),
)

METRICS_HEADER: Tuple[str, ...] = (
    "backbone",
    "experiment",
    "n_test",
    "eval_start",
    "eval_end",
    "n_features",
    "rmse",
    "r",
    "mae",
    "bias",
    "std_ratio",
    "rmse_2000_2008",
    "rmse_2009_2017",
)

PAIRED_HEADER: Tuple[str, ...] = (
    "backbone",
    "experiment",
    "baseline",
    "n_test",
    "rmse_diff",
    "rmse_ci95_low",
    "rmse_ci95_high",
    "r_diff",
    "mae_diff",
    "crosses_zero",
    "rmse_b2_ci95_low",
    "rmse_b2_ci95_high",
    "rmse_b5_ci95_low",
    "rmse_b5_ci95_high",
)

YEARLY_HEADER: Tuple[str, ...] = (
    "backbone",
    "experiment",
    "year",
    "truth",
    "pred",
    "error",
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _import_numpy() -> Any:
    import numpy as np

    return np


def _import_netcdf4() -> Any:
    import netCDF4 as nc

    return nc


def _import_area_weights() -> Any:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from indices.climate_indices import area_weights

    return area_weights


def stamp(year: int, month: int) -> int:
    """Convert (year, month) to a monotonic integer month index."""
    if isinstance(year, bool) or isinstance(month, bool):
        raise ValueError(f"Invalid calendar year/month: {(year, month)!r}")
    if not (1 <= month <= 12):
        raise ValueError(f"Month out of range 1..12: {(year, month)!r}")
    return year * 12 + month - 1


def validate_contiguous_calendar(stamps: Sequence[int], source_name: str) -> None:
    """Verify monthly stamps are non-empty, strictly contiguous, and unique."""
    if not stamps:
        raise ValueError(f"Empty calendar in {source_name}")
    first = stamps[0]
    expected = list(range(first, first + len(stamps)))
    if list(stamps) != expected:
        raise ValueError(f"Non-contiguous or duplicate calendar in {source_name}")


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file."""
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_output_dir(out_dir: Path) -> None:
    """Reject existing non-empty directories or non-directory paths."""
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
    if any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {out_dir}"
        )


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to path via a sibling .tmp file."""
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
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


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write strict JSON (allow_nan=False)."""
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    atomic_write_text(path, serialized)


def format_csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Serialize header and rows to LF-terminated CSV text in memory."""
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(header))
    writer.writerows(rows)
    return buf.getvalue()


def _as_strict_finite_float(
    value: Any,
    context: str,
    allow_str: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Boolean value is not allowed in {context}")
    if not allow_str and not isinstance(value, (int, float)):
        raise ValueError(f"Non-numeric JSON value in {context}: {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value in {context}: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Non-finite value in {context}: {value!r}")
    return num


def _assert_truth_close(
    truth_a: Sequence[float],
    truth_b: Sequence[float],
    label_a: str,
    label_b: str,
    atol: float = TRUTH_ATOL,
) -> None:
    if len(truth_a) != len(truth_b):
        raise ValueError(
            f"Truth length mismatch between {label_a} ({len(truth_a)}) "
            f"and {label_b} ({len(truth_b)})"
        )
    for idx, (va, vb) in enumerate(zip(truth_a, truth_b)):
        if abs(va - vb) > atol:
            year = FULL_FIRST_YEAR + idx
            raise ValueError(
                f"Truth mismatch at year {year} between {label_a} ({va}) "
                f"and {label_b} ({vb}); diff={abs(va - vb)} > atol={atol}"
            )


def load_midterm_cnn(
    midterm_dir: Path,
) -> Tuple[List[float], List[float], List[str]]:
    """Load and validate the 12 midterm CNN DJF JSON files (1984..2017)."""
    if not midterm_dir.is_dir():
        raise ValueError(f"Midterm directory does not exist: {midterm_dir}")
    paths = sorted(p for p in midterm_dir.glob("C*H*_seed*.json") if p.is_file())
    if len(paths) != MIDTERM_EXPECTED_COUNT:
        raise ValueError(
            f"Expected exactly {MIDTERM_EXPECTED_COUNT} midterm JSON files "
            f"(C*H*_seed*.json), found {len(paths)}"
        )

    truth_ref: Optional[List[float]] = None
    ref_name = ""
    soda_members: List[List[float]] = []
    member_names: List[str] = []

    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse midterm JSON {path.name}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Midterm JSON {path.name} must be an object")

        for key in ("years", "truth", "SODA"):
            if key not in payload or not isinstance(payload[key], list):
                raise ValueError(f"Midterm JSON {path.name} missing list field {key!r}")
            if len(payload[key]) != N_FULL_YEARS:
                raise ValueError(
                    f"Midterm JSON {path.name} field {key!r} has length "
                    f"{len(payload[key])}, expected {N_FULL_YEARS}"
                )

        years_raw = payload["years"]
        parsed_years: List[int] = []
        for yr in years_raw:
            if isinstance(yr, bool) or not isinstance(yr, int):
                raise ValueError(
                    f"Midterm JSON {path.name} contains non-integer year {yr!r}"
                )
            parsed_years.append(yr)
        if tuple(parsed_years) != FULL_YEARS:
            raise ValueError(
                f"Midterm JSON {path.name} years must be strictly 1984..2017"
            )

        truth_vals = [
            _as_strict_finite_float(v, f"{path.name}:truth[{i}]", allow_str=False)
            for i, v in enumerate(payload["truth"])
        ]
        soda_vals = [
            _as_strict_finite_float(v, f"{path.name}:SODA[{i}]", allow_str=False)
            for i, v in enumerate(payload["SODA"])
        ]

        if truth_ref is None:
            truth_ref = truth_vals
            ref_name = path.name
        else:
            _assert_truth_close(truth_ref, truth_vals, ref_name, path.name)

        soda_members.append(soda_vals)
        member_names.append(path.name)

    assert truth_ref is not None
    soda_mean = [
        sum(member[i] for member in soda_members) / float(MIDTERM_EXPECTED_COUNT)
        for i in range(N_FULL_YEARS)
    ]
    return truth_ref, soda_mean, member_names


def load_factorial_ens(
    runs_root: Path,
) -> Tuple[List[float], List[float], List[str]]:
    """Load and validate all 18 factorial predictions.csv files (1984..2017)."""
    if not runs_root.is_dir():
        raise ValueError(f"Factorial runs root does not exist: {runs_root}")

    truth_ref: Optional[List[float]] = None
    ref_name = ""
    post_members: List[List[float]] = []
    member_names: List[str] = []

    for spatial in SPATIALS:
        for temporal in TEMPORALS:
            for seed in SEEDS:
                member = f"{spatial}-{temporal}-{seed}"
                csv_path = runs_root / member / "predictions.csv"
                if not csv_path.is_file():
                    raise ValueError(
                        f"Missing predictions.csv for factorial member {member}"
                    )
                with csv_path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.reader(handle)
                    header = next(reader, None)
                    if header is None or tuple(header) != PREDICTIONS_HEADER:
                        raise ValueError(
                            f"Unexpected predictions.csv header in {member}: {header!r}"
                        )
                    rows = list(reader)

                if len(rows) != N_FULL_YEARS:
                    raise ValueError(
                        f"Expected {N_FULL_YEARS} rows in {member}/predictions.csv, "
                        f"got {len(rows)}"
                    )

                truth_vals: List[float] = []
                post_vals: List[float] = []
                for idx, row in enumerate(rows):
                    if len(row) != len(PREDICTIONS_HEADER):
                        raise ValueError(
                            f"Malformed row {idx} in {member}/predictions.csv"
                        )
                    expected_year = FULL_FIRST_YEAR + idx
                    year_str = row[0].strip()
                    try:
                        year_val = int(year_str)
                    except ValueError as exc:
                        raise ValueError(
                            f"Non-integer year {row[0]!r} in {member}/predictions.csv"
                        ) from exc
                    if year_str != str(expected_year) or year_val != expected_year:
                        raise ValueError(
                            f"Expected year {expected_year} at row {idx} in "
                            f"{member}/predictions.csv, got {row[0]!r}"
                        )
                    t_val = _as_strict_finite_float(row[1], f"{member}:truth[{idx}]")
                    _as_strict_finite_float(row[2], f"{member}:pre[{idx}]")
                    p_val = _as_strict_finite_float(row[3], f"{member}:post[{idx}]")
                    _as_strict_finite_float(row[4], f"{member}:scratch[{idx}]")
                    truth_vals.append(t_val)
                    post_vals.append(p_val)

                if truth_ref is None:
                    truth_ref = truth_vals
                    ref_name = member
                else:
                    _assert_truth_close(truth_ref, truth_vals, ref_name, member)

                post_members.append(post_vals)
                member_names.append(member)

    if len(post_members) != FACTORIAL_EXPECTED_COUNT:
        raise ValueError(
            f"Expected {FACTORIAL_EXPECTED_COUNT} factorial members, "
            f"loaded {len(post_members)}"
        )
    assert truth_ref is not None
    post_mean = [
        sum(member[i] for member in post_members) / float(FACTORIAL_EXPECTED_COUNT)
        for i in range(N_FULL_YEARS)
    ]
    return truth_ref, post_mean, member_names


def load_ocean_backbones(
    midterm_dir: Path,
    runs_root: Path,
) -> Tuple[List[float], Dict[str, List[float]], Dict[str, Dict[str, Any]]]:
    """Load both frozen ocean backbones and verify identical 1984..2017 truth."""
    truth_mid, soda_mean, mid_members = load_midterm_cnn(midterm_dir)
    truth_fac, post_mean, fac_members = load_factorial_ens(runs_root)
    _assert_truth_close(
        truth_mid, truth_fac, "midterm_cnn", "factorial_ens", atol=TRUTH_ATOL
    )
    backbones = {
        "midterm_cnn": soda_mean,
        "factorial_ens": post_mean,
    }
    meta = {
        "midterm_cnn": {
            "n_members": len(mid_members),
        },
        "factorial_ens": {
            "n_members": len(fac_members),
        },
    }
    return truth_mid, backbones, meta


def load_audit_hashes(audit_csv: Path) -> Dict[str, str]:
    """Read expected SHA256 hashes for the 4 external files from source_audit.csv."""
    if not audit_csv.is_file():
        raise ValueError(f"Audit CSV file does not exist: {audit_csv}")

    expected: Dict[str, str] = {}
    with audit_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "source" not in reader.fieldnames or "sha256" not in reader.fieldnames:
            raise ValueError("source_audit.csv must contain 'source' and 'sha256' columns")
        for row in reader:
            name = (row.get("source") or "").strip()
            digest = (row.get("sha256") or "").strip().lower()
            if not name:
                continue
            if name in expected:
                raise ValueError(f"Duplicate source entry in source_audit.csv: {name}")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"Invalid SHA256 hex digest in source_audit.csv for {name}")
            expected[name] = digest

    missing = [name for name in REQUIRED_EXTERNAL_FILES if name not in expected]
    if missing:
        raise ValueError(
            f"Missing required sources in source_audit.csv: {', '.join(missing)}"
        )
    return {name: expected[name] for name in REQUIRED_EXTERNAL_FILES}


def verify_external_sha256(
    data_dir: Path,
    audit_csv: Path,
) -> Dict[str, str]:
    """Verify SHA256 digests of all 4 external files against source_audit.csv."""
    expected = load_audit_hashes(audit_csv)
    verified: Dict[str, str] = {}
    for name in REQUIRED_EXTERNAL_FILES:
        file_path = data_dir / name
        if not file_path.is_file():
            raise ValueError(f"Missing external predictor file: {name}")
        actual = sha256_file(file_path)
        if actual != expected[name]:
            raise ValueError(
                f"SHA256 mismatch for {name}: expected {expected[name]}, got {actual}"
            )
        verified[name] = actual
    return verified


def extract_mam_series(
    monthly_values: Mapping[int, Optional[float]],
    years: Sequence[int],
    source_name: str,
) -> List[float]:
    """Extract March-May (MAM) annual means; abort on any missing/invalid month."""
    out: List[float] = []
    for year in years:
        vals: List[float] = []
        for month in (3, 4, 5):
            st = stamp(year, month)
            if st not in monthly_values:
                raise ValueError(
                    f"Missing required MAM month {year:04d}-{month:02d} in {source_name}"
                )
            val = monthly_values[st]
            if val is None or not math.isfinite(val):
                raise ValueError(
                    f"Invalid or sentinel MAM month {year:04d}-{month:02d} in {source_name}"
                )
            vals.append(float(val))
        out.append(sum(vals) / 3.0)
    return out


def parse_standard_index_file(path: Path) -> Dict[int, Optional[float]]:
    """Parse PSL standard monthly index files (soi.long.data, olr.data)."""
    with path.open("r", encoding="latin1") as src:
        header_line = next(src, None)
        if header_line is None:
            raise ValueError(f"{path.name}: empty file")
        header_parts = header_line.split()
        if len(header_parts) != 2:
            raise ValueError(f"{path.name}: malformed year range header")
        try:
            first, last = int(header_parts[0]), int(header_parts[1])
        except ValueError as exc:
            raise ValueError(f"{path.name}: non-integer year range header") from exc
        if first > last:
            raise ValueError(f"{path.name}: invalid year range {first}..{last}")

        parsed: List[Tuple[int, float]] = []
        stamps: List[int] = []
        for yr in range(first, last + 1):
            row_line = next(src, None)
            if row_line is None:
                raise ValueError(f"{path.name}: unexpected EOF at year {yr}")
            fields = row_line.split()
            if len(fields) != 13:
                raise ValueError(f"{path.name}: malformed record for {yr}")
            try:
                rec_year = int(fields[0])
            except ValueError as exc:
                raise ValueError(f"{path.name}: non-integer year in row for {yr}") from exc
            if rec_year != yr:
                raise ValueError(
                    f"{path.name}: expected year {yr}, found {rec_year}"
                )
            for month, token in enumerate(fields[1:], 1):
                try:
                    val = float(token)
                except ValueError as exc:
                    raise ValueError(
                        f"{path.name}: non-numeric value at {yr:04d}-{month:02d}"
                    ) from exc
                st = stamp(yr, month)
                stamps.append(st)
                parsed.append((st, val))

        sentinel_line = next(src, None)
        if sentinel_line is None or not sentinel_line.strip():
            raise ValueError(f"{path.name}: missing trailing sentinel line")
        try:
            sentinel = float(sentinel_line.strip())
        except ValueError as exc:
            raise ValueError(f"{path.name}: invalid trailing sentinel value") from exc
        if not math.isfinite(sentinel):
            raise ValueError(f"{path.name}: non-finite trailing sentinel value")

    validate_contiguous_calendar(stamps, path.name)
    monthly: Dict[int, Optional[float]] = {}
    for st, val in parsed:
        if math.isfinite(val) and (val != sentinel) and (abs(val) < 15.0):
            monthly[st] = val
        else:
            monthly[st] = None
    return monthly


def load_standard_index_mam(path: Path, years: Sequence[int]) -> List[float]:
    """Load a PSL standard monthly index file and return annual MAM means."""
    monthly = parse_standard_index_file(path)
    return extract_mam_series(monthly, years, path.name)


def hadslp2r_expected_coords() -> Tuple[Any, Any]:
    """Return canonical HadSLP2r latitude (90..-90, 37) and longitude (-180..175, 72)."""
    np = _import_numpy()
    lat = np.arange(90.0, -90.1, -5.0, dtype=np.float64)
    lon = np.arange(-180.0, 175.1, 5.0, dtype=np.float64)
    return lat, lon


def compute_hadslp2r_weights(lat: Any, lon: Any) -> Tuple[Any, Any]:
    """Validate HadSLP2r coordinates and return normalized east/west spherical weights."""
    np = _import_numpy()
    area_weights = _import_area_weights()
    exp_lat, exp_lon = hadslp2r_expected_coords()
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    if lat_arr.shape != exp_lat.shape or not np.allclose(lat_arr, exp_lat, atol=1e-6, rtol=0.0):
        raise ValueError("Unexpected HadSLP2r latitude grid; expected 90N..90S step 5")
    if lon_arr.shape != exp_lon.shape or not np.allclose(lon_arr, exp_lon, atol=1e-6, rtol=0.0):
        raise ValueError("Unexpected HadSLP2r longitude grid; expected -180..175 step 5")

    w_east = area_weights(lat_arr, lon_arr, HADSLP2R_EAST_BOX)
    w_west = area_weights(lat_arr, lon_arr, HADSLP2R_WEST_BOX)
    return w_east / np.sum(w_east), w_west / np.sum(w_west)


def compute_hadslp2r_gradient(
    grid_hpa: Any,
    lat: Optional[Any] = None,
    lon: Optional[Any] = None,
) -> float:
    """Compute east-minus-west equatorial SLP difference (hPa) on a single 37x72 grid."""
    np = _import_numpy()
    if lat is None or lon is None:
        lat, lon = hadslp2r_expected_coords()
    w_east_norm, w_west_norm = compute_hadslp2r_weights(lat, lon)
    arr = np.asarray(grid_hpa, dtype=np.float64)
    if arr.shape != (37, 72):
        raise ValueError(f"Expected HadSLP2r grid shape (37, 72), got {arr.shape}")
    if not (np.all(np.isfinite(arr)) and np.all((arr > 800.0) & (arr < 1150.0))):
        raise ValueError("HadSLP2r grid contains non-finite or out-of-range (800, 1150) hPa values")
    return float(np.sum(arr * w_east_norm) - np.sum(arr * w_west_norm))


def load_hadslp2r_mam(path: Path, years: Sequence[int]) -> List[float]:
    """Parse hadslp2r.asc.gz, validate calendar & range, and return MAM SLP gradient (hPa)."""
    np = _import_numpy()
    lat, lon = hadslp2r_expected_coords()
    w_east_norm, w_west_norm = compute_hadslp2r_weights(lat, lon)

    stamps: List[int] = []
    monthly: Dict[int, Optional[float]] = {}

    with gzip.open(path, "rt", encoding="ascii") as src:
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
            st = stamp(y, m)
            stamps.append(st)

            rows: List[List[int]] = []
            for r_idx in range(37):
                row_line = next(src, None)
                if row_line is None:
                    raise ValueError(
                        f"Truncated HadSLP2r grid at {y:04d}-{m:02d} (row {r_idx})"
                    )
                tokens = row_line.split()
                if len(tokens) != 72:
                    raise ValueError(
                        f"Expected 72 columns in HadSLP2r grid at {y:04d}-{m:02d}, "
                        f"got {len(tokens)}"
                    )
                try:
                    rows.append([int(tok) for tok in tokens])
                except ValueError as exc:
                    raise ValueError(
                        f"Non-integer HadSLP2r value at {y:04d}-{m:02d}"
                    ) from exc

            grid = np.asarray(rows, dtype=np.float64) / 100.0
            if np.all(np.isfinite(grid)) and np.all((grid > 800.0) & (grid < 1150.0)):
                monthly[st] = float(
                    np.sum(grid * w_east_norm) - np.sum(grid * w_west_norm)
                )
            else:
                monthly[st] = None

    validate_contiguous_calendar(stamps, path.name)
    return extract_mam_series(monthly, years, path.name)


def olr_expected_coords() -> Tuple[Any, Any]:
    """Return canonical NOAA OLR latitude (90..-90, 73) and longitude (0..357.5, 144)."""
    np = _import_numpy()
    lat = np.arange(90.0, -90.1, -2.5, dtype=np.float64)
    lon = np.arange(0.0, 357.6, 2.5, dtype=np.float64)
    return lat, lon


def compute_olr_box_weights(lat: Any, lon: Any) -> Dict[str, Any]:
    """Validate NOAA OLR coordinates and return normalized weights for the 3 boxes."""
    np = _import_numpy()
    area_weights = _import_area_weights()
    exp_lat, exp_lon = olr_expected_coords()
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    if lat_arr.shape != exp_lat.shape or not np.allclose(lat_arr, exp_lat, atol=1e-6, rtol=0.0):
        raise ValueError("Unexpected OLR latitude grid; expected 90N..90S step 2.5")
    if lon_arr.shape != exp_lon.shape or not np.allclose(lon_arr, exp_lon, atol=1e-6, rtol=0.0):
        raise ValueError("Unexpected OLR longitude grid; expected 0..357.5 step 2.5")

    weights: Dict[str, Any] = {}
    for name, box in OLR_BOXES:
        w = area_weights(lat_arr, lon_arr, box)
        weights[name] = w / np.sum(w)
    return weights


def load_noaa_olr_mam(path: Path, years: Sequence[int]) -> Dict[str, List[float]]:
    """Read noaa-olr.mon.mean.nc, validate metadata/grid/calendar, and return 3 MAM box series."""
    np = _import_numpy()
    nc = _import_netcdf4()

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
        if getattr(data_var, "dimensions", None) != ("time", "lat", "lon"):
            raise ValueError(
                f"Unexpected OLR dimensions in {path.name}: "
                f"{getattr(data_var, 'dimensions', None)!r}"
            )
        if data_var.shape != (len(time_var), 73, 144):
            raise ValueError(
                f"Unexpected OLR shape in {path.name}: {data_var.shape}, "
                f"expected ({len(time_var)}, 73, 144)"
            )

        box_weights = compute_olr_box_weights(lat_vals, lon_vals)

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
        stamps = [stamp(int(dt.year), int(dt.month)) for dt in dates]
        validate_contiguous_calendar(stamps, path.name)
        stamp_to_idx = {st: idx for idx, st in enumerate(stamps)}

        monthly_boxes: Dict[str, Dict[int, Optional[float]]] = {
            name: {} for name, _ in OLR_BOXES
        }
        for year in years:
            for month in (3, 4, 5):
                st = stamp(year, month)
                if st not in stamp_to_idx:
                    raise ValueError(
                        f"Missing required MAM month {year:04d}-{month:02d} in {path.name}"
                    )
                raw_slice = data_var[stamp_to_idx[st]]
                if np.ma.isMaskedArray(raw_slice) and np.ma.is_masked(raw_slice):
                    raise ValueError(
                        f"Masked OLR values at required MAM month "
                        f"{year:04d}-{month:02d} in {path.name}"
                    )
                grid = np.asarray(np.ma.getdata(raw_slice), dtype=np.float64)
                if grid.shape != (73, 144):
                    raise ValueError(
                        f"Unexpected OLR slice shape at {year:04d}-{month:02d}: {grid.shape}"
                    )
                if not (np.all(np.isfinite(grid)) and np.all((grid >= 0.0) & (grid <= 500.0))):
                    raise ValueError(
                        f"Non-finite or out-of-range OLR values at required MAM month "
                        f"{year:04d}-{month:02d} in {path.name}"
                    )
                for name, w_norm in box_weights.items():
                    monthly_boxes[name][st] = float(np.sum(grid * w_norm))

    return {
        name: extract_mam_series(monthly_boxes[name], years, f"{path.name}:{name}")
        for name, _ in OLR_BOXES
    }


def load_atmospheric_features(
    data_dir: Path,
    audit_csv: Path,
    years: Sequence[int] = FULL_YEARS,
) -> Tuple[Dict[str, List[float]], Dict[str, str]]:
    """Verify SHA256 digests and extract all annual MAM atmospheric predictors."""
    verified_sha256 = verify_external_sha256(data_dir, audit_csv)

    soi_mam = load_standard_index_mam(data_dir / "soi.long.data", years)
    olr_idx_mam = load_standard_index_mam(data_dir / "olr.data", years)
    slp_grad_mam = load_hadslp2r_mam(data_dir / "hadslp2r.asc.gz", years)
    olr_boxes_mam = load_noaa_olr_mam(data_dir / "noaa-olr.mon.mean.nc", years)

    features: Dict[str, List[float]] = {
        "soi_mam": soi_mam,
        "slp_grad_mam": slp_grad_mam,
        "olr_w_mam": olr_boxes_mam["olr_w_mam"],
        "olr_c_mam": olr_boxes_mam["olr_c_mam"],
        "olr_e_mam": olr_boxes_mam["olr_e_mam"],
        "olr_idx_mam": olr_idx_mam,
    }
    return features, verified_sha256


def fit_predict_ridge(
    x_train: Any,
    y_train: Any,
    x_test: Any,
    alpha: float = DEFAULT_RIDGE_ALPHA,
) -> Tuple[float, float, Any]:
    """Fit exact closed-form ridge regression and predict one test point.

    Objective:
        min_{b0, b} (1/n) * sum_i (y_i - b0 - x_tilde_i^T b)^2 + alpha * ||b||_2^2
    where x_tilde standardizes inputs using x_train mean and population std
    (ddof=0). Target y_train is not standardized and intercept b0 is unpenalized.
    """
    np = _import_numpy()
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)

    if x_tr.ndim != 2 or y_tr.ndim != 1:
        raise ValueError("x_train must be 2D and y_train must be 1D")
    n_samples, n_features = x_tr.shape
    if n_samples < 2 or n_features < 1:
        raise ValueError(
            f"Need at least 2 training samples and 1 feature, got {x_tr.shape}"
        )
    if y_tr.shape != (n_samples,):
        raise ValueError(f"y_train shape {y_tr.shape} does not match n={n_samples}")
    if x_te.shape != (n_features,):
        raise ValueError(f"x_test shape {x_te.shape} does not match p={n_features}")
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError(f"alpha must be finite and positive, got {alpha!r}")
    if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(y_tr)) and np.all(np.isfinite(x_te))):
        raise ValueError("Non-finite inputs to ridge regression")

    mean_x = np.mean(x_tr, axis=0, dtype=np.float64)
    std_x = np.std(x_tr, axis=0, ddof=0, dtype=np.float64)
    if not np.all(np.isfinite(std_x)) or np.any(std_x <= 0.0):
        raise ValueError(
            "Zero or non-finite training population std (ddof=0) in ridge feature"
        )

    x_tr_std = (x_tr - mean_x) / std_x
    x_te_std = (x_te - mean_x) / std_x

    intercept = float(np.mean(y_tr, dtype=np.float64))
    y_centered = y_tr - intercept

    gram = (x_tr_std.T @ x_tr_std) / float(n_samples) + float(alpha) * np.eye(
        n_features, dtype=np.float64
    )
    rhs = (x_tr_std.T @ y_centered) / float(n_samples)
    coef = np.linalg.solve(gram, rhs)

    if not (math.isfinite(intercept) and np.all(np.isfinite(coef))):
        raise ValueError("Non-finite ridge regression solution")

    pred = float(intercept + np.dot(x_te_std, coef))
    if not math.isfinite(pred):
        raise ValueError("Non-finite ridge prediction")
    return pred, intercept, coef


def run_expanding_experiment(
    years: Sequence[int],
    truth: Sequence[float],
    ocean_pred: Sequence[float],
    feature_matrix: Optional[Any],
    mode: str,
    eval_years: Sequence[int] = EVAL_YEARS,
    alpha: float = DEFAULT_RIDGE_ALPHA,
) -> Any:
    """Run expanding-window forecasting for eval_years fitting strictly on 1984..Y-2."""
    np = _import_numpy()
    year_list = [int(y) for y in years]
    if tuple(year_list) != FULL_YEARS:
        raise ValueError("years must be strictly 1984..2017")
    y_all = np.asarray(truth, dtype=np.float64)
    ocean_all = np.asarray(ocean_pred, dtype=np.float64)
    if y_all.shape != (N_FULL_YEARS,) or ocean_all.shape != (N_FULL_YEARS,):
        raise ValueError("truth and ocean_pred must have length 34")

    year_to_idx = {yr: idx for idx, yr in enumerate(year_list)}
    preds: List[float] = []

    if mode == "raw":
        for yr in eval_years:
            val = float(ocean_all[year_to_idx[yr]])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite raw ocean prediction at year {yr}")
            preds.append(val)
        return np.asarray(preds, dtype=np.float64)

    if mode not in ("ridge", "ridge_negctrl_roll1"):
        raise ValueError(f"Unknown experiment mode: {mode!r}")
    if feature_matrix is None:
        raise ValueError("feature_matrix is required for ridge modes")
    x_all = np.asarray(feature_matrix, dtype=np.float64)
    if x_all.ndim != 2 or x_all.shape[0] != N_FULL_YEARS:
        raise ValueError(
            f"feature_matrix must have shape (34, p), got {x_all.shape}"
        )
    if mode == "ridge_negctrl_roll1" and x_all.shape[1] < 2:
        raise ValueError("Negative control requires at least one auxiliary feature column")

    years_arr = np.asarray(year_list, dtype=np.int64)
    for yr in eval_years:
        if yr not in year_to_idx:
            raise ValueError(f"Evaluation year {yr} not found in years")
        cutoff_year = yr - 2
        train_mask = (years_arr >= FULL_FIRST_YEAR) & (years_arr <= cutoff_year)
        if int(np.sum(train_mask)) < 2:
            raise ValueError(
                f"Insufficient training samples for eval year {yr} (cutoff {cutoff_year})"
            )

        x_train = x_all[train_mask].copy()
        y_train = y_all[train_mask].copy()
        x_test = x_all[year_to_idx[yr]].copy()

        if mode == "ridge_negctrl_roll1":
            # Circularly shift all auxiliary columns (col 1:) by +1 year inside
            # the training fold 1984..Y-2 only; ocean (col 0), y_train, and x_test
            # remain aligned and untouched.
            x_train[:, 1:] = np.roll(x_train[:, 1:], shift=1, axis=0)

        pred, _, _ = fit_predict_ridge(x_train, y_train, x_test, alpha=alpha)
        preds.append(pred)

    return np.asarray(preds, dtype=np.float64)


def _rmse(y_true: Any, y_pred: Any) -> float:
    np = _import_numpy()
    diff = y_pred - y_true
    return float(np.sqrt(np.mean(diff * diff, dtype=np.float64)))


def _pearson_r(y_true: Any, y_pred: Any) -> float:
    np = _import_numpy()
    yt = y_true - np.mean(y_true, dtype=np.float64)
    yp = y_pred - np.mean(y_pred, dtype=np.float64)
    denom = float(np.sqrt(np.sum(yt * yt, dtype=np.float64) * np.sum(yp * yp, dtype=np.float64)))
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError("Zero or non-finite variance encountered when computing Pearson r")
    return float(np.sum(yt * yp, dtype=np.float64) / denom)


def compute_metrics(
    eval_years: Sequence[int],
    truth_eval: Any,
    pred_eval: Any,
) -> Dict[str, float]:
    """Compute evaluation metrics on 2000..2017 plus 2000-2008 / 2009-2017 split RMSE."""
    np = _import_numpy()
    years_arr = np.asarray(eval_years, dtype=np.int64)
    y_true = np.asarray(truth_eval, dtype=np.float64)
    y_pred = np.asarray(pred_eval, dtype=np.float64)

    if y_true.shape != y_pred.shape or y_true.ndim != 1 or len(y_true) != len(years_arr):
        raise ValueError("Shape mismatch in compute_metrics")
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        raise ValueError("Non-finite values in compute_metrics")

    err = y_pred - y_true
    std_true = float(np.std(y_true, ddof=0, dtype=np.float64))
    std_pred = float(np.std(y_pred, ddof=0, dtype=np.float64))
    if not (math.isfinite(std_true) and std_true > 0.0):
        raise ValueError("Zero or non-finite truth std in compute_metrics")

    mask_p1 = (years_arr >= SUBPERIOD_1[0]) & (years_arr <= SUBPERIOD_1[1])
    mask_p2 = (years_arr >= SUBPERIOD_2[0]) & (years_arr <= SUBPERIOD_2[1])
    if not (np.any(mask_p1) and np.any(mask_p2)):
        raise ValueError("Subperiods 2000-2008 and 2009-2017 must both be non-empty")

    return {
        "rmse": _rmse(y_true, y_pred),
        "r": _pearson_r(y_true, y_pred),
        "mae": float(np.mean(np.abs(err), dtype=np.float64)),
        "bias": float(np.mean(err, dtype=np.float64)),
        "std_ratio": float(std_pred / std_true),
        "rmse_2000_2008": _rmse(y_true[mask_p1], y_pred[mask_p1]),
        "rmse_2009_2017": _rmse(y_true[mask_p2], y_pred[mask_p2]),
    }


def paired_circular_block_bootstrap(
    truth_eval: Any,
    pred_exp: Any,
    pred_base: Any,
    block_len: int = PRIMARY_BLOCK_LEN,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Tuple[float, float, float]:
    """Paired circular block bootstrap for RMSE(exp) - RMSE(base).

    Returns (point_diff, ci95_low, ci95_high) using percentiles [2.5, 97.5].
    """
    np = _import_numpy()
    y_true = np.asarray(truth_eval, dtype=np.float64)
    y_exp = np.asarray(pred_exp, dtype=np.float64)
    y_base = np.asarray(pred_base, dtype=np.float64)

    if y_true.ndim != 1 or y_exp.shape != y_true.shape or y_base.shape != y_true.shape:
        raise ValueError("Inputs to paired_circular_block_bootstrap must be 1D with identical shape")
    n = len(y_true)
    if n < 2:
        raise ValueError("Need at least 2 evaluation years for bootstrap")
    if block_len < 1 or block_len > n:
        raise ValueError(f"block_len must be in 1..{n}, got {block_len}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_exp)) and np.all(np.isfinite(y_base))):
        raise ValueError("Non-finite values in paired_circular_block_bootstrap")

    sq_exp = (y_exp - y_true) ** 2
    sq_base = (y_base - y_true) ** 2
    point_diff = float(
        np.sqrt(np.mean(sq_exp, dtype=np.float64))
        - np.sqrt(np.mean(sq_base, dtype=np.float64))
    )

    rng = np.random.default_rng(int(seed))
    k_blocks = (n + block_len - 1) // block_len
    starts = rng.integers(0, n, size=(int(n_resamples), k_blocks))
    offsets = np.arange(block_len, dtype=np.int64)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(int(n_resamples), k_blocks * block_len)[:, :n]

    rmse_exp_b = np.sqrt(np.mean(sq_exp[idx], axis=1, dtype=np.float64))
    rmse_base_b = np.sqrt(np.mean(sq_base[idx], axis=1, dtype=np.float64))
    diffs = rmse_exp_b - rmse_base_b
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return point_diff, float(ci_low), float(ci_high)


def compute_code_sha256() -> Dict[str, Optional[str]]:
    """Compute SHA256 digests of this script and indices/climate_indices.py."""
    targets = {
        "nino_auxiliary.py": Path(__file__).resolve(),
        "climate_indices.py": REPO_ROOT / "indices" / "climate_indices.py",
    }
    digests: Dict[str, Optional[str]] = {}
    for name, path in targets.items():
        digests[name] = sha256_file(path) if path.is_file() else None
    return digests


def _fmt_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Refusing to serialize non-finite float: {value!r}")
    return f"{value:.8f}"


def _validate_experiment_registry() -> None:
    """Assert structural invariants of EXPERIMENTS (no duplicate OLR in B4)."""
    for name, feat_names, _ in EXPERIMENTS:
        if name in ("B4_joint", "B4_joint_negctrl") and "olr_idx_mam" in feat_names:
            raise ValueError(f"Same-source olr_idx_mam is forbidden in {name}")


def run_pipeline(
    runs_root: Path,
    out_dir: Path,
    data_dir: Path = Path("data/external"),
    audit_csv: Path = Path("results/nino34/source_audit.csv"),
    midterm_dir: Path = Path("results/lead07_ensemble/DJF"),
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Execute full M4 auxiliary experiment pipeline and atomically write outputs."""
    _validate_experiment_registry()
    check_output_dir(out_dir)

    np = _import_numpy()

    # 1. Load and cross-verify the two fixed ocean backbones (1984..2017).
    truth_full, backbones, backbone_meta = load_ocean_backbones(
        midterm_dir=midterm_dir,
        runs_root=runs_root,
    )

    # 2. Verify SHA256 digests and extract annual MAM atmospheric predictors.
    atm_features, input_sha256 = load_atmospheric_features(
        data_dir=data_dir,
        audit_csv=audit_csv,
        years=FULL_YEARS,
    )
    audit_csv_sha256 = sha256_file(audit_csv)

    eval_start_idx = FULL_YEARS.index(EVAL_FIRST_YEAR)
    truth_eval = np.asarray(truth_full[eval_start_idx:], dtype=np.float64)
    if len(truth_eval) != N_EVAL_YEARS:
        raise ValueError("Unexpected evaluation truth length")

    metrics_rows: List[List[Any]] = []
    paired_rows: List[List[Any]] = []
    yearly_rows: List[List[Any]] = []

    for backbone_name in BACKBONE_ORDER:
        ocean_series = backbones[backbone_name]
        feature_pool: Dict[str, List[float]] = {"ocean": ocean_series}
        feature_pool.update(atm_features)

        preds_by_exp: Dict[str, Any] = {}
        metrics_by_exp: Dict[str, Dict[str, float]] = {}

        for exp_name, feat_names, mode in EXPERIMENTS:
            if mode == "raw":
                feat_mat = None
            else:
                feat_mat = np.column_stack(
                    [np.asarray(feature_pool[f], dtype=np.float64) for f in feat_names]
                )

            pred_eval = run_expanding_experiment(
                years=FULL_YEARS,
                truth=truth_full,
                ocean_pred=ocean_series,
                feature_matrix=feat_mat,
                mode=mode,
                eval_years=EVAL_YEARS,
                alpha=ridge_alpha,
            )
            preds_by_exp[exp_name] = pred_eval
            m = compute_metrics(EVAL_YEARS, truth_eval, pred_eval)
            metrics_by_exp[exp_name] = m

            metrics_rows.append(
                [
                    backbone_name,
                    exp_name,
                    N_EVAL_YEARS,
                    EVAL_FIRST_YEAR,
                    EVAL_LAST_YEAR,
                    len(feat_names),
                    _fmt_float(m["rmse"]),
                    _fmt_float(m["r"]),
                    _fmt_float(m["mae"]),
                    _fmt_float(m["bias"]),
                    _fmt_float(m["std_ratio"]),
                    _fmt_float(m["rmse_2000_2008"]),
                    _fmt_float(m["rmse_2009_2017"]),
                ]
            )

            for idx, yr in enumerate(EVAL_YEARS):
                t_val = float(truth_eval[idx])
                p_val = float(pred_eval[idx])
                yearly_rows.append(
                    [
                        backbone_name,
                        exp_name,
                        yr,
                        _fmt_float(t_val),
                        _fmt_float(p_val),
                        _fmt_float(p_val - t_val),
                    ]
                )

        base_pred = preds_by_exp[BASELINE_EXPERIMENT]
        base_m = metrics_by_exp[BASELINE_EXPERIMENT]

        for exp_name, _, _ in EXPERIMENTS:
            if exp_name == BASELINE_EXPERIMENT:
                continue
            exp_pred = preds_by_exp[exp_name]
            exp_m = metrics_by_exp[exp_name]

            rmse_diff, ci_low, ci_high = paired_circular_block_bootstrap(
                truth_eval=truth_eval,
                pred_exp=exp_pred,
                pred_base=base_pred,
                block_len=PRIMARY_BLOCK_LEN,
                n_resamples=bootstrap_n,
                seed=bootstrap_seed,
            )
            _, b2_low, b2_high = paired_circular_block_bootstrap(
                truth_eval=truth_eval,
                pred_exp=exp_pred,
                pred_base=base_pred,
                block_len=SENSITIVITY_BLOCK_LENS[0],
                n_resamples=bootstrap_n,
                seed=bootstrap_seed + SENSITIVITY_BLOCK_LENS[0],
            )
            _, b5_low, b5_high = paired_circular_block_bootstrap(
                truth_eval=truth_eval,
                pred_exp=exp_pred,
                pred_base=base_pred,
                block_len=SENSITIVITY_BLOCK_LENS[1],
                n_resamples=bootstrap_n,
                seed=bootstrap_seed + SENSITIVITY_BLOCK_LENS[1],
            )

            crosses_zero = bool(ci_low <= 0.0 <= ci_high)
            paired_rows.append(
                [
                    backbone_name,
                    exp_name,
                    BASELINE_EXPERIMENT,
                    N_EVAL_YEARS,
                    _fmt_float(rmse_diff),
                    _fmt_float(ci_low),
                    _fmt_float(ci_high),
                    _fmt_float(exp_m["r"] - base_m["r"]),
                    _fmt_float(exp_m["mae"] - base_m["mae"]),
                    "true" if crosses_zero else "false",
                    _fmt_float(b2_low),
                    _fmt_float(b2_high),
                    _fmt_float(b5_low),
                    _fmt_float(b5_high),
                ]
            )

    # Pre-serialize all outputs in memory before creating --out or touching disk.
    metrics_csv_text = format_csv_text(METRICS_HEADER, metrics_rows)
    paired_csv_text = format_csv_text(PAIRED_HEADER, paired_rows)
    yearly_csv_text = format_csv_text(YEARLY_HEADER, yearly_rows)

    run_meta: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "full_years": [FULL_FIRST_YEAR, FULL_LAST_YEAR],
        "eval_years": [EVAL_FIRST_YEAR, EVAL_LAST_YEAR],
        "n_test": N_EVAL_YEARS,
        "train_cutoff_rule": "1984..Y-2",
        "atmospheric_window": "MAM (months 3-5 of year Y)",
        "ocean_window": "AMJ (months 4-6 of year Y)",
        "target_season": "DJF (Dec Y to Feb Y+1)",
        "ridge_alpha": float(ridge_alpha),
        "standardization": "train_fold_mean_and_population_std_ddof0_inputs_only",
        "baseline_experiment": BASELINE_EXPERIMENT,
        "bootstrap": {
            "method": "paired_circular_block",
            "n_resamples": int(bootstrap_n),
            "block_len": PRIMARY_BLOCK_LEN,
            "sensitivity_block_lens": list(SENSITIVITY_BLOCK_LENS),
            "seed": int(bootstrap_seed),
            "ci_percentiles": [2.5, 97.5],
        },
        "backbones": backbone_meta,
        "experiments": {
            name: {"features": list(feat_names), "mode": mode}
            for name, feat_names, mode in EXPERIMENTS
        },
        "input_sha256": input_sha256,
        "audit_csv_sha256": audit_csv_sha256,
        "code_sha256": compute_code_sha256(),
    }

    # Final guard right before creating/writing outputs.
    check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / "metrics.csv", metrics_csv_text)
    atomic_write_text(out_dir / "paired.csv", paired_csv_text)
    atomic_write_text(out_dir / "yearly_predictions.csv", yearly_csv_text)
    atomic_write_json(out_dir / "run_meta.json", run_meta)

    return {
        "n_metrics_rows": len(metrics_rows),
        "n_paired_rows": len(paired_rows),
        "n_yearly_rows": len(yearly_rows),
        "run_meta": run_meta,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for M4 auxiliary increment evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate MAM atmospheric auxiliary predictors on frozen DJF "
            "Niño3.4 ocean backbones (2000-2017 expanding window)."
        )
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        required=True,
        help="Root directory containing the 18 {spatial}-{temporal}-{seed} runs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Target output directory (must not exist or must be empty).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/external"),
        help="Directory containing frozen external atmospheric files.",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=Path("results/nino34/source_audit.csv"),
        help="Path to frozen source_audit.csv with expected SHA256 digests.",
    )
    parser.add_argument(
        "--midterm-dir",
        type=Path,
        default=Path("results/lead07_ensemble/DJF"),
        help="Directory containing the 12 midterm CNN C*H*_seed*.json files.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=DEFAULT_RIDGE_ALPHA,
        help="L2 penalty weight on standardized coefficients (default: 0.1).",
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=DEFAULT_BOOTSTRAP_N,
        help="Number of paired circular block bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Fixed PRNG seed for paired circular block bootstrap.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    # The CLI consumes the same sealed outputs as the six-model comparison.
    # Validate the actual training records, not just the prediction CSVs.
    if __package__:
        from . import score_djf
    else:
        import score_djf
    if args.midterm_dir.name != "DJF":
        raise ValueError("Pass the DJF directory of the verified midterm archive")
    sealed = score_djf.load_factorial_runs(args.runs_root)
    score_djf.load_midterm_baseline(args.midterm_dir.parent, sealed["truth"])
    run_pipeline(
        runs_root=args.runs_root,
        out_dir=args.out,
        data_dir=args.data_dir,
        audit_csv=args.audit_csv,
        midterm_dir=args.midterm_dir,
        ridge_alpha=args.ridge_alpha,
        bootstrap_n=args.bootstrap_n,
        bootstrap_seed=args.bootstrap_seed,
    )
    print("NINO_AUXILIARY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
