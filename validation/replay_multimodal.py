"""Independent read-only replay and aggregate metrics verifier for multimodal Nino3.4 runs.

Validates base and physical NPZ archives and manifests, verifies frozen pooled
ocean backbones, independently reconstructs causal expanding-window test folds
(including daily wind masking/shuffling and lagged salinity standardization),
replays all 25 adapter variants at steps (20, 60, 120) against saved
``predictions.csv`` outputs, and optionally validates all 1001 rows in
``metrics.csv`` (988 recomputed rows plus 13 external ``monthly_ocean`` rows)
from the 162 completed tasks.

Independence boundary:
- Imports only ``FusionAdapter`` / ``VARIANTS`` from ``models.multimodal``,
  ``PhysicalAdapter`` / ``PHYSICAL_VARIANTS`` from ``models.physical``, and
  ``load_frozen`` from ``scripts.pooled_ocean`` (all lazily inside functions).
- Strictly read-only: never creates, modifies, or deletes any file.
- Pure-Python module import: ``numpy`` and ``torch`` are imported lazily.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Fixed experiment calendar and task structure.
LEAD_MONTHS = 7
OCEAN_LAG = 6
RELEASE_DELAY_MONTHS = 1

TRAIN_FIRST_YEAR = 1984
TRAIN_LAST_YEAR = 2017
N_TOTAL_YEARS = 34
N_MONTHS = 12
N_SAMPLES = 408
N_ATM_MONTHS = 410

FIRST_ATM_STAMP = 12 * 1983 + 4 - 1   # 1983-04 = 23799
LAST_ATM_STAMP = 12 * 2017 + 5 - 1    # 2017-05 = 24208
FIRST_SALT_STAMP = 12 * 1983 + 3 - 1  # 1983-03 = 23798
LAST_SALT_STAMP = 12 * 2017 + 4 - 1   # 2017-04 = 24207

TEST_YEARS: Tuple[int, ...] = tuple(range(2000, 2018))
OCEAN_SEEDS: Tuple[int, ...] = (42, 43, 44)
ADAPTER_SEEDS: Tuple[int, ...] = (101, 102, 103)
STEPS: Tuple[int, ...] = (20, 60, 120)
PRIMARY_STEP = 60
N_TASKS = 162
N_ENSEMBLE_MEMBERS = len(OCEAN_SEEDS) * len(ADAPTER_SEEDS)

EXPECTED_BASE_VARIANTS: Tuple[str, ...] = (
    "ocean",
    "joint",
    "no_slp",
    "no_olr",
    "no_soi",
    "slp_only",
    "olr_only",
    "soi_only",
    "shift",
    "joint5",
    "shared5",
    "separate5",
    "swapped5",
    "uniform",
)
EXPECTED_PHYSICAL_VARIANTS: Tuple[str, ...] = (
    "wind_month",
    "wind_daily",
    "wind_shuffled",
    "wind_shift",
    "salt_surface",
    "salt_depth",
    "salt_shift",
    "both",
    "both_mean",
    "both_surface",
    "both_shift",
)
ALL_25_VARIANTS: Tuple[str, ...] = EXPECTED_BASE_VARIANTS + EXPECTED_PHYSICAL_VARIANTS
PHYSICAL_VARIANT_SET: Set[str] = set(EXPECTED_PHYSICAL_VARIANTS)

EXPECTED_BASE_KEYS: Tuple[str, ...] = (
    "ocean", "truth", "year", "month", "stamps", "window", "slp", "olr", "olr5", "soi",
)
EXPECTED_PHYSICAL_KEYS: Tuple[str, ...] = (
    "wind", "days", "salt", "weight", "wind_stamps", "salt_stamps", "window",
)
EXPECTED_CODE_KEYS: Tuple[str, ...] = (
    "multimodal_train.py",
    "multimodal_fields.py",
    "pooled_ocean.py",
    "multimodal.py",
    "factorial.py",
    "physical.py",
    "physical_fields.py",
)

EXPECTED_PRED_HEADER: List[str] = [
    "year", "month", "ocean_seed", "adapter_seed", "variant", "step", "truth", "pred",
]
EXPECTED_METRICS_HEADER: List[str] = [
    "variant", "step", "season", "n_years", "windows", "members",
    "trainable", "rmse", "r", "mae", "bias", "sd_ratio",
]
SEASONS: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
ALL_SEASON_NAMES: Tuple[str, ...] = SEASONS + ("ALL",)
EXPECTED_VAR_STEPS: List[Tuple[str, int]] = (
    [("raw", 0)]
    + [(variant, step) for variant in ALL_25_VARIANTS for step in STEPS]
)
EXPECTED_N_YEARS = len(TEST_YEARS)  # 18
EXPECTED_WINDOWS_ALL = EXPECTED_N_YEARS * N_MONTHS  # 216
EXPECTED_BASE_MEMBERS = len(OCEAN_SEEDS)  # 3
EXPECTED_MONTHLY_OCEAN_ROWS = len(ALL_SEASON_NAMES)  # 13
EXPECTED_PRED_ROWS = N_MONTHS * len(EXPECTED_VAR_STEPS)  # 912
EXPECTED_METRICS_ROWS = len(EXPECTED_VAR_STEPS) * len(ALL_SEASON_NAMES)  # 988
EXPECTED_TOTAL_METRICS_ROWS = EXPECTED_METRICS_ROWS + EXPECTED_MONTHLY_OCEAN_ROWS  # 1001
EXPECTED_TRAINABLE_PARAMS: Dict[str, int] = {
    "ocean": 292,
    "joint": 520,
    "no_slp": 420,
    "no_olr": 400,
    "no_soi": 512,
    "slp_only": 392,
    "olr_only": 412,
    "soi_only": 300,
    "shift": 520,
    "joint5": 520,
    "shared5": 420,
    "separate5": 540,
    "swapped5": 520,
    "uniform": 520,
    "wind_month": 656,
    "wind_daily": 656,
    "wind_shuffled": 656,
    "wind_shift": 656,
    "salt_surface": 610,
    "salt_depth": 610,
    "salt_shift": 610,
    "both": 746,
    "both_mean": 746,
    "both_surface": 746,
    "both_shift": 746,
    "raw": 0,
    "monthly_ocean": 0,
}

EXPECTED_TOTAL_WIND_DAYS = 12480
WIND_MAX_DAYS = 31
WIND_LON_BANDS = 8
WIND_SHUFFLE_SEED_BASE = 20261225
SCALE_MIN = 1e-3
TOKEN_BATCH_SIZE = 32
REPLAY_TOL = 1e-5
TRUTH_TOL = 1e-5
CROSS_MEMBER_TRUTH_TOL = 1e-12
METRICS_TOL = 1e-7

_HASH_CHUNK_BYTES = 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_INT_STR_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)\Z")
_UNC_PATH_RE = re.compile(r"\\\\[^\s'\"<>|,;()\[\]{}]+")
_WIN_DRIVE_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\"<>|,;()\[\]{}]*")
_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9._-])/(?:[^\s'\"<>|,;()\[\]{}]+)")


class VerificationError(ValueError):
    """Raised when any replay, provenance, or metrics contract check fails."""


def _import_numpy() -> Any:
    import numpy as np

    return np


def _import_torch() -> Any:
    import torch

    return torch


def _import_models() -> Tuple[Any, Any, Tuple[str, ...]]:
    """Lazily import adapter classes and verify the 25-variant contract."""
    from models.multimodal import FusionAdapter, VARIANTS
    from models.physical import PHYSICAL_VARIANTS, PhysicalAdapter

    base_tuple = tuple(VARIANTS)
    phys_tuple = tuple(PHYSICAL_VARIANTS)
    if len(base_tuple) != 14 or base_tuple != EXPECTED_BASE_VARIANTS:
        raise VerificationError("Base VARIANTS contract mismatch")
    if len(phys_tuple) != 11 or phys_tuple != EXPECTED_PHYSICAL_VARIANTS:
        raise VerificationError("PHYSICAL_VARIANTS contract mismatch")
    return FusionAdapter, PhysicalAdapter, base_tuple + phys_tuple


def _is_exact_int(value: Any) -> bool:
    return type(value) is int


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def _check_not_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise VerificationError(f"Symlink rejected for {label}")


def _require_dir(path: Path, label: str) -> None:
    _check_not_symlink(path, label)
    if not path.is_dir():
        raise VerificationError(f"Required directory missing for {label}")


def _require_regular_file(path: Path, label: str, non_empty: bool = True) -> None:
    _check_not_symlink(path, label)
    if not path.is_file():
        raise VerificationError(f"Required file missing for {label}")
    if non_empty and path.stat().st_size <= 0:
        raise VerificationError(f"Required file is empty for {label}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_dict(path: Path, label: str) -> Dict[str, Any]:
    _require_regular_file(path, label, non_empty=True)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"Invalid JSON in {label}") from exc
    if not isinstance(data, dict):
        raise VerificationError(f"Expected JSON object in {label}")
    return data


def _parse_int_cell(text: str, label: str) -> int:
    if not _INT_STR_RE.match(text):
        raise VerificationError(f"Invalid integer value for {label}")
    return int(text)


def _parse_float_cell(text: str, label: str) -> float:
    if not text or text.strip() != text or "_" in text:
        raise VerificationError(f"Invalid float value for {label}")
    try:
        value = float(text)
    except ValueError as exc:
        raise VerificationError(f"Invalid float value for {label}") from exc
    if not math.isfinite(value):
        raise VerificationError(f"Non-finite float value for {label}")
    return value


def _sanitize_error(exc: BaseException, forbidden_paths: Sequence[Path]) -> str:
    """Return a single-line sanitized error without paths, usernames, or year data."""
    msg = f"{type(exc).__name__}: {exc}"
    variants: Set[str] = set()
    base_paths = list(forbidden_paths)
    try:
        base_paths.append(Path.home())
    except Exception:
        pass
    for raw_base in base_paths:
        candidates = [raw_base]
        try:
            candidates.append(raw_base.resolve())
        except OSError:
            pass
        for cand in candidates:
            s = str(cand)
            if len(s) >= 2:
                variants.add(s)
                variants.add(cand.as_posix())
                variants.add(s.replace("/", "\\"))
    for item in sorted(variants, key=len, reverse=True):
        msg = re.sub(re.escape(item), "<path>", msg, flags=re.IGNORECASE)

    msg = _UNC_PATH_RE.sub("<path>", msg)
    msg = _WIN_DRIVE_PATH_RE.sub("<path>", msg)
    msg = _POSIX_PATH_RE.sub("<path>", msg)

    usernames: Set[str] = set()
    try:
        user = getpass.getuser()
        if user:
            usernames.add(user)
    except Exception:
        pass
    for env_key in ("USERNAME", "USER"):
        val = os.environ.get(env_key)
        if val:
            usernames.add(val)
    for name in sorted((n for n in usernames if len(n) >= 2), key=len, reverse=True):
        if len(name) >= 3:
            msg = re.sub(re.escape(name), "<user>", msg, flags=re.IGNORECASE)
        else:
            msg = re.sub(r"\b" + re.escape(name) + r"\b", "<user>", msg, flags=re.IGNORECASE)

    msg = re.sub(r"\s+", " ", msg).strip()
    return msg[:400]


def assigned_years(shard_count: int, shard_index: int) -> List[int]:
    """Return test years assigned to a shard under ``(year - 2000) % N == i``."""
    if not _is_exact_int(shard_count) or shard_count < 1:
        raise VerificationError("shard_count must be an int >= 1")
    if not _is_exact_int(shard_index) or not (0 <= shard_index < shard_count):
        raise VerificationError("shard_index must satisfy 0 <= shard_index < shard_count")
    return [y for y in TEST_YEARS if (y - 2000) % shard_count == shard_index]


def _load_npz_exact(path: Path, expected_keys: Tuple[str, ...], label: str) -> Dict[str, Any]:
    np = _import_numpy()
    try:
        archive = np.load(str(path), allow_pickle=False)
    except Exception as exc:
        raise VerificationError(f"Failed to load NPZ for {label}") from exc
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise VerificationError(f"Expected NPZ archive for {label}")
    try:
        if set(archive.files) != set(expected_keys):
            raise VerificationError(f"Unexpected NPZ keys in {label}")
        out: Dict[str, Any] = {}
        for key in expected_keys:
            arr = np.array(archive[key], copy=True)
            if not isinstance(arr, np.ndarray) or np.ma.isMaskedArray(arr):
                raise VerificationError(f"Invalid array type for {label}.{key}")
            if arr.dtype.kind == "O":
                raise VerificationError(f"Object dtype rejected for {label}.{key}")
            out[key] = arr
        return out
    finally:
        archive.close()


def _check_array_spec(arr: Any, dtype_str: str, shape: Tuple[int, ...], label: str) -> None:
    if str(arr.dtype) != dtype_str:
        raise VerificationError(f"Dtype mismatch for {label}")
    if tuple(arr.shape) != shape:
        raise VerificationError(f"Shape mismatch for {label}")


def _stamp_to_ym(stamp: int) -> Tuple[int, int]:
    y, m0 = divmod(stamp, 12)
    return y, m0 + 1


def validate_base_fields(fields_path: Path) -> Tuple[Dict[str, Any], str]:
    """Validate base ``fields.npz`` and sibling ``run.json`` independently."""
    np = _import_numpy()
    fields_path = Path(fields_path)
    _check_not_symlink(fields_path.parent, "base_fields_dir")
    _require_regular_file(fields_path, "base_fields_npz")
    run_path = fields_path.parent / "run.json"
    meta = _load_json_dict(run_path, "base_fields_run_json")

    actual_sha = _sha256_file(fields_path)
    if meta.get("schema_version") != "multimodal_fields_v1":
        raise VerificationError("base fields run.json schema_version mismatch")
    if meta.get("status") != "completed":
        raise VerificationError("base fields run.json status must be completed")
    if meta.get("fields_npz") != fields_path.name:
        raise VerificationError("base fields run.json fields_npz filename mismatch")
    expected_sha = meta.get("fields_npz_sha256")
    if not _is_valid_sha256(expected_sha) or expected_sha != actual_sha:
        raise VerificationError("base fields SHA-256 mismatch")

    fields = _load_npz_exact(fields_path, EXPECTED_BASE_KEYS, "base_fields")
    if "shapes" in meta:
        actual_shapes = {k: [int(d) for d in v.shape] for k, v in fields.items()}
        if not isinstance(meta["shapes"], dict) or meta["shapes"] != actual_shapes:
            raise VerificationError("base fields run.json shapes mismatch")

    _check_array_spec(fields["ocean"], "float32", (N_SAMPLES, 3, 2, 24, 72), "ocean")
    _check_array_spec(fields["truth"], "float32", (N_SAMPLES,), "truth")
    _check_array_spec(fields["year"], "int64", (N_SAMPLES,), "year")
    _check_array_spec(fields["month"], "int64", (N_SAMPLES,), "month")
    _check_array_spec(fields["stamps"], "int64", (N_ATM_MONTHS,), "stamps")
    _check_array_spec(fields["window"], "int64", (N_SAMPLES, 3), "window")
    _check_array_spec(fields["slp"], "float64", (N_ATM_MONTHS, 9, 39), "slp")
    _check_array_spec(fields["olr"], "float64", (N_ATM_MONTHS, 17, 77), "olr")
    _check_array_spec(fields["olr5"], "float64", (N_ATM_MONTHS, 9, 39), "olr5")
    _check_array_spec(fields["soi"], "float64", (N_ATM_MONTHS,), "soi")

    exp_year = np.repeat(np.arange(TRAIN_FIRST_YEAR, TRAIN_LAST_YEAR + 1, dtype=np.int64), N_MONTHS)
    exp_month = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_TOTAL_YEARS)
    exp_stamps = np.arange(FIRST_ATM_STAMP, LAST_ATM_STAMP + 1, dtype=np.int64)
    exp_window = (
        np.arange(N_SAMPLES, dtype=np.int64)[:, None]
        + np.arange(3, dtype=np.int64)[None, :]
    )
    if not np.array_equal(fields["year"], exp_year):
        raise VerificationError("base fields year calendar mismatch")
    if not np.array_equal(fields["month"], exp_month):
        raise VerificationError("base fields month calendar mismatch")
    if not np.array_equal(fields["stamps"], exp_stamps):
        raise VerificationError("base fields stamps calendar mismatch")
    if not np.array_equal(fields["window"], exp_window):
        raise VerificationError("base fields window index mismatch")

    ocean_last = (12 * fields["year"] + fields["month"] - 1) - OCEAN_LAG
    exp_win_stamps = ocean_last[:, None] + np.array([-3, -2, -1], dtype=np.int64)[None, :]
    if not np.array_equal(fields["stamps"][fields["window"]], exp_win_stamps):
        raise VerificationError("base fields window stamp alignment mismatch")

    for key in ("ocean", "truth", "slp", "olr", "olr5", "soi"):
        if not bool(np.all(np.isfinite(fields[key]))):
            raise VerificationError(f"Non-finite values in base field {key}")

    if float(np.max(np.abs(fields["ocean"]))) > 100.0:
        raise VerificationError("base field ocean out of bounds")
    if float(np.max(np.abs(fields["truth"]))) > 100.0:
        raise VerificationError("base field truth out of bounds")
    slp = fields["slp"]
    if not bool(np.all((slp > 800.0) & (slp < 1150.0))):
        raise VerificationError("base field slp out of bounds")
    for key in ("olr", "olr5"):
        arr = fields[key]
        if not bool(np.all((arr >= 0.0) & (arr <= 500.0))):
            raise VerificationError(f"base field {key} out of bounds")
    if not bool(np.all(np.abs(fields["soi"]) < 15.0)):
        raise VerificationError("base field soi out of bounds")

    return fields, actual_sha


def validate_physical_fields(phys_path: Path) -> Tuple[Dict[str, Any], str]:
    """Validate physical ``fields.npz`` and sibling ``run.json`` independently."""
    np = _import_numpy()
    phys_path = Path(phys_path)
    _check_not_symlink(phys_path.parent, "physical_fields_dir")
    _require_regular_file(phys_path, "physical_fields_npz")
    run_path = phys_path.parent / "run.json"
    meta = _load_json_dict(run_path, "physical_fields_run_json")

    actual_sha = _sha256_file(phys_path)
    if meta.get("schema_version") != "physical_fields_v1":
        raise VerificationError("physical fields run.json schema_version mismatch")
    if meta.get("status") != "completed":
        raise VerificationError("physical fields run.json status must be completed")
    if meta.get("fields_npz") != phys_path.name:
        raise VerificationError("physical fields run.json fields_npz filename mismatch")
    expected_sha = meta.get("fields_sha256")
    if not _is_valid_sha256(expected_sha) or expected_sha != actual_sha:
        raise VerificationError("physical fields SHA-256 mismatch")

    fields = _load_npz_exact(phys_path, EXPECTED_PHYSICAL_KEYS, "physical_fields")
    actual_shapes = {k: [int(d) for d in v.shape] for k, v in fields.items()}
    actual_dtypes = {k: str(v.dtype) for k, v in fields.items()}
    if not isinstance(meta.get("shapes"), dict) or meta["shapes"] != actual_shapes:
        raise VerificationError("physical fields run.json shapes mismatch")
    if not isinstance(meta.get("dtypes"), dict) or meta["dtypes"] != actual_dtypes:
        raise VerificationError("physical fields run.json dtypes mismatch")

    _check_array_spec(fields["wind"], "float64", (N_ATM_MONTHS, WIND_MAX_DAYS, WIND_LON_BANDS), "wind")
    _check_array_spec(fields["days"], "int64", (N_ATM_MONTHS,), "days")
    _check_array_spec(fields["salt"], "float64", (N_ATM_MONTHS, 2, 11, 31), "salt")
    _check_array_spec(fields["weight"], "float64", (N_ATM_MONTHS, 2, 11, 31), "weight")
    _check_array_spec(fields["wind_stamps"], "int64", (N_ATM_MONTHS,), "wind_stamps")
    _check_array_spec(fields["salt_stamps"], "int64", (N_ATM_MONTHS,), "salt_stamps")
    _check_array_spec(fields["window"], "int64", (N_SAMPLES, 3), "phys_window")

    exp_wind_stamps = np.arange(FIRST_ATM_STAMP, LAST_ATM_STAMP + 1, dtype=np.int64)
    exp_salt_stamps = np.arange(FIRST_SALT_STAMP, LAST_SALT_STAMP + 1, dtype=np.int64)
    exp_window = (
        np.arange(N_SAMPLES, dtype=np.int64)[:, None]
        + np.arange(3, dtype=np.int64)[None, :]
    )
    if not np.array_equal(fields["wind_stamps"], exp_wind_stamps):
        raise VerificationError("physical fields wind_stamps mismatch")
    if not np.array_equal(fields["salt_stamps"], exp_salt_stamps):
        raise VerificationError("physical fields salt_stamps mismatch")
    if not np.array_equal(fields["window"], exp_window):
        raise VerificationError("physical fields window mismatch")

    years = np.repeat(np.arange(TRAIN_FIRST_YEAR, TRAIN_LAST_YEAR + 1, dtype=np.int64), N_MONTHS)
    months = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_TOTAL_YEARS)
    ocean_last = (12 * years + months - 1) - OCEAN_LAG
    exp_wind_win = ocean_last[:, None] + np.array([-3, -2, -1], dtype=np.int64)[None, :]
    exp_salt_win = ocean_last[:, None] + np.array([-4, -3, -2], dtype=np.int64)[None, :]
    if not np.array_equal(fields["wind_stamps"][fields["window"]], exp_wind_win):
        raise VerificationError("physical fields wind window stamp alignment mismatch")
    if not np.array_equal(fields["salt_stamps"][fields["window"]], exp_salt_win):
        raise VerificationError("physical fields salt window stamp alignment mismatch")

    exp_days = np.array(
        [calendar.monthrange(*_stamp_to_ym(int(st)))[1] for st in fields["wind_stamps"]],
        dtype=np.int64,
    )
    if not np.array_equal(fields["days"], exp_days):
        raise VerificationError("physical fields days mismatch against Gregorian calendar")
    if int(fields["days"].sum()) != EXPECTED_TOTAL_WIND_DAYS:
        raise VerificationError("physical fields total valid wind days mismatch")

    wind = fields["wind"]
    valid_mask = np.arange(WIND_MAX_DAYS, dtype=np.int64)[None, :] < fields["days"][:, None]
    valid_wind = wind[valid_mask]
    if not bool(np.all(np.isfinite(valid_wind))):
        raise VerificationError("Non-finite value in valid wind day slots")
    if float(np.max(np.abs(valid_wind))) > 100.0:
        raise VerificationError("Valid wind value out of bounds")
    if not bool(np.all(np.isnan(wind[~valid_mask]))):
        raise VerificationError("Trailing invalid wind day slots must all be NaN")

    salt = fields["salt"]
    if not bool(np.all(np.isfinite(salt))):
        raise VerificationError("Non-finite value in salt")
    sal_surf = salt[:, 0]
    sal_deep = salt[:, 0] + salt[:, 1]
    if not bool(
        np.all((sal_surf > 0.0) & (sal_surf < 50.0))
        and np.all((sal_deep > 0.0) & (sal_deep < 50.0))
    ):
        raise VerificationError("Reconstructed salinity out of (0, 50) bounds")

    if not bool(np.all(np.isfinite(fields["weight"]))):
        raise VerificationError("Non-finite value in physical weight")

    return fields, actual_sha


def _validate_pooled_metadata(pooled_dir: Path) -> Dict[int, str]:
    """Validate all three pooled seed directories and verify ``post.pt`` SHA-256."""
    _require_dir(pooled_dir, "pooled_dir")
    post_shas: Dict[int, str] = {}
    for seed in OCEAN_SEEDS:
        seed_dir = pooled_dir / f"S{seed}"
        _require_dir(seed_dir, f"pooled_S{seed}")
        failed_path = seed_dir / "failed.json"
        if failed_path.exists() or failed_path.is_symlink():
            raise VerificationError(f"failed.json present in pooled_S{seed}")
        run_meta = _load_json_dict(seed_dir / "run.json", f"pooled_S{seed}_run_json")
        if run_meta.get("status") != "completed" or run_meta.get("smoke") is not False:
            raise VerificationError(f"pooled_S{seed} is not a completed formal run")
        weights_sha = run_meta.get("weights_sha256")
        if not isinstance(weights_sha, dict) or not _is_valid_sha256(weights_sha.get("post")):
            raise VerificationError(f"pooled_S{seed} missing valid weights_sha256.post")
        post_path = seed_dir / "post.pt"
        _require_regular_file(post_path, f"pooled_S{seed}_post_pt")
        actual_sha = _sha256_file(post_path)
        if actual_sha != weights_sha["post"]:
            raise VerificationError(f"pooled_S{seed} post.pt SHA-256 mismatch")
        post_shas[seed] = actual_sha
    return post_shas


def _load_pooled_backbones(pooled_dir: Path) -> Dict[int, Any]:
    """Load and verify all three frozen pooled ocean backbones."""
    from scripts.pooled_ocean import load_frozen

    backbones: Dict[int, Any] = {}
    for seed in OCEAN_SEEDS:
        seed_dir = pooled_dir / f"S{seed}"
        model = load_frozen(seed_dir, expected_seed=seed)
        if getattr(model, "training", True):
            raise VerificationError(f"Loaded backbone S{seed} is not in eval mode")
        for param in model.parameters():
            if param.requires_grad:
                raise VerificationError(f"Loaded backbone S{seed} has trainable parameter")
            if param.grad is not None:
                raise VerificationError(f"Loaded backbone S{seed} has non-None grad")
        backbones[seed] = model
    return backbones


def _compute_split_indices(year: int) -> Tuple[Any, Any]:
    np = _import_numpy()
    if not _is_exact_int(year) or year not in TEST_YEARS:
        raise VerificationError("Invalid test year")
    n_train = (year - 1985) * N_MONTHS
    train_idx = np.arange(0, n_train, dtype=np.int64)
    test_idx = np.arange((year - 1984) * N_MONTHS, (year - 1983) * N_MONTHS, dtype=np.int64)
    return train_idx, test_idx


def _check_causal_split(
    year_arr: Any,
    month_arr: Any,
    stamps: Any,
    window: Any,
    train_idx: Any,
    test_idx: Any,
    wind_stamps: Optional[Any] = None,
    salt_stamps: Optional[Any] = None,
    phys_window: Optional[Any] = None,
) -> None:
    np = _import_numpy()
    if int(np.intersect1d(train_idx, test_idx).size) != 0:
        raise VerificationError("Train and test indices overlap")
    test_year = int(year_arr[test_idx[0]])
    gap_year = test_year - 1
    if bool(np.any(year_arr[train_idx] == gap_year)) or bool(np.any(year_arr[test_idx] == gap_year)):
        raise VerificationError("Gap year leaked into train or test split")
    train_t = 12 * year_arr[train_idx] + month_arr[train_idx] - 1
    test_o_min = int(np.min(12 * year_arr[test_idx] + month_arr[test_idx] - 1 - OCEAN_LAG))
    if int(np.max(train_t)) + 2 + RELEASE_DELAY_MONTHS >= test_o_min:
        raise VerificationError("Causal label release cutoff violated")
    if int(np.max(stamps[window[train_idx]])) >= test_o_min:
        raise VerificationError("Causal atmosphere input cutoff violated")
    if wind_stamps is not None and salt_stamps is not None and phys_window is not None:
        if int(np.max(wind_stamps[phys_window[train_idx]])) >= test_o_min:
            raise VerificationError("Causal wind input cutoff violated")
        if int(np.max(salt_stamps[phys_window[train_idx]])) >= test_o_min:
            raise VerificationError("Causal salt input cutoff violated")
        if int(np.max(wind_stamps[phys_window[train_idx]])) >= int(
            np.min(wind_stamps[phys_window[test_idx]])
        ):
            raise VerificationError("Train and test wind windows overlap")
        if int(np.max(salt_stamps[phys_window[train_idx]])) >= int(
            np.min(salt_stamps[phys_window[test_idx]])
        ):
            raise VerificationError("Train and test salt windows overlap")


def _standardize_field_test_only(
    arr: Any,
    unique_train_idx: Any,
    cal_months: Any,
    test_window: Any,
    label: str,
) -> Any:
    """Fit per-calendar-month population z-score on train months; transform test windows only."""
    np = _import_numpy()
    src = np.asarray(arr, dtype=np.float64)
    train_cal = cal_months[unique_train_idx]
    test_raw_idx = np.unique(test_window)
    norm_test_raw = np.empty((N_ATM_MONTHS,) + src.shape[1:], dtype=np.float64)
    # Mark untouched slots with NaN to ensure test slicing only reads standardized months.
    norm_test_raw.fill(np.nan)

    for m0 in range(N_MONTHS):
        sel = unique_train_idx[train_cal == m0]
        if sel.size < 2:
            raise VerificationError(f"Insufficient training months for {label}")
        subset = src[sel]
        mean = np.mean(subset, axis=0, dtype=np.float64)
        std = np.std(subset, axis=0, ddof=0, dtype=np.float64)
        if not bool(np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0.0)):
            raise VerificationError(f"Invalid standardization stats for {label}")
        t_sel = test_raw_idx[cal_months[test_raw_idx] == m0]
        if t_sel.size > 0:
            norm_test_raw[t_sel] = (src[t_sel] - mean) / std

    out = np.array(norm_test_raw[test_window], dtype=np.float32, copy=True)
    if not bool(np.all(np.isfinite(out))):
        raise VerificationError(f"Non-finite standardized test tensor for {label}")
    return out


def standardize_atm_test(fields: Mapping[str, Any], year: int) -> Dict[str, Any]:
    """Independently compute causal fold indices and standardized test atmospheric inputs."""
    np = _import_numpy()
    train_idx, test_idx = _compute_split_indices(year)
    stamps = fields["stamps"]
    window = fields["window"]
    _check_causal_split(fields["year"], fields["month"], stamps, window, train_idx, test_idx)

    unique_train_idx = np.unique(window[train_idx])
    expected_unique = np.arange(0, int(train_idx.size) + 2, dtype=np.int64)
    if not np.array_equal(unique_train_idx, expected_unique):
        raise VerificationError("Unexpected unique training month indices")

    cal_months = stamps % 12
    test_window = window[test_idx]
    return {
        "train": train_idx,
        "test": test_idx,
        "slp": _standardize_field_test_only(fields["slp"], unique_train_idx, cal_months, test_window, "slp"),
        "olr": _standardize_field_test_only(fields["olr"], unique_train_idx, cal_months, test_window, "olr"),
        "olr5": _standardize_field_test_only(fields["olr5"], unique_train_idx, cal_months, test_window, "olr5"),
        "soi": _standardize_field_test_only(
            fields["soi"], unique_train_idx, cal_months, test_window, "soi"
        )[..., None],
    }


def shuffle_wind_slice(wind_slice: Any, days_slice: Any, global_indices: Any) -> Any:
    """Permute valid daily wind rows deterministically per raw calendar month across 8 bands."""
    np = _import_numpy()
    src = np.asarray(wind_slice, dtype=np.float32)
    out = np.array(src, dtype=np.float32, copy=True, order="C")
    perm_cache: Dict[int, Any] = {}
    n_rows = int(out.shape[0])
    for local_i in range(n_rows):
        global_i = int(global_indices[local_i])
        for slot_j in range(3):
            n_valid = int(days_slice[local_i, slot_j])
            if not (28 <= n_valid <= WIND_MAX_DAYS):
                raise VerificationError("Invalid day count during wind shuffling")
            cal_key = global_i + slot_j
            perm = perm_cache.get(cal_key)
            if perm is None:
                rng = np.random.RandomState(WIND_SHUFFLE_SEED_BASE + cal_key)
                perm = rng.permutation(n_valid)
                perm_cache[cal_key] = perm
            out[local_i, slot_j, :n_valid, :] = src[local_i, slot_j, perm, :]
            if n_valid < WIND_MAX_DAYS:
                out[local_i, slot_j, n_valid:, :] = 0.0
    return np.ascontiguousarray(out, dtype=np.float32)


def standardize_physical_test(
    phys_fields: Mapping[str, Any],
    year: int,
    base_fields: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Independently compute standardized test daily wind (and shuffled) and lagged salinity."""
    np = _import_numpy()
    train_idx, test_idx = _compute_split_indices(year)
    wind = phys_fields["wind"]
    days = phys_fields["days"]
    salt = phys_fields["salt"]
    wind_stamps = phys_fields["wind_stamps"]
    salt_stamps = phys_fields["salt_stamps"]
    window = phys_fields["window"]

    if base_fields is not None:
        _check_causal_split(
            base_fields["year"],
            base_fields["month"],
            base_fields["stamps"],
            base_fields["window"],
            train_idx,
            test_idx,
            wind_stamps=wind_stamps,
            salt_stamps=salt_stamps,
            phys_window=window,
        )
    else:
        years = np.repeat(np.arange(TRAIN_FIRST_YEAR, TRAIN_LAST_YEAR + 1, dtype=np.int64), N_MONTHS)
        months = np.tile(np.arange(1, N_MONTHS + 1, dtype=np.int64), N_TOTAL_YEARS)
        _check_causal_split(
            years,
            months,
            wind_stamps,
            window,
            train_idx,
            test_idx,
            wind_stamps=wind_stamps,
            salt_stamps=salt_stamps,
            phys_window=window,
        )

    unique_train_idx = np.unique(window[train_idx])
    expected_unique = np.arange(0, int(train_idx.size) + 2, dtype=np.int64)
    if not np.array_equal(unique_train_idx, expected_unique):
        raise VerificationError("Unexpected unique physical training month indices")

    test_window = window[test_idx]
    test_raw_idx = np.unique(test_window)
    valid_mask = np.arange(WIND_MAX_DAYS, dtype=np.int64)[None, :] < days[:, None]

    # Pool all valid days per wind calendar month across unique training months.
    wind_cal = wind_stamps % 12
    train_wind_cal = wind_cal[unique_train_idx]
    # Fill with NaN so any unstandardized or unpadded slot fails finiteness checks.
    wind_norm_raw = np.full(
        (N_ATM_MONTHS, WIND_MAX_DAYS, WIND_LON_BANDS), np.nan, dtype=np.float64
    )
    for m0 in range(N_MONTHS):
        sel = unique_train_idx[train_wind_cal == m0]
        if sel.size < 2:
            raise VerificationError("Insufficient training wind months")
        pooled = wind[sel][valid_mask[sel]]
        if pooled.size == 0 or not bool(np.all(np.isfinite(pooled))):
            raise VerificationError("Invalid pooled wind training values")
        mean = np.mean(pooled, axis=0, dtype=np.float64)
        std = np.std(pooled, axis=0, ddof=0, dtype=np.float64)
        if not bool(np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0.0)):
            raise VerificationError("Invalid wind standardization statistics")
        for raw_k in test_raw_idx[wind_cal[test_raw_idx] == m0]:
            n_valid = int(days[raw_k])
            wind_norm_raw[raw_k, :n_valid, :] = (wind[raw_k, :n_valid, :] - mean) / std
            if n_valid < WIND_MAX_DAYS:
                wind_norm_raw[raw_k, n_valid:, :] = 0.0

    wind_test = np.array(wind_norm_raw[test_window], dtype=np.float32, copy=True)
    days_test = np.array(days[test_window], dtype=np.int64, copy=True)
    if not bool(np.all(np.isfinite(wind_test))):
        raise VerificationError("Non-finite standardized test wind")
    pad_mask = np.arange(WIND_MAX_DAYS, dtype=np.int64)[None, None, :] >= days_test[:, :, None]
    if not bool(np.all(wind_test[pad_mask] == 0.0)):
        raise VerificationError("Non-zero tail padding in standardized test wind")
    wind_shuffled = shuffle_wind_slice(wind_test, days_test, test_idx)

    # Standardize salinity strictly by salt_stamps % 12 (1 month earlier than wind).
    salt_cal = salt_stamps % 12
    salt_test = _standardize_field_test_only(salt, unique_train_idx, salt_cal, test_window, "salt")

    return {
        "train": train_idx,
        "test": test_idx,
        "wind": wind_test,
        "wind_shuffled": wind_shuffled,
        "days": days_test,
        "salt": salt_test,
    }


def _cache_tokens(np_mod: Any, torch_mod: Any, backbone: Any, ocean_np: Any, month_np: Any) -> Any:
    n_rows = int(ocean_np.shape[0])
    chunks: List[Any] = []
    with torch_mod.no_grad():
        for start in range(0, n_rows, TOKEN_BATCH_SIZE):
            end = min(start + TOKEN_BATCH_SIZE, n_rows)
            x_b = torch_mod.from_numpy(np_mod.ascontiguousarray(ocean_np[start:end], dtype=np_mod.float32))
            m_b = torch_mod.from_numpy(np_mod.ascontiguousarray(month_np[start:end], dtype=np_mod.int64))
            z_b = backbone.tokens(x_b, m_b)
            if not isinstance(z_b, torch_mod.Tensor) or tuple(z_b.shape) != (end - start, 3, 32):
                raise VerificationError("Unexpected backbone tokens output shape")
            if not bool(torch_mod.isfinite(z_b).all().item()):
                raise VerificationError("Non-finite backbone tokens")
            chunks.append(z_b.detach().cpu().clone())
    return torch_mod.cat(chunks, dim=0)


def _compute_expected_scale(torch_mod: Any, z_train: Any) -> Any:
    z64 = z_train.to(torch_mod.float64)
    rms = torch_mod.sqrt(torch_mod.mean(z64 ** 2, dim=(0, 1)))
    scale = torch_mod.clamp(rms, min=SCALE_MIN).to(torch_mod.float32)
    if tuple(scale.shape) != (32,) or not bool(torch_mod.isfinite(scale).all().item()):
        raise VerificationError("Invalid expected scale tensor")
    return scale


def _validate_task_run_json(
    task_dir: Path,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    base_fields_sha: str,
    phys_fields_sha: str,
    post_sha: str,
    ref_code_sha: Optional[Dict[str, str]],
    check_adapters_sha: bool,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    _require_dir(task_dir, "task_dir")
    failed_path = task_dir / "failed.json"
    if failed_path.exists() or failed_path.is_symlink():
        raise VerificationError("failed.json present in task directory")

    meta = _load_json_dict(task_dir / "run.json", "task_run_json")
    expected_task_id = (year - 2000) * 9 + (ocean_seed - 42) * 3 + (adapter_seed - 101)
    expected_task_name = f"Y{year}-S{ocean_seed}-A{adapter_seed}"
    expected_n_train = (year - 1985) * N_MONTHS

    if meta.get("schema_version") != "mm-run-v1":
        raise VerificationError("task run.json schema_version mismatch")
    if meta.get("status") != "completed":
        raise VerificationError("task run.json status must be completed")
    if meta.get("smoke") is not False:
        raise VerificationError("task run.json smoke must be false")
    if not _is_exact_int(meta.get("task_id")) or meta["task_id"] != expected_task_id:
        raise VerificationError("task run.json task_id mismatch")
    if meta.get("task_name") != expected_task_name:
        raise VerificationError("task run.json task_name mismatch")
    if not _is_exact_int(meta.get("year")) or meta["year"] != year:
        raise VerificationError("task run.json year mismatch")
    if not _is_exact_int(meta.get("ocean_seed")) or meta["ocean_seed"] != ocean_seed:
        raise VerificationError("task run.json ocean_seed mismatch")
    if not _is_exact_int(meta.get("adapter_seed")) or meta["adapter_seed"] != adapter_seed:
        raise VerificationError("task run.json adapter_seed mismatch")
    if not _is_exact_int(meta.get("lead")) or meta["lead"] != LEAD_MONTHS:
        raise VerificationError("task run.json lead mismatch")
    if meta.get("variants") != list(ALL_25_VARIANTS):
        raise VerificationError("task run.json variants mismatch")
    steps_raw = meta.get("steps")
    if (
        not isinstance(steps_raw, list)
        or not all(_is_exact_int(x) for x in steps_raw)
        or steps_raw != list(STEPS)
    ):
        raise VerificationError("task run.json steps mismatch")
    if not _is_exact_int(meta.get("primary_step")) or meta["primary_step"] != PRIMARY_STEP:
        raise VerificationError("task run.json primary_step mismatch")
    if not _is_exact_int(meta.get("n_train")) or meta["n_train"] != expected_n_train:
        raise VerificationError("task run.json n_train mismatch")
    if not _is_exact_int(meta.get("n_test")) or meta["n_test"] != N_MONTHS:
        raise VerificationError("task run.json n_test mismatch")
    if not _is_exact_int(meta.get("train_end_year")) or meta["train_end_year"] != year - 2:
        raise VerificationError("task run.json train_end_year mismatch")
    if not _is_exact_int(meta.get("prediction_rows")) or meta["prediction_rows"] != EXPECTED_PRED_ROWS:
        raise VerificationError("task run.json prediction_rows mismatch")
    if meta.get("adapters_schema") != "mm-adapters-v1":
        raise VerificationError("task run.json adapters_schema mismatch")

    if not _is_valid_sha256(meta.get("fields_sha256")) or meta["fields_sha256"] != base_fields_sha:
        raise VerificationError("task run.json fields_sha256 mismatch")
    if (
        not _is_valid_sha256(meta.get("physical_fields_sha256"))
        or meta["physical_fields_sha256"] != phys_fields_sha
    ):
        raise VerificationError("task run.json physical_fields_sha256 mismatch")
    if not _is_valid_sha256(meta.get("post_sha256")) or meta["post_sha256"] != post_sha:
        raise VerificationError("task run.json post_sha256 mismatch")

    code_sha = meta.get("code_sha256")
    if (
        not isinstance(code_sha, dict)
        or set(code_sha.keys()) != set(EXPECTED_CODE_KEYS)
        or not all(_is_valid_sha256(code_sha[k]) for k in EXPECTED_CODE_KEYS)
    ):
        raise VerificationError("task run.json code_sha256 malformed")
    if ref_code_sha is None:
        ref_code_sha = dict(code_sha)
    elif code_sha != ref_code_sha:
        raise VerificationError("task run.json code_sha256 inconsistent across tasks")

    pred_path = task_dir / "predictions.csv"
    _require_regular_file(pred_path, "predictions_csv")
    actual_pred_sha = _sha256_file(pred_path)
    if (
        not _is_valid_sha256(meta.get("predictions_sha256"))
        or meta["predictions_sha256"] != actual_pred_sha
    ):
        raise VerificationError("task predictions.csv SHA-256 mismatch")

    if check_adapters_sha:
        adapters_path = task_dir / "adapters.pt"
        _require_regular_file(adapters_path, "adapters_pt")
        actual_adapters_sha = _sha256_file(adapters_path)
        if (
            not _is_valid_sha256(meta.get("adapters_sha256"))
            or meta["adapters_sha256"] != actual_adapters_sha
        ):
            raise VerificationError("task adapters.pt SHA-256 mismatch")

    return meta, ref_code_sha


def _validate_adapters_payload(
    torch_mod: Any,
    payload: Any,
    task_id: int,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    expected_scale: Any,
) -> Tuple[Any, Dict[str, Dict[int, Mapping[str, Any]]]]:
    if not isinstance(payload, Mapping):
        raise VerificationError("adapters.pt payload must be a mapping")
    if payload.get("schema_version") != "mm-adapters-v1":
        raise VerificationError("adapters.pt schema_version mismatch")
    if not _is_exact_int(payload.get("task_id")) or payload["task_id"] != task_id:
        raise VerificationError("adapters.pt task_id mismatch")
    if not _is_exact_int(payload.get("year")) or payload["year"] != year:
        raise VerificationError("adapters.pt year mismatch")
    if not _is_exact_int(payload.get("ocean_seed")) or payload["ocean_seed"] != ocean_seed:
        raise VerificationError("adapters.pt ocean_seed mismatch")
    if not _is_exact_int(payload.get("adapter_seed")) or payload["adapter_seed"] != adapter_seed:
        raise VerificationError("adapters.pt adapter_seed mismatch")
    if not _is_exact_int(payload.get("lead")) or payload["lead"] != LEAD_MONTHS:
        raise VerificationError("adapters.pt lead mismatch")
    if payload.get("smoke") is not False:
        raise VerificationError("adapters.pt smoke must be false")
    if payload.get("variants") != list(ALL_25_VARIANTS):
        raise VerificationError("adapters.pt variants mismatch")
    steps_raw = payload.get("steps")
    if (
        not isinstance(steps_raw, list)
        or not all(_is_exact_int(s) for s in steps_raw)
        or steps_raw != list(STEPS)
    ):
        raise VerificationError("adapters.pt steps mismatch")
    if not _is_exact_int(payload.get("primary_step")) or payload["primary_step"] != PRIMARY_STEP:
        raise VerificationError("adapters.pt primary_step mismatch")

    loaded_scale = payload.get("scale")
    if not isinstance(loaded_scale, torch_mod.Tensor):
        raise VerificationError("adapters.pt scale must be a Tensor")
    if loaded_scale.dtype != torch_mod.float32 or tuple(loaded_scale.shape) != (32,):
        raise VerificationError("adapters.pt scale dtype/shape mismatch")
    if not bool(torch_mod.isfinite(loaded_scale).all().item()):
        raise VerificationError("adapters.pt scale contains non-finite values")
    scale_err = float(torch_mod.max(torch_mod.abs(loaded_scale - expected_scale)).item())
    if not math.isfinite(scale_err) or scale_err > REPLAY_TOL:
        raise VerificationError("adapters.pt scale exceeds tolerance")

    adapters = payload.get("adapters")
    if not isinstance(adapters, Mapping) or set(adapters.keys()) != set(ALL_25_VARIANTS):
        raise VerificationError("adapters.pt adapters keys mismatch")

    expected_step_set = set(STEPS)
    validated: Dict[str, Dict[int, Mapping[str, Any]]] = {}
    for variant in ALL_25_VARIANTS:
        step_map = adapters[variant]
        if not isinstance(step_map, Mapping):
            raise VerificationError(f"adapters.pt step map invalid for {variant}")
        if not all(_is_exact_int(k) for k in step_map.keys()):
            raise VerificationError(f"adapters.pt non-int step key for {variant}")
        if set(step_map.keys()) != expected_step_set:
            raise VerificationError(f"adapters.pt step keys mismatch for {variant}")
        validated_steps: Dict[int, Mapping[str, Any]] = {}
        for step in STEPS:
            state = step_map[step]
            if not isinstance(state, Mapping) or len(state) == 0:
                raise VerificationError(f"adapters.pt empty state dict for {variant}:{step}")
            for t_key, t_val in state.items():
                if not isinstance(t_key, str) or not isinstance(t_val, torch_mod.Tensor):
                    raise VerificationError(f"adapters.pt non-tensor entry in {variant}:{step}")
                if t_val.is_floating_point() and not bool(torch_mod.isfinite(t_val).all().item()):
                    raise VerificationError(f"adapters.pt non-finite tensor in {variant}:{step}")
            validated_steps[step] = state
        validated[variant] = validated_steps

    return loaded_scale, validated


def parse_predictions_csv(
    path: Path,
    expected_year: int,
    expected_ocean_seed: int,
    expected_adapter_seed: int,
    truth_slice: Sequence[float],
) -> Dict[Tuple[str, int, int], Tuple[float, float]]:
    """Parse and strictly validate one task's ``predictions.csv`` (912 rows)."""
    _require_regular_file(path, "predictions_csv")
    if len(truth_slice) != N_MONTHS:
        raise VerificationError("truth_slice must have length 12")

    expected_keys: Set[Tuple[str, int, int]] = {
        (variant, step, month)
        for variant, step in EXPECTED_VAR_STEPS
        for month in range(1, N_MONTHS + 1)
    }
    parsed: Dict[Tuple[str, int, int], Tuple[float, float]] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise VerificationError("predictions.csv is empty") from exc
        if header != EXPECTED_PRED_HEADER:
            raise VerificationError("predictions.csv header mismatch")

        for row in reader:
            if len(row) != 8:
                raise VerificationError("predictions.csv row has wrong column count")
            y_val = _parse_int_cell(row[0], "predictions.year")
            m_val = _parse_int_cell(row[1], "predictions.month")
            s_val = _parse_int_cell(row[2], "predictions.ocean_seed")
            a_val = _parse_int_cell(row[3], "predictions.adapter_seed")
            variant = row[4]
            step = _parse_int_cell(row[5], "predictions.step")
            truth_val = _parse_float_cell(row[6], "predictions.truth")
            pred_val = _parse_float_cell(row[7], "predictions.pred")

            if y_val != expected_year:
                raise VerificationError("predictions.csv year mismatch")
            if not (1 <= m_val <= N_MONTHS):
                raise VerificationError("predictions.csv month out of range")
            if s_val != expected_ocean_seed or a_val != expected_adapter_seed:
                raise VerificationError("predictions.csv seed mismatch")

            key = (variant, step, m_val)
            if key not in expected_keys:
                raise VerificationError("predictions.csv unexpected variant/step/month key")
            if key in parsed:
                raise VerificationError("predictions.csv duplicate row key")

            ref_truth = float(truth_slice[m_val - 1])
            if abs(truth_val - ref_truth) > TRUTH_TOL:
                raise VerificationError("predictions.csv truth mismatch")

            parsed[key] = (truth_val, pred_val)

    if len(parsed) != EXPECTED_PRED_ROWS or set(parsed.keys()) != expected_keys:
        raise VerificationError("predictions.csv missing required rows")
    return parsed


def compute_ensemble_metrics(
    member_preds: Mapping[Tuple[str, int, int, int], Sequence[float]],
    truth_by_ym: Mapping[Tuple[int, int], float],
) -> Dict[Tuple[str, int, str], Dict[str, float]]:
    """Compute ensemble-mean seasonal metrics and equal-weight ``ALL`` row in float64."""
    np = _import_numpy()
    metrics: Dict[Tuple[str, int, str], Dict[str, float]] = {}

    for variant, step in EXPECTED_VAR_STEPS:
        seasonal_rows: List[Dict[str, float]] = []
        for m_idx, season in enumerate(SEASONS, start=1):
            p_vals: List[float] = []
            t_vals: List[float] = []
            for year in TEST_YEARS:
                p_key = (variant, step, year, m_idx)
                t_key = (year, m_idx)
                if p_key not in member_preds or t_key not in truth_by_ym:
                    raise VerificationError("Missing ensemble prediction or truth entry")
                members = member_preds[p_key]
                if len(members) != N_ENSEMBLE_MEMBERS:
                    raise VerificationError("Ensemble member count must equal 9")
                p_vals.append(float(np.mean(np.asarray(members, dtype=np.float64), dtype=np.float64)))
                t_vals.append(float(truth_by_ym[t_key]))

            p_arr = np.asarray(p_vals, dtype=np.float64)
            t_arr = np.asarray(t_vals, dtype=np.float64)
            diff = p_arr - t_arr
            rmse = float(math.sqrt(float(np.mean(diff ** 2, dtype=np.float64))))
            mae = float(np.mean(np.abs(diff), dtype=np.float64))
            bias = float(np.mean(diff, dtype=np.float64))

            p_c = p_arr - np.mean(p_arr, dtype=np.float64)
            t_c = t_arr - np.mean(t_arr, dtype=np.float64)
            p_var = float(np.mean(p_c ** 2, dtype=np.float64))
            t_var = float(np.mean(t_c ** 2, dtype=np.float64))
            if not (p_var > 0.0 and t_var > 0.0):
                raise VerificationError("Zero variance encountered while computing metrics")
            r_val = float(np.mean(p_c * t_c, dtype=np.float64) / math.sqrt(p_var * t_var))
            sd_ratio = float(math.sqrt(p_var) / math.sqrt(t_var))

            row = {
                "rmse": rmse,
                "r": r_val,
                "mae": mae,
                "bias": bias,
                "sd_ratio": sd_ratio,
            }
            if not all(math.isfinite(v) for v in row.values()):
                raise VerificationError("Non-finite metric computed")
            metrics[(variant, step, season)] = row
            seasonal_rows.append(row)

        all_row = {
            metric_name: float(
                np.mean(
                    np.asarray([sr[metric_name] for sr in seasonal_rows], dtype=np.float64),
                    dtype=np.float64,
                )
            )
            for metric_name in ("rmse", "r", "mae", "bias", "sd_ratio")
        }
        if not all(math.isfinite(v) for v in all_row.values()):
            raise VerificationError("Non-finite ALL metric computed")
        metrics[(variant, step, "ALL")] = all_row

    return metrics


def validate_metrics_csv(
    metrics_path: Path,
    expected_metrics: Mapping[Tuple[str, int, str], Dict[str, float]],
    expected_trainable: Optional[Mapping[str, int]] = None,
) -> float:
    """Validate 12-column, 1001-row ``scores/metrics.csv`` against recomputed metrics."""
    _require_regular_file(metrics_path, "metrics_csv")
    expected_keys = set(expected_metrics.keys())
    if len(expected_keys) != EXPECTED_METRICS_ROWS:
        raise VerificationError("Internal error: expected metrics key count mismatch")

    all_variants = set(ALL_25_VARIANTS) | {"raw", "monthly_ocean"}
    trainable_map = (
        dict(EXPECTED_TRAINABLE_PARAMS)
        if expected_trainable is None
        else dict(expected_trainable)
    )
    if set(trainable_map.keys()) != all_variants or not all(
        _is_exact_int(v) and v >= 0 for v in trainable_map.values()
    ):
        raise VerificationError("Internal error: expected trainable map mismatch")

    expected_monthly_keys: Set[Tuple[str, int, str]] = {
        ("monthly_ocean", 0, season) for season in ALL_SEASON_NAMES
    }
    seen_raw_keys: Set[Tuple[str, str, str]] = set()
    matched_keys: Set[Tuple[str, int, str]] = set()
    matched_monthly_ocean: Set[Tuple[str, int, str]] = set()
    valid_seasons = set(ALL_SEASON_NAMES)
    total_rows = 0
    max_score_err = 0.0

    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise VerificationError("metrics.csv is empty") from exc
        if header != EXPECTED_METRICS_HEADER:
            raise VerificationError("metrics.csv header mismatch")

        for row in reader:
            if len(row) != len(EXPECTED_METRICS_HEADER):
                raise VerificationError("metrics.csv row has wrong column count")
            (
                variant,
                step_str,
                season,
                n_years_str,
                windows_str,
                members_str,
                trainable_str,
                rmse_str,
                r_str,
                mae_str,
                bias_str,
                sd_ratio_str,
            ) = row

            if variant not in all_variants:
                raise VerificationError("metrics.csv unknown variant")
            if season not in valid_seasons:
                raise VerificationError("metrics.csv invalid season")

            step = _parse_int_cell(step_str, "metrics.step")
            if variant in ("raw", "monthly_ocean"):
                if step != 0:
                    raise VerificationError(f"metrics.csv invalid step for {variant}")
            elif step not in STEPS:
                raise VerificationError("metrics.csv invalid step for variant")

            raw_key = (variant, step_str, season)
            if raw_key in seen_raw_keys:
                raise VerificationError("metrics.csv duplicate key")
            seen_raw_keys.add(raw_key)

            n_years = _parse_int_cell(n_years_str, "metrics.n_years")
            if n_years != EXPECTED_N_YEARS:
                raise VerificationError("metrics.csv n_years mismatch")

            windows = _parse_int_cell(windows_str, "metrics.windows")
            expected_windows = EXPECTED_WINDOWS_ALL if season == "ALL" else EXPECTED_N_YEARS
            if windows != expected_windows:
                raise VerificationError("metrics.csv windows mismatch")

            members = _parse_int_cell(members_str, "metrics.members")
            expected_members = (
                EXPECTED_BASE_MEMBERS
                if variant in ("raw", "monthly_ocean")
                else N_ENSEMBLE_MEMBERS
            )
            if members != expected_members:
                raise VerificationError("metrics.csv members mismatch")

            trainable = _parse_int_cell(trainable_str, "metrics.trainable")
            if trainable != trainable_map[variant]:
                raise VerificationError("metrics.csv trainable mismatch")

            parsed_vals = {
                "rmse": _parse_float_cell(rmse_str, "metrics.rmse"),
                "r": _parse_float_cell(r_str, "metrics.r"),
                "mae": _parse_float_cell(mae_str, "metrics.mae"),
                "bias": _parse_float_cell(bias_str, "metrics.bias"),
                "sd_ratio": _parse_float_cell(sd_ratio_str, "metrics.sd_ratio"),
            }
            total_rows += 1

            key = (variant, step, season)
            if variant == "monthly_ocean":
                if key in matched_monthly_ocean:
                    raise VerificationError("metrics.csv duplicate key")
                matched_monthly_ocean.add(key)
                continue

            if key in matched_keys:
                raise VerificationError("metrics.csv duplicate key")
            if key not in expected_metrics:
                raise VerificationError("metrics.csv unexpected row key")
            ref_vals = expected_metrics[key]
            for metric_name in ("rmse", "r", "mae", "bias", "sd_ratio"):
                err = abs(parsed_vals[metric_name] - ref_vals[metric_name])
                if err > max_score_err:
                    max_score_err = err
                if err > METRICS_TOL:
                    raise VerificationError(f"metrics.csv mismatch for {metric_name}")
            matched_keys.add(key)

    if matched_keys != expected_keys:
        raise VerificationError("metrics.csv missing required rows")
    if matched_monthly_ocean != expected_monthly_keys:
        raise VerificationError("metrics.csv missing monthly_ocean rows")
    if total_rows != EXPECTED_TOTAL_METRICS_ROWS:
        raise VerificationError("metrics.csv row count mismatch")
    return max_score_err


def _verify_scores(
    runs_root: Path,
    scores_dir: Path,
    base_fields: Mapping[str, Any],
    base_fields_sha: str,
    phys_fields_sha: str,
    post_shas: Mapping[int, str],
    ref_code_sha: Optional[Dict[str, str]],
    expected_trainable: Optional[Mapping[str, int]] = None,
) -> float:
    _require_dir(scores_dir, "scores_dir")
    metrics_path = scores_dir / "metrics.csv"
    _require_regular_file(metrics_path, "metrics_csv")

    member_preds: Dict[Tuple[str, int, int, int], List[float]] = {
        (variant, step, year, month): []
        for variant, step in EXPECTED_VAR_STEPS
        for year in TEST_YEARS
        for month in range(1, N_MONTHS + 1)
    }
    truth_by_ym: Dict[Tuple[int, int], float] = {}
    n_checked_tasks = 0

    for year in TEST_YEARS:
        start_idx = (year - TRAIN_FIRST_YEAR) * N_MONTHS
        truth_slice = [float(base_fields["truth"][start_idx + m - 1]) for m in range(1, N_MONTHS + 1)]
        truth_refs: Dict[int, List[float]] = {m: [] for m in range(1, N_MONTHS + 1)}

        for ocean_seed in OCEAN_SEEDS:
            raw_by_month: Dict[int, List[float]] = {m: [] for m in range(1, N_MONTHS + 1)}
            for adapter_seed in ADAPTER_SEEDS:
                task_dir = runs_root / f"Y{year}-S{ocean_seed}-A{adapter_seed}"
                _, ref_code_sha = _validate_task_run_json(
                    task_dir=task_dir,
                    year=year,
                    ocean_seed=ocean_seed,
                    adapter_seed=adapter_seed,
                    base_fields_sha=base_fields_sha,
                    phys_fields_sha=phys_fields_sha,
                    post_sha=post_shas[ocean_seed],
                    ref_code_sha=ref_code_sha,
                    check_adapters_sha=False,
                )
                parsed = parse_predictions_csv(
                    task_dir / "predictions.csv",
                    expected_year=year,
                    expected_ocean_seed=ocean_seed,
                    expected_adapter_seed=adapter_seed,
                    truth_slice=truth_slice,
                )
                for m in range(1, N_MONTHS + 1):
                    t_val, raw_p = parsed[("raw", 0, m)]
                    truth_refs[m].append(t_val)
                    raw_by_month[m].append(raw_p)
                for (variant, step, m), (_, p_val) in parsed.items():
                    member_preds[(variant, step, year, m)].append(p_val)
                n_checked_tasks += 1

            for m in range(1, N_MONTHS + 1):
                vals = raw_by_month[m]
                if max(vals) - min(vals) > REPLAY_TOL:
                    raise VerificationError("raw predictions inconsistent across adapter seeds")

        for m in range(1, N_MONTHS + 1):
            t_vals = truth_refs[m]
            if max(t_vals) - min(t_vals) > CROSS_MEMBER_TRUTH_TOL:
                raise VerificationError("CSV truth values inconsistent across ensemble members")
            truth_by_ym[(year, m)] = t_vals[0]

    if n_checked_tasks != N_TASKS:
        raise VerificationError("Unexpected task count during scores verification")
    expected_metrics = compute_ensemble_metrics(member_preds, truth_by_ym)
    return validate_metrics_csv(
        metrics_path,
        expected_metrics,
        expected_trainable=expected_trainable,
    )


def _configure_torch(torch_mod: Any, threads: int) -> None:
    if not _is_exact_int(threads) or threads < 1:
        raise VerificationError("threads must be an int >= 1")
    torch_mod.set_num_threads(threads)
    try:
        torch_mod.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch_mod.use_deterministic_algorithms(True)


def verify_replay(
    runs_root: Path,
    fields_path: Path,
    physical_fields_path: Path,
    pooled_dir: Path,
    scores_dir: Optional[Path] = None,
    shard_count: int = 1,
    shard_index: int = 0,
    threads: int = 1,
) -> Dict[str, Any]:
    """Run independent verification across assigned shard years and optional scores."""
    years = assigned_years(shard_count, shard_index)
    np = _import_numpy()
    torch = _import_torch()
    FusionAdapter, PhysicalAdapter, all_variants = _import_models()
    if all_variants != ALL_25_VARIANTS:
        raise VerificationError("Variant tuple mismatch")
    _configure_torch(torch, threads)

    runs_root = Path(runs_root)
    fields_path = Path(fields_path)
    physical_fields_path = Path(physical_fields_path)
    pooled_dir = Path(pooled_dir)
    _require_dir(runs_root, "runs_root")

    base_fields, base_fields_sha = validate_base_fields(fields_path)
    phys_fields, phys_fields_sha = validate_physical_fields(physical_fields_path)
    post_shas = _validate_pooled_metadata(pooled_dir)
    backbones = _load_pooled_backbones(pooled_dir)

    n_tasks = 0
    n_weights = 0
    n_predictions = 0
    max_replay_err = 0.0
    ref_code_sha: Optional[Dict[str, str]] = None
    observed_trainable: Dict[str, int] = {}

    ocean_all = base_fields["ocean"]
    month_all = base_fields["month"]
    truth_all = base_fields["truth"]

    with torch.no_grad():
        for year in years:
            atm_fold = standardize_atm_test(base_fields, year)
            phys_fold = standardize_physical_test(phys_fields, year, base_fields=base_fields)
            train_idx = atm_fold["train"]
            test_idx = atm_fold["test"]

            if not np.array_equal(train_idx, phys_fold["train"]) or not np.array_equal(
                test_idx, phys_fold["test"]
            ):
                raise VerificationError("Base and physical fold indices mismatch")

            truth_test_list = [float(truth_all[int(idx)]) for idx in test_idx]
            slp_test_t = torch.from_numpy(np.ascontiguousarray(atm_fold["slp"], dtype=np.float32))
            olr_test_t = torch.from_numpy(np.ascontiguousarray(atm_fold["olr"], dtype=np.float32))
            olr5_test_t = torch.from_numpy(np.ascontiguousarray(atm_fold["olr5"], dtype=np.float32))
            soi_test_t = torch.from_numpy(np.ascontiguousarray(atm_fold["soi"], dtype=np.float32))
            wind_test_t = torch.from_numpy(np.ascontiguousarray(phys_fold["wind"], dtype=np.float32))
            wind_shuf_t = torch.from_numpy(
                np.ascontiguousarray(phys_fold["wind_shuffled"], dtype=np.float32)
            )
            days_test_t = torch.from_numpy(np.ascontiguousarray(phys_fold["days"], dtype=np.int64))
            salt_test_t = torch.from_numpy(np.ascontiguousarray(phys_fold["salt"], dtype=np.float32))

            for ocean_seed in OCEAN_SEEDS:
                backbone = backbones[ocean_seed]
                z_train = _cache_tokens(
                    np, torch, backbone, ocean_all[train_idx], month_all[train_idx]
                )
                z_test = _cache_tokens(
                    np, torch, backbone, ocean_all[test_idx], month_all[test_idx]
                )
                expected_scale = _compute_expected_scale(torch, z_train)
                raw_pred = backbone.decode(z_test)
                if (
                    not isinstance(raw_pred, torch.Tensor)
                    or tuple(raw_pred.shape) != (N_MONTHS,)
                    or not bool(torch.isfinite(raw_pred).all().item())
                ):
                    raise VerificationError("Invalid backbone raw prediction output")

                for adapter_seed in ADAPTER_SEEDS:
                    task_id = (year - 2000) * 9 + (ocean_seed - 42) * 3 + (adapter_seed - 101)
                    task_dir = runs_root / f"Y{year}-S{ocean_seed}-A{adapter_seed}"
                    _, ref_code_sha = _validate_task_run_json(
                        task_dir=task_dir,
                        year=year,
                        ocean_seed=ocean_seed,
                        adapter_seed=adapter_seed,
                        base_fields_sha=base_fields_sha,
                        phys_fields_sha=phys_fields_sha,
                        post_sha=post_shas[ocean_seed],
                        ref_code_sha=ref_code_sha,
                        check_adapters_sha=True,
                    )

                    adapters_path = task_dir / "adapters.pt"
                    payload = torch.load(str(adapters_path), map_location="cpu", weights_only=True)
                    _, validated_adapters = _validate_adapters_payload(
                        torch,
                        payload,
                        task_id=task_id,
                        year=year,
                        ocean_seed=ocean_seed,
                        adapter_seed=adapter_seed,
                        expected_scale=expected_scale,
                    )

                    parsed_preds = parse_predictions_csv(
                        task_dir / "predictions.csv",
                        expected_year=year,
                        expected_ocean_seed=ocean_seed,
                        expected_adapter_seed=adapter_seed,
                        truth_slice=truth_test_list,
                    )

                    for m in range(1, N_MONTHS + 1):
                        err = abs(float(raw_pred[m - 1].item()) - parsed_preds[("raw", 0, m)][1])
                        if err > max_replay_err:
                            max_replay_err = err
                        if err > REPLAY_TOL:
                            raise VerificationError("Raw prediction replay mismatch")
                    n_predictions += N_MONTHS

                    for variant in ALL_25_VARIANTS:
                        is_physical = variant in PHYSICAL_VARIANT_SET
                        wind_eval_t = wind_shuf_t if variant == "wind_shuffled" else wind_test_t
                        for step in STEPS:
                            if is_physical:
                                adapter = PhysicalAdapter(variant, init_seed=adapter_seed)
                            else:
                                adapter = FusionAdapter(variant, init_seed=adapter_seed)
                            adapter.load_state_dict(validated_adapters[variant][step], strict=True)
                            adapter.eval()

                            trainable_count = sum(
                                int(p.numel()) * (2 if p.is_complex() else 1)
                                for p in adapter.parameters()
                                if p.requires_grad
                            )
                            if trainable_count != EXPECTED_TRAINABLE_PARAMS[variant]:
                                raise VerificationError(
                                    f"Trainable parameter count mismatch for {variant}"
                                )
                            prev_trainable = observed_trainable.get(variant)
                            if prev_trainable is None:
                                observed_trainable[variant] = trainable_count
                            elif prev_trainable != trainable_count:
                                raise VerificationError(
                                    f"Inconsistent trainable parameter count for {variant}"
                                )

                            if is_physical:
                                z_out = adapter(
                                    z_test,
                                    slp_test_t,
                                    olr_test_t,
                                    olr5_test_t,
                                    soi_test_t,
                                    expected_scale,
                                    wind_eval_t,
                                    days_test_t,
                                    salt_test_t,
                                )
                            else:
                                z_out = adapter(
                                    z_test,
                                    slp_test_t,
                                    olr_test_t,
                                    olr5_test_t,
                                    soi_test_t,
                                    expected_scale,
                                )
                            if (
                                not isinstance(z_out, torch.Tensor)
                                or tuple(z_out.shape) != (N_MONTHS, 3, 32)
                                or not bool(torch.isfinite(z_out).all().item())
                            ):
                                raise VerificationError(f"Invalid adapter output for {variant}:{step}")
                            pred = backbone.decode(z_out)
                            if (
                                not isinstance(pred, torch.Tensor)
                                or tuple(pred.shape) != (N_MONTHS,)
                                or not bool(torch.isfinite(pred).all().item())
                            ):
                                raise VerificationError(f"Invalid decoded output for {variant}:{step}")

                            for m in range(1, N_MONTHS + 1):
                                err = abs(float(pred[m - 1].item()) - parsed_preds[(variant, step, m)][1])
                                if err > max_replay_err:
                                    max_replay_err = err
                                if err > REPLAY_TOL:
                                    raise VerificationError(
                                        f"Replay mismatch for {variant}:{step}"
                                    )
                            n_weights += 1
                            n_predictions += N_MONTHS

                    n_tasks += 1

    max_score_err: Optional[float] = None
    if scores_dir is not None:
        if set(observed_trainable.keys()) == set(ALL_25_VARIANTS):
            expected_trainable: Dict[str, int] = dict(observed_trainable)
            expected_trainable["raw"] = 0
            expected_trainable["monthly_ocean"] = 0
        elif not years:
            expected_trainable = dict(EXPECTED_TRAINABLE_PARAMS)
        else:
            raise VerificationError("Incomplete observed trainable parameter counts")
        max_score_err = _verify_scores(
            runs_root=runs_root,
            scores_dir=Path(scores_dir),
            base_fields=base_fields,
            base_fields_sha=base_fields_sha,
            phys_fields_sha=phys_fields_sha,
            post_shas=post_shas,
            ref_code_sha=ref_code_sha,
            expected_trainable=expected_trainable,
        )

    return {
        "years": len(years),
        "tasks": n_tasks,
        "weights": n_weights,
        "predictions": n_predictions,
        "max_err": max_replay_err,
        "max_score_err": max_score_err,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently replay and verify multimodal Nino3.4 runs."
    )
    parser.add_argument("--runs-root", type=Path, required=True, help="Root of 162 task dirs.")
    parser.add_argument("--fields", type=Path, required=True, help="Path to base fields.npz.")
    parser.add_argument(
        "--physical-fields",
        type=Path,
        required=True,
        help="Path to physical fields.npz.",
    )
    parser.add_argument("--pooled", type=Path, required=True, help="Root of pooled S42..S44 dirs.")
    parser.add_argument(
        "--scores",
        type=Path,
        default=None,
        help="Optional scores directory containing metrics.csv.",
    )
    parser.add_argument("--shard-count", type=int, default=1, help="Number of shards (>= 1).")
    parser.add_argument("--shard-index", type=int, default=0, help="Shard index in [0, count).")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for PyTorch (>= 1).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    forbidden: List[Path] = []
    try:
        args = _build_parser().parse_args(argv)
        forbidden = [args.runs_root, args.fields, args.physical_fields, args.pooled]
        if args.scores is not None:
            forbidden.append(args.scores)
        summary = verify_replay(
            runs_root=args.runs_root,
            fields_path=args.fields,
            physical_fields_path=args.physical_fields,
            pooled_dir=args.pooled,
            scores_dir=args.scores,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
            threads=args.threads,
        )
        score_str = (
            "skipped"
            if summary["max_score_err"] is None
            else f"{summary['max_score_err']:.3e}"
        )
        sys.stdout.write(
            f"PASS years={summary['years']} tasks={summary['tasks']} "
            f"weights={summary['weights']} predictions={summary['predictions']} "
            f"max_err={summary['max_err']:.3e} max_score_err={score_str}\n"
        )
        return 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return code
    except Exception as exc:
        sys.stderr.write(_sanitize_error(exc, forbidden) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
