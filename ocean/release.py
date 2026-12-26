"""Pure-stdlib release bundler for verified ocean-only Niño3.4 runs.

Usage:
    python -B -m ocean.release --root RUN --out RUN/metadata

Reads only verified metadata, review reports, and streaming SHA-256 / .npy
header metadata for eval/predictions.npz. Never reads climate fields, array
payloads, or model weights. Writes strictly three whitelisted files into a
fresh --out directory: audit.json, models.csv, and regions.csv.
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit(
        "Run as module: python -B -m ocean.release --root RUN --out RUN/metadata"
    )

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import zipfile

SCHEMA_VERSION: int = 1

ABC_MODELS: Tuple[str, ...] = ("A", "B", "C")
BASE_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
STATIC_MODEL: str = "S"
HAM_MODEL: str = "Ham"
REGION_MODELS: Tuple[str, ...] = ("B", "S")
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
EPOCHS: Tuple[int, ...] = (4, 8, 12)
STEPS: Tuple[int, ...] = (0, 24, 72, 144, 240)
MONTHS_FIXED: int = 3
FREEZE_VERSION: int = 1

DEV_YEARS: int = 23
EVAL_YEARS: int = 34
N_SEASONS: int = 12
N_LEADS: int = 22
LEAD_START: int = 2
LEAD_END: int = 23
N_CELLS: int = N_SEASONS * N_LEADS

DEV_PRED_SHAPE: Tuple[int, int, int, int, int] = (
    len(EPOCHS),
    len(STEPS),
    DEV_YEARS,
    N_SEASONS,
    N_LEADS,
)
DEV_CUBE_SHAPE: Tuple[int, int, int] = (DEV_YEARS, N_SEASONS, N_LEADS)
EVAL_CUBE_SHAPE: Tuple[int, int, int] = (EVAL_YEARS, N_SEASONS, N_LEADS)
EVAL_SEED_CUBE_SHAPE: Tuple[int, int, int, int] = (
    len(SEEDS),
    EVAL_YEARS,
    N_SEASONS,
    N_LEADS,
)

EXPECTED_COVERAGE_THRESHOLDS: Dict[str, int] = {
    "min_lead_wins": 20,
    "min_season_wins": 11,
    "min_cell_wins": 212,
}
EXPECTED_BLOCK_LENGTH: int = 3
EXPECTED_DONOR_YEAR_SHIFT: int = 17
EXPECTED_PERTURB_DELTA: float = 0.2
EXPECTED_NUM_REGIONS: int = 8

CORE_CODE_RELPATHS: Tuple[str, ...] = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
)
SELECTION_CODE_RELPATHS: Tuple[str, ...] = CORE_CODE_RELPATHS + ("ocean/select.py",)
ARCHIVE_ARRAY_KEYS: Tuple[str, ...] = ("fields", "labels", "wet", "lat", "lon")
PRE_CHECKPOINTS: Tuple[Tuple[str, str], ...] = tuple(
    (str(ep), f"pre{ep:02d}.pt") for ep in EPOCHS
)

EXPECTED_TRAIN_CONFIG: Dict[str, Any] = {
    "months": 3,
    "pre_epochs": 12,
    "pre_checkpoints": [4, 8, 12],
    "ft_steps": [0, 24, 72, 144, 240],
    "batch_size": 32,
    "pre_lr": 0.0004,
    "ft_lr": 0.0001,
    "weight_decay": 0.001,
    "grad_clip": 1.0,
    "cmip5_train_range": [2, 141],
    "soda_dev_train_range": [2, 72],
    "soda_dev_val_range": [77, 100],
    "soda_refit_range": [2, 100],
}

OUTPUT_FILENAMES: Tuple[str, ...] = ("audit.json", "models.csv", "regions.csv")

MODELS_CSV_COLUMNS: Tuple[str, ...] = (
    "model",
    "is_primary",
    "n_seeds",
    "selected_epoch",
    "selected_step",
    "dev_mean_seed_rmse",
    "dev_ensemble_r",
    "dev_ensemble_rmse",
    "dev_long_r",
    "dev_long_rmse",
    "params_total",
    "params_trainable",
    "dev_mean_elapsed_sec",
    "dev_mean_cmip5_sec",
    "dev_mean_soda_sec",
    "refit_mean_elapsed_sec",
    "dev_resumed_seeds",
    "replay_max_abs_err",
    "physical_max_base_error",
)

REGION_METRICS: Tuple[str, ...] = (
    "gather_pairwise_cosine_mean",
    "gather_sample_to_mean_cosine_mean",
    "gather_effective_cells_ratio_mean",
    "write_effective_groups_mean",
    "gather_sum_max_abs_err",
    "write_sum_max_abs_err",
    "dry_max_abs",
)

REGIONS_CSV_COLUMNS: Tuple[str, ...] = (
    "model",
    "metric",
    "n_seeds",
    "n_samples",
    "n_frames",
    "n_groups",
    "n_valid_cells",
    "mean",
    "max_abs_dev",
    "min",
    "max",
)

EXIT_OK: int = 0
EXIT_ERROR: int = 1

_HEX64_LOWER_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX64_ANY_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_TOP_OCEAN_PY_RE = re.compile(r"^ocean/[A-Za-z0-9_.-]+\.py$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_FLOAT_DESCR_RE = re.compile(r"^[<>|=]?f[48]$")
_NPY_MAGIC: bytes = b"\x93NUMPY"
_MAX_NPY_HEADER_BYTES: int = 65536
_METRIC_TOL: float = 1e-12
_DEV_RMSE_MEAN_TOL: float = 1e-7
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)\]]+")
_UNIX_PATH_RE = re.compile(
    r"/(?:home|Users|tmp|var|private|opt|mnt|srv|root|data|runs|scratch|work|lustre|gpfs)/[^\s'\",;)\]]+"
)


class ReleaseError(ValueError):
    """Raised when a run fails pre-release audit or integrity verification."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _clean_float(value: Any, label: str) -> float:
    if not _is_finite_number(value):
        raise ReleaseError(f"Expected finite number for {label}")
    fval = float(value)
    return 0.0 if fval == 0.0 else fval


def _require_nonneg_float(value: Any, label: str) -> float:
    fval = _clean_float(value, label)
    if fval < 0.0:
        raise ReleaseError(f"Expected non-negative finite number for {label}")
    return fval


def _require_int_in_set(value: Any, allowed: Sequence[int], label: str) -> int:
    if not _is_strict_int(value) or value not in allowed:
        raise ReleaseError(f"Invalid integer value for {label}")
    return int(value)


def _require_pos_int(value: Any, label: str) -> int:
    if not _is_strict_int(value) or value < 1:
        raise ReleaseError(f"Expected positive integer for {label}")
    return int(value)


def _require_nonneg_int(value: Any, label: str) -> int:
    if not _is_strict_int(value) or value < 0:
        raise ReleaseError(f"Expected non-negative integer for {label}")
    return int(value)


def _require_int_list(value: Any, expected: Sequence[int], label: str) -> List[int]:
    if (
        not isinstance(value, list)
        or not all(_is_strict_int(item) for item in value)
        or [int(item) for item in value] != list(expected)
    ):
        raise ReleaseError(f"Integer list mismatch for {label}")
    return [int(item) for item in value]


def _require_str_list(value: Any, expected: Sequence[str], label: str) -> List[str]:
    if (
        not isinstance(value, list)
        or not all(isinstance(item, str) for item in value)
        or list(value) != list(expected)
    ):
        raise ReleaseError(f"String list mismatch for {label}")
    return list(value)


def _require_safe_token(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SAFE_TOKEN_RE.fullmatch(value) is None:
        raise ReleaseError(f"Unsafe or invalid identifier token for {label}")
    return value


def _require_hex64(value: Any, label: str, *, allow_upper: bool = False) -> str:
    pat = _HEX64_ANY_RE if allow_upper else _HEX64_LOWER_RE
    if not isinstance(value, str) or pat.fullmatch(value) is None:
        raise ReleaseError(f"Invalid SHA-256 digest for {label}")
    return value.lower()


def _require_close(
    actual: float,
    expected: Any,
    label: str,
    *,
    abs_tol: float = _METRIC_TOL,
) -> float:
    rec = _clean_float(expected, label)
    if not math.isclose(actual, rec, rel_tol=0.0, abs_tol=abs_tol):
        raise ReleaseError(f"Numeric mismatch for {label}")
    return rec


def _check_exact_keys(mapping: Mapping[str, Any], expected: Set[str], label: str) -> None:
    if set(mapping.keys()) != expected:
        raise ReleaseError(f"Key set mismatch in {label}")


def _require_dict(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ReleaseError(f"Expected JSON object for {label}")
    return value


def _require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ReleaseError(f"Missing or non-regular file: {label}")


def _require_regular_dir(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ReleaseError(f"Missing or non-regular directory: {label}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, label: str) -> str:
    _require_regular_file(path, label)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise ReleaseError(f"Failed to read {label}: {type(exc).__name__}") from exc
    return digest.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ReleaseError(f"Non-finite JSON constant rejected: {token}")


def _no_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ReleaseError("Duplicate JSON key rejected")
        obj[key] = val
    return obj


def _load_json_strict(path: Path, label: str) -> Tuple[Dict[str, Any], str]:
    _require_regular_file(path, label)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ReleaseError(f"Failed to read {label}: {type(exc).__name__}") from exc
    file_sha = _sha256_bytes(raw_bytes)
    try:
        parsed = json.loads(
            raw_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_duplicate_keys_hook,
        )
    except ReleaseError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ReleaseError(f"Invalid JSON in {label}") from exc
    if not isinstance(parsed, dict):
        raise ReleaseError(f"JSON root must be an object in {label}")
    return parsed, file_sha


def _canonical_code_digest(code_map: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for rel_key in sorted(code_map):
        hasher.update(f"{rel_key}:{code_map[rel_key]}\n".encode("utf-8"))
    return hasher.hexdigest()


def _validate_train_config(config: Any, label: str) -> Dict[str, Any]:
    cfg = _require_dict(config, f"{label}.config")
    _check_exact_keys(cfg, set(EXPECTED_TRAIN_CONFIG.keys()), f"{label}.config")
    normalized: Dict[str, Any] = {}
    for key, expected in EXPECTED_TRAIN_CONFIG.items():
        val = cfg[key]
        if isinstance(expected, int):
            if not _is_strict_int(val) or val != expected:
                raise ReleaseError(f"config.{key} mismatch in {label}")
            normalized[key] = int(val)
        elif isinstance(expected, float):
            if not _is_finite_number(val) or float(val) != expected:
                raise ReleaseError(f"config.{key} mismatch in {label}")
            normalized[key] = float(val)
        else:
            normalized[key] = _require_int_list(val, expected, f"{label}.config.{key}")
    return normalized


def _validate_data_digest(
    digest_obj: Any,
    label: str,
    *,
    expected_archives: Set[str],
    expected_issue_keys: Set[str],
) -> Dict[str, Any]:
    dd = _require_dict(digest_obj, f"{label}.data_digest")
    _check_exact_keys(dd, {"archives", "issue_counts", "sha256"}, f"{label}.data_digest")

    archives = _require_dict(dd["archives"], f"{label}.data_digest.archives")
    if "GODAS" in archives and "GODAS" not in expected_archives:
        raise ReleaseError(f"Forbidden GODAS archive in {label}.data_digest")
    _check_exact_keys(archives, expected_archives, f"{label}.data_digest.archives")

    norm_archives: Dict[str, Dict[str, Any]] = {}
    for arch_name in sorted(expected_archives):
        arch = _require_dict(
            archives[arch_name], f"{label}.data_digest.archives.{arch_name}"
        )
        _check_exact_keys(
            arch, {"name", "arrays", "sha256"}, f"{label}.data_digest.archives.{arch_name}"
        )
        if arch["name"] != arch_name:
            raise ReleaseError(f"Archive name mismatch in {label}.data_digest")
        arrays = _require_dict(
            arch["arrays"], f"{label}.data_digest.archives.{arch_name}.arrays"
        )
        _check_exact_keys(
            arrays,
            set(ARCHIVE_ARRAY_KEYS),
            f"{label}.data_digest.archives.{arch_name}.arrays",
        )
        arch_hasher = hashlib.sha256()
        arch_hasher.update(f"archive={arch_name}\n".encode("utf-8"))
        norm_arrays: Dict[str, Dict[str, Any]] = {}
        for attr in ARCHIVE_ARRAY_KEYS:
            entry = _require_dict(
                arrays[attr], f"{label}.data_digest.archives.{arch_name}.{attr}"
            )
            _check_exact_keys(
                entry,
                {"shape", "dtype", "sha256"},
                f"{label}.data_digest.archives.{arch_name}.{attr}",
            )
            shape = entry["shape"]
            if (
                not isinstance(shape, list)
                or not shape
                or not all(_is_strict_int(d) and d >= 0 for d in shape)
            ):
                raise ReleaseError(f"Invalid shape in {label}.data_digest.{arch_name}.{attr}")
            dtype = entry["dtype"]
            if not isinstance(dtype, str) or not dtype:
                raise ReleaseError(f"Invalid dtype in {label}.data_digest.{arch_name}.{attr}")
            arr_sha = _require_hex64(
                entry["sha256"], f"{label}.data_digest.{arch_name}.{attr}.sha256"
            )
            shape_clean = [int(d) for d in shape]
            norm_arrays[attr] = {
                "shape": shape_clean,
                "dtype": dtype,
                "sha256": arr_sha,
            }
            arch_hasher.update(f"{attr}:{shape_clean}:{dtype}:{arr_sha}\n".encode("utf-8"))

        arch_sha = _require_hex64(
            arch["sha256"], f"{label}.data_digest.archives.{arch_name}.sha256"
        )
        if arch_sha != arch_hasher.hexdigest():
            raise ReleaseError(f"Archive SHA-256 mismatch in {label}.data_digest")
        norm_archives[arch_name] = {
            "name": arch_name,
            "arrays": norm_arrays,
            "sha256": arch_sha,
        }

    counts = _require_dict(dd["issue_counts"], f"{label}.data_digest.issue_counts")
    _check_exact_keys(counts, expected_issue_keys, f"{label}.data_digest.issue_counts")
    norm_counts: Dict[str, int] = {}
    for key in sorted(expected_issue_keys):
        norm_counts[key] = _require_pos_int(
            counts[key], f"{label}.data_digest.issue_counts.{key}"
        )

    combined = hashlib.sha256()
    for arch_name in sorted(norm_archives):
        combined.update(
            f"archive:{arch_name}:{norm_archives[arch_name]['sha256']}\n".encode("utf-8")
        )
    for key in sorted(norm_counts):
        combined.update(f"issues:{key}:{norm_counts[key]}\n".encode("utf-8"))

    overall_sha = _require_hex64(dd["sha256"], f"{label}.data_digest.sha256")
    if overall_sha != combined.hexdigest():
        raise ReleaseError(f"Combined data_digest SHA-256 mismatch in {label}")

    return {
        "archives": norm_archives,
        "issue_counts": norm_counts,
        "sha256": overall_sha,
    }


def _read_npy_header_from_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    label: str,
) -> Tuple[str, Tuple[int, ...]]:
    """Read only the .npy header metadata inside a zip member without reading payload bytes."""
    try:
        with zf.open(info, "r") as stream:
            magic_ver = stream.read(8)
            if len(magic_ver) != 8 or magic_ver[:6] != _NPY_MAGIC:
                raise ReleaseError(f"Invalid .npy magic in {label}")
            major = magic_ver[6]
            if major == 1:
                len_bytes = stream.read(2)
                if len(len_bytes) != 2:
                    raise ReleaseError(f"Truncated .npy header length in {label}")
                header_len = struct.unpack("<H", len_bytes)[0]
                preamble_len = 10
            elif major in (2, 3):
                len_bytes = stream.read(4)
                if len(len_bytes) != 4:
                    raise ReleaseError(f"Truncated .npy header length in {label}")
                header_len = struct.unpack("<I", len_bytes)[0]
                preamble_len = 12
            else:
                raise ReleaseError(f"Unsupported .npy format version in {label}")

            if header_len <= 0 or header_len > _MAX_NPY_HEADER_BYTES:
                raise ReleaseError(f"Invalid .npy header size in {label}")

            raw_header = stream.read(header_len)
            if len(raw_header) != header_len:
                raise ReleaseError(f"Truncated .npy header bytes in {label}")
    except ReleaseError:
        raise
    except (OSError, EOFError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ReleaseError(f"Failed to read .npy header for {label}") from exc

    encoding = "utf-8" if major == 3 else "latin1"
    try:
        header_text = raw_header.decode(encoding)
        meta = ast.literal_eval(header_text)
    except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
        raise ReleaseError(f"Malformed .npy header dict in {label}") from exc

    if not isinstance(meta, dict) or set(meta.keys()) != {"descr", "fortran_order", "shape"}:
        raise ReleaseError(f"Invalid .npy header keys in {label}")
    if not _is_strict_bool(meta["fortran_order"]):
        raise ReleaseError(f"Invalid fortran_order in .npy header for {label}")
    descr = meta["descr"]
    if not isinstance(descr, str) or _FLOAT_DESCR_RE.fullmatch(descr) is None:
        raise ReleaseError(f"Non-floating dtype in .npy header for {label}")
    shape = meta["shape"]
    if (
        not isinstance(shape, tuple)
        or not all(_is_strict_int(dim) and dim >= 0 for dim in shape)
    ):
        raise ReleaseError(f"Invalid shape in .npy header for {label}")

    itemsize = int(descr[-1])
    n_elems = 1
    for dim in shape:
        n_elems *= int(dim)
    expected_bytes = preamble_len + header_len + n_elems * itemsize
    if info.file_size != expected_bytes:
        raise ReleaseError(f"Member size mismatch in .npy archive for {label}")

    return descr, tuple(int(dim) for dim in shape)


def _inspect_predictions_npz(
    pred_path: Path,
    neural_models: Tuple[str, ...],
) -> Tuple[str, Dict[str, Tuple[int, ...]]]:
    """Stream-hash eval/predictions.npz and validate member names and .npy headers only."""
    pred_sha = _sha256_file(pred_path, "eval/predictions.npz")
    expected_keys: Set[str] = {"truth", HAM_MODEL} | set(neural_models)
    expected_members: Set[str] = {f"{key}.npy" for key in expected_keys}

    shapes: Dict[str, Tuple[int, ...]] = {}
    try:
        with zipfile.ZipFile(str(pred_path), mode="r") as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ReleaseError("Duplicate archive entries in eval/predictions.npz")
            if set(names) != expected_members:
                raise ReleaseError("Unexpected or missing entries in eval/predictions.npz")
            for info in infos:
                if info.is_dir() or "/" in info.filename or "\\" in info.filename:
                    raise ReleaseError("Unsafe archive member in eval/predictions.npz")
                key = info.filename[:-4]
                exp_shape = (
                    EVAL_CUBE_SHAPE if key in ("truth", HAM_MODEL) else EVAL_SEED_CUBE_SHAPE
                )
                _descr, actual_shape = _read_npy_header_from_member(
                    zf, info, f"eval/predictions.npz[{key}]"
                )
                if actual_shape != exp_shape:
                    raise ReleaseError(f"Shape mismatch in eval/predictions.npz[{key}]")
                shapes[key] = actual_shape
    except ReleaseError:
        raise
    except (OSError, zipfile.BadZipFile, EOFError) as exc:
        raise ReleaseError("Invalid ZIP/NPZ archive: eval/predictions.npz") from exc

    return pred_sha, shapes


def _format_float(value: float) -> str:
    clean = _clean_float(value, "csv_float")
    return repr(clean)


def _render_csv_bytes(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _summarize_seed_values(values: Sequence[float], label: str) -> Tuple[float, float, float, float]:
    if not values:
        raise ReleaseError(f"Empty value series for {label}")
    cleaned = [_clean_float(v, label) for v in values]
    mean_v = _clean_float(math.fsum(cleaned) / float(len(cleaned)), f"{label}.mean")
    max_abs_dev = _clean_float(max(abs(v - mean_v) for v in cleaned), f"{label}.max_abs_dev")
    min_v = _clean_float(min(cleaned), f"{label}.min")
    max_v = _clean_float(max(cleaned), f"{label}.max")
    return mean_v, max_abs_dev, min_v, max_v


def _within_effective_size_bound(
    value: float,
    n_items: int,
    sum_err: float,
    *,
    normalize: bool,
    margin: float = 1e-4,
) -> bool:
    """Check 0 <= value <= exp(max_entropy(S, n_items)) / scale with float32 safety margin."""
    if not math.isfinite(value) or value < 0.0:
        return False
    if value == 0.0:
        return True
    s_lo = max(0.0, 1.0 - sum_err)
    s_hi = 1.0 + sum_err
    s_opt = min(s_hi, max(s_lo, float(n_items) / math.e))
    log_n = math.log(float(n_items))
    h_ub = 0.0 if s_opt <= 0.0 else s_opt * (log_n - math.log(s_opt))
    log_val = math.log(value) + (log_n if normalize else 0.0)
    return log_val <= h_ub + margin


def _summarize_optional_mean(
    values: Sequence[Optional[float]],
    label: str,
) -> Optional[float]:
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise ReleaseError(f"Inconsistent presence of {label} across seeds")
    cleaned = [_clean_float(v, label) for v in values]
    return _clean_float(math.fsum(cleaned) / float(len(cleaned)), label)


def _sanitize_error(message: str, sensitive_paths: Sequence[Optional[Path]] = ()) -> str:
    text = str(message)
    roots: List[str] = []
    for item in sensitive_paths:
        if item is None:
            continue
        for raw_str in (str(item), Path(item).as_posix()):
            if len(raw_str) >= 2:
                roots.append(raw_str)
        try:
            resolved = Path(item).resolve()
            for res_str in (str(resolved), resolved.as_posix()):
                if len(res_str) >= 2:
                    roots.append(res_str)
        except OSError:
            pass
    for getter in (Path.home, Path.cwd, lambda: Path(tempfile.gettempdir())):
        try:
            val = getter()
            for raw_str in (str(val), val.as_posix()):
                if len(raw_str) >= 2:
                    roots.append(raw_str)
        except Exception:
            pass
    for root_str in sorted({r for r in roots if r}, key=len, reverse=True):
        text = text.replace(root_str, "<path>")
    text = _WIN_PATH_RE.sub("<path>", text)
    text = _UNIX_PATH_RE.sub("<path>", text)
    if len(text) > 300:
        text = text[:297] + "..."
    return text


def _ensure_out_absent(out_dir: Path) -> None:
    if out_dir.exists() or out_dir.is_symlink():
        raise ReleaseError("Output directory already exists; refusing to overwrite")


def _write_release_bundle(out_dir: Path, files: Mapping[str, bytes]) -> None:
    _ensure_out_absent(out_dir)
    created_dirs: List[Path] = []
    cursor = out_dir
    while not cursor.exists() and not cursor.is_symlink():
        created_dirs.append(cursor)
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent
    if cursor.is_symlink() and not cursor.is_dir():
        raise ReleaseError("Output parent path is an invalid symlink")
    _ensure_out_absent(out_dir)

    out_dir.mkdir(parents=True, exist_ok=False)
    written_files: List[Path] = []
    try:
        for filename, payload in files.items():
            dst = out_dir / filename
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            fd = os.open(str(dst), flags, 0o644)
            try:
                try:
                    handle = os.fdopen(fd, "wb")
                except Exception:
                    os.close(fd)
                    raise
                with handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception:
                try:
                    dst.unlink()
                except OSError:
                    pass
                raise
            written_files.append(dst)
    except Exception:
        for fp in reversed(written_files):
            try:
                fp.unlink()
            except OSError:
                pass
        for dp in created_dirs:
            try:
                dp.rmdir()
            except OSError:
                pass
        raise


def _verify_reviews(
    run_root: Path,
) -> Tuple[
    str,
    bool,
    Tuple[str, ...],
    Tuple[str, ...],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
]:
    rev_sel, _ = _load_json_strict(run_root / "review" / "selection.json", "review/selection.json")
    rev_fin, _ = _load_json_strict(run_root / "review" / "final.json", "review/final.json")
    rev_scr, _ = _load_json_strict(run_root / "review" / "scores.json", "review/scores.json")
    rev_phy, _ = _load_json_strict(run_root / "review" / "physics.json", "review/physics.json")

    if rev_sel.get("passed") is not True or rev_sel.get("status") != "passed":
        raise ReleaseError("review/selection.json did not pass")
    if rev_sel.get("stage") != "selection":
        raise ReleaseError("review/selection.json stage mismatch")
    if rev_sel.get("godas_accessed") is not False:
        raise ReleaseError("review/selection.json reports forbidden GODAS access")

    if rev_fin.get("passed") is not True or rev_fin.get("status") != "passed":
        raise ReleaseError("review/final.json did not pass")
    if rev_fin.get("stage") != "final":
        raise ReleaseError("review/final.json stage mismatch")
    if rev_fin.get("godas_accessed") is not True:
        raise ReleaseError("review/final.json godas_accessed flag invalid")

    if rev_scr.get("pass") is not True:
        raise ReleaseError("review/scores.json did not pass")
    if rev_scr.get("nonfinite_error") is not False:
        raise ReleaseError("review/scores.json reports nonfinite error")
    scr_total = _require_pos_int(rev_scr.get("checks_total"), "review/scores.json.checks_total")
    scr_passed = _require_nonneg_int(rev_scr.get("checks_passed"), "review/scores.json.checks_passed")
    if _require_nonneg_int(rev_scr.get("checks_failed"), "review/scores.json.checks_failed") != 0:
        raise ReleaseError("review/scores.json has failed checks")
    if scr_passed != scr_total:
        raise ReleaseError("review/scores.json checks_passed does not equal checks_total")

    if rev_phy.get("pass") is not True:
        raise ReleaseError("review/physics.json did not pass")
    if rev_phy.get("nonfinite_error") is not False:
        raise ReleaseError("review/physics.json reports nonfinite error")
    phy_counts = _require_dict(rev_phy.get("counts"), "review/physics.json.counts")
    phy_total = _require_pos_int(phy_counts.get("total"), "review/physics.json.counts.total")
    phy_passed = _require_nonneg_int(phy_counts.get("passed"), "review/physics.json.counts.passed")
    if _require_nonneg_int(phy_counts.get("failed"), "review/physics.json.counts.failed") != 0:
        raise ReleaseError("review/physics.json has failed checks")
    if phy_passed != phy_total:
        raise ReleaseError("review/physics.json counts.passed does not equal counts.total")

    primary = rev_sel.get("primary")
    if not isinstance(primary, str) or primary not in ABC_MODELS:
        raise ReleaseError("Invalid primary model in review/selection.json")
    static_required = rev_sel.get("static_required")
    if not _is_strict_bool(static_required):
        raise ReleaseError("Invalid static_required in review/selection.json")

    neural_models: Tuple[str, ...] = (
        BASE_MODELS + (STATIC_MODEL,) if static_required else BASE_MODELS
    )
    scored_models: Tuple[str, ...] = neural_models + (HAM_MODEL,)

    for label, report in (
        ("review/final.json", rev_fin),
        ("review/scores.json", rev_scr),
        ("review/physics.json", rev_phy),
    ):
        if report.get("primary") != primary:
            raise ReleaseError(f"primary mismatch in {label}")
        if report.get("static_required") is not static_required:
            raise ReleaseError(f"static_required mismatch in {label}")

    _require_str_list(rev_sel.get("models"), neural_models, "review/selection.json.models")
    _require_str_list(rev_fin.get("models"), neural_models, "review/final.json.models")
    _require_str_list(rev_scr.get("models"), scored_models, "review/scores.json.models")
    _require_str_list(rev_phy.get("models"), scored_models, "review/physics.json.models")

    _require_int_list(rev_sel.get("seeds"), SEEDS, "review/selection.json.seeds")
    _require_int_list(rev_fin.get("seeds"), SEEDS, "review/final.json.seeds")
    _require_int_list(rev_phy.get("seeds"), SEEDS, "review/physics.json.seeds")

    if _require_int_in_set(rev_sel.get("months"), (MONTHS_FIXED,), "review/selection.json.months") != MONTHS_FIXED:
        raise ReleaseError("review/selection.json months mismatch")
    if _require_int_in_set(rev_fin.get("months"), (MONTHS_FIXED,), "review/final.json.months") != MONTHS_FIXED:
        raise ReleaseError("review/final.json months mismatch")
    _require_int_list(rev_sel.get("epochs"), EPOCHS, "review/selection.json.epochs")
    _require_int_list(rev_sel.get("steps"), STEPS, "review/selection.json.steps")

    return (
        primary,
        static_required,
        neural_models,
        scored_models,
        rev_sel,
        rev_fin,
        rev_scr,
        rev_phy,
    )


def _verify_selection_and_freeze(
    run_root: Path,
    primary: str,
    static_required: bool,
    neural_models: Tuple[str, ...],
    rev_sel: Mapping[str, Any],
    rev_fin: Mapping[str, Any],
) -> Dict[str, Any]:
    selection, sel_sha = _load_json_strict(run_root / "selection.json", "selection.json")
    freeze, freeze_sha = _load_json_strict(run_root / "freeze.json", "freeze.json")
    eval_summary, _ = _load_json_strict(run_root / "eval" / "summary.json", "eval/summary.json")

    if not static_required:
        need_static = run_root / "need_static.json"
        if need_static.exists() or need_static.is_symlink():
            raise ReleaseError("Contradictory need_static.json present while static_required is False")

    for label, obj in (
        ("selection.json", selection),
        ("freeze.json", freeze),
        ("eval/summary.json", eval_summary),
    ):
        if obj.get("primary") != primary:
            raise ReleaseError(f"primary mismatch in {label}")
        if obj.get("static_required") is not static_required:
            raise ReleaseError(f"static_required mismatch in {label}")
        _require_str_list(obj.get("models"), neural_models, f"{label}.models")
        _require_int_list(obj.get("seeds"), SEEDS, f"{label}.seeds")

    _require_int_list(selection.get("epochs"), EPOCHS, "selection.json.epochs")
    _require_int_list(selection.get("steps"), STEPS, "selection.json.steps")
    if _require_int_in_set(freeze.get("version"), (FREEZE_VERSION,), "freeze.json.version") != FREEZE_VERSION:
        raise ReleaseError("Unsupported freeze.json version")

    sel_gate = _require_dict(selection.get("static_gate"), "selection.json.static_gate")
    rev_sel_gate = _require_dict(rev_sel.get("static_gate"), "review/selection.json.static_gate")
    if sel_gate.get("triggered") is not static_required:
        raise ReleaseError("selection.json static_gate.triggered mismatch")
    if rev_sel_gate.get("triggered") is not static_required:
        raise ReleaseError("review/selection.json static_gate.triggered mismatch")

    truth_sha = _require_hex64(selection.get("truth_sha256"), "selection.json.truth_sha256")
    sel_digests = _require_dict(selection.get("digests"), "selection.json.digests")
    dev_summary_sha_sel = _require_hex64(
        sel_digests.get("dev_summary_csv"), "selection.json.digests.dev_summary_csv"
    )
    actual_dev_summary_sha = _sha256_file(run_root / "dev_summary.csv", "dev_summary.csv")
    if actual_dev_summary_sha != dev_summary_sha_sel:
        raise ReleaseError("dev_summary.csv SHA-256 mismatch against selection.json")

    frz_sel_ref = _require_dict(freeze.get("selection"), "freeze.json.selection")
    if frz_sel_ref.get("path") != "selection.json":
        raise ReleaseError("freeze.json selection.path mismatch")
    if _require_hex64(frz_sel_ref.get("sha256"), "freeze.json.selection.sha256") != sel_sha:
        raise ReleaseError("freeze.json selection.sha256 mismatch")

    frz_ds_ref = _require_dict(freeze.get("dev_summary"), "freeze.json.dev_summary")
    if frz_ds_ref.get("path") != "dev_summary.csv":
        raise ReleaseError("freeze.json dev_summary.path mismatch")
    if _require_hex64(frz_ds_ref.get("sha256"), "freeze.json.dev_summary.sha256") != actual_dev_summary_sha:
        raise ReleaseError("freeze.json dev_summary.sha256 mismatch")

    sel_code_raw = _require_dict(sel_digests.get("code"), "selection.json.digests.code")
    _check_exact_keys(sel_code_raw, set(SELECTION_CODE_RELPATHS), "selection.json.digests.code")
    sel_code_map = {
        k: _require_hex64(sel_code_raw[k], f"selection.json.digests.code.{k}")
        for k in SELECTION_CODE_RELPATHS
    }
    core_code_map = {k: sel_code_map[k] for k in CORE_CODE_RELPATHS}
    core_code_digest = _canonical_code_digest(core_code_map)
    if (
        _require_hex64(sel_digests.get("code_digest"), "selection.json.digests.code_digest")
        != core_code_digest
    ):
        raise ReleaseError("selection.json code_digest mismatch")

    frz_code_raw = _require_dict(freeze.get("code"), "freeze.json.code")
    if not frz_code_raw:
        raise ReleaseError("freeze.json code mapping must be non-empty")
    frz_code_map: Dict[str, str] = {}
    for rel_key, raw_sha in frz_code_raw.items():
        if not isinstance(rel_key, str) or _TOP_OCEAN_PY_RE.fullmatch(rel_key) is None:
            raise ReleaseError("Invalid source key in freeze.json code")
        frz_code_map[rel_key] = _require_hex64(raw_sha, f"freeze.json.code.{rel_key}")
    for rel_key, expected_sha in sel_code_map.items():
        if frz_code_map.get(rel_key) != expected_sha:
            raise ReleaseError("freeze.json code does not match selection.json code digests")
    freeze_code_digest = _canonical_code_digest(frz_code_map)

    dev_data_digest = _validate_data_digest(
        sel_digests.get("data"),
        "selection.json",
        expected_archives={"CMIP5", "SODA"},
        expected_issue_keys={"cmip5_train", "soda_dev_train", "soda_dev_val"},
    )

    sel_dev_digests_raw = _require_dict(sel_digests.get("dev"), "selection.json.digests.dev")
    expected_dev_keys: Set[str] = set()
    for model in neural_models:
        for seed in SEEDS:
            prefix = f"dev/{model}/{seed}"
            expected_dev_keys.add(f"{prefix}/done.json")
            expected_dev_keys.add(f"{prefix}/dev.npz")
            for _, pt_name in PRE_CHECKPOINTS:
                expected_dev_keys.add(f"{prefix}/{pt_name}")
    _check_exact_keys(sel_dev_digests_raw, expected_dev_keys, "selection.json.digests.dev")
    sel_dev_digests = {
        k: _require_hex64(sel_dev_digests_raw[k], f"selection.json.digests.dev.{k}")
        for k in expected_dev_keys
    }

    rev_sel_dig = _require_dict(rev_sel.get("digests"), "review/selection.json.digests")
    if _require_hex64(rev_sel_dig.get("selection_sha256"), "review/selection.json.digests.selection_sha256") != sel_sha:
        raise ReleaseError("review/selection.json selection_sha256 mismatch")
    if _require_hex64(rev_sel_dig.get("truth_sha256"), "review/selection.json.digests.truth_sha256") != truth_sha:
        raise ReleaseError("review/selection.json truth_sha256 mismatch")
    if _require_hex64(rev_sel_dig.get("dev_summary_csv_sha256"), "review/selection.json.digests.dev_summary_csv_sha256") != actual_dev_summary_sha:
        raise ReleaseError("review/selection.json dev_summary_csv_sha256 mismatch")
    if _require_hex64(rev_sel_dig.get("code_digest"), "review/selection.json.digests.code_digest") != core_code_digest:
        raise ReleaseError("review/selection.json code_digest mismatch")
    if _require_hex64(rev_sel_dig.get("data_digest_sha256"), "review/selection.json.digests.data_digest_sha256") != dev_data_digest["sha256"]:
        raise ReleaseError("review/selection.json data_digest_sha256 mismatch")
    if "dev_files_verified" in rev_sel_dig:
        if _require_pos_int(rev_sel_dig["dev_files_verified"], "review/selection.json.digests.dev_files_verified") != len(expected_dev_keys):
            raise ReleaseError("review/selection.json dev_files_verified count mismatch")

    rev_fin_dig = _require_dict(rev_fin.get("digests"), "review/final.json.digests")
    if _require_hex64(rev_fin_dig.get("selection_sha256"), "review/final.json.digests.selection_sha256") != sel_sha:
        raise ReleaseError("review/final.json selection_sha256 mismatch")
    if _require_hex64(rev_fin_dig.get("freeze_sha256"), "review/final.json.digests.freeze_sha256") != freeze_sha:
        raise ReleaseError("review/final.json freeze_sha256 mismatch")
    if _require_hex64(rev_fin_dig.get("dev_summary_csv_sha256"), "review/final.json.digests.dev_summary_csv_sha256") != actual_dev_summary_sha:
        raise ReleaseError("review/final.json dev_summary_csv_sha256 mismatch")
    if _require_hex64(rev_fin_dig.get("code_digest"), "review/final.json.digests.code_digest") != core_code_digest:
        raise ReleaseError("review/final.json code_digest mismatch")
    if _require_hex64(rev_fin_dig.get("data_digest_sha256"), "review/final.json.digests.data_digest_sha256") != dev_data_digest["sha256"]:
        raise ReleaseError("review/final.json data_digest_sha256 mismatch")
    if _require_pos_int(rev_fin_dig.get("freeze_code_files_verified"), "review/final.json.digests.freeze_code_files_verified") != len(frz_code_map):
        raise ReleaseError("review/final.json freeze_code_files_verified count mismatch")
    if "dev_files_verified" in rev_fin_dig:
        if _require_pos_int(rev_fin_dig["dev_files_verified"], "review/final.json.digests.dev_files_verified") != len(expected_dev_keys):
            raise ReleaseError("review/final.json dev_files_verified count mismatch")

    unfrozen_raw = rev_fin.get("unfrozen_package_files")
    if not isinstance(unfrozen_raw, list) or not all(isinstance(x, str) for x in unfrozen_raw):
        raise ReleaseError("review/final.json unfrozen_package_files must be a list of strings")
    if "unfrozen_package_files" in rev_fin_dig:
        dig_unfrozen = rev_fin_dig["unfrozen_package_files"]
        if not isinstance(dig_unfrozen, list) or list(dig_unfrozen) != list(unfrozen_raw):
            raise ReleaseError("review/final.json unfrozen_package_files mismatch")

    pred_sha, pred_shapes = _inspect_predictions_npz(
        run_root / "eval" / "predictions.npz", neural_models
    )
    if _require_hex64(rev_fin_dig.get("predictions_sha256"), "review/final.json.digests.predictions_sha256") != pred_sha:
        raise ReleaseError("eval/predictions.npz SHA-256 mismatch against review/final.json")

    if eval_summary.get("predictions_path") != "eval/predictions.npz":
        raise ReleaseError("eval/summary.json predictions_path mismatch")
    if _require_hex64(eval_summary.get("predictions_sha256"), "eval/summary.json.predictions_sha256") != pred_sha:
        raise ReleaseError("eval/predictions.npz SHA-256 mismatch against eval/summary.json")
    if eval_summary.get("freeze_path") != "freeze.json":
        raise ReleaseError("eval/summary.json freeze_path mismatch")
    if _require_hex64(eval_summary.get("freeze_sha256"), "eval/summary.json.freeze_sha256") != freeze_sha:
        raise ReleaseError("freeze.json SHA-256 mismatch against eval/summary.json")

    es_shapes = _require_dict(eval_summary.get("shapes"), "eval/summary.json.shapes")
    _check_exact_keys(es_shapes, set(pred_shapes.keys()), "eval/summary.json.shapes")
    for key, exp_shape in pred_shapes.items():
        _require_int_list(es_shapes[key], exp_shape, f"eval/summary.json.shapes.{key}")

    ham_check = _require_dict(eval_summary.get("ham_check"), "eval/summary.json.ham_check")
    if ham_check.get("passed") is not True:
        raise ReleaseError("eval/summary.json ham_check.passed is not True")

    sel_chosen = _require_dict(selection.get("chosen"), "selection.json.chosen")
    frz_chosen = _require_dict(freeze.get("chosen"), "freeze.json.chosen")
    rev_chosen = _require_dict(rev_sel.get("chosen"), "review/selection.json.chosen")
    _check_exact_keys(sel_chosen, set(neural_models), "selection.json.chosen")
    _check_exact_keys(frz_chosen, set(neural_models), "freeze.json.chosen")
    _check_exact_keys(rev_chosen, set(neural_models), "review/selection.json.chosen")

    chosen_norm: Dict[str, Dict[str, Any]] = {}
    for model in neural_models:
        sc = _require_dict(sel_chosen[model], f"selection.json.chosen.{model}")
        fc = _require_dict(frz_chosen[model], f"freeze.json.chosen.{model}")
        rc = _require_dict(rev_chosen[model], f"review/selection.json.chosen.{model}")
        ep = _require_int_in_set(sc.get("epoch"), EPOCHS, f"selection.chosen.{model}.epoch")
        st = _require_int_in_set(sc.get("step"), STEPS, f"selection.chosen.{model}.step")
        if _require_int_in_set(fc.get("epoch"), EPOCHS, f"freeze.chosen.{model}.epoch") != ep:
            raise ReleaseError(f"freeze.chosen.{model}.epoch mismatch")
        if _require_int_in_set(fc.get("step"), STEPS, f"freeze.chosen.{model}.step") != st:
            raise ReleaseError(f"freeze.chosen.{model}.step mismatch")
        if _require_int_in_set(rc.get("epoch"), EPOCHS, f"review.chosen.{model}.epoch") != ep:
            raise ReleaseError(f"review.chosen.{model}.epoch mismatch")
        if _require_int_in_set(rc.get("step"), STEPS, f"review.chosen.{model}.step") != st:
            raise ReleaseError(f"review.chosen.{model}.step mismatch")
        rmse_val = _require_nonneg_float(sc.get("rmse"), f"selection.chosen.{model}.rmse")
        _require_close(rmse_val, fc.get("rmse"), f"freeze.chosen.{model}.rmse")
        _require_close(rmse_val, rc.get("rmse"), f"review.chosen.{model}.rmse")
        ens_r = _clean_float(sc.get("ensemble_r"), f"selection.chosen.{model}.ensemble_r")
        ens_rmse = _require_nonneg_float(sc.get("ensemble_rmse"), f"selection.chosen.{model}.ensemble_rmse")
        long_r = _clean_float(sc.get("long_r"), f"selection.chosen.{model}.long_r")
        long_rmse = _require_nonneg_float(sc.get("long_rmse"), f"selection.chosen.{model}.long_rmse")
        _require_close(ens_r, rc.get("ensemble_r"), f"review.chosen.{model}.ensemble_r")
        _require_close(ens_rmse, rc.get("ensemble_rmse"), f"review.chosen.{model}.ensemble_rmse")
        _require_close(long_r, rc.get("long_r"), f"review.chosen.{model}.long_r")
        _require_close(long_rmse, rc.get("long_rmse"), f"review.chosen.{model}.long_rmse")
        chosen_norm[model] = {
            "epoch": ep,
            "step": st,
            "rmse": rmse_val,
            "ensemble_r": ens_r,
            "ensemble_rmse": ens_rmse,
            "long_r": long_r,
            "long_rmse": long_rmse,
        }

    frz_refit = _require_dict(freeze.get("refit"), "freeze.json.refit")
    _check_exact_keys(frz_refit, set(neural_models), "freeze.json.refit")

    return {
        "selection_sha256": sel_sha,
        "freeze_sha256": freeze_sha,
        "predictions_sha256": pred_sha,
        "dev_summary_csv_sha256": actual_dev_summary_sha,
        "truth_sha256": truth_sha,
        "core_code_map": core_code_map,
        "core_code_digest": core_code_digest,
        "freeze_code_digest": freeze_code_digest,
        "freeze_code_files_count": len(frz_code_map),
        "unfrozen_package_files_count": len(unfrozen_raw),
        "dev_data_digest": dev_data_digest,
        "dev_digests": sel_dev_digests,
        "chosen": chosen_norm,
        "freeze_refit": frz_refit,
        "static_gate_triggered": static_required,
    }


def _verify_gate_and_bootstrap(
    run_root: Path,
    primary: str,
    static_required: bool,
    scored_models: Tuple[str, ...],
    rev_scr: Mapping[str, Any],
    rev_phy: Mapping[str, Any],
) -> Dict[str, Any]:
    gate, _ = _load_json_strict(run_root / "scores" / "gate.json", "scores/gate.json")

    if gate.get("primary") != primary:
        raise ReleaseError("scores/gate.json primary mismatch")
    if gate.get("static_required") is not static_required:
        raise ReleaseError("scores/gate.json static_required mismatch")
    _require_str_list(gate.get("models_scored"), scored_models, "scores/gate.json.models_scored")

    coverage_met = gate.get("coverage_met")
    if not _is_strict_bool(coverage_met):
        raise ReleaseError("scores/gate.json coverage_met must be a strict boolean")

    if "advance_authorized" not in gate or gate.get("advance_authorized") is not False:
        raise ReleaseError("scores/gate.json advance_authorized must strictly be False")
    if "advance" in gate and gate.get("advance") is not False:
        raise ReleaseError("scores/gate.json advance flag must strictly be False")

    for key, exp in (
        ("n_years", EVAL_YEARS),
        ("n_seasons", N_SEASONS),
        ("n_leads", N_LEADS),
        ("n_cells", N_CELLS),
    ):
        if _require_pos_int(gate.get(key), f"scores/gate.json.{key}") != exp:
            raise ReleaseError(f"scores/gate.json.{key} mismatch")

    thresholds = _require_dict(gate.get("thresholds"), "scores/gate.json.thresholds")
    for key, exp in EXPECTED_COVERAGE_THRESHOLDS.items():
        if _require_pos_int(thresholds.get(key), f"scores/gate.json.thresholds.{key}") != exp:
            raise ReleaseError(f"scores/gate.json.thresholds.{key} mismatch")

    gate_boot = _require_dict(gate.get("bootstrap"), "scores/gate.json.bootstrap")
    scr_boot = _require_dict(rev_scr.get("bootstrap"), "review/scores.json.bootstrap")
    phy_boot = _require_dict(rev_phy.get("bootstrap"), "review/physics.json.bootstrap")

    gate_n_draws = _require_pos_int(gate_boot.get("n_draws"), "scores/gate.json.bootstrap.n_draws")
    scr_n_draws = _require_pos_int(scr_boot.get("n_draws"), "review/scores.json.bootstrap.n_draws")
    phy_n_boot = _require_pos_int(phy_boot.get("n_boot"), "review/physics.json.bootstrap.n_boot")

    block_len = _require_pos_int(gate_boot.get("block_length"), "scores/gate.json.bootstrap.block_length")
    if block_len != EXPECTED_BLOCK_LENGTH:
        raise ReleaseError("scores/gate.json bootstrap.block_length mismatch")
    if _require_pos_int(scr_boot.get("block_length"), "review/scores.json.bootstrap.block_length") != block_len:
        raise ReleaseError("review/scores.json bootstrap.block_length mismatch")
    if _require_pos_int(phy_boot.get("block_len"), "review/physics.json.bootstrap.block_len") != block_len:
        raise ReleaseError("review/physics.json bootstrap.block_len mismatch")

    boot_seed = _require_nonneg_int(gate_boot.get("seed"), "scores/gate.json.bootstrap.seed")
    if _require_nonneg_int(scr_boot.get("seed"), "review/scores.json.bootstrap.seed") != boot_seed:
        raise ReleaseError("review/scores.json bootstrap.seed mismatch")
    physics_boot_seed = _require_nonneg_int(
        phy_boot.get("seed"), "review/physics.json.bootstrap.seed"
    )

    scores_method = _require_safe_token(scr_boot.get("method"), "review/scores.json.bootstrap.method")
    physics_method = _require_safe_token(phy_boot.get("method"), "review/physics.json.bootstrap.method")

    return {
        "coverage_met": bool(coverage_met),
        "bootstrap": {
            "n_draws": gate_n_draws,
            "scores_n_draws": scr_n_draws,
            "physics_n_boot": phy_n_boot,
            "block_length": block_len,
            "seed": boot_seed,
            "physics_seed": physics_boot_seed,
            "scores_method": scores_method,
            "physics_method": physics_method,
        },
    }


def _collect_dev_refit_and_replay_stats(
    run_root: Path,
    neural_models: Tuple[str, ...],
    meta: Mapping[str, Any],
    rev_fin: Mapping[str, Any],
) -> Tuple[Dict[str, Dict[str, Any]], int]:
    replay = _require_dict(rev_fin.get("replay"), "review/final.json.replay")
    replay_tol = _require_nonneg_float(replay.get("tolerance"), "review/final.json.replay.tolerance")
    if replay_tol <= 0.0:
        raise ReleaseError("review/final.json replay.tolerance must be positive")
    replay_max = _require_nonneg_float(replay.get("max_abs_err"), "review/final.json.replay.max_abs_err")
    if replay_max > replay_tol:
        raise ReleaseError("review/final.json replay.max_abs_err exceeds tolerance")

    expected_states = len(neural_models) * len(SEEDS)
    if _require_pos_int(replay.get("model_seed_states_replayed"), "review/final.json.replay.model_seed_states_replayed") != expected_states:
        raise ReleaseError("review/final.json model_seed_states_replayed mismatch")
    rev_fin_dig = _require_dict(rev_fin.get("digests"), "review/final.json.digests")
    if _require_pos_int(rev_fin_dig.get("refit_states_verified"), "review/final.json.digests.refit_states_verified") != expected_states:
        raise ReleaseError("review/final.json refit_states_verified mismatch")

    by_model = _require_dict(replay.get("by_model"), "review/final.json.replay.by_model")
    _check_exact_keys(by_model, set(neural_models), "review/final.json.replay.by_model")

    expected_seed_keys = {str(s) for s in SEEDS}
    core_code_map: Mapping[str, str] = meta["core_code_map"]
    core_code_digest: str = meta["core_code_digest"]
    dev_data_digest: Mapping[str, Any] = meta["dev_data_digest"]
    dev_soda_archive: Mapping[str, Any] = dev_data_digest["archives"]["SODA"]
    dev_digests: Mapping[str, str] = meta["dev_digests"]
    sel_sha: str = meta["selection_sha256"]
    chosen: Mapping[str, Mapping[str, Any]] = meta["chosen"]
    frz_refit: Mapping[str, Mapping[str, Any]] = meta["freeze_refit"]

    soda_refit_count_ref: Optional[int] = None
    global_replay_max = 0.0
    model_stats: Dict[str, Dict[str, Any]] = {}

    for model in neural_models:
        exp_epoch = int(chosen[model]["epoch"])
        exp_step = int(chosen[model]["step"])
        exp_rmse = float(chosen[model]["rmse"])

        bm_entry = _require_dict(by_model[model], f"review/final.json.replay.by_model.{model}")
        rec_model_err = _require_nonneg_float(
            bm_entry.get("max_abs_err"), f"review/final.json.replay.by_model.{model}.max_abs_err"
        )
        by_seed_err = _require_dict(
            bm_entry.get("by_seed_max_abs_err"),
            f"review/final.json.replay.by_model.{model}.by_seed_max_abs_err",
        )
        _check_exact_keys(
            by_seed_err, expected_seed_keys, f"review/final.json.replay.by_model.{model}.by_seed_max_abs_err"
        )
        seed_errs = [
            _require_nonneg_float(
                by_seed_err[str(s)], f"review/final.json.replay.by_model.{model}.{s}"
            )
            for s in SEEDS
        ]
        computed_model_err = max(seed_errs)
        _require_close(computed_model_err, rec_model_err, f"review/final.json.replay.by_model.{model}.max_abs_err")
        if computed_model_err > replay_tol:
            raise ReleaseError(f"Replay error exceeds tolerance for model {model}")
        global_replay_max = max(global_replay_max, computed_model_err)

        frz_m = _require_dict(frz_refit[model], f"freeze.json.refit.{model}")
        _check_exact_keys(frz_m, expected_seed_keys, f"freeze.json.refit.{model}")

        params_ref: Optional[Tuple[int, int]] = None
        dev_seed_rmses: List[float] = []
        dev_elapsed_list: List[Optional[float]] = []
        dev_cmip5_list: List[Optional[float]] = []
        dev_soda_list: List[Optional[float]] = []
        refit_elapsed_list: List[Optional[float]] = []
        resumed_flags: List[Optional[bool]] = []
        refit_done_shas: Dict[str, str] = {}
        refit_model_shas: Dict[str, str] = {}

        for seed in SEEDS:
            s_key = str(seed)
            frz_entry = _require_dict(frz_m[s_key], f"freeze.json.refit.{model}.{s_key}")
            rel_model = f"refit/{model}/{s_key}/model.pt"
            rel_refit_done = f"refit/{model}/{s_key}/done.json"
            rel_dev_done = f"dev/{model}/{s_key}/done.json"
            rel_dev_npz = f"dev/{model}/{s_key}/dev.npz"
            rel_pre = f"dev/{model}/{s_key}/pre{exp_epoch:02d}.pt"

            if frz_entry.get("model_path") != rel_model or frz_entry.get("done_path") != rel_refit_done:
                raise ReleaseError(f"Unexpected path in freeze.refit.{model}.{s_key}")
            if _require_int_in_set(frz_entry.get("epoch"), EPOCHS, f"freeze.refit.{model}.{s_key}.epoch") != exp_epoch:
                raise ReleaseError(f"freeze.refit.{model}.{s_key}.epoch mismatch")
            if _require_int_in_set(frz_entry.get("step"), STEPS, f"freeze.refit.{model}.{s_key}.step") != exp_step:
                raise ReleaseError(f"freeze.refit.{model}.{s_key}.step mismatch")

            frz_model_sha = _require_hex64(frz_entry.get("model_sha256"), f"freeze.refit.{model}.{s_key}.model_sha256")
            frz_done_sha = _require_hex64(frz_entry.get("done_sha256"), f"freeze.refit.{model}.{s_key}.done_sha256")
            frz_sel_sha = _require_hex64(frz_entry.get("selection_sha256"), f"freeze.refit.{model}.{s_key}.selection_sha256")
            frz_dev_done_sha = _require_hex64(frz_entry.get("dev_done_sha256"), f"freeze.refit.{model}.{s_key}.dev_done_sha256")
            frz_dev_npz_sha = _require_hex64(frz_entry.get("dev_npz_sha256"), f"freeze.refit.{model}.{s_key}.dev_npz_sha256")
            frz_pre_sha = _require_hex64(frz_entry.get("pre_sha256"), f"freeze.refit.{model}.{s_key}.pre_sha256")

            if frz_sel_sha != sel_sha:
                raise ReleaseError(f"freeze.refit.{model}.{s_key}.selection_sha256 mismatch")
            if frz_dev_done_sha != dev_digests[rel_dev_done]:
                raise ReleaseError(f"freeze.refit.{model}.{s_key}.dev_done_sha256 mismatch")
            if frz_dev_npz_sha != dev_digests[rel_dev_npz]:
                raise ReleaseError(f"freeze.refit.{model}.{s_key}.dev_npz_sha256 mismatch")
            if frz_pre_sha != dev_digests[rel_pre]:
                raise ReleaseError(f"freeze.refit.{model}.{s_key}.pre_sha256 mismatch")

            dev_done, actual_dev_done_sha = _load_json_strict(
                run_root / "dev" / model / s_key / "done.json", rel_dev_done
            )
            if actual_dev_done_sha != frz_dev_done_sha:
                raise ReleaseError(f"SHA-256 mismatch for {rel_dev_done}")
            if dev_done.get("stage") != "develop" or dev_done.get("model") != model:
                raise ReleaseError(f"Identity mismatch in {rel_dev_done}")
            if _require_int_in_set(dev_done.get("seed"), (seed,), f"{rel_dev_done}.seed") != seed:
                raise ReleaseError(f"Seed mismatch in {rel_dev_done}")
            _validate_train_config(dev_done.get("config"), rel_dev_done)
            _require_int_list(dev_done.get("pred_shape"), DEV_PRED_SHAPE, f"{rel_dev_done}.pred_shape")
            _require_int_list(dev_done.get("truth_shape"), DEV_CUBE_SHAPE, f"{rel_dev_done}.truth_shape")

            dev_cs = _require_dict(dev_done.get("code_sha256"), f"{rel_dev_done}.code_sha256")
            _check_exact_keys(dev_cs, set(CORE_CODE_RELPATHS), f"{rel_dev_done}.code_sha256")
            if {k: _require_hex64(dev_cs[k], f"{rel_dev_done}.code_sha256.{k}") for k in CORE_CODE_RELPATHS} != dict(core_code_map):
                raise ReleaseError(f"code_sha256 mismatch in {rel_dev_done}")
            if _require_hex64(dev_done.get("code_digest"), f"{rel_dev_done}.code_digest") != core_code_digest:
                raise ReleaseError(f"code_digest mismatch in {rel_dev_done}")

            dev_dd = _validate_data_digest(
                dev_done.get("data_digest"),
                rel_dev_done,
                expected_archives={"CMIP5", "SODA"},
                expected_issue_keys={"cmip5_train", "soda_dev_train", "soda_dev_val"},
            )
            if dev_dd != dict(dev_data_digest):
                raise ReleaseError(f"data_digest mismatch in {rel_dev_done}")

            if _require_hex64(dev_done.get("sha256"), f"{rel_dev_done}.sha256") != frz_dev_npz_sha:
                raise ReleaseError(f"dev.npz sha256 mismatch in {rel_dev_done}")
            dev_pre = _require_dict(dev_done.get("pre_sha256"), f"{rel_dev_done}.pre_sha256")
            _check_exact_keys(dev_pre, {str(ep) for ep in EPOCHS}, f"{rel_dev_done}.pre_sha256")
            for ep_key, pt_name in PRE_CHECKPOINTS:
                ep_sha = _require_hex64(dev_pre[ep_key], f"{rel_dev_done}.pre_sha256.{ep_key}")
                if ep_sha != dev_digests[f"dev/{model}/{s_key}/{pt_name}"]:
                    raise ReleaseError(f"pre checkpoint digest mismatch in {rel_dev_done}")
            if dev_pre[str(exp_epoch)] != frz_pre_sha:
                raise ReleaseError(f"Selected pre checkpoint digest mismatch in {rel_dev_done}")

            p_total = _require_pos_int(dev_done.get("params_total"), f"{rel_dev_done}.params_total")
            p_train = _require_pos_int(dev_done.get("params_trainable"), f"{rel_dev_done}.params_trainable")
            if p_train > p_total:
                raise ReleaseError(f"params_trainable > params_total in {rel_dev_done}")
            if params_ref is None:
                params_ref = (p_total, p_train)
            elif (p_total, p_train) != params_ref:
                raise ReleaseError(f"Parameter count mismatch across seeds for model {model}")

            dev_rmse_tbl = _require_dict(dev_done.get("dev_rmse"), f"{rel_dev_done}.dev_rmse")
            ep_row = _require_dict(dev_rmse_tbl.get(str(exp_epoch)), f"{rel_dev_done}.dev_rmse.{exp_epoch}")
            dev_seed_rmses.append(
                _require_nonneg_float(ep_row.get(str(exp_step)), f"{rel_dev_done}.dev_rmse.{exp_epoch}.{exp_step}")
            )
            for field_name, target_list in (
                ("elapsed_sec", dev_elapsed_list),
                ("cmip5_sec", dev_cmip5_list),
                ("soda_sec", dev_soda_list),
            ):
                if field_name in dev_done:
                    target_list.append(
                        _require_nonneg_float(dev_done[field_name], f"{rel_dev_done}.{field_name}")
                    )
                else:
                    target_list.append(None)
            if "resumed" in dev_done:
                if not _is_strict_bool(dev_done["resumed"]):
                    raise ReleaseError(f"Invalid resumed flag in {rel_dev_done}")
                resumed_flags.append(bool(dev_done["resumed"]))
            else:
                resumed_flags.append(None)

            refit_done, actual_refit_done_sha = _load_json_strict(
                run_root / "refit" / model / s_key / "done.json", rel_refit_done
            )
            if actual_refit_done_sha != frz_done_sha:
                raise ReleaseError(f"SHA-256 mismatch for {rel_refit_done}")
            if refit_done.get("stage") != "refit" or refit_done.get("model") != model:
                raise ReleaseError(f"Identity mismatch in {rel_refit_done}")
            if _require_int_in_set(refit_done.get("seed"), (seed,), f"{rel_refit_done}.seed") != seed:
                raise ReleaseError(f"Seed mismatch in {rel_refit_done}")
            if _require_int_in_set(refit_done.get("epoch"), EPOCHS, f"{rel_refit_done}.epoch") != exp_epoch:
                raise ReleaseError(f"Epoch mismatch in {rel_refit_done}")
            if _require_int_in_set(refit_done.get("step"), STEPS, f"{rel_refit_done}.step") != exp_step:
                raise ReleaseError(f"Step mismatch in {rel_refit_done}")
            _validate_train_config(refit_done.get("config"), rel_refit_done)

            for dk, exp_sha in (
                ("sha256", frz_model_sha),
                ("pre_sha256", frz_pre_sha),
                ("selection_sha256", sel_sha),
                ("dev_done_sha256", frz_dev_done_sha),
                ("dev_npz_sha256", frz_dev_npz_sha),
            ):
                if _require_hex64(refit_done.get(dk), f"{rel_refit_done}.{dk}") != exp_sha:
                    raise ReleaseError(f"{dk} mismatch in {rel_refit_done}")

            rf_cs = _require_dict(refit_done.get("code_sha256"), f"{rel_refit_done}.code_sha256")
            _check_exact_keys(rf_cs, set(CORE_CODE_RELPATHS), f"{rel_refit_done}.code_sha256")
            if {k: _require_hex64(rf_cs[k], f"{rel_refit_done}.code_sha256.{k}") for k in CORE_CODE_RELPATHS} != dict(core_code_map):
                raise ReleaseError(f"code_sha256 mismatch in {rel_refit_done}")
            if _require_hex64(refit_done.get("code_digest"), f"{rel_refit_done}.code_digest") != core_code_digest:
                raise ReleaseError(f"code_digest mismatch in {rel_refit_done}")

            rf_dd = _validate_data_digest(
                refit_done.get("data_digest"),
                rel_refit_done,
                expected_archives={"SODA"},
                expected_issue_keys={"soda_refit"},
            )
            if rf_dd["archives"]["SODA"] != dict(dev_soda_archive):
                raise ReleaseError(f"SODA data_digest mismatch in {rel_refit_done}")
            rf_count = int(rf_dd["issue_counts"]["soda_refit"])
            if soda_refit_count_ref is None:
                soda_refit_count_ref = rf_count
            elif rf_count != soda_refit_count_ref:
                raise ReleaseError(f"Inconsistent soda_refit issue count in {rel_refit_done}")

            rf_pt = _require_pos_int(refit_done.get("params_total"), f"{rel_refit_done}.params_total")
            rf_ptr = _require_pos_int(refit_done.get("params_trainable"), f"{rel_refit_done}.params_trainable")
            if (rf_pt, rf_ptr) != params_ref:
                raise ReleaseError(f"Parameter count mismatch between dev and refit for {model}")

            if "elapsed_sec" in refit_done:
                refit_elapsed_list.append(
                    _require_nonneg_float(refit_done["elapsed_sec"], f"{rel_refit_done}.elapsed_sec")
                )
            else:
                refit_elapsed_list.append(None)
            refit_done_shas[s_key] = actual_refit_done_sha
            refit_model_shas[s_key] = frz_model_sha

        assert params_ref is not None
        mean_dev_rmse = math.fsum(dev_seed_rmses) / float(len(SEEDS))
        _require_close(
            mean_dev_rmse,
            exp_rmse,
            f"selection.chosen.{model}.rmse_vs_dev_done",
            abs_tol=_DEV_RMSE_MEAN_TOL,
        )

        if all(flag is None for flag in resumed_flags):
            dev_resumed_seeds: Optional[int] = None
        elif any(flag is None for flag in resumed_flags):
            raise ReleaseError(f"Inconsistent presence of resumed flag across seeds for {model}")
        else:
            dev_resumed_seeds = sum(1 for flag in resumed_flags if flag is True)

        model_stats[model] = {
            "params_total": params_ref[0],
            "params_trainable": params_ref[1],
            "dev_mean_elapsed_sec": _summarize_optional_mean(dev_elapsed_list, f"{model}.dev_elapsed_sec"),
            "dev_mean_cmip5_sec": _summarize_optional_mean(dev_cmip5_list, f"{model}.dev_cmip5_sec"),
            "dev_mean_soda_sec": _summarize_optional_mean(dev_soda_list, f"{model}.dev_soda_sec"),
            "refit_mean_elapsed_sec": _summarize_optional_mean(refit_elapsed_list, f"{model}.refit_elapsed_sec"),
            "dev_resumed_seeds": dev_resumed_seeds,
            "replay_max_abs_err": computed_model_err,
            "refit_done_shas": refit_done_shas,
            "refit_model_shas": refit_model_shas,
        }

    _require_close(global_replay_max, replay_max, "review/final.json.replay.max_abs_err")
    assert soda_refit_count_ref is not None
    return model_stats, soda_refit_count_ref


def _collect_physical_and_region_stats(
    run_root: Path,
    neural_models: Tuple[str, ...],
    meta: Mapping[str, Any],
    model_stats: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[str, float], List[List[str]], Optional[int], int, int]:
    phys_dir = run_root / "physical"
    _require_regular_dir(phys_dir, "physical")
    top_entries = list(phys_dir.iterdir())
    if any(p.is_symlink() or not p.is_dir() for p in top_entries):
        raise ReleaseError("Unexpected non-directory or symlink entry in physical/")
    if {p.name for p in top_entries} != set(neural_models):
        raise ReleaseError("physical/ model subdirectories mismatch")

    expected_files = {f"{s}.npz" for s in SEEDS} | {f"{s}.json" for s in SEEDS}
    sel_sha: str = meta["selection_sha256"]
    freeze_sha: str = meta["freeze_sha256"]
    pred_sha: str = meta["predictions_sha256"]
    chosen: Mapping[str, Mapping[str, Any]] = meta["chosen"]

    max_base_by_model: Dict[str, float] = {}
    regions_rows: List[List[str]] = []
    godas_n_issues_ref: Optional[int] = None
    physical_verified = 0
    region_verified = 0

    for model in neural_models:
        mdir = phys_dir / model
        entries = list(mdir.iterdir())
        if any(p.is_symlink() or not p.is_file() for p in entries):
            raise ReleaseError(f"Unexpected non-file or symlink entry in physical/{model}")
        if {p.name for p in entries} != expected_files:
            raise ReleaseError(f"physical/{model}/ file set mismatch")

        exp_epoch = int(chosen[model]["epoch"])
        exp_step = int(chosen[model]["step"])
        base_errs: List[float] = []
        region_shape_ref: Optional[Tuple[int, int, int, int]] = None
        region_metric_values: Dict[str, List[float]] = {k: [] for k in REGION_METRICS}

        for seed in SEEDS:
            s_key = str(seed)
            rel_json = f"physical/{model}/{s_key}.json"
            sidecar, _ = _load_json_strict(mdir / f"{s_key}.json", rel_json)

            if sidecar.get("model") != model:
                raise ReleaseError(f"model mismatch in {rel_json}")
            if _require_int_in_set(sidecar.get("seed"), (seed,), f"{rel_json}.seed") != seed:
                raise ReleaseError(f"seed mismatch in {rel_json}")
            if _require_int_in_set(sidecar.get("epoch"), EPOCHS, f"{rel_json}.epoch") != exp_epoch:
                raise ReleaseError(f"epoch mismatch in {rel_json}")
            if _require_int_in_set(sidecar.get("step"), STEPS, f"{rel_json}.step") != exp_step:
                raise ReleaseError(f"step mismatch in {rel_json}")
            _require_int_list(sidecar.get("shape"), EVAL_CUBE_SHAPE, f"{rel_json}.shape")

            phys_sha = _require_hex64(sidecar.get("sha256"), f"{rel_json}.sha256", allow_upper=True)
            dig = _require_dict(sidecar.get("digests"), f"{rel_json}.digests")
            for dk, exp_sha in (
                ("physical_npz", phys_sha),
                ("selection_json", sel_sha),
                ("freeze_json", freeze_sha),
                ("eval_predictions_npz", pred_sha),
                ("refit_done_json", model_stats[model]["refit_done_shas"][s_key]),
                ("refit_model_pt", model_stats[model]["refit_model_shas"][s_key]),
            ):
                if _require_hex64(dig.get(dk), f"{rel_json}.digests.{dk}", allow_upper=True) != exp_sha:
                    raise ReleaseError(f"{dk} digest mismatch in {rel_json}")

            base_err = _require_nonneg_float(sidecar.get("max_abs_base_error"), f"{rel_json}.max_abs_base_error")
            checks = _require_dict(sidecar.get("checks"), f"{rel_json}.checks")
            if "max_abs_base_error" in checks:
                _require_close(base_err, checks["max_abs_base_error"], f"{rel_json}.checks.max_abs_base_error")
            base_errs.append(base_err)

            seed_n_issues: Optional[int] = None
            if "n_issues" in checks:
                seed_n_issues = _require_pos_int(checks["n_issues"], f"{rel_json}.checks.n_issues")
                if godas_n_issues_ref is None:
                    godas_n_issues_ref = seed_n_issues
                elif seed_n_issues != godas_n_issues_ref:
                    raise ReleaseError(f"Inconsistent checks.n_issues in {rel_json}")

            rw = sidecar.get("region_weights")
            if model in REGION_MODELS:
                rw_dict = _require_dict(rw, f"{rel_json}.region_weights")
                n_samples = _require_pos_int(rw_dict.get("n_samples"), f"{rel_json}.region_weights.n_samples")
                n_frames = _require_pos_int(rw_dict.get("n_frames"), f"{rel_json}.region_weights.n_frames")
                n_groups = _require_pos_int(rw_dict.get("n_groups"), f"{rel_json}.region_weights.n_groups")
                n_valid_cells = _require_pos_int(rw_dict.get("n_valid_cells"), f"{rel_json}.region_weights.n_valid_cells")
                if n_frames != MONTHS_FIXED:
                    raise ReleaseError(f"region_weights.n_frames mismatch in {rel_json}")
                if n_groups != EXPECTED_NUM_REGIONS:
                    raise ReleaseError(f"region_weights.n_groups mismatch in {rel_json}")
                if n_valid_cells < 2:
                    raise ReleaseError(f"region_weights.n_valid_cells invalid in {rel_json}")
                if seed_n_issues is not None and n_samples != seed_n_issues:
                    raise ReleaseError(f"region_weights.n_samples mismatch vs n_issues in {rel_json}")
                shape_tuple = (n_samples, n_frames, n_groups, n_valid_cells)
                if region_shape_ref is None:
                    region_shape_ref = shape_tuple
                elif shape_tuple != region_shape_ref:
                    raise ReleaseError(f"Inconsistent region_weights dimensions across seeds for {model}")

                parsed_rw = {
                    metric_name: _clean_float(
                        rw_dict.get(metric_name), f"{rel_json}.region_weights.{metric_name}"
                    )
                    for metric_name in REGION_METRICS
                }
                for err_key in ("gather_sum_max_abs_err", "write_sum_max_abs_err", "dry_max_abs"):
                    if parsed_rw[err_key] < 0.0:
                        raise ReleaseError(f"Negative error metric {err_key} in {rel_json}")
                for cos_key in ("gather_pairwise_cosine_mean", "gather_sample_to_mean_cosine_mean"):
                    if not (-1.0 - 1e-12 <= parsed_rw[cos_key] <= 1.0 + 1e-12):
                        raise ReleaseError(f"Out-of-range cosine {cos_key} in {rel_json}")
                if not _within_effective_size_bound(
                    parsed_rw["gather_effective_cells_ratio_mean"],
                    n_valid_cells,
                    parsed_rw["gather_sum_max_abs_err"],
                    normalize=True,
                ):
                    raise ReleaseError(
                        f"Out-of-range gather_effective_cells_ratio_mean in {rel_json}"
                    )
                if not _within_effective_size_bound(
                    parsed_rw["write_effective_groups_mean"],
                    n_groups,
                    parsed_rw["write_sum_max_abs_err"],
                    normalize=False,
                ):
                    raise ReleaseError(
                        f"Out-of-range write_effective_groups_mean in {rel_json}"
                    )
                for metric_name in REGION_METRICS:
                    region_metric_values[metric_name].append(parsed_rw[metric_name])
                region_verified += 1
            else:
                if rw is not None:
                    raise ReleaseError(f"Non-null region_weights unexpected for model {model}")

            physical_verified += 1

        max_base_by_model[model] = _clean_float(max(base_errs), f"{model}.physical_max_base_error")

        if model in REGION_MODELS:
            assert region_shape_ref is not None
            n_samples, n_frames, n_groups, n_valid_cells = region_shape_ref
            for metric_name in REGION_METRICS:
                mean_v, max_dev_v, min_v, max_v = _summarize_seed_values(
                    region_metric_values[metric_name], f"regions.{model}.{metric_name}"
                )
                regions_rows.append(
                    [
                        model,
                        metric_name,
                        str(len(SEEDS)),
                        str(n_samples),
                        str(n_frames),
                        str(n_groups),
                        str(n_valid_cells),
                        _format_float(mean_v),
                        _format_float(max_dev_v),
                        _format_float(min_v),
                        _format_float(max_v),
                    ]
                )

    return max_base_by_model, regions_rows, godas_n_issues_ref, physical_verified, region_verified


def _optional_nonneg_float(value: Any, label: str) -> Optional[float]:
    if value is None:
        return None
    return _require_nonneg_float(value, label)


def build_release(
    root: Union[Path, str],
    out: Union[Path, str],
) -> Dict[str, Any]:
    """Verify audited artifacts under root and emit audit.json, models.csv, regions.csv into out."""
    run_root = Path(root)
    out_dir = Path(out)
    _require_regular_dir(run_root, "run root")
    _ensure_out_absent(out_dir)

    (
        primary,
        static_required,
        neural_models,
        scored_models,
        rev_sel,
        rev_fin,
        rev_scr,
        rev_phy,
    ) = _verify_reviews(run_root)

    meta = _verify_selection_and_freeze(
        run_root, primary, static_required, neural_models, rev_sel, rev_fin
    )

    gate_info = _verify_gate_and_bootstrap(
        run_root, primary, static_required, scored_models, rev_scr, rev_phy
    )

    model_stats, soda_refit_count = _collect_dev_refit_and_replay_stats(
        run_root, neural_models, meta, rev_fin
    )

    max_base_by_model, regions_rows, godas_n_issues, physical_verified, region_verified = (
        _collect_physical_and_region_stats(run_root, neural_models, meta, model_stats)
    )

    replay = _require_dict(rev_fin.get("replay"), "review/final.json.replay")
    labels = _require_dict(rev_fin.get("labels"), "review/final.json.labels")
    fin_checks = _require_dict(rev_fin.get("checks"), "review/final.json.checks")
    sel_counts = _require_dict(rev_sel.get("counts"), "review/selection.json.counts")
    phy_counts = _require_dict(rev_phy.get("counts"), "review/physics.json.counts")
    dev_issue_counts = meta["dev_data_digest"]["issue_counts"]

    # Build strict whitelisted models.csv rows
    models_rows: List[List[str]] = []
    for model in neural_models:
        ch = meta["chosen"][model]
        st = model_stats[model]
        resumed_val = st["dev_resumed_seeds"]
        models_rows.append(
            [
                model,
                "true" if model == primary else "false",
                str(len(SEEDS)),
                str(int(ch["epoch"])),
                str(int(ch["step"])),
                _format_float(ch["rmse"]),
                _format_float(ch["ensemble_r"]),
                _format_float(ch["ensemble_rmse"]),
                _format_float(ch["long_r"]),
                _format_float(ch["long_rmse"]),
                str(int(st["params_total"])),
                str(int(st["params_trainable"])),
                "" if st["dev_mean_elapsed_sec"] is None else _format_float(st["dev_mean_elapsed_sec"]),
                "" if st["dev_mean_cmip5_sec"] is None else _format_float(st["dev_mean_cmip5_sec"]),
                "" if st["dev_mean_soda_sec"] is None else _format_float(st["dev_mean_soda_sec"]),
                "" if st["refit_mean_elapsed_sec"] is None else _format_float(st["refit_mean_elapsed_sec"]),
                "" if resumed_val is None else str(int(resumed_val)),
                _format_float(st["replay_max_abs_err"]),
                _format_float(max_base_by_model[model]),
            ]
        )

    audit_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "reviews": {
            "selection_passed": True,
            "final_passed": True,
            "scores_pass": True,
            "physics_pass": True,
        },
        "primary": primary,
        "static_required": bool(static_required),
        "static_gate_triggered": bool(meta["static_gate_triggered"]),
        "models": list(neural_models),
        "models_scored": list(scored_models),
        "seeds": list(SEEDS),
        "coverage_met": bool(gate_info["coverage_met"]),
        "advance_authorized": False,
        "max_errors": {
            "replay_max_abs_err": _require_nonneg_float(
                replay.get("max_abs_err"), "review/final.json.replay.max_abs_err"
            ),
            "godas_truth_max_abs_err": _require_nonneg_float(
                labels.get("godas_truth_max_abs_err"), "review/final.json.labels.godas_truth_max_abs_err"
            ),
            "ham_gdat_max_abs_err": _require_nonneg_float(
                labels.get("ham_gdat_max_abs_err"), "review/final.json.labels.ham_gdat_max_abs_err"
            ),
            "ham_scores_max_abs_diff": _optional_nonneg_float(
                labels.get("ham_scores_max_abs_diff"), "review/final.json.labels.ham_scores_max_abs_diff"
            ),
            "ham_rmse_max_abs_diff": _optional_nonneg_float(
                labels.get("ham_rmse_max_abs_diff"), "review/final.json.labels.ham_rmse_max_abs_diff"
            ),
            "scores_max_error": _require_nonneg_float(
                rev_scr.get("max_error"), "review/scores.json.max_error"
            ),
            "scores_nonfinite_error": False,
            "physics_max_abs_err": _require_nonneg_float(
                rev_phy.get("max_abs_err"), "review/physics.json.max_abs_err"
            ),
            "physics_nonfinite_error": False,
            "physical_max_base_error": _clean_float(
                max(max_base_by_model.values()), "physical_max_base_error"
            ),
        },
        "replay": {
            "model_seed_states_replayed": _require_pos_int(
                replay.get("model_seed_states_replayed"),
                "review/final.json.replay.model_seed_states_replayed",
            ),
            "refit_states_verified": len(neural_models) * len(SEEDS),
            "unique_windows": _require_pos_int(
                replay.get("unique_windows"), "review/final.json.replay.unique_windows"
            ),
            "total_cells_verified": _require_pos_int(
                replay.get("total_cells_verified"), "review/final.json.replay.total_cells_verified"
            ),
            "total_unique_forwards": _require_pos_int(
                replay.get("total_unique_forwards"), "review/final.json.replay.total_unique_forwards"
            ),
            "tolerance": _require_nonneg_float(
                replay.get("tolerance"), "review/final.json.replay.tolerance"
            ),
        },
        "checks_counts": {
            "scores_total": _require_pos_int(
                rev_scr.get("checks_total"), "review/scores.json.checks_total"
            ),
            "scores_passed": _require_nonneg_int(
                rev_scr.get("checks_passed"), "review/scores.json.checks_passed"
            ),
            "scores_failed": 0,
            "physics_total": _require_pos_int(
                phy_counts.get("total"), "review/physics.json.counts.total"
            ),
            "physics_passed": _require_nonneg_int(
                phy_counts.get("passed"), "review/physics.json.counts.passed"
            ),
            "physics_failed": 0,
            "physical_artifacts_verified": physical_verified,
            "region_artifacts_verified": region_verified,
        },
        "bootstrap": gate_info["bootstrap"],
        "counts": {
            "input_months": MONTHS_FIXED,
            "issue_counts": {
                "cmip5_train": int(dev_issue_counts["cmip5_train"]),
                "soda_dev_train": int(dev_issue_counts["soda_dev_train"]),
                "soda_dev_val": int(dev_issue_counts["soda_dev_val"]),
                "soda_refit": int(soda_refit_count),
                "godas_eval": godas_n_issues,
            },
            "n_models_neural": len(neural_models),
            "n_models_scored": len(scored_models),
            "n_seeds": len(SEEDS),
            "n_seasons": N_SEASONS,
            "n_leads": N_LEADS,
            "n_cells": N_CELLS,
            "dev_years": DEV_YEARS,
            "eval_years": EVAL_YEARS,
            "dev_points_verified": _require_pos_int(
                sel_counts.get("dev_points_verified"),
                "review/selection.json.counts.dev_points_verified",
            ),
        },
        "time_ranges": {
            "cmip5_train_rows": list(EXPECTED_TRAIN_CONFIG["cmip5_train_range"]),
            "cmip5_train_target_years": "1865-2003",
            "soda_dev_train_rows": list(EXPECTED_TRAIN_CONFIG["soda_dev_train_range"]),
            "soda_dev_train_target_years": "1875-1944",
            "soda_dev_val_rows": list(EXPECTED_TRAIN_CONFIG["soda_dev_val_range"]),
            "soda_dev_val_target_years": "1950-1972",
            "soda_refit_rows": list(EXPECTED_TRAIN_CONFIG["soda_refit_range"]),
            "soda_refit_target_years": "1875-1972",
            "godas_eval_rows": [2, 36],
            "godas_eval_target_years": "1984-2017",
            "holdout_first_target_year": 2018,
        },
        "fixed_method": {
            "input_months": MONTHS_FIXED,
            "lead_range": [LEAD_START, LEAD_END],
            "epochs": list(EPOCHS),
            "steps": list(STEPS),
            "selection_rule": "mean_seed_rmse_264_min_tiebreak_epoch_step_abc",
            "static_gate_rule": "B_13_23_strictly_beats_A_and_C_on_r_and_rmse",
            "coverage_rule": "strict_dual_win_vs_Ham_and_Hu_global_20of22_11of12_212of264",
            "coverage_thresholds": dict(EXPECTED_COVERAGE_THRESHOLDS),
            "godas_replay_source": "frozen_refit_weights_and_raw_godas",
            "donor_year_shift": EXPECTED_DONOR_YEAR_SHIFT,
            "perturbation_delta_t300": EXPECTED_PERTURB_DELTA,
        },
        "code_fingerprints": {
            "core_code_digest": meta["core_code_digest"],
            "freeze_code_digest": meta["freeze_code_digest"],
            "freeze_code_files_count": int(meta["freeze_code_files_count"]),
            "unfrozen_package_files_count": int(meta["unfrozen_package_files_count"]),
            "freeze_code_exact_match": bool(
                fin_checks.get("freeze_code_exact_match") is True
                and meta["unfrozen_package_files_count"] == 0
            ),
        },
        "artifact_digests": {
            "selection_sha256": meta["selection_sha256"],
            "freeze_sha256": meta["freeze_sha256"],
            "predictions_sha256": meta["predictions_sha256"],
            "dev_summary_csv_sha256": meta["dev_summary_csv_sha256"],
            "truth_sha256": meta["truth_sha256"],
            "data_digest_sha256": meta["dev_data_digest"]["sha256"],
        },
    }

    audit_bytes = (
        json.dumps(audit_payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    models_bytes = _render_csv_bytes(MODELS_CSV_COLUMNS, models_rows)
    regions_bytes = _render_csv_bytes(REGIONS_CSV_COLUMNS, regions_rows)

    _write_release_bundle(
        out_dir,
        {
            "audit.json": audit_bytes,
            "models.csv": models_bytes,
            "regions.csv": regions_bytes,
        },
    )
    return audit_payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean.release",
        description="Emit publishable audit.json, models.csv, and regions.csv from a verified run.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Verified private run directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for release files (refuses to overwrite).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m ocean.release --root RUN --out RUN/metadata`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        audit = build_release(args.root, args.out)
    except Exception as exc:
        clean = _sanitize_error(str(exc), sensitive_paths=(args.root, args.out))
        print(f"ocean.release error: {clean}", file=sys.stderr)
        return EXIT_ERROR
    print(
        f"release completed: primary={audit['primary']} "
        f"static_required={audit['static_required']} "
        f"coverage_met={audit['coverage_met']} "
        f"advance_authorized={audit['advance_authorized']}"
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SCHEMA_VERSION",
    "OUTPUT_FILENAMES",
    "MODELS_CSV_COLUMNS",
    "REGIONS_CSV_COLUMNS",
    "REGION_METRICS",
    "ReleaseError",
    "build_release",
    "main",
]
