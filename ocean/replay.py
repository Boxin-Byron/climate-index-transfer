"""Independent selection, freeze, and GODAS replay verification.

Usage:
    python -B -m ocean.replay --root RUN --stage selection
    python -B -m ocean.replay --root RUN --stage final --data data --ham third_party/DL_ENSO --threads 4
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit("Run as module: python -B -m ocean.replay ...")

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import zipfile

if TYPE_CHECKING:
    import numpy as np

BASE_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
ABC_MODELS: Tuple[str, ...] = ("A", "B", "C")
STATIC_MODEL: str = "S"
ALL_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu", "S")

SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
EPOCHS: Tuple[int, ...] = (4, 8, 12)
STEPS: Tuple[int, ...] = (0, 24, 72, 144, 240)
MONTHS_FIXED: int = 3

DEV_YEARS: int = 23
EVAL_YEARS: int = 34
SEASONS: int = 12
LEADS: int = 22
LEAD_START: int = 2
LONG_LEAD_SLICE: slice = slice(11, 22)

DEV_CUBE_SHAPE: Tuple[int, int, int] = (DEV_YEARS, SEASONS, LEADS)
DEV_PRED_SHAPE: Tuple[int, int, int, int, int] = (
    len(EPOCHS),
    len(STEPS),
    DEV_YEARS,
    SEASONS,
    LEADS,
)
EVAL_CUBE_SHAPE: Tuple[int, int, int] = (EVAL_YEARS, SEASONS, LEADS)

GRID_LAT: int = 24
GRID_LON: int = 72
RAW_RECORD_MONTHS: int = 36
GODAS_ROWS: int = 36
GODAS_FIRST_TARGET_ROW: int = 2
HAM_TOTAL_YEARS: int = 36
HAM_SLICE_START: int = 2
HAM_FILE_BYTES: int = HAM_TOTAL_YEARS * 4
MAX_ABS_ANOMALY: float = 100.0

GODAS_INPUT_FILENAME: str = "GODAS.input.36mon.1980_2015.nc"
GODAS_LABEL_FILENAME: str = "GODAS.label.12mn_3mv.1982_2017.nc"

FREEZE_VERSION: int = 1
REPLAY_TOL: float = 1e-4
HAM_TOL: float = 1e-6
METRIC_TOL: float = 1e-12
DEV_RMSE_TOL: float = 1e-9
SUMMARY_METRIC_TOL: float = 1e-9
HAM_SCORES_TOL: float = 2e-6
HAM_CROSS_CHECK_TOL: float = 1e-9

EXIT_OK: int = 0
EXIT_ERROR: int = 1

PRE_CHECKPOINTS: Tuple[Tuple[str, str], ...] = tuple(
    (str(epoch), f"pre{epoch:02d}.pt") for epoch in EPOCHS
)
CSV_COLUMNS: Tuple[str, ...] = (
    "model",
    "epoch",
    "step",
    "mean_seed_rmse",
    "ensemble_r",
    "ensemble_rmse",
    "long_r",
    "long_rmse",
    "selected",
)
CORE_CODE_RELPATHS: Tuple[str, ...] = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
)
SELECTION_CODE_RELPATHS: Tuple[str, ...] = CORE_CODE_RELPATHS + ("ocean/select.py",)
REQUIRED_FREEZE_CODE_FILES: Tuple[str, ...] = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
    "ocean/select.py",
    "ocean/evaluate.py",
)
ARCHIVE_ARRAY_KEYS: Tuple[str, ...] = ("fields", "labels", "wet", "lat", "lon")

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
_TRAIN_CONFIG_KEYS: Set[str] = set(EXPECTED_TRAIN_CONFIG.keys())
_DEV_ARCHIVE_KEYS: Set[str] = {"CMIP5", "SODA"}
_DEV_ISSUE_COUNT_KEYS: Set[str] = {"cmip5_train", "soda_dev_train", "soda_dev_val"}
_REFIT_ARCHIVE_KEYS: Set[str] = {"SODA"}
_REFIT_ISSUE_COUNT_KEYS: Set[str] = {"soda_refit"}

_SELECTION_KEYS: Set[str] = {
    "primary",
    "static_required",
    "models",
    "seeds",
    "epochs",
    "steps",
    "chosen",
    "static_gate",
    "truth_sha256",
    "digests",
}
_CHOSEN_DETAIL_KEYS: Set[str] = {
    "epoch",
    "step",
    "rmse",
    "ensemble_r",
    "ensemble_rmse",
    "long_r",
    "long_rmse",
}
_CHOSEN_FREEZE_KEYS: Set[str] = {"epoch", "step", "rmse"}
_STATIC_GATE_KEYS: Set[str] = {"A", "B", "C", "triggered"}
_STATIC_GATE_MODEL_KEYS: Set[str] = {"long_r", "long_rmse"}
_SELECTION_DIGESTS_KEYS: Set[str] = {"dev", "dev_summary_csv", "code", "code_digest", "data"}
_FREEZE_KEYS: Set[str] = {
    "version",
    "primary",
    "static_required",
    "models",
    "seeds",
    "chosen",
    "selection",
    "dev_summary",
    "refit",
    "code",
}
_FREEZE_REF_KEYS: Set[str] = {"path", "sha256"}
_FREEZE_REFIT_ENTRY_KEYS: Set[str] = {
    "epoch",
    "step",
    "model_path",
    "model_sha256",
    "done_path",
    "done_sha256",
    "selection_sha256",
    "dev_done_sha256",
    "dev_npz_sha256",
    "pre_sha256",
}
_EVAL_SUMMARY_KEYS: Set[str] = {
    "predictions_path",
    "predictions_sha256",
    "freeze_path",
    "freeze_sha256",
    "primary",
    "static_required",
    "models",
    "seeds",
    "shapes",
    "ham_check",
    "metrics",
}
_HAM_CHECK_KEYS: Set[str] = {
    "tolerance",
    "max_abs_diff",
    "cells_checked",
    "rmse_tolerance",
    "rmse_max_abs_diff",
    "rmse_cells_checked",
    "passed",
}
_SUMMARY_METRIC_KEYS: Set[str] = {
    "mean_r",
    "mean_rmse",
    "mean_bias",
    "mean_amp_ratio",
    "long_r",
    "long_rmse",
}

_ABC_RANK: Dict[str, int] = {m: i for i, m in enumerate(ABC_MODELS)}
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ASCII_INT_RE = re.compile(r"^[0-9]+$")
_TOP_OCEAN_PY_RE = re.compile(r"^ocean/[A-Za-z0-9_.-]+\.py$")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)\]]+")
_UNIX_PATH_RE = re.compile(
    r"/(?:home|Users|tmp|var|private|opt|mnt|srv|root|data|runs|scratch|work|lustre|gpfs)/[^\s'\",;)\]]+"
)


class ReplayError(ValueError):
    """Raised when independent replay or integrity verification fails."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise ReplayError(f"Invalid SHA-256 digest for {label}")
    return value


def _check_exact_keys(mapping: Mapping[str, Any], expected: Set[str], label: str) -> None:
    actual = set(mapping.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ReplayError(f"Key mismatch in {label} (missing={missing}, extra={extra})")


def _assert_close(
    actual: float,
    recorded: Any,
    label: str,
    tol: float = METRIC_TOL,
    *,
    rel_tol: float = 0.0,
) -> None:
    if not _is_finite_number(recorded):
        raise ReplayError(f"Non-finite or invalid number for {label}")
    rec_f = float(recorded)
    if not math.isfinite(actual):
        raise ReplayError(f"Computed non-finite value for {label}")
    if not math.isclose(actual, rec_f, rel_tol=rel_tol, abs_tol=tol):
        raise ReplayError(
            f"Value mismatch for {label}: actual={actual:.12g}, recorded={rec_f:.12g}, tol={tol:.1e}"
        )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_regular_file(path: Path, label: str, *, non_empty: bool = False) -> None:
    if path.is_symlink():
        raise ReplayError(f"Symlink rejected for {label}")
    if not path.is_file():
        raise ReplayError(f"Missing required file: {label}")
    if non_empty and path.stat().st_size <= 0:
        raise ReplayError(f"Empty required file: {label}")


def _require_regular_dir(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ReplayError(f"Symlink rejected for directory {label}")
    if not path.is_dir():
        raise ReplayError(f"Missing required directory: {label}")


def _sha256_file(path: Path, label: str, *, non_empty: bool = False) -> str:
    _require_regular_file(path, label, non_empty=non_empty)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise ReplayError(f"Failed to read {label}: {type(exc).__name__}") from exc
    return digest.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ReplayError(f"Non-finite JSON constant encountered: {token}")


def _load_json_strict(path: Path, label: str) -> Tuple[Dict[str, Any], str]:
    _require_regular_file(path, label)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ReplayError(f"Failed to read JSON file {label}: {type(exc).__name__}") from exc
    file_sha = _sha256_bytes(raw_bytes)
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    except ReplayError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ReplayError(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ReplayError(f"JSON root must be an object in {label}")
    return parsed, file_sha


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise ReplayError("Refusing to write output through symlink")
    if path.parent.is_symlink():
        raise ReplayError("Refusing to write output inside symlink directory")
    encoded = (json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ReplayError("Refusing to write output inside symlink directory")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _sanitize_message(message: str, sensitive_paths: Sequence[Optional[Path]] = ()) -> str:
    text = str(message)
    roots: List[str] = []
    for item in sensitive_paths:
        if item is None:
            continue
        for raw_str in (str(item), item.as_posix()):
            if "/" in raw_str or "\\" in raw_str or len(raw_str) >= 4:
                roots.append(raw_str)
        try:
            resolved = Path(item).resolve()
            roots.append(str(resolved))
            roots.append(resolved.as_posix())
        except OSError:
            pass
    for getter in (Path.home, Path.cwd):
        try:
            val = getter()
            roots.append(str(val))
            roots.append(val.as_posix())
        except Exception:
            pass
    try:
        tmp_dir = Path(tempfile.gettempdir()).resolve()
        roots.append(str(tmp_dir))
        roots.append(tmp_dir.as_posix())
    except Exception:
        pass
    for root_str in sorted({r for r in roots if r}, key=len, reverse=True):
        text = text.replace(root_str, "<path>")
    text = _WIN_PATH_RE.sub("<path>", text)
    text = _UNIX_PATH_RE.sub("<path>", text)
    if len(text) > 1000:
        text = text[:997] + "..."
    return text


def _safe_relative_path(base_dir: Path, rel_str: Any, label: str) -> Path:
    if not isinstance(rel_str, str) or not rel_str or "\\" in rel_str:
        raise ReplayError(f"Invalid relative path for {label}")
    parts = rel_str.split("/")
    if any(part in ("", ".", "..") or ":" in part for part in parts):
        raise ReplayError(f"Unsafe relative path for {label}")
    cur = base_dir
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ReplayError(f"Symlink rejected in path for {label}")
    base_resolved = base_dir.resolve()
    candidate = cur.resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ReplayError(f"Path traversal rejected for {label}") from exc
    return candidate


def _resolve_package_dir(package_dir: Optional[Path]) -> Path:
    pkg_dir = Path(__file__).resolve().parent if package_dir is None else Path(package_dir)
    if not pkg_dir.is_dir():
        raise ReplayError("Package directory does not exist")
    return pkg_dir


def _collect_package_code_digests(package_dir: Path) -> Dict[str, str]:
    py_files = sorted(
        (p for p in package_dir.iterdir() if p.suffix == ".py" and (p.is_file() or p.is_symlink())),
        key=lambda p: p.name,
    )
    if not py_files:
        raise ReplayError("No Python source files found in package directory")
    return {f"ocean/{p.name}": _sha256_file(p, f"ocean/{p.name}") for p in py_files}


def _canonical_code_digest(code_map: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for rel_key in sorted(code_map):
        hasher.update(f"{rel_key}:{code_map[rel_key]}\n".encode("utf-8"))
    return hasher.hexdigest()


def _verify_code_map_against_disk(
    code_map: Any,
    package_dir: Path,
    label: str,
    *,
    required_keys: Optional[Set[str]] = None,
    exact_keys: Optional[Set[str]] = None,
) -> Dict[str, str]:
    if not isinstance(code_map, dict) or not code_map:
        raise ReplayError(f"{label} must be a non-empty mapping")
    normalized: Dict[str, str] = {}
    for rel_key, raw_sha in code_map.items():
        if not isinstance(rel_key, str) or not rel_key:
            raise ReplayError(f"Invalid key in {label}")
        expected_sha = _validate_sha256(raw_sha, f"{label}[{rel_key}]")
        if rel_key.startswith("ocean/"):
            sub_rel = rel_key[len("ocean/") :]
            target = _safe_relative_path(package_dir, sub_rel, f"{label}[{rel_key}]")
        else:
            target = _safe_relative_path(package_dir.parent, rel_key, f"{label}[{rel_key}]")
        actual_sha = _sha256_file(target, rel_key)
        if actual_sha != expected_sha:
            raise ReplayError(f"Source SHA-256 mismatch for {rel_key} ({label})")
        normalized[rel_key] = expected_sha

    if required_keys is not None:
        missing = sorted(required_keys - set(normalized.keys()))
        if missing:
            raise ReplayError(f"Missing required code digest(s) in {label}: {missing}")
    if exact_keys is not None and set(normalized.keys()) != exact_keys:
        missing = sorted(exact_keys - set(normalized.keys()))
        extra = sorted(set(normalized.keys()) - exact_keys)
        raise ReplayError(
            f"Code digest key mismatch in {label} (missing={missing}, extra={extra})"
        )
    return normalized


def _verify_freeze_code_map(
    raw_freeze_code: Any,
    package_dir: Path,
) -> Tuple[Dict[str, str], List[str]]:
    """Verify required core files and every entry recorded in freeze.code.

    Top-level ocean/*.py files added after freeze (e.g. replay/stats/physics
    consumers) are allowed as regular non-symlink files and returned explicitly
    in sorted order for audit transparency.
    """
    if not isinstance(raw_freeze_code, dict) or not raw_freeze_code:
        raise ReplayError("freeze.code must be a non-empty mapping")

    current_pkg_code = _collect_package_code_digests(package_dir)

    required_set = set(REQUIRED_FREEZE_CODE_FILES)
    missing_required = sorted(required_set - set(raw_freeze_code.keys()))
    if missing_required:
        raise ReplayError(
            f"freeze.code missing required production file(s): {missing_required}"
        )

    verified: Dict[str, str] = {}
    for rel_key, raw_sha in raw_freeze_code.items():
        if not isinstance(rel_key, str) or _TOP_OCEAN_PY_RE.fullmatch(rel_key) is None:
            raise ReplayError(f"Invalid top-level ocean/*.py key in freeze.code: {rel_key!r}")
        if rel_key in ("ocean/.", "ocean/.."):
            raise ReplayError(f"Unsafe key in freeze.code: {rel_key!r}")
        expected_sha = _validate_sha256(raw_sha, f"freeze.code[{rel_key}]")
        sub_name = rel_key[len("ocean/") :]
        target = _safe_relative_path(package_dir, sub_name, f"freeze.code[{rel_key}]")
        actual_sha = _sha256_file(target, rel_key)
        if actual_sha != expected_sha:
            raise ReplayError(f"Source file modified since freeze: {rel_key}")
        if current_pkg_code.get(rel_key) != expected_sha:
            raise ReplayError(f"Source file mismatch against package scan: {rel_key}")
        verified[rel_key] = expected_sha

    unfrozen = sorted(key for key in current_pkg_code if key not in verified)
    return verified, unfrozen


def _validate_train_config(config: Any, label: str) -> Dict[str, Any]:
    if not isinstance(config, dict):
        raise ReplayError(f"Missing or invalid config mapping in {label}")
    _check_exact_keys(config, _TRAIN_CONFIG_KEYS, f"{label}.config")

    normalized: Dict[str, Any] = {}
    for key, expected in EXPECTED_TRAIN_CONFIG.items():
        val = config[key]
        if isinstance(expected, int):
            if not _is_strict_int(val) or val != expected:
                raise ReplayError(
                    f"config.{key} mismatch in {label}: expected {expected!r}, got {val!r}"
                )
            normalized[key] = int(val)
        elif isinstance(expected, float):
            if not _is_finite_number(val) or float(val) != expected:
                raise ReplayError(
                    f"config.{key} mismatch in {label}: expected {expected!r}, got {val!r}"
                )
            normalized[key] = float(val)
        elif isinstance(expected, list):
            if (
                not isinstance(val, list)
                or not all(_is_strict_int(x) for x in val)
                or [int(x) for x in val] != expected
            ):
                raise ReplayError(
                    f"config.{key} mismatch in {label}: expected {expected!r}, got {val!r}"
                )
            normalized[key] = [int(x) for x in val]
    return normalized


def _validate_data_digest(
    digest_obj: Any,
    label: str,
    *,
    expected_archives: Set[str],
    expected_issue_keys: Set[str],
) -> Dict[str, Any]:
    """Strictly validate and cryptographically recompute build_data_digest structure."""
    if not isinstance(digest_obj, dict):
        raise ReplayError(f"Missing or invalid data_digest mapping in {label}")
    _check_exact_keys(digest_obj, {"archives", "issue_counts", "sha256"}, f"{label}.data_digest")

    archives = digest_obj["archives"]
    if not isinstance(archives, dict):
        raise ReplayError(f"Invalid data_digest.archives in {label}")
    if "GODAS" in archives:
        raise ReplayError(f"Forbidden GODAS archive present in {label}.data_digest.archives")
    _check_exact_keys(archives, expected_archives, f"{label}.data_digest.archives")

    normalized_archives: Dict[str, Dict[str, Any]] = {}
    for arch_name in sorted(expected_archives):
        arch_entry = archives[arch_name]
        if not isinstance(arch_entry, dict):
            raise ReplayError(f"Invalid data_digest.archives[{arch_name!r}] in {label}")
        _check_exact_keys(
            arch_entry,
            {"name", "arrays", "sha256"},
            f"{label}.data_digest.archives[{arch_name}]",
        )
        if not isinstance(arch_entry["name"], str) or arch_entry["name"] != arch_name:
            raise ReplayError(
                f"Archive name mismatch in {label}.data_digest.archives[{arch_name!r}]"
            )
        arrays = arch_entry["arrays"]
        if not isinstance(arrays, dict):
            raise ReplayError(
                f"Invalid arrays mapping in {label}.data_digest.archives[{arch_name!r}]"
            )
        _check_exact_keys(
            arrays,
            set(ARCHIVE_ARRAY_KEYS),
            f"{label}.data_digest.archives[{arch_name}].arrays",
        )

        arch_hasher = hashlib.sha256()
        arch_hasher.update(f"archive={arch_name}\n".encode("utf-8"))
        normalized_arrays: Dict[str, Dict[str, Any]] = {}
        for attr in ARCHIVE_ARRAY_KEYS:
            entry = arrays[attr]
            if not isinstance(entry, dict):
                raise ReplayError(
                    f"Invalid array digest entry {arch_name}.{attr} in {label}"
                )
            _check_exact_keys(
                entry,
                {"shape", "dtype", "sha256"},
                f"{label}.data_digest.archives[{arch_name}].arrays[{attr}]",
            )
            shape = entry["shape"]
            dtype = entry["dtype"]
            arr_sha = _validate_sha256(
                entry["sha256"], f"{label}.data_digest.archives.{arch_name}.{attr}.sha256"
            )
            if (
                not isinstance(shape, list)
                or not shape
                or not all(_is_strict_int(d) and d >= 0 for d in shape)
            ):
                raise ReplayError(
                    f"Invalid shape in {label}.data_digest.archives[{arch_name}].arrays[{attr}]"
                )
            if not isinstance(dtype, str) or not dtype:
                raise ReplayError(
                    f"Invalid dtype in {label}.data_digest.archives[{arch_name}].arrays[{attr}]"
                )
            shape_clean = [int(d) for d in shape]
            normalized_arrays[attr] = {
                "shape": shape_clean,
                "dtype": dtype,
                "sha256": arr_sha,
            }
            arch_hasher.update(f"{attr}:{shape_clean}:{dtype}:{arr_sha}\n".encode("utf-8"))

        arch_sha = _validate_sha256(
            arch_entry["sha256"], f"{label}.data_digest.archives.{arch_name}.sha256"
        )
        if arch_sha != arch_hasher.hexdigest():
            raise ReplayError(
                f"Archive SHA-256 mismatch for {arch_name} in {label}.data_digest"
            )
        normalized_archives[arch_name] = {
            "name": arch_name,
            "arrays": normalized_arrays,
            "sha256": arch_sha,
        }

    counts = digest_obj["issue_counts"]
    if not isinstance(counts, dict):
        raise ReplayError(f"Invalid data_digest.issue_counts in {label}")
    _check_exact_keys(counts, expected_issue_keys, f"{label}.data_digest.issue_counts")
    normalized_counts: Dict[str, int] = {}
    for key in sorted(expected_issue_keys):
        val = counts[key]
        if not _is_strict_int(val) or val <= 0:
            raise ReplayError(f"Invalid data_digest.issue_counts[{key!r}] in {label}")
        normalized_counts[key] = int(val)

    combined = hashlib.sha256()
    for arch_name in sorted(normalized_archives):
        combined.update(
            f"archive:{arch_name}:{normalized_archives[arch_name]['sha256']}\n".encode("utf-8")
        )
    for key in sorted(normalized_counts):
        combined.update(f"issues:{key}:{normalized_counts[key]}\n".encode("utf-8"))

    overall_sha = _validate_sha256(digest_obj["sha256"], f"{label}.data_digest.sha256")
    if overall_sha != combined.hexdigest():
        raise ReplayError(f"Combined data_digest SHA-256 mismatch in {label}")

    return {
        "archives": normalized_archives,
        "issue_counts": normalized_counts,
        "sha256": overall_sha,
    }


def _validate_params(manifest: Mapping[str, Any], label: str) -> Dict[str, int]:
    total = manifest.get("params_total")
    trainable = manifest.get("params_trainable")
    if not _is_strict_int(total) or total < 1:
        raise ReplayError(f"Invalid params_total in {label}: {total!r}")
    if not _is_strict_int(trainable) or trainable < 1 or trainable > total:
        raise ReplayError(f"Invalid params_trainable in {label}: {trainable!r}")
    return {"params_total": int(total), "params_trainable": int(trainable)}


def _validate_optional_telemetry(manifest: Mapping[str, Any], label: str) -> None:
    if "threads" in manifest:
        threads = manifest["threads"]
        if not _is_strict_int(threads) or threads < 1:
            raise ReplayError(f"Invalid threads in {label}: {threads!r}")
    if "resumed" in manifest:
        resumed = manifest["resumed"]
        if not _is_strict_bool(resumed):
            raise ReplayError(f"Invalid resumed flag in {label}: {resumed!r}")
    for key in ("elapsed_sec", "cmip5_sec", "soda_sec"):
        if key in manifest:
            val = manifest[key]
            if not _is_finite_number(val) or float(val) < 0.0:
                raise ReplayError(f"Invalid {key} in {label}: {val!r}")


def _validate_int_list(value: Any, expected: Sequence[int], label: str) -> None:
    if (
        not isinstance(value, list)
        or not all(_is_strict_int(x) for x in value)
        or [int(x) for x in value] != list(expected)
    ):
        raise ReplayError(f"{label} must equal {list(expected)}, got {value!r}")


def _validate_float_array(arr: Any, expected_shape: Tuple[int, ...], label: str) -> Any:
    import numpy as np

    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ReplayError(f"{label} must have float32 or float64 dtype, got {arr.dtype}")
    if arr.shape != expected_shape:
        raise ReplayError(f"{label} shape mismatch: expected {expected_shape}, got {arr.shape}")
    out = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ReplayError(f"{label} contains non-finite values")
    return out


def _validate_cube_nonzero_variance(cube: Any, label: str) -> None:
    import numpy as np

    if bool(np.any(np.all(cube == cube[0:1], axis=0))):
        raise ReplayError(f"{label} contains constant cell(s)")
    centered = cube - np.mean(cube, axis=0, keepdims=True)
    sum_sq = np.sum(centered * centered, axis=0)
    if not bool(np.all(np.isfinite(sum_sq))) or bool(np.any(sum_sq <= 0.0)):
        raise ReplayError(f"{label} contains zero-variance or non-finite cell(s)")


def _rmse_cells(pred: Any, truth: Any) -> Any:
    import numpy as np

    diff = pred - truth
    out = np.sqrt(np.mean(diff * diff, axis=0))
    if not bool(np.all(np.isfinite(out))):
        raise ReplayError("Non-finite cell RMSE computed")
    return out


def _pearson_r_cells(pred: Any, truth: Any, *, allow_undefined: bool = False) -> Any:
    """Compute per-(season, lead) Pearson r across the year axis in float64.

    Constant truth cells always raise ReplayError. When allow_undefined is True,
    constant prediction cells produce NaN without raising (used for unselected
    development diagnostic rows).
    """
    import numpy as np

    if not bool(np.all(np.isfinite(pred))) or not bool(np.all(np.isfinite(truth))):
        raise ReplayError("Non-finite values encountered in Pearson r inputs")

    p_const = np.all(pred == pred[0:1], axis=0)
    t_const = np.all(truth == truth[0:1], axis=0)
    p_c = pred - np.mean(pred, axis=0, keepdims=True)
    t_c = truth - np.mean(truth, axis=0, keepdims=True)
    p_ss = np.sum(p_c * p_c, axis=0)
    t_ss = np.sum(t_c * t_c, axis=0)
    if not bool(np.all(np.isfinite(t_ss))) or bool(np.any(t_ss <= 0.0)) or bool(np.any(t_const)):
        raise ReplayError("Undefined Pearson r: zero-variance or non-finite truth cell(s)")
    if not bool(np.all(np.isfinite(p_ss))):
        raise ReplayError("Undefined Pearson r: non-finite prediction variance")

    if not allow_undefined:
        if bool(np.any(p_ss <= 0.0)) or bool(np.any(p_const)):
            raise ReplayError("Undefined Pearson r: zero-variance or non-finite cell(s)")
        denom = np.sqrt(p_ss) * np.sqrt(t_ss)
        if not bool(np.all(np.isfinite(denom))) or bool(np.any(denom <= 0.0)):
            raise ReplayError("Undefined Pearson r: invalid denominator")
        corr = np.sum(p_c * t_c, axis=0) / denom
        if not bool(np.all(np.isfinite(corr))):
            raise ReplayError("Non-finite Pearson r computed")
        return np.clip(corr, -1.0, 1.0)

    corr = np.full(pred.shape[1:], np.nan, dtype=np.float64)
    valid_mask = (p_ss > 0.0) & (~p_const)
    if bool(np.any(valid_mask)):
        denom_v = np.sqrt(p_ss[valid_mask]) * np.sqrt(t_ss[valid_mask])
        if not bool(np.all(np.isfinite(denom_v))) or bool(np.any(denom_v <= 0.0)):
            raise ReplayError("Undefined Pearson r: invalid denominator")
        vals = np.sum(p_c * t_c, axis=0)[valid_mask] / denom_v
        if not bool(np.all(np.isfinite(vals))):
            raise ReplayError("Non-finite Pearson r computed")
        corr[valid_mask] = np.clip(vals, -1.0, 1.0)
    return corr


def _compute_eval_cube_metrics(pred: Any, truth: Any, label: str) -> Dict[str, float]:
    import numpy as np

    pred_f = _validate_float_array(pred, EVAL_CUBE_SHAPE, f"{label}.pred")
    truth_f = _validate_float_array(truth, EVAL_CUBE_SHAPE, f"{label}.truth")
    err = pred_f - truth_f
    rmse_grid = np.sqrt(np.mean(err * err, axis=0))
    bias_grid = np.mean(err, axis=0)

    p_const = np.all(pred_f == pred_f[0:1], axis=0)
    t_const = np.all(truth_f == truth_f[0:1], axis=0)
    dp = pred_f - np.mean(pred_f, axis=0, keepdims=True)
    dt = truth_f - np.mean(truth_f, axis=0, keepdims=True)
    std_p = np.sqrt(np.mean(dp * dp, axis=0))
    std_t = np.sqrt(np.mean(dt * dt, axis=0))
    if (
        bool(np.any(std_p <= 0.0))
        or bool(np.any(std_t <= 0.0))
        or bool(np.any(p_const))
        or bool(np.any(t_const))
    ):
        raise ReplayError(f"Zero variance encountered while computing metrics for {label}")

    r_grid = np.mean(dp * dt, axis=0) / (std_p * std_t)
    amp_ratio_grid = std_p / std_t

    metrics = {
        "mean_r": float(np.mean(r_grid)),
        "mean_rmse": float(np.mean(rmse_grid)),
        "mean_bias": float(np.mean(bias_grid)),
        "mean_amp_ratio": float(np.mean(amp_ratio_grid)),
        "long_r": float(np.mean(r_grid[:, LONG_LEAD_SLICE])),
        "long_rmse": float(np.mean(rmse_grid[:, LONG_LEAD_SLICE])),
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ReplayError(f"Non-finite summary metric computed for {label}")
    return metrics


def _load_dev_npz(path: Path, rel_label: str) -> Tuple[Any, Any]:
    import numpy as np

    _require_regular_file(path, rel_label)
    try:
        loaded = np.load(str(path), allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ReplayError(f"{rel_label} is not a valid NPZ archive")
        with loaded as archive:
            keys = set(archive.files)
            if keys != {"pred", "truth"}:
                raise ReplayError(
                    f"{rel_label} keys mismatch: expected ['pred', 'truth'], got {sorted(keys)}"
                )
            pred_raw = archive["pred"]
            truth_raw = archive["truth"]
    except ReplayError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise ReplayError(f"Failed to load {rel_label}: {exc}") from exc

    pred = _validate_float_array(pred_raw, DEV_PRED_SHAPE, f"{rel_label}[pred]")
    truth = _validate_float_array(truth_raw, DEV_CUBE_SHAPE, f"{rel_label}[truth]")
    return pred, truth


def _verify_dev_rmse_table(
    recorded: Any,
    pred: Any,
    truth: Any,
    label: str,
) -> None:
    import numpy as np

    if not isinstance(recorded, dict):
        raise ReplayError(f"Missing or invalid dev_rmse mapping in {label}")
    expected_ep_keys = {str(ep) for ep in EPOCHS}
    _check_exact_keys(recorded, expected_ep_keys, f"{label}.dev_rmse")
    expected_st_keys = {str(st) for st in STEPS}
    for e_idx, epoch in enumerate(EPOCHS):
        ep_key = str(epoch)
        row = recorded[ep_key]
        if not isinstance(row, dict):
            raise ReplayError(f"{label}.dev_rmse[{ep_key}] must be a mapping")
        _check_exact_keys(row, expected_st_keys, f"{label}.dev_rmse[{ep_key}]")
        for s_idx, step in enumerate(STEPS):
            st_key = str(step)
            rec_val = row[st_key]
            if not _is_finite_number(rec_val) or float(rec_val) < 0.0:
                raise ReplayError(f"Invalid {label}.dev_rmse[{ep_key}][{st_key}]: {rec_val!r}")
            actual_rmse = float(np.mean(_rmse_cells(pred[e_idx, s_idx], truth)))
            _assert_close(
                actual_rmse,
                rec_val,
                f"{label}.dev_rmse[{ep_key}][{st_key}]",
                tol=DEV_RMSE_TOL,
                rel_tol=0.0,
            )


def _score_dev_model(
    model: str,
    seed_preds: Any,
    truth: Any,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import numpy as np

    expected_shape = (len(SEEDS),) + DEV_PRED_SHAPE
    if seed_preds.shape != expected_shape:
        raise ReplayError(
            f"Unexpected stacked dev predictions shape for {model}: {seed_preds.shape}"
        )
    candidates: List[Dict[str, Any]] = []
    for e_idx, epoch in enumerate(EPOCHS):
        for s_idx, step in enumerate(STEPS):
            cand = seed_preds[:, e_idx, s_idx]
            seed_rmses = [
                float(np.mean(_rmse_cells(cand[i], truth))) for i in range(len(SEEDS))
            ]
            mean_seed_rmse = float(np.mean(seed_rmses))
            ens_pred = np.mean(cand, axis=0, dtype=np.float64)
            ens_r_cells = _pearson_r_cells(ens_pred, truth, allow_undefined=True)
            ens_rmse_cells = _rmse_cells(ens_pred, truth)

            ensemble_rmse = float(np.mean(ens_rmse_cells))
            long_rmse = float(np.mean(ens_rmse_cells[:, LONG_LEAD_SLICE]))

            ensemble_r: Optional[float]
            if bool(np.all(np.isfinite(ens_r_cells))):
                ensemble_r = float(np.mean(ens_r_cells))
                if not math.isfinite(ensemble_r):
                    raise ReplayError(
                        f"Non-finite ensemble_r for model={model}, epoch={epoch}, step={step}"
                    )
            else:
                ensemble_r = None

            long_r_cells = ens_r_cells[:, LONG_LEAD_SLICE]
            long_r: Optional[float]
            if bool(np.all(np.isfinite(long_r_cells))):
                long_r = float(np.mean(long_r_cells))
                if not math.isfinite(long_r):
                    raise ReplayError(
                        f"Non-finite long_r for model={model}, epoch={epoch}, step={step}"
                    )
            else:
                long_r = None

            for name, val in (
                ("mean_seed_rmse", mean_seed_rmse),
                ("ensemble_rmse", ensemble_rmse),
                ("long_rmse", long_rmse),
            ):
                if not math.isfinite(val):
                    raise ReplayError(
                        f"Non-finite {name} for model={model}, epoch={epoch}, step={step}"
                    )

            candidates.append(
                {
                    "model": model,
                    "epoch": int(epoch),
                    "step": int(step),
                    "mean_seed_rmse": mean_seed_rmse,
                    "ensemble_r": ensemble_r,
                    "ensemble_rmse": ensemble_rmse,
                    "long_r": long_r,
                    "long_rmse": long_rmse,
                    "selected": False,
                }
            )

    best = min(
        candidates,
        key=lambda item: (item["mean_seed_rmse"], item["epoch"], item["step"]),
    )
    if (
        best["ensemble_r"] is None
        or best["long_r"] is None
        or not math.isfinite(float(best["ensemble_r"]))
        or not math.isfinite(float(best["long_r"]))
    ):
        raise ReplayError(
            f"Undefined Pearson r on selected checkpoint for model={model}, "
            f"epoch={best['epoch']}, step={best['step']}"
        )

    for item in candidates:
        if item["epoch"] == best["epoch"] and item["step"] == best["step"]:
            item["selected"] = True

    chosen = {
        "epoch": int(best["epoch"]),
        "step": int(best["step"]),
        "rmse": float(best["mean_seed_rmse"]),
        "ensemble_r": float(best["ensemble_r"]),
        "ensemble_rmse": float(best["ensemble_rmse"]),
        "long_r": float(best["long_r"]),
        "long_rmse": float(best["long_rmse"]),
    }
    return candidates, chosen


def _verify_dev_summary_csv(
    csv_path: Path,
    expected_rows: Sequence[Mapping[str, Any]],
) -> None:
    _require_regular_file(csv_path, "dev_summary.csv")
    try:
        text = csv_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReplayError(f"Failed to read dev_summary.csv: {exc}") from exc

    reader = csv.reader(text.splitlines())
    rows = list(reader)
    if not rows:
        raise ReplayError("dev_summary.csv is empty")
    if tuple(rows[0]) != CSV_COLUMNS:
        raise ReplayError(
            f"dev_summary.csv header mismatch: expected {list(CSV_COLUMNS)}, got {rows[0]}"
        )

    expected_by_key: Dict[Tuple[str, int, int], Mapping[str, Any]] = {
        (str(r["model"]), int(r["epoch"]), int(r["step"])): r for r in expected_rows
    }
    seen_keys: Set[Tuple[str, int, int]] = set()
    for idx, raw_row in enumerate(rows[1:], start=2):
        if len(raw_row) != len(CSV_COLUMNS):
            raise ReplayError(f"dev_summary.csv row {idx} has {len(raw_row)} columns")
        model = raw_row[0]
        try:
            epoch = int(raw_row[1])
            step = int(raw_row[2])
        except ValueError as exc:
            raise ReplayError(f"dev_summary.csv row {idx} has non-integer epoch/step") from exc
        if str(epoch) != raw_row[1] or str(step) != raw_row[2]:
            raise ReplayError(f"dev_summary.csv row {idx} has non-canonical epoch/step")
        key = (model, epoch, step)
        if key in seen_keys:
            raise ReplayError(f"Duplicate row in dev_summary.csv for {key}")
        if key not in expected_by_key:
            raise ReplayError(f"Unexpected row in dev_summary.csv for {key}")
        seen_keys.add(key)

        exp = expected_by_key[key]
        for col_idx, col_name in (
            (3, "mean_seed_rmse"),
            (4, "ensemble_r"),
            (5, "ensemble_rmse"),
            (6, "long_r"),
            (7, "long_rmse"),
        ):
            exp_val = exp[col_name]
            raw_cell = raw_row[col_idx]
            if exp_val is None:
                if col_name not in ("ensemble_r", "long_r") or raw_cell != "":
                    raise ReplayError(
                        f"dev_summary.csv row {idx} column {col_name} must be empty for undefined r, "
                        f"got {raw_cell!r}"
                    )
                continue
            if raw_cell == "":
                raise ReplayError(
                    f"dev_summary.csv row {idx} column {col_name} is unexpectedly empty"
                )
            try:
                parsed_val = float(raw_cell)
            except ValueError as exc:
                raise ReplayError(
                    f"dev_summary.csv row {idx} column {col_name} is not a float"
                ) from exc
            if not math.isfinite(parsed_val):
                raise ReplayError(
                    f"dev_summary.csv row {idx} column {col_name} is non-finite"
                )
            _assert_close(
                float(exp_val),
                parsed_val,
                f"dev_summary.csv[{model},{epoch},{step}].{col_name}",
                tol=METRIC_TOL,
                rel_tol=0.0,
            )

        sel_str = raw_row[8]
        if sel_str not in ("true", "false"):
            raise ReplayError(f"dev_summary.csv row {idx} has invalid selected flag {sel_str!r}")
        if (sel_str == "true") != bool(exp["selected"]):
            raise ReplayError(
                f"dev_summary.csv selected flag mismatch for {key}: got {sel_str!r}"
            )

    if seen_keys != set(expected_by_key.keys()):
        missing = sorted(set(expected_by_key.keys()) - seen_keys)
        raise ReplayError(f"dev_summary.csv missing rows: {missing}")


def _verify_selection_internal(
    root: Union[Path, str],
    package_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import numpy as np

    run_root = Path(root)
    _require_regular_dir(run_root, "run root")
    pkg_dir = _resolve_package_dir(package_dir)

    selection_path = run_root / "selection.json"
    selection, selection_sha = _load_json_strict(selection_path, "selection.json")
    _check_exact_keys(selection, _SELECTION_KEYS, "selection.json")

    primary_rec = selection["primary"]
    if not isinstance(primary_rec, str) or primary_rec not in ABC_MODELS:
        raise ReplayError(f"Invalid selection.primary: {primary_rec!r}")

    static_rec = selection["static_required"]
    if not _is_strict_bool(static_rec):
        raise ReplayError("selection.static_required must be a strict boolean")

    active_models: Tuple[str, ...] = BASE_MODELS + (STATIC_MODEL,) if static_rec else BASE_MODELS

    models_rec = selection["models"]
    if (
        not isinstance(models_rec, list)
        or not all(isinstance(m, str) for m in models_rec)
        or tuple(models_rec) != active_models
    ):
        raise ReplayError(
            f"selection.models must equal {list(active_models)}, got {models_rec!r}"
        )

    _validate_int_list(selection["seeds"], SEEDS, "selection.seeds")
    _validate_int_list(selection["epochs"], EPOCHS, "selection.epochs")
    _validate_int_list(selection["steps"], STEPS, "selection.steps")

    truth_sha_rec = _validate_sha256(selection["truth_sha256"], "selection.truth_sha256")

    need_static_path = run_root / "need_static.json"
    if not static_rec and (need_static_path.exists() or need_static_path.is_symlink()):
        raise ReplayError(
            "Contradictory state: need_static.json exists while static_required is False"
        )

    digests = selection["digests"]
    if not isinstance(digests, dict):
        raise ReplayError("selection.digests must be a mapping")
    _check_exact_keys(digests, _SELECTION_DIGESTS_KEYS, "selection.digests")

    summary_sha_rec = _validate_sha256(
        digests["dev_summary_csv"], "selection.digests.dev_summary_csv"
    )
    actual_summary_sha = _sha256_file(run_root / "dev_summary.csv", "dev_summary.csv")
    if actual_summary_sha != summary_sha_rec:
        raise ReplayError("dev_summary.csv SHA-256 mismatch against selection.json")

    expected_core_keys = set(CORE_CODE_RELPATHS)
    expected_sel_code_keys = set(SELECTION_CODE_RELPATHS)
    verified_select_code = _verify_code_map_against_disk(
        digests["code"],
        pkg_dir,
        "selection.digests.code",
        exact_keys=expected_sel_code_keys,
    )
    sel_core_code_map = {k: verified_select_code[k] for k in CORE_CODE_RELPATHS}
    expected_sel_code_digest = _canonical_code_digest(sel_core_code_map)
    sel_code_digest_rec = _validate_sha256(
        digests["code_digest"], "selection.digests.code_digest"
    )
    if sel_code_digest_rec != expected_sel_code_digest:
        raise ReplayError("selection.digests.code_digest mismatch against core code digests")

    sel_data_digest = _validate_data_digest(
        digests["data"],
        "selection.digests.data",
        expected_archives=_DEV_ARCHIVE_KEYS,
        expected_issue_keys=_DEV_ISSUE_COUNT_KEYS,
    )

    dev_digests_rec = digests["dev"]
    if not isinstance(dev_digests_rec, dict):
        raise ReplayError("selection.digests.dev must be a mapping")

    expected_dev_keys: Set[str] = set()
    for model in active_models:
        for seed in SEEDS:
            prefix = f"dev/{model}/{seed}"
            expected_dev_keys.add(f"{prefix}/done.json")
            expected_dev_keys.add(f"{prefix}/dev.npz")
            for _, pt_name in PRE_CHECKPOINTS:
                expected_dev_keys.add(f"{prefix}/{pt_name}")
    _check_exact_keys(dev_digests_rec, expected_dev_keys, "selection.digests.dev")

    dev_root = run_root / "dev"
    _require_regular_dir(dev_root, "dev")

    expected_seed_names = {str(s) for s in SEEDS}
    expected_pre_keys = {ep_key for ep_key, _ in PRE_CHECKPOINTS}

    truth_ref: Optional[Any] = None
    config_ref: Optional[Dict[str, Any]] = None
    all_rows: List[Dict[str, Any]] = []
    recomputed_chosen: Dict[str, Dict[str, Any]] = {}
    verified_dev_digests: Dict[str, str] = {}
    model_params_map: Dict[str, Dict[str, int]] = {}

    for model in active_models:
        model_dir = dev_root / model
        _require_regular_dir(model_dir, f"dev/{model}")
        seed_entries = sorted(model_dir.iterdir(), key=lambda p: p.name)
        found_seed_names: Set[str] = set()
        for entry in seed_entries:
            _require_regular_dir(entry, f"dev/{model}/{entry.name}")
            found_seed_names.add(entry.name)
        if found_seed_names != expected_seed_names:
            missing = sorted(expected_seed_names - found_seed_names)
            extra = sorted(found_seed_names - expected_seed_names)
            raise ReplayError(
                f"dev/{model} seed directory mismatch (missing={missing}, extra={extra})"
            )

        model_seed_preds: List[Any] = []
        model_params_ref: Optional[Dict[str, int]] = None
        for seed in SEEDS:
            rel_prefix = f"dev/{model}/{seed}"
            seed_dir = model_dir / str(seed)

            done_rel = f"{rel_prefix}/done.json"
            done_path = seed_dir / "done.json"
            done, done_sha = _load_json_strict(done_path, done_rel)
            expected_done_sha = _validate_sha256(
                dev_digests_rec[done_rel], f"selection.digests.dev[{done_rel}]"
            )
            if done_sha != expected_done_sha:
                raise ReplayError(f"SHA-256 mismatch for {done_rel}")
            verified_dev_digests[done_rel] = done_sha

            if not isinstance(done.get("model"), str) or done["model"] != model:
                raise ReplayError(f"Model mismatch in {done_rel}")
            if not _is_strict_int(done.get("seed")) or done["seed"] != seed:
                raise ReplayError(f"Seed mismatch in {done_rel}")
            if not isinstance(done.get("stage"), str) or done["stage"] != "develop":
                raise ReplayError(f"Missing or invalid stage in {done_rel}")

            cfg = _validate_train_config(done.get("config"), done_rel)
            if config_ref is None:
                config_ref = cfg
            elif cfg != config_ref:
                raise ReplayError(f"Config mismatch across dev runs at {done_rel}")

            if "pred_shape" not in done:
                raise ReplayError(f"Missing pred_shape in {done_rel}")
            _validate_int_list(done["pred_shape"], DEV_PRED_SHAPE, f"{done_rel}.pred_shape")
            if "truth_shape" not in done:
                raise ReplayError(f"Missing truth_shape in {done_rel}")
            _validate_int_list(done["truth_shape"], DEV_CUBE_SHAPE, f"{done_rel}.truth_shape")
            _validate_optional_telemetry(done, done_rel)

            params = _validate_params(done, done_rel)
            if model_params_ref is None:
                model_params_ref = params
            elif params != model_params_ref:
                raise ReplayError(f"Parameter count mismatch across seeds for {model} at {done_rel}")

            dd = _validate_data_digest(
                done.get("data_digest"),
                done_rel,
                expected_archives=_DEV_ARCHIVE_KEYS,
                expected_issue_keys=_DEV_ISSUE_COUNT_KEYS,
            )
            if dd != sel_data_digest:
                raise ReplayError(
                    f"data_digest mismatch between {done_rel} and selection.digests.data"
                )

            raw_cs = done.get("code_sha256")
            if not isinstance(raw_cs, dict):
                raise ReplayError(f"Missing or invalid code_sha256 mapping in {done_rel}")
            _check_exact_keys(raw_cs, expected_core_keys, f"{done_rel}.code_sha256")
            cs_map = {
                k: _validate_sha256(raw_cs[k], f"{done_rel}.code_sha256[{k}]")
                for k in sorted(expected_core_keys)
            }
            if cs_map != sel_core_code_map:
                raise ReplayError(
                    f"code_sha256 mismatch between {done_rel} and selection.digests.code"
                )

            cd_val = _validate_sha256(done.get("code_digest"), f"{done_rel}.code_digest")
            if cd_val != _canonical_code_digest(cs_map) or cd_val != expected_sel_code_digest:
                raise ReplayError(f"code_digest mismatch in {done_rel}")

            npz_rel = f"{rel_prefix}/dev.npz"
            npz_path = seed_dir / "dev.npz"
            expected_npz_sha_done = _validate_sha256(done.get("sha256"), f"{done_rel}.sha256")
            expected_npz_sha_sel = _validate_sha256(
                dev_digests_rec[npz_rel], f"selection.digests.dev[{npz_rel}]"
            )
            actual_npz_sha = _sha256_file(npz_path, npz_rel)
            if actual_npz_sha != expected_npz_sha_done or actual_npz_sha != expected_npz_sha_sel:
                raise ReplayError(f"SHA-256 mismatch for {npz_rel}")
            verified_dev_digests[npz_rel] = actual_npz_sha

            pre_map = done.get("pre_sha256")
            if not isinstance(pre_map, dict):
                raise ReplayError(f"Missing or invalid pre_sha256 in {done_rel}")
            _check_exact_keys(pre_map, expected_pre_keys, f"{done_rel}.pre_sha256")
            for ep_key, pt_name in PRE_CHECKPOINTS:
                pt_rel = f"{rel_prefix}/{pt_name}"
                pt_path = seed_dir / pt_name
                exp_pt_done = _validate_sha256(
                    pre_map[ep_key], f"{done_rel}.pre_sha256[{ep_key}]"
                )
                exp_pt_sel = _validate_sha256(
                    dev_digests_rec[pt_rel], f"selection.digests.dev[{pt_rel}]"
                )
                actual_pt_sha = _sha256_file(pt_path, pt_rel, non_empty=True)
                if actual_pt_sha != exp_pt_done or actual_pt_sha != exp_pt_sel:
                    raise ReplayError(f"SHA-256 mismatch for {pt_rel}")
                verified_dev_digests[pt_rel] = actual_pt_sha

            pred_f64, truth_f64 = _load_dev_npz(npz_path, npz_rel)
            if truth_ref is None:
                _validate_cube_nonzero_variance(truth_f64, f"{npz_rel}[truth]")
                truth_ref = truth_f64.copy()
            elif not np.array_equal(truth_f64, truth_ref):
                raise ReplayError(f"Development truth sample mismatch at {npz_rel}")

            if "dev_rmse" not in done:
                raise ReplayError(f"Missing dev_rmse in {done_rel}")
            _verify_dev_rmse_table(done["dev_rmse"], pred_f64, truth_f64, done_rel)

            model_seed_preds.append(pred_f64)

        assert truth_ref is not None
        assert model_params_ref is not None
        model_params_map[model] = model_params_ref
        stacked = np.stack(model_seed_preds, axis=0)
        rows, chosen_entry = _score_dev_model(model, stacked, truth_ref)
        all_rows.extend(rows)
        recomputed_chosen[model] = chosen_entry

    assert truth_ref is not None
    assert config_ref is not None

    recomputed_truth_sha = _sha256_bytes(np.ascontiguousarray(truth_ref, dtype="<f4").tobytes())
    if recomputed_truth_sha != truth_sha_rec:
        raise ReplayError("truth_sha256 mismatch against selection.json")

    recomputed_primary = min(
        ABC_MODELS, key=lambda m: (float(recomputed_chosen[m]["rmse"]), _ABC_RANK[m])
    )
    if primary_rec != recomputed_primary:
        raise ReplayError(
            f"selection.primary mismatch: expected {recomputed_primary!r}, got {primary_rec!r}"
        )

    b_lr = float(recomputed_chosen["B"]["long_r"])
    a_lr = float(recomputed_chosen["A"]["long_r"])
    c_lr = float(recomputed_chosen["C"]["long_r"])
    b_lrmse = float(recomputed_chosen["B"]["long_rmse"])
    a_lrmse = float(recomputed_chosen["A"]["long_rmse"])
    c_lrmse = float(recomputed_chosen["C"]["long_rmse"])
    recomputed_static_req = bool(
        b_lr > a_lr and b_lr > c_lr and b_lrmse < a_lrmse and b_lrmse < c_lrmse
    )
    if static_rec != recomputed_static_req:
        raise ReplayError(
            f"selection.static_required mismatch: expected {recomputed_static_req}, got {static_rec}"
        )

    gate_rec = selection["static_gate"]
    if not isinstance(gate_rec, dict):
        raise ReplayError("selection.static_gate must be a mapping")
    _check_exact_keys(gate_rec, _STATIC_GATE_KEYS, "selection.static_gate")
    if not _is_strict_bool(gate_rec["triggered"]) or gate_rec["triggered"] != recomputed_static_req:
        raise ReplayError("selection.static_gate.triggered mismatch")
    recomputed_gate: Dict[str, Any] = {}
    for abc_m in ABC_MODELS:
        entry = gate_rec[abc_m]
        if not isinstance(entry, dict):
            raise ReplayError(f"selection.static_gate[{abc_m}] must be a mapping")
        _check_exact_keys(entry, _STATIC_GATE_MODEL_KEYS, f"selection.static_gate[{abc_m}]")
        _assert_close(
            float(recomputed_chosen[abc_m]["long_r"]),
            entry["long_r"],
            f"selection.static_gate[{abc_m}].long_r",
        )
        _assert_close(
            float(recomputed_chosen[abc_m]["long_rmse"]),
            entry["long_rmse"],
            f"selection.static_gate[{abc_m}].long_rmse",
        )
        recomputed_gate[abc_m] = {
            "long_r": float(recomputed_chosen[abc_m]["long_r"]),
            "long_rmse": float(recomputed_chosen[abc_m]["long_rmse"]),
        }
    recomputed_gate["triggered"] = recomputed_static_req

    chosen_rec = selection["chosen"]
    if not isinstance(chosen_rec, dict):
        raise ReplayError("selection.chosen must be a mapping")
    _check_exact_keys(chosen_rec, set(active_models), "selection.chosen")
    for model in active_models:
        rec = chosen_rec[model]
        exp = recomputed_chosen[model]
        if not isinstance(rec, dict):
            raise ReplayError(f"selection.chosen[{model}] must be a mapping")
        _check_exact_keys(rec, _CHOSEN_DETAIL_KEYS, f"selection.chosen[{model}]")
        if not _is_strict_int(rec["epoch"]) or rec["epoch"] != exp["epoch"]:
            raise ReplayError(
                f"selection.chosen[{model}].epoch mismatch: expected {exp['epoch']}, got {rec['epoch']!r}"
            )
        if not _is_strict_int(rec["step"]) or rec["step"] != exp["step"]:
            raise ReplayError(
                f"selection.chosen[{model}].step mismatch: expected {exp['step']}, got {rec['step']!r}"
            )
        for metric_key in ("rmse", "ensemble_r", "ensemble_rmse", "long_r", "long_rmse"):
            _assert_close(
                float(exp[metric_key]),
                rec[metric_key],
                f"selection.chosen[{model}].{metric_key}",
            )

    _verify_dev_summary_csv(run_root / "dev_summary.csv", all_rows)

    report: Dict[str, Any] = {
        "stage": "selection",
        "status": "passed",
        "passed": True,
        "godas_accessed": False,
        "primary": recomputed_primary,
        "static_required": recomputed_static_req,
        "models": list(active_models),
        "seeds": list(SEEDS),
        "epochs": list(EPOCHS),
        "steps": list(STEPS),
        "months": MONTHS_FIXED,
        "checks": {
            "config_fixed_3m": True,
            "seeds_complete": True,
            "pre_checkpoints_verified": True,
            "dev_npz_digests_verified": True,
            "dev_provenance_verified": True,
            "truth_alignment_exact": True,
            "selection_metrics_recomputed": True,
            "primary_tiebreak_verified": True,
            "static_gate_verified": True,
            "dev_summary_csv_verified": True,
            "selection_code_digest_verified": True,
            "selection_data_digest_verified": True,
        },
        "counts": {
            "models": len(active_models),
            "seeds": len(SEEDS),
            "seed_runs": len(active_models) * len(SEEDS),
            "candidates_per_model": len(EPOCHS) * len(STEPS),
            "total_candidates": len(active_models) * len(EPOCHS) * len(STEPS),
            "dev_years": DEV_YEARS,
            "cells_per_cube": SEASONS * LEADS,
            "dev_points_verified": (
                len(active_models)
                * len(SEEDS)
                * len(EPOCHS)
                * len(STEPS)
                * DEV_YEARS
                * SEASONS
                * LEADS
            ),
        },
        "chosen": recomputed_chosen,
        "static_gate": recomputed_gate,
        "digests": {
            "selection_sha256": selection_sha,
            "truth_sha256": recomputed_truth_sha,
            "dev_summary_csv_sha256": actual_summary_sha,
            "code_digest": expected_sel_code_digest,
            "data_digest_sha256": sel_data_digest["sha256"],
            "dev_files_verified": len(verified_dev_digests),
            "code_files_verified": len(verified_select_code),
        },
        "publishable_summary": {
            "primary": recomputed_primary,
            "static_required": recomputed_static_req,
            "static_gate_triggered": recomputed_static_req,
            "chosen": {
                m: {
                    "epoch": recomputed_chosen[m]["epoch"],
                    "step": recomputed_chosen[m]["step"],
                    "mean_seed_rmse": recomputed_chosen[m]["rmse"],
                    "ensemble_r": recomputed_chosen[m]["ensemble_r"],
                    "ensemble_rmse": recomputed_chosen[m]["ensemble_rmse"],
                    "long_r": recomputed_chosen[m]["long_r"],
                    "long_rmse": recomputed_chosen[m]["long_rmse"],
                }
                for m in active_models
            },
        },
    }

    context: Dict[str, Any] = {
        "selection_sha256": selection_sha,
        "dev_summary_csv_sha256": actual_summary_sha,
        "dev_digests": verified_dev_digests,
        "dev_config": config_ref,
        "dev_data_digest": sel_data_digest,
        "dev_code_sha256": sel_core_code_map,
        "dev_code_digest": expected_sel_code_digest,
        "dev_model_params": model_params_map,
        "primary": recomputed_primary,
        "static_required": recomputed_static_req,
        "active_models": active_models,
        "chosen": recomputed_chosen,
    }
    return report, context


def verify_selection(
    root: Union[Path, str],
    *,
    package_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Independently verify RUN/selection.json and development ensemble artifacts (no GODAS)."""
    report, _ = _verify_selection_internal(root, package_dir=package_dir)
    return report


def _verify_freeze_and_refit(
    run_root: Path,
    sel_ctx: Mapping[str, Any],
    pkg_dir: Path,
) -> Tuple[Dict[str, Any], str, int, int, List[str]]:
    active_models: Tuple[str, ...] = sel_ctx["active_models"]
    chosen: Mapping[str, Mapping[str, Any]] = sel_ctx["chosen"]
    dev_digests: Mapping[str, str] = sel_ctx["dev_digests"]
    selection_sha: str = sel_ctx["selection_sha256"]
    dev_summary_sha: str = sel_ctx["dev_summary_csv_sha256"]
    primary: str = sel_ctx["primary"]
    static_required: bool = sel_ctx["static_required"]
    dev_config: Mapping[str, Any] = sel_ctx["dev_config"]
    dev_data_digest: Mapping[str, Any] = sel_ctx["dev_data_digest"]
    dev_code_sha256: Mapping[str, str] = sel_ctx["dev_code_sha256"]
    dev_code_digest: str = sel_ctx["dev_code_digest"]
    dev_model_params: Mapping[str, Mapping[str, int]] = sel_ctx["dev_model_params"]

    freeze, freeze_sha = _load_json_strict(run_root / "freeze.json", "freeze.json")
    _check_exact_keys(freeze, _FREEZE_KEYS, "freeze.json")

    if not _is_strict_int(freeze["version"]) or freeze["version"] != FREEZE_VERSION:
        raise ReplayError(f"Unsupported freeze.json version: {freeze['version']!r}")
    if freeze["primary"] != primary:
        raise ReplayError("freeze.primary does not match selection.primary")
    if not _is_strict_bool(freeze["static_required"]) or freeze["static_required"] != static_required:
        raise ReplayError("freeze.static_required does not match selection.static_required")
    if (
        not isinstance(freeze["models"], list)
        or not all(isinstance(m, str) for m in freeze["models"])
        or tuple(freeze["models"]) != active_models
    ):
        raise ReplayError("freeze.models does not match active models")
    _validate_int_list(freeze["seeds"], SEEDS, "freeze.seeds")

    sel_block = freeze["selection"]
    if not isinstance(sel_block, dict):
        raise ReplayError("freeze.selection must be a mapping")
    _check_exact_keys(sel_block, _FREEZE_REF_KEYS, "freeze.selection")
    if sel_block["path"] != "selection.json":
        raise ReplayError("freeze.selection.path must equal 'selection.json'")
    if _validate_sha256(sel_block["sha256"], "freeze.selection.sha256") != selection_sha:
        raise ReplayError("freeze.selection.sha256 mismatch")

    ds_block = freeze["dev_summary"]
    if not isinstance(ds_block, dict):
        raise ReplayError("freeze.dev_summary must be a mapping")
    _check_exact_keys(ds_block, _FREEZE_REF_KEYS, "freeze.dev_summary")
    if ds_block["path"] != "dev_summary.csv":
        raise ReplayError("freeze.dev_summary.path must equal 'dev_summary.csv'")
    if _validate_sha256(ds_block["sha256"], "freeze.dev_summary.sha256") != dev_summary_sha:
        raise ReplayError("freeze.dev_summary.sha256 mismatch")

    freeze_chosen = freeze["chosen"]
    if not isinstance(freeze_chosen, dict):
        raise ReplayError("freeze.chosen must be a mapping")
    _check_exact_keys(freeze_chosen, set(active_models), "freeze.chosen")
    for model in active_models:
        entry = freeze_chosen[model]
        exp = chosen[model]
        if not isinstance(entry, dict):
            raise ReplayError(f"freeze.chosen[{model}] must be a mapping")
        _check_exact_keys(entry, _CHOSEN_FREEZE_KEYS, f"freeze.chosen[{model}]")
        if not _is_strict_int(entry["epoch"]) or entry["epoch"] != exp["epoch"]:
            raise ReplayError(f"freeze.chosen[{model}].epoch mismatch")
        if not _is_strict_int(entry["step"]) or entry["step"] != exp["step"]:
            raise ReplayError(f"freeze.chosen[{model}].step mismatch")
        _assert_close(float(exp["rmse"]), entry["rmse"], f"freeze.chosen[{model}].rmse")

    freeze_code, unfrozen_files = _verify_freeze_code_map(freeze["code"], pkg_dir)
    expected_core_keys = set(CORE_CODE_RELPATHS)
    dev_soda_archive = dev_data_digest["archives"]["SODA"]

    freeze_refit = freeze["refit"]
    if not isinstance(freeze_refit, dict):
        raise ReplayError("freeze.refit must be a mapping")
    _check_exact_keys(freeze_refit, set(active_models), "freeze.refit")

    refit_root = run_root / "refit"
    _require_regular_dir(refit_root, "refit")
    found_model_names: Set[str] = set()
    for entry in sorted(refit_root.iterdir(), key=lambda p: p.name):
        _require_regular_dir(entry, f"refit/{entry.name}")
        found_model_names.add(entry.name)
    if found_model_names != set(active_models):
        missing = sorted(set(active_models) - found_model_names)
        extra = sorted(found_model_names - set(active_models))
        raise ReplayError(f"refit/ model directories mismatch (missing={missing}, extra={extra})")

    expected_seed_names = {str(s) for s in SEEDS}
    refit_config_ref: Optional[Dict[str, Any]] = None
    refit_dd_ref: Optional[Dict[str, Any]] = None
    refit_code_ref: Optional[Dict[str, str]] = None
    refit_verified = 0

    for model in active_models:
        model_dir = refit_root / model
        found_seed_names: Set[str] = set()
        for entry in sorted(model_dir.iterdir(), key=lambda p: p.name):
            _require_regular_dir(entry, f"refit/{model}/{entry.name}")
            found_seed_names.add(entry.name)
        if found_seed_names != expected_seed_names:
            missing = sorted(expected_seed_names - found_seed_names)
            extra = sorted(found_seed_names - expected_seed_names)
            raise ReplayError(
                f"refit/{model} seed directories mismatch (missing={missing}, extra={extra})"
            )

        freeze_model = freeze_refit[model]
        if not isinstance(freeze_model, dict):
            raise ReplayError(f"freeze.refit[{model}] must be a mapping")
        _check_exact_keys(freeze_model, expected_seed_names, f"freeze.refit[{model}]")

        exp_epoch = int(chosen[model]["epoch"])
        exp_step = int(chosen[model]["step"])
        exp_params = dev_model_params[model]

        for seed in SEEDS:
            s_key = str(seed)
            rec = freeze_model[s_key]
            if not isinstance(rec, dict):
                raise ReplayError(f"freeze.refit[{model}][{s_key}] must be a mapping")
            _check_exact_keys(rec, _FREEZE_REFIT_ENTRY_KEYS, f"freeze.refit[{model}][{s_key}]")

            rel_model = f"refit/{model}/{s_key}/model.pt"
            rel_done = f"refit/{model}/{s_key}/done.json"
            pre_rel = f"dev/{model}/{s_key}/pre{exp_epoch:02d}.pt"
            dev_done_rel = f"dev/{model}/{s_key}/done.json"
            dev_npz_rel = f"dev/{model}/{s_key}/dev.npz"

            if rec["model_path"] != rel_model:
                raise ReplayError(f"Unexpected model_path in freeze.refit[{model}][{s_key}]")
            if rec["done_path"] != rel_done:
                raise ReplayError(f"Unexpected done_path in freeze.refit[{model}][{s_key}]")
            if not _is_strict_int(rec["epoch"]) or rec["epoch"] != exp_epoch:
                raise ReplayError(f"freeze.refit[{model}][{s_key}].epoch mismatch")
            if not _is_strict_int(rec["step"]) or rec["step"] != exp_step:
                raise ReplayError(f"freeze.refit[{model}][{s_key}].step mismatch")

            model_path = run_root / "refit" / model / s_key / "model.pt"
            done_path = run_root / "refit" / model / s_key / "done.json"
            actual_model_sha = _sha256_file(model_path, rel_model, non_empty=True)
            exp_model_sha = _validate_sha256(
                rec["model_sha256"], f"freeze.refit[{model}][{s_key}].model_sha256"
            )
            if actual_model_sha != exp_model_sha:
                raise ReplayError(f"Refit weight SHA-256 mismatch for {rel_model}")

            done, actual_done_sha = _load_json_strict(done_path, rel_done)
            exp_done_sha = _validate_sha256(
                rec["done_sha256"], f"freeze.refit[{model}][{s_key}].done_sha256"
            )
            if actual_done_sha != exp_done_sha:
                raise ReplayError(f"Refit done.json SHA-256 mismatch for {rel_done}")

            # Verify the four cross-stage provenance SHA-256 fields locked inside freeze.refit.
            for freeze_key, expected_sha in (
                ("selection_sha256", selection_sha),
                ("dev_done_sha256", dev_digests[dev_done_rel]),
                ("dev_npz_sha256", dev_digests[dev_npz_rel]),
                ("pre_sha256", dev_digests[pre_rel]),
            ):
                rec_sha = _validate_sha256(
                    rec[freeze_key], f"freeze.refit[{model}][{s_key}].{freeze_key}"
                )
                if rec_sha != expected_sha:
                    raise ReplayError(
                        f"freeze.refit[{model}][{s_key}].{freeze_key} mismatch"
                    )

            if not isinstance(done.get("stage"), str) or done["stage"] != "refit":
                raise ReplayError(f"Stage must be 'refit' in {rel_done}")
            if not isinstance(done.get("model"), str) or done["model"] != model:
                raise ReplayError(f"Model mismatch in {rel_done}")
            if not _is_strict_int(done.get("seed")) or done["seed"] != seed:
                raise ReplayError(f"Seed mismatch in {rel_done}")
            if not _is_strict_int(done.get("epoch")) or done["epoch"] != exp_epoch:
                raise ReplayError(f"Epoch mismatch in {rel_done}")
            if not _is_strict_int(done.get("step")) or done["step"] != exp_step:
                raise ReplayError(f"Step mismatch in {rel_done}")
            if _validate_sha256(done.get("sha256"), f"{rel_done}.sha256") != actual_model_sha:
                raise ReplayError(f"Weight SHA-256 mismatch between {rel_done} and {rel_model}")

            for done_key, expected_sha in (
                ("pre_sha256", dev_digests[pre_rel]),
                ("selection_sha256", selection_sha),
                ("dev_done_sha256", dev_digests[dev_done_rel]),
                ("dev_npz_sha256", dev_digests[dev_npz_rel]),
            ):
                if _validate_sha256(done.get(done_key), f"{rel_done}.{done_key}") != expected_sha:
                    raise ReplayError(f"{done_key} mismatch in {rel_done}")

            cfg = _validate_train_config(done.get("config"), rel_done)
            if refit_config_ref is None:
                refit_config_ref = cfg
            elif cfg != refit_config_ref:
                raise ReplayError(f"Config mismatch across refit runs at {rel_done}")
            if cfg != dev_config:
                raise ReplayError(f"Config mismatch between dev and refit at {rel_done}")

            _validate_optional_telemetry(done, rel_done)
            params = _validate_params(done, rel_done)
            if params != exp_params:
                raise ReplayError(
                    f"Parameter count mismatch between dev and refit at {rel_done}"
                )

            cur_code_map = _verify_code_map_against_disk(
                done.get("code_sha256"),
                pkg_dir,
                f"{rel_done}.code_sha256",
                exact_keys=expected_core_keys,
            )
            exp_code_digest = _canonical_code_digest(cur_code_map)
            rec_code_digest = _validate_sha256(done.get("code_digest"), f"{rel_done}.code_digest")
            if rec_code_digest != exp_code_digest or rec_code_digest != dev_code_digest:
                raise ReplayError(f"code_digest mismatch in {rel_done}")
            if refit_code_ref is None:
                refit_code_ref = cur_code_map
            elif cur_code_map != refit_code_ref:
                raise ReplayError(f"code_sha256 mismatch across refit runs at {rel_done}")
            if cur_code_map != dev_code_sha256:
                raise ReplayError(f"Training code changed between develop and refit at {rel_done}")

            if "code" in done and done["code"] is not None:
                _verify_code_map_against_disk(done["code"], pkg_dir, f"{rel_done}.code")

            dd = _validate_data_digest(
                done.get("data_digest"),
                rel_done,
                expected_archives=_REFIT_ARCHIVE_KEYS,
                expected_issue_keys=_REFIT_ISSUE_COUNT_KEYS,
            )
            if refit_dd_ref is None:
                refit_dd_ref = dd
            elif dd != refit_dd_ref:
                raise ReplayError(f"data_digest mismatch across refit runs at {rel_done}")
            if dd["archives"]["SODA"] != dev_soda_archive:
                raise ReplayError(f"SODA data_digest mismatch between dev and refit at {rel_done}")

            refit_verified += 1

    return freeze, freeze_sha, refit_verified, len(freeze_code), unfrozen_files


def _load_eval_predictions_and_summary(
    run_root: Path,
    active_models: Tuple[str, ...],
    primary: str,
    static_required: bool,
    freeze_sha: str,
) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    import numpy as np

    eval_dir = run_root / "eval"
    _require_regular_dir(eval_dir, "eval")
    pred_path = eval_dir / "predictions.npz"
    summary_path = eval_dir / "summary.json"
    actual_pred_sha = _sha256_file(pred_path, "eval/predictions.npz")
    summary, _ = _load_json_strict(summary_path, "eval/summary.json")
    _check_exact_keys(summary, _EVAL_SUMMARY_KEYS, "eval/summary.json")

    if summary["predictions_path"] != "eval/predictions.npz":
        raise ReplayError("eval/summary.json predictions_path mismatch")
    if (
        _validate_sha256(summary["predictions_sha256"], "eval/summary.json.predictions_sha256")
        != actual_pred_sha
    ):
        raise ReplayError("eval/predictions.npz SHA-256 mismatch against eval/summary.json")
    if summary["freeze_path"] != "freeze.json":
        raise ReplayError("eval/summary.json freeze_path mismatch")
    if (
        _validate_sha256(summary["freeze_sha256"], "eval/summary.json.freeze_sha256")
        != freeze_sha
    ):
        raise ReplayError("eval/summary.json freeze_sha256 mismatch")
    if summary["primary"] != primary:
        raise ReplayError("eval/summary.json primary mismatch")
    if (
        not _is_strict_bool(summary["static_required"])
        or summary["static_required"] != static_required
    ):
        raise ReplayError("eval/summary.json static_required mismatch")
    if (
        not isinstance(summary["models"], list)
        or not all(isinstance(m, str) for m in summary["models"])
        or tuple(summary["models"]) != active_models
    ):
        raise ReplayError("eval/summary.json models mismatch")
    _validate_int_list(summary["seeds"], SEEDS, "eval/summary.json.seeds")

    expected_keys = {"truth", "Ham"} | set(active_models)
    arrays: Dict[str, Any] = {}
    try:
        loaded = np.load(str(pred_path), allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ReplayError("eval/predictions.npz is not a valid NPZ archive")
        with loaded as npz:
            keys = set(npz.files)
            if keys != expected_keys:
                missing = sorted(expected_keys - keys)
                extra = sorted(keys - expected_keys)
                raise ReplayError(
                    f"eval/predictions.npz keys mismatch (missing={missing}, extra={extra})"
                )
            for key in sorted(expected_keys):
                raw = npz[key]
                exp_shape = (
                    EVAL_CUBE_SHAPE if key in ("truth", "Ham") else (len(SEEDS),) + EVAL_CUBE_SHAPE
                )
                arrays[key] = _validate_float_array(raw, exp_shape, f"eval/predictions.npz[{key}]")
    except ReplayError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise ReplayError(f"Failed to load eval/predictions.npz: {exc}") from exc

    _validate_cube_nonzero_variance(arrays["truth"], "eval/predictions.npz[truth]")
    _validate_cube_nonzero_variance(arrays["Ham"], "eval/predictions.npz[Ham]")

    shapes_rec = summary["shapes"]
    if not isinstance(shapes_rec, dict):
        raise ReplayError("eval/summary.json shapes must be a mapping")
    _check_exact_keys(shapes_rec, expected_keys, "eval/summary.json.shapes")
    for key in sorted(expected_keys):
        _validate_int_list(
            shapes_rec[key],
            list(arrays[key].shape),
            f"eval/summary.json.shapes[{key}]",
        )

    hc = summary["ham_check"]
    if not isinstance(hc, dict):
        raise ReplayError("eval/summary.json ham_check must be a mapping")
    _check_exact_keys(hc, _HAM_CHECK_KEYS, "eval/summary.json.ham_check")
    if not _is_strict_bool(hc["passed"]) or not hc["passed"]:
        raise ReplayError("eval/summary.json ham_check.passed is not True")

    for tol_key, diff_key, count_key in (
        ("tolerance", "max_abs_diff", "cells_checked"),
        ("rmse_tolerance", "rmse_max_abs_diff", "rmse_cells_checked"),
    ):
        if not _is_strict_int(hc[count_key]) or hc[count_key] != SEASONS * LEADS:
            raise ReplayError(f"eval/summary.json ham_check.{count_key} mismatch")
        if not _is_finite_number(hc[tol_key]):
            raise ReplayError(f"eval/summary.json ham_check.{tol_key} is not finite")
        tol_val = float(hc[tol_key])
        if tol_val < 0.0 or tol_val > HAM_SCORES_TOL + 1e-15:
            raise ReplayError(
                f"eval/summary.json ham_check.{tol_key} out of bounds: {tol_val:.3e}"
            )
        if not _is_finite_number(hc[diff_key]):
            raise ReplayError(f"eval/summary.json ham_check.{diff_key} is not finite")
        diff_val = float(hc[diff_key])
        if diff_val < 0.0 or diff_val > tol_val:
            raise ReplayError(
                f"eval/summary.json ham_check.{diff_key}={diff_val:.3e} "
                f"exceeds {tol_key}={tol_val:.3e}"
            )

    if not isinstance(summary["metrics"], dict):
        raise ReplayError("eval/summary.json metrics must be a mapping")

    return arrays, actual_pred_sha, summary


def _check_nc_unpacked(var: Any, name: str) -> None:
    import numpy as np

    scale = getattr(var, "scale_factor", None)
    offset = getattr(var, "add_offset", None)
    if scale is not None and not np.allclose(np.asarray(scale, dtype=np.float64), 1.0):
        raise ReplayError(f"Unsupported scale_factor on NetCDF variable {name!r}")
    if offset is not None and not np.allclose(np.asarray(offset, dtype=np.float64), 0.0):
        raise ReplayError(f"Unsupported add_offset on NetCDF variable {name!r}")


def _read_nc_coord(nc: Any, name: str, expected: Any, label: str) -> Any:
    import numpy as np

    if name not in nc.variables:
        raise ReplayError(f"Missing coordinate variable {name!r} in {label}")
    arr = np.array(nc.variables[name][:], dtype=np.float64, copy=True, order="C")
    if arr.shape != expected.shape:
        raise ReplayError(
            f"Coordinate {name!r} shape mismatch in {label}: expected {expected.shape}, got {arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))) or not np.allclose(arr, expected, rtol=0.0, atol=1e-4):
        raise ReplayError(f"Coordinate {name!r} values mismatch in {label}")
    return arr


def _read_godas_raw(data_dir: Path) -> Tuple[Any, Any, Any, Any]:
    """Read raw 36-month GODAS NetCDF records directly via scipy without production loaders."""
    import numpy as np
    from scipy.io import netcdf_file

    input_path = data_dir / GODAS_INPUT_FILENAME
    label_path = data_dir / GODAS_LABEL_FILENAME
    _require_regular_file(input_path, GODAS_INPUT_FILENAME)
    _require_regular_file(label_path, GODAS_LABEL_FILENAME)

    expected_lev_in = np.arange(1.0, 37.0, 1.0, dtype=np.float64)
    expected_lev_lb = np.arange(1.0, 13.0, 1.0, dtype=np.float64)
    expected_lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float64)
    expected_lon = np.arange(0.0, 360.0, 5.0, dtype=np.float64)
    expected_field_shape = (GODAS_ROWS, RAW_RECORD_MONTHS, GRID_LAT, GRID_LON)

    nc_in = netcdf_file(str(input_path), "r", mmap=False)
    try:
        _read_nc_coord(nc_in, "lev", expected_lev_in, GODAS_INPUT_FILENAME)
        _read_nc_coord(nc_in, "lat", expected_lat, GODAS_INPUT_FILENAME)
        _read_nc_coord(nc_in, "lon", expected_lon, GODAS_INPUT_FILENAME)

        raw_channels: List[Any] = []
        for ch_name in ("sst", "t300"):
            if ch_name not in nc_in.variables:
                raise ReplayError(f"Missing variable {ch_name!r} in {GODAS_INPUT_FILENAME}")
            var = nc_in.variables[ch_name]
            if tuple(var.shape) != expected_field_shape:
                raise ReplayError(
                    f"Variable {ch_name!r} shape mismatch: "
                    f"expected {expected_field_shape}, got {tuple(var.shape)}"
                )
            _check_nc_unpacked(var, ch_name)
            block = np.array(var[:], dtype=np.float32, copy=True, order="C")
            if not bool(np.all(np.isfinite(block))):
                raise ReplayError(f"Non-finite values in GODAS.{ch_name}")
            if block.size > 0 and float(np.max(np.abs(block))) > MAX_ABS_ANOMALY:
                raise ReplayError(f"Anomaly bound exceeded in GODAS.{ch_name}")
            if not np.array_equal(block[1:, :24], block[:-1, 12:]):
                raise ReplayError(f"24-month overlap mismatch in GODAS.{ch_name}")
            raw_channels.append(block)
    finally:
        nc_in.close()

    sst_raw, t300_raw = raw_channels[0], raw_channels[1]
    wet = np.ascontiguousarray(
        np.stack(
            [
                np.any(sst_raw[0, :12] != 0.0, axis=0),
                np.any(t300_raw[0, :12] != 0.0, axis=0),
            ],
            axis=0,
        ),
        dtype=bool,
    )

    nc_lb = netcdf_file(str(label_path), "r", mmap=False)
    try:
        _read_nc_coord(nc_lb, "lev", expected_lev_lb, GODAS_LABEL_FILENAME)
        if "pr" not in nc_lb.variables:
            raise ReplayError(f"Missing variable 'pr' in {GODAS_LABEL_FILENAME}")
        pr_var = nc_lb.variables["pr"]
        pr_shape = tuple(pr_var.shape)
        if pr_shape not in ((GODAS_ROWS, SEASONS, 1, 1), (GODAS_ROWS, SEASONS)):
            raise ReplayError(
                f"Label variable 'pr' shape mismatch: expected (36, 12, 1, 1) or (36, 12), got {pr_shape}"
            )
        _check_nc_unpacked(pr_var, "pr")
        if len(pr_shape) == 4:
            pr_raw = np.array(pr_var[:, :, 0, 0], dtype=np.float32, copy=True, order="C")
        else:
            pr_raw = np.array(pr_var[:, :], dtype=np.float32, copy=True, order="C")
        if not bool(np.all(np.isfinite(pr_raw))):
            raise ReplayError("Non-finite values in GODAS.pr")
        if pr_raw.size > 0 and float(np.max(np.abs(pr_raw))) > MAX_ABS_ANOMALY:
            raise ReplayError("Anomaly bound exceeded in GODAS.pr")
    finally:
        nc_lb.close()

    truth_cube = np.ascontiguousarray(
        np.broadcast_to(
            pr_raw[GODAS_FIRST_TARGET_ROW : GODAS_FIRST_TARGET_ROW + EVAL_YEARS, :, None],
            EVAL_CUBE_SHAPE,
        ),
        dtype=np.float32,
    )
    return sst_raw, t300_raw, wet, truth_cube


def _read_ham_gdat(ham_dir: Path) -> Any:
    """Read Ham et al. 40-member combination.gdat files independently."""
    import numpy as np

    cube = np.empty(EVAL_CUBE_SHAPE, dtype=np.float32)
    for lead in range(LEAD_START, LEAD_START + LEADS):
        li = lead - LEAD_START
        for season in range(1, 1 + SEASONS):
            si = season - 1
            rel = f"CNN/output/nino34_{lead}month_{season}/combination.gdat"
            gdat_path = _safe_relative_path(ham_dir, rel, rel)
            _require_regular_file(gdat_path, rel)
            raw = gdat_path.read_bytes()
            if len(raw) != HAM_FILE_BYTES:
                raise ReplayError(
                    f"Invalid file size for {rel}: expected {HAM_FILE_BYTES}, got {len(raw)}"
                )
            vals = np.frombuffer(raw, dtype="<f4")
            sliced = vals[HAM_SLICE_START:]
            if sliced.shape != (EVAL_YEARS,) or not bool(np.all(np.isfinite(sliced))):
                raise ReplayError(f"Invalid values in {rel}")
            cube[:, si, li] = sliced.astype(np.float32, copy=False)
    return np.ascontiguousarray(cube, dtype=np.float32)


def _verify_ham_scores_ref(ham_f64: Any, truth_f64: Any, ref_path: Path) -> float:
    ref_data, _ = _load_json_strict(ref_path, ref_path.name)
    per_season = ref_data.get("per_season")
    if not isinstance(per_season, list) or len(per_season) != LEADS + 1:
        raise ReplayError("Ham_scores.json per_season must have 23 lead rows")
    for idx, row in enumerate(per_season):
        if (
            not isinstance(row, list)
            or len(row) != SEASONS
            or not all(_is_finite_number(v) for v in row)
        ):
            raise ReplayError(f"Ham_scores.json per_season row {idx} invalid")
    corr = _pearson_r_cells(ham_f64, truth_f64)
    max_diff = 0.0
    for li in range(LEADS):
        ref_row = per_season[li + 1]
        for si in range(SEASONS):
            diff = abs(float(corr[si, li]) - float(ref_row[si]))
            if diff > max_diff:
                max_diff = diff
    if max_diff > HAM_SCORES_TOL:
        raise ReplayError(
            f"Ham_scores.json verification failed: max_abs_diff={max_diff:.3e} > {HAM_SCORES_TOL:.1e}"
        )
    return float(max_diff)


def _verify_ham_cells_csv_ref(ham_f64: Any, truth_f64: Any, cells_path: Path) -> float:
    """Independently verify 264-cell Ham RMSE against a cells.csv reference file."""
    import numpy as np

    _require_regular_file(cells_path, cells_path.name)
    rmse_ref_map: Dict[Tuple[int, int], float] = {}
    try:
        with cells_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            if not fieldnames:
                raise ReplayError("Ham cells CSV is missing header row")
            if len(set(fieldnames)) != len(fieldnames):
                raise ReplayError("Ham cells CSV contains duplicate column names")
            required_cols = {"lead", "month", "method", "rmse"}
            missing_cols = sorted(required_cols - set(fieldnames))
            if missing_cols:
                raise ReplayError(f"Ham cells CSV missing required columns: {missing_cols}")

            has_target_months = "target_months" in fieldnames
            has_n = "n" in fieldnames

            for row_num, row in enumerate(reader, start=2):
                if None in row:
                    raise ReplayError(f"Malformed row {row_num} in Ham cells CSV (extra columns)")
                if row.get("method") != "ham":
                    continue

                raw_lead = row.get("lead")
                raw_month = row.get("month")
                raw_rmse = row.get("rmse")
                if not isinstance(raw_lead, str) or _ASCII_INT_RE.fullmatch(raw_lead) is None:
                    raise ReplayError(f"Invalid lead at row {row_num} in Ham cells CSV")
                lead = int(raw_lead)
                if lead == 1:
                    continue
                if not (LEAD_START <= lead < LEAD_START + LEADS):
                    raise ReplayError(f"Unexpected Ham lead {lead} at row {row_num} in cells CSV")

                if not isinstance(raw_month, str) or _ASCII_INT_RE.fullmatch(raw_month) is None:
                    raise ReplayError(f"Invalid month at row {row_num} in Ham cells CSV")
                month = int(raw_month)
                if not (1 <= month <= SEASONS):
                    raise ReplayError(f"Unexpected Ham month {month} at row {row_num} in cells CSV")

                if has_target_months and row.get("target_months") != str(MONTHS_FIXED):
                    raise ReplayError(
                        f"Unexpected target_months for Ham at L={lead}, M={month}"
                    )
                if has_n and row.get("n") != str(EVAL_YEARS):
                    raise ReplayError(f"Unexpected n for Ham at L={lead}, M={month}")

                if not isinstance(raw_rmse, str) or not raw_rmse:
                    raise ReplayError(f"Missing Ham rmse at L={lead}, M={month} in cells CSV")
                try:
                    rmse_val = float(raw_rmse)
                except ValueError as exc:
                    raise ReplayError(
                        f"Invalid Ham rmse at L={lead}, M={month} in cells CSV"
                    ) from exc
                if not math.isfinite(rmse_val) or rmse_val < 0.0:
                    raise ReplayError(
                        f"Non-finite or negative Ham rmse at L={lead}, M={month} in cells CSV"
                    )

                cell_key = (lead, month)
                if cell_key in rmse_ref_map:
                    raise ReplayError(
                        f"Duplicate Ham cell entry at L={lead}, M={month} in cells CSV"
                    )
                rmse_ref_map[cell_key] = rmse_val
    except ReplayError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ReplayError(f"Failed to read Ham cells CSV: {exc}") from exc

    expected_cells = {
        (lead, month)
        for lead in range(LEAD_START, LEAD_START + LEADS)
        for month in range(1, 1 + SEASONS)
    }
    if set(rmse_ref_map.keys()) != expected_cells:
        raise ReplayError(
            f"Ham cells CSV does not cover all {len(expected_cells)} cells (got {len(rmse_ref_map)})"
        )

    rmse_max_diff = 0.0
    for li in range(LEADS):
        lead = LEAD_START + li
        for si in range(SEASONS):
            month = si + 1
            err = ham_f64[:, si, li] - truth_f64[:, si, li]
            actual_rmse = math.sqrt(float(np.mean(err * err)))
            if not math.isfinite(actual_rmse):
                raise ReplayError(f"Non-finite Ham RMSE at L={lead}, M={month}")
            diff = abs(actual_rmse - rmse_ref_map[(lead, month)])
            if diff > rmse_max_diff:
                rmse_max_diff = diff

    if rmse_max_diff > HAM_SCORES_TOL:
        raise ReplayError(
            f"Ham cells CSV RMSE verification failed: rmse_max_abs_diff={rmse_max_diff:.3e} "
            f"> {HAM_SCORES_TOL:.1e}"
        )
    return float(rmse_max_diff)


def _build_deduplicated_windows(
    sst_raw: Any,
    t300_raw: Any,
    wet: Any,
) -> Tuple[Any, Any, Any]:
    """Map (row=2+y, start=23-L+k, k=0..11) directly into deduplicated 3-month windows."""
    import numpy as np

    key_to_uid: Dict[int, int] = {}
    windows: List[Any] = []
    months: List[int] = []
    cell_uid = np.empty(EVAL_CUBE_SHAPE, dtype=np.int64)

    for y in range(EVAL_YEARS):
        row = GODAS_FIRST_TARGET_ROW + y
        for k in range(SEASONS):
            for li in range(LEADS):
                lead = LEAD_START + li
                start = 23 - lead + k
                if start < 0 or start + MONTHS_FIXED > RAW_RECORD_MONTHS:
                    raise ReplayError(
                        f"Window bounds exceeded for y={y}, season={k}, lead={lead}: start={start}"
                    )
                abs_start = 12 * row + start
                cal_month = (start + MONTHS_FIXED - 1) % 12
                if abs_start not in key_to_uid:
                    uid = len(windows)
                    key_to_uid[abs_start] = uid
                    sst_win = sst_raw[row, start : start + MONTHS_FIXED]
                    t300_win = t300_raw[row, start : start + MONTHS_FIXED]
                    win = np.stack([sst_win, t300_win], axis=1).astype(np.float32, copy=True)
                    win = np.where(wet[None, :, :, :], win, np.float32(0.0))
                    windows.append(win)
                    months.append(cal_month)
                else:
                    uid = key_to_uid[abs_start]
                    if months[uid] != cal_month:
                        raise ReplayError(
                            f"Calendar month mismatch on deduplicated window abs_start={abs_start}"
                        )
                cell_uid[y, k, li] = uid

    x_unique = np.ascontiguousarray(np.stack(windows, axis=0), dtype=np.float32)
    month_unique = np.ascontiguousarray(np.asarray(months, dtype=np.int64))
    return x_unique, month_unique, cell_uid


def _replay_models(
    run_root: Path,
    freeze: Mapping[str, Any],
    arrays: Mapping[str, Any],
    x_unique: Any,
    month_unique: Any,
    wet: Any,
    cell_uid: Any,
    *,
    threads: int,
    batch_size: int,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    from ocean.models import build as build_model

    torch.set_num_threads(int(threads))
    try:
        if hasattr(torch, "get_num_interop_threads") and torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    n_unique = int(x_unique.shape[0])
    x_tensor = torch.from_numpy(x_unique)
    month_tensor = torch.from_numpy(month_unique)
    wet_one_tensor = torch.from_numpy(np.ascontiguousarray(wet[None, :, :, :], dtype=bool))
    lead_grid = np.broadcast_to(
        np.arange(LEADS, dtype=np.int64)[None, None, :],
        EVAL_CUBE_SHAPE,
    )

    active_models: List[str] = list(freeze["models"])
    global_max_err = 0.0
    by_model: Dict[str, Dict[str, Any]] = {}
    states_replayed = 0
    cells_per_state = EVAL_YEARS * SEASONS * LEADS

    for model_name in active_models:
        model_max_err = 0.0
        seed_errors: Dict[str, float] = {}
        saved_stack = arrays[model_name]

        for s_idx, seed in enumerate(SEEDS):
            s_key = str(seed)
            rel_weight = freeze["refit"][model_name][s_key]["model_path"]
            weight_path = _safe_relative_path(run_root, rel_weight, rel_weight)
            _require_regular_file(weight_path, rel_weight, non_empty=True)

            state = torch.load(str(weight_path), map_location="cpu", weights_only=True)
            if not isinstance(state, Mapping):
                raise ReplayError(f"Checkpoint is not a state_dict mapping: {rel_weight}")
            for param_key, param_val in state.items():
                if not isinstance(param_key, str) or not isinstance(param_val, torch.Tensor):
                    raise ReplayError(f"Invalid state_dict entry in {rel_weight}")
                if param_val.is_floating_point() and not bool(
                    torch.isfinite(param_val).all().item()
                ):
                    raise ReplayError(f"Non-finite tensor {param_key!r} in {rel_weight}")

            model = build_model(model_name, months=MONTHS_FIXED)
            model.to(torch.device("cpu"))
            model.load_state_dict(state, strict=True)
            model.eval()

            out_unique = np.empty((n_unique, LEADS), dtype=np.float32)
            with torch.inference_mode():
                for start in range(0, n_unique, batch_size):
                    stop = min(start + batch_size, n_unique)
                    b_len = stop - start
                    xb = x_tensor[start:stop]
                    mb = month_tensor[start:stop]
                    wb = wet_one_tensor.expand(b_len, -1, -1, -1).contiguous()
                    out = model(xb, mb, wb)
                    out_np = out.detach().cpu().numpy()
                    if out_np.shape != (b_len, LEADS):
                        raise ReplayError(
                            f"Model {model_name}/{seed} returned shape {out_np.shape}, "
                            f"expected {(b_len, LEADS)}"
                        )
                    if not bool(np.all(np.isfinite(out_np))):
                        raise ReplayError(
                            f"Model {model_name}/{seed} produced non-finite replay outputs"
                        )
                    out_unique[start:stop] = out_np.astype(np.float32, copy=False)

            replayed_cube = out_unique[cell_uid, lead_grid].astype(np.float64, copy=False)
            saved_cube = saved_stack[s_idx]
            max_err = float(np.max(np.abs(replayed_cube - saved_cube)))
            if not math.isfinite(max_err) or max_err > REPLAY_TOL:
                raise ReplayError(
                    f"Replay error exceeded tolerance for {model_name}/{seed}: "
                    f"max_abs_err={max_err:.3e} > {REPLAY_TOL:.1e}"
                )

            seed_errors[s_key] = max_err
            if max_err > model_max_err:
                model_max_err = max_err
            if max_err > global_max_err:
                global_max_err = max_err
            states_replayed += 1

        by_model[model_name] = {
            "max_abs_err": model_max_err,
            "by_seed_max_abs_err": seed_errors,
        }

    return {
        "unique_windows": n_unique,
        "cells_per_model_seed": cells_per_state,
        "model_seed_states_replayed": states_replayed,
        "total_cells_verified": states_replayed * cells_per_state,
        "total_unique_forwards": states_replayed * n_unique,
        "tolerance": REPLAY_TOL,
        "max_abs_err": global_max_err,
        "by_model": by_model,
    }


def verify_final(
    root: Union[Path, str],
    data_dir: Union[Path, str],
    ham_dir: Union[Path, str],
    *,
    threads: int = 4,
    batch_size: int = 64,
    ham_ref: Optional[Union[Path, str]] = None,
    ham_cells_ref: Optional[Union[Path, str]] = None,
    package_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Independently verify selection, freeze, refit, raw GODAS/Ham labels, and full replay."""
    import numpy as np

    if not _is_strict_int(threads) or threads < 1:
        raise ReplayError(f"threads must be a positive integer, got {threads!r}")
    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ReplayError(f"batch_size must be a positive integer, got {batch_size!r}")

    run_root = Path(root)
    data_path = Path(data_dir)
    ham_path = Path(ham_dir)
    # Allow top-level data/ham mount symlinks (e.g. shared read-only cluster mounts).
    if not data_path.is_dir():
        raise ReplayError("GODAS data directory does not exist")
    if not ham_path.is_dir():
        raise ReplayError("Ham benchmark directory does not exist")
    pkg_dir = _resolve_package_dir(package_dir)

    sel_report, sel_ctx = _verify_selection_internal(run_root, package_dir=pkg_dir)
    active_models: Tuple[str, ...] = sel_ctx["active_models"]
    primary: str = sel_ctx["primary"]
    static_required: bool = sel_ctx["static_required"]

    freeze, freeze_sha, refit_verified, freeze_code_count, unfrozen_files = (
        _verify_freeze_and_refit(run_root, sel_ctx, pkg_dir)
    )

    arrays, pred_sha, eval_summary = _load_eval_predictions_and_summary(
        run_root, active_models, primary, static_required, freeze_sha
    )

    sst_raw, t300_raw, wet, godas_truth = _read_godas_raw(data_path)
    truth_max_err = float(np.max(np.abs(arrays["truth"] - godas_truth.astype(np.float64))))
    if not math.isfinite(truth_max_err) or truth_max_err > HAM_TOL:
        raise ReplayError(
            f"GODAS truth mismatch: max_abs_err={truth_max_err:.3e} > {HAM_TOL:.1e}"
        )

    ham_raw = _read_ham_gdat(ham_path)
    ham_max_err = float(np.max(np.abs(arrays["Ham"] - ham_raw.astype(np.float64))))
    if not math.isfinite(ham_max_err) or ham_max_err > HAM_TOL:
        raise ReplayError(
            f"Ham combination.gdat mismatch: max_abs_err={ham_max_err:.3e} > {HAM_TOL:.1e}"
        )

    ham_scores_checked = False
    ham_scores_max_diff: Optional[float] = None
    if ham_ref is not None:
        ham_ref_path = Path(ham_ref)
        ham_scores_max_diff = _verify_ham_scores_ref(
            arrays["Ham"], arrays["truth"], ham_ref_path
        )
        _assert_close(
            ham_scores_max_diff,
            eval_summary["ham_check"]["max_abs_diff"],
            "eval/summary.json.ham_check.max_abs_diff",
            tol=HAM_CROSS_CHECK_TOL,
            rel_tol=HAM_CROSS_CHECK_TOL,
        )
        ham_scores_checked = True

    ham_cells_checked = False
    ham_rmse_max_diff: Optional[float] = None
    resolved_cells_path: Optional[Path] = None
    if ham_cells_ref is not None:
        resolved_cells_path = Path(ham_cells_ref)
    elif ham_ref is not None:
        sibling_cells = Path(ham_ref).with_name("cells.csv")
        if sibling_cells.is_file():
            resolved_cells_path = sibling_cells
    if resolved_cells_path is not None:
        ham_rmse_max_diff = _verify_ham_cells_csv_ref(
            arrays["Ham"], arrays["truth"], resolved_cells_path
        )
        _assert_close(
            ham_rmse_max_diff,
            eval_summary["ham_check"]["rmse_max_abs_diff"],
            "eval/summary.json.ham_check.rmse_max_abs_diff",
            tol=HAM_CROSS_CHECK_TOL,
            rel_tol=HAM_CROSS_CHECK_TOL,
        )
        ham_cells_checked = True

    x_unique, month_unique, cell_uid = _build_deduplicated_windows(sst_raw, t300_raw, wet)
    replay_stats = _replay_models(
        run_root,
        freeze,
        arrays,
        x_unique,
        month_unique,
        wet,
        cell_uid,
        threads=threads,
        batch_size=batch_size,
    )

    recomputed_metrics: Dict[str, Dict[str, float]] = {
        "Ham": _compute_eval_cube_metrics(arrays["Ham"], arrays["truth"], "Ham")
    }
    for model_name in active_models:
        ens_mean = np.mean(arrays[model_name], axis=0, dtype=np.float64)
        recomputed_metrics[model_name] = _compute_eval_cube_metrics(
            ens_mean, arrays["truth"], model_name
        )

    rec_metrics = eval_summary["metrics"]
    _check_exact_keys(rec_metrics, set(recomputed_metrics.keys()), "eval/summary.json.metrics")
    for key, exp_map in recomputed_metrics.items():
        rec_map = rec_metrics[key]
        if not isinstance(rec_map, dict):
            raise ReplayError(f"eval/summary.json metrics[{key}] must be a mapping")
        _check_exact_keys(rec_map, _SUMMARY_METRIC_KEYS, f"eval/summary.json.metrics[{key}]")
        for metric_name in _SUMMARY_METRIC_KEYS:
            _assert_close(
                exp_map[metric_name],
                rec_map[metric_name],
                f"eval/summary.json.metrics[{key}].{metric_name}",
                tol=SUMMARY_METRIC_TOL,
                rel_tol=SUMMARY_METRIC_TOL,
            )

    report: Dict[str, Any] = {
        "stage": "final",
        "status": "passed",
        "passed": True,
        "godas_accessed": True,
        "primary": primary,
        "static_required": static_required,
        "models": list(active_models),
        "seeds": list(SEEDS),
        "months": MONTHS_FIXED,
        "unfrozen_package_files": unfrozen_files,
        "checks": {
            "selection_verified": True,
            "freeze_verified": True,
            "freeze_code_exact_match": len(unfrozen_files) == 0,
            "refit_verified": True,
            "source_digests_verified": True,
            "predictions_digest_verified": True,
            "godas_raw_overlap_verified": True,
            "godas_truth_verified": True,
            "ham_gdat_verified": True,
            "ham_scores_ref_checked": ham_scores_checked,
            "ham_cells_ref_checked": ham_cells_checked,
            "replay_within_tolerance": True,
            "summary_metrics_verified": True,
        },
        "labels": {
            "godas_truth_max_abs_err": truth_max_err,
            "ham_gdat_max_abs_err": ham_max_err,
            "tolerance": HAM_TOL,
            "ham_scores_max_abs_diff": ham_scores_max_diff,
            "ham_rmse_max_abs_diff": ham_rmse_max_diff,
        },
        "replay": replay_stats,
        "digests": {
            "selection_sha256": sel_ctx["selection_sha256"],
            "freeze_sha256": freeze_sha,
            "predictions_sha256": pred_sha,
            "dev_summary_csv_sha256": sel_ctx["dev_summary_csv_sha256"],
            "code_digest": sel_ctx["dev_code_digest"],
            "data_digest_sha256": sel_ctx["dev_data_digest"]["sha256"],
            "refit_states_verified": refit_verified,
            "freeze_code_files_verified": freeze_code_count,
            "unfrozen_package_files": unfrozen_files,
            "dev_files_verified": sel_report["digests"]["dev_files_verified"],
        },
        "publishable_summary": {
            "primary": primary,
            "static_required": static_required,
            "eval_years": EVAL_YEARS,
            "cells_per_cube": SEASONS * LEADS,
            "models": list(active_models),
            "chosen": {
                m: {
                    "epoch": sel_ctx["chosen"][m]["epoch"],
                    "step": sel_ctx["chosen"][m]["step"],
                }
                for m in active_models
            },
            "metrics": recomputed_metrics,
        },
    }
    return report


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {value}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean.replay",
        description="Independently verify selection, freeze, and GODAS model replay.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Private run directory.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("selection", "final"),
        help="Verification stage ('selection' never accesses GODAS).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Data directory containing GODAS NetCDF files (final stage only).",
    )
    parser.add_argument(
        "--ham",
        type=Path,
        default=None,
        help="Ham benchmark directory containing combination.gdat files (final stage only).",
    )
    parser.add_argument(
        "--ham-ref",
        type=Path,
        default=None,
        help="Optional Ham_scores.json path for extra correlation check (final stage only).",
    )
    parser.add_argument(
        "--ham-cells-ref",
        type=Path,
        default=None,
        help="Optional cells.csv path for extra Ham RMSE check (final stage only).",
    )
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=4,
        help="CPU thread count for PyTorch replay inference (default: 4).",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=64,
        help="Replay inference batch size (default: 64).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional report output path (default: RUN/review/{stage}.json).",
    )
    return parser


def _check_output_path_not_symlink(run_root: Path, out_path: Path, is_default_out: bool) -> None:
    if is_default_out and (run_root / "review").is_symlink():
        raise ReplayError("Symlink rejected for review directory")
    if out_path.parent.is_symlink():
        raise ReplayError("Symlink rejected for output directory")
    if out_path.is_symlink():
        raise ReplayError("Symlink rejected for output file")
    if out_path.exists() and not out_path.is_file():
        raise ReplayError("Output path exists and is not a regular file")


def _is_existing_passed_report(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        parsed, _ = _load_json_strict(path, path.name)
    except ReplayError:
        return False
    return bool(parsed.get("passed") is True and parsed.get("status") == "passed")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m ocean.replay`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    run_root = Path(args.root)
    is_default_out = args.out is None
    out_path = args.out if args.out is not None else (run_root / "review" / f"{args.stage}.json")
    had_passed = False
    sensitive = (
        run_root,
        args.data,
        args.ham,
        args.ham_ref,
        args.ham_cells_ref,
        args.out,
        Path(__file__).resolve().parent,
    )

    try:
        _require_regular_dir(run_root, "run root")
        _check_output_path_not_symlink(run_root, out_path, is_default_out)
        had_passed = _is_existing_passed_report(out_path)

        if args.stage == "selection":
            if (
                args.data is not None
                or args.ham is not None
                or args.ham_ref is not None
                or args.ham_cells_ref is not None
            ):
                raise ReplayError(
                    "--data, --ham, --ham-ref, and --ham-cells-ref are forbidden for --stage selection"
                )
            report = verify_selection(run_root)
        elif args.stage == "final":
            if args.data is None or args.ham is None:
                raise ReplayError("--data and --ham are required for --stage final")
            report = verify_final(
                run_root,
                args.data,
                args.ham,
                threads=args.threads,
                batch_size=args.batch_size,
                ham_ref=args.ham_ref,
                ham_cells_ref=args.ham_cells_ref,
            )
        else:  # pragma: no cover
            raise ReplayError(f"Unsupported stage: {args.stage!r}")

        _atomic_write_json(out_path, report)
        if args.stage == "selection":
            print(
                f"replay stage=selection status=passed primary={report['primary']} "
                f"static_required={report['static_required']} "
                f"models={len(report['models'])} seed_runs={report['counts']['seed_runs']}"
            )
        else:
            replay = report["replay"]
            labels = report["labels"]
            print(
                f"replay stage=final status=passed primary={report['primary']} "
                f"states={replay['model_seed_states_replayed']} "
                f"unique_windows={replay['unique_windows']} "
                f"cells={replay['total_cells_verified']} "
                f"max_abs_err={replay['max_abs_err']:.3e} "
                f"truth_err={labels['godas_truth_max_abs_err']:.3e} "
                f"ham_err={labels['ham_gdat_max_abs_err']:.3e} "
                f"unfrozen={len(report['unfrozen_package_files'])}"
            )
        return EXIT_OK
    except Exception as exc:
        clean_err = _sanitize_message(str(exc), sensitive_paths=sensitive)
        can_write_failed = (
            not run_root.is_symlink()
            and run_root.is_dir()
            and not out_path.parent.is_symlink()
            and (not is_default_out or not (run_root / "review").is_symlink())
            and (is_default_out or out_path.parent.is_dir())
        )
        if can_write_failed:
            failed_path = out_path.with_name(f"{out_path.stem}.failed.json")
            if failed_path != out_path and not failed_path.is_symlink():
                try:
                    _atomic_write_json(
                        failed_path,
                        {
                            "stage": str(args.stage),
                            "status": "failed",
                            "passed": False,
                            "error_type": type(exc).__name__,
                            "error": clean_err,
                            "preserved_previous_pass": had_passed,
                        },
                    )
                except (OSError, ReplayError):
                    pass
        print(f"ocean.replay failed ({args.stage}): {clean_err}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BASE_MODELS",
    "ABC_MODELS",
    "STATIC_MODEL",
    "ALL_MODELS",
    "SEEDS",
    "EPOCHS",
    "STEPS",
    "CORE_CODE_RELPATHS",
    "SELECTION_CODE_RELPATHS",
    "REQUIRED_FREEZE_CODE_FILES",
    "REPLAY_TOL",
    "HAM_TOL",
    "ReplayError",
    "verify_selection",
    "verify_final",
    "main",
]
