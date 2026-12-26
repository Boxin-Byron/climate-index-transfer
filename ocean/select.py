"""Independent validation, scoring, and model selection on development runs.

Usage:
    python -B -m ocean.select --root RUN
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit("Run as module: python -B -m ocean.select --root RUN")

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import zipfile

import numpy as np

BASE_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
ABC_MODELS: Tuple[str, ...] = ("A", "B", "C")
STATIC_MODEL: str = "S"
ALL_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu", "S")

SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
EPOCHS: Tuple[int, ...] = (4, 8, 12)
STEPS: Tuple[int, ...] = (0, 24, 72, 144, 240)

N_YEARS: int = 23
N_SEASONS: int = 12
N_LEADS: int = 22
CUBE_SHAPE: Tuple[int, int, int] = (N_YEARS, N_SEASONS, N_LEADS)
PRED_SHAPE: Tuple[int, int, int, int, int] = (
    len(EPOCHS),
    len(STEPS),
    N_YEARS,
    N_SEASONS,
    N_LEADS,
)
LONG_LEAD_SLICE: slice = slice(11, 22)

EXPECTED_MONTHS: int = 3
EXPECTED_TRAIN_CONFIG: Dict[str, Any] = {
    "months": EXPECTED_MONTHS,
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
CORE_CODE_RELPATHS: Tuple[str, ...] = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
)
DEV_ARCHIVE_NAMES: Tuple[str, ...] = ("CMIP5", "SODA")
REFIT_ARCHIVE_NAMES: Tuple[str, ...] = ("SODA",)
DEV_ISSUE_COUNT_KEYS: Tuple[str, ...] = (
    "cmip5_train",
    "soda_dev_train",
    "soda_dev_val",
)
REFIT_ISSUE_COUNT_KEYS: Tuple[str, ...] = ("soda_refit",)
ARCHIVE_ARRAY_KEYS: Tuple[str, ...] = ("fields", "labels", "wet", "lat", "lon")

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

EXIT_OK: int = 0
EXIT_ERROR: int = 1
EXIT_NEED_STATIC: int = 3

_HEX_LOWER = frozenset("0123456789abcdef")
_ABC_RANK: Dict[str, int] = {model: idx for idx, model in enumerate(ABC_MODELS)}
_CONFIG_INT_KEYS: Tuple[str, ...] = ("months", "pre_epochs", "batch_size")
_CONFIG_FLOAT_KEYS: Tuple[str, ...] = ("pre_lr", "ft_lr", "weight_decay", "grad_clip")
_CONFIG_INT_LIST_KEYS: Tuple[str, ...] = (
    "pre_checkpoints",
    "ft_steps",
    "cmip5_train_range",
    "soda_dev_train_range",
    "soda_dev_val_range",
    "soda_refit_range",
)
_SELECTION_KEYS = frozenset(
    {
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
)
_CHOSEN_KEYS = frozenset(
    {"epoch", "step", "rmse", "ensemble_r", "ensemble_rmse", "long_r", "long_rmse"}
)
_DIGEST_KEYS = frozenset({"dev", "dev_summary_csv", "code", "code_digest", "data"})
_DEV_RMSE_TOL: float = 1e-9
_VERIFY_METRIC_TOL: float = 1e-12


class ValidationError(ValueError):
    """Raised when development artifacts fail integrity or schema checks."""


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


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_LOWER for ch in value)
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, rel_label: Optional[str] = None) -> str:
    label = rel_label if rel_label is not None else path.name
    if path.is_symlink() or not path.is_file():
        raise ValidationError(f"Expected regular file: {label}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_package_dir(package_dir: Optional[Path]) -> Path:
    pkg_dir = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    if not pkg_dir.is_dir():
        raise ValidationError("Package directory does not exist")
    return pkg_dir


def _expected_core_code_digests(package_dir: Path) -> Tuple[Dict[str, str], str]:
    digests: Dict[str, str] = {}
    for rel_posix in CORE_CODE_RELPATHS:
        sub_name = rel_posix.split("/", 1)[1]
        candidate = package_dir / sub_name
        if candidate.is_symlink() or not candidate.is_file():
            raise ValidationError(f"Missing core package source file: {rel_posix}")
        digests[rel_posix] = _sha256_file(candidate, rel_posix)
    combined = _compute_code_digest(digests)
    return digests, combined


def _compute_code_digest(code_sha256: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for rel_posix in sorted(code_sha256):
        hasher.update(f"{rel_posix}:{code_sha256[rel_posix]}\n".encode("utf-8"))
    return hasher.hexdigest()


def _expected_selection_code_digests(
    package_dir: Path,
    core_code_sha256: Mapping[str, str],
) -> Dict[str, str]:
    select_in_pkg = package_dir / "select.py"
    if select_in_pkg.is_file() and not select_in_pkg.is_symlink():
        select_sha = _sha256_file(select_in_pkg, "ocean/select.py")
    else:
        select_sha = _sha256_file(Path(__file__).resolve(), "ocean/select.py")
    merged = {key: str(val) for key, val in core_code_sha256.items()}
    merged["ocean/select.py"] = select_sha
    return merged


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(f"Non-finite JSON constant encountered: {token}")


def _load_json_strict(path: Path, rel_label: str) -> Tuple[Dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise ValidationError(f"Missing JSON file: {rel_label}")
    raw_bytes = path.read_bytes()
    file_sha = _sha256_bytes(raw_bytes)
    try:
        text = raw_bytes.decode("utf-8")
        parsed = json.loads(text, parse_constant=_reject_json_constant)
    except ValidationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Invalid JSON in {rel_label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValidationError(f"JSON root must be an object in {rel_label}")
    return parsed, file_sha


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dest.parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _render_json_bytes(payload: Mapping[str, Any], label: str) -> bytes:
    try:
        rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Failed to serialize finite JSON for {label}: {exc}") from exc
    return rendered.encode("utf-8")


def _format_float(value: Any) -> str:
    if not _is_finite_number(value):
        raise ValidationError(f"Non-finite float value: {value!r}")
    return repr(float(value))


def _format_optional_float(value: Any) -> str:
    if value is None:
        return ""
    return _format_float(value)


def _render_summary_csv_bytes(
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[bytes, str]:
    lines: List[str] = []

    class _Buffer:
        def write(self, text: str) -> int:
            lines.append(text)
            return len(text)

    writer = csv.writer(_Buffer(), lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow(
            [
                str(row["model"]),
                int(row["epoch"]),
                int(row["step"]),
                _format_float(row["mean_seed_rmse"]),
                _format_optional_float(row["ensemble_r"]),
                _format_float(row["ensemble_rmse"]),
                _format_optional_float(row["long_r"]),
                _format_float(row["long_rmse"]),
                "true" if bool(row["selected"]) else "false",
            ]
        )
    data = "".join(lines).encode("utf-8")
    return data, _sha256_bytes(data)


def _ensure_selection_mutable(run_root: Path) -> None:
    """Refuse to rewrite selection once freeze, refit, or evaluation has started."""
    freeze_path = run_root / "freeze.json"
    if freeze_path.exists() or freeze_path.is_symlink():
        raise ValidationError(
            "Refusing to rewrite selection: freeze.json already exists"
        )

    refit_path = run_root / "refit"
    if refit_path.is_symlink() or (refit_path.exists() and not refit_path.is_dir()):
        raise ValidationError(
            "Refusing to rewrite selection: refit exists and is not a regular directory"
        )
    if refit_path.is_dir():
        try:
            has_refit_entries = any(refit_path.iterdir())
        except OSError as exc:
            raise ValidationError(f"Failed to inspect refit directory: {exc}") from exc
        if has_refit_entries:
            raise ValidationError(
                "Refusing to rewrite selection: refit artifacts already exist"
            )

    eval_path = run_root / "eval"
    if eval_path.is_symlink() or (eval_path.exists() and not eval_path.is_dir()):
        raise ValidationError(
            "Refusing to rewrite selection: eval exists and is not a regular directory"
        )
    if eval_path.is_dir():
        for name in ("predictions.npz", "summary.json"):
            artifact = eval_path / name
            if artifact.exists() or artifact.is_symlink():
                raise ValidationError(
                    f"Refusing to rewrite selection: eval/{name} already exists"
                )
        try:
            has_eval_entries = any(eval_path.iterdir())
        except OSError as exc:
            raise ValidationError(f"Failed to inspect eval directory: {exc}") from exc
        if has_eval_entries:
            raise ValidationError(
                "Refusing to rewrite selection: eval artifacts already exist"
            )


def validate_config_dict(
    config: Any,
    label: str,
    *,
    expected: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate production training config schema, months=3 window, and exact recipe values."""
    ref = EXPECTED_TRAIN_CONFIG if expected is None else expected
    if not isinstance(config, dict):
        raise ValidationError(f"Missing or invalid config mapping in {label}")

    expected_keys = set(ref.keys())
    actual_keys = set(config.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValidationError(
            f"Config keys mismatch in {label} (missing={missing}, extra={extra})"
        )

    raw_months = config.get("months")
    if not _is_strict_int(raw_months) or raw_months != int(ref["months"]):
        raise ValidationError(
            f"Expected {int(ref['months'])}-month input window (months={int(ref['months'])}) "
            f"in {label}, got {raw_months!r}"
        )

    normalized: Dict[str, Any] = {}
    for key in _CONFIG_INT_KEYS:
        val = config[key]
        if not _is_strict_int(val) or val != int(ref[key]):
            raise ValidationError(
                f"Config mismatch for {key} in {label}: expected {int(ref[key])!r}, got {val!r}"
            )
        normalized[key] = int(val)

    for key in _CONFIG_FLOAT_KEYS:
        val = config[key]
        if not _is_finite_number(val) or float(val) != float(ref[key]):
            raise ValidationError(
                f"Config mismatch for {key} in {label}: expected {float(ref[key])!r}, got {val!r}"
            )
        normalized[key] = float(val)

    for key in _CONFIG_INT_LIST_KEYS:
        val = config[key]
        exp_list = [int(x) for x in ref[key]]
        if (
            not isinstance(val, list)
            or not all(_is_strict_int(x) for x in val)
            or [int(x) for x in val] != exp_list
        ):
            raise ValidationError(
                f"Config mismatch for {key} in {label}: expected {exp_list!r}, got {val!r}"
            )
        normalized[key] = [int(x) for x in val]

    return normalized


def validate_code_sha256_and_digest(
    code_sha256: Any,
    code_digest: Any,
    package_dir: Path,
    label: str,
    *,
    expected_code_sha256: Optional[Mapping[str, str]] = None,
    expected_code_digest: Optional[str] = None,
) -> Tuple[Dict[str, str], str]:
    """Validate core ocean/*.py SHA-256 mapping and combined code_digest."""
    if not isinstance(code_sha256, dict):
        raise ValidationError(f"Missing or invalid code_sha256 mapping in {label}")
    expected_keys = set(CORE_CODE_RELPATHS)
    actual_keys = set(code_sha256.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValidationError(
            f"code_sha256 keys mismatch in {label} (missing={missing}, extra={extra})"
        )

    if expected_code_sha256 is None or expected_code_digest is None:
        exp_map, exp_combined = _expected_core_code_digests(package_dir)
    else:
        exp_map = {str(k): str(v) for k, v in expected_code_sha256.items()}
        exp_combined = str(expected_code_digest)

    normalized: Dict[str, str] = {}
    for rel_posix in CORE_CODE_RELPATHS:
        val = code_sha256[rel_posix]
        if not _is_sha256_hex(val):
            raise ValidationError(f"Invalid code_sha256[{rel_posix!r}] in {label}")
        if val != exp_map[rel_posix]:
            raise ValidationError(
                f"Core code digest mismatch for {rel_posix} in {label}"
            )
        normalized[rel_posix] = val

    computed_combined = _compute_code_digest(normalized)
    if not _is_sha256_hex(code_digest):
        raise ValidationError(f"Invalid code_digest in {label}")
    if code_digest != computed_combined or code_digest != exp_combined:
        raise ValidationError(f"Combined code_digest mismatch in {label}")
    return normalized, computed_combined


def validate_data_digest(
    data_digest: Any,
    label: str,
    *,
    expected_archives: Sequence[str],
    expected_issue_keys: Sequence[str],
) -> Dict[str, Any]:
    """Validate path-free content fingerprint produced by ocean.train.build_data_digest."""
    if not isinstance(data_digest, dict):
        raise ValidationError(f"Missing or invalid data_digest mapping in {label}")
    if set(data_digest.keys()) != {"archives", "issue_counts", "sha256"}:
        raise ValidationError(f"Invalid data_digest keys in {label}")

    archives = data_digest["archives"]
    issue_counts = data_digest["issue_counts"]
    overall_sha = data_digest["sha256"]

    if not isinstance(archives, dict):
        raise ValidationError(f"data_digest.archives must be a mapping in {label}")
    expected_arch_set = set(expected_archives)
    if set(archives.keys()) != expected_arch_set:
        raise ValidationError(
            f"data_digest.archives keys mismatch in {label}: "
            f"expected {sorted(expected_arch_set)}, got {sorted(map(str, archives.keys()))}"
        )

    normalized_archives: Dict[str, Dict[str, Any]] = {}
    for arch_name in sorted(expected_arch_set):
        arch = archives[arch_name]
        if not isinstance(arch, dict):
            raise ValidationError(
                f"data_digest.archives[{arch_name}] must be a mapping in {label}"
            )
        if set(arch.keys()) != {"name", "arrays", "sha256"}:
            raise ValidationError(
                f"Invalid keys in data_digest.archives[{arch_name}] in {label}"
            )
        if arch["name"] != arch_name:
            raise ValidationError(
                f"Archive name mismatch in data_digest.archives[{arch_name}] in {label}"
            )
        arrays = arch["arrays"]
        if not isinstance(arrays, dict) or set(arrays.keys()) != set(ARCHIVE_ARRAY_KEYS):
            raise ValidationError(
                f"Invalid arrays keys in data_digest.archives[{arch_name}] in {label}"
            )
        arch_hasher = hashlib.sha256()
        arch_hasher.update(f"archive={arch_name}\n".encode("utf-8"))
        normalized_arrays: Dict[str, Dict[str, Any]] = {}
        for attr in ARCHIVE_ARRAY_KEYS:
            entry = arrays[attr]
            if not isinstance(entry, dict) or set(entry.keys()) != {"shape", "dtype", "sha256"}:
                raise ValidationError(
                    f"Invalid array digest entry {arch_name}.{attr} in {label}"
                )
            shape = entry["shape"]
            dtype = entry["dtype"]
            arr_sha = entry["sha256"]
            if (
                not isinstance(shape, list)
                or not shape
                or not all(_is_strict_int(d) and d >= 0 for d in shape)
            ):
                raise ValidationError(
                    f"Invalid shape in data_digest {arch_name}.{attr} in {label}"
                )
            if not isinstance(dtype, str) or not dtype:
                raise ValidationError(
                    f"Invalid dtype in data_digest {arch_name}.{attr} in {label}"
                )
            if not _is_sha256_hex(arr_sha):
                raise ValidationError(
                    f"Invalid sha256 in data_digest {arch_name}.{attr} in {label}"
                )
            shape_clean = [int(d) for d in shape]
            normalized_arrays[attr] = {
                "shape": shape_clean,
                "dtype": dtype,
                "sha256": arr_sha,
            }
            arch_hasher.update(
                f"{attr}:{shape_clean}:{dtype}:{arr_sha}\n".encode("utf-8")
            )
        arch_sha = arch["sha256"]
        if not _is_sha256_hex(arch_sha) or arch_sha != arch_hasher.hexdigest():
            raise ValidationError(
                f"Archive sha256 mismatch for {arch_name} in data_digest ({label})"
            )
        normalized_archives[arch_name] = {
            "name": arch_name,
            "arrays": normalized_arrays,
            "sha256": arch_sha,
        }

    if not isinstance(issue_counts, dict):
        raise ValidationError(f"data_digest.issue_counts must be a mapping in {label}")
    expected_issue_set = set(expected_issue_keys)
    if set(issue_counts.keys()) != expected_issue_set:
        raise ValidationError(
            f"data_digest.issue_counts keys mismatch in {label}: "
            f"expected {sorted(expected_issue_set)}, got {sorted(map(str, issue_counts.keys()))}"
        )
    normalized_counts: Dict[str, int] = {}
    for key in sorted(expected_issue_set):
        count = issue_counts[key]
        if not _is_strict_int(count) or count <= 0:
            raise ValidationError(
                f"Invalid issue count for {key} in data_digest ({label}): {count!r}"
            )
        normalized_counts[key] = int(count)

    combined = hashlib.sha256()
    for arch_name in sorted(normalized_archives):
        combined.update(
            f"archive:{arch_name}:{normalized_archives[arch_name]['sha256']}\n".encode("utf-8")
        )
    for key in sorted(normalized_counts):
        combined.update(f"issues:{key}:{normalized_counts[key]}\n".encode("utf-8"))
    if not _is_sha256_hex(overall_sha) or overall_sha != combined.hexdigest():
        raise ValidationError(f"Combined data_digest sha256 mismatch in {label}")

    return {
        "archives": normalized_archives,
        "issue_counts": normalized_counts,
        "sha256": overall_sha,
    }


def _validate_shape_field(
    value: Any,
    expected: Sequence[int],
    field_name: str,
    label: str,
) -> None:
    exp_list = [int(d) for d in expected]
    if (
        not isinstance(value, list)
        or not all(_is_strict_int(d) for d in value)
        or [int(d) for d in value] != exp_list
    ):
        raise ValidationError(
            f"Invalid {field_name} in {label}: expected {exp_list}, got {value!r}"
        )


def _validate_optional_telemetry(manifest: Mapping[str, Any], label: str) -> None:
    if "threads" in manifest:
        threads = manifest["threads"]
        if not _is_strict_int(threads) or threads < 1:
            raise ValidationError(f"Invalid threads in {label}: {threads!r}")
    if "resumed" in manifest:
        resumed = manifest["resumed"]
        if not _is_strict_bool(resumed):
            raise ValidationError(f"Invalid resumed flag in {label}: {resumed!r}")
    for key in ("elapsed_sec", "cmip5_sec", "soda_sec"):
        if key in manifest:
            val = manifest[key]
            if not _is_finite_number(val) or float(val) < 0.0:
                raise ValidationError(f"Invalid {key} in {label}: {val!r}")


def _validate_params(manifest: Mapping[str, Any], label: str) -> Dict[str, int]:
    total = manifest.get("params_total")
    trainable = manifest.get("params_trainable")
    if not _is_strict_int(total) or total < 1:
        raise ValidationError(f"Invalid params_total in {label}: {total!r}")
    if not _is_strict_int(trainable) or trainable < 1 or trainable > total:
        raise ValidationError(f"Invalid params_trainable in {label}: {trainable!r}")
    return {
        "params_total": int(total),
        "params_trainable": int(trainable),
    }


def _validate_dev_rmse_map(
    raw_dev_rmse: Any,
    pred_f64: np.ndarray,
    truth_f64: np.ndarray,
    label: str,
) -> None:
    if not isinstance(raw_dev_rmse, dict):
        raise ValidationError(f"Missing or invalid dev_rmse mapping in {label}")
    expected_ep_keys = {str(ep) for ep in EPOCHS}
    if set(raw_dev_rmse.keys()) != expected_ep_keys:
        raise ValidationError(
            f"Invalid dev_rmse epoch keys in {label}: expected {sorted(expected_ep_keys)}, "
            f"got {sorted(map(str, raw_dev_rmse.keys()))}"
        )
    expected_st_keys = {str(st) for st in STEPS}
    for e_idx, epoch in enumerate(EPOCHS):
        ep_key = str(epoch)
        step_map = raw_dev_rmse[ep_key]
        if not isinstance(step_map, dict) or set(step_map.keys()) != expected_st_keys:
            raise ValidationError(f"Invalid dev_rmse step keys for epoch={epoch} in {label}")
        for s_idx, step in enumerate(STEPS):
            st_key = str(step)
            recorded = step_map[st_key]
            if not _is_finite_number(recorded) or float(recorded) < 0.0:
                raise ValidationError(
                    f"Invalid dev_rmse[{ep_key}][{st_key}] in {label}: {recorded!r}"
                )
            recomputed = float(np.mean(rmse_cells(pred_f64[e_idx, s_idx], truth_f64)))
            if not math.isclose(float(recorded), recomputed, rel_tol=0.0, abs_tol=_DEV_RMSE_TOL):
                raise ValidationError(
                    f"dev_rmse mismatch at epoch={epoch}, step={step} in {label}: "
                    f"recorded={float(recorded):.12g}, recomputed={recomputed:.12g}"
                )


def _validate_truth_variance(truth: np.ndarray) -> None:
    if bool(np.any(np.all(truth == truth[0:1], axis=0))):
        raise ValidationError("Truth cube contains zero-variance or non-finite cells")
    centered = truth - np.mean(truth, axis=0, keepdims=True)
    sum_sq = np.sum(centered * centered, axis=0)
    if not np.all(np.isfinite(sum_sq)) or bool(np.any(sum_sq <= 0.0)):
        raise ValidationError("Truth cube contains zero-variance or non-finite cells")


def rmse_cells(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Compute per-(season, lead) RMSE in float64 across the year axis."""
    pred_f = np.asarray(pred, dtype=np.float64)
    truth_f = np.asarray(truth, dtype=np.float64)
    if pred_f.shape != CUBE_SHAPE or truth_f.shape != CUBE_SHAPE:
        raise ValidationError(
            f"Expected cube shape {CUBE_SHAPE}, got pred={pred_f.shape}, truth={truth_f.shape}"
        )
    diff = pred_f - truth_f
    out = np.sqrt(np.mean(diff * diff, axis=0))
    if not np.all(np.isfinite(out)):
        raise ValidationError("Non-finite RMSE encountered")
    return out


def pearson_r_cells(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    allow_undefined: bool = False,
) -> np.ndarray:
    """Compute per-(season, lead) Pearson r in float64 across the year axis.

    When allow_undefined is False (default), any zero-variance cell in pred or
    truth raises ValidationError. When allow_undefined is True, zero-variance
    cells in truth still raise ValidationError, while zero-variance cells in
    pred produce NaN at those cells without raising.
    """
    pred_f = np.asarray(pred, dtype=np.float64)
    truth_f = np.asarray(truth, dtype=np.float64)
    if pred_f.shape != CUBE_SHAPE or truth_f.shape != CUBE_SHAPE:
        raise ValidationError(
            f"Expected cube shape {CUBE_SHAPE}, got pred={pred_f.shape}, truth={truth_f.shape}"
        )
    if not np.all(np.isfinite(pred_f)) or not np.all(np.isfinite(truth_f)):
        raise ValidationError("Non-finite values encountered in Pearson r inputs")

    p_const = np.all(pred_f == pred_f[0:1], axis=0)
    t_const = np.all(truth_f == truth_f[0:1], axis=0)
    p_centered = pred_f - np.mean(pred_f, axis=0, keepdims=True)
    t_centered = truth_f - np.mean(truth_f, axis=0, keepdims=True)
    p_ss = np.sum(p_centered * p_centered, axis=0)
    t_ss = np.sum(t_centered * t_centered, axis=0)

    if not np.all(np.isfinite(t_ss)) or bool(np.any(t_ss <= 0.0)) or bool(np.any(t_const)):
        raise ValidationError("Undefined Pearson r: zero-variance or non-finite truth cell")
    if not np.all(np.isfinite(p_ss)):
        raise ValidationError("Undefined Pearson r: non-finite prediction variance")

    if not allow_undefined:
        if bool(np.any(p_ss <= 0.0)) or bool(np.any(p_const)):
            raise ValidationError("Undefined Pearson r: zero-variance or non-finite cell")
        denom = np.sqrt(p_ss) * np.sqrt(t_ss)
        if not np.all(np.isfinite(denom)) or bool(np.any(denom <= 0.0)):
            raise ValidationError("Undefined Pearson r: non-positive or non-finite denominator")
        numer = np.sum(p_centered * t_centered, axis=0)
        corr = numer / denom
        if not np.all(np.isfinite(corr)):
            raise ValidationError("Non-finite Pearson r encountered")
        return np.clip(corr, -1.0, 1.0)

    corr = np.full((N_SEASONS, N_LEADS), np.nan, dtype=np.float64)
    valid_mask = (p_ss > 0.0) & (~p_const)
    if bool(np.any(valid_mask)):
        denom_v = np.sqrt(p_ss[valid_mask]) * np.sqrt(t_ss[valid_mask])
        if not np.all(np.isfinite(denom_v)) or bool(np.any(denom_v <= 0.0)):
            raise ValidationError("Undefined Pearson r: non-positive or non-finite denominator")
        numer_v = np.sum(p_centered * t_centered, axis=0)[valid_mask]
        vals = numer_v / denom_v
        if not np.all(np.isfinite(vals)):
            raise ValidationError("Non-finite Pearson r encountered")
        corr[valid_mask] = np.clip(vals, -1.0, 1.0)
    return corr


def _load_and_validate_seed(
    root: Path,
    model: str,
    seed: int,
    truth_ref: Optional[np.ndarray],
    *,
    package_dir: Path,
    expected_code_sha256: Mapping[str, str],
    expected_code_digest: str,
    expected_data_digest: Optional[Dict[str, Any]],
    expected_model_params: Optional[Dict[str, int]],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, str], Dict[str, Any], Dict[str, Any], Dict[str, int]]:
    rel_prefix = f"dev/{model}/{seed}"
    dev_dir = root / "dev"
    if dev_dir.is_symlink() or not dev_dir.is_dir():
        raise ValidationError("Development directory dev/ must be a regular directory")
    model_dir = dev_dir / model
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise ValidationError(f"Development model directory dev/{model} must be a regular directory")
    seed_dir = model_dir / str(seed)
    if seed_dir.is_symlink() or not seed_dir.is_dir():
        raise ValidationError(f"Development seed directory {rel_prefix} must be a regular directory")

    done_path = seed_dir / "done.json"
    done_rel = f"{rel_prefix}/done.json"
    manifest, done_sha = _load_json_strict(done_path, done_rel)

    manifest_stage = manifest.get("stage")
    if not isinstance(manifest_stage, str) or manifest_stage != "develop":
        raise ValidationError(
            f"Manifest stage mismatch in {done_rel}: expected 'develop', got {manifest_stage!r}"
        )

    manifest_model = manifest.get("model")
    if not isinstance(manifest_model, str) or manifest_model != model:
        raise ValidationError(
            f"Manifest model mismatch in {done_rel}: expected {model!r}, got {manifest_model!r}"
        )

    manifest_seed = manifest.get("seed")
    if not _is_strict_int(manifest_seed) or manifest_seed != seed:
        raise ValidationError(
            f"Manifest seed mismatch in {done_rel}: expected {seed!r}, got {manifest_seed!r}"
        )

    validate_config_dict(manifest.get("config"), done_rel, expected=EXPECTED_TRAIN_CONFIG)
    validate_code_sha256_and_digest(
        manifest.get("code_sha256"),
        manifest.get("code_digest"),
        package_dir,
        done_rel,
        expected_code_sha256=expected_code_sha256,
        expected_code_digest=expected_code_digest,
    )
    data_digest = validate_data_digest(
        manifest.get("data_digest"),
        done_rel,
        expected_archives=DEV_ARCHIVE_NAMES,
        expected_issue_keys=DEV_ISSUE_COUNT_KEYS,
    )
    if expected_data_digest is None:
        resolved_data_digest = data_digest
    else:
        if data_digest != expected_data_digest:
            raise ValidationError(
                f"Development data_digest mismatch across jobs at {done_rel}"
            )
        resolved_data_digest = expected_data_digest

    _validate_shape_field(manifest.get("pred_shape"), PRED_SHAPE, "pred_shape", done_rel)
    _validate_shape_field(manifest.get("truth_shape"), CUBE_SHAPE, "truth_shape", done_rel)
    _validate_optional_telemetry(manifest, done_rel)
    params = _validate_params(manifest, done_rel)
    if expected_model_params is not None and params != expected_model_params:
        raise ValidationError(
            f"Parameter count mismatch across seeds for model {model} at {done_rel}"
        )

    expected_npz_sha = manifest.get("sha256")
    if not _is_sha256_hex(expected_npz_sha):
        raise ValidationError(f"Invalid sha256 in {done_rel}")

    pre_sha_map = manifest.get("pre_sha256")
    if not isinstance(pre_sha_map, dict):
        raise ValidationError(f"Missing or invalid pre_sha256 mapping in {done_rel}")
    expected_pre_keys = {epoch_key for epoch_key, _ in PRE_CHECKPOINTS}
    if set(pre_sha_map.keys()) != expected_pre_keys:
        raise ValidationError(
            f"Invalid pre_sha256 keys in {done_rel}: expected {sorted(expected_pre_keys)}, "
            f"got {sorted(map(str, pre_sha_map.keys()))}"
        )

    seed_digests: Dict[str, str] = {done_rel: done_sha}

    npz_path = seed_dir / "dev.npz"
    npz_rel = f"{rel_prefix}/dev.npz"
    if npz_path.is_symlink() or not npz_path.is_file():
        raise ValidationError(f"Missing development archive: {npz_rel}")
    actual_npz_sha = _sha256_file(npz_path, npz_rel)
    if actual_npz_sha != expected_npz_sha:
        raise ValidationError(f"SHA-256 mismatch for {npz_rel}")
    seed_digests[npz_rel] = actual_npz_sha

    verified_pre_sha: Dict[str, str] = {}
    for epoch_key, pt_name in PRE_CHECKPOINTS:
        pt_rel = f"{rel_prefix}/{pt_name}"
        expected_pt_sha = pre_sha_map[epoch_key]
        if not _is_sha256_hex(expected_pt_sha):
            raise ValidationError(f"Invalid pre_sha256[{epoch_key!r}] in {done_rel}")
        pt_path = seed_dir / pt_name
        if pt_path.is_symlink() or not pt_path.is_file():
            raise ValidationError(f"Missing checkpoint file: {pt_rel}")
        if pt_path.stat().st_size <= 0:
            raise ValidationError(f"Empty checkpoint file: {pt_rel}")
        actual_pt_sha = _sha256_file(pt_path, pt_rel)
        if actual_pt_sha != expected_pt_sha:
            raise ValidationError(f"SHA-256 mismatch for {pt_rel}")
        seed_digests[pt_rel] = actual_pt_sha
        verified_pre_sha[epoch_key] = actual_pt_sha

    try:
        loaded = np.load(npz_path, allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ValidationError(f"Archive {npz_rel} must be a .npz file")
        with loaded as archive:
            files = set(archive.files)
            if files != {"pred", "truth"}:
                raise ValidationError(
                    f"Archive {npz_rel} must contain exact keys ('pred', 'truth'), "
                    f"got {sorted(files)}"
                )
            raw_pred = archive["pred"]
            raw_truth = archive["truth"]
    except ValidationError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise ValidationError(f"Failed to load numeric archive {npz_rel}: {exc}") from exc

    if not np.issubdtype(raw_pred.dtype, np.floating):
        raise ValidationError(
            f"Non-floating dtype for 'pred' in {npz_rel}: {raw_pred.dtype}"
        )
    if not np.issubdtype(raw_truth.dtype, np.floating):
        raise ValidationError(
            f"Non-floating dtype for 'truth' in {npz_rel}: {raw_truth.dtype}"
        )

    if raw_pred.shape != PRED_SHAPE:
        raise ValidationError(
            f"Invalid 'pred' shape in {npz_rel}: expected {PRED_SHAPE}, got {raw_pred.shape}"
        )
    if raw_truth.shape != CUBE_SHAPE:
        raise ValidationError(
            f"Invalid 'truth' shape in {npz_rel}: expected {CUBE_SHAPE}, got {raw_truth.shape}"
        )

    pred_f64 = np.asarray(raw_pred, dtype=np.float64)
    truth_f64 = np.asarray(raw_truth, dtype=np.float64)

    if not bool(np.isfinite(pred_f64).all()):
        raise ValidationError(f"Non-finite values in 'pred' for {npz_rel}")
    if not bool(np.isfinite(truth_f64).all()):
        raise ValidationError(f"Non-finite values in 'truth' for {npz_rel}")

    if truth_ref is None:
        _validate_truth_variance(truth_f64)
        truth_out = truth_f64.copy()
    else:
        if not np.array_equal(truth_f64, truth_ref):
            raise ValidationError(f"Truth mismatch across artifacts at {npz_rel}")
        truth_out = truth_ref

    _validate_dev_rmse_map(manifest.get("dev_rmse"), pred_f64, truth_out, done_rel)

    artifact_meta: Dict[str, Any] = {
        "dev_done_sha256": done_sha,
        "dev_npz_sha256": actual_npz_sha,
        "pre_sha256": verified_pre_sha,
    }
    return pred_f64, truth_out, seed_digests, artifact_meta, resolved_data_digest, params


def _load_model_ensemble(
    root: Path,
    model: str,
    truth_ref: Optional[np.ndarray],
    *,
    package_dir: Path,
    expected_code_sha256: Mapping[str, str],
    expected_code_digest: str,
    expected_data_digest: Optional[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, str], Dict[str, Dict[str, Any]], Dict[str, Any], Dict[str, int]]:
    seed_preds: List[np.ndarray] = []
    model_digests: Dict[str, str] = {}
    model_artifacts: Dict[str, Dict[str, Any]] = {}
    current_truth = truth_ref
    current_data_digest = expected_data_digest
    model_params: Optional[Dict[str, int]] = None

    for seed in SEEDS:
        (
            pred_f64,
            current_truth,
            seed_digests,
            artifact_meta,
            current_data_digest,
            params,
        ) = _load_and_validate_seed(
            root=root,
            model=model,
            seed=seed,
            truth_ref=current_truth,
            package_dir=package_dir,
            expected_code_sha256=expected_code_sha256,
            expected_code_digest=expected_code_digest,
            expected_data_digest=current_data_digest,
            expected_model_params=model_params,
        )
        model_params = params
        seed_preds.append(pred_f64)
        model_digests.update(seed_digests)
        model_artifacts[str(seed)] = artifact_meta

    assert current_truth is not None
    assert current_data_digest is not None
    assert model_params is not None
    stacked = np.stack(seed_preds, axis=0)
    return stacked, current_truth, model_digests, model_artifacts, current_data_digest, model_params


def score_model(
    model: str,
    preds: np.ndarray,
    truth: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score all 15 (epoch, step) candidates for one model and pick its best."""
    expected_shape = (len(SEEDS),) + PRED_SHAPE
    if preds.shape != expected_shape:
        raise ValidationError(
            f"Expected stacked predictions shape {expected_shape} for {model}, got {preds.shape}"
        )
    if truth.shape != CUBE_SHAPE:
        raise ValidationError(f"Expected truth shape {CUBE_SHAPE}, got {truth.shape}")

    candidates: List[Dict[str, Any]] = []
    for e_idx, epoch in enumerate(EPOCHS):
        for s_idx, step in enumerate(STEPS):
            cand_preds = preds[:, e_idx, s_idx]
            seed_rmses = [
                float(np.mean(rmse_cells(cand_preds[i], truth)))
                for i in range(len(SEEDS))
            ]
            mean_seed_rmse = float(np.mean(seed_rmses))

            ens_pred = np.mean(cand_preds, axis=0, dtype=np.float64)
            ens_r_cell = pearson_r_cells(ens_pred, truth, allow_undefined=True)
            ens_rmse_cell = rmse_cells(ens_pred, truth)

            ensemble_rmse = float(np.mean(ens_rmse_cell))
            long_rmse = float(np.mean(ens_rmse_cell[:, LONG_LEAD_SLICE]))

            ensemble_r: Optional[float]
            if bool(np.all(np.isfinite(ens_r_cell))):
                ensemble_r = float(np.mean(ens_r_cell))
                if not math.isfinite(ensemble_r):
                    raise ValidationError(
                        f"Non-finite ensemble_r for model={model}, epoch={epoch}, step={step}"
                    )
            else:
                ensemble_r = None

            long_r_cells = ens_r_cell[:, LONG_LEAD_SLICE]
            long_r: Optional[float]
            if bool(np.all(np.isfinite(long_r_cells))):
                long_r = float(np.mean(long_r_cells))
                if not math.isfinite(long_r):
                    raise ValidationError(
                        f"Non-finite long_r for model={model}, epoch={epoch}, step={step}"
                    )
            else:
                long_r = None

            for metric_name, metric_val in (
                ("mean_seed_rmse", mean_seed_rmse),
                ("ensemble_rmse", ensemble_rmse),
                ("long_rmse", long_rmse),
            ):
                if not math.isfinite(metric_val):
                    raise ValidationError(
                        f"Non-finite {metric_name} for model={model}, epoch={epoch}, step={step}"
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
        raise ValidationError(
            f"Undefined Pearson r on selected checkpoint for model={model}, "
            f"epoch={best['epoch']}, step={best['step']}"
        )

    for item in candidates:
        if item["epoch"] == best["epoch"] and item["step"] == best["step"]:
            item["selected"] = True

    chosen_entry: Dict[str, Any] = {
        "epoch": int(best["epoch"]),
        "step": int(best["step"]),
        "rmse": float(best["mean_seed_rmse"]),
        "ensemble_r": float(best["ensemble_r"]),
        "ensemble_rmse": float(best["ensemble_rmse"]),
        "long_r": float(best["long_r"]),
        "long_rmse": float(best["long_rmse"]),
    }
    return candidates, chosen_entry


def choose_primary(chosen: Mapping[str, Mapping[str, Any]]) -> str:
    """Select the unique primary architecture strictly among A, B, and C."""
    for model in ABC_MODELS:
        if model not in chosen:
            raise ValidationError(f"Missing required primary candidate: {model}")
    return min(ABC_MODELS, key=lambda m: (float(chosen[m]["rmse"]), _ABC_RANK[m]))


def evaluate_static_gate(
    chosen: Mapping[str, Mapping[str, Any]],
) -> Tuple[bool, Dict[str, Any]]:
    """Evaluate whether static control S is required based on A, B, and C."""
    for model in ABC_MODELS:
        if model not in chosen:
            raise ValidationError(f"Missing model {model} for static gate evaluation")

    b_long_r = float(chosen["B"]["long_r"])
    a_long_r = float(chosen["A"]["long_r"])
    c_long_r = float(chosen["C"]["long_r"])
    b_long_rmse = float(chosen["B"]["long_rmse"])
    a_long_rmse = float(chosen["A"]["long_rmse"])
    c_long_rmse = float(chosen["C"]["long_rmse"])

    triggered = (
        b_long_r > a_long_r
        and b_long_r > c_long_r
        and b_long_rmse < a_long_rmse
        and b_long_rmse < c_long_rmse
    )
    gate_payload: Dict[str, Any] = {
        model: {
            "long_r": float(chosen[model]["long_r"]),
            "long_rmse": float(chosen[model]["long_rmse"]),
        }
        for model in ABC_MODELS
    }
    gate_payload["triggered"] = bool(triggered)
    return triggered, gate_payload


def _inspect_static_control(
    root: Path,
    truth_ref: np.ndarray,
    *,
    package_dir: Path,
    expected_code_sha256: Mapping[str, str],
    expected_code_digest: str,
    expected_data_digest: Dict[str, Any],
) -> Tuple[
    Optional[np.ndarray],
    Dict[str, str],
    Dict[str, Dict[str, Any]],
    Optional[Dict[str, int]],
    List[int],
    List[int],
]:
    present_seeds: List[int] = []
    missing_seeds: List[int] = []
    seed_preds: List[np.ndarray] = []
    static_digests: Dict[str, str] = {}
    static_artifacts: Dict[str, Dict[str, Any]] = {}
    static_params: Optional[Dict[str, int]] = None

    s_root = root / "dev" / STATIC_MODEL
    if s_root.exists() or s_root.is_symlink():
        if s_root.is_symlink() or not s_root.is_dir():
            raise ValidationError("Static control path dev/S must be a regular directory")
        expected_seed_names = {str(s) for s in SEEDS}
        for entry in sorted(s_root.iterdir(), key=lambda p: p.name):
            if entry.name not in expected_seed_names:
                raise ValidationError(f"Unexpected entry under dev/S: {entry.name}")
            if entry.is_symlink() or not entry.is_dir():
                raise ValidationError(
                    f"Static control seed entry dev/S/{entry.name} must be a regular directory"
                )

    for seed in SEEDS:
        seed_dir = s_root / str(seed)
        if not (seed_dir.exists() or seed_dir.is_symlink()):
            missing_seeds.append(seed)
            continue
        if seed_dir.is_symlink() or not seed_dir.is_dir():
            raise ValidationError(
                f"Static control seed entry dev/S/{seed} must be a regular directory"
            )
        done_path = seed_dir / "done.json"
        if done_path.exists() or done_path.is_symlink():
            pred_f64, _, seed_digests, artifact_meta, _, params = _load_and_validate_seed(
                root=root,
                model=STATIC_MODEL,
                seed=seed,
                truth_ref=truth_ref,
                package_dir=package_dir,
                expected_code_sha256=expected_code_sha256,
                expected_code_digest=expected_code_digest,
                expected_data_digest=expected_data_digest,
                expected_model_params=static_params,
            )
            static_params = params
            present_seeds.append(seed)
            seed_preds.append(pred_f64)
            static_digests.update(seed_digests)
            static_artifacts[str(seed)] = artifact_meta
        else:
            if any(seed_dir.iterdir()):
                raise ValidationError(
                    f"Incomplete static control directory without done.json: dev/S/{seed}"
                )
            missing_seeds.append(seed)

    if missing_seeds:
        return None, static_digests, static_artifacts, static_params, present_seeds, missing_seeds

    return (
        np.stack(seed_preds, axis=0),
        static_digests,
        static_artifacts,
        static_params,
        present_seeds,
        missing_seeds,
    )


def _compute_selection_state(
    run_root: Path,
    *,
    package_dir: Path,
) -> Tuple[int, Dict[str, Any], Optional[bytes], Optional[Dict[str, Any]]]:
    """Pure read-only validation, scoring, and payload assembly from dev artifacts."""
    if not run_root.exists() or not run_root.is_dir():
        raise ValidationError("Run root does not exist or is not a directory")
    dev_dir = run_root / "dev"
    if dev_dir.is_symlink() or not dev_dir.is_dir():
        raise ValidationError("Development directory dev/ does not exist or is not a regular directory")

    core_code_sha256, core_code_digest = _expected_core_code_digests(package_dir)

    truth_ref: Optional[np.ndarray] = None
    data_digest_ref: Optional[Dict[str, Any]] = None
    all_rows: List[Dict[str, Any]] = []
    chosen: Dict[str, Dict[str, Any]] = {}
    dev_digests: Dict[str, str] = {}
    dev_artifacts: Dict[str, Dict[str, Dict[str, Any]]] = {}
    model_params: Dict[str, Dict[str, int]] = {}

    for model in BASE_MODELS:
        (
            preds,
            truth_ref,
            model_digests,
            model_artifacts,
            data_digest_ref,
            params,
        ) = _load_model_ensemble(
            root=run_root,
            model=model,
            truth_ref=truth_ref,
            package_dir=package_dir,
            expected_code_sha256=core_code_sha256,
            expected_code_digest=core_code_digest,
            expected_data_digest=data_digest_ref,
        )
        rows, chosen_entry = score_model(model=model, preds=preds, truth=truth_ref)
        all_rows.extend(rows)
        chosen[model] = chosen_entry
        dev_digests.update(model_digests)
        dev_artifacts[model] = model_artifacts
        model_params[model] = params

    assert truth_ref is not None
    assert data_digest_ref is not None
    primary = choose_primary(chosen)
    static_required, static_gate = evaluate_static_gate(chosen)
    active_models: List[str] = list(BASE_MODELS)

    if static_required:
        (
            s_preds,
            s_digests,
            s_artifacts,
            s_params,
            present_seeds,
            missing_seeds,
        ) = _inspect_static_control(
            root=run_root,
            truth_ref=truth_ref,
            package_dir=package_dir,
            expected_code_sha256=core_code_sha256,
            expected_code_digest=core_code_digest,
            expected_data_digest=data_digest_ref,
        )
        if missing_seeds:
            need_static_payload: Dict[str, Any] = {
                "static_required": True,
                "missing_seeds": missing_seeds,
                "present_seeds": present_seeds,
                "primary_provisional": primary,
                "chosen_base": chosen,
                "static_gate": static_gate,
            }
            return EXIT_NEED_STATIC, need_static_payload, None, None

        assert s_preds is not None
        assert s_params is not None
        s_rows, s_chosen = score_model(
            model=STATIC_MODEL,
            preds=s_preds,
            truth=truth_ref,
        )
        all_rows.extend(s_rows)
        chosen[STATIC_MODEL] = s_chosen
        dev_digests.update(s_digests)
        dev_artifacts[STATIC_MODEL] = s_artifacts
        model_params[STATIC_MODEL] = s_params
        active_models.append(STATIC_MODEL)
    else:
        need_static_path = run_root / "need_static.json"
        if need_static_path.exists() or need_static_path.is_symlink():
            raise ValidationError(
                "Stale need_static.json present when static control S is not required"
            )

    summary_bytes, summary_sha = _render_summary_csv_bytes(all_rows)
    truth_sha256 = _sha256_bytes(np.ascontiguousarray(truth_ref, dtype="<f4").tobytes())
    selection_code_map = _expected_selection_code_digests(package_dir, core_code_sha256)

    selection_payload: Dict[str, Any] = {
        "primary": primary,
        "static_required": bool(static_required),
        "models": active_models,
        "seeds": list(SEEDS),
        "epochs": list(EPOCHS),
        "steps": list(STEPS),
        "chosen": chosen,
        "static_gate": static_gate,
        "truth_sha256": truth_sha256,
        "digests": {
            "dev": dev_digests,
            "dev_summary_csv": summary_sha,
            "code": selection_code_map,
            "code_digest": core_code_digest,
            "data": data_digest_ref,
        },
    }
    meta: Dict[str, Any] = {
        "dev_summary_sha256": summary_sha,
        "config": dict(EXPECTED_TRAIN_CONFIG),
        "code_sha256": dict(core_code_sha256),
        "code_digest": core_code_digest,
        "data_digest": data_digest_ref,
        "model_params": model_params,
        "dev_artifacts": dev_artifacts,
    }
    return EXIT_OK, selection_payload, summary_bytes, meta


def _assert_close_metric(actual: Any, expected: float, label: str) -> None:
    if not _is_finite_number(actual):
        raise ValidationError(f"Non-finite or invalid metric in {label}: {actual!r}")
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=_VERIFY_METRIC_TOL):
        raise ValidationError(
            f"Metric mismatch in {label}: recorded={float(actual):.15g}, "
            f"recomputed={float(expected):.15g}"
        )


def verify_selection(
    root: Union[Path, str],
    *,
    package_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read-only independent recomputation and verification of selection artifacts.

    Never writes any file and never calls select_run.
    """
    run_root = Path(root)
    pkg_dir = _resolve_package_dir(package_dir)

    selection_path = run_root / "selection.json"
    summary_path = run_root / "dev_summary.csv"
    selection, selection_sha = _load_json_strict(selection_path, "selection.json")
    if summary_path.is_symlink() or not summary_path.is_file():
        raise ValidationError("Missing regular file: dev_summary.csv")
    actual_summary_bytes = summary_path.read_bytes()
    actual_summary_sha = _sha256_bytes(actual_summary_bytes)

    exit_code, expected_payload, expected_summary_bytes, meta = _compute_selection_state(
        run_root,
        package_dir=pkg_dir,
    )
    if exit_code != EXIT_OK or expected_summary_bytes is None or meta is None:
        raise ValidationError(
            "Static control S is required but incomplete; cannot verify finalized selection"
        )

    if set(selection.keys()) != _SELECTION_KEYS:
        missing = sorted(_SELECTION_KEYS - set(selection.keys()))
        extra = sorted(set(selection.keys()) - _SELECTION_KEYS)
        raise ValidationError(
            f"selection.json keys mismatch (missing={missing}, extra={extra})"
        )

    if selection["primary"] != expected_payload["primary"]:
        raise ValidationError(
            f"selection.json primary mismatch: recorded={selection['primary']!r}, "
            f"recomputed={expected_payload['primary']!r}"
        )
    if (
        not _is_strict_bool(selection["static_required"])
        or selection["static_required"] != expected_payload["static_required"]
    ):
        raise ValidationError(
            f"selection.json static_required mismatch: "
            f"recorded={selection['static_required']!r}, "
            f"recomputed={expected_payload['static_required']!r}"
        )
    if (
        not isinstance(selection["models"], list)
        or not all(isinstance(m, str) for m in selection["models"])
        or selection["models"] != expected_payload["models"]
    ):
        raise ValidationError(
            f"selection.json models mismatch: recorded={selection['models']!r}, "
            f"recomputed={expected_payload['models']!r}"
        )
    for list_key in ("seeds", "epochs", "steps"):
        raw_list = selection[list_key]
        if (
            not isinstance(raw_list, list)
            or not all(_is_strict_int(x) for x in raw_list)
            or [int(x) for x in raw_list] != expected_payload[list_key]
        ):
            raise ValidationError(f"selection.json {list_key} mismatch")

    if selection["truth_sha256"] != expected_payload["truth_sha256"]:
        raise ValidationError("selection.json truth_sha256 mismatch")

    raw_chosen = selection["chosen"]
    exp_chosen = expected_payload["chosen"]
    if not isinstance(raw_chosen, dict) or set(raw_chosen.keys()) != set(exp_chosen.keys()):
        raise ValidationError("selection.json chosen model keys mismatch")
    for model_name, exp_entry in exp_chosen.items():
        rec_entry = raw_chosen[model_name]
        if not isinstance(rec_entry, dict) or set(rec_entry.keys()) != _CHOSEN_KEYS:
            raise ValidationError(f"selection.json chosen[{model_name}] keys mismatch")
        if not _is_strict_int(rec_entry["epoch"]) or rec_entry["epoch"] != exp_entry["epoch"]:
            raise ValidationError(f"selection.json chosen[{model_name}].epoch mismatch")
        if not _is_strict_int(rec_entry["step"]) or rec_entry["step"] != exp_entry["step"]:
            raise ValidationError(f"selection.json chosen[{model_name}].step mismatch")
        for metric_key in ("rmse", "ensemble_r", "ensemble_rmse", "long_r", "long_rmse"):
            _assert_close_metric(
                rec_entry[metric_key],
                exp_entry[metric_key],
                f"selection.json chosen[{model_name}].{metric_key}",
            )

    raw_gate = selection["static_gate"]
    exp_gate = expected_payload["static_gate"]
    if not isinstance(raw_gate, dict) or set(raw_gate.keys()) != set(exp_gate.keys()):
        raise ValidationError("selection.json static_gate keys mismatch")
    if (
        not _is_strict_bool(raw_gate["triggered"])
        or raw_gate["triggered"] != exp_gate["triggered"]
    ):
        raise ValidationError("selection.json static_gate.triggered mismatch")
    for model_name in ABC_MODELS:
        rec_m = raw_gate[model_name]
        exp_m = exp_gate[model_name]
        if not isinstance(rec_m, dict) or set(rec_m.keys()) != {"long_r", "long_rmse"}:
            raise ValidationError(f"selection.json static_gate[{model_name}] keys mismatch")
        _assert_close_metric(
            rec_m["long_r"], exp_m["long_r"], f"selection.json static_gate[{model_name}].long_r"
        )
        _assert_close_metric(
            rec_m["long_rmse"],
            exp_m["long_rmse"],
            f"selection.json static_gate[{model_name}].long_rmse",
        )

    raw_digests = selection["digests"]
    exp_digests = expected_payload["digests"]
    if not isinstance(raw_digests, dict) or set(raw_digests.keys()) != _DIGEST_KEYS:
        raise ValidationError("selection.json digests keys mismatch")
    if raw_digests["dev"] != exp_digests["dev"]:
        raise ValidationError("selection.json digests.dev mismatch")
    if raw_digests["dev_summary_csv"] != exp_digests["dev_summary_csv"]:
        raise ValidationError("selection.json digests.dev_summary_csv mismatch")
    if raw_digests["code"] != exp_digests["code"]:
        raise ValidationError("selection.json digests.code mismatch")
    if raw_digests["code_digest"] != exp_digests["code_digest"]:
        raise ValidationError("selection.json digests.code_digest mismatch")
    validated_data = validate_data_digest(
        raw_digests["data"],
        "selection.json digests.data",
        expected_archives=DEV_ARCHIVE_NAMES,
        expected_issue_keys=DEV_ISSUE_COUNT_KEYS,
    )
    if validated_data != exp_digests["data"]:
        raise ValidationError("selection.json digests.data mismatch")

    if (
        actual_summary_bytes != expected_summary_bytes
        or actual_summary_sha != exp_digests["dev_summary_csv"]
    ):
        raise ValidationError("dev_summary.csv content does not match independently recomputed CSV")

    return {
        "selection": selection,
        "selection_sha256": selection_sha,
        "dev_summary_sha256": meta["dev_summary_sha256"],
        "config": meta["config"],
        "code_sha256": meta["code_sha256"],
        "code_digest": meta["code_digest"],
        "data_digest": meta["data_digest"],
        "model_params": meta["model_params"],
        "dev_artifacts": meta["dev_artifacts"],
    }


def select_run(
    root: Union[Path, str],
    *,
    package_dir: Optional[Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Validate development artifacts, score candidates, and write selection outputs.

    Returns:
        (0, selection_payload) on normal completion.
        (3, need_static_payload) when static control S is required and incomplete.
    """
    run_root = Path(root)
    if not run_root.exists() or not run_root.is_dir():
        raise ValidationError("Run root does not exist or is not a directory")

    _ensure_selection_mutable(run_root)
    pkg_dir = _resolve_package_dir(package_dir)

    exit_code, payload, summary_bytes, _meta = _compute_selection_state(
        run_root,
        package_dir=pkg_dir,
    )
    if exit_code == EXIT_NEED_STATIC:
        _atomic_write_bytes(
            run_root / "need_static.json",
            _render_json_bytes(payload, "need_static.json"),
        )
        return EXIT_NEED_STATIC, payload

    assert summary_bytes is not None
    selection_bytes = _render_json_bytes(payload, "selection.json")
    _atomic_write_bytes(run_root / "dev_summary.csv", summary_bytes)
    _atomic_write_bytes(run_root / "selection.json", selection_bytes)
    return EXIT_OK, payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean.select",
        description="Validate development runs, score checkpoints, and lock model selection.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Private run directory containing dev/{model}/{seed}/ artifacts.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m ocean.select --root RUN`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        exit_code, _ = select_run(args.root)
    except (ValidationError, ValueError, OSError) as exc:
        print(f"ocean.select error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
