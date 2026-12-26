"""Paired historical heat-memory analog diagnostic for frozen hindcast outputs.

Usage:
    python -B -m ocean.analogs --root RUN --out RUN/analogs

Consumes only existing frozen artifacts under RUN:
  - RUN/eval/predictions.npz (and optional RUN/eval/summary.json)
  - RUN/physical/{model}/{seed}.npz and RUN/physical/{model}/{seed}.json

Emits only aggregate CSV tables and a finite JSON summary under --out.
No training, no PyTorch, no GODAS NetCDF loading, no yearly sequences,
and no pair-index lists.
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit(
        "Run as module: python -B -m ocean.analogs --root RUN --out RUN/analogs"
    )

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
import zipfile

if TYPE_CHECKING:
    import numpy as np

SCHEMA_VERSION: int = 1

HAM_MODEL: str = "Ham"
REQUIRED_NEURAL_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
STATIC_MODEL: str = "S"
ALLOWED_PREDICTION_KEYS: FrozenSet[str] = frozenset(
    {HAM_MODEL, "truth", STATIC_MODEL} | set(REQUIRED_NEURAL_MODELS)
)
REQUIRED_PREDICTION_KEYS: FrozenSet[str] = frozenset(
    {HAM_MODEL, "truth"} | set(REQUIRED_NEURAL_MODELS)
)
REQUIRED_PHYSICAL_KEYS: Tuple[str, ...] = ("S0", "H", "truth", "base")

SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
YEARS: int = 34
SEASONS: int = 12
LEADS: int = 22
LEAD_START: int = 2
LEAD_END: int = 23
MAX_PAIRS_PER_CELL: int = YEARS * (YEARS - 1) // 2

CUBE_SHAPE: Tuple[int, int, int] = (YEARS, SEASONS, LEADS)
SEED_CUBE_SHAPE: Tuple[int, int, int, int] = (len(SEEDS), YEARS, SEASONS, LEADS)

S0_MAX_DIFF: float = 0.25
H_MIN_DIFF: float = 0.2
WARM_MIN_S0: float = 0.5
COLD_MAX_S0: float = -0.5
DEFAULT_BASE_TOL: float = 1e-5

SUBSETS: Tuple[str, ...] = ("all", "warm", "cold")
SEASON_NAMES: Tuple[str, ...] = (
    "JFM",
    "FMA",
    "MAM",
    "AMJ",
    "MJJ",
    "JJA",
    "JAS",
    "ASO",
    "SON",
    "OND",
    "NDJ",
    "DJF",
)
BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
    ("13-23", 13, 23),
    ("2-23", 2, 23),
)

CAVEATS: Tuple[str, ...] = (
    "Paired historical analogs overlap across pairs: a year can appear in many pairs, so n_pairs is not an independent sample size.",
    "Descriptive check only: never use outcomes to select pairs, and never use this diagnostic to select or tune models.",
    "A recharge-like pattern at intermediate leads may change sign at later leads; the historical relationship need not be stationary.",
    "GODAS 1984-2017 has informed earlier work and cannot be treated as an untouched test set.",
    "diff_S0 is signed (S0 of larger-H member minus S0 of smaller-H member) and is reported alongside diff_H to expose residual surface differences.",
)

EXIT_OK: int = 0
EXIT_ERROR: int = 1

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_ALWAYS_SHARED_SUBSTRINGS: Tuple[str, ...] = ("mask", "wet")

_IGNORED_SUBSTRINGS: Tuple[str, ...] = (
    "response",
    "swap",
    "perturb",
    "pred",
    "forecast",
    "base",
    "metric",
    "score",
    "rmse",
    "corr",
    "bias",
    "weight",
    "model",
    "seed",
    "epoch",
    "step",
    "wall",
    "elapsed",
    "time",
    "duration",
    "amp_ratio",
    "sensitivity",
    "partial",
    "residual",
    "uniform",
    "contrast",
    "dipole",
    "output",
    "path",
    "file",
)

_SHARED_EXACT_KEYS: FrozenSet[str] = frozenset(
    {
        "s0",
        "h",
        "truth",
        "inputs",
        "proxies",
        "grid",
        "box",
        "boxes",
        "region",
        "regions",
        "years",
        "seasons",
        "leads",
        "cube_shape",
    }
)

_SHARED_SUBSTRINGS: Tuple[str, ...] = (
    "input",
    "proxy",
    "proxies",
    "s0_",
    "_s0",
    "t300",
    "ssta",
    "sst_",
    "_sst",
    "nino34",
    "truth",
    "grid",
    "box",
    "godas",
    "archive",
    "data_sha",
    "data_digest",
    "freeze_sha",
    "selection_sha",
    "h_stats",
    "h_mean",
    "h_std",
    "h_min",
    "h_max",
    "h_sha",
    "h_cells",
    "h_box",
)

_SHARED_CONTAINER_KEYS: FrozenSet[str] = frozenset(
    {
        "stats",
        "summary",
        "checks",
        "metadata",
        "meta",
        "digests",
        "diagnostics",
    }
)


class AnalogError(ValueError):
    """Raised when analog diagnostic inputs or outputs fail validation."""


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


def _clean_float(value: float, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise AnalogError(f"Non-finite numeric value for {label}: {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise AnalogError(
            f"Overflow converting numeric value for {label}"
        ) from exc
    if not math.isfinite(fval):
        raise AnalogError(f"Non-finite numeric value for {label}: {value!r}")
    return 0.0 if fval == 0.0 else fval


def _format_float(value: float, label: str) -> str:
    return repr(_clean_float(value, label))


def _validate_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise AnalogError(f"Invalid SHA-256 digest for {label}")
    return value


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, label: str) -> str:
    if not path.is_file():
        raise AnalogError(f"Missing required file: {label}")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise AnalogError(f"Failed to read file for hashing: {label}") from exc
    return digest.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise AnalogError(f"Non-finite JSON constant encountered: {token}")


def _no_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise AnalogError(f"Duplicate JSON key encountered: {key!r}")
        obj[key] = val
    return obj


def _assert_json_finite(value: Any, label: str) -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AnalogError(f"Non-finite float value in JSON {label}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_json_finite(item, f"{label}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise AnalogError(f"Non-string JSON key in {label}")
            _assert_json_finite(item, f"{label}.{key}")
        return
    raise AnalogError(f"Unsupported JSON value type in {label}: {type(value).__name__}")


def _load_json_strict(path: Path, label: str) -> Tuple[Dict[str, Any], str]:
    if not path.is_file():
        raise AnalogError(f"Missing required JSON file: {label}")
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise AnalogError(f"Failed to read JSON file: {label}") from exc
    file_sha = _sha256_bytes(raw_bytes)
    try:
        text = raw_bytes.decode("utf-8")
        parsed = json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_duplicate_keys_hook,
        )
    except AnalogError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise AnalogError(f"Invalid finite JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AnalogError(f"JSON root must be an object in {label}")
    _assert_json_finite(parsed, label)
    return parsed, file_sha


def _json_deep_equal(left: Any, right: Any) -> bool:
    """Strict structural JSON equality distinguishing bool, int, and float."""
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and (left is right)
    if isinstance(left, int) or isinstance(right, int):
        return isinstance(left, int) and isinstance(right, int) and (left == right)
    if isinstance(left, float) or isinstance(right, float):
        return (
            isinstance(left, float)
            and isinstance(right, float)
            and math.isfinite(left)
            and math.isfinite(right)
            and (left == right)
        )
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and (left == right)
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(_json_deep_equal(a, b) for a, b in zip(left, right))
        )
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and set(left.keys()) == set(right.keys())
            and all(_json_deep_equal(left[k], right[k]) for k in left)
        )
    return False


def _is_shared_metadata_key(key: str) -> bool:
    low = key.lower()
    if any(token in low for token in _ALWAYS_SHARED_SUBSTRINGS):
        return True
    if low == "sha256" or any(token in low for token in _IGNORED_SUBSTRINGS):
        return False
    if low in _SHARED_EXACT_KEYS:
        return True
    return any(token in low for token in _SHARED_SUBSTRINGS)


def _extract_shared_metadata(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Collect shared top-level and direct container-child metadata entries."""
    extracted: Dict[str, Any] = {}
    for key, val in meta.items():
        low = key.lower()
        if low in _SHARED_CONTAINER_KEYS and isinstance(val, dict):
            for child_key, child_val in val.items():
                if _is_shared_metadata_key(child_key):
                    extracted[f"{key}.{child_key}"] = child_val
        elif _is_shared_metadata_key(key):
            extracted[key] = val
    return extracted


def _canonical_json_sha256(payload: Any) -> str:
    rendered = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return _sha256_bytes(rendered.encode("utf-8"))


def _compute_init_month(season: int, lead: int) -> int:
    """Return 1-based forecast origin calendar month matching ocean/CONTRACT.md.

    In CONTRACT.md: origin = 24 + 12*r + k + 1 - L (with 0-based season k = season - 1),
    and 0-based calendar month id = origin % 12, so 1-based month = ((season - lead) % 12) + 1.
    """
    return ((season - lead) % 12) + 1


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
        os.replace(str(tmp_path), str(dest))
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _serialize_json_bytes(payload: Mapping[str, Any], label: str) -> bytes:
    try:
        rendered = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise AnalogError(f"Failed to serialize finite JSON for {label}: {exc}") from exc
    return rendered.encode("utf-8")


def _render_csv_bytes(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    diff_cols: Sequence[str],
) -> Tuple[bytes, str]:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        is_empty = bool(row["is_empty"])
        out_row: List[Any] = []
        for col in columns:
            if col == "is_empty":
                out_row.append("true" if is_empty else "false")
            elif col in diff_cols:
                if is_empty:
                    out_row.append("")
                else:
                    val = row[col]
                    if val is None:
                        raise AnalogError(
                            f"Missing diff value for nonempty row column {col}"
                        )
                    out_row.append(_format_float(val, col))
            else:
                out_row.append(row[col])
        writer.writerow(out_row)
    data = buf.getvalue().encode("utf-8")
    return data, _sha256_bytes(data)


def _load_floating_array(
    archive: Any,
    key: str,
    expected_shape: Tuple[int, ...],
    label: str,
) -> np.ndarray:
    import numpy as np

    try:
        raw = archive[key]
    except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise AnalogError(
            f"Failed to load numeric array {key!r} from {label}: {exc}"
        ) from exc

    if not isinstance(raw, np.ndarray):
        raise AnalogError(f"Entry {key!r} in {label} is not a NumPy array")
    if not np.issubdtype(raw.dtype, np.floating):
        raise AnalogError(
            f"Non-floating dtype for {key!r} in {label}: {raw.dtype}"
        )
    if raw.shape != expected_shape:
        raise AnalogError(
            f"Invalid shape for {key!r} in {label}: "
            f"expected {expected_shape}, got {raw.shape}"
        )
    arr_f64 = np.ascontiguousarray(raw, dtype=np.float64)
    if not bool(np.isfinite(arr_f64).all()):
        raise AnalogError(f"Non-finite values in {key!r} for {label}")
    return arr_f64


def _load_predictions(
    run_root: Path,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Dict[str, np.ndarray],
    Tuple[str, ...],
    str,
    bool,
    Optional[str],
]:
    import numpy as np

    pred_rel = "eval/predictions.npz"
    pred_path = run_root / "eval" / "predictions.npz"
    pred_sha = _sha256_file(pred_path, pred_rel)

    try:
        loaded = np.load(pred_path, allow_pickle=False)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise AnalogError(f"Failed to open numeric archive {pred_rel}: {exc}") from exc

    if not isinstance(loaded, np.lib.npyio.NpzFile):
        if hasattr(loaded, "close"):
            loaded.close()
        raise AnalogError(f"Archive {pred_rel} must be a .npz file")

    with loaded as archive:
        files_list = list(archive.files)
        if len(files_list) != len(set(files_list)):
            raise AnalogError(f"Duplicate entries detected in {pred_rel}")
        file_keys = set(files_list)
        missing_keys = sorted(REQUIRED_PREDICTION_KEYS - file_keys)
        unexpected_keys = sorted(file_keys - ALLOWED_PREDICTION_KEYS)
        if missing_keys or unexpected_keys:
            raise AnalogError(
                f"Invalid keys in {pred_rel} "
                f"(missing={missing_keys}, unexpected={unexpected_keys})"
            )

        if STATIC_MODEL in file_keys:
            neural_models = REQUIRED_NEURAL_MODELS + (STATIC_MODEL,)
        else:
            neural_models = REQUIRED_NEURAL_MODELS

        truth_f64 = _load_floating_array(archive, "truth", CUBE_SHAPE, pred_rel)
        ham_f64 = _load_floating_array(archive, HAM_MODEL, CUBE_SHAPE, pred_rel)
        neural_preds: Dict[str, np.ndarray] = {}
        for model_name in neural_models:
            neural_preds[model_name] = _load_floating_array(
                archive, model_name, SEED_CUBE_SHAPE, pred_rel
            )

    eval_summary_path = run_root / "eval" / "summary.json"
    eval_summary_present = False
    eval_summary_sha: Optional[str] = None
    if eval_summary_path.exists() or eval_summary_path.is_symlink():
        eval_summary, eval_summary_sha = _load_json_strict(
            eval_summary_path, "eval/summary.json"
        )
        eval_summary_present = True
        if "predictions_sha256" in eval_summary:
            expected_sha = _validate_sha256(
                eval_summary["predictions_sha256"],
                "eval/summary.json.predictions_sha256",
            )
            if expected_sha != pred_sha:
                raise AnalogError(
                    "eval/summary.json predictions_sha256 does not match eval/predictions.npz"
                )
        if "predictions_path" in eval_summary:
            if eval_summary["predictions_path"] != pred_rel:
                raise AnalogError(
                    "eval/summary.json predictions_path must equal 'eval/predictions.npz'"
                )
        if "models" in eval_summary:
            models_field = eval_summary["models"]
            if (
                not isinstance(models_field, list)
                or not all(isinstance(item, str) for item in models_field)
                or tuple(models_field) != neural_models
            ):
                raise AnalogError(
                    f"eval/summary.json models mismatch: expected {list(neural_models)}, "
                    f"got {models_field!r}"
                )
        if "seeds" in eval_summary:
            seeds_field = eval_summary["seeds"]
            if (
                not isinstance(seeds_field, list)
                or not all(_is_strict_int(item) for item in seeds_field)
                or tuple(seeds_field) != SEEDS
            ):
                raise AnalogError(
                    f"eval/summary.json seeds mismatch: expected {list(SEEDS)}, "
                    f"got {seeds_field!r}"
                )
        if "static_required" in eval_summary:
            static_flag = eval_summary["static_required"]
            expected_static = STATIC_MODEL in neural_models
            if not _is_strict_bool(static_flag) or static_flag != expected_static:
                raise AnalogError(
                    "eval/summary.json static_required does not match presence of 'S' "
                    "in eval/predictions.npz"
                )

    return (
        truth_f64,
        ham_f64,
        neural_preds,
        neural_models,
        pred_sha,
        eval_summary_present,
        eval_summary_sha,
    )


def _validate_and_load_physical(
    run_root: Path,
    neural_models: Tuple[str, ...],
    truth_ref: np.ndarray,
    neural_preds: Mapping[str, np.ndarray],
    base_tol: float,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Dict[str, Dict[str, Dict[str, str]]],
    float,
    List[str],
    Optional[str],
]:
    import numpy as np

    physical_dir = run_root / "physical"
    if not physical_dir.is_dir():
        raise AnalogError("Missing required directory: physical")

    try:
        top_entries = list(physical_dir.iterdir())
    except OSError as exc:
        raise AnalogError("Failed to list directory: physical") from exc

    found_model_dirs = {entry.name for entry in top_entries if entry.is_dir()}
    expected_model_dirs = set(neural_models)
    if found_model_dirs != expected_model_dirs:
        missing = sorted(expected_model_dirs - found_model_dirs)
        extra = sorted(found_model_dirs - expected_model_dirs)
        raise AnalogError(
            f"physical/ model subdirectories mismatch "
            f"(missing={missing}, extra={extra})"
        )

    expected_seed_files = (
        {f"{seed}.npz" for seed in SEEDS} | {f"{seed}.json" for seed in SEEDS}
    )

    s0_ref: Optional[np.ndarray] = None
    h_ref: Optional[np.ndarray] = None
    max_base_abs_diff: float = 0.0
    physical_artifacts: Dict[str, Dict[str, Dict[str, str]]] = {}
    meta_records: List[Tuple[str, int, Dict[str, Any]]] = []

    for model_name in neural_models:
        model_dir = physical_dir / model_name
        try:
            entries = list(model_dir.iterdir())
        except OSError as exc:
            raise AnalogError(
                f"Failed to list directory: physical/{model_name}"
            ) from exc

        for entry in entries:
            if not entry.is_file():
                raise AnalogError(
                    f"Unexpected non-file entry in physical/{model_name}: {entry.name}"
                )
        found_files = {entry.name for entry in entries}
        if found_files != expected_seed_files:
            missing_f = sorted(expected_seed_files - found_files)
            extra_f = sorted(found_files - expected_seed_files)
            raise AnalogError(
                f"physical/{model_name}/ files mismatch "
                f"(missing={missing_f}, extra={extra_f})"
            )

        model_records: Dict[str, Dict[str, str]] = {}
        for seed_idx, seed in enumerate(SEEDS):
            npz_rel = f"physical/{model_name}/{seed}.npz"
            json_rel = f"physical/{model_name}/{seed}.json"
            npz_path = model_dir / f"{seed}.npz"
            json_path = model_dir / f"{seed}.json"

            meta, json_sha = _load_json_strict(json_path, json_rel)
            expected_npz_sha = _validate_sha256(
                meta.get("sha256"), f"{json_rel}.sha256"
            )
            if "model" in meta:
                meta_model = meta["model"]
                if not isinstance(meta_model, str) or meta_model != model_name:
                    raise AnalogError(
                        f"Model mismatch in {json_rel}: "
                        f"expected {model_name!r}, got {meta_model!r}"
                    )
            if "seed" in meta:
                meta_seed = meta["seed"]
                if not _is_strict_int(meta_seed) or meta_seed != seed:
                    raise AnalogError(
                        f"Seed mismatch in {json_rel}: "
                        f"expected {seed}, got {meta_seed!r}"
                    )

            actual_npz_sha = _sha256_file(npz_path, npz_rel)
            if actual_npz_sha != expected_npz_sha:
                raise AnalogError(
                    f"SHA-256 mismatch between {json_rel} and {npz_rel}"
                )

            try:
                loaded = np.load(npz_path, allow_pickle=False)
            except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
                raise AnalogError(
                    f"Failed to open numeric archive {npz_rel}: {exc}"
                ) from exc

            if not isinstance(loaded, np.lib.npyio.NpzFile):
                if hasattr(loaded, "close"):
                    loaded.close()
                raise AnalogError(f"Archive {npz_rel} must be a .npz file")

            with loaded as archive:
                files_list = list(archive.files)
                if len(files_list) != len(set(files_list)):
                    raise AnalogError(f"Duplicate entries detected in {npz_rel}")
                file_keys = set(files_list)
                missing_arrays = [k for k in REQUIRED_PHYSICAL_KEYS if k not in file_keys]
                if missing_arrays:
                    raise AnalogError(
                        f"Missing required arrays in {npz_rel}: {missing_arrays}"
                    )
                s0_arr = _load_floating_array(archive, "S0", CUBE_SHAPE, npz_rel)
                h_arr = _load_floating_array(archive, "H", CUBE_SHAPE, npz_rel)
                truth_arr = _load_floating_array(archive, "truth", CUBE_SHAPE, npz_rel)
                base_arr = _load_floating_array(archive, "base", CUBE_SHAPE, npz_rel)

            if not np.array_equal(truth_arr, truth_ref):
                raise AnalogError(
                    f"truth mismatch in {npz_rel} vs eval/predictions.npz"
                )

            if s0_ref is None:
                s0_ref = s0_arr
            elif not np.array_equal(s0_arr, s0_ref):
                raise AnalogError(f"S0 mismatch across artifacts at {npz_rel}")

            if h_ref is None:
                h_ref = h_arr
            elif not np.array_equal(h_arr, h_ref):
                raise AnalogError(f"H mismatch across artifacts at {npz_rel}")

            expected_base = neural_preds[model_name][seed_idx]
            diff_abs = np.abs(base_arr - expected_base)
            seed_max_diff = float(np.max(diff_abs))
            if not math.isfinite(seed_max_diff):
                raise AnalogError(f"Non-finite base comparison diff at {npz_rel}")
            if not bool(
                np.allclose(
                    base_arr,
                    expected_base,
                    rtol=base_tol,
                    atol=base_tol,
                    equal_nan=False,
                )
            ):
                raise AnalogError(
                    f"base mismatch vs eval/predictions.npz at {npz_rel} "
                    f"(max_abs_diff={seed_max_diff:.3e}, tol={base_tol:.3e})"
                )
            if seed_max_diff > max_base_abs_diff:
                max_base_abs_diff = seed_max_diff

            shared_subset = _extract_shared_metadata(meta)
            meta_records.append((model_name, seed, shared_subset))
            model_records[str(seed)] = {
                "npz_path": npz_rel,
                "npz_sha256": actual_npz_sha,
                "json_path": json_rel,
                "json_sha256": json_sha,
            }

        physical_artifacts[model_name] = model_records

    assert s0_ref is not None and h_ref is not None

    all_shared_keys: List[str] = sorted(
        {key for _m, _s, shared in meta_records for key in shared.keys()}
    )
    ref_shared: Dict[str, Any] = {}
    if all_shared_keys:
        ref_model, ref_seed, first_shared = meta_records[0]
        for key in all_shared_keys:
            if key not in first_shared:
                raise AnalogError(
                    f"Shared metadata key {key!r} missing in "
                    f"physical/{ref_model}/{ref_seed}.json"
                )
            ref_shared[key] = first_shared[key]
        for model_name, seed, shared in meta_records[1:]:
            for key in all_shared_keys:
                if key not in shared:
                    raise AnalogError(
                        f"Shared metadata key {key!r} missing in "
                        f"physical/{model_name}/{seed}.json"
                    )
                if not _json_deep_equal(shared[key], ref_shared[key]):
                    raise AnalogError(
                        f"Shared metadata mismatch for key {key!r} in "
                        f"physical/{model_name}/{seed}.json"
                    )
        shared_meta_sha: Optional[str] = _canonical_json_sha256(ref_shared)
    else:
        shared_meta_sha = None

    return (
        s0_ref,
        h_ref,
        physical_artifacts,
        _clean_float(max_base_abs_diff, "max_base_abs_diff"),
        all_shared_keys,
        shared_meta_sha,
    )


def _compute_input_stats(arr: np.ndarray, label: str) -> Dict[str, Any]:
    import numpy as np

    flat = np.ascontiguousarray(arr, dtype=np.float64).ravel()
    count = int(flat.size)
    if count <= 0:
        raise AnalogError(f"Empty array for input statistics: {label}")
    mean_v = _clean_float(float(np.mean(flat, dtype=np.float64)), f"{label}.mean")
    std_v = _clean_float(
        float(np.std(flat, ddof=0, dtype=np.float64)), f"{label}.std"
    )
    min_v = _clean_float(float(np.min(flat)), f"{label}.min")
    max_v = _clean_float(float(np.max(flat)), f"{label}.max")
    digest = _sha256_bytes(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return {
        "count": count,
        "mean": mean_v,
        "std": std_v,
        "min": min_v,
        "max": max_v,
        "sha256": digest,
    }


def _aggregate_domain(
    n_pairs_flat: np.ndarray,
    cell_means_flat: np.ndarray,
    value_names: Sequence[str],
    label: str,
) -> Dict[str, Any]:
    import numpy as np

    n_cells_total = int(n_pairs_flat.size)
    nonempty = n_pairs_flat > 0
    n_cells = int(np.sum(nonempty))
    n_pairs = int(np.sum(n_pairs_flat, dtype=np.int64))

    result: Dict[str, Any] = {
        "n_pairs": n_pairs,
        "n_cells": n_cells,
        "n_cells_total": n_cells_total,
        "is_empty": n_cells == 0,
    }
    if n_cells == 0:
        for name in value_names:
            result[f"diff_{name}"] = None
    else:
        means = np.mean(cell_means_flat[nonempty], axis=0, dtype=np.float64)
        for v_idx, name in enumerate(value_names):
            result[f"diff_{name}"] = _clean_float(
                float(means[v_idx]), f"{label}.diff_{name}"
            )
    return result


def compute_analog_tables(
    s0: np.ndarray,
    h: np.ndarray,
    truth: np.ndarray,
    forecasts: Mapping[str, np.ndarray],
    models: Tuple[str, ...],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, str],
]:
    """Compute two-stage paired analog tables in float64 across all cells and domains."""
    import numpy as np

    for label, cube in (
        ("S0", s0),
        ("H", h),
        ("truth", truth),
    ):
        if cube.shape != CUBE_SHAPE or cube.dtype != np.float64:
            raise AnalogError(f"Expected float64 cube {CUBE_SHAPE} for {label}")
        if not bool(np.isfinite(cube).all()):
            raise AnalogError(f"Non-finite values in cube {label}")

    value_names: Tuple[str, ...] = ("S0", "H", "truth") + models
    value_cubes: List[np.ndarray] = [s0, h, truth]
    for model_name in models:
        arr = forecasts[model_name]
        if arr.shape != CUBE_SHAPE or arr.dtype != np.float64:
            raise AnalogError(
                f"Expected float64 cube {CUBE_SHAPE} for forecast {model_name}"
            )
        if not bool(np.isfinite(arr).all()):
            raise AnalogError(f"Non-finite values in forecast {model_name}")
        value_cubes.append(arr)

    n_values = len(value_names)
    idx_i, idx_j = np.triu_indices(YEARS, k=1)

    cell_n_pairs: Dict[str, np.ndarray] = {
        subset: np.zeros((SEASONS, LEADS), dtype=np.int64) for subset in SUBSETS
    }
    cell_means: Dict[str, np.ndarray] = {
        subset: np.full((SEASONS, LEADS, n_values), np.nan, dtype=np.float64)
        for subset in SUBSETS
    }
    mask_hashers: Dict[str, Any] = {subset: hashlib.sha256() for subset in SUBSETS}

    for k in range(SEASONS):
        for l_idx in range(LEADS):
            s0_vec = s0[:, k, l_idx]
            h_vec = h[:, k, l_idx]
            s0_i = s0_vec[idx_i]
            s0_j = s0_vec[idx_j]
            h_i = h_vec[idx_i]
            h_j = h_vec[idx_j]

            mask_all = (np.abs(s0_i - s0_j) <= S0_MAX_DIFF) & (
                np.abs(h_i - h_j) >= H_MIN_DIFF
            )
            masks = {
                "all": mask_all,
                "warm": mask_all & (s0_i >= WARM_MIN_S0) & (s0_j >= WARM_MIN_S0),
                "cold": mask_all & (s0_i <= COLD_MAX_S0) & (s0_j <= COLD_MAX_S0),
            }

            for subset in SUBSETS:
                mask = masks[subset]
                mask_hashers[subset].update(mask.astype(np.uint8).tobytes())
                sel_i = idx_i[mask]
                sel_j = idx_j[mask]
                n_pairs = int(sel_i.size)
                cell_n_pairs[subset][k, l_idx] = n_pairs
                if n_pairs == 0:
                    continue

                i_gt_j = h_vec[sel_i] > h_vec[sel_j]
                hi = np.where(i_gt_j, sel_i, sel_j)
                lo = np.where(i_gt_j, sel_j, sel_i)
                if not bool(np.all(h_vec[hi] > h_vec[lo])):
                    raise AnalogError(
                        f"Pair ordering invariant violated at subset={subset}, "
                        f"season={k + 1}, lead={l_idx + LEAD_START}"
                    )

                for v_idx, v_cube in enumerate(value_cubes):
                    vec = v_cube[:, k, l_idx]
                    diffs = vec[hi] - vec[lo]
                    if not bool(np.isfinite(diffs).all()):
                        raise AnalogError(
                            f"Non-finite pair difference at subset={subset}, "
                            f"season={k + 1}, lead={l_idx + LEAD_START}, "
                            f"field={value_names[v_idx]}"
                        )
                    c_mean = float(np.mean(diffs, dtype=np.float64))
                    cell_means[subset][k, l_idx, v_idx] = _clean_float(
                        c_mean,
                        f"{subset}[season={k + 1},lead={l_idx + LEAD_START}].{value_names[v_idx]}",
                    )

    pair_masks_sha256: Dict[str, str] = {
        subset: mask_hashers[subset].hexdigest() for subset in SUBSETS
    }

    band_rows: List[Dict[str, Any]] = []
    for subset in SUBSETS:
        np_grid = cell_n_pairs[subset]
        cm_grid = cell_means[subset]
        for band_name, lead_start, lead_end in BANDS:
            l_slice = slice(lead_start - LEAD_START, lead_end - LEAD_START + 1)
            agg = _aggregate_domain(
                np_grid[:, l_slice].reshape(-1),
                cm_grid[:, l_slice, :].reshape(-1, n_values),
                value_names,
                f"band[{subset},{band_name}]",
            )
            row: Dict[str, Any] = {
                "subset": subset,
                "band": band_name,
                "lead_start": lead_start,
                "lead_end": lead_end,
            }
            row.update(agg)
            band_rows.append(row)

    lead_rows: List[Dict[str, Any]] = []
    for subset in SUBSETS:
        np_grid = cell_n_pairs[subset]
        cm_grid = cell_means[subset]
        for l_idx in range(LEADS):
            lead = l_idx + LEAD_START
            agg = _aggregate_domain(
                np_grid[:, l_idx].reshape(-1),
                cm_grid[:, l_idx, :].reshape(-1, n_values),
                value_names,
                f"lead[{subset},{lead}]",
            )
            row = {"subset": subset, "lead": lead}
            row.update(agg)
            lead_rows.append(row)

    season_band_rows: List[Dict[str, Any]] = []
    for subset in SUBSETS:
        np_grid = cell_n_pairs[subset]
        cm_grid = cell_means[subset]
        for k in range(SEASONS):
            season = k + 1
            season_name = SEASON_NAMES[k]
            for band_name, lead_start, lead_end in BANDS:
                l_slice = slice(lead_start - LEAD_START, lead_end - LEAD_START + 1)
                agg = _aggregate_domain(
                    np_grid[k, l_slice].reshape(-1),
                    cm_grid[k, l_slice, :].reshape(-1, n_values),
                    value_names,
                    f"season_band[{subset},{season},{band_name}]",
                )
                row = {
                    "subset": subset,
                    "season": season,
                    "season_name": season_name,
                    "band": band_name,
                    "lead_start": lead_start,
                    "lead_end": lead_end,
                }
                row.update(agg)
                season_band_rows.append(row)

    cell_rows: List[Dict[str, Any]] = []
    for subset in SUBSETS:
        np_grid = cell_n_pairs[subset]
        cm_grid = cell_means[subset]
        for k in range(SEASONS):
            season = k + 1
            season_name = SEASON_NAMES[k]
            for l_idx in range(LEADS):
                lead = l_idx + LEAD_START
                init_month = _compute_init_month(season, lead)
                agg = _aggregate_domain(
                    np_grid[k : k + 1, l_idx : l_idx + 1].reshape(-1),
                    cm_grid[k : k + 1, l_idx : l_idx + 1, :].reshape(-1, n_values),
                    value_names,
                    f"cell[{subset},{season},{lead}]",
                )
                row = {
                    "subset": subset,
                    "season": season,
                    "season_name": season_name,
                    "lead": lead,
                    "init_month": init_month,
                }
                row.update(agg)
                cell_rows.append(row)

    return band_rows, lead_rows, season_band_rows, cell_rows, pair_masks_sha256


def run_analogs(
    root: Union[Path, str],
    out: Union[Path, str],
    *,
    base_tol: float = DEFAULT_BASE_TOL,
) -> Dict[str, Any]:
    """Validate frozen artifacts, compute paired analogs, and atomically write outputs."""
    if not _is_finite_number(base_tol) or float(base_tol) < 0.0:
        raise AnalogError(
            f"base_tol must be a non-negative finite number, got {base_tol!r}"
        )
    tol_f = float(base_tol)

    run_root = Path(root)
    if not run_root.is_dir():
        raise AnalogError("Run root does not exist or is not a directory")

    out_dir = Path(out)
    if (out_dir.exists() or out_dir.is_symlink()) and not out_dir.is_dir():
        raise AnalogError("Output path exists and is not a directory")

    import numpy as np

    (
        truth_f64,
        ham_f64,
        neural_preds,
        neural_models,
        pred_sha,
        eval_summary_present,
        eval_summary_sha,
    ) = _load_predictions(run_root)

    (
        s0_f64,
        h_f64,
        physical_artifacts,
        max_base_abs_diff,
        shared_meta_keys,
        shared_meta_sha,
    ) = _validate_and_load_physical(
        run_root=run_root,
        neural_models=neural_models,
        truth_ref=truth_f64,
        neural_preds=neural_preds,
        base_tol=tol_f,
    )

    models: Tuple[str, ...] = (HAM_MODEL,) + neural_models
    forecasts: Dict[str, np.ndarray] = {HAM_MODEL: ham_f64}
    for model_name in neural_models:
        ens_cube = np.mean(neural_preds[model_name], axis=0, dtype=np.float64)
        if not bool(np.isfinite(ens_cube).all()):
            raise AnalogError(f"Non-finite ensemble mean for model {model_name}")
        forecasts[model_name] = np.ascontiguousarray(ens_cube, dtype=np.float64)

    band_rows, lead_rows, season_band_rows, cell_rows, pair_masks_sha256 = (
        compute_analog_tables(
            s0=s0_f64,
            h=h_f64,
            truth=truth_f64,
            forecasts=forecasts,
            models=models,
        )
    )

    input_stats: Dict[str, Dict[str, Any]] = {
        "S0": _compute_input_stats(s0_f64, "S0"),
        "H": _compute_input_stats(h_f64, "H"),
        "truth": _compute_input_stats(truth_f64, "truth"),
    }
    input_stats_sha = _canonical_json_sha256(input_stats)

    value_names: Tuple[str, ...] = ("S0", "H", "truth") + models
    diff_cols: Tuple[str, ...] = tuple(f"diff_{name}" for name in value_names)

    band_cols: Tuple[str, ...] = (
        "subset",
        "band",
        "lead_start",
        "lead_end",
        "n_pairs",
        "n_cells",
        "n_cells_total",
        "is_empty",
    ) + diff_cols
    lead_cols: Tuple[str, ...] = (
        "subset",
        "lead",
        "n_pairs",
        "n_cells",
        "n_cells_total",
        "is_empty",
    ) + diff_cols
    season_band_cols: Tuple[str, ...] = (
        "subset",
        "season",
        "season_name",
        "band",
        "lead_start",
        "lead_end",
        "n_pairs",
        "n_cells",
        "n_cells_total",
        "is_empty",
    ) + diff_cols
    cell_cols: Tuple[str, ...] = (
        "subset",
        "season",
        "season_name",
        "lead",
        "init_month",
        "n_pairs",
        "n_cells",
        "n_cells_total",
        "is_empty",
    ) + diff_cols

    band_csv_bytes, band_csv_sha = _render_csv_bytes(band_cols, band_rows, diff_cols)
    lead_csv_bytes, lead_csv_sha = _render_csv_bytes(lead_cols, lead_rows, diff_cols)
    season_band_csv_bytes, season_band_csv_sha = _render_csv_bytes(
        season_band_cols, season_band_rows, diff_cols
    )
    cell_csv_bytes, cell_csv_sha = _render_csv_bytes(cell_cols, cell_rows, diff_cols)

    structured_band_summary: Dict[str, Dict[str, Dict[str, Any]]] = {
        subset: {} for subset in SUBSETS
    }
    for row in band_rows:
        subset_name = str(row["subset"])
        band_name = str(row["band"])
        structured_band_summary[subset_name][band_name] = {
            "lead_start": int(row["lead_start"]),
            "lead_end": int(row["lead_end"]),
            "n_pairs": int(row["n_pairs"]),
            "n_cells": int(row["n_cells"]),
            "n_cells_total": int(row["n_cells_total"]),
            "empty": bool(row["is_empty"]),
            "diffs": {col: row[col] for col in diff_cols},
        }

    code_sha = _sha256_file(Path(__file__).resolve(), "ocean/analogs.py")

    summary_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "thresholds": {
            "s0_max_abs_diff": S0_MAX_DIFF,
            "h_min_abs_diff": H_MIN_DIFF,
            "warm_min_s0": WARM_MIN_S0,
            "cold_max_s0": COLD_MAX_S0,
            "inclusive_inequalities": {
                "s0_diff": "<=",
                "h_diff": ">=",
                "warm_s0": ">=",
                "cold_s0": "<=",
            },
        },
        "ordering": {
            "pair_domain": "unordered_year_pairs_0_le_i_lt_j_lt_34",
            "max_pairs_per_cell": MAX_PAIRS_PER_CELL,
            "direction": "larger_H_minus_smaller_H",
            "residual_surface_signed": True,
            "ensemble_before_diff": True,
        },
        "aggregation": {
            "stage_1": "mean_within_each_nonempty_cell_float64",
            "stage_2": "equal_mean_across_nonempty_cells_only_float64",
            "pair_count_weighted": False,
            "empty_domain_value": None,
            "empty_domain_flag": "empty",
            "csv_empty_domain_value": "",
            "csv_empty_domain_flag": "is_empty",
        },
        "models": list(models),
        "neural_models": list(neural_models),
        "seeds": list(SEEDS),
        "subsets": list(SUBSETS),
        "bands": [
            {"band": name, "lead_start": lead_start, "lead_end": lead_end}
            for name, lead_start, lead_end in BANDS
        ],
        "caveats": list(CAVEATS),
        "inputs": {
            "predictions_path": "eval/predictions.npz",
            "predictions_sha256": pred_sha,
            "eval_summary_present": eval_summary_present,
            "eval_summary_path": "eval/summary.json" if eval_summary_present else None,
            "eval_summary_sha256": eval_summary_sha,
            "physical_dir": "physical",
            "physical_artifacts": physical_artifacts,
            "code": {"ocean/analogs.py": code_sha},
        },
        "consistency_checks": {
            "predictions_keys_verified": True,
            "eval_summary_checked": eval_summary_present,
            "physical_tree_exact": True,
            "physical_sha256_verified_count": len(neural_models) * len(SEEDS),
            "s0_exact_equal_across_all_model_seeds": True,
            "h_exact_equal_across_all_model_seeds": True,
            "truth_exact_equal_across_all_model_seeds_and_predictions": True,
            "base_matches_predictions": True,
            "base_tol": _clean_float(tol_f, "base_tol"),
            "max_base_abs_diff": max_base_abs_diff,
            "shared_metadata_consistent": True,
            "shared_metadata_keys": shared_meta_keys,
            "shared_metadata_sha256": shared_meta_sha,
            "forecast_groups_share_inputs_and_masks": True,
            "forecast_groups_verified": list(models),
            "shared_input_stats_sha256": input_stats_sha,
            "pair_masks_sha256": pair_masks_sha256,
        },
        "input_stats": input_stats,
        "outputs": {
            "band_summary_csv": {
                "path": "band_summary.csv",
                "sha256": band_csv_sha,
                "rows": len(band_rows),
            },
            "lead_summary_csv": {
                "path": "lead_summary.csv",
                "sha256": lead_csv_sha,
                "rows": len(lead_rows),
            },
            "season_band_summary_csv": {
                "path": "season_band_summary.csv",
                "sha256": season_band_csv_sha,
                "rows": len(season_band_rows),
            },
            "cell_summary_csv": {
                "path": "cell_summary.csv",
                "sha256": cell_csv_sha,
                "rows": len(cell_rows),
            },
        },
        "band_summary": structured_band_summary,
    }

    summary_bytes = _serialize_json_bytes(summary_payload, "summary.json")

    _atomic_write_bytes(out_dir / "band_summary.csv", band_csv_bytes)
    _atomic_write_bytes(out_dir / "lead_summary.csv", lead_csv_bytes)
    _atomic_write_bytes(out_dir / "season_band_summary.csv", season_band_csv_bytes)
    _atomic_write_bytes(out_dir / "cell_summary.csv", cell_csv_bytes)
    _atomic_write_bytes(out_dir / "summary.json", summary_bytes)

    return summary_payload


def _nonneg_finite_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected float, got {raw!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError(
            f"Value must be finite and >= 0, got {raw!r}"
        )
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean.analogs",
        description=(
            "Compute paired historical heat-memory analogs from frozen eval and "
            "physical artifacts."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Private run directory containing eval/ and physical/ artifacts.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for aggregate CSV tables and summary.json.",
    )
    parser.add_argument(
        "--base-tol",
        type=_nonneg_finite_float,
        default=DEFAULT_BASE_TOL,
        help=f"rtol/atol tolerance comparing physical base to predictions.npz (default: {DEFAULT_BASE_TOL}).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m ocean.analogs --root RUN --out RUN/analogs`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        run_analogs(args.root, args.out, base_tol=args.base_tol)
    except (AnalogError, ValueError, OSError) as exc:
        print(f"ocean.analogs error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
