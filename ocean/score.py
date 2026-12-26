"""Statistical scoring, block bootstrap, event diagnostics, and gate evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Optional, Sequence

import numpy as np

N_YEARS = 34
N_SEASONS = 12
N_LEADS = 22
N_CELLS = N_SEASONS * N_LEADS
DEV_YEARS = 23

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
CANDIDATE_MODELS: tuple[str, ...] = ("A", "B", "C")
BASE_SEEDED_MODELS: tuple[str, ...] = ("A", "B", "C", "Hu")
REFERENCE_MODELS: tuple[str, ...] = ("Ham", "Hu")

BANDS: tuple[tuple[str, int, int], ...] = (
    ("2-23", 2, 23),
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
    ("13-23", 13, 23),
)
BAND_NAMES: tuple[str, ...] = tuple(name for name, _, _ in BANDS)
REGIMES: tuple[str, ...] = ("warm", "cold", "non_extreme")

DEFAULT_BOOTSTRAP_DRAWS = 10000
DEFAULT_BOOTSTRAP_BATCH_SIZE = 500
DEFAULT_BOOTSTRAP_SEED = 20261226
BLOCK_LENGTH = 3
EVENT_SIGMA = 1.5

MIN_LEAD_WINS = 20
MIN_SEASON_WINS = 11
MIN_CELL_WINS = 212

FREEZE_VERSION = 1
OUTPUT_FILES: tuple[str, ...] = (
    "cells.csv",
    "bands.csv",
    "leads.csv",
    "seasons.csv",
    "seeds.csv",
    "events.csv",
    "comparisons.csv",
    "coverage.csv",
    "gate.json",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NUMERIC_KINDS = ("f", "i", "u")
_EPS = float(np.finfo(np.float64).eps)
_CONST_REL_TOL = 64.0 * _EPS


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _validate_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid SHA-256 digest for {label}")
    return value


def _sha256_file(path: Path, label: str) -> str:
    if path.is_symlink():
        raise ValueError(f"Symlink rejected for required regular file: {label}")
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {label}")
    if not path.is_file():
        raise ValueError(f"Required path is not a regular file: {label}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _read_finite_json_object(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError(f"Symlink rejected for required JSON file: {label}")
    if not path.exists():
        raise FileNotFoundError(f"Missing required JSON file: {label}")
    if not path.is_file():
        raise ValueError(f"Required JSON path is not a regular file: {label}")
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse finite JSON file {label}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return data


def _ensure_outputs_absent(out_path: Path) -> None:
    if out_path.is_symlink() or (out_path.exists() and not out_path.is_dir()):
        raise FileExistsError(
            "Output path exists and is not a regular directory; refusing to overwrite"
        )
    if out_path.is_dir():
        existing = [
            name
            for name in OUTPUT_FILES
            if (out_path / name).exists() or (out_path / name).is_symlink()
        ]
        if existing:
            raise FileExistsError(
                "Output directory already contains existing score artifact(s) "
                f"({', '.join(existing)}); refusing to overwrite"
            )


def ensemble_mean(arr: np.ndarray) -> np.ndarray:
    """Compute float64 ensemble mean along axis 0 without drift on identical members."""
    values = np.asarray(arr, dtype=np.float64)
    if values.ndim < 1 or values.shape[0] < 1:
        raise ValueError(
            f"ensemble_mean requires a non-empty axis 0, got shape {values.shape}"
        )
    finite_mask = np.all(np.isfinite(values), axis=0)
    if values.shape[0] == 1:
        return np.where(finite_mask, values[0], np.nan)

    anchor = np.where(finite_mask, values[0], 0.0)
    safe_values = np.where(finite_mask[None, ...], values, 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        deltas = safe_values - anchor[None, ...]
        mean_vals = anchor + np.mean(deltas, axis=0)
    overflow_mask = finite_mask & (~np.isfinite(mean_vals))
    if np.any(overflow_mask):
        fallback = np.sum(safe_values / float(values.shape[0]), axis=0)
        mean_vals = np.where(overflow_mask, fallback, mean_vals)
    return np.where(finite_mask, mean_vals, np.nan)


def _validate_numeric_array(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    if arr.dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(f"{label} must have a numeric dtype, got {arr.dtype}")
    if arr.shape != expected_shape:
        raise ValueError(
            f"{label} must have shape {expected_shape}, got {arr.shape}"
        )
    return np.array(arr, dtype=np.float64, copy=True)


def _format_float(value: float) -> str:
    val = float(value)
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0.0 else "-inf"
    if val == 0.0:
        val = 0.0
    return repr(val)


def _finite_or_none(value: float) -> Optional[float]:
    val = float(value)
    if not math.isfinite(val):
        return None
    if val == 0.0:
        return 0.0
    return val


def _anchor_center_axis0(
    values: np.ndarray,
    eq_mask: np.ndarray,
) -> np.ndarray:
    """Two-step anchor centering along axis 0 with overflow-safe fallback."""
    shift_eq = np.asarray(eq_mask, dtype=bool)[None, ...]
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = values - values[0:1]
        shift_finite = np.all(np.isfinite(shifted), axis=0)
        shift_finite_b = shift_finite[None, ...]
        safe_shifted = np.where(shift_finite_b, shifted, 0.0)
        centered_shifted = safe_shifted - np.mean(
            safe_shifted, axis=0, keepdims=True
        )
        if np.all(shift_finite):
            centered = centered_shifted
        else:
            direct = values - np.mean(values, axis=0, keepdims=True)
            centered = np.where(shift_finite_b, centered_shifted, direct)
    return np.where(shift_eq, 0.0, centered)


def _is_constant_1d(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax == vmin:
        return True
    scale = max(abs(vmin), abs(vmax))
    if not math.isfinite(scale) or scale == 0.0:
        return False
    centered = _anchor_center_axis0(values, np.array(False))
    with np.errstate(over="ignore", invalid="ignore"):
        var = float(np.mean(centered * centered))
    if not math.isfinite(var):
        return False
    return math.sqrt(max(var, 0.0)) <= _CONST_REL_TOL * scale


def _pearson_r_1d(pred: np.ndarray, obs: np.ndarray) -> float:
    if pred.size < 2 or obs.size < 2:
        return float("nan")
    if _is_constant_1d(pred) or _is_constant_1d(obs):
        return float("nan")
    dp = _anchor_center_axis0(pred, np.array(False))
    do = _anchor_center_axis0(obs, np.array(False))
    with np.errstate(over="ignore", invalid="ignore"):
        p_sd = math.sqrt(max(float(np.mean(dp * dp)), 0.0))
        o_sd = math.sqrt(max(float(np.mean(do * do)), 0.0))
        denom = p_sd * o_sd
        if denom <= 0.0 or not math.isfinite(denom):
            return float("nan")
        r_val = float(np.mean(dp * do)) / denom
    if not math.isfinite(r_val):
        return float("nan")
    return float(min(1.0, max(-1.0, r_val)))


def load_selection(root: Path) -> tuple[str, bool]:
    """Load and validate selection.json."""
    sel_path = Path(root) / "selection.json"
    data = _read_finite_json_object(sel_path, "selection.json")
    primary = data.get("primary")
    if not isinstance(primary, str) or primary not in CANDIDATE_MODELS:
        raise ValueError(
            f"selection.json 'primary' must be one of {CANDIDATE_MODELS}"
        )
    static_required = data.get("static_required")
    if not isinstance(static_required, bool):
        raise ValueError("selection.json 'static_required' must be a boolean")
    return primary, static_required


def verify_frozen_inputs(root: Path) -> dict[str, Any]:
    """Verify freeze.json, eval/summary.json, selection.json, and predictions.npz digests."""
    run_root = Path(root)
    if not run_root.is_dir():
        raise FileNotFoundError("Run root directory does not exist")

    freeze = _read_finite_json_object(run_root / "freeze.json", "freeze.json")
    summary = _read_finite_json_object(
        run_root / "eval" / "summary.json", "eval/summary.json"
    )
    selection = _read_finite_json_object(
        run_root / "selection.json", "selection.json"
    )

    actual_selection_sha = _sha256_file(
        run_root / "selection.json", "selection.json"
    )
    actual_freeze_sha = _sha256_file(run_root / "freeze.json", "freeze.json")
    actual_predictions_sha = _sha256_file(
        run_root / "eval" / "predictions.npz", "eval/predictions.npz"
    )

    version = freeze.get("version")
    if not _is_strict_int(version) or version != FREEZE_VERSION:
        raise ValueError(f"Unsupported freeze.json version: {version!r}")

    primary = freeze.get("primary")
    if not isinstance(primary, str) or primary not in CANDIDATE_MODELS:
        raise ValueError(
            f"Invalid primary model in freeze.json: {primary!r}"
        )
    static_required = freeze.get("static_required")
    if not isinstance(static_required, bool):
        raise ValueError("freeze.json 'static_required' must be a boolean")

    expected_models = list(seeded_model_names(static_required))
    expected_seeds = list(SEEDS)

    freeze_models = freeze.get("models")
    if (
        not isinstance(freeze_models, list)
        or not all(isinstance(m, str) for m in freeze_models)
        or freeze_models != expected_models
    ):
        raise ValueError(
            f"freeze.json models mismatch: expected {expected_models}, got {freeze_models!r}"
        )

    freeze_seeds = freeze.get("seeds")
    if (
        not isinstance(freeze_seeds, list)
        or not all(_is_strict_int(s) for s in freeze_seeds)
        or freeze_seeds != expected_seeds
    ):
        raise ValueError(
            f"freeze.json seeds mismatch: expected {expected_seeds}, got {freeze_seeds!r}"
        )

    sel_block = freeze.get("selection")
    if not isinstance(sel_block, dict) or sel_block.get("path") != "selection.json":
        raise ValueError("freeze.json 'selection' block is malformed")
    recorded_sel_sha = _validate_sha256(
        sel_block.get("sha256"), "freeze.selection.sha256"
    )
    if recorded_sel_sha != actual_selection_sha:
        raise ValueError("selection.json SHA-256 does not match freeze.json")

    sel_primary = selection.get("primary")
    if not isinstance(sel_primary, str) or sel_primary != primary:
        raise ValueError("selection.json 'primary' does not match freeze.json")
    sel_static = selection.get("static_required")
    if not isinstance(sel_static, bool) or sel_static != static_required:
        raise ValueError(
            "selection.json 'static_required' does not match freeze.json"
        )
    if "models" in selection:
        sel_models = selection.get("models")
        if (
            not isinstance(sel_models, list)
            or not all(isinstance(m, str) for m in sel_models)
            or sel_models != expected_models
        ):
            raise ValueError("selection.json 'models' does not match freeze.json")

    if "dev_summary" in freeze:
        dev_summary_block = freeze.get("dev_summary")
        if (
            not isinstance(dev_summary_block, dict)
            or dev_summary_block.get("path") != "dev_summary.csv"
        ):
            raise ValueError("freeze.json 'dev_summary' block is malformed")
        recorded_dev_summary_sha = _validate_sha256(
            dev_summary_block.get("sha256"), "freeze.dev_summary.sha256"
        )
        actual_dev_summary_sha = _sha256_file(
            run_root / "dev_summary.csv", "dev_summary.csv"
        )
        if actual_dev_summary_sha != recorded_dev_summary_sha:
            raise ValueError(
                "dev_summary.csv SHA-256 does not match freeze.json"
            )

    if "chosen" in freeze:
        chosen = freeze.get("chosen")
        if not isinstance(chosen, dict) or set(chosen.keys()) != set(expected_models):
            raise ValueError("freeze.json 'chosen' keys do not match models")

    if "refit" in freeze:
        refit = freeze.get("refit")
        expected_seed_keys = {str(s) for s in SEEDS}
        if not isinstance(refit, dict) or set(refit.keys()) != set(expected_models):
            raise ValueError("freeze.json 'refit' model keys do not match models")
        for model_name in expected_models:
            model_refit = refit[model_name]
            if (
                not isinstance(model_refit, dict)
                or set(model_refit.keys()) != expected_seed_keys
            ):
                raise ValueError(
                    f"freeze.json 'refit' seed keys mismatch for model {model_name}"
                )
            for seed_key in sorted(expected_seed_keys):
                record = model_refit[seed_key]
                if not isinstance(record, dict):
                    raise ValueError(
                        "freeze.json 'refit' record must be an object for "
                        f"{model_name}/{seed_key}"
                    )
                if "selection_sha256" in record:
                    rec_sel_sha = _validate_sha256(
                        record.get("selection_sha256"),
                        f"freeze.refit.{model_name}.{seed_key}.selection_sha256",
                    )
                    if rec_sel_sha != actual_selection_sha:
                        raise ValueError(
                            "freeze.json refit selection_sha256 mismatch for "
                            f"{model_name}/{seed_key}"
                        )
                if "dev_npz_sha256" in record:
                    rec_dev_sha = _validate_sha256(
                        record.get("dev_npz_sha256"),
                        f"freeze.refit.{model_name}.{seed_key}.dev_npz_sha256",
                    )
                    rel_dev = f"dev/{model_name}/{seed_key}/dev.npz"
                    actual_dev_sha = _sha256_file(
                        run_root / "dev" / model_name / seed_key / "dev.npz",
                        rel_dev,
                    )
                    if actual_dev_sha != rec_dev_sha:
                        raise ValueError(
                            f"SHA-256 mismatch for {rel_dev} against freeze.json"
                        )

    if "code" in freeze:
        code_block = freeze.get("code")
        if not isinstance(code_block, dict) or not code_block:
            raise ValueError("freeze.json 'code' block must be a non-empty object")
        for code_key, code_digest in code_block.items():
            if not isinstance(code_key, str) or not code_key:
                raise ValueError("Invalid code path key in freeze.json")
            _validate_sha256(code_digest, f"freeze.code[{code_key}]")

    if summary.get("freeze_path") != "freeze.json":
        raise ValueError("eval/summary.json 'freeze_path' must equal 'freeze.json'")
    recorded_freeze_sha = _validate_sha256(
        summary.get("freeze_sha256"), "eval/summary.json.freeze_sha256"
    )
    if recorded_freeze_sha != actual_freeze_sha:
        raise ValueError("freeze.json SHA-256 does not match eval/summary.json")

    if summary.get("predictions_path") != "eval/predictions.npz":
        raise ValueError(
            "eval/summary.json 'predictions_path' must equal 'eval/predictions.npz'"
        )
    recorded_predictions_sha = _validate_sha256(
        summary.get("predictions_sha256"),
        "eval/summary.json.predictions_sha256",
    )
    if recorded_predictions_sha != actual_predictions_sha:
        raise ValueError(
            "eval/predictions.npz SHA-256 does not match eval/summary.json"
        )

    sum_primary = summary.get("primary")
    if not isinstance(sum_primary, str) or sum_primary != primary:
        raise ValueError("eval/summary.json 'primary' does not match freeze.json")
    sum_static = summary.get("static_required")
    if not isinstance(sum_static, bool) or sum_static != static_required:
        raise ValueError(
            "eval/summary.json 'static_required' does not match freeze.json"
        )
    sum_models = summary.get("models")
    if (
        not isinstance(sum_models, list)
        or not all(isinstance(m, str) for m in sum_models)
        or sum_models != expected_models
    ):
        raise ValueError("eval/summary.json 'models' does not match freeze.json")
    sum_seeds = summary.get("seeds")
    if (
        not isinstance(sum_seeds, list)
        or not all(_is_strict_int(s) for s in sum_seeds)
        or sum_seeds != expected_seeds
    ):
        raise ValueError("eval/summary.json 'seeds' does not match freeze.json")

    if "shapes" in summary:
        shapes = summary.get("shapes")
        expected_shape_keys = {"truth", "Ham"} | set(expected_models)
        if not isinstance(shapes, dict) or set(shapes.keys()) != expected_shape_keys:
            raise ValueError(
                "eval/summary.json 'shapes' keys do not match expected arrays"
            )
        for key in ("truth", "Ham"):
            shape_val = shapes[key]
            if (
                not isinstance(shape_val, list)
                or not all(_is_strict_int(v) for v in shape_val)
                or shape_val != [N_YEARS, N_SEASONS, N_LEADS]
            ):
                raise ValueError(
                    f"eval/summary.json shapes[{key!r}] mismatch: got {shape_val!r}"
                )
        for model_name in expected_models:
            shape_val = shapes[model_name]
            if (
                not isinstance(shape_val, list)
                or not all(_is_strict_int(v) for v in shape_val)
                or shape_val != [len(SEEDS), N_YEARS, N_SEASONS, N_LEADS]
            ):
                raise ValueError(
                    f"eval/summary.json shapes[{model_name!r}] mismatch: got {shape_val!r}"
                )

    if "ham_check" in summary:
        ham_check = summary.get("ham_check")
        if not isinstance(ham_check, dict):
            raise ValueError("eval/summary.json 'ham_check' must be an object")
        if ham_check.get("passed") is not True:
            raise ValueError("eval/summary.json reports failed Ham verification")

    if "metrics" in summary and not isinstance(summary.get("metrics"), dict):
        raise ValueError("eval/summary.json 'metrics' must be an object")

    return {
        "primary": primary,
        "static_required": static_required,
        "models": expected_models,
        "seeds": expected_seeds,
        "freeze_version": int(version),
        "selection_sha256": actual_selection_sha,
        "freeze_sha256": actual_freeze_sha,
        "predictions_sha256": actual_predictions_sha,
    }


def seeded_model_names(static_required: bool) -> tuple[str, ...]:
    """Return ordered seeded model names."""
    if static_required:
        return BASE_SEEDED_MODELS + ("S",)
    return BASE_SEEDED_MODELS


def all_model_names(static_required: bool) -> tuple[str, ...]:
    """Return ordered list of all evaluated models including Ham."""
    return seeded_model_names(static_required) + ("Ham",)


def load_predictions(
    root: Path,
    static_required: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load and validate eval/predictions.npz, ensembling seeded models first."""
    pred_path = Path(root) / "eval" / "predictions.npz"
    if pred_path.is_symlink():
        raise ValueError("Symlink rejected for eval/predictions.npz")
    if not pred_path.is_file():
        raise FileNotFoundError("Missing eval/predictions.npz")

    seeded_names = seeded_model_names(static_required)
    seeded_preds: dict[str, np.ndarray] = {}
    ensemble_preds: dict[str, np.ndarray] = {}

    with np.load(pred_path, allow_pickle=False) as npz:
        available = set(npz.files)
        if static_required and "S" not in available:
            raise ValueError(
                "Missing 'S' in eval/predictions.npz when static_required is True"
            )
        if (not static_required) and "S" in available:
            raise ValueError(
                "Unexpected 'S' in eval/predictions.npz when static_required is False"
            )

        for key in ("truth", "Ham"):
            if key not in available:
                raise ValueError(f"Missing {key!r} in eval/predictions.npz")

        truth = _validate_numeric_array(
            npz["truth"],
            (N_YEARS, N_SEASONS, N_LEADS),
            "predictions.npz['truth']",
        )
        ham = _validate_numeric_array(
            npz["Ham"],
            (N_YEARS, N_SEASONS, N_LEADS),
            "predictions.npz['Ham']",
        )

        for model in seeded_names:
            if model not in available:
                raise ValueError(f"Missing {model!r} in eval/predictions.npz")
            arr = _validate_numeric_array(
                npz[model],
                (len(SEEDS), N_YEARS, N_SEASONS, N_LEADS),
                f"predictions.npz[{model!r}]",
            )
            seeded_preds[model] = arr
            ensemble_preds[model] = ensemble_mean(arr)

        ensemble_preds["Ham"] = ham

    return truth, ensemble_preds, seeded_preds


def load_dev_thresholds(
    root: Path,
    seeded_models: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Verify SODA development truth across all models/seeds and compute tail thresholds."""
    root_path = Path(root)
    ref_truth: Optional[np.ndarray] = None

    for model in seeded_models:
        for seed in SEEDS:
            rel_label = f"dev/{model}/{seed}/dev.npz"
            dev_path = root_path / "dev" / model / str(seed) / "dev.npz"
            if dev_path.is_symlink():
                raise ValueError(f"Symlink rejected for {rel_label}")
            if not dev_path.is_file():
                raise FileNotFoundError(f"Missing {rel_label}")
            with np.load(dev_path, allow_pickle=False) as npz:
                if "truth" not in npz.files:
                    raise ValueError(f"Missing 'truth' in {rel_label}")
                arr = _validate_numeric_array(
                    npz["truth"],
                    (DEV_YEARS, N_SEASONS, N_LEADS),
                    f"{rel_label}['truth']",
                )

            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in {rel_label}['truth']")

            lead0 = arr[:, :, 0]
            for lead_idx in range(1, N_LEADS):
                if not np.array_equal(arr[:, :, lead_idx], lead0):
                    raise ValueError(
                        f"Development truth varies across leads in {rel_label}"
                    )

            if ref_truth is None:
                ref_truth = arr
            elif not np.array_equal(arr, ref_truth):
                raise ValueError(
                    f"Development truth mismatch across models/seeds at {rel_label}"
                )

    if ref_truth is None:
        raise ValueError("No seeded models supplied for development truth verification")

    series = ref_truth[:, :, 0]
    s_min = np.min(series, axis=0)
    s_max = np.max(series, axis=0)
    s_eq = s_max == s_min
    scale = np.maximum(np.abs(s_min), np.abs(s_max))
    mu = np.mean(series, axis=0)
    centered = _anchor_center_axis0(series, s_eq)
    with np.errstate(over="ignore", invalid="ignore"):
        var = np.mean(centered * centered, axis=0)
        sd = np.sqrt(np.maximum(var, 0.0))

    if (
        not np.all(np.isfinite(mu))
        or not np.all(np.isfinite(sd))
        or not np.all(s_max > s_min)
        or not np.all(sd > _CONST_REL_TOL * scale)
        or not np.all(sd > 0.0)
    ):
        raise ValueError(
            "Development truth must have strictly positive SD in all 12 seasons"
        )

    warm_thr = mu + EVENT_SIGMA * sd
    cold_thr = mu - EVENT_SIGMA * sd
    return mu, sd, warm_thr, cold_thr


def score_cells(pred: np.ndarray, obs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-cell metrics in float64 across the year axis (axis=0)."""
    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    if p.ndim != 3 or o.ndim != 3 or p.shape != o.shape:
        raise ValueError(
            f"pred and obs must be matching 3D cubes, got {p.shape} and {o.shape}"
        )

    p_finite = np.all(np.isfinite(p), axis=0)
    o_finite = np.all(np.isfinite(o), axis=0)
    pair_finite = p_finite & o_finite

    p_safe = np.where(p_finite[None, :, :], p, 0.0)
    o_safe = np.where(o_finite[None, :, :], o, 0.0)

    p_min = np.min(p_safe, axis=0)
    p_max = np.max(p_safe, axis=0)
    p_eq = p_max == p_min
    p_scale = np.maximum(np.abs(p_min), np.abs(p_max))
    dp = _anchor_center_axis0(p_safe, p_eq)
    with np.errstate(over="ignore", invalid="ignore"):
        p_var = np.mean(dp * dp, axis=0)
    p_const = p_finite & (
        p_eq
        | (
            np.isfinite(p_var)
            & (np.sqrt(np.maximum(p_var, 0.0)) <= _CONST_REL_TOL * p_scale)
        )
    )
    dp = np.where(p_const[None, :, :], 0.0, dp)
    pred_sd = np.where(
        p_finite,
        np.where(p_const, 0.0, np.sqrt(np.maximum(p_var, 0.0))),
        np.nan,
    )

    o_min = np.min(o_safe, axis=0)
    o_max = np.max(o_safe, axis=0)
    o_eq = o_max == o_min
    o_scale = np.maximum(np.abs(o_min), np.abs(o_max))
    do = _anchor_center_axis0(o_safe, o_eq)
    with np.errstate(over="ignore", invalid="ignore"):
        o_var = np.mean(do * do, axis=0)
    o_const = o_finite & (
        o_eq
        | (
            np.isfinite(o_var)
            & (np.sqrt(np.maximum(o_var, 0.0)) <= _CONST_REL_TOL * o_scale)
        )
    )
    do = np.where(o_const[None, :, :], 0.0, do)
    obs_sd = np.where(
        o_finite,
        np.where(o_const, 0.0, np.sqrt(np.maximum(o_var, 0.0))),
        np.nan,
    )

    diff = p_safe - o_safe
    bias = np.where(pair_finite, np.mean(diff, axis=0), np.nan)
    rmse = np.where(pair_finite, np.sqrt(np.mean(diff * diff, axis=0)), np.nan)

    valid_obs_sd = pair_finite & (~o_const) & np.isfinite(obs_sd) & (obs_sd > 0.0)
    safe_obs_sd = np.where(valid_obs_sd, obs_sd, 1.0)
    sd_ratio = np.where(
        valid_obs_sd & np.isfinite(pred_sd), pred_sd / safe_obs_sd, np.nan
    )
    nrmse = np.where(valid_obs_sd & np.isfinite(rmse), rmse / safe_obs_sd, np.nan)

    valid_r = (
        pair_finite
        & (~p_const)
        & (~o_const)
        & np.isfinite(pred_sd)
        & np.isfinite(obs_sd)
        & (pred_sd > 0.0)
        & (obs_sd > 0.0)
    )
    cov = np.mean(dp * do, axis=0)
    denom = np.where(valid_r, pred_sd * obs_sd, 1.0)
    valid_r = valid_r & np.isfinite(denom) & np.isfinite(cov) & (denom > 0.0)
    safe_cov = np.where(valid_r, cov, 0.0)
    safe_denom = np.where(valid_r, denom, 1.0)
    r = np.where(valid_r, np.clip(safe_cov / safe_denom, -1.0, 1.0), np.nan)

    return {
        "r": r,
        "rmse": rmse,
        "bias": bias,
        "sd_ratio": sd_ratio,
        "obs_sd": obs_sd,
        "nrmse": nrmse,
        "pred_finite": p_finite,
        "obs_finite": o_finite,
        "pred_constant": p_const,
        "obs_constant": o_const,
    }


def _band_lead_slice(lead_start: int, lead_end: int) -> slice:
    return slice(lead_start - 2, lead_end - 1)


def aggregate_bands(cell_metrics: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Compute equal-cell-average band summaries using standard np.mean."""
    out: dict[str, dict[str, float]] = {}
    for band_name, lead_start, lead_end in BANDS:
        sl = _band_lead_slice(lead_start, lead_end)
        out[band_name] = {
            metric: float(np.mean(cell_metrics[metric][:, sl]))
            for metric in ("r", "rmse", "bias", "sd_ratio", "nrmse")
        }
    return out


def aggregate_leads(cell_metrics: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Average cell metrics equally across the 12 seasons for each lead."""
    return {
        metric: np.mean(cell_metrics[metric], axis=0)
        for metric in ("r", "rmse", "bias", "sd_ratio", "nrmse")
    }


def aggregate_seasons(cell_metrics: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Average cell metrics equally across the 22 leads for each season."""
    return {
        metric: np.mean(cell_metrics[metric], axis=1)
        for metric in ("r", "rmse", "bias", "sd_ratio", "nrmse", "obs_sd")
    }


def score_events(
    pred: np.ndarray,
    obs: np.ndarray,
    warm_thr: np.ndarray,
    cold_thr: np.ndarray,
) -> list[dict[str, Any]]:
    """Score warm, cold, and non_extreme regimes across all bands."""
    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    warm_b = np.asarray(warm_thr, dtype=np.float64)[None, :, None]
    cold_b = np.asarray(cold_thr, dtype=np.float64)[None, :, None]

    obs_finite_all = np.isfinite(o)
    regime_masks_all = {
        "warm": obs_finite_all & (o >= warm_b),
        "cold": obs_finite_all & (o <= cold_b),
        "non_extreme": obs_finite_all & (o > cold_b) & (o < warm_b),
    }

    rows: list[dict[str, Any]] = []
    for band_name, lead_start, lead_end in BANDS:
        sl = _band_lead_slice(lead_start, lead_end)
        p_band = p[:, :, sl]
        o_band = o[:, :, sl]
        n_band_leads = p_band.shape[2]
        band_obs_all_finite = bool(np.all(np.isfinite(o_band)))

        for regime in REGIMES:
            mask_band = regime_masks_all[regime][:, :, sl]
            ys_match = np.any(mask_band, axis=2)
            count = int(np.sum(ys_match))
            n_samples = int(np.sum(mask_band))
            n_missing_seasons = int(np.sum(np.sum(ys_match, axis=0) == 0))
            missing_events = n_samples == 0

            if missing_events or (not band_obs_all_finite):
                rows.append(
                    {
                        "band": band_name,
                        "regime": regime,
                        "count": count,
                        "n_samples": n_samples,
                        "missing_events": missing_events,
                        "n_missing_seasons": n_missing_seasons,
                        "constant_forecast": False,
                        "constant_obs": False,
                        "mean_forecast": float("nan"),
                        "mean_obs": float("nan"),
                        "obs_amplitude": float("nan"),
                        "pred_amplitude": float("nan"),
                        "bias": float("nan"),
                        "mae": float("nan"),
                        "rmse": float("nan"),
                        "r": float("nan"),
                        "cell_r": float("nan"),
                        "cell_rmse": float("nan"),
                    }
                )
                continue

            p_sel = p_band[mask_band]
            o_sel = o_band[mask_band]
            p_all_finite = bool(np.all(np.isfinite(p_sel)))
            const_obs = bool(_is_constant_1d(o_sel))
            mean_obs = float(np.mean(o_sel))
            obs_amplitude = float(np.mean(np.abs(o_sel)))

            if p_all_finite:
                const_pred = bool(_is_constant_1d(p_sel))
                mean_forecast = float(np.mean(p_sel))
                pred_amplitude = float(np.mean(np.abs(p_sel)))
                diff = p_sel - o_sel
                bias = float(np.mean(diff))
                mae = float(np.mean(np.abs(diff)))
                rmse = float(np.sqrt(np.mean(diff * diff)))
                r_val = _pearson_r_1d(p_sel, o_sel)
            else:
                const_pred = False
                mean_forecast = float("nan")
                pred_amplitude = float("nan")
                bias = float("nan")
                mae = float("nan")
                rmse = float("nan")
                r_val = float("nan")

            cell_r_grid = np.full((N_SEASONS, n_band_leads), np.nan, dtype=np.float64)
            cell_rmse_grid = np.full(
                (N_SEASONS, n_band_leads), np.nan, dtype=np.float64
            )
            for s_idx in range(N_SEASONS):
                for l_off in range(n_band_leads):
                    m_cell = mask_band[:, s_idx, l_off]
                    n_cell = int(np.sum(m_cell))
                    if n_cell < 1:
                        continue
                    pc = p_band[m_cell, s_idx, l_off]
                    oc = o_band[m_cell, s_idx, l_off]
                    if not np.all(np.isfinite(pc)):
                        continue
                    cdiff = pc - oc
                    cell_rmse_grid[s_idx, l_off] = math.sqrt(
                        float(np.mean(cdiff * cdiff))
                    )
                    if n_cell >= 2:
                        cell_r_grid[s_idx, l_off] = _pearson_r_1d(pc, oc)

            rows.append(
                {
                    "band": band_name,
                    "regime": regime,
                    "count": count,
                    "n_samples": n_samples,
                    "missing_events": False,
                    "n_missing_seasons": n_missing_seasons,
                    "constant_forecast": const_pred,
                    "constant_obs": const_obs,
                    "mean_forecast": mean_forecast,
                    "mean_obs": mean_obs,
                    "obs_amplitude": obs_amplitude,
                    "pred_amplitude": pred_amplitude,
                    "bias": bias,
                    "mae": mae,
                    "rmse": rmse,
                    "r": r_val,
                    "cell_r": float(np.mean(cell_r_grid)),
                    "cell_rmse": float(np.mean(cell_rmse_grid)),
                }
            )

    return rows


def make_block_bootstrap_indices(
    n_years: int,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    *,
    block_length: int = BLOCK_LENGTH,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> np.ndarray:
    """Generate synchronous circular block bootstrap year indices."""
    if n_years < 1:
        raise ValueError("n_years must be positive")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if block_length < 1:
        raise ValueError("block_length must be positive")

    n_blocks = (n_years + block_length - 1) // block_length
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_years, size=(n_bootstrap, n_blocks))
    offsets = np.arange(block_length, dtype=np.int64)
    idx = ((starts[:, :, None] + offsets) % n_years).reshape(
        n_bootstrap, n_blocks * block_length
    )[:, :n_years]
    return idx


def _band_column_indices(n_seasons: int, n_leads: int) -> tuple[np.ndarray, ...]:
    cols: list[np.ndarray] = []
    for _, lead_start, lead_end in BANDS:
        lead_idxs = range(lead_start - 2, lead_end - 1)
        band_cols = np.array(
            [s * n_leads + l for s in range(n_seasons) for l in lead_idxs],
            dtype=np.int64,
        )
        cols.append(band_cols)
    return tuple(cols)


def bootstrap_band_metrics(
    preds: dict[str, np.ndarray],
    obs: np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    batch_size: int = DEFAULT_BOOTSTRAP_BATCH_SIZE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute paired circular 3-year block bootstrap band r and RMSE via batched multiplicities."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    obs_f = np.asarray(obs, dtype=np.float64)
    if obs_f.ndim != 3:
        raise ValueError(f"obs must be a 3D cube, got shape {obs_f.shape}")
    n_years, n_seasons, n_leads = obs_f.shape
    if n_years < 1 or n_seasons < 1 or n_leads != N_LEADS:
        raise ValueError(
            f"obs must have n_years >= 1, n_seasons >= 1, and n_leads == {N_LEADS}, "
            f"got shape {obs_f.shape}"
        )
    n_cells = n_seasons * n_leads

    o_flat = obs_f.reshape(n_years, n_cells)
    o_finite = np.all(np.isfinite(o_flat), axis=0)
    o_safe = np.where(o_finite[None, :], o_flat, 0.0)
    o_min = np.min(o_safe, axis=0)
    o_max = np.max(o_safe, axis=0)
    o_eq = o_max == o_min
    o_scale = np.maximum(np.abs(o_min), np.abs(o_max))
    o_tol_lin = _CONST_REL_TOL * o_scale
    o_same_sign = (o_min > 0.0) | (o_max < 0.0)
    o_min_scale = np.minimum(np.abs(o_min), np.abs(o_max))
    with np.errstate(over="ignore", invalid="ignore"):
        o_spread = o_max - o_min
    # Popoviciu subset-invariance bound: only cells that cannot exceed
    # 0.9 * _CONST_REL_TOL on any resampled multiset are permanently masked.
    o_always_const = o_eq | (
        o_same_sign
        & np.isfinite(o_spread)
        & (0.5 * o_spread <= 0.9 * _CONST_REL_TOL * o_min_scale)
    )
    o0 = _anchor_center_axis0(o_safe, o_eq)
    with np.errstate(over="ignore", invalid="ignore"):
        o_var = np.mean(o0 * o0, axis=0)
    o_const = o_finite & (
        o_eq
        | (np.isfinite(o_var) & (np.sqrt(np.maximum(o_var, 0.0)) <= o_tol_lin))
    )
    o_near_const_col = (~o_always_const) & (
        o_const | (np.isfinite(o_spread) & (o_spread <= 1e-6 * o_scale))
    )
    o0 = np.where(o_const[None, :], 0.0, o0)
    o0_sq = o0 * o0

    prepared: dict[str, dict[str, np.ndarray]] = {}
    for model, pred_arr in preds.items():
        p_f = np.asarray(pred_arr, dtype=np.float64)
        if p_f.shape != obs_f.shape:
            raise ValueError(
                f"Model {model!r} cube shape {p_f.shape} != obs shape {obs_f.shape}"
            )
        p_flat = p_f.reshape(n_years, n_cells)
        p_finite = np.all(np.isfinite(p_flat), axis=0)
        cell_valid = p_finite & o_finite
        p_safe = np.where(cell_valid[None, :], p_flat, 0.0)
        o_pair = np.where(cell_valid[None, :], o_safe, 0.0)

        p_min = np.min(p_safe, axis=0)
        p_max = np.max(p_safe, axis=0)
        p_eq = p_max == p_min
        p_scale = np.maximum(np.abs(p_min), np.abs(p_max))
        p_tol_lin = _CONST_REL_TOL * p_scale
        p_same_sign = (p_min > 0.0) | (p_max < 0.0)
        p_min_scale = np.minimum(np.abs(p_min), np.abs(p_max))
        with np.errstate(over="ignore", invalid="ignore"):
            p_spread = p_max - p_min
        p_always_const = p_eq | (
            p_same_sign
            & np.isfinite(p_spread)
            & (0.5 * p_spread <= 0.9 * _CONST_REL_TOL * p_min_scale)
        )
        p0 = _anchor_center_axis0(p_safe, p_eq)
        with np.errstate(over="ignore", invalid="ignore"):
            p_var = np.mean(p0 * p0, axis=0)
        p_const = cell_valid & (
            p_eq
            | (np.isfinite(p_var) & (np.sqrt(np.maximum(p_var, 0.0)) <= p_tol_lin))
        )
        p_near_const_col = (~p_always_const) & (
            p_const | (np.isfinite(p_spread) & (p_spread <= 1e-6 * p_scale))
        )
        p0 = np.where(p_const[None, :], 0.0, p0)

        e2 = (p_safe - o_pair) ** 2
        p0_sq = p0 * p0
        p0_o0 = p0 * o0
        prepared[model] = {
            "cell_valid": cell_valid,
            "r_base_valid": cell_valid & (~p_always_const) & (~o_always_const),
            "force_exact": p_near_const_col | o_near_const_col,
            "p_safe": p_safe,
            "p_tol_lin": p_tol_lin,
            "e2": e2,
            "p0": p0,
            "p0_sq": p0_sq,
            "p0_o0": p0_o0,
        }

    idx = make_block_bootstrap_indices(
        n_years=n_years,
        n_bootstrap=n_bootstrap,
        block_length=BLOCK_LENGTH,
        seed=seed,
    )
    band_cols = _band_column_indices(n_seasons, n_leads)
    n_bands = len(BANDS)

    boot_r = {
        model: np.empty((n_bands, n_bootstrap), dtype=np.float64)
        for model in preds
    }
    boot_rmse = {
        model: np.empty((n_bands, n_bootstrap), dtype=np.float64)
        for model in preds
    }

    inv_n = 1.0 / float(n_years)
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        k_batch = stop - start
        idx_batch = idx[start:stop]

        counts = np.zeros((k_batch, n_years), dtype=np.int64)
        np.add.at(counts, (np.arange(k_batch)[:, None], idx_batch), 1)
        w = counts.astype(np.float64) * inv_n

        with np.errstate(over="ignore", invalid="ignore"):
            mo = w @ o0
            s_o2 = w @ o0_sq
            vo = s_o2 - mo * mo
            o_near_cancel = vo <= 1e-3 * s_o2
            o_near_const = np.sqrt(np.maximum(vo, 0.0)) <= 2.0 * o_tol_lin[None, :]

        for model, state in prepared.items():
            cell_valid = state["cell_valid"]
            r_base_valid = state["r_base_valid"]

            mse = w @ state["e2"]
            rmse = np.sqrt(np.maximum(mse, 0.0))
            if not np.all(cell_valid):
                rmse[:, ~cell_valid] = np.nan

            with np.errstate(over="ignore", invalid="ignore"):
                mp = w @ state["p0"]
                s_p2 = w @ state["p0_sq"]
                vp = s_p2 - mp * mp
                cov = (w @ state["p0_o0"]) - mp * mo
                p_near_cancel = vp <= 1e-3 * s_p2
                p_near_const = (
                    np.sqrt(np.maximum(vp, 0.0))
                    <= 2.0 * state["p_tol_lin"][None, :]
                )

            # Recompute exact resampled Pearson r whenever a cell failed full-sample
            # const check without being subset-invariant, or whenever cancellation
            # or the constant-series tolerance could trigger on a draw subset.
            needs_exact = r_base_valid[None, :] & (
                state["force_exact"][None, :]
                | (~np.isfinite(vp))
                | (~np.isfinite(vo))
                | (~np.isfinite(cov))
                | p_near_cancel
                | o_near_cancel
                | p_near_const
                | o_near_const
            )
            fast_valid = r_base_valid[None, :] & (~needs_exact)
            r_mat = np.full((k_batch, n_cells), np.nan, dtype=np.float64)
            if np.any(fast_valid):
                denom = np.sqrt(vp[fast_valid]) * np.sqrt(vo[fast_valid])
                cov_sel = cov[fast_valid]
                ok = np.isfinite(denom) & np.isfinite(cov_sel) & (denom > 0.0)
                safe_cov = np.where(ok, cov_sel, 0.0)
                safe_denom = np.where(ok, denom, 1.0)
                r_mat[fast_valid] = np.where(
                    ok,
                    np.clip(safe_cov / safe_denom, -1.0, 1.0),
                    np.nan,
                )
            if np.any(needs_exact):
                exact_b, exact_c = np.nonzero(needs_exact)
                p_safe_arr = state["p_safe"]
                for b_i, c_i in zip(exact_b.tolist(), exact_c.tolist()):
                    draw_idx = idx_batch[b_i]
                    r_mat[b_i, c_i] = _pearson_r_1d(
                        p_safe_arr[draw_idx, c_i],
                        o_safe[draw_idx, c_i],
                    )

            for b_idx, cols in enumerate(band_cols):
                boot_r[model][b_idx, start:stop] = np.mean(r_mat[:, cols], axis=1)
                boot_rmse[model][b_idx, start:stop] = np.mean(
                    rmse[:, cols], axis=1
                )

    return boot_r, boot_rmse


def comparison_pairs(static_required: bool) -> tuple[tuple[str, str], ...]:
    """Return ordered comparison pairs (model, reference) with no duplicates."""
    pairs: list[tuple[str, str]] = [
        ("A", "Ham"),
        ("A", "Hu"),
        ("A", "C"),
        ("B", "Ham"),
        ("B", "Hu"),
        ("B", "C"),
        ("B", "A"),
        ("C", "Ham"),
        ("C", "Hu"),
        ("Hu", "Ham"),
    ]
    if static_required:
        pairs.extend(
            [
                ("B", "S"),
                ("S", "Ham"),
                ("S", "Hu"),
                ("S", "C"),
            ]
        )
    return tuple(pairs)


def _percentiles_strict(values: np.ndarray, q: Sequence[float]) -> tuple[float, ...]:
    if not np.all(np.isfinite(values)):
        return tuple(float("nan") for _ in q)
    pct = np.percentile(values, q)
    return tuple(float(x) for x in pct)


def compute_comparisons(
    primary: str,
    static_required: bool,
    band_scores: dict[str, dict[str, dict[str, float]]],
    boot_r: dict[str, np.ndarray],
    boot_rmse: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Build paired band comparisons with marginal 95% and primary Bonferroni CIs."""
    rows: list[dict[str, Any]] = []
    for model, reference in comparison_pairs(static_required):
        for b_idx, band_name in enumerate(BAND_NAMES):
            delta_r = band_scores[model][band_name]["r"] - band_scores[reference][band_name]["r"]
            delta_rmse = (
                band_scores[model][band_name]["rmse"]
                - band_scores[reference][band_name]["rmse"]
            )
            dr_boot = boot_r[model][b_idx] - boot_r[reference][b_idx]
            drmse_boot = boot_rmse[model][b_idx] - boot_rmse[reference][b_idx]

            r_lo, r_hi = _percentiles_strict(dr_boot, (2.5, 97.5))
            rmse_lo, rmse_hi = _percentiles_strict(drmse_boot, (2.5, 97.5))

            is_primary = bool(
                model == primary
                and reference in REFERENCE_MODELS
                and band_name == "2-23"
            )
            if is_primary:
                r_bonf_lo, r_bonf_hi = _percentiles_strict(dr_boot, (0.625, 99.375))
                rmse_bonf_lo, rmse_bonf_hi = _percentiles_strict(
                    drmse_boot, (0.625, 99.375)
                )
            else:
                r_bonf_lo = None
                r_bonf_hi = None
                rmse_bonf_lo = None
                rmse_bonf_hi = None

            rows.append(
                {
                    "model": model,
                    "reference": reference,
                    "band": band_name,
                    "delta_r": float(delta_r),
                    "delta_rmse": float(delta_rmse),
                    "r_lo": r_lo,
                    "r_hi": r_hi,
                    "rmse_lo": rmse_lo,
                    "rmse_hi": rmse_hi,
                    "is_primary_test": is_primary,
                    "r_bonf_lo": r_bonf_lo,
                    "r_bonf_hi": r_bonf_hi,
                    "rmse_bonf_lo": rmse_bonf_lo,
                    "rmse_bonf_hi": rmse_bonf_hi,
                }
            )
    return rows


def _strict_win_mask(
    r_m: np.ndarray,
    rmse_m: np.ndarray,
    r_ref: np.ndarray,
    rmse_ref: np.ndarray,
) -> np.ndarray:
    finite = (
        np.isfinite(r_m)
        & np.isfinite(rmse_m)
        & np.isfinite(r_ref)
        & np.isfinite(rmse_ref)
    )
    return finite & (r_m > r_ref) & (rmse_m < rmse_ref)


def _strict_win_scalar(
    r_m: float,
    rmse_m: float,
    r_ref: float,
    rmse_ref: float,
) -> bool:
    return bool(
        math.isfinite(r_m)
        and math.isfinite(rmse_m)
        and math.isfinite(r_ref)
        and math.isfinite(rmse_ref)
        and (r_m > r_ref)
        and (rmse_m < rmse_ref)
    )


def evaluate_coverage(
    cell_scores: dict[str, dict[str, np.ndarray]],
    lead_scores: dict[str, dict[str, np.ndarray]],
    season_scores: dict[str, dict[str, np.ndarray]],
    band_scores: dict[str, dict[str, dict[str, float]]],
) -> list[dict[str, Any]]:
    """Evaluate strict coverage criteria for A, B, C against Ham and Hu."""
    rows: list[dict[str, Any]] = []
    for model in CANDIDATE_MODELS:
        for reference in REFERENCE_MODELS:
            cm = cell_scores[model]
            cr = cell_scores[reference]
            lm = lead_scores[model]
            lr = lead_scores[reference]
            sm = season_scores[model]
            sr = season_scores[reference]

            cell_wins = int(
                np.sum(_strict_win_mask(cm["r"], cm["rmse"], cr["r"], cr["rmse"]))
            )
            lead_wins = int(
                np.sum(_strict_win_mask(lm["r"], lm["rmse"], lr["r"], lr["rmse"]))
            )
            season_wins = int(
                np.sum(_strict_win_mask(sm["r"], sm["rmse"], sr["r"], sr["rmse"]))
            )
            global_win = _strict_win_scalar(
                band_scores[model]["2-23"]["r"],
                band_scores[model]["2-23"]["rmse"],
                band_scores[reference]["2-23"]["r"],
                band_scores[reference]["2-23"]["rmse"],
            )
            all_cells_finite = bool(
                np.all(np.isfinite(cm["r"]))
                and np.all(np.isfinite(cm["rmse"]))
                and np.all(np.isfinite(cr["r"]))
                and np.all(np.isfinite(cr["rmse"]))
            )
            coverage_met = bool(
                all_cells_finite
                and global_win
                and (lead_wins >= MIN_LEAD_WINS)
                and (season_wins >= MIN_SEASON_WINS)
                and (cell_wins >= MIN_CELL_WINS)
            )
            rows.append(
                {
                    "model": model,
                    "reference": reference,
                    "lead_wins": lead_wins,
                    "season_wins": season_wins,
                    "cell_wins": cell_wins,
                    "global_win": global_win,
                    "all_cells_finite": all_cells_finite,
                    "coverage_met": coverage_met,
                }
            )
    return rows


def build_gate(
    primary: str,
    static_required: bool,
    all_models: Sequence[str],
    obs: np.ndarray,
    cell_scores: dict[str, dict[str, np.ndarray]],
    coverage_rows: Sequence[dict[str, Any]],
    comparison_rows: Sequence[dict[str, Any]],
    *,
    n_bootstrap: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Construct desensitized finite gate.json payload (advance_authorized always False)."""
    cov_map = {(row["model"], row["reference"]): row for row in coverage_rows}
    comp_map = {
        (row["model"], row["reference"], row["band"]): row
        for row in comparison_rows
    }

    first_model = all_models[0]
    obs_sd_grid = cell_scores[first_model]["obs_sd"]
    obs_finite_grid = cell_scores[first_model]["obs_finite"]
    obs_const_grid = cell_scores[first_model]["obs_constant"]
    truth_finite = bool(np.all(np.isfinite(obs)))
    truth_all_cells_valid = bool(
        truth_finite
        and np.all(np.isfinite(obs_sd_grid))
        and np.all(obs_sd_grid > 0.0)
        and not np.any(obs_const_grid)
    )

    def _primary_summary(ref: str) -> dict[str, Any]:
        crow = cov_map[(primary, ref)]
        prow = comp_map[(primary, ref, "2-23")]
        return {
            "reference": ref,
            "lead_wins": int(crow["lead_wins"]),
            "season_wins": int(crow["season_wins"]),
            "cell_wins": int(crow["cell_wins"]),
            "global_win": bool(crow["global_win"]),
            "all_cells_finite": bool(crow["all_cells_finite"]),
            "coverage_met": bool(crow["coverage_met"]),
            "delta_r": _finite_or_none(prow["delta_r"]),
            "delta_rmse": _finite_or_none(prow["delta_rmse"]),
            "r_ci_95": [
                _finite_or_none(prow["r_lo"]),
                _finite_or_none(prow["r_hi"]),
            ],
            "rmse_ci_95": [
                _finite_or_none(prow["rmse_lo"]),
                _finite_or_none(prow["rmse_hi"]),
            ],
            "r_bonf_ci": [
                _finite_or_none(prow["r_bonf_lo"]),
                _finite_or_none(prow["r_bonf_hi"]),
            ],
            "rmse_bonf_ci": [
                _finite_or_none(prow["rmse_bonf_lo"]),
                _finite_or_none(prow["rmse_bonf_hi"]),
            ],
        }

    primary_vs_ham = _primary_summary("Ham")
    primary_vs_hu = _primary_summary("Hu")
    gate_coverage_met = bool(
        truth_all_cells_valid
        and primary_vs_ham["coverage_met"]
        and primary_vs_hu["coverage_met"]
    )

    model_integrity: dict[str, dict[str, int]] = {}
    for model in all_models:
        cm = cell_scores[model]
        model_integrity[model] = {
            "nonfinite_cells": int(np.sum(~cm["pred_finite"])),
            "constant_cells": int(np.sum(cm["pred_constant"])),
            "invalid_r_cells": int(np.sum(~np.isfinite(cm["r"]))),
            "invalid_rmse_cells": int(np.sum(~np.isfinite(cm["rmse"]))),
        }

    return {
        "primary": primary,
        "coverage_met": gate_coverage_met,
        "advance_authorized": False,
        "static_required": bool(static_required),
        "models_scored": list(all_models),
        "n_years": N_YEARS,
        "n_seasons": N_SEASONS,
        "n_leads": N_LEADS,
        "n_cells": N_CELLS,
        "thresholds": {
            "min_lead_wins": MIN_LEAD_WINS,
            "min_season_wins": MIN_SEASON_WINS,
            "min_cell_wins": MIN_CELL_WINS,
        },
        "primary_vs_ham": primary_vs_ham,
        "primary_vs_hu": primary_vs_hu,
        "bootstrap": {
            "n_draws": int(n_bootstrap),
            "batch_size": int(batch_size),
            "block_length": BLOCK_LENGTH,
            "seed": int(seed),
        },
        "integrity": {
            "dev_truth_verified": True,
            "truth_finite": truth_finite,
            "truth_all_cells_valid": truth_all_cells_valid,
            "truth_nonfinite_cells": int(np.sum(~obs_finite_grid)),
            "truth_constant_cells": int(np.sum(obs_const_grid)),
            "models": model_integrity,
        },
    }


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def score_run(
    root: Path,
    out: Path,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    batch_size: int = DEFAULT_BOOTSTRAP_BATCH_SIZE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run complete statistical scoring pipeline and write all 9 output artifacts."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    root_path = Path(root)
    out_path = Path(out)
    if not overwrite:
        _ensure_outputs_absent(out_path)

    primary, static_required = load_selection(root_path)
    seeded_names = seeded_model_names(static_required)
    all_names = all_model_names(static_required)

    truth, ensemble_preds, seeded_preds = load_predictions(
        root_path, static_required
    )
    _, _, warm_thr, cold_thr = load_dev_thresholds(root_path, seeded_names)

    cell_scores: dict[str, dict[str, np.ndarray]] = {}
    band_scores: dict[str, dict[str, dict[str, float]]] = {}
    lead_scores: dict[str, dict[str, np.ndarray]] = {}
    season_scores: dict[str, dict[str, np.ndarray]] = {}

    for model in all_names:
        cm = score_cells(ensemble_preds[model], truth)
        cell_scores[model] = cm
        band_scores[model] = aggregate_bands(cm)
        lead_scores[model] = aggregate_leads(cm)
        season_scores[model] = aggregate_seasons(cm)

    # Prepare CSV tables in memory before writing to disk.
    cells_rows: list[list[str]] = []
    for model in all_names:
        cm = cell_scores[model]
        for lead_idx in range(N_LEADS):
            lead_label = str(lead_idx + 2)
            for s_idx in range(N_SEASONS):
                cells_rows.append(
                    [
                        model,
                        lead_label,
                        str(s_idx + 1),
                        _format_float(cm["r"][s_idx, lead_idx]),
                        _format_float(cm["rmse"][s_idx, lead_idx]),
                        _format_float(cm["bias"][s_idx, lead_idx]),
                        _format_float(cm["sd_ratio"][s_idx, lead_idx]),
                        _format_float(cm["obs_sd"][s_idx, lead_idx]),
                        _format_float(cm["nrmse"][s_idx, lead_idx]),
                    ]
                )

    bands_rows: list[list[str]] = []
    for model in all_names:
        for band_name in BAND_NAMES:
            bm = band_scores[model][band_name]
            bands_rows.append(
                [
                    model,
                    band_name,
                    _format_float(bm["r"]),
                    _format_float(bm["rmse"]),
                    _format_float(bm["bias"]),
                    _format_float(bm["sd_ratio"]),
                    _format_float(bm["nrmse"]),
                ]
            )

    leads_rows: list[list[str]] = []
    for model in all_names:
        lm = lead_scores[model]
        for lead_idx in range(N_LEADS):
            leads_rows.append(
                [
                    model,
                    str(lead_idx + 2),
                    _format_float(lm["r"][lead_idx]),
                    _format_float(lm["rmse"][lead_idx]),
                    _format_float(lm["bias"][lead_idx]),
                    _format_float(lm["sd_ratio"][lead_idx]),
                    _format_float(lm["nrmse"][lead_idx]),
                ]
            )

    seasons_rows: list[list[str]] = []
    for model in all_names:
        sm = season_scores[model]
        for s_idx in range(N_SEASONS):
            seasons_rows.append(
                [
                    model,
                    str(s_idx + 1),
                    _format_float(sm["r"][s_idx]),
                    _format_float(sm["rmse"][s_idx]),
                    _format_float(sm["bias"][s_idx]),
                    _format_float(sm["sd_ratio"][s_idx]),
                    _format_float(sm["nrmse"][s_idx]),
                    _format_float(sm["obs_sd"][s_idx]),
                ]
            )

    seeds_rows: list[list[str]] = []
    for model in seeded_names:
        cube_5 = seeded_preds[model]
        for seed_idx, seed_id in enumerate(SEEDS):
            seed_cells = score_cells(cube_5[seed_idx], truth)
            seed_bands = aggregate_bands(seed_cells)
            for band_name in BAND_NAMES:
                sb = seed_bands[band_name]
                seeds_rows.append(
                    [
                        model,
                        str(seed_id),
                        band_name,
                        _format_float(sb["r"]),
                        _format_float(sb["rmse"]),
                        _format_float(sb["bias"]),
                        _format_float(sb["sd_ratio"]),
                        _format_float(sb["nrmse"]),
                    ]
                )

    events_rows: list[list[str]] = []
    for model in all_names:
        ev_list = score_events(ensemble_preds[model], truth, warm_thr, cold_thr)
        for erow in ev_list:
            events_rows.append(
                [
                    model,
                    str(erow["band"]),
                    str(erow["regime"]),
                    str(erow["count"]),
                    str(erow["n_samples"]),
                    str(bool(erow["missing_events"])),
                    str(erow["n_missing_seasons"]),
                    str(bool(erow["constant_forecast"])),
                    str(bool(erow["constant_obs"])),
                    _format_float(erow["mean_forecast"]),
                    _format_float(erow["mean_obs"]),
                    _format_float(erow["obs_amplitude"]),
                    _format_float(erow["pred_amplitude"]),
                    _format_float(erow["bias"]),
                    _format_float(erow["mae"]),
                    _format_float(erow["rmse"]),
                    _format_float(erow["r"]),
                    _format_float(erow["cell_r"]),
                    _format_float(erow["cell_rmse"]),
                ]
            )

    boot_r, boot_rmse = bootstrap_band_metrics(
        ensemble_preds,
        truth,
        n_bootstrap=n_bootstrap,
        batch_size=batch_size,
        seed=seed,
    )
    comp_dicts = compute_comparisons(
        primary,
        static_required,
        band_scores,
        boot_r,
        boot_rmse,
    )
    comparisons_rows: list[list[str]] = []
    for crow in comp_dicts:
        comparisons_rows.append(
            [
                str(crow["model"]),
                str(crow["reference"]),
                str(crow["band"]),
                _format_float(crow["delta_r"]),
                _format_float(crow["delta_rmse"]),
                _format_float(crow["r_lo"]),
                _format_float(crow["r_hi"]),
                _format_float(crow["rmse_lo"]),
                _format_float(crow["rmse_hi"]),
                str(bool(crow["is_primary_test"])),
                "" if crow["r_bonf_lo"] is None else _format_float(crow["r_bonf_lo"]),
                "" if crow["r_bonf_hi"] is None else _format_float(crow["r_bonf_hi"]),
                "" if crow["rmse_bonf_lo"] is None else _format_float(crow["rmse_bonf_lo"]),
                "" if crow["rmse_bonf_hi"] is None else _format_float(crow["rmse_bonf_hi"]),
            ]
        )

    cov_dicts = evaluate_coverage(cell_scores, lead_scores, season_scores, band_scores)
    coverage_rows: list[list[str]] = [
        [
            str(row["model"]),
            str(row["reference"]),
            str(row["lead_wins"]),
            str(row["season_wins"]),
            str(row["cell_wins"]),
            str(bool(row["global_win"])),
            str(bool(row["coverage_met"])),
        ]
        for row in cov_dicts
    ]

    gate = build_gate(
        primary,
        static_required,
        all_names,
        truth,
        cell_scores,
        cov_dicts,
        comp_dicts,
        n_bootstrap=n_bootstrap,
        batch_size=batch_size,
        seed=seed,
    )
    gate_json = json.dumps(gate, indent=2, allow_nan=False) + "\n"

    out_path.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out_path / "cells.csv",
        ("model", "lead", "season", "r", "rmse", "bias", "sd_ratio", "obs_sd", "nrmse"),
        cells_rows,
    )
    _write_csv(
        out_path / "bands.csv",
        ("model", "band", "r", "rmse", "bias", "sd_ratio", "nrmse"),
        bands_rows,
    )
    _write_csv(
        out_path / "leads.csv",
        ("model", "lead", "r", "rmse", "bias", "sd_ratio", "nrmse"),
        leads_rows,
    )
    _write_csv(
        out_path / "seasons.csv",
        ("model", "season", "r", "rmse", "bias", "sd_ratio", "nrmse", "obs_sd"),
        seasons_rows,
    )
    _write_csv(
        out_path / "seeds.csv",
        ("model", "seed", "band", "r", "rmse", "bias", "sd_ratio", "nrmse"),
        seeds_rows,
    )
    _write_csv(
        out_path / "events.csv",
        (
            "model",
            "band",
            "regime",
            "count",
            "n_samples",
            "missing_events",
            "n_missing_seasons",
            "constant_forecast",
            "constant_obs",
            "mean_forecast",
            "mean_obs",
            "obs_amplitude",
            "pred_amplitude",
            "bias",
            "mae",
            "rmse",
            "r",
            "cell_r",
            "cell_rmse",
        ),
        events_rows,
    )
    _write_csv(
        out_path / "comparisons.csv",
        (
            "model",
            "reference",
            "band",
            "delta_r",
            "delta_rmse",
            "r_lo",
            "r_hi",
            "rmse_lo",
            "rmse_hi",
            "is_primary_test",
            "r_bonf_lo",
            "r_bonf_hi",
            "rmse_bonf_lo",
            "rmse_bonf_hi",
        ),
        comparisons_rows,
    )
    _write_csv(
        out_path / "coverage.csv",
        (
            "model",
            "reference",
            "lead_wins",
            "season_wins",
            "cell_wins",
            "global_win",
            "coverage_met",
        ),
        coverage_rows,
    )
    (out_path / "gate.json").write_text(gate_json, encoding="utf-8")

    return gate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean.score",
        description="Statistical scoring, block bootstrap, events, and gate evaluation.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Run root directory containing selection.json, dev/, and eval/predictions.npz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for desensitized score CSVs and gate.json.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_DRAWS,
        help="Number of synchronous circular 3-year block bootstrap draws.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BOOTSTRAP_BATCH_SIZE,
        help="Bootstrap batch size for multiplicity matrix multiplication.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="NumPy default_rng seed for bootstrap draws.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for ocean.score."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    verify_frozen_inputs(args.root)
    score_run(
        args.root,
        args.out,
        n_bootstrap=args.n_bootstrap,
        batch_size=args.batch_size,
        seed=args.seed,
        overwrite=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
