"""Phase 1.2 round 2 mechanism hook and input interventions for frozen models B and C.

Usage:
    python -B -m ocean_memory.intervene --previous OLD --data data --out DIR --threads 4

Read-only over OLD and data; writes strictly three outputs into a fresh directory DIR:
  - probes.npz        (exactly 11 float32 [5, 34, 12, 22] arrays)
  - interventions.csv (ensemble-first equal-cell band metrics plus previous physical references)
  - consistency.json  (path-free integrity, baseline, hook-restoration, and conservation summary)

Scientific scope disclaimers:
  - B_nowrite and B_static are frozen-weight forward-hook interventions on model B, NOT
    retrained S models. They do not establish causal contributions and only probe B sensitivity
    to ocean-state-dependent routing and global versus spatial write-back terms.
  - B_smooth, C_smooth, B_reverse, C_reverse, B_repeat, and C_repeat construct
    out-of-distribution (OOD) inputs that break natural fine spatial structure or short-term
    temporal evolution. Output shifts measure perturbed-input sensitivity rather than causal
    climate effects.
  - GODAS 1984-2017 is a previously examined historical hindcast interval. This script performs
    no training, no model selection, and no 2018-onward holdout evaluation.
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit(
        "Run as module: python -B -m ocean_memory.intervene --previous OLD --data data --out DIR --threads 4"
    )

import argparse
from contextlib import contextmanager
import csv
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import re
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

SCHEMA_VERSION: int = 1

TARGET_MODELS: Tuple[str, ...] = ("B", "C")
DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
GODAS_FIRST: int = 2
GODAS_STOP: int = 36
GODAS_YEAR_START: int = 1984
GODAS_YEAR_END: int = 2017
GODAS_YEARS: int = 34
GODAS_MONTHS_TOTAL: int = 12 * GODAS_STOP + 24
GODAS_EXPECTED_ISSUES: int = 429
INPUT_MONTHS: int = 3
N_SEASONS: int = 12
N_LEADS: int = 22
LEAD_START: int = 2
LEAD_END: int = 23
GRID_LAT: int = 24
GRID_LON: int = 72
N_CHANNELS: int = 2

TILT_SPLIT_LON: float = 200.0
H_BOX_BOUNDS: Tuple[float, float, float, float] = (-5.0, 5.0, 120.0, 280.0)

BASE_MAX_ABS_TOL: float = 1e-4
TRUTH_MAX_ABS_TOL: float = 1e-5
HOOK_RECHECK_TOL: float = 1e-6
SMOOTH_REL_TOL: float = 1e-5
PROXY_MAX_ABS_TOL: float = 1e-5

PROBES_KEYS: Tuple[str, ...] = (
    "B_base",
    "C_base",
    "B_flatwrite",
    "B_nowrite",
    "B_static",
    "B_smooth",
    "C_smooth",
    "B_reverse",
    "C_reverse",
    "B_repeat",
    "C_repeat",
)

HOOK_INTERVENTIONS: Tuple[str, ...] = ("B_flatwrite", "B_nowrite", "B_static")
INPUT_INTERVENTIONS: Tuple[str, ...] = ("smooth", "reverse", "repeat")

PHYSICAL_REQUIRED_KEYS: Tuple[str, ...] = (
    "truth",
    "base",
    "S0",
    "H",
    "heat_plus",
    "heat_minus",
    "tilt_plus",
    "tilt_minus",
    "indian",
    "atlantic",
)
PHYSICAL_PROXY_KEYS: Tuple[str, ...] = ("S0", "H")
PHYSICAL_PROBE_KEYS: Tuple[str, ...] = (
    "heat_plus",
    "heat_minus",
    "tilt_plus",
    "tilt_minus",
    "indian",
    "atlantic",
)

BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("8-12", 8, 12),
    ("8-19", 8, 19),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
    ("13-23", 13, 23),
    ("2-23", 2, 23),
)

OUTPUT_FILES: Tuple[str, ...] = ("probes.npz", "interventions.csv", "consistency.json")

CSV_COLUMNS: Tuple[str, ...] = (
    "name",
    "model",
    "source",
    "category",
    "baseline",
    "band",
    "lead_start",
    "lead_end",
    "n_cells",
    "r",
    "delta_r",
    "rmse",
    "delta_rmse",
    "pred_diff_rms",
    "sd_ratio",
    "delta_sd_ratio",
)

SCIENTIFIC_DISCLAIMERS: Dict[str, str] = {
    "b_nowrite_and_b_static": (
        "B_nowrite and B_static are frozen-weight hook interventions on model B, NOT "
        "retrained S models. They do not establish causal contributions and only probe "
        "B sensitivity to ocean-state-dependent routing and global versus spatial "
        "write-back terms."
    ),
    "ood_input_interventions": (
        "B_smooth, C_smooth, B_reverse, C_reverse, B_repeat, and C_repeat construct "
        "out-of-distribution (OOD) inputs that break natural spatial fine structure or "
        "short-term temporal evolution. Output shifts reflect sensitivity on perturbed "
        "inputs rather than physical causal climate effects."
    ),
    "physical_proxies_note": (
        "S0 and H loaded from previous physical archives are final-input-month "
        "hydrographic anomaly proxies rather than neural forecasts, retained strictly "
        "as descriptive fair-comparison references alongside previous physical baselines "
        "and probes."
    ),
    "hindcast_limitation": (
        "GODAS 1984-2017 is a previously examined historical hindcast interval; this "
        "run performs no retraining, no model selection, and no 2018-onward holdout test."
    ),
}

MODEL_B_ROUTING_DEPENDENCIES: List[str] = [
    "local_features_with_conv_biases",
    "static_coords_lat_sinlon_coslon",
    "static_log_cos_lat",
    "static_wet_any_mask",
]

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DRIVE_RE = re.compile(r"[A-Za-z]:")
_EXT_RE = re.compile(r"\.(?:npz|npy|pt|pth|json|csv|tsv|nc|py|txt|log)\b", re.IGNORECASE)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _validate_hex64(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid 64-hex SHA-256 digest for {label}")
    return value.lower()


def _sha256_file(path: Path, label: str, *, root: Optional[Path] = None) -> str:
    _check_safe_leaf_file(path, label, root=root)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def _check_safe_leaf_file(path: Path, label: str, *, root: Optional[Path] = None) -> None:
    if root is not None:
        try:
            rel = path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path escapes expected root for required file: {label}") from exc
        cur = root
        for part in rel.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Symlink rejected in parent directory of required file: {label}")
    if path.is_symlink():
        raise ValueError(f"Symlink rejected for required file: {label}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {label}")
    if path.stat().st_size <= 0:
        raise ValueError(f"Required file is empty: {label}")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _no_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key rejected: {key!r}")
        obj[key] = val
    return obj


def _read_json_strict(path: Path, label: str, *, root: Optional[Path] = None) -> Dict[str, Any]:
    _check_safe_leaf_file(path, label, root=root)
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_duplicate_keys_hook,
        )
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid finite JSON object in {label}: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object in {label}")
    return data


def _normalize_rel_path(raw: str, label: str) -> str:
    if not isinstance(raw, str) or not raw or "\\" in raw:
        raise ValueError(f"Invalid relative path for {label}")
    norm = raw.strip()
    while norm.startswith("./"):
        norm = norm[2:]
    parts = norm.split("/")
    if any(part in ("", ".", "..") or ":" in part for part in parts):
        raise ValueError(f"Unsafe relative path for {label}")
    return norm


def _check_output_conflict(out_dir: Path, other_dir: Path, label: str) -> None:
    out_res = out_dir.resolve()
    other_res = other_dir.resolve()
    if out_res == other_res:
        raise ValueError(f"Output directory conflicts with {label} directory")
    if other_res in out_res.parents:
        raise ValueError(f"Output directory must not be inside {label} directory")
    if out_res in other_res.parents:
        raise ValueError(f"Output directory must not contain {label} directory")


def _validate_dirs(previous: Path, data_dir: Path, out_dir: Path) -> Tuple[Path, Path, Path]:
    prev_p = Path(previous)
    data_p = Path(data_dir)
    out_p = Path(out_dir)

    if not prev_p.is_dir():
        raise FileNotFoundError("Previous run directory does not exist")
    if not data_p.is_dir():
        raise FileNotFoundError("Data directory does not exist")

    if out_p.exists() or out_p.is_symlink():
        raise FileExistsError("Output directory already exists; refusing to overwrite")

    _check_output_conflict(out_p, prev_p, "previous")
    _check_output_conflict(out_p, data_p, "data")

    for fname in OUTPUT_FILES:
        target = out_p / fname
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Output file already exists: {fname}")

    return prev_p, data_p, out_p


def _assert_no_paths_in_json(obj: Any, where: str = "root") -> None:
    """Recursively verify that a JSON payload contains no paths, file names, or non-finite floats."""
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in consistency JSON at {where}")
        return
    if isinstance(obj, str):
        if "/" in obj or "\\" in obj:
            raise ValueError(f"Path separator forbidden in consistency JSON at {where}")
        if _DRIVE_RE.search(obj) is not None:
            raise ValueError(f"Drive or scheme pattern forbidden in consistency JSON at {where}")
        if _EXT_RE.search(obj) is not None:
            raise ValueError(f"Filename extension forbidden in consistency JSON at {where}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_paths_in_json(item, f"{where}[{idx}]")
        return
    if isinstance(obj, dict):
        for key, val in obj.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string key in consistency JSON at {where}")
            _assert_no_paths_in_json(key, f"{where}.<key>")
            _assert_no_paths_in_json(val, f"{where}.{key}")
        return
    raise ValueError(f"Unsupported JSON value type at {where}: {type(obj).__name__}")


def _format_float(value: float) -> str:
    val = float(value)
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0.0 else "-inf"
    if val == 0.0:
        val = 0.0
    return repr(val)


def _clean_float(value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError("Expected finite float value")
    return 0.0 if val == 0.0 else val


def verify_audit_json(prev_root: Path) -> Dict[str, Any]:
    """Validate OLD/metadata/audit.json replay status and linked artifact SHA-256 digests."""
    audit_path = prev_root / "metadata" / "audit.json"
    audit = _read_json_strict(audit_path, "metadata_audit", root=prev_root)

    schema_ver = audit.get("schema_version")
    if not _is_strict_int(schema_ver) or schema_ver != SCHEMA_VERSION:
        raise ValueError(f"Unsupported audit schema_version: {schema_ver!r}")

    reviews = audit.get("reviews")
    if not isinstance(reviews, dict):
        raise ValueError("audit reviews block missing or invalid")
    for flag in ("selection_passed", "final_passed", "scores_pass", "physics_pass"):
        if reviews.get(flag) is not True:
            raise ValueError(f"audit reviews.{flag} did not pass")

    models = audit.get("models")
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        raise ValueError("audit models list invalid")
    if not set(TARGET_MODELS).issubset(set(models)):
        raise ValueError("audit models list must contain B and C")

    seeds = audit.get("seeds")
    if (
        not isinstance(seeds, list)
        or not all(_is_strict_int(s) for s in seeds)
        or [int(s) for s in seeds] != list(DEFAULT_SEEDS)
    ):
        raise ValueError("audit seeds must match [42, 43, 44, 45, 46]")

    max_errors = audit.get("max_errors")
    if not isinstance(max_errors, dict):
        raise ValueError("audit max_errors block missing or invalid")

    replay_err = max_errors.get("replay_max_abs_err")
    if not _is_finite_number(replay_err) or float(replay_err) < 0.0:
        raise ValueError("audit replay_max_abs_err missing or invalid")
    if float(replay_err) > BASE_MAX_ABS_TOL:
        raise ValueError(f"audit replay_max_abs_err exceeds {BASE_MAX_ABS_TOL}")

    phys_base_err = max_errors.get("physical_max_base_error")
    if not _is_finite_number(phys_base_err) or float(phys_base_err) < 0.0:
        raise ValueError("audit physical_max_base_error missing or invalid")
    if float(phys_base_err) > BASE_MAX_ABS_TOL:
        raise ValueError(f"audit physical_max_base_error exceeds {BASE_MAX_ABS_TOL}")

    truth_err = max_errors.get("godas_truth_max_abs_err")
    if not _is_finite_number(truth_err) or float(truth_err) < 0.0:
        raise ValueError("audit godas_truth_max_abs_err missing or invalid")
    if float(truth_err) > TRUTH_MAX_ABS_TOL:
        raise ValueError(f"audit godas_truth_max_abs_err exceeds {TRUTH_MAX_ABS_TOL}")

    if max_errors.get("scores_nonfinite_error") is not False:
        raise ValueError("audit reports non-finite error in scores")
    if max_errors.get("physics_nonfinite_error") is not False:
        raise ValueError("audit reports non-finite error in physics")

    replay = audit.get("replay")
    if not isinstance(replay, dict):
        raise ValueError("audit replay block missing or invalid")
    replay_tol = replay.get("tolerance")
    if not _is_finite_number(replay_tol) or float(replay_tol) < 0.0:
        raise ValueError("audit replay.tolerance missing or invalid")
    if float(replay_err) > float(replay_tol):
        raise ValueError("audit replay_max_abs_err exceeds audit replay.tolerance")

    replayed_states = replay.get("model_seed_states_replayed")
    min_states = len(TARGET_MODELS) * len(DEFAULT_SEEDS)
    if not _is_strict_int(replayed_states) or replayed_states < min_states:
        raise ValueError("audit replay.model_seed_states_replayed insufficient")
    if "refit_states_verified" in replay:
        refit_verified = replay.get("refit_states_verified")
        if not _is_strict_int(refit_verified) or refit_verified < min_states:
            raise ValueError("audit replay.refit_states_verified insufficient")

    unique_windows = replay.get("unique_windows")
    if not _is_strict_int(unique_windows) or unique_windows != GODAS_EXPECTED_ISSUES:
        raise ValueError(
            f"audit replay.unique_windows mismatch: expected {GODAS_EXPECTED_ISSUES}"
        )

    checks_counts = audit.get("checks_counts")
    if checks_counts is not None:
        if not isinstance(checks_counts, dict):
            raise ValueError("audit checks_counts invalid")
        for prefix in ("scores", "physics"):
            failed = checks_counts.get(f"{prefix}_failed")
            passed = checks_counts.get(f"{prefix}_passed")
            total = checks_counts.get(f"{prefix}_total")
            if failed is not None and (not _is_strict_int(failed) or failed != 0):
                raise ValueError(f"audit checks_counts.{prefix}_failed must be 0")
            if passed is not None and total is not None:
                if (
                    not _is_strict_int(passed)
                    or not _is_strict_int(total)
                    or total < 1
                    or passed != total
                ):
                    raise ValueError(f"audit checks_counts.{prefix} passed/total mismatch")

    time_ranges = audit.get("time_ranges")
    if time_ranges is not None:
        if not isinstance(time_ranges, dict):
            raise ValueError("audit time_ranges invalid")
        if "godas_eval_rows" in time_ranges:
            eval_rows = time_ranges["godas_eval_rows"]
            if (
                not isinstance(eval_rows, list)
                or not all(_is_strict_int(v) for v in eval_rows)
                or [int(v) for v in eval_rows] != [GODAS_FIRST, GODAS_STOP]
            ):
                raise ValueError("audit time_ranges.godas_eval_rows mismatch")
        if (
            "godas_eval_target_years" in time_ranges
            and time_ranges["godas_eval_target_years"] != f"{GODAS_YEAR_START}-{GODAS_YEAR_END}"
        ):
            raise ValueError("audit time_ranges.godas_eval_target_years mismatch")

    digests = audit.get("artifact_digests")
    if not isinstance(digests, dict):
        raise ValueError("audit artifact_digests block missing or invalid")

    claimed_freeze_sha = _validate_hex64(
        digests.get("freeze_sha256"), "audit.artifact_digests.freeze_sha256"
    )
    actual_freeze_sha = _sha256_file(prev_root / "freeze.json", "freeze_manifest", root=prev_root)
    if actual_freeze_sha != claimed_freeze_sha:
        raise ValueError("freeze manifest SHA-256 mismatch against audit summary")

    claimed_pred_sha = _validate_hex64(
        digests.get("predictions_sha256"), "audit.artifact_digests.predictions_sha256"
    )
    actual_pred_sha = _sha256_file(
        prev_root / "eval" / "predictions.npz", "eval_predictions", root=prev_root
    )
    if actual_pred_sha != claimed_pred_sha:
        raise ValueError("eval predictions SHA-256 mismatch against audit summary")

    selection_matched = False
    selection_path = prev_root / "selection.json"
    if "selection_sha256" in digests and digests["selection_sha256"] is not None:
        claimed_sel_sha = _validate_hex64(
            digests.get("selection_sha256"), "audit.artifact_digests.selection_sha256"
        )
        if selection_path.exists() or selection_path.is_symlink():
            actual_sel_sha = _sha256_file(selection_path, "selection_manifest", root=prev_root)
            if actual_sel_sha != claimed_sel_sha:
                raise ValueError("selection manifest SHA-256 mismatch against audit summary")
            selection_matched = True

    return {
        "freeze_sha256": actual_freeze_sha,
        "predictions_sha256": actual_pred_sha,
        "summary": {
            "passed": True,
            "schema_version": int(schema_ver),
            "reviews_passed": True,
            "replay_max_abs_err": _clean_float(float(replay_err)),
            "replay_tolerance": _clean_float(float(replay_tol)),
            "physical_max_base_error": _clean_float(float(phys_base_err)),
            "godas_truth_max_abs_err": _clean_float(float(truth_err)),
            "model_seed_states_replayed": int(replayed_states),
            "unique_windows": int(unique_windows),
            "freeze_digest_matched": True,
            "predictions_digest_matched": True,
            "selection_digest_matched": selection_matched,
        },
    }


def verify_freeze_weights(prev_root: Path) -> Dict[str, Any]:
    """Recompute and verify SHA-256 digests for model B and C weights (seeds 42..46)."""
    freeze = _read_json_strict(prev_root / "freeze.json", "freeze_manifest", root=prev_root)

    version = freeze.get("version")
    if not _is_strict_int(version) or version != 1:
        raise ValueError(f"Unsupported freeze version: {version!r}")

    models = freeze.get("models")
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        raise ValueError("freeze models list invalid")
    if not set(TARGET_MODELS).issubset(set(models)):
        raise ValueError("freeze models must include B and C")

    seeds = freeze.get("seeds")
    if (
        not isinstance(seeds, list)
        or not all(_is_strict_int(s) for s in seeds)
        or [int(s) for s in seeds] != list(DEFAULT_SEEDS)
    ):
        raise ValueError("freeze seeds must match [42, 43, 44, 45, 46]")

    refit = freeze.get("refit")
    if not isinstance(refit, dict):
        raise ValueError("freeze refit block missing or invalid")

    weight_paths: Dict[str, Dict[int, Path]] = {}
    weight_shas: Dict[str, Dict[str, str]] = {}
    weights_checked = 0
    done_checked = 0

    for model in TARGET_MODELS:
        model_block = refit.get(model)
        if not isinstance(model_block, dict):
            raise ValueError(f"freeze refit missing model {model}")
        weight_paths[model] = {}
        weight_shas[model] = {}

        for seed in DEFAULT_SEEDS:
            seed_key = str(seed)
            rec = model_block.get(seed_key)
            if not isinstance(rec, dict):
                raise ValueError(f"freeze refit missing entry for {model} seed {seed}")

            expected_model_rel = f"refit/{model}/{seed}/model.pt"
            if "model_path" in rec:
                norm_m = _normalize_rel_path(rec["model_path"], f"freeze_{model}_{seed}_model")
                if norm_m != expected_model_rel:
                    raise ValueError(f"Unexpected model_path in freeze for {model} seed {seed}")

            claimed_sha = _validate_hex64(
                rec.get("model_sha256"), f"freeze.refit.{model}.{seed}.model_sha256"
            )
            model_path = prev_root / "refit" / model / seed_key / "model.pt"
            actual_sha = _sha256_file(model_path, f"weight_{model}_{seed}", root=prev_root)
            if actual_sha != claimed_sha:
                raise ValueError(f"Weight SHA-256 mismatch for model {model} seed {seed}")
            weights_checked += 1

            if "done_path" in rec:
                expected_done_rel = f"refit/{model}/{seed}/done.json"
                norm_d = _normalize_rel_path(rec["done_path"], f"freeze_{model}_{seed}_done")
                if norm_d != expected_done_rel:
                    raise ValueError(f"Unexpected done_path in freeze for {model} seed {seed}")

            if "done_sha256" in rec and rec["done_sha256"] is not None:
                claimed_done_sha = _validate_hex64(
                    rec["done_sha256"], f"freeze.refit.{model}.{seed}.done_sha256"
                )
                done_path = prev_root / "refit" / model / seed_key / "done.json"
                actual_done_sha = _sha256_file(done_path, f"done_{model}_{seed}", root=prev_root)
                if actual_done_sha != claimed_done_sha:
                    raise ValueError(f"Refit manifest SHA-256 mismatch for {model} seed {seed}")
                done_obj = _read_json_strict(done_path, f"done_{model}_{seed}", root=prev_root)
                if "model" in done_obj and done_obj["model"] != model:
                    raise ValueError(f"Refit manifest model mismatch for {model} seed {seed}")
                if "seed" in done_obj and (
                    not _is_strict_int(done_obj["seed"]) or done_obj["seed"] != seed
                ):
                    raise ValueError(f"Refit manifest seed mismatch for {model} seed {seed}")
                if "sha256" in done_obj:
                    done_model_sha = _validate_hex64(
                        done_obj["sha256"], f"done.{model}.{seed}.sha256"
                    )
                    if done_model_sha != actual_sha:
                        raise ValueError(
                            f"Refit manifest weight digest mismatch for {model} seed {seed}"
                        )
                done_checked += 1

            weight_paths[model][seed] = model_path
            weight_shas[model][seed_key] = actual_sha

    return {
        "weight_paths": weight_paths,
        "summary": {
            "passed": True,
            "version": int(version),
            "weights_checked": int(weights_checked),
            "weights_matched": int(weights_checked),
            "done_manifests_checked": int(done_checked),
            "done_manifests_matched": int(done_checked),
            "weight_sha256": weight_shas,
        },
    }


def _validate_numeric_cube(arr: Any, expected_shape: Tuple[int, ...], label: str) -> np.ndarray:
    import numpy as np

    a = np.asarray(arr)
    if a.dtype == np.bool_ or a.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"{label} must have real numeric dtype, got {a.dtype}")
    if a.shape != expected_shape:
        raise ValueError(f"{label} shape mismatch: expected {expected_shape}, got {a.shape}")
    out = np.ascontiguousarray(a, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{label} contains non-finite values")
    return out


def load_eval_predictions(prev_root: Path) -> Dict[str, Any]:
    """Load truth and model B, C baseline cubes from OLD/eval/predictions.npz."""
    import numpy as np

    pred_path = prev_root / "eval" / "predictions.npz"
    _check_safe_leaf_file(pred_path, "eval_predictions", root=prev_root)

    with np.load(pred_path, allow_pickle=False) as npz:
        keys = set(npz.files)
        for req in ("truth",) + TARGET_MODELS:
            if req not in keys:
                raise ValueError(f"eval predictions missing required key {req!r}")
        if "seeds" in keys:
            seeds_arr = np.asarray(npz["seeds"])
            if (
                seeds_arr.ndim != 1
                or seeds_arr.dtype == np.bool_
                or seeds_arr.dtype.kind not in ("i", "u")
                or seeds_arr.tolist() != list(DEFAULT_SEEDS)
            ):
                raise ValueError("eval predictions seeds must equal [42, 43, 44, 45, 46]")

        truth = _validate_numeric_cube(npz["truth"], (GODAS_YEARS, N_SEASONS, N_LEADS), "truth")
        preds: Dict[str, np.ndarray] = {}
        for model in TARGET_MODELS:
            preds[model] = _validate_numeric_cube(
                npz[model],
                (len(DEFAULT_SEEDS), GODAS_YEARS, N_SEASONS, N_LEADS),
                f"eval_predictions_{model}",
            )

    return {"truth": truth, "preds": preds}


def _validate_godas_archive_and_issues(
    archive: Any,
    issues: Any,
    expected_lat: np.ndarray,
    expected_lon: np.ndarray,
) -> Dict[str, Any]:
    import numpy as np

    fields = np.asarray(archive.fields)
    wet = np.asarray(archive.wet)
    lat = np.asarray(archive.lat)
    lon = np.asarray(archive.lon)

    if fields.shape != (1, GODAS_MONTHS_TOTAL, N_CHANNELS, GRID_LAT, GRID_LON):
        raise ValueError(f"Unexpected GODAS fields shape: {fields.shape}")
    if wet.shape != (1, N_CHANNELS, GRID_LAT, GRID_LON) or wet.dtype != np.bool_:
        raise ValueError(f"Unexpected GODAS wet mask shape/dtype: {wet.shape} {wet.dtype}")
    if lat.shape != (GRID_LAT,) or not bool(np.all(np.isfinite(lat))):
        raise ValueError("Invalid GODAS latitude axis")
    if lon.shape != (GRID_LON,) or not bool(np.all(np.isfinite(lon))):
        raise ValueError("Invalid GODAS longitude axis")
    if not bool(np.allclose(lat.astype(np.float64), expected_lat.astype(np.float64), rtol=0.0, atol=1e-4)):
        raise ValueError("GODAS latitude coordinates mismatch expected grid")
    if not bool(np.allclose(lon.astype(np.float64), expected_lon.astype(np.float64), rtol=0.0, atol=1e-4)):
        raise ValueError("GODAS longitude coordinates mismatch expected grid")
    if not bool(np.all(np.isfinite(fields))):
        raise ValueError("GODAS fields contain non-finite values")

    if issues.first != GODAS_FIRST or issues.stop != GODAS_STOP or issues.months != INPUT_MONTHS:
        raise ValueError("GODAS issues span mismatch")
    if issues.member.ndim != 1 or int(issues.member.shape[0]) != GODAS_EXPECTED_ISSUES:
        raise ValueError(
            f"GODAS issues count mismatch: expected {GODAS_EXPECTED_ISSUES}, got {issues.member.shape}"
        )
    if np.unique(issues.member).size != 1 or int(issues.member[0]) != 0:
        raise ValueError("GODAS issues must be single-member with member index 0")

    valid_i, valid_l = np.nonzero(issues.valid)
    if valid_i.size == 0:
        raise ValueError("GODAS issues contain no valid targets")
    target_start = 24 + 12 * issues.row[valid_i, valid_l] + issues.season[valid_i, valid_l]
    min_gap = int(np.min(target_start - issues.origin[valid_i]))
    if min_gap < 1:
        raise ValueError("Causality violation detected in GODAS issues")

    row_min = int(np.min(issues.row[valid_i, valid_l]))
    row_max = int(np.max(issues.row[valid_i, valid_l]))
    if row_min != GODAS_FIRST or row_max != GODAS_STOP - 1:
        raise ValueError("GODAS target year span mismatch")
    season_min = int(np.min(issues.season[valid_i, valid_l]))
    season_max = int(np.max(issues.season[valid_i, valid_l]))
    if season_min != 0 or season_max != N_SEASONS - 1:
        raise ValueError("GODAS season span mismatch")

    return {
        "n_issues": int(issues.member.shape[0]),
        "causality_ok": True,
        "min_origin_to_target_start_months": min_gap,
        "no_future_lookup": True,
    }


def load_and_verify_physical(
    prev_root: Path,
    truth_f32: np.ndarray,
    eval_preds: Mapping[str, np.ndarray],
    recomputed_base: Mapping[str, np.ndarray],
    recomputed_s0: np.ndarray,
    recomputed_h: np.ndarray,
    expected_digests: Mapping[str, Any],
) -> Dict[str, Any]:
    """Load OLD/physical/{B,C}/{seed}.npz, verify consistency, and return float32 cubes."""
    import numpy as np

    cube_shape = (GODAS_YEARS, N_SEASONS, N_LEADS)
    all_keys = ("base",) + PHYSICAL_PROXY_KEYS + PHYSICAL_PROBE_KEYS
    phys_cubes: Dict[str, Dict[str, np.ndarray]] = {
        model: {
            key: np.empty((len(DEFAULT_SEEDS),) + cube_shape, dtype=np.float32)
            for key in all_keys
        }
        for model in TARGET_MODELS
    }

    s0_ref: Optional[np.ndarray] = None
    h_ref: Optional[np.ndarray] = None
    truth_max_err = 0.0
    s0_cross_err = 0.0
    h_cross_err = 0.0
    s0_recomp_err = 0.0
    h_recomp_err = 0.0
    base_vs_recomp: Dict[str, Dict[str, float]] = {m: {} for m in TARGET_MODELS}
    base_vs_eval: Dict[str, Dict[str, float]] = {m: {} for m in TARGET_MODELS}
    artifacts_checked = 0
    sidecars_checked = 0

    truth_f64 = truth_f32.astype(np.float64)
    s0_recomp_f64 = recomputed_s0.astype(np.float64)
    h_recomp_f64 = recomputed_h.astype(np.float64)

    for model in TARGET_MODELS:
        for s_idx, seed in enumerate(DEFAULT_SEEDS):
            seed_str = str(seed)
            npz_path = prev_root / "physical" / model / f"{seed_str}.npz"
            npz_sha = _sha256_file(npz_path, f"physical_{model}_{seed}", root=prev_root)

            sidecar_path = prev_root / "physical" / model / f"{seed_str}.json"
            if sidecar_path.exists() or sidecar_path.is_symlink():
                sidecar = _read_json_strict(
                    sidecar_path, f"physical_sidecar_{model}_{seed}", root=prev_root
                )
                if "model" in sidecar and sidecar["model"] != model:
                    raise ValueError(f"Physical sidecar model mismatch for {model} seed {seed}")
                if "seed" in sidecar and (
                    not _is_strict_int(sidecar["seed"]) or sidecar["seed"] != seed
                ):
                    raise ValueError(f"Physical sidecar seed mismatch for {model} seed {seed}")
                if "sha256" in sidecar:
                    sc_sha = _validate_hex64(
                        sidecar["sha256"], f"physical.{model}.{seed}.sha256"
                    )
                    if sc_sha != npz_sha:
                        raise ValueError(
                            f"Physical sidecar SHA-256 mismatch for {model} seed {seed}"
                        )
                sc_dig = sidecar.get("digests")
                if isinstance(sc_dig, dict):
                    if "physical_npz" in sc_dig:
                        if _validate_hex64(sc_dig["physical_npz"], "sidecar.physical_npz") != npz_sha:
                            raise ValueError(
                                f"Physical sidecar digests.physical_npz mismatch for {model} seed {seed}"
                            )
                    if "freeze_json" in sc_dig and expected_digests.get("freeze_sha256"):
                        if (
                            _validate_hex64(sc_dig["freeze_json"], "sidecar.freeze_json")
                            != expected_digests["freeze_sha256"]
                        ):
                            raise ValueError(
                                f"Physical sidecar freeze digest mismatch for {model} seed {seed}"
                            )
                    if "eval_predictions_npz" in sc_dig and expected_digests.get("predictions_sha256"):
                        if (
                            _validate_hex64(
                                sc_dig["eval_predictions_npz"], "sidecar.eval_predictions_npz"
                            )
                            != expected_digests["predictions_sha256"]
                        ):
                            raise ValueError(
                                f"Physical sidecar predictions digest mismatch for {model} seed {seed}"
                            )
                    w_sha = expected_digests.get("weight_sha256", {}).get(model, {}).get(seed_str)
                    if "refit_model_pt" in sc_dig and w_sha is not None:
                        if _validate_hex64(sc_dig["refit_model_pt"], "sidecar.refit_model_pt") != w_sha:
                            raise ValueError(
                                f"Physical sidecar model weight digest mismatch for {model} seed {seed}"
                            )
                sidecars_checked += 1

            with np.load(npz_path, allow_pickle=False) as npz:
                files = set(npz.files)
                missing = [k for k in PHYSICAL_REQUIRED_KEYS if k not in files]
                if missing:
                    raise ValueError(
                        f"Physical artifact missing keys for {model} seed {seed}: {missing}"
                    )
                loaded = {
                    k: _validate_numeric_cube(npz[k], cube_shape, f"physical_{model}_{seed}_{k}")
                    for k in PHYSICAL_REQUIRED_KEYS
                }

            t_err = float(np.max(np.abs(loaded["truth"] - truth_f64)))
            if not math.isfinite(t_err) or t_err > TRUTH_MAX_ABS_TOL:
                raise ValueError(
                    f"Physical truth mismatch for {model} seed {seed}: {t_err:.3e}"
                )
            truth_max_err = max(truth_max_err, t_err)

            if s0_ref is None:
                s0_ref = loaded["S0"].copy()
            else:
                e_s0 = float(np.max(np.abs(loaded["S0"] - s0_ref)))
                if not math.isfinite(e_s0) or e_s0 > PROXY_MAX_ABS_TOL:
                    raise ValueError(f"Physical S0 mismatch across files at {model} seed {seed}")
                s0_cross_err = max(s0_cross_err, e_s0)

            if h_ref is None:
                h_ref = loaded["H"].copy()
            else:
                e_h = float(np.max(np.abs(loaded["H"] - h_ref)))
                if not math.isfinite(e_h) or e_h > PROXY_MAX_ABS_TOL:
                    raise ValueError(f"Physical H mismatch across files at {model} seed {seed}")
                h_cross_err = max(h_cross_err, e_h)

            e_s0_r = float(np.max(np.abs(loaded["S0"] - s0_recomp_f64)))
            if not math.isfinite(e_s0_r) or e_s0_r > PROXY_MAX_ABS_TOL:
                raise ValueError(
                    f"Physical S0 mismatch vs recomputed GODAS proxy at {model} seed {seed}"
                )
            s0_recomp_err = max(s0_recomp_err, e_s0_r)

            e_h_r = float(np.max(np.abs(loaded["H"] - h_recomp_f64)))
            if not math.isfinite(e_h_r) or e_h_r > PROXY_MAX_ABS_TOL:
                raise ValueError(
                    f"Physical H mismatch vs recomputed GODAS proxy at {model} seed {seed}"
                )
            h_recomp_err = max(h_recomp_err, e_h_r)

            b_recomp = recomputed_base[model][s_idx].astype(np.float64)
            b_eval = eval_preds[model][s_idx].astype(np.float64)
            err_recomp = float(np.max(np.abs(loaded["base"] - b_recomp)))
            err_eval = float(np.max(np.abs(loaded["base"] - b_eval)))
            if not math.isfinite(err_recomp) or err_recomp > BASE_MAX_ABS_TOL:
                raise ValueError(
                    f"Physical base mismatch vs recomputed baseline for {model} seed {seed}"
                )
            if not math.isfinite(err_eval) or err_eval > BASE_MAX_ABS_TOL:
                raise ValueError(
                    f"Physical base mismatch vs eval predictions for {model} seed {seed}"
                )
            base_vs_recomp[model][seed_str] = _clean_float(err_recomp)
            base_vs_eval[model][seed_str] = _clean_float(err_eval)

            for key in all_keys:
                phys_cubes[model][key][s_idx] = np.ascontiguousarray(loaded[key], dtype=np.float32)
            artifacts_checked += 1

    return {
        "cubes": phys_cubes,
        "summary": {
            "passed": True,
            "artifacts_checked": int(artifacts_checked),
            "sidecars_checked": int(sidecars_checked),
            "truth_max_abs_err": _clean_float(truth_max_err),
            "s0_cross_model_seed_max_abs_err": _clean_float(s0_cross_err),
            "h_cross_model_seed_max_abs_err": _clean_float(h_cross_err),
            "s0_recomputed_max_abs_err": _clean_float(s0_recomp_err),
            "h_recomputed_max_abs_err": _clean_float(h_recomp_err),
            "base_vs_recomputed_max_abs_err_by_model_seed": base_vs_recomp,
            "base_vs_eval_max_abs_err_by_model_seed": base_vs_eval,
        },
    }


def _compute_h_subbox_masks(
    lat: Any,
    lon: Any,
    wet: Any,
    split_lon: float = TILT_SPLIT_LON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    perturb_mod = importlib.import_module("ocean.perturb")
    lat_arr = np.asarray(lat, dtype=np.float64)
    if lat_arr.ndim != 1 or lat_arr.size == 0 or not bool(np.all(np.isfinite(lat_arr))):
        raise ValueError("lat must be a finite 1D array")
    lon_360 = perturb_mod.normalize_lon(lon)
    cos_lat = np.cos(np.deg2rad(lat_arr))
    if bool(np.any(cos_lat <= 0.0)):
        raise ValueError("cos(lat) must be strictly positive on the model grid")

    wet_arr = np.asarray(wet, dtype=bool)
    if wet_arr.ndim != 4 or wet_arr.shape[1] != N_CHANNELS or wet_arr.shape[2:] != (
        lat_arr.size,
        lon_360.size,
    ):
        raise ValueError(f"wet mask shape incompatible with grid: {wet_arr.shape}")

    h_box = perturb_mod.make_box_mask(lat_arr, lon_360, *H_BOX_BOUNDS)
    west_box = h_box & (lon_360[None, :] < float(split_lon))
    east_box = h_box & (lon_360[None, :] >= float(split_lon))

    wet_t300 = wet_arr[:, 1]
    west_mask = wet_t300 & west_box[None, :, :]
    east_mask = wet_t300 & east_box[None, :, :]
    h_mask = west_mask | east_mask

    area = cos_lat[None, :, None]
    west_w = np.where(west_mask, area, 0.0)
    east_w = np.where(east_mask, area, 0.0)
    west_sum = np.sum(west_w, axis=(-2, -1), keepdims=True)
    east_sum = np.sum(east_w, axis=(-2, -1), keepdims=True)
    if bool(np.any(west_sum <= 0.0)) or bool(np.any(east_sum <= 0.0)):
        raise ValueError("H sub-box (<200E or >=200E) contains zero valid wet T300a cells")

    west_wn = west_w / west_sum
    east_wn = east_w / east_sum
    h_wn = (west_w + east_w) / (west_sum + east_sum)
    return west_mask, east_mask, h_mask, west_wn, east_wn, h_wn


class SmoothConservationTracker:
    """Tracks conservation residuals and isolation invariants for T300a half-box smoothing."""

    def __init__(self, split_lon: float = TILT_SPLIT_LON) -> None:
        self.split_lon = float(split_lon)
        self.n_issues = 0
        self.west_wet_cells_min: Optional[int] = None
        self.east_wet_cells_min: Optional[int] = None
        self.west_mean_max_abs_err = 0.0
        self.east_mean_max_abs_err = 0.0
        self.h_mean_max_abs_err = 0.0
        self.ew_diff_max_abs_err = 0.0
        self.h_trend_max_abs_err = 0.0
        self.ew_trend_max_abs_err = 0.0
        self.west_within_std_max = 0.0
        self.east_within_std_max = 0.0
        self.ssta_max_abs_diff = 0.0
        self.outside_h_max_abs_diff = 0.0
        self.dry_t300_max_abs_diff = 0.0
        self.max_abs_t300_h = 0.0

    def update(
        self,
        x_in: Any,
        x_out: Any,
        wet: Any,
        lat: Any,
        lon: Any,
    ) -> None:
        import numpy as np

        xin = np.asarray(x_in, dtype=np.float64)
        xout = np.asarray(x_out, dtype=np.float64)
        if xin.shape != xout.shape or xin.ndim != 5 or xin.shape[2] != N_CHANNELS:
            raise ValueError("Incompatible shapes passed to SmoothConservationTracker")
        if not bool(np.all(np.isfinite(xin))) or not bool(np.all(np.isfinite(xout))):
            raise ValueError("Non-finite values encountered during smooth verification")

        west_mask, east_mask, h_mask, west_wn, east_wn, h_wn = _compute_h_subbox_masks(
            lat, lon, wet, split_lon=self.split_lon
        )
        wet_t300 = np.asarray(wet, dtype=bool)[:, 1]

        w_cnt = int(np.min(np.count_nonzero(west_mask, axis=(-2, -1))))
        e_cnt = int(np.min(np.count_nonzero(east_mask, axis=(-2, -1))))
        if self.west_wet_cells_min is None or w_cnt < self.west_wet_cells_min:
            self.west_wet_cells_min = w_cnt
        if self.east_wet_cells_min is None or e_cnt < self.east_wet_cells_min:
            self.east_wet_cells_min = e_cnt

        t_in = xin[:, :, 1]
        t_out = xout[:, :, 1]
        h_mask_b = np.broadcast_to(h_mask[:, None, :, :], t_in.shape)
        wet_t300_b = np.broadcast_to(wet_t300[:, None, :, :], t_in.shape)

        if bool(np.any(h_mask_b)):
            self.max_abs_t300_h = max(self.max_abs_t300_h, float(np.max(np.abs(t_in[h_mask_b]))))

        w_in = np.sum(t_in * west_wn[:, None, :, :], axis=(-2, -1))
        e_in = np.sum(t_in * east_wn[:, None, :, :], axis=(-2, -1))
        h_in = np.sum(t_in * h_wn[:, None, :, :], axis=(-2, -1))
        ew_in = w_in - e_in

        w_out = np.sum(t_out * west_wn[:, None, :, :], axis=(-2, -1))
        e_out = np.sum(t_out * east_wn[:, None, :, :], axis=(-2, -1))
        h_out = np.sum(t_out * h_wn[:, None, :, :], axis=(-2, -1))
        ew_out = w_out - e_out

        self.west_mean_max_abs_err = max(
            self.west_mean_max_abs_err, float(np.max(np.abs(w_out - w_in)))
        )
        self.east_mean_max_abs_err = max(
            self.east_mean_max_abs_err, float(np.max(np.abs(e_out - e_in)))
        )
        self.h_mean_max_abs_err = max(
            self.h_mean_max_abs_err, float(np.max(np.abs(h_out - h_in)))
        )
        self.ew_diff_max_abs_err = max(
            self.ew_diff_max_abs_err, float(np.max(np.abs(ew_out - ew_in)))
        )

        n_frames = int(t_in.shape[1])
        for i in range(n_frames):
            for j in range(i + 1, n_frames):
                dh_err = float(np.max(np.abs((h_out[:, j] - h_out[:, i]) - (h_in[:, j] - h_in[:, i]))))
                dew_err = float(
                    np.max(np.abs((ew_out[:, j] - ew_out[:, i]) - (ew_in[:, j] - ew_in[:, i])))
                )
                self.h_trend_max_abs_err = max(self.h_trend_max_abs_err, dh_err)
                self.ew_trend_max_abs_err = max(self.ew_trend_max_abs_err, dew_err)

        w_var = np.sum(
            west_wn[:, None, :, :] * (t_out - w_out[:, :, None, None]) ** 2,
            axis=(-2, -1),
        )
        e_var = np.sum(
            east_wn[:, None, :, :] * (t_out - e_out[:, :, None, None]) ** 2,
            axis=(-2, -1),
        )
        self.west_within_std_max = max(
            self.west_within_std_max, float(np.sqrt(np.maximum(np.max(w_var), 0.0)))
        )
        self.east_within_std_max = max(
            self.east_within_std_max, float(np.sqrt(np.maximum(np.max(e_var), 0.0)))
        )

        self.ssta_max_abs_diff = max(
            self.ssta_max_abs_diff, float(np.max(np.abs(xout[:, :, 0] - xin[:, :, 0])))
        )
        if bool(np.any(~h_mask_b)):
            self.outside_h_max_abs_diff = max(
                self.outside_h_max_abs_diff,
                float(np.max(np.abs(t_out[~h_mask_b] - t_in[~h_mask_b]))),
            )
        if bool(np.any(~wet_t300_b)):
            self.dry_t300_max_abs_diff = max(
                self.dry_t300_max_abs_diff,
                float(np.max(np.abs(t_out[~wet_t300_b] - t_in[~wet_t300_b]))),
            )
        self.n_issues += int(xin.shape[0])

    def finalize(self) -> Dict[str, Any]:
        if self.n_issues < 1 or self.west_wet_cells_min is None or self.east_wet_cells_min is None:
            raise ValueError("SmoothConservationTracker received zero samples")
        tol = SMOOTH_REL_TOL * max(1.0, self.max_abs_t300_h)
        checks_within_tol = (
            self.west_mean_max_abs_err <= tol
            and self.east_mean_max_abs_err <= tol
            and self.h_mean_max_abs_err <= tol
            and self.ew_diff_max_abs_err <= tol
            and self.h_trend_max_abs_err <= tol
            and self.ew_trend_max_abs_err <= tol
            and self.west_within_std_max <= tol
            and self.east_within_std_max <= tol
            and self.ssta_max_abs_diff == 0.0
            and self.outside_h_max_abs_diff == 0.0
            and self.dry_t300_max_abs_diff == 0.0
        )
        if not checks_within_tol:
            raise ValueError("Smooth intervention conservation or isolation check failed")
        return {
            "passed": True,
            "split_lon_deg": self.split_lon,
            "lat_bounds_deg": [float(H_BOX_BOUNDS[0]), float(H_BOX_BOUNDS[1])],
            "lon_bounds_deg": [float(H_BOX_BOUNDS[2]), float(H_BOX_BOUNDS[3])],
            "tol_used": _clean_float(tol),
            "n_issues_checked": int(self.n_issues),
            "west_wet_cells": int(self.west_wet_cells_min),
            "east_wet_cells": int(self.east_wet_cells_min),
            "west_mean_max_abs_err": _clean_float(self.west_mean_max_abs_err),
            "east_mean_max_abs_err": _clean_float(self.east_mean_max_abs_err),
            "h_mean_max_abs_err": _clean_float(self.h_mean_max_abs_err),
            "ew_diff_max_abs_err": _clean_float(self.ew_diff_max_abs_err),
            "h_trend_max_abs_err": _clean_float(self.h_trend_max_abs_err),
            "ew_trend_max_abs_err": _clean_float(self.ew_trend_max_abs_err),
            "west_within_std_max": _clean_float(self.west_within_std_max),
            "east_within_std_max": _clean_float(self.east_within_std_max),
            "ssta_max_abs_diff": _clean_float(self.ssta_max_abs_diff),
            "outside_h_max_abs_diff": _clean_float(self.outside_h_max_abs_diff),
            "dry_t300_max_abs_diff": _clean_float(self.dry_t300_max_abs_diff),
        }


def smooth_t300_batch(
    x: Any,
    wet: Any,
    lat: Any,
    lon: Any,
    *,
    split_lon: float = TILT_SPLIT_LON,
    tracker: Optional[SmoothConservationTracker] = None,
) -> np.ndarray:
    """Replace wet T300a cells in [5S-5N, 120E-280E] by <200E/>=200E cos(lat)-weighted means per frame."""
    import numpy as np

    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 5 or x_arr.shape[1] != INPUT_MONTHS or x_arr.shape[2] != N_CHANNELS:
        raise ValueError(f"Expected x shape [b, {INPUT_MONTHS}, {N_CHANNELS}, H, W], got {x_arr.shape}")
    if not bool(np.all(np.isfinite(x_arr))):
        raise ValueError("Input batch contains non-finite values before smoothing")

    west_mask, east_mask, _h_mask, west_wn, east_wn, _h_wn = _compute_h_subbox_masks(
        lat, lon, wet, split_lon=split_lon
    )
    t300_f64 = x_arr[:, :, 1].astype(np.float64)
    west_mean = np.sum(t300_f64 * west_wn[:, None, :, :], axis=(-2, -1)).astype(np.float32)
    east_mean = np.sum(t300_f64 * east_wn[:, None, :, :], axis=(-2, -1)).astype(np.float32)

    out = np.array(x_arr, dtype=np.float32, copy=True, order="C")
    t300_rep = np.where(west_mask[:, None, :, :], west_mean[:, :, None, None], out[:, :, 1])
    t300_rep = np.where(east_mask[:, None, :, :], east_mean[:, :, None, None], t300_rep)
    out[:, :, 1] = t300_rep

    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Smoothed batch contains non-finite values")
    if tracker is not None:
        tracker.update(x_arr, out, wet, lat, lon)
    return out


def reverse_first_two_frames(x: Any) -> np.ndarray:
    """Swap the first two chronological frames [f0, f1, f2] -> [f1, f0, f2] for both variables."""
    import numpy as np

    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 5 or x_arr.shape[1] != INPUT_MONTHS or x_arr.shape[2] != N_CHANNELS:
        raise ValueError(f"Expected x shape [b, {INPUT_MONTHS}, {N_CHANNELS}, H, W], got {x_arr.shape}")
    if not bool(np.all(np.isfinite(x_arr))):
        raise ValueError("Input batch contains non-finite values before reverse")

    out = np.array(x_arr, dtype=np.float32, copy=True, order="C")
    out[:, 0] = x_arr[:, 1]
    out[:, 1] = x_arr[:, 0]
    return out


def repeat_last_frame(x: Any) -> np.ndarray:
    """Replace the first two frames with the final observed frame [f0, f1, f2] -> [f2, f2, f2]."""
    import numpy as np

    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 5 or x_arr.shape[1] != INPUT_MONTHS or x_arr.shape[2] != N_CHANNELS:
        raise ValueError(f"Expected x shape [b, {INPUT_MONTHS}, {N_CHANNELS}, H, W], got {x_arr.shape}")
    if not bool(np.all(np.isfinite(x_arr))):
        raise ValueError("Input batch contains non-finite values before repeat")

    out = np.array(x_arr, dtype=np.float32, copy=True, order="C")
    out[:, 0] = x_arr[:, 2]
    out[:, 1] = x_arr[:, 2]
    return out


def _require_model_b_branch2(model_obj: Any) -> Any:
    ocean_models = importlib.import_module("ocean.models")
    if getattr(model_obj, "training", False):
        raise ValueError("Model B must be in eval mode before hook intervention")
    branch2 = getattr(model_obj, "branch2", None)
    if not isinstance(branch2, ocean_models.Branch2Region):
        raise ValueError("Model B must expose a Branch2Region instance at model.branch2")
    if getattr(branch2, "static", True) is not False:
        raise ValueError("Model B branch2 must be adaptive (static=False)")
    return branch2


def _snapshot_hooks(module: Any) -> Tuple[List[Any], List[Any]]:
    return list(module._forward_pre_hooks.keys()), list(module._forward_hooks.keys())


def _assert_hooks_restored(module: Any, snapshot: Tuple[List[Any], List[Any]], label: str) -> None:
    after_pre, after_fwd = _snapshot_hooks(module)
    if after_pre != snapshot[0] or after_fwd != snapshot[1]:
        raise RuntimeError(f"Forward hooks not cleanly restored on {label}")


@contextmanager
def hook_b_flatwrite(
    model_obj: Any,
    stats: Optional[Dict[str, float]] = None,
) -> Iterator[None]:
    """Replace branch2.proj_write output at wet cells with its per-frame cos(lat) mean.

    Does not affect proj_local. Dry cells are held at zero matching branch2 mask semantics.
    """
    import torch

    branch2 = _require_model_b_branch2(model_obj)
    proj_write = branch2.proj_write
    snap_b2 = _snapshot_hooks(branch2)
    snap_pw = _snapshot_hooks(proj_write)
    captured: Dict[str, Any] = {"wet_any_f": None}
    handles: List[Any] = []

    if stats is not None:
        stats.setdefault("max_area_mean_err", 0.0)
        stats.setdefault("max_within_wet_std", 0.0)
        stats.setdefault("max_dry_abs", 0.0)

    def _pre_hook(_mod: Any, args: Tuple[Any, ...]) -> None:
        if len(args) != 3:
            raise ValueError(f"Expected 3 positional arguments to branch2, got {len(args)}")
        captured["wet_any_f"] = args[2]

    def _write_hook(_mod: Any, _inputs: Tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        wet_any_f = captured["wet_any_f"]
        captured["wet_any_f"] = None
        if wet_any_f is None:
            raise RuntimeError("branch2 wet mask was not captured before proj_write")
        if output.ndim != 4 or wet_any_f.shape != (output.shape[0], 1, output.shape[2], output.shape[3]):
            raise ValueError(
                f"Shape mismatch in flatwrite hook: output={tuple(output.shape)}, "
                f"wet={tuple(wet_any_f.shape)}"
            )
        cos_lat = branch2.cos_lat.to(device=output.device, dtype=torch.float64)
        if cos_lat.shape != (1, 1, output.shape[2], output.shape[3]):
            raise ValueError(f"branch2.cos_lat shape mismatch: {tuple(cos_lat.shape)}")

        wet_f64 = wet_any_f.detach().to(device=output.device, dtype=torch.float64)
        area = cos_lat * wet_f64
        denom = area.sum(dim=(-2, -1), keepdim=True)
        has_area = denom > 0.0
        safe_denom = torch.where(has_area, denom, torch.ones_like(denom))

        out_f64 = output.detach().to(dtype=torch.float64)
        w_mean = (out_f64 * area).sum(dim=(-2, -1), keepdim=True) / safe_denom
        w_mean = torch.where(has_area, w_mean, torch.zeros_like(w_mean))

        wet_out = wet_any_f.detach().to(device=output.device, dtype=output.dtype)
        replaced = w_mean.to(dtype=output.dtype).expand_as(output) * wet_out
        if not bool(torch.all(torch.isfinite(replaced)).item()):
            raise ValueError("Non-finite values produced by B_flatwrite hook")

        if stats is not None:
            rep_f64 = replaced.detach().to(dtype=torch.float64)
            rep_mean = (rep_f64 * area).sum(dim=(-2, -1), keepdim=True) / safe_denom
            mean_diff = (rep_mean - w_mean).abs().masked_fill(~has_area, 0.0)
            stats["max_area_mean_err"] = max(
                stats["max_area_mean_err"], float(mean_diff.max().item())
            )
            var = ((rep_f64 - rep_mean) ** 2 * area).sum(dim=(-2, -1), keepdim=True) / safe_denom
            var = torch.where(has_area, torch.clamp(var, min=0.0), torch.zeros_like(var))
            stats["max_within_wet_std"] = max(
                stats["max_within_wet_std"], float(torch.sqrt(var).max().item())
            )
            wet_bool = (wet_f64 > 0.0).expand_as(rep_f64)
            dry_abs = rep_f64.masked_fill(wet_bool, 0.0).abs()
            stats["max_dry_abs"] = max(stats["max_dry_abs"], float(dry_abs.max().item()))

        return replaced

    try:
        handles.append(branch2.register_forward_pre_hook(_pre_hook))
        handles.append(proj_write.register_forward_hook(_write_hook))
        yield
    finally:
        captured["wet_any_f"] = None
        for handle in reversed(handles):
            handle.remove()
        _assert_hooks_restored(branch2, snap_b2, "branch2")
        _assert_hooks_restored(proj_write, snap_pw, "branch2.proj_write")


@contextmanager
def hook_b_nowrite(model_obj: Any) -> Iterator[None]:
    """Zero out branch2.proj_write output without altering proj_local or parameters.

    NOTE: This is NOT a retrained S model and does not imply causal attribution.
    """
    import torch

    branch2 = _require_model_b_branch2(model_obj)
    proj_write = branch2.proj_write
    snap_pw = _snapshot_hooks(proj_write)
    handles: List[Any] = []

    def _zero_hook(_mod: Any, _inputs: Tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(output)

    try:
        handles.append(proj_write.register_forward_hook(_zero_hook))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()
        _assert_hooks_restored(proj_write, snap_pw, "branch2.proj_write")


@contextmanager
def hook_b_static(model_obj: Any) -> Iterator[None]:
    """Route real branch2 features with weights computed from zero-anomaly input and coordinates.

    Routing in Branch2Region depends on local_conv features (with learned biases), static
    coords (lat_norm, sin_lon, cos_lon), static log_cos_lat, and the static wet_any mask;
    it has no calendar-month input. Features/values still come from the real sample and pass
    through the original area-normalized gather, token_attn, write, proj_local, and proj_write.

    NOTE: This is NOT a retrained S model and does not imply causal attribution.
    """
    import torch

    branch2 = _require_model_b_branch2(model_obj)
    snap_b2 = _snapshot_hooks(branch2)
    handles: List[Any] = []

    def _static_hook(module: Any, args: Tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        if len(args) != 3:
            raise ValueError(f"Expected 3 positional arguments to branch2, got {len(args)}")
        x_flat, wet_any_bt, wet_any_bt_f = args
        local_feat_real = module._encode_local(x_flat, wet_any_bt_f)

        with torch.no_grad():
            x_zero = torch.zeros_like(x_flat)
            local_feat_zero = module._encode_local(x_zero, wet_any_bt_f)
            gather_static, write_static, has_valid = module._compute_weights(
                local_feat_zero, wet_any_bt, wet_any_bt_f
            )

        tokens = torch.einsum("nghw,nchw->ngc", gather_static, local_feat_real)
        tokens = module.token_attn(tokens, has_valid.to(dtype=x_flat.dtype))
        written = torch.einsum("nghw,ngc->nchw", write_static, tokens)
        result = (module.proj_local(local_feat_real) + module.proj_write(written)) * wet_any_bt_f
        if result.shape != output.shape:
            raise ValueError(
                f"Static hook output shape mismatch: {tuple(result.shape)} vs {tuple(output.shape)}"
            )
        if not bool(torch.all(torch.isfinite(result)).item()):
            raise ValueError("Non-finite values produced by B_static hook")
        return result

    try:
        handles.append(branch2.register_forward_hook(_static_hook))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()
        _assert_hooks_restored(branch2, snap_b2, "branch2")


def predict_with_transform(
    model_obj: Any,
    archive: Any,
    issues: Any,
    batch_fn: Callable[..., Tuple[Any, Any, Any, Any, Any]],
    cube_fn: Callable[[Any, Any], Any],
    *,
    batch_size: int = 64,
    input_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Run batched eval inference over all issues with an optional per-batch input transform."""
    import numpy as np
    import torch

    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    n_issues = int(issues.member.shape[0])
    all_idx = np.arange(n_issues, dtype=np.int64)
    pred_issues = np.empty((n_issues, N_LEADS), dtype=np.float32)

    model_obj.eval()
    with torch.no_grad():
        for start in range(0, n_issues, batch_size):
            stop = min(start + batch_size, n_issues)
            idx = all_idx[start:stop]
            x, month, wet, _y, _valid = batch_fn(archive, issues, idx)
            x_in = np.ascontiguousarray(x, dtype=np.float32)
            wet_in = np.ascontiguousarray(wet, dtype=bool)
            month_in = np.ascontiguousarray(month, dtype=np.int64)

            if input_fn is not None:
                x_in = np.ascontiguousarray(input_fn(x_in, wet_in), dtype=np.float32)

            if not bool(np.all(np.isfinite(x_in))):
                raise ValueError("Non-finite input encountered before model forward")

            out = model_obj(
                torch.from_numpy(x_in),
                torch.from_numpy(month_in),
                torch.from_numpy(wet_in),
            )
            out_np = out.detach().cpu().numpy()
            if out_np.shape != (stop - start, N_LEADS):
                raise ValueError(
                    f"Model output shape mismatch: expected {(stop - start, N_LEADS)}, got {out_np.shape}"
                )
            if not bool(np.all(np.isfinite(out_np))):
                raise ValueError("Model produced non-finite predictions")
            pred_issues[start:stop] = out_np.astype(np.float32, copy=False)

    cube_out = np.ascontiguousarray(cube_fn(issues, pred_issues), dtype=np.float32)
    if cube_out.shape != (GODAS_YEARS, N_SEASONS, N_LEADS):
        raise ValueError(f"Scattered prediction cube shape mismatch: {cube_out.shape}")
    if not bool(np.all(np.isfinite(cube_out))):
        raise ValueError("Scattered prediction cube contains non-finite values")
    return cube_out


def compute_interventions_rows(
    probes: Mapping[str, np.ndarray],
    truth_f32: np.ndarray,
    phys_cubes: Mapping[str, Mapping[str, np.ndarray]],
) -> List[Dict[str, Any]]:
    """Compute ensemble-first equal-cell band metrics for all interventions and physical references."""
    import numpy as np

    score_mod = importlib.import_module("ocean.score")
    ensemble_mean = score_mod.ensemble_mean
    score_cells = score_mod.score_cells

    truth_f64 = np.asarray(truth_f32, dtype=np.float64)
    base_ens = {m: ensemble_mean(probes[f"{m}_base"]) for m in TARGET_MODELS}
    base_cells = {m: score_cells(base_ens[m], truth_f64) for m in TARGET_MODELS}

    entries: List[Tuple[str, str, str, str, np.ndarray]] = [
        ("B_base", "B", "intervene", "baseline", probes["B_base"]),
        ("C_base", "C", "intervene", "baseline", probes["C_base"]),
        ("B_flatwrite", "B", "intervene", "hook_intervention", probes["B_flatwrite"]),
        ("B_nowrite", "B", "intervene", "hook_intervention", probes["B_nowrite"]),
        ("B_static", "B", "intervene", "hook_intervention", probes["B_static"]),
        ("B_smooth", "B", "intervene", "input_intervention", probes["B_smooth"]),
        ("C_smooth", "C", "intervene", "input_intervention", probes["C_smooth"]),
        ("B_reverse", "B", "intervene", "input_intervention", probes["B_reverse"]),
        ("C_reverse", "C", "intervene", "input_intervention", probes["C_reverse"]),
        ("B_repeat", "B", "intervene", "input_intervention", probes["B_repeat"]),
        ("C_repeat", "C", "intervene", "input_intervention", probes["C_repeat"]),
    ]

    for model in TARGET_MODELS:
        entries.append(
            (
                f"{model}_phys_base",
                model,
                "previous_physical",
                "physical_baseline",
                phys_cubes[model]["base"],
            )
        )
        for pkey in PHYSICAL_PROXY_KEYS:
            entries.append(
                (
                    f"{model}_phys_{pkey}",
                    model,
                    "previous_physical",
                    "physical_proxy",
                    phys_cubes[model][pkey],
                )
            )
        for pkey in PHYSICAL_PROBE_KEYS:
            entries.append(
                (
                    f"{model}_phys_{pkey}",
                    model,
                    "previous_physical",
                    "physical_probe",
                    phys_cubes[model][pkey],
                )
            )

    rows: List[Dict[str, Any]] = []
    for name, model, source, category, arr in entries:
        ens = ensemble_mean(arr)
        cm = score_cells(ens, truth_f64)
        bm = base_cells[model]
        b_ens = base_ens[model]

        for band_name, lead_start, lead_end in BANDS:
            sl = slice(lead_start - LEAD_START, lead_end - LEAD_START + 1)
            n_cells = int(N_SEASONS * (lead_end - lead_start + 1))

            r_val = float(np.mean(cm["r"][:, sl]))
            r_base = float(np.mean(bm["r"][:, sl]))
            rmse_val = float(np.mean(cm["rmse"][:, sl]))
            rmse_base = float(np.mean(bm["rmse"][:, sl]))
            sd_val = float(np.mean(cm["sd_ratio"][:, sl]))
            sd_base = float(np.mean(bm["sd_ratio"][:, sl]))
            diff_rms = float(np.sqrt(np.mean((ens[:, :, sl] - b_ens[:, :, sl]) ** 2)))

            rows.append(
                {
                    "name": name,
                    "model": model,
                    "source": source,
                    "category": category,
                    "baseline": f"{model}_base",
                    "band": band_name,
                    "lead_start": lead_start,
                    "lead_end": lead_end,
                    "n_cells": n_cells,
                    "r": r_val,
                    "delta_r": r_val - r_base,
                    "rmse": rmse_val,
                    "delta_rmse": rmse_val - rmse_base,
                    "pred_diff_rms": diff_rms,
                    "sd_ratio": sd_val,
                    "delta_sd_ratio": sd_val - sd_base,
                }
            )
    return rows


def _render_csv_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        out_row: List[str] = []
        for col in CSV_COLUMNS:
            val = row[col]
            if isinstance(val, float):
                out_row.append(_format_float(val))
            else:
                out_row.append(str(val))
        writer.writerow(out_row)
    return buf.getvalue().encode("utf-8")


def _write_outputs_no_overwrite(
    out_dir: Path,
    probes: Mapping[str, np.ndarray],
    csv_bytes: bytes,
    consistency: Mapping[str, Any],
) -> None:
    import numpy as np

    perturb_mod = importlib.import_module("ocean.perturb")
    atomic_write = perturb_mod.atomic_write_no_overwrite

    if tuple(probes.keys()) != PROBES_KEYS:
        raise ValueError(f"probes keys mismatch: {tuple(probes.keys())} != {PROBES_KEYS}")
    for key in PROBES_KEYS:
        arr = probes[key]
        if arr.dtype != np.float32 or arr.shape != (
            len(DEFAULT_SEEDS),
            GODAS_YEARS,
            N_SEASONS,
            N_LEADS,
        ):
            raise ValueError(f"Invalid probes[{key!r}] dtype/shape: {arr.dtype} {arr.shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite values in probes[{key!r}]")

    _assert_no_paths_in_json(consistency)
    consistency_bytes = (
        json.dumps(consistency, indent=2, sort_keys=False, allow_nan=False) + "\n"
    ).encode("utf-8")

    # Double-check target dir does not exist immediately before creation.
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError("Output directory already exists; refusing to overwrite")
    created_dirs: List[Path] = []
    cur_dir = out_dir
    while not cur_dir.exists() and not cur_dir.is_symlink():
        created_dirs.append(cur_dir)
        parent_dir = cur_dir.parent
        if parent_dir == cur_dir:
            break
        cur_dir = parent_dir
    out_dir.mkdir(parents=True, exist_ok=False)

    created: List[Path] = []
    try:
        probes_path = out_dir / "probes.npz"

        def _write_probes(handle: BinaryIO) -> None:
            np.savez(handle, **probes)

        atomic_write(probes_path, _write_probes)
        created.append(probes_path)

        csv_path = out_dir / "interventions.csv"
        atomic_write(csv_path, lambda fh: fh.write(csv_bytes))
        created.append(csv_path)

        json_path = out_dir / "consistency.json"
        atomic_write(json_path, lambda fh: fh.write(consistency_bytes))
        created.append(json_path)
    except Exception:
        for path in reversed(created):
            try:
                path.unlink()
            except OSError:
                pass
        for dpath in created_dirs:
            try:
                dpath.rmdir()
            except OSError:
                pass
        raise


def run_intervene(
    previous: Path,
    data_dir: Path,
    out_dir: Path,
    *,
    threads: int = 4,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Validate OLD/data, run independent mechanism/input interventions, and write DIR outputs."""
    if not _is_strict_int(threads) or threads < 1:
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}")
    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    prev_root, data_root, out_path = _validate_dirs(previous, data_dir, out_dir)
    audit_info = verify_audit_json(prev_root)
    freeze_info = verify_freeze_weights(prev_root)

    import numpy as np
    import torch

    torch.set_num_threads(int(threads))
    try:
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ocean_data = importlib.import_module("ocean.data")
    ocean_models = importlib.import_module("ocean.models")
    ocean_perturb = importlib.import_module("ocean.perturb")

    eval_data = load_eval_predictions(prev_root)
    archive = ocean_data.load_archive(data_root, "GODAS")
    issues = ocean_data.make_issues(archive, GODAS_FIRST, GODAS_STOP, months=INPUT_MONTHS)
    data_check = _validate_godas_archive_and_issues(
        archive, issues, ocean_data.EXPECTED_LAT, ocean_data.EXPECTED_LON
    )

    truth_f32 = np.ascontiguousarray(ocean_data.cube(issues, issues.y), dtype=np.float32)
    if truth_f32.shape != (GODAS_YEARS, N_SEASONS, N_LEADS) or not bool(
        np.all(np.isfinite(truth_f32))
    ):
        raise ValueError("Invalid reconstructed GODAS truth cube")
    truth_err = float(np.max(np.abs(truth_f32.astype(np.float64) - eval_data["truth"])))
    if not math.isfinite(truth_err) or truth_err > TRUTH_MAX_ABS_TOL:
        raise ValueError(
            f"Reconstructed GODAS truth mismatch vs eval predictions: {truth_err:.3e}"
        )

    masks_info = ocean_perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
    recomp_s0, recomp_h = ocean_perturb.compute_hydrographic_proxies(
        archive,
        issues,
        ocean_data.batch,
        ocean_data.cube,
        masks_info["s0_weights"],
        masks_info["h_weights"],
        batch_size=batch_size,
    )

    probe_shape = (len(DEFAULT_SEEDS), GODAS_YEARS, N_SEASONS, N_LEADS)
    probes: Dict[str, np.ndarray] = {
        key: np.empty(probe_shape, dtype=np.float32) for key in PROBES_KEYS
    }
    base_err_by_model_seed: Dict[str, Dict[str, float]] = {m: {} for m in TARGET_MODELS}
    base_err_overall = 0.0

    hook_records: Dict[str, Dict[str, Any]] = {name: {} for name in HOOK_INTERVENTIONS}
    max_post_hook_err = 0.0

    smooth_tracker = SmoothConservationTracker(split_lon=TILT_SPLIT_LON)
    smooth_verified = False
    rev_check = {"f0_vs_orig_f1": 0.0, "f1_vs_orig_f0": 0.0, "f2_unchanged": 0.0}
    rep_check = {"f0_vs_orig_f2": 0.0, "f1_vs_orig_f2": 0.0, "f2_unchanged": 0.0}
    input_checks_done = False

    def _make_smooth_fn(record_stats: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        def _fn(x_in: np.ndarray, wet_in: np.ndarray) -> np.ndarray:
            return smooth_t300_batch(
                x_in,
                wet_in,
                archive.lat,
                archive.lon,
                split_lon=TILT_SPLIT_LON,
                tracker=smooth_tracker if record_stats else None,
            )

        return _fn

    def _make_reverse_fn(record_stats: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        def _fn(x_in: np.ndarray, _wet_in: np.ndarray) -> np.ndarray:
            out = reverse_first_two_frames(x_in)
            if record_stats:
                rev_check["f0_vs_orig_f1"] = max(
                    rev_check["f0_vs_orig_f1"], float(np.max(np.abs(out[:, 0] - x_in[:, 1])))
                )
                rev_check["f1_vs_orig_f0"] = max(
                    rev_check["f1_vs_orig_f0"], float(np.max(np.abs(out[:, 1] - x_in[:, 0])))
                )
                rev_check["f2_unchanged"] = max(
                    rev_check["f2_unchanged"], float(np.max(np.abs(out[:, 2] - x_in[:, 2])))
                )
            return out

        return _fn

    def _make_repeat_fn(record_stats: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        def _fn(x_in: np.ndarray, _wet_in: np.ndarray) -> np.ndarray:
            out = repeat_last_frame(x_in)
            if record_stats:
                rep_check["f0_vs_orig_f2"] = max(
                    rep_check["f0_vs_orig_f2"], float(np.max(np.abs(out[:, 0] - x_in[:, 2])))
                )
                rep_check["f1_vs_orig_f2"] = max(
                    rep_check["f1_vs_orig_f2"], float(np.max(np.abs(out[:, 1] - x_in[:, 2])))
                )
                rep_check["f2_unchanged"] = max(
                    rep_check["f2_unchanged"], float(np.max(np.abs(out[:, 2] - x_in[:, 2])))
                )
            return out

        return _fn

    for model_name in TARGET_MODELS:
        for s_idx, seed in enumerate(DEFAULT_SEEDS):
            seed_str = str(seed)
            weight_path = freeze_info["weight_paths"][model_name][seed]
            model_obj = ocean_models.build(model_name, months=INPUT_MONTHS)
            state = torch.load(weight_path, map_location="cpu", weights_only=True)
            if not isinstance(state, Mapping):
                raise ValueError(f"Loaded weight file is not a state_dict for {model_name} seed {seed}")
            model_obj.load_state_dict(state, strict=True)
            model_obj.eval()

            # 1. Clean baseline and strict <= 1e-4 verification against OLD/eval/predictions.npz.
            base_cube = predict_with_transform(
                model_obj,
                archive,
                issues,
                ocean_data.batch,
                ocean_data.cube,
                batch_size=batch_size,
            )
            base_err = float(
                np.max(np.abs(base_cube.astype(np.float64) - eval_data["preds"][model_name][s_idx]))
            )
            if not math.isfinite(base_err) or base_err > BASE_MAX_ABS_TOL:
                raise ValueError(
                    f"Baseline mismatch for {model_name} seed {seed}: "
                    f"max_abs_err={base_err:.3e} > {BASE_MAX_ABS_TOL:.1e}"
                )
            probes[f"{model_name}_base"][s_idx] = base_cube
            base_err_by_model_seed[model_name][seed_str] = _clean_float(base_err)
            base_err_overall = max(base_err_overall, base_err)

            # 2. Model B mechanism hook interventions, each isolated and followed by baseline recheck.
            if model_name == "B":
                flat_stats: Dict[str, float] = {}
                hook_specs: Tuple[Tuple[str, Callable[[], Any], Optional[Dict[str, float]]], ...] = (
                    ("B_flatwrite", lambda: hook_b_flatwrite(model_obj, stats=flat_stats), flat_stats),
                    ("B_nowrite", lambda: hook_b_nowrite(model_obj), None),
                    ("B_static", lambda: hook_b_static(model_obj), None),
                )
                for hook_name, ctx_factory, extra_stats in hook_specs:
                    with ctx_factory():
                        int_cube = predict_with_transform(
                            model_obj,
                            archive,
                            issues,
                            ocean_data.batch,
                            ocean_data.cube,
                            batch_size=batch_size,
                        )
                    probes[hook_name][s_idx] = int_cube

                    # Verify clean hook removal via unhooked baseline recomputation.
                    recheck_cube = predict_with_transform(
                        model_obj,
                        archive,
                        issues,
                        ocean_data.batch,
                        ocean_data.cube,
                        batch_size=batch_size,
                    )
                    recheck_err = float(
                        np.max(np.abs(recheck_cube.astype(np.float64) - base_cube.astype(np.float64)))
                    )
                    if not math.isfinite(recheck_err) or recheck_err > HOOK_RECHECK_TOL:
                        raise RuntimeError(
                            f"Post-hook baseline drift after {hook_name} seed {seed}: {recheck_err:.3e}"
                        )
                    max_post_hook_err = max(max_post_hook_err, recheck_err)
                    entry_rec: Dict[str, Any] = {
                        "hooks_restored_clean": True,
                        "post_hook_baseline_max_abs_err": _clean_float(recheck_err),
                    }
                    if extra_stats is not None:
                        flat_mean_err = float(extra_stats["max_area_mean_err"])
                        flat_std = float(extra_stats["max_within_wet_std"])
                        flat_dry = float(extra_stats["max_dry_abs"])
                        if (
                            not math.isfinite(flat_mean_err)
                            or not math.isfinite(flat_std)
                            or not math.isfinite(flat_dry)
                            or flat_dry != 0.0
                            or flat_mean_err > 1e-5
                            or flat_std > 1e-5
                        ):
                            raise RuntimeError(
                                f"B_flatwrite conservation check failed for seed {seed}"
                            )
                        entry_rec["max_area_mean_err"] = _clean_float(flat_mean_err)
                        entry_rec["max_within_wet_std"] = _clean_float(flat_std)
                        entry_rec["max_dry_abs"] = _clean_float(flat_dry)
                    hook_records[hook_name][seed_str] = entry_rec

            # 3. Shared input interventions on clean unhooked model (never stacked).
            record_now = not input_checks_done
            probes[f"{model_name}_smooth"][s_idx] = predict_with_transform(
                model_obj,
                archive,
                issues,
                ocean_data.batch,
                ocean_data.cube,
                batch_size=batch_size,
                input_fn=_make_smooth_fn(record_now),
            )
            probes[f"{model_name}_reverse"][s_idx] = predict_with_transform(
                model_obj,
                archive,
                issues,
                ocean_data.batch,
                ocean_data.cube,
                batch_size=batch_size,
                input_fn=_make_reverse_fn(record_now),
            )
            probes[f"{model_name}_repeat"][s_idx] = predict_with_transform(
                model_obj,
                archive,
                issues,
                ocean_data.batch,
                ocean_data.cube,
                batch_size=batch_size,
                input_fn=_make_repeat_fn(record_now),
            )
            if record_now:
                smooth_verified = True
                input_checks_done = True

    if not smooth_verified:
        raise RuntimeError("Input intervention verification did not execute")
    smooth_summary = smooth_tracker.finalize()
    if any(val != 0.0 for val in rev_check.values()):
        raise ValueError("Reverse intervention invariant check failed")
    if any(val != 0.0 for val in rep_check.values()):
        raise ValueError("Repeat intervention invariant check failed")

    # 4. Load and cross-check existing OLD/physical/{B,C}/{seed}.npz for fair comparison.
    phys_info = load_and_verify_physical(
        prev_root,
        truth_f32,
        eval_data["preds"],
        {"B": probes["B_base"], "C": probes["C_base"]},
        recomp_s0,
        recomp_h,
        {
            "freeze_sha256": audit_info["freeze_sha256"],
            "predictions_sha256": audit_info["predictions_sha256"],
            "weight_sha256": freeze_info["summary"]["weight_sha256"],
        },
    )

    # 5. Compute ensemble-first equal-cell band metrics and render CSV.
    rows = compute_interventions_rows(probes, truth_f32, phys_info["cubes"])
    csv_bytes = _render_csv_bytes(rows)
    csv_metric_cols = (
        "r",
        "delta_r",
        "rmse",
        "delta_rmse",
        "pred_diff_rms",
        "sd_ratio",
        "delta_sd_ratio",
    )
    csv_nonfinite_row_count = sum(
        1 for row in rows if any(not math.isfinite(row[col]) for col in csv_metric_cols)
    )
    csv_all_finite = csv_nonfinite_row_count == 0

    consistency: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "models": list(TARGET_MODELS),
        "seeds": list(DEFAULT_SEEDS),
        "year_range": [GODAS_YEAR_START, GODAS_YEAR_END],
        "godas_rows": [GODAS_FIRST, GODAS_STOP],
        "input_months": INPUT_MONTHS,
        "lead_range": [LEAD_START, LEAD_END],
        "season_axis": "target_season_start_month_1_to_12",
        "cube_shape": [len(DEFAULT_SEEDS), GODAS_YEARS, N_SEASONS, N_LEADS],
        "probes_keys": list(PROBES_KEYS),
        "bands": [name for name, _, _ in BANDS],
        "threads": int(threads),
        "batch_size": int(batch_size),
        "audit_check": audit_info["summary"],
        "freeze_check": freeze_info["summary"],
        "data_and_truth_check": {
            "passed": True,
            **data_check,
            "reconstructed_truth_max_abs_err": _clean_float(truth_err),
            "truth_tol": TRUTH_MAX_ABS_TOL,
            "truth_finite": True,
        },
        "baseline_check": {
            "passed": True,
            "tol": BASE_MAX_ABS_TOL,
            "max_abs_err_by_model_seed": base_err_by_model_seed,
            "max_abs_err_overall": _clean_float(base_err_overall),
        },
        "hook_checks": {
            "passed": True,
            "recheck_tol": HOOK_RECHECK_TOL,
            "max_post_hook_baseline_err": _clean_float(max_post_hook_err),
            "model_b_routing_dependencies": list(MODEL_B_ROUTING_DEPENDENCIES),
            "model_b_routing_depends_on_calendar_month": False,
            "interventions": hook_records,
        },
        "input_intervention_checks": {
            "t300_standardization": "none_raw_anomalies_deg_c",
            "frame_order": "oldest_first_f0_f1_f2",
            "verified_on_single_pass": True,
            "smooth": smooth_summary,
            "reverse": {
                "passed": True,
                "f0_vs_orig_f1_max_abs_err": _clean_float(rev_check["f0_vs_orig_f1"]),
                "f1_vs_orig_f0_max_abs_err": _clean_float(rev_check["f1_vs_orig_f0"]),
                "f2_unchanged_max_abs_err": _clean_float(rev_check["f2_unchanged"]),
                "month_unchanged": True,
            },
            "repeat": {
                "passed": True,
                "f0_vs_orig_f2_max_abs_err": _clean_float(rep_check["f0_vs_orig_f2"]),
                "f1_vs_orig_f2_max_abs_err": _clean_float(rep_check["f1_vs_orig_f2"]),
                "f2_unchanged_max_abs_err": _clean_float(rep_check["f2_unchanged"]),
                "month_unchanged": True,
            },
        },
        "physical_reference_check": phys_info["summary"],
        "finiteness_check": {
            "passed": bool(csv_all_finite),
            "probes_and_physical_all_finite": True,
            "probes_all_finite": True,
            "probes_array_count": len(PROBES_KEYS),
            "physical_all_finite": True,
            "csv_all_finite": bool(csv_all_finite),
            "csv_nonfinite_row_count": int(csv_nonfinite_row_count),
        },
        "scoring_definition": {
            "order": "ensemble_mean_then_score_equal_cells",
            "sd_definition": "population_sd_ddof_0",
            "sd_ratio_definition": "std_pred_over_std_obs_equal_cell_mean",
            "pred_diff_rms_definition": (
                "sqrt_of_mean_squared_diff_pooling_year_season_lead_within_band_on_ensemble"
            ),
        },
        "scientific_disclaimers": dict(SCIENTIFIC_DISCLAIMERS),
    }

    _write_outputs_no_overwrite(out_path, probes, csv_bytes, consistency)
    return consistency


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
        prog="python -B -m ocean_memory.intervene",
        description="Run read-only mechanism hook and input interventions for frozen models B and C.",
    )
    parser.add_argument("--previous", type=Path, required=True, help="Previous audited run directory.")
    parser.add_argument("--data", type=Path, required=True, help="Ocean archive data directory.")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory (must not exist).")
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=4,
        help="CPU thread count for PyTorch inference (default: 4).",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=64,
        help="Inference batch size (default: 64).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_intervene(
            args.previous,
            args.data,
            args.out,
            threads=args.threads,
            batch_size=args.batch_size,
        )
    except Exception as exc:
        msg = str(exc)
        if not msg or "/" in msg or "\\" in msg or _DRIVE_RE.search(msg) is not None:
            msg = type(exc).__name__
        print(f"ocean_memory.intervene failed: {msg}", file=sys.stderr)
        return 1
    print(
        "intervene completed: "
        f"probes={len(report['probes_keys'])} "
        f"max_base_err={report['baseline_check']['max_abs_err_overall']:.3e} "
        f"max_post_hook_err={report['hook_checks']['max_post_hook_baseline_err']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BANDS",
    "CSV_COLUMNS",
    "DEFAULT_SEEDS",
    "PROBES_KEYS",
    "TARGET_MODELS",
    "SmoothConservationTracker",
    "compute_interventions_rows",
    "hook_b_flatwrite",
    "hook_b_nowrite",
    "hook_b_static",
    "load_and_verify_physical",
    "load_eval_predictions",
    "main",
    "predict_with_transform",
    "repeat_last_frame",
    "reverse_first_two_frames",
    "run_intervene",
    "smooth_t300_batch",
    "verify_audit_json",
    "verify_freeze_weights",
]
