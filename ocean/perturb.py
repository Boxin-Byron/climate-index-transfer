"""Post-freeze physical sensitivity and cross-basin counterfactual inference."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

if TYPE_CHECKING:
    import numpy as np

VALID_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu", "S")
REGION_MODELS: Tuple[str, ...] = ("B", "S")
DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)

GODAS_FIRST: int = 2
GODAS_STOP: int = 36
GODAS_YEARS: int = GODAS_STOP - GODAS_FIRST
GODAS_MONTHS_TOTAL: int = 12 * GODAS_STOP + 24
INPUT_MONTHS: int = 3
N_SEASONS: int = 12
N_LEADS: int = 22
GRID_LAT: int = 24
GRID_LON: int = 72
N_CHANNELS: int = 2

PERTURB_DELTA: float = 0.2
TILT_SPLIT_LON: float = 200.0
YEAR_SHIFT: int = 17
BASE_MAX_ABS_TOL: float = 1e-4
TRUTH_MAX_ABS_TOL: float = 1e-5

NPZ_KEYS: Tuple[str, ...] = (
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

BOX_BOUNDS: Dict[str, Tuple[float, float, float, float]] = {
    "S0": (-5.0, 5.0, 190.0, 240.0),
    "H": (-5.0, 5.0, 120.0, 280.0),
    "indian": (-20.0, 20.0, 40.0, 110.0),
    "atlantic": (-20.0, 20.0, 305.0, 345.0),
}

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_hex64(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid 64-hex SHA-256 digest for {label}")
    return value.lower()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _assert_nonempty_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {label}")
    if path.stat().st_size <= 0:
        raise ValueError(f"Required file is empty: {label}")


def _read_json_file(path: Path, label: str) -> Any:
    _assert_nonempty_file(path, label)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to read JSON file {label}: {exc}") from exc
    if not text.strip():
        raise ValueError(f"JSON file is blank: {label}")
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {label}: {exc}") from exc


def _normalize_rel_path(raw: str) -> str:
    norm = raw.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _extract_freeze_digest_claims(
    freeze_obj: Any,
    model: str,
    seed: int,
    target_keys: Set[str],
) -> List[Tuple[str, Any]]:
    claims: List[Tuple[str, Any]] = []

    if isinstance(freeze_obj, dict):
        if "selection_sha256" in freeze_obj and freeze_obj["selection_sha256"] is not None:
            claims.append(("selection.json", freeze_obj["selection_sha256"]))

        refit_block = freeze_obj.get("refit")
        if isinstance(refit_block, dict):
            model_block = refit_block.get(model)
            if isinstance(model_block, dict):
                seed_record = model_block.get(str(seed))
                if seed_record is None and seed in model_block:
                    seed_record = model_block[seed]
                if isinstance(seed_record, dict):
                    default_model_rel = f"refit/{model}/{seed}/model.pt"
                    default_done_rel = f"refit/{model}/{seed}/done.json"
                    if "model_path" in seed_record:
                        raw_mpath = seed_record["model_path"]
                        if (
                            not isinstance(raw_mpath, str)
                            or _normalize_rel_path(raw_mpath) != default_model_rel
                        ):
                            raise ValueError(
                                f"freeze.json refit[{model!r}][{seed}] unexpected model_path: {raw_mpath!r}"
                            )
                    if "model_sha256" in seed_record and seed_record["model_sha256"] is not None:
                        claims.append((default_model_rel, seed_record["model_sha256"]))
                    if "done_path" in seed_record:
                        raw_dpath = seed_record["done_path"]
                        if (
                            not isinstance(raw_dpath, str)
                            or _normalize_rel_path(raw_dpath) != default_done_rel
                        ):
                            raise ValueError(
                                f"freeze.json refit[{model!r}][{seed}] unexpected done_path: {raw_dpath!r}"
                            )
                    if "done_sha256" in seed_record and seed_record["done_sha256"] is not None:
                        claims.append((default_done_rel, seed_record["done_sha256"]))

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            raw_path = node.get("path")
            if not isinstance(raw_path, str):
                raw_path = node.get("file")
            if isinstance(raw_path, str):
                norm_path = _normalize_rel_path(raw_path)
                if norm_path in target_keys:
                    if "sha256" in node and node["sha256"] is not None:
                        claims.append((norm_path, node["sha256"]))
                    if "digest" in node and node["digest"] is not None:
                        claims.append((norm_path, node["digest"]))

            for key, val in node.items():
                if isinstance(key, str):
                    norm_key = _normalize_rel_path(key)
                    if norm_key in target_keys:
                        if isinstance(val, dict):
                            if "sha256" in val and val["sha256"] is not None:
                                claims.append((norm_key, val["sha256"]))
                            if "digest" in val and val["digest"] is not None:
                                claims.append((norm_key, val["digest"]))
                        elif val is not None:
                            claims.append((norm_key, val))
                if isinstance(val, (dict, list)):
                    _walk(val)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    _walk(item)

    _walk(freeze_obj)
    return claims


def verify_prerequisites(root: Path, model: str, seed: int) -> Dict[str, Any]:
    """Verify post-freeze prerequisites, digests, selection, done.json, and eval predictions."""
    import numpy as np

    if not isinstance(model, str) or model not in VALID_MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {VALID_MODELS}")
    if not _is_strict_int(seed):
        raise ValueError(f"seed must be an exact integer, got {seed!r}")

    run_root = Path(root)
    out_npz = run_root / "physical" / model / f"{seed}.npz"
    out_json = run_root / "physical" / model / f"{seed}.json"
    if out_npz.exists() or out_npz.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output: physical/{model}/{seed}.npz")
    if out_json.exists() or out_json.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output: physical/{model}/{seed}.json")

    rel_freeze = "freeze.json"
    rel_selection = "selection.json"
    rel_predictions = "eval/predictions.npz"
    rel_done = f"refit/{model}/{seed}/done.json"
    rel_model_pt = f"refit/{model}/{seed}/model.pt"

    freeze_path = run_root / rel_freeze
    selection_path = run_root / rel_selection
    predictions_path = run_root / rel_predictions
    done_path = run_root / "refit" / model / str(seed) / "done.json"
    model_pt_path = run_root / "refit" / model / str(seed) / "model.pt"

    for path, label in (
        (freeze_path, rel_freeze),
        (selection_path, rel_selection),
        (predictions_path, rel_predictions),
        (done_path, rel_done),
        (model_pt_path, rel_model_pt),
    ):
        _assert_nonempty_file(path, label)

    selection = _read_json_file(selection_path, rel_selection)
    if not isinstance(selection, dict) or not selection:
        raise ValueError("selection.json must be a non-empty JSON object")

    if model == "S" and selection.get("static_required") is not True:
        raise ValueError("Model 'S' requires selection.json['static_required'] is True")

    chosen = selection.get("chosen")
    if not isinstance(chosen, dict) or model not in chosen:
        raise ValueError(f"selection.json missing chosen entry for model {model!r}")
    chosen_entry = chosen[model]
    if not isinstance(chosen_entry, dict):
        raise ValueError(f"selection.json chosen[{model!r}] must be an object")

    chosen_epoch = chosen_entry.get("epoch")
    chosen_step = chosen_entry.get("step")
    if not _is_strict_int(chosen_epoch) or chosen_epoch < 0:
        raise ValueError(f"Invalid integer epoch in selection.json chosen[{model!r}]: {chosen_epoch!r}")
    if not _is_strict_int(chosen_step) or chosen_step < 0:
        raise ValueError(f"Invalid integer step in selection.json chosen[{model!r}]: {chosen_step!r}")

    done = _read_json_file(done_path, rel_done)
    if not isinstance(done, dict):
        raise ValueError(f"{rel_done} must be a JSON object")

    required_done_keys = ("model", "seed", "epoch", "step", "sha256")
    missing_done = [k for k in required_done_keys if k not in done]
    if missing_done:
        raise ValueError(f"{rel_done} missing required keys: {missing_done}")

    if not isinstance(done["model"], str) or done["model"] != model:
        raise ValueError(f"{rel_done} model mismatch: expected {model!r}, got {done['model']!r}")
    if not _is_strict_int(done["seed"]) or done["seed"] != seed:
        raise ValueError(f"{rel_done} seed mismatch: expected {seed}, got {done['seed']!r}")
    if not _is_strict_int(done["epoch"]) or done["epoch"] != chosen_epoch:
        raise ValueError(
            f"{rel_done} epoch mismatch: expected {chosen_epoch}, got {done['epoch']!r}"
        )
    if not _is_strict_int(done["step"]) or done["step"] != chosen_step:
        raise ValueError(
            f"{rel_done} step mismatch: expected {chosen_step}, got {done['step']!r}"
        )

    done_model_sha = _validate_hex64(done["sha256"], f"{rel_done}.sha256")
    actual_model_sha = _sha256_file(model_pt_path)
    if done_model_sha != actual_model_sha:
        raise ValueError(f"SHA-256 mismatch between {rel_done} and {rel_model_pt}")

    actual_selection_sha = _sha256_file(selection_path)
    actual_done_sha = _sha256_file(done_path)
    actual_freeze_sha = _sha256_file(freeze_path)
    actual_predictions_sha = _sha256_file(predictions_path)

    freeze_obj = _read_json_file(freeze_path, rel_freeze)
    if not bool(freeze_obj):
        raise ValueError("freeze.json must be non-empty JSON")

    expected_freeze_targets = {
        rel_selection: actual_selection_sha,
        rel_model_pt: actual_model_sha,
        rel_done: actual_done_sha,
    }
    claims = _extract_freeze_digest_claims(
        freeze_obj, model, seed, set(expected_freeze_targets.keys())
    )
    verified_entries: Set[str] = set()
    for rel_key, raw_digest in claims:
        claimed_sha = _validate_hex64(raw_digest, f"freeze.json[{rel_key}]")
        if claimed_sha != expected_freeze_targets[rel_key]:
            raise ValueError(f"freeze.json SHA-256 mismatch for {rel_key}")
        verified_entries.add(rel_key)

    try:
        npz_ctx = np.load(predictions_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Failed to load {rel_predictions} without pickle: {exc}") from exc

    with npz_ctx as npz:
        files = set(npz.files)
        if "truth" not in files:
            raise ValueError(f"{rel_predictions} missing required 'truth' array")
        if model not in files:
            raise ValueError(f"{rel_predictions} missing required {model!r} array")

        eval_truth = np.asarray(npz["truth"])
        if eval_truth.dtype == np.bool_ or not (
            np.issubdtype(eval_truth.dtype, np.floating)
            or np.issubdtype(eval_truth.dtype, np.integer)
        ):
            raise ValueError(
                f"{rel_predictions} 'truth' must have real numeric dtype, got {eval_truth.dtype}"
            )
        if eval_truth.shape != (GODAS_YEARS, N_SEASONS, N_LEADS):
            raise ValueError(
                f"{rel_predictions} 'truth' shape mismatch: expected "
                f"{(GODAS_YEARS, N_SEASONS, N_LEADS)}, got {eval_truth.shape}"
            )
        if not np.all(np.isfinite(eval_truth)):
            raise ValueError(f"{rel_predictions} 'truth' contains non-finite values")
        eval_truth = np.ascontiguousarray(eval_truth)

        if "seeds" in files:
            seeds_arr = np.asarray(npz["seeds"])
            if seeds_arr.ndim != 1 or seeds_arr.size == 0:
                raise ValueError(f"{rel_predictions} 'seeds' must be a non-empty 1D array")
            if seeds_arr.dtype == np.bool_ or not np.issubdtype(seeds_arr.dtype, np.integer):
                raise ValueError(f"{rel_predictions} 'seeds' must have integer dtype, got {seeds_arr.dtype}")
            seed_list = [int(s) for s in seeds_arr.tolist()]
            if len(set(seed_list)) != len(seed_list):
                raise ValueError(f"{rel_predictions} 'seeds' contains duplicate entries")
        else:
            seed_list = list(DEFAULT_SEEDS)

        model_preds = np.asarray(npz[model])
        if model_preds.dtype == np.bool_ or not (
            np.issubdtype(model_preds.dtype, np.floating)
            or np.issubdtype(model_preds.dtype, np.integer)
        ):
            raise ValueError(
                f"{rel_predictions} {model!r} must have real numeric dtype, got {model_preds.dtype}"
            )
        expected_pred_shape = (len(seed_list), GODAS_YEARS, N_SEASONS, N_LEADS)
        if model_preds.shape != expected_pred_shape:
            raise ValueError(
                f"{rel_predictions} {model!r} shape mismatch: expected "
                f"{expected_pred_shape}, got {model_preds.shape}"
            )
        if seed not in seed_list:
            raise ValueError(f"Seed {seed} not present in {rel_predictions} seed order {seed_list}")
        seed_idx = seed_list.index(seed)
        eval_base = np.ascontiguousarray(model_preds[seed_idx])
        if not np.all(np.isfinite(eval_base)):
            raise ValueError(f"{rel_predictions} {model!r}[seed={seed}] contains non-finite values")

    return {
        "model": model,
        "seed": int(seed),
        "epoch": int(chosen_epoch),
        "step": int(chosen_step),
        "model_pt_path": model_pt_path,
        "out_npz": out_npz,
        "out_json": out_json,
        "eval_truth": eval_truth,
        "eval_base": eval_base,
        "freeze_verified_entries": sorted(verified_entries),
        "digests": {
            "freeze_json": actual_freeze_sha,
            "selection_json": actual_selection_sha,
            "eval_predictions_npz": actual_predictions_sha,
            "refit_done_json": actual_done_sha,
            "refit_model_pt": actual_model_sha,
        },
    }


def normalize_lon(lon: Any) -> np.ndarray:
    """Normalize longitude coordinates in degrees to [0, 360)."""
    import numpy as np

    lon_arr = np.asarray(lon, dtype=np.float64)
    if lon_arr.ndim != 1 or lon_arr.size == 0 or not np.all(np.isfinite(lon_arr)):
        raise ValueError("lon must be a finite 1D array")
    lon_360 = np.mod(lon_arr, 360.0)
    lon_360 = np.where(lon_360 >= 360.0, 0.0, lon_360)
    return np.ascontiguousarray(lon_360, dtype=np.float64)


def make_box_mask(
    lat: Any,
    lon: Any,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> np.ndarray:
    """Build inclusive grid-center boolean mask [n_lat, n_lon] using [0, 360) longitudes."""
    import numpy as np

    lat_arr = np.asarray(lat, dtype=np.float64)
    if lat_arr.ndim != 1 or lat_arr.size == 0 or not np.all(np.isfinite(lat_arr)):
        raise ValueError("lat must be a finite 1D array")
    lon_360 = normalize_lon(lon)

    if lat_min > lat_max:
        raise ValueError(f"Invalid latitude bounds: [{lat_min}, {lat_max}]")
    if not (0.0 <= lon_min <= lon_max < 360.0):
        raise ValueError(f"Invalid longitude bounds in [0, 360): [{lon_min}, {lon_max}]")

    lat_mask = (lat_arr >= float(lat_min)) & (lat_arr <= float(lat_max))
    lon_mask = (lon_360 >= float(lon_min)) & (lon_360 <= float(lon_max))
    return np.ascontiguousarray(lat_mask[:, None] & lon_mask[None, :], dtype=bool)


def normalized_area_weights(lat: Any, mask: Any) -> np.ndarray:
    """Compute cos(lat) weights normalized to sum to 1 over mask and 0 outside."""
    import numpy as np

    lat_arr = np.asarray(lat, dtype=np.float64)
    mask_b = np.asarray(mask, dtype=bool)
    if lat_arr.ndim != 1 or mask_b.ndim != 2 or mask_b.shape[0] != lat_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes for lat {lat_arr.shape} and mask {mask_b.shape}"
        )
    if not np.all(np.isfinite(lat_arr)):
        raise ValueError("lat contains non-finite values")
    cos_lat = np.cos(np.deg2rad(lat_arr))
    if np.any(cos_lat <= 0.0):
        raise ValueError("cos(lat) must be strictly positive on the model grid")

    raw_w = np.where(mask_b, cos_lat[:, None], 0.0)
    total = float(np.sum(raw_w))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Mask contains no valid ocean cells with positive area weight")
    return np.ascontiguousarray(raw_w / total, dtype=np.float64)


def build_spatial_masks(lat: Any, lon: Any, wet: Any) -> Dict[str, Any]:
    """Construct spatial box masks, channel-specific wet masks, normalized weights, and metadata."""
    import numpy as np

    wet_arr = np.asarray(wet, dtype=bool)
    if wet_arr.ndim == 4:
        if wet_arr.shape[0] != 1:
            raise ValueError(f"Expected single-member wet mask, got shape {wet_arr.shape}")
        wet_single = wet_arr[0]
    elif wet_arr.ndim == 3:
        wet_single = wet_arr
    else:
        raise ValueError(f"Expected wet mask shape [1, 2, H, W] or [2, H, W], got {wet_arr.shape}")

    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_360 = normalize_lon(lon)
    if wet_single.shape != (N_CHANNELS, lat_arr.size, lon_360.size):
        raise ValueError(
            f"wet shape {wet_single.shape} incompatible with grid ({lat_arr.size}, {lon_360.size})"
        )

    wet_sst = np.ascontiguousarray(wet_single[0], dtype=bool)
    wet_t300 = np.ascontiguousarray(wet_single[1], dtype=bool)
    cos_lat = np.cos(np.deg2rad(lat_arr))

    boxes = {
        name: make_box_mask(lat_arr, lon_360, *bounds)
        for name, bounds in BOX_BOUNDS.items()
    }

    s0_wet = boxes["S0"] & wet_sst
    h_wet = boxes["H"] & wet_t300
    indian_wet_sst = boxes["indian"] & wet_sst
    indian_wet_t300 = boxes["indian"] & wet_t300
    atlantic_wet_sst = boxes["atlantic"] & wet_sst
    atlantic_wet_t300 = boxes["atlantic"] & wet_t300

    if not np.any(s0_wet):
        raise ValueError("S0 box contains zero wet SSTa cells")
    if not np.any(h_wet):
        raise ValueError("H box contains zero wet T300a cells")
    if not np.any(indian_wet_sst | indian_wet_t300):
        raise ValueError("Indian Ocean box contains zero wet cells")
    if not np.any(atlantic_wet_sst | atlantic_wet_t300):
        raise ValueError("Atlantic Ocean box contains zero wet cells")

    s0_weights = normalized_area_weights(lat_arr, s0_wet)
    h_weights = normalized_area_weights(lat_arr, h_wet)

    summary = {
        "S0": {
            "lat_range": [float(BOX_BOUNDS["S0"][0]), float(BOX_BOUNDS["S0"][1])],
            "lon_range": [float(BOX_BOUNDS["S0"][2]), float(BOX_BOUNDS["S0"][3])],
            "channel": "sst",
            "box_cells": int(np.count_nonzero(boxes["S0"])),
            "wet_cells": int(np.count_nonzero(s0_wet)),
            "area_weight_sum": float(np.sum(np.where(s0_wet, cos_lat[:, None], 0.0))),
        },
        "H": {
            "lat_range": [float(BOX_BOUNDS["H"][0]), float(BOX_BOUNDS["H"][1])],
            "lon_range": [float(BOX_BOUNDS["H"][2]), float(BOX_BOUNDS["H"][3])],
            "channel": "t300",
            "box_cells": int(np.count_nonzero(boxes["H"])),
            "wet_cells": int(np.count_nonzero(h_wet)),
            "area_weight_sum": float(np.sum(np.where(h_wet, cos_lat[:, None], 0.0))),
        },
        "indian": {
            "lat_range": [float(BOX_BOUNDS["indian"][0]), float(BOX_BOUNDS["indian"][1])],
            "lon_range": [float(BOX_BOUNDS["indian"][2]), float(BOX_BOUNDS["indian"][3])],
            "channels": ["sst", "t300"],
            "box_cells": int(np.count_nonzero(boxes["indian"])),
            "wet_sst_cells": int(np.count_nonzero(indian_wet_sst)),
            "wet_t300_cells": int(np.count_nonzero(indian_wet_t300)),
        },
        "atlantic": {
            "lat_range": [float(BOX_BOUNDS["atlantic"][0]), float(BOX_BOUNDS["atlantic"][1])],
            "lon_range": [float(BOX_BOUNDS["atlantic"][2]), float(BOX_BOUNDS["atlantic"][3])],
            "channels": ["sst", "t300"],
            "box_cells": int(np.count_nonzero(boxes["atlantic"])),
            "wet_sst_cells": int(np.count_nonzero(atlantic_wet_sst)),
            "wet_t300_cells": int(np.count_nonzero(atlantic_wet_t300)),
        },
    }

    return {
        "boxes": boxes,
        "wet_sst": wet_sst,
        "wet_t300": wet_t300,
        "s0_wet": s0_wet,
        "h_wet": h_wet,
        "s0_weights": s0_weights,
        "h_weights": h_weights,
        "summary": summary,
    }


def build_perturbation_patterns(
    lat: Any,
    lon: Any,
    wet_t300: Any,
    delta: float = PERTURB_DELTA,
) -> Dict[str, Any]:
    """Construct unit heat and zero-mean unit-RMS tilt T300a perturbation patterns."""
    import numpy as np

    if not isinstance(delta, (int, float)) or isinstance(delta, bool) or not math.isfinite(delta) or delta <= 0.0:
        raise ValueError(f"delta must be a positive finite number, got {delta!r}")
    delta_f = float(delta)

    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_360 = normalize_lon(lon)
    wet_t300_b = np.asarray(wet_t300, dtype=bool)
    if wet_t300_b.shape != (lat_arr.size, lon_360.size):
        raise ValueError(
            f"wet_t300 shape {wet_t300_b.shape} incompatible with grid ({lat_arr.size}, {lon_360.size})"
        )

    h_box = make_box_mask(lat_arr, lon_360, *BOX_BOUNDS["H"])
    h_wet = h_box & wet_t300_b
    if not np.any(h_wet):
        raise ValueError("H box contains zero wet T300a cells")

    wn = normalized_area_weights(lat_arr, h_wet)
    heat_unit = np.where(h_wet, 1.0, 0.0)

    west_wet = h_wet & (lon_360[None, :] < TILT_SPLIT_LON)
    east_wet = h_wet & (lon_360[None, :] >= TILT_SPLIT_LON)
    if not np.any(west_wet) or not np.any(east_wet):
        raise ValueError(
            f"Tilt perturbation requires non-empty west (<{TILT_SPLIT_LON}) and east (>={TILT_SPLIT_LON}) "
            f"wet T300a sets; got west={int(np.count_nonzero(west_wet))}, east={int(np.count_nonzero(east_wet))}"
        )

    raw_tilt = np.where(west_wet, 1.0, np.where(east_wet, -1.0, 0.0))
    raw_mean = float(np.sum(wn * raw_tilt))
    centered = np.where(h_wet, raw_tilt - raw_mean, 0.0)
    centered_rms = float(np.sqrt(np.sum(wn * centered * centered)))
    if not math.isfinite(centered_rms) or centered_rms <= 0.0:
        raise ValueError("Degenerate zero-RMS tilt perturbation pattern")
    tilt_unit = np.where(h_wet, centered / centered_rms, 0.0)

    def _stats(pat: np.ndarray) -> Tuple[float, float, int, int]:
        pat_f64 = pat.astype(np.float64, copy=False)
        w_mean = float(np.sum(wn * pat_f64))
        w_rms = float(np.sqrt(np.sum(wn * pat_f64 * pat_f64)))
        outside_nz = int(np.count_nonzero(pat_f64[~h_wet] != 0.0))
        dry_nz = int(np.count_nonzero(pat_f64[~wet_t300_b] != 0.0))
        return w_mean, w_rms, outside_nz, dry_nz

    heat_mean, heat_rms, heat_out_nz, heat_dry_nz = _stats(heat_unit)
    heat_plus_f32 = (delta_f * heat_unit).astype(np.float32)
    heat_minus_f32 = (-delta_f * heat_unit).astype(np.float32)
    hp_mean, hp_rms, hp_out_nz, hp_dry_nz = _stats(heat_plus_f32)
    hm_mean, hm_rms, hm_out_nz, hm_dry_nz = _stats(heat_minus_f32)

    tilt_mean, tilt_rms, tilt_out_nz, tilt_dry_nz = _stats(tilt_unit)
    tilt_plus_f32 = (delta_f * tilt_unit).astype(np.float32)
    tilt_minus_f32 = (-delta_f * tilt_unit).astype(np.float32)
    tp_mean, tp_rms, tp_out_nz, tp_dry_nz = _stats(tilt_plus_f32)
    tm_mean, tm_rms, tm_out_nz, tm_dry_nz = _stats(tilt_minus_f32)

    west_vals = tilt_unit[west_wet]
    east_vals = tilt_unit[east_wet]
    west_all_pos = bool(np.all(west_vals > 0.0))
    east_all_neg = bool(np.all(east_vals < 0.0))

    if heat_out_nz != 0 or heat_dry_nz != 0 or hp_out_nz != 0 or hp_dry_nz != 0 or hm_out_nz != 0 or hm_dry_nz != 0:
        raise ValueError("Heat perturbation leaked outside wet H cells")
    if tilt_out_nz != 0 or tilt_dry_nz != 0 or tp_out_nz != 0 or tp_dry_nz != 0 or tm_out_nz != 0 or tm_dry_nz != 0:
        raise ValueError("Tilt perturbation leaked outside wet H cells")
    if not (west_all_pos and east_all_neg):
        raise ValueError("Tilt perturbation sign convention violated")

    summary = {
        "delta": delta_f,
        "tilt_split_lon": TILT_SPLIT_LON,
        "heat": {
            "wet_cells": int(np.count_nonzero(h_wet)),
            "unit_weighted_mean": heat_mean,
            "unit_weighted_rms": heat_rms,
            "applied_plus_weighted_mean": hp_mean,
            "applied_plus_weighted_rms": hp_rms,
            "applied_minus_weighted_mean": hm_mean,
            "applied_minus_weighted_rms": hm_rms,
            "outside_nonzero_count": int(max(heat_out_nz, hp_out_nz, hm_out_nz)),
            "dry_nonzero_count": int(max(heat_dry_nz, hp_dry_nz, hm_dry_nz)),
        },
        "tilt": {
            "wet_cells": int(np.count_nonzero(h_wet)),
            "west_wet_cells": int(np.count_nonzero(west_wet)),
            "east_wet_cells": int(np.count_nonzero(east_wet)),
            "west_all_positive": west_all_pos,
            "east_all_negative": east_all_neg,
            "west_min": float(np.min(west_vals)),
            "east_max": float(np.max(east_vals)),
            "unit_weighted_mean": tilt_mean,
            "unit_weighted_rms": tilt_rms,
            "applied_plus_weighted_mean": tp_mean,
            "applied_plus_weighted_rms": tp_rms,
            "applied_minus_weighted_mean": tm_mean,
            "applied_minus_weighted_rms": tm_rms,
            "outside_nonzero_count": int(max(tilt_out_nz, tp_out_nz, tm_out_nz)),
            "dry_nonzero_count": int(max(tilt_dry_nz, tp_dry_nz, tm_dry_nz)),
        },
    }

    return {
        "h_wet": np.ascontiguousarray(h_wet, dtype=bool),
        "weights": wn,
        "heat_unit": np.ascontiguousarray(heat_unit, dtype=np.float64),
        "tilt_unit": np.ascontiguousarray(tilt_unit, dtype=np.float64),
        "summary": summary,
    }


def apply_t300_perturbation(
    x: Any,
    pattern: Any,
    delta: float,
) -> np.ndarray:
    """Add identical delta * pattern across all frames of channel 1 (T300a) only."""
    import numpy as np

    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 5 or x_arr.shape[2] != N_CHANNELS:
        raise ValueError(f"Expected x shape [b, T, 2, H, W], got {x_arr.shape}")
    pat_arr = np.asarray(pattern, dtype=np.float64)
    if pat_arr.shape != x_arr.shape[3:]:
        raise ValueError(f"Pattern shape {pat_arr.shape} does not match spatial grid {x_arr.shape[3:]}")
    if not math.isfinite(float(delta)):
        raise ValueError(f"delta must be finite, got {delta!r}")

    scaled = np.ascontiguousarray((float(delta) * pat_arr).astype(np.float32))
    out = np.array(x_arr, dtype=np.float32, copy=True, order="C")
    out[:, :, 1, :, :] += scaled[None, None, :, :]
    return out


def compute_hydrographic_proxies(
    archive: Any,
    issues: Any,
    batch_fn: Callable[..., Tuple[Any, Any, Any, Any, Any]],
    cube_fn: Callable[[Any, Any], Any],
    s0_weights: Any,
    h_weights: Any,
    *,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute final-frame S0 and H proxies per issue and scatter to [year, season, lead]."""
    import numpy as np

    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    w_s0 = np.asarray(s0_weights, dtype=np.float64)
    w_h = np.asarray(h_weights, dtype=np.float64)
    n_issues = int(issues.member.shape[0])
    all_idx = np.arange(n_issues, dtype=np.int64)

    s0_issue = np.empty((n_issues,), dtype=np.float32)
    h_issue = np.empty((n_issues,), dtype=np.float32)

    for start in range(0, n_issues, batch_size):
        stop = min(start + batch_size, n_issues)
        idx = all_idx[start:stop]
        x, _month, _wet, _y, _valid = batch_fn(archive, issues, idx)
        x_last = np.asarray(x[:, -1], dtype=np.float64)
        if not np.all(np.isfinite(x_last)):
            raise ValueError("Non-finite input values encountered while computing S0/H proxies")
        s0_b = np.einsum("bhw,hw->b", x_last[:, 0], w_s0)
        h_b = np.einsum("bhw,hw->b", x_last[:, 1], w_h)
        s0_issue[start:stop] = s0_b.astype(np.float32, copy=False)
        h_issue[start:stop] = h_b.astype(np.float32, copy=False)

    s0_broadcast = np.broadcast_to(s0_issue[:, None], (n_issues, N_LEADS))
    h_broadcast = np.broadcast_to(h_issue[:, None], (n_issues, N_LEADS))
    s0_cube = np.ascontiguousarray(cube_fn(issues, s0_broadcast), dtype=np.float32)
    h_cube = np.ascontiguousarray(cube_fn(issues, h_broadcast), dtype=np.float32)

    if not np.all(np.isfinite(s0_cube)) or not np.all(np.isfinite(h_cube)):
        raise ValueError("Non-finite values in scattered S0 or H cube")
    return s0_cube, h_cube


def build_issue_table(issues: Any) -> np.ndarray:
    """Build single-member int64 [n_years, 12, 22] lookup table mapping target cells to issue indices."""
    import numpy as np

    member = np.asarray(issues.member)
    origin = np.asarray(issues.origin)
    row = np.asarray(issues.row)
    season = np.asarray(issues.season)
    valid = np.asarray(issues.valid)

    if member.ndim != 1 or member.size == 0:
        raise ValueError("issues.member must be a non-empty 1D array")
    if np.unique(member).size != 1:
        raise ValueError("build_issue_table requires single-member issues")

    n_issues = int(member.shape[0])
    n_years = int(issues.stop - issues.first)
    if n_years <= 0:
        raise ValueError(f"Invalid issues year span: first={issues.first}, stop={issues.stop}")

    if (
        origin.shape != (n_issues,)
        or row.shape != (n_issues, N_LEADS)
        or season.shape != (n_issues, N_LEADS)
        or valid.shape != (n_issues, N_LEADS)
        or valid.dtype != np.bool_
    ):
        raise ValueError("Inconsistent Issues array shapes or valid dtype")

    issue_idx, lead_idx = np.nonzero(valid)
    if issue_idx.size == 0:
        raise ValueError("issues contains no valid targets")

    years = row[issue_idx, lead_idx] - int(issues.first)
    seasons = season[issue_idx, lead_idx]
    if (
        int(years.min()) < 0
        or int(years.max()) >= n_years
        or int(seasons.min()) < 0
        or int(seasons.max()) >= N_SEASONS
    ):
        raise ValueError("Valid issue coordinates fall outside [n_years, 12, 22] bounds")

    counts = np.zeros((n_years, N_SEASONS, N_LEADS), dtype=np.int64)
    np.add.at(counts, (years, seasons, lead_idx), 1)
    if np.any(counts > 1):
        raise ValueError("Duplicate target cell coverage in issues")
    if np.any(counts == 0):
        raise ValueError("Missing target cell coverage in issues")

    table = np.full((n_years, N_SEASONS, N_LEADS), -1, dtype=np.int64)
    table[years, seasons, lead_idx] = issue_idx.astype(np.int64, copy=False)
    return np.ascontiguousarray(table, dtype=np.int64)


def build_donor_pairs(
    issues: Any,
    year_shift: int = YEAR_SHIFT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pair target cell (i, k, l) with donor year (i + year_shift) % n_years and deduplicate pairs."""
    import numpy as np

    if not _is_strict_int(year_shift):
        raise ValueError(f"year_shift must be an exact integer, got {year_shift!r}")

    issue_table = build_issue_table(issues)
    n_years = int(issue_table.shape[0])
    if year_shift % n_years == 0:
        raise ValueError(f"year_shift={year_shift} yields self-pairing for n_years={n_years}")

    donor_years = (np.arange(n_years, dtype=np.int64) + int(year_shift)) % n_years
    donor_table = np.ascontiguousarray(issue_table[donor_years], dtype=np.int64)

    if not np.all(issue_table != donor_table):
        raise ValueError("Self-pairing detected between source and donor issue tables")

    origins = np.asarray(issues.origin, dtype=np.int64)
    if not np.all((origins[issue_table] % 12) == (origins[donor_table] % 12)):
        raise ValueError("Donor pairing failed to preserve calendar month phase")

    flat_pairs = np.stack([issue_table.ravel(), donor_table.ravel()], axis=1)
    unique_pairs, inverse_flat = np.unique(flat_pairs, axis=0, return_inverse=True)
    unique_pairs = np.ascontiguousarray(unique_pairs, dtype=np.int64)
    inverse_cube = np.ascontiguousarray(
        inverse_flat.reshape(n_years, N_SEASONS, N_LEADS), dtype=np.int64
    )
    return issue_table, donor_table, unique_pairs, inverse_cube


def swap_basin_fields(
    x_src: Any,
    x_don: Any,
    wet_src: Any,
    basin_box: Any,
) -> np.ndarray:
    """Replace all frames of both channels inside basin_box wet cells with donor fields."""
    import numpy as np

    src_arr = np.asarray(x_src, dtype=np.float32)
    don_arr = np.asarray(x_don, dtype=np.float32)
    wet_arr = np.asarray(wet_src, dtype=bool)
    box_arr = np.asarray(basin_box, dtype=bool)

    if src_arr.ndim != 5 or src_arr.shape != don_arr.shape:
        raise ValueError(f"Source/donor shape mismatch: {src_arr.shape} vs {don_arr.shape}")
    b, _t, c, h, w = src_arr.shape
    if wet_arr.shape != (b, c, h, w):
        raise ValueError(f"wet_src shape {wet_arr.shape} incompatible with x_src {src_arr.shape}")
    if box_arr.shape != (h, w):
        raise ValueError(f"basin_box shape {box_arr.shape} incompatible with grid {(h, w)}")

    swap_mask = wet_arr & box_arr[None, None, :, :]
    swapped = np.where(swap_mask[:, None, :, :, :], don_arr, src_arr)
    return np.ascontiguousarray(swapped, dtype=np.float32)


def _scalar_exp_array(arr: Any) -> np.ndarray:
    """Compute elementwise float64 exp via scalar math.exp.

    Avoids NumPy 1.21.5 short-array np.exp interacting with MKL AVX512 state
    and corrupting a subsequent first-call torch.fft.rfft2 on CPU (PyTorch 2.6).
    """
    import numpy as np

    a = np.asarray(arr, dtype=np.float64)
    return np.fromiter(
        (math.exp(float(v)) for v in a.flat), dtype=np.float64, count=a.size
    ).reshape(a.shape)


class RegionWeightsAccumulator:
    """Streaming scalar aggregation-collapse diagnostics for B/S region_weights."""

    def __init__(self) -> None:
        self._n_samples: int = 0
        self._n_frames: Optional[int] = None
        self._n_groups: Optional[int] = None
        self._n_cells: Optional[int] = None
        self._n_valid_cells: Optional[int] = None
        self._n_valid_max: int = 0

        self._total_bt: int = 0
        self._gather_cos_sum: float = 0.0
        self._gather_cos_max_sum: float = 0.0
        self._write_cos_sum: float = 0.0

        self._gather_entropy_sum: float = 0.0
        self._gather_entropy_norm_sum: float = 0.0
        self._gather_eff_cells_ratio_sum: float = 0.0

        self._write_group_entropy_sum: float = 0.0
        self._write_cov_entropy_sum: float = 0.0
        self._write_eff_groups_sum: float = 0.0

        self._gather_sum_max_abs_err: float = 0.0
        self._write_sum_max_abs_err: float = 0.0
        self._dry_max_abs: float = 0.0

        self._sum_gather: Optional[np.ndarray] = None
        self._sum_unit_gather: Optional[np.ndarray] = None

    def update(self, gather: Any, write: Any, wet: Any) -> None:
        import numpy as np

        g = np.asarray(gather, dtype=np.float64)
        w = np.asarray(write, dtype=np.float64)
        if g.ndim != 5 or w.ndim != 5 or g.shape != w.shape:
            raise ValueError(
                f"gather and write must be 5D with matching shapes, got {g.shape} and {w.shape}"
            )
        b, t, k, h, lon_n = g.shape
        if b < 1 or t < 1 or k < 2:
            raise ValueError(f"Invalid region_weights shape {g.shape}; require b>=1, T>=1, K>=2")

        if not np.all(np.isfinite(g)) or not np.all(np.isfinite(w)):
            raise ValueError("region_weights contains non-finite values")
        if np.any(g < 0.0) or np.any(w < 0.0):
            raise ValueError("region_weights contains negative values")

        wet_arr = np.asarray(wet, dtype=bool)
        if wet_arr.ndim == 4 and wet_arr.shape == (b, N_CHANNELS, h, lon_n):
            wet_any = wet_arr[:, 0] | wet_arr[:, 1]
        elif wet_arr.ndim == 3 and wet_arr.shape == (b, h, lon_n):
            wet_any = wet_arr
        else:
            raise ValueError(
                f"wet shape {wet_arr.shape} incompatible with region_weights {(b, t, k, h, lon_n)}"
            )

        m = h * lon_n
        wet_flat = wet_any.reshape(b, m)
        n_valid_b = np.count_nonzero(wet_flat, axis=-1)
        if np.any(n_valid_b < 2):
            raise ValueError("Each sample must have at least 2 valid wet cells for region diagnostics")

        if self._n_frames is None:
            self._n_frames = int(t)
            self._n_groups = int(k)
            self._n_cells = int(m)
            self._n_valid_cells = int(n_valid_b[0])
            self._sum_gather = np.zeros((t, k, m), dtype=np.float64)
            self._sum_unit_gather = np.zeros((t, k, m), dtype=np.float64)
        else:
            if (t, k, m) != (self._n_frames, self._n_groups, self._n_cells):
                raise ValueError(
                    f"Inconsistent region_weights trailing shape {(t, k, m)} vs "
                    f"{(self._n_frames, self._n_groups, self._n_cells)}"
                )

        g_flat = g.reshape(b, t, k, m)
        w_flat = w.reshape(b, t, k, m)

        # Dry-cell check across all cells outside wet_any
        dry_flat = ~wet_flat
        if np.any(dry_flat):
            dry_bcast = np.broadcast_to(dry_flat[:, None, None, :], (b, t, k, m))
            dry_err = max(
                float(np.max(np.abs(g_flat[dry_bcast]))),
                float(np.max(np.abs(w_flat[dry_bcast]))),
            )
            if dry_err > self._dry_max_abs:
                self._dry_max_abs = dry_err

        # Normalization checks
        g_sum_err = float(np.max(np.abs(np.sum(g_flat, axis=-1) - 1.0)))
        if g_sum_err > self._gather_sum_max_abs_err:
            self._gather_sum_max_abs_err = g_sum_err

        w_sum_k = np.sum(w_flat, axis=2)  # [b, T, M]
        wet_btm = np.broadcast_to(wet_flat[:, None, :], (b, t, m))
        w_sum_err = float(np.max(np.abs(w_sum_k[wet_btm] - 1.0)))
        if w_sum_err > self._write_sum_max_abs_err:
            self._write_sum_max_abs_err = w_sum_err

        # Valid-masked vectors re-normalized in float64 strictly for similarity & entropy statistics
        # (raw dry/normalization error metrics above remain untouched).
        wet_mask_f = wet_flat[:, None, None, :].astype(np.float64)
        g_valid = g_flat * wet_mask_f
        w_valid = w_flat * wet_mask_f

        g_sum = np.sum(g_valid, axis=-1, keepdims=True)
        g_valid = np.divide(g_valid, g_sum, out=np.zeros_like(g_valid), where=g_sum > 0.0)

        w_sum = np.sum(w_valid, axis=2, keepdims=True)
        w_valid = np.divide(w_valid, w_sum, out=np.zeros_like(w_valid), where=w_sum > 0.0)

        # Pairwise cosine similarities between groups k < k'
        iu, ju = np.triu_indices(k, k=1)

        g_norms = np.linalg.norm(g_valid, axis=-1, keepdims=True)
        g_unit = np.divide(g_valid, g_norms, out=np.zeros_like(g_valid), where=g_norms > 0.0)
        g_gram = np.clip(np.einsum("btkm,btlm->btkl", g_unit, g_unit), -1.0, 1.0)
        g_off = g_gram[:, :, iu, ju]  # [b, T, P]
        self._gather_cos_sum += float(np.sum(np.mean(g_off, axis=-1)))
        self._gather_cos_max_sum += float(np.sum(np.max(g_off, axis=-1)))

        w_norms = np.linalg.norm(w_valid, axis=-1, keepdims=True)
        w_unit = np.divide(w_valid, w_norms, out=np.zeros_like(w_valid), where=w_norms > 0.0)
        w_gram = np.clip(np.einsum("btkm,btlm->btkl", w_unit, w_unit), -1.0, 1.0)
        w_off = w_gram[:, :, iu, ju]
        self._write_cos_sum += float(np.sum(np.mean(w_off, axis=-1)))

        # Gather spatial entropy and effective cells ratio
        g_pos = g_valid > 0.0
        g_log = np.zeros_like(g_valid)
        g_log[g_pos] = np.log(g_valid[g_pos])
        n_valid_f = n_valid_b.astype(np.float64)
        log_n_valid = np.log(n_valid_f)[:, None, None]
        h_spatial = np.clip(-np.sum(g_valid * g_log, axis=-1), 0.0, log_n_valid)  # [b, T, K]
        self._gather_entropy_sum += float(np.sum(h_spatial))
        self._gather_entropy_norm_sum += float(
            np.sum(np.clip(h_spatial / log_n_valid, 0.0, 1.0))
        )
        self._gather_eff_cells_ratio_sum += float(
            np.sum(np.clip(_scalar_exp_array(h_spatial) / n_valid_f[:, None, None], 0.0, 1.0))
        )

        # Write group entropy per valid cell over groups K
        w_pos = w_valid > 0.0
        w_log = np.zeros_like(w_valid)
        w_log[w_pos] = np.log(w_valid[w_pos])
        log_k = math.log(float(k))
        h_cell = np.clip(-np.sum(w_valid * w_log, axis=2), 0.0, log_k)  # [b, T, M]
        h_cell_bt = np.sum(h_cell * wet_flat[:, None, :], axis=-1) / n_valid_f[:, None]
        self._write_group_entropy_sum += float(np.sum(h_cell_bt))

        # Write coverage entropy over per-group spatial mean shares (re-normalized in float64)
        p_raw = np.sum(w_valid, axis=-1)  # [b, T, K]
        p_sum = np.sum(p_raw, axis=-1, keepdims=True)
        p_k = np.divide(p_raw, p_sum, out=np.zeros_like(p_raw), where=p_sum > 0.0)
        p_pos = p_k > 0.0
        p_log = np.zeros_like(p_k)
        p_log[p_pos] = np.log(p_k[p_pos])
        h_cov = np.clip(-np.sum(p_k * p_log, axis=-1), 0.0, log_k)  # [b, T]
        self._write_cov_entropy_sum += float(np.sum(h_cov))
        self._write_eff_groups_sum += float(
            np.sum(np.clip(_scalar_exp_array(h_cov), 1.0, float(k)))
        )

        # Streaming sums for sample-to-dataset-mean cosine
        assert self._sum_gather is not None and self._sum_unit_gather is not None
        self._sum_gather += np.sum(g_valid, axis=0)
        self._sum_unit_gather += np.sum(g_unit, axis=0)

        n_valid_batch_max = int(np.max(n_valid_b))
        if n_valid_batch_max > self._n_valid_max:
            self._n_valid_max = n_valid_batch_max
        self._n_samples += int(b)
        self._total_bt += int(b * t)

    def finalize(self) -> Dict[str, Any]:
        import numpy as np

        if (
            self._n_samples == 0
            or self._total_bt == 0
            or self._n_frames is None
            or self._n_groups is None
            or self._n_valid_cells is None
            or self._n_valid_max < 2
            or self._sum_gather is None
            or self._sum_unit_gather is None
        ):
            raise ValueError("Cannot finalize RegionWeightsAccumulator with zero samples")

        bt = float(self._total_bt)
        btk = float(self._total_bt * self._n_groups)
        n_groups_f = float(self._n_groups)
        log_k = math.log(n_groups_f)
        log_n_valid_max = math.log(float(self._n_valid_max))

        mean_gather = self._sum_gather / float(self._n_samples)
        mean_unit = self._sum_unit_gather / float(self._n_samples)
        mu_norm = np.linalg.norm(mean_gather, axis=-1, keepdims=True)
        mu_unit = np.divide(
            mean_gather, mu_norm, out=np.zeros_like(mean_gather), where=mu_norm > 0.0
        )
        sample_to_mean_cos = np.clip(np.sum(mean_unit * mu_unit, axis=-1), -1.0, 1.0)

        gather_ent_mean = float(np.clip(self._gather_entropy_sum / btk, 0.0, log_n_valid_max))
        gather_ent_norm_mean = float(np.clip(self._gather_entropy_norm_sum / btk, 0.0, 1.0))
        gather_eff_cells_ratio_mean = float(
            np.clip(self._gather_eff_cells_ratio_sum / btk, 0.0, 1.0)
        )
        write_group_ent_mean = float(np.clip(self._write_group_entropy_sum / bt, 0.0, log_k))
        write_cov_ent_mean = float(np.clip(self._write_cov_entropy_sum / bt, 0.0, log_k))
        write_group_ent_norm_mean = float(np.clip(write_group_ent_mean / log_k, 0.0, 1.0))
        write_cov_ent_norm_mean = float(np.clip(write_cov_ent_mean / log_k, 0.0, 1.0))
        write_eff_groups_mean = float(
            np.clip(self._write_eff_groups_sum / bt, 1.0, n_groups_f)
        )

        result: Dict[str, Any] = {
            "n_samples": int(self._n_samples),
            "n_frames": int(self._n_frames),
            "n_groups": int(self._n_groups),
            "n_valid_cells": int(self._n_valid_cells),
            "gather_pairwise_cosine_mean": float(np.clip(self._gather_cos_sum / bt, -1.0, 1.0)),
            "gather_pairwise_cosine_max_mean": float(
                np.clip(self._gather_cos_max_sum / bt, -1.0, 1.0)
            ),
            "write_pairwise_cosine_mean": float(np.clip(self._write_cos_sum / bt, -1.0, 1.0)),
            "gather_spatial_entropy_mean": gather_ent_mean,
            "gather_spatial_entropy_norm_mean": gather_ent_norm_mean,
            "gather_effective_cells_ratio_mean": gather_eff_cells_ratio_mean,
            "write_group_entropy_mean": write_group_ent_mean,
            "write_group_entropy_norm_mean": write_group_ent_norm_mean,
            "write_coverage_entropy_mean": write_cov_ent_mean,
            "write_coverage_entropy_norm_mean": write_cov_ent_norm_mean,
            "write_effective_groups_mean": write_eff_groups_mean,
            "gather_sample_to_mean_cosine_mean": float(
                np.clip(np.mean(sample_to_mean_cos), -1.0, 1.0)
            ),
            "gather_sum_max_abs_err": float(self._gather_sum_max_abs_err),
            "write_sum_max_abs_err": float(self._write_sum_max_abs_err),
            "dry_max_abs": float(self._dry_max_abs),
        }

        for key, val in result.items():
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Non-finite region_weights diagnostic {key}: {val}")
        return result


def atomic_write_no_overwrite(path: Path, write_fn: Callable[[BinaryIO], None]) -> str:
    """Write a file atomically via temp+fsync+hardlink without ever overwriting an existing target."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Output file already exists: {dst.name}")

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            write_fn(handle)
            handle.flush()
            os.fsync(handle.fileno())

        digest = _sha256_file(tmp_path)

        try:
            os.link(str(tmp_path), str(dst))
        except FileExistsError as exc:
            raise FileExistsError(f"Output file already exists: {dst.name}") from exc
        except OSError:
            # Safe fallback on filesystems lacking hard-link support while still refusing overwrite.
            payload = tmp_path.read_bytes()
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            fd = os.open(str(dst), flags, 0o644)
            try:
                with os.fdopen(fd, "wb") as dst_handle:
                    dst_handle.write(payload)
                    dst_handle.flush()
                    os.fsync(dst_handle.fileno())
            except Exception:
                try:
                    dst.unlink()
                except OSError:
                    pass
                raise

        return digest
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _validate_godas_archive(archive: Any) -> None:
    import numpy as np

    fields = np.asarray(archive.fields)
    wet = np.asarray(archive.wet)
    lat = np.asarray(archive.lat)
    lon = np.asarray(archive.lon)

    expected_fields = (1, GODAS_MONTHS_TOTAL, N_CHANNELS, GRID_LAT, GRID_LON)
    expected_wet = (1, N_CHANNELS, GRID_LAT, GRID_LON)
    if fields.shape != expected_fields:
        raise ValueError(f"GODAS fields shape mismatch: expected {expected_fields}, got {fields.shape}")
    if wet.shape != expected_wet or wet.dtype != np.bool_:
        raise ValueError(f"GODAS wet shape/dtype mismatch: expected bool {expected_wet}, got {wet.dtype} {wet.shape}")
    if lat.shape != (GRID_LAT,) or not np.all(np.isfinite(lat)):
        raise ValueError(f"GODAS lat invalid: shape {lat.shape}")
    if lon.shape != (GRID_LON,) or not np.all(np.isfinite(lon)):
        raise ValueError(f"GODAS lon invalid: shape {lon.shape}")
    if not np.all(np.isfinite(fields)):
        raise ValueError("GODAS fields contain non-finite values")


def _validate_godas_issues(issues: Any) -> None:
    import numpy as np

    if issues.first != GODAS_FIRST or issues.stop != GODAS_STOP or issues.months != INPUT_MONTHS:
        raise ValueError(
            f"GODAS issues span mismatch: expected first={GODAS_FIRST}, stop={GODAS_STOP}, "
            f"months={INPUT_MONTHS}; got first={issues.first}, stop={issues.stop}, months={issues.months}"
        )
    if issues.member.ndim != 1 or issues.member.size == 0 or np.unique(issues.member).size != 1:
        raise ValueError("GODAS issues must be non-empty and single-member")


def _extract_region_weights_batch(
    model_obj: Any,
    x_t: Any,
    month_t: Any,
    wet_t: Any,
    expected_batch: int,
    expected_frames: int,
    expected_spatial: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    rw_out = model_obj.region_weights(x_t, month_t, wet_t)
    if not isinstance(rw_out, tuple) or len(rw_out) != 2:
        raise ValueError("region_weights() must return a (gather, write) 2-tuple")
    gather_np = rw_out[0].detach().cpu().numpy()
    write_np = rw_out[1].detach().cpu().numpy()
    if (
        gather_np.ndim != 5
        or gather_np.shape[:2] != (expected_batch, expected_frames)
        or gather_np.shape[3:] != expected_spatial
    ):
        raise ValueError(f"Unexpected gather shape from region_weights: {gather_np.shape}")
    if write_np.shape != gather_np.shape:
        raise ValueError(
            f"Mismatched gather/write shapes: {gather_np.shape} vs {write_np.shape}"
        )
    return gather_np, write_np


def evaluate_region_weights(
    model_obj: Any,
    archive: Any,
    issues: Any,
    batch_fn: Callable[..., Tuple[Any, Any, Any, Any, Any]],
    *,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate B/S region_weights on all baseline issues and return scalar collapse diagnostics."""
    import numpy as np
    import torch

    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if not callable(getattr(model_obj, "region_weights", None)):
        raise ValueError("Model must expose callable region_weights()")

    acc = RegionWeightsAccumulator()
    n_issues = int(issues.member.shape[0])
    all_idx = np.arange(n_issues, dtype=np.int64)

    model_obj.eval()
    with torch.no_grad():
        for start in range(0, n_issues, batch_size):
            stop = min(start + batch_size, n_issues)
            idx = all_idx[start:stop]
            x, month, wet, _y, _valid = batch_fn(archive, issues, idx)
            x_in = np.ascontiguousarray(x, dtype=np.float32)
            x_t = torch.from_numpy(x_in)
            month_t = torch.from_numpy(np.ascontiguousarray(month, dtype=np.int64))
            wet_t = torch.from_numpy(np.ascontiguousarray(wet, dtype=bool))
            gather_np, write_np = _extract_region_weights_batch(
                model_obj,
                x_t,
                month_t,
                wet_t,
                expected_batch=len(idx),
                expected_frames=x_in.shape[1],
                expected_spatial=(x_in.shape[3], x_in.shape[4]),
            )
            acc.update(gather_np, write_np, wet)
    return acc.finalize()


def predict_issues(
    model_obj: Any,
    archive: Any,
    issues: Any,
    batch_fn: Callable[..., Tuple[Any, Any, Any, Any, Any]],
    cube_fn: Callable[[Any, Any], Any],
    *,
    batch_size: int = 64,
    t300_pattern: Optional[Any] = None,
    delta: float = 0.0,
    region_acc: Optional[RegionWeightsAccumulator] = None,
) -> Tuple[np.ndarray, float]:
    """Run batched inference over all issues with optional T300a perturbation and region diagnostics."""
    import numpy as np
    import torch

    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    n_issues = int(issues.member.shape[0])
    all_idx = np.arange(n_issues, dtype=np.int64)
    pred_issues = np.empty((n_issues, N_LEADS), dtype=np.float32)
    max_diff_change = 0.0

    model_obj.eval()
    with torch.no_grad():
        for start in range(0, n_issues, batch_size):
            stop = min(start + batch_size, n_issues)
            idx = all_idx[start:stop]
            x, month, wet, _y, _valid = batch_fn(archive, issues, idx)
            x_in = np.ascontiguousarray(x, dtype=np.float32)

            if t300_pattern is not None:
                x_pert = apply_t300_perturbation(x_in, t300_pattern, delta)
                if x_in.shape[1] > 1:
                    dx_orig = x_in[:, 1:].astype(np.float64) - x_in[:, :-1].astype(np.float64)
                    dx_pert = x_pert[:, 1:].astype(np.float64) - x_pert[:, :-1].astype(np.float64)
                    batch_diff = float(np.max(np.abs(dx_pert - dx_orig)))
                    if batch_diff > max_diff_change:
                        max_diff_change = batch_diff
                x_in = x_pert

            x_t = torch.from_numpy(np.ascontiguousarray(x_in, dtype=np.float32))
            month_t = torch.from_numpy(np.ascontiguousarray(month, dtype=np.int64))
            wet_t = torch.from_numpy(np.ascontiguousarray(wet, dtype=bool))

            out = model_obj(x_t, month_t, wet_t)
            out_np = out.detach().cpu().numpy()
            if out_np.shape != (len(idx), N_LEADS):
                raise ValueError(
                    f"Model output shape mismatch: expected {(len(idx), N_LEADS)}, got {out_np.shape}"
                )
            if not np.all(np.isfinite(out_np)):
                raise ValueError("Model produced non-finite predictions")
            pred_issues[start:stop] = out_np.astype(np.float32, copy=False)

            if region_acc is not None:
                gather_np, write_np = _extract_region_weights_batch(
                    model_obj,
                    x_t,
                    month_t,
                    wet_t,
                    expected_batch=len(idx),
                    expected_frames=x_in.shape[1],
                    expected_spatial=(x_in.shape[3], x_in.shape[4]),
                )
                region_acc.update(gather_np, write_np, wet)

    cube_out = np.ascontiguousarray(cube_fn(issues, pred_issues), dtype=np.float32)
    if not np.all(np.isfinite(cube_out)):
        raise ValueError("Scattered forecast cube contains non-finite values")
    return cube_out, float(max_diff_change)


def predict_basin_swap(
    model_obj: Any,
    archive: Any,
    issues: Any,
    batch_fn: Callable[..., Tuple[Any, Any, Any, Any, Any]],
    unique_pairs: Any,
    inverse_cube: Any,
    basin_box: Any,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    """Run batched cross-basin counterfactual swap inference on deduplicated donor pairs."""
    import numpy as np
    import torch

    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    pairs = np.asarray(unique_pairs, dtype=np.int64)
    inv = np.asarray(inverse_cube, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.shape[0] == 0:
        raise ValueError(f"unique_pairs must have shape [P, 2] with P>=1, got {pairs.shape}")
    if inv.ndim != 3 or inv.shape[1:] != (N_SEASONS, N_LEADS):
        raise ValueError(f"inverse_cube must have shape [n_years, 12, 22], got {inv.shape}")

    n_pairs = int(pairs.shape[0])
    pred_pairs = np.empty((n_pairs, N_LEADS), dtype=np.float32)

    model_obj.eval()
    with torch.no_grad():
        for start in range(0, n_pairs, batch_size):
            stop = min(start + batch_size, n_pairs)
            src_idx = np.ascontiguousarray(pairs[start:stop, 0], dtype=np.int64)
            don_idx = np.ascontiguousarray(pairs[start:stop, 1], dtype=np.int64)

            x_src, month_src, wet_src, _y_s, _v_s = batch_fn(archive, issues, src_idx)
            x_don, month_don, wet_don, _y_d, _v_d = batch_fn(archive, issues, don_idx)

            if not np.array_equal(month_src, month_don):
                raise ValueError("Calendar month mismatch between source and donor pair batch")
            if not np.array_equal(wet_src, wet_don):
                raise ValueError("Wet mask mismatch between source and donor pair batch")

            x_swap = swap_basin_fields(x_src, x_don, wet_src, basin_box)
            out = model_obj(
                torch.from_numpy(x_swap),
                torch.from_numpy(np.ascontiguousarray(month_src, dtype=np.int64)),
                torch.from_numpy(np.ascontiguousarray(wet_src, dtype=bool)),
            )
            out_np = out.detach().cpu().numpy()
            if out_np.shape != (stop - start, N_LEADS):
                raise ValueError(
                    f"Swap model output shape mismatch: expected {(stop - start, N_LEADS)}, "
                    f"got {out_np.shape}"
                )
            if not np.all(np.isfinite(out_np)):
                raise ValueError("Model produced non-finite predictions during basin swap")
            pred_pairs[start:stop] = out_np.astype(np.float32, copy=False)

    lead_grid = np.arange(N_LEADS, dtype=np.int64)[None, None, :]
    swapped_cube = np.ascontiguousarray(pred_pairs[inv, lead_grid], dtype=np.float32)
    if not np.all(np.isfinite(swapped_cube)):
        raise ValueError("Scattered basin-swap cube contains non-finite values")
    return swapped_cube


def run_perturb(
    root: Path,
    data_dir: Path,
    model: str,
    seed: int,
    *,
    threads: int = 4,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Verify post-freeze lock, run physical perturbations & basin swaps, and write atomic outputs."""
    if not _is_strict_int(threads) or threads < 1:
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}")
    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    prereq = verify_prerequisites(Path(root), model, seed)

    import numpy as np
    import torch

    torch.set_num_threads(int(threads))

    ocean_data = importlib.import_module("ocean.data")
    ocean_models = importlib.import_module("ocean.models")

    archive = ocean_data.load_archive(Path(data_dir), "GODAS")
    _validate_godas_archive(archive)

    issues = ocean_data.make_issues(archive, GODAS_FIRST, GODAS_STOP, months=INPUT_MONTHS)
    _validate_godas_issues(issues)

    truth = np.ascontiguousarray(ocean_data.cube(issues, issues.y), dtype=np.float32)
    if truth.shape != (GODAS_YEARS, N_SEASONS, N_LEADS) or not np.all(np.isfinite(truth)):
        raise ValueError(f"Invalid GODAS truth cube: shape={truth.shape}")

    max_abs_truth_error = float(
        np.max(np.abs(truth.astype(np.float64) - prereq["eval_truth"].astype(np.float64)))
    )
    if not math.isfinite(max_abs_truth_error) or max_abs_truth_error > TRUTH_MAX_ABS_TOL:
        raise ValueError(
            f"GODAS truth mismatch against eval/predictions.npz: "
            f"max_abs_error={max_abs_truth_error:.3e} > {TRUTH_MAX_ABS_TOL:.1e}"
        )

    model_obj = ocean_models.build(model, months=INPUT_MONTHS)
    state = torch.load(prereq["model_pt_path"], map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError("Loaded refit model.pt is not a state_dict mapping")
    model_obj.load_state_dict(state, strict=True)
    model_obj.eval()

    if model in REGION_MODELS:
        if not callable(getattr(model_obj, "region_weights", None)):
            raise ValueError(f"Model {model!r} must expose callable region_weights()")

    # Recompute baseline predictions first and verify strict match against eval/predictions.npz
    base, _ = predict_issues(
        model_obj,
        archive,
        issues,
        ocean_data.batch,
        ocean_data.cube,
        batch_size=batch_size,
    )
    if base.shape != (GODAS_YEARS, N_SEASONS, N_LEADS):
        raise ValueError(f"Unexpected base forecast cube shape: {base.shape}")

    max_abs_base_error = float(
        np.max(np.abs(base.astype(np.float64) - prereq["eval_base"].astype(np.float64)))
    )
    if not math.isfinite(max_abs_base_error) or max_abs_base_error > BASE_MAX_ABS_TOL:
        raise ValueError(
            f"Baseline forecast mismatch against eval/predictions.npz: "
            f"max_abs_error={max_abs_base_error:.3e} > {BASE_MAX_ABS_TOL:.1e}"
        )

    # Evaluate B/S region_weights aggregation collapse diagnostics on all baseline issues
    region_summary: Optional[Dict[str, Any]] = None
    if model in REGION_MODELS:
        region_summary = evaluate_region_weights(
            model_obj,
            archive,
            issues,
            ocean_data.batch,
            batch_size=batch_size,
        )

    # Spatial masks, hydrographic proxies, and perturbation patterns
    masks_info = build_spatial_masks(archive.lat, archive.lon, archive.wet)
    s0_cube, h_cube = compute_hydrographic_proxies(
        archive,
        issues,
        ocean_data.batch,
        ocean_data.cube,
        masks_info["s0_weights"],
        masks_info["h_weights"],
        batch_size=batch_size,
    )

    patterns_info = build_perturbation_patterns(
        archive.lat, archive.lon, masks_info["wet_t300"], delta=PERTURB_DELTA
    )

    heat_plus, diff_hp = predict_issues(
        model_obj,
        archive,
        issues,
        ocean_data.batch,
        ocean_data.cube,
        batch_size=batch_size,
        t300_pattern=patterns_info["heat_unit"],
        delta=+PERTURB_DELTA,
    )
    heat_minus, diff_hm = predict_issues(
        model_obj,
        archive,
        issues,
        ocean_data.batch,
        ocean_data.cube,
        batch_size=batch_size,
        t300_pattern=patterns_info["heat_unit"],
        delta=-PERTURB_DELTA,
    )
    tilt_plus, diff_tp = predict_issues(
        model_obj,
        archive,
        issues,
        ocean_data.batch,
        ocean_data.cube,
        batch_size=batch_size,
        t300_pattern=patterns_info["tilt_unit"],
        delta=+PERTURB_DELTA,
    )
    tilt_minus, diff_tm = predict_issues(
        model_obj,
        archive,
        issues,
        ocean_data.batch,
        ocean_data.cube,
        batch_size=batch_size,
        t300_pattern=patterns_info["tilt_unit"],
        delta=-PERTURB_DELTA,
    )

    # Cross-basin counterfactual swaps (indian, then atlantic)
    _issue_table, _donor_table, unique_pairs, inverse_cube = build_donor_pairs(
        issues, year_shift=YEAR_SHIFT
    )
    _unique_src, src_pair_counts = np.unique(unique_pairs[:, 0], return_counts=True)
    boundary_origins = int(np.count_nonzero(src_pair_counts > 1))

    indian = predict_basin_swap(
        model_obj,
        archive,
        issues,
        ocean_data.batch,
        unique_pairs,
        inverse_cube,
        masks_info["boxes"]["indian"],
        batch_size=batch_size,
    )
    atlantic = predict_basin_swap(
        model_obj,
        archive,
        issues,
        ocean_data.batch,
        unique_pairs,
        inverse_cube,
        masks_info["boxes"]["atlantic"],
        batch_size=batch_size,
    )

    arrays: Dict[str, np.ndarray] = {
        "truth": np.ascontiguousarray(truth, dtype=np.float32),
        "base": np.ascontiguousarray(base, dtype=np.float32),
        "S0": np.ascontiguousarray(s0_cube, dtype=np.float32),
        "H": np.ascontiguousarray(h_cube, dtype=np.float32),
        "heat_plus": np.ascontiguousarray(heat_plus, dtype=np.float32),
        "heat_minus": np.ascontiguousarray(heat_minus, dtype=np.float32),
        "tilt_plus": np.ascontiguousarray(tilt_plus, dtype=np.float32),
        "tilt_minus": np.ascontiguousarray(tilt_minus, dtype=np.float32),
        "indian": np.ascontiguousarray(indian, dtype=np.float32),
        "atlantic": np.ascontiguousarray(atlantic, dtype=np.float32),
    }

    if tuple(arrays.keys()) != NPZ_KEYS:
        raise ValueError(f"Output .npz keys mismatch: {tuple(arrays.keys())} != {NPZ_KEYS}")
    for key, arr in arrays.items():
        if arr.dtype != np.float32 or arr.shape != (GODAS_YEARS, N_SEASONS, N_LEADS):
            raise ValueError(f"Output array {key!r} invalid dtype/shape: {arr.dtype} {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Output array {key!r} contains non-finite values")

    out_npz: Path = prereq["out_npz"]
    out_json: Path = prereq["out_json"]
    if out_npz.exists() or out_npz.is_symlink() or out_json.exists() or out_json.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output under physical/{model}/{seed}")

    def _write_npz(handle: BinaryIO) -> None:
        np.savez(handle, **arrays)

    npz_sha256 = atomic_write_no_overwrite(out_npz, _write_npz)

    digests = dict(prereq["digests"])
    digests["physical_npz"] = npz_sha256

    meta: Dict[str, Any] = {
        "model": model,
        "seed": int(seed),
        "epoch": int(prereq["epoch"]),
        "step": int(prereq["step"]),
        "shape": [GODAS_YEARS, N_SEASONS, N_LEADS],
        "keys": list(NPZ_KEYS),
        "sha256": npz_sha256,
        "max_abs_base_error": float(max_abs_base_error),
        "digests": digests,
        "checks": {
            "max_abs_base_error": float(max_abs_base_error),
            "base_error_tol": BASE_MAX_ABS_TOL,
            "max_abs_truth_error": float(max_abs_truth_error),
            "truth_error_tol": TRUTH_MAX_ABS_TOL,
            "freeze_verified_entries": list(prereq["freeze_verified_entries"]),
            "n_issues": int(issues.member.shape[0]),
            "donor_year_shift": YEAR_SHIFT,
            "donor_unique_pairs": int(unique_pairs.shape[0]),
            "donor_boundary_origins": boundary_origins,
            "donor_calendar_phase_exact": True,
            "donor_no_self_pairs": True,
            "monthly_diff_invariance_max_abs": {
                "heat_plus": float(diff_hp),
                "heat_minus": float(diff_hm),
                "tilt_plus": float(diff_tp),
                "tilt_minus": float(diff_tm),
            },
            "ssta_unchanged_in_heat_tilt": True,
            "dry_unchanged_in_heat_tilt": True,
            "threads": int(threads),
            "batch_size": int(batch_size),
        },
        "masks": masks_info["summary"],
        "perturbations": patterns_info["summary"],
        "region_weights": region_summary,
    }

    try:
        encoded_json = (
            json.dumps(meta, indent=2, sort_keys=False, allow_nan=False) + "\n"
        ).encode("utf-8")
        atomic_write_no_overwrite(out_json, lambda fh: fh.write(encoded_json))
    except Exception:
        try:
            out_npz.unlink()
        except OSError:
            pass
        raise

    return meta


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
        prog="python -B -m ocean.perturb",
        description="Run post-freeze physical sensitivity and cross-basin counterfactual inference.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Frozen run directory.")
    parser.add_argument("--data", type=Path, required=True, help="Data directory.")
    parser.add_argument(
        "--model",
        type=str,
        choices=VALID_MODELS,
        required=True,
        help="Model architecture name.",
    )
    parser.add_argument("--seed", type=int, required=True, help="Model seed integer.")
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
    meta = run_perturb(
        args.root,
        args.data,
        args.model,
        args.seed,
        threads=args.threads,
        batch_size=args.batch_size,
    )
    print(
        f"Perturb completed: model={meta['model']} seed={meta['seed']} "
        f"max_abs_base_error={meta['max_abs_base_error']:.3e} "
        f"unique_pairs={meta['checks']['donor_unique_pairs']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
