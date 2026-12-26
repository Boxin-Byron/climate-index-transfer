"""Physical diagnostics and paired block-bootstrap analysis for Niño3.4 hindcasts."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION = "1.0"

N_YEARS = 34
N_SEASONS = 12
N_LEADS = 22
LEAD_START = 2
EXPECTED_CUBE_SHAPE = (N_YEARS, N_SEASONS, N_LEADS)

BANDS: Tuple[Tuple[str, Tuple[int, int]], ...] = (
    ("2-23", (0, 22)),
    ("2-6", (0, 5)),
    ("7-12", (5, 11)),
    ("13-18", (11, 17)),
    ("19-23", (17, 22)),
    ("13-23", (11, 22)),
)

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

AMJ_INDEX = 3   # 1-based season 4
DJF_INDEX = 11  # 1-based season 12

SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
BASE_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
CONDITIONAL_MODEL = "S"
BENCHMARK_MODEL = "Ham"

REQUIRED_KEYS: Tuple[str, ...] = (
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

ENSEMBLE_KEYS: Tuple[str, ...] = (
    "base",
    "heat_plus",
    "heat_minus",
    "tilt_plus",
    "tilt_minus",
    "indian",
    "atlantic",
)

METRIC_COLUMNS: Tuple[str, ...] = (
    "partial_obs",
    "partial_pred",
    "heat_gain",
    "tilt_gain",
    "indian_dr",
    "indian_drmse",
    "atlantic_dr",
    "atlantic_drmse",
)

INTERVENTION_COLUMNS: Tuple[str, ...] = (
    "heat_gain",
    "tilt_gain",
    "indian_dr",
    "indian_drmse",
    "atlantic_dr",
    "atlantic_drmse",
)

BENCHMARK_METRICS: Tuple[str, ...] = (
    "partial_obs",
    "partial_pred",
)

SEASON_SKILL_COLUMNS: Tuple[str, ...] = (
    "r",
    "rmse",
    "obs_sd",
    "pred_sd",
    "var_ratio",
    "sd_ratio",
    "nrmse",
)

SEASON_ALL_METRICS: Tuple[str, ...] = METRIC_COLUMNS + SEASON_SKILL_COLUMNS

BOOTSTRAP_SEED = 20261226
DEFAULT_DRAWS = 10000
DEFAULT_BATCH_SIZE = 500
BLOCK_LEN = 3
EVAL_ATOL = 1e-4
REF_ATOL = 1e-6

ABS_VAR_TOL = 1e-20
REL_VAR_TOL = 1e-18
RES_REL_VAR_TOL = 1e-12
PERTURB_SPAN = 0.4
DONOR_YEAR_SHIFT = 17

_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_REAL_NUMERIC_KINDS = ("f", "i", "u")


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("%s must be a positive integer" % name)
    ival = int(value)
    if ival < 1:
        raise ValueError("%s must be a positive integer" % name)
    return ival


def circular_block_indices(
    n_draws: int = DEFAULT_DRAWS,
    n_years: int = N_YEARS,
    block_len: int = BLOCK_LEN,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Generate synchronous circular block-bootstrap year indices [n_draws, n_years]."""
    n_draws_i = _require_pos_int(n_draws, "n_draws")
    n_years_i = _require_pos_int(n_years, "n_years")
    block_len_i = _require_pos_int(block_len, "block_len")

    rng = np.random.default_rng(seed)
    n_blocks = (n_years_i + block_len_i - 1) // block_len_i
    starts = rng.integers(0, n_years_i, size=(n_draws_i, n_blocks))
    offsets = np.arange(block_len_i, dtype=np.int64)
    blocks = (starts[:, :, None] + offsets[None, None, :]) % n_years_i
    return np.ascontiguousarray(
        blocks.reshape(n_draws_i, n_blocks * block_len_i)[:, :n_years_i],
        dtype=np.int64,
    )


def multiplicity_matrix(indices: np.ndarray, n_years: int = N_YEARS) -> np.ndarray:
    """Convert bootstrap year indices [B, K] into float64 multiplicity weights [B, n_years]."""
    n_years_i = _require_pos_int(n_years, "n_years")
    idx = np.asarray(indices)
    if idx.ndim != 2:
        raise ValueError("indices must be a 2D array")
    if idx.dtype.kind not in ("i", "u"):
        raise ValueError("indices must have an integer dtype")
    idx64 = np.asarray(idx, dtype=np.int64)
    b_size = idx64.shape[0]
    if b_size == 0:
        return np.zeros((0, n_years_i), dtype=np.float64)
    if idx64.size > 0:
        if int(idx64.min()) < 0 or int(idx64.max()) >= n_years_i:
            raise ValueError("indices out of bounds for n_years")
    offsets = (np.arange(b_size, dtype=np.int64) * n_years_i)[:, None]
    flat = (idx64 + offsets).ravel()
    counts = np.bincount(flat, minlength=b_size * n_years_i).reshape(b_size, n_years_i)
    return counts.astype(np.float64, copy=False)


def _validate_weights_and_arrays(
    weights: np.ndarray,
    *arrays: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...], List[np.ndarray]]:
    """Validate weight matrix [B, Y] and data arrays [Y, ...] -> float64 [Y, C]."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("weights must be a 2D array [B, Y]")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and non-negative")
    n = w.sum(axis=1, keepdims=True)
    if w.shape[0] > 0 and np.any(n <= 0.0):
        raise ValueError("each weight row must have a positive sum")

    n_years = w.shape[1]
    if not arrays:
        raise ValueError("at least one data array is required")

    first = np.asarray(arrays[0], dtype=np.float64)
    if first.ndim < 1 or first.shape[0] != n_years:
        raise ValueError("array leading dimension must match weights.shape[1]")
    tail_shape = first.shape[1:]
    flat_cols = int(np.prod(tail_shape)) if tail_shape else 1

    flat_arrays: List[np.ndarray] = []
    for arr in arrays:
        arr64 = np.asarray(arr, dtype=np.float64)
        if arr64.shape != first.shape:
            raise ValueError("all input arrays must share the same shape")
        flat_arrays.append(arr64.reshape(n_years, flat_cols))

    return w, n, tail_shape, flat_arrays


def weighted_pearson_r(
    weights: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Compute weighted Pearson correlation across years in float64 with near-constant protection."""
    w, n, tail_shape, (x2d, y2d) = _validate_weights_and_arrays(weights, x, y)
    b_size = w.shape[0]
    if b_size == 0 or x2d.shape[1] == 0:
        return np.empty((b_size,) + tail_shape, dtype=np.float64)

    xc = x2d - x2d.mean(axis=0, keepdims=True)
    yc = y2d - y2d.mean(axis=0, keepdims=True)

    m_x = w @ (x2d * x2d)
    m_y = w @ (y2d * y2d)

    mean_xc = (w @ xc) / n
    mean_yc = (w @ yc) / n

    s_xx = w @ (xc * xc)
    s_yy = w @ (yc * yc)

    v_xx = s_xx - n * (mean_xc * mean_xc)
    v_yy = s_yy - n * (mean_yc * mean_yc)
    c_xy = (w @ (xc * yc)) - n * (mean_xc * mean_yc)

    tol_x = np.maximum(
        np.maximum(ABS_VAR_TOL * n, REL_VAR_TOL * m_x),
        RES_REL_VAR_TOL * s_xx,
    )
    tol_y = np.maximum(
        np.maximum(ABS_VAR_TOL * n, REL_VAR_TOL * m_y),
        RES_REL_VAR_TOL * s_yy,
    )
    bad_x = (v_xx <= tol_x) | (v_xx <= 0.0)
    bad_y = (v_yy <= tol_y) | (v_yy <= 0.0)
    bad = (
        bad_x
        | bad_y
        | (~np.isfinite(m_x))
        | (~np.isfinite(m_y))
        | (~np.isfinite(s_xx))
        | (~np.isfinite(s_yy))
        | (~np.isfinite(v_xx))
        | (~np.isfinite(v_yy))
        | (~np.isfinite(c_xy))
    )

    safe_vxx = np.where(bad, 1.0, v_xx)
    safe_vyy = np.where(bad, 1.0, v_yy)
    safe_cxy = np.where(bad, 0.0, c_xy)

    corr = np.clip(safe_cxy / (np.sqrt(safe_vxx) * np.sqrt(safe_vyy)), -1.0, 1.0)
    corr = np.where(bad, np.nan, corr)
    return corr.reshape((b_size,) + tail_shape)


def weighted_partial_corr(
    weights: np.ndarray,
    h: np.ndarray,
    y: np.ndarray,
    s0: np.ndarray,
) -> np.ndarray:
    """Compute weighted partial correlation r(H, Y | S0, intercept) in float64."""
    w, n, tail_shape, (h2d, y2d, s2d) = _validate_weights_and_arrays(weights, h, y, s0)
    b_size = w.shape[0]
    if b_size == 0 or h2d.shape[1] == 0:
        return np.empty((b_size,) + tail_shape, dtype=np.float64)

    hc = h2d - h2d.mean(axis=0, keepdims=True)
    yc = y2d - y2d.mean(axis=0, keepdims=True)
    sc = s2d - s2d.mean(axis=0, keepdims=True)

    m_h = w @ (h2d * h2d)
    m_y = w @ (y2d * y2d)
    m_s = w @ (s2d * s2d)

    mean_hc = (w @ hc) / n
    mean_yc = (w @ yc) / n
    mean_sc = (w @ sc) / n

    s_hh = w @ (hc * hc)
    s_yy = w @ (yc * yc)
    s_ss = w @ (sc * sc)

    v_hh = s_hh - n * (mean_hc * mean_hc)
    v_yy = s_yy - n * (mean_yc * mean_yc)
    v_ss = s_ss - n * (mean_sc * mean_sc)

    c_hy = (w @ (hc * yc)) - n * (mean_hc * mean_yc)
    c_hs = (w @ (hc * sc)) - n * (mean_hc * mean_sc)
    c_ys = (w @ (yc * sc)) - n * (mean_yc * mean_sc)

    s_nonfinite = (
        (~np.isfinite(v_ss))
        | (~np.isfinite(s_ss))
        | (~np.isfinite(m_s))
        | (~np.isfinite(c_hs))
        | (~np.isfinite(c_ys))
    )
    tol_s = np.maximum(
        np.maximum(ABS_VAR_TOL * n, REL_VAR_TOL * m_s),
        RES_REL_VAR_TOL * s_ss,
    )
    s_const = (~s_nonfinite) & ((v_ss <= tol_s) | (v_ss <= 0.0))
    safe_vss = np.where(s_const | s_nonfinite, 1.0, v_ss)
    inv_vss = np.where(s_const | s_nonfinite, 0.0, 1.0 / safe_vss)

    v_rh = v_hh - (c_hs * c_hs) * inv_vss
    v_ry = v_yy - (c_ys * c_ys) * inv_vss
    c_rhry = c_hy - (c_hs * c_ys) * inv_vss

    tol_h = np.maximum(
        np.maximum(ABS_VAR_TOL * n, REL_VAR_TOL * m_h),
        RES_REL_VAR_TOL * s_hh,
    )
    tol_y = np.maximum(
        np.maximum(ABS_VAR_TOL * n, REL_VAR_TOL * m_y),
        RES_REL_VAR_TOL * s_yy,
    )
    h_raw_bad = (v_hh <= tol_h) | (v_hh <= 0.0)
    y_raw_bad = (v_yy <= tol_y) | (v_yy <= 0.0)
    h_res_bad = (~s_const) & (v_rh <= np.maximum(ABS_VAR_TOL * n, RES_REL_VAR_TOL * v_hh))
    y_res_bad = (~s_const) & (v_ry <= np.maximum(ABS_VAR_TOL * n, RES_REL_VAR_TOL * v_yy))

    bad = (
        s_nonfinite
        | h_raw_bad
        | y_raw_bad
        | h_res_bad
        | y_res_bad
        | (v_rh <= 0.0)
        | (v_ry <= 0.0)
        | (~np.isfinite(m_h))
        | (~np.isfinite(m_y))
        | (~np.isfinite(s_hh))
        | (~np.isfinite(s_yy))
        | (~np.isfinite(v_hh))
        | (~np.isfinite(v_yy))
        | (~np.isfinite(v_rh))
        | (~np.isfinite(v_ry))
        | (~np.isfinite(c_rhry))
    )

    safe_vrh = np.where(bad, 1.0, v_rh)
    safe_vry = np.where(bad, 1.0, v_ry)
    safe_crhry = np.where(bad, 0.0, c_rhry)

    corr = np.clip(safe_crhry / (np.sqrt(safe_vrh) * np.sqrt(safe_vry)), -1.0, 1.0)
    corr = np.where(bad, np.nan, corr)
    return corr.reshape((b_size,) + tail_shape)


def weighted_rmse(
    weights: np.ndarray,
    pred: np.ndarray,
    obs: np.ndarray,
) -> np.ndarray:
    """Compute weighted RMSE across years in float64."""
    w, n, tail_shape, (p2d, o2d) = _validate_weights_and_arrays(weights, pred, obs)
    b_size = w.shape[0]
    if b_size == 0 or p2d.shape[1] == 0:
        return np.empty((b_size,) + tail_shape, dtype=np.float64)

    diff = p2d - o2d
    mse = (w @ (diff * diff)) / n
    rmse = np.sqrt(np.maximum(mse, 0.0))
    return rmse.reshape((b_size,) + tail_shape)


def _reject_json_constant(token: str) -> Any:
    raise ValueError("Non-finite JSON constant not allowed: %r" % (token,))


def _load_strict_json(path: Path, label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("Missing required JSON file: %s" % label)
    text = path.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object in %s" % label)
    return data


def _sha256_file(path: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_array(
    arr: np.ndarray,
    expected_shape: Tuple[int, ...],
    label: str,
) -> np.ndarray:
    if arr.dtype.kind not in _REAL_NUMERIC_KINDS:
        raise ValueError(
            "Array %s must have real numeric dtype, got %s" % (label, arr.dtype)
        )
    if arr.shape != expected_shape:
        raise ValueError(
            "Array %s shape mismatch: expected %s, got %s"
            % (label, expected_shape, arr.shape)
        )
    arr64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr64)):
        raise ValueError("Array %s contains non-finite values" % label)
    return arr64


def _load_and_validate_inputs(
    root: Path,
) -> Tuple[
    Tuple[str, ...],
    Tuple[str, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Dict[str, Dict[str, np.ndarray]],
    int,
    Dict[str, float],
]:
    """Load and strictly validate all eval and physical artifacts before writing outputs."""
    eval_path = root / "eval" / "predictions.npz"
    physical_dir = root / "physical"
    selection_path = root / "selection.json"

    if not eval_path.is_file():
        raise FileNotFoundError("Missing required file: eval/predictions.npz")
    eval_sha = _sha256_file(eval_path)

    selection: Optional[Dict[str, Any]] = None
    selection_sha: Optional[str] = None
    with np.load(eval_path, allow_pickle=False) as eval_npz:
        eval_files = set(eval_npz.files)
        in_eval = CONDITIONAL_MODEL in eval_files
        phys_s_path = physical_dir / CONDITIONAL_MODEL
        in_phys = phys_s_path.exists() or phys_s_path.is_symlink()

        if selection_path.exists() or selection_path.is_symlink():
            selection = _load_strict_json(selection_path, "selection.json")
            selection_sha = _sha256_file(selection_path)
            if "static_required" not in selection:
                raise ValueError("selection.json missing required key 'static_required'")
            static_required = selection["static_required"]
            if type(static_required) is not bool:
                raise ValueError(
                    "selection.json 'static_required' must be a boolean"
                )
            require_s = static_required
            if in_eval != require_s:
                raise ValueError(
                    "eval/predictions.npz presence of 'S' (%s) does not match "
                    "selection.json static_required (%s)" % (in_eval, require_s)
                )
            if in_phys != require_s:
                raise ValueError(
                    "physical/S presence (%s) does not match "
                    "selection.json static_required (%s)" % (in_phys, require_s)
                )
        else:
            if in_eval != in_phys:
                raise ValueError(
                    "Presence mismatch for conditional model 'S': "
                    "eval/predictions.npz=%s, physical/S=%s" % (in_eval, in_phys)
                )
            require_s = in_eval

        if require_s:
            neural_models: Tuple[str, ...] = BASE_MODELS + (CONDITIONAL_MODEL,)
        else:
            neural_models = BASE_MODELS
        all_models: Tuple[str, ...] = neural_models + (BENCHMARK_MODEL,)

        if selection is not None:
            if "models" in selection:
                sel_models = selection["models"]
                if (
                    not isinstance(sel_models, list)
                    or not all(isinstance(m, str) for m in sel_models)
                    or sel_models != list(neural_models)
                ):
                    raise ValueError(
                        "selection.json 'models' mismatch: expected %s, got %r"
                        % (list(neural_models), sel_models)
                    )
            if "seeds" in selection:
                sel_seeds = selection["seeds"]
                if (
                    not isinstance(sel_seeds, list)
                    or not all(type(s) is int for s in sel_seeds)
                    or sel_seeds != list(SEEDS)
                ):
                    raise ValueError(
                        "selection.json 'seeds' mismatch: expected %s, got %r"
                        % (list(SEEDS), sel_seeds)
                    )

        if "seeds" in eval_files:
            eval_seeds_arr = np.asarray(eval_npz["seeds"])
            if (
                eval_seeds_arr.ndim != 1
                or eval_seeds_arr.dtype.kind not in ("i", "u")
                or eval_seeds_arr.tolist() != list(SEEDS)
            ):
                raise ValueError(
                    "eval/predictions.npz 'seeds' mismatch: expected integer array %s"
                    % (list(SEEDS),)
                )

        if "truth" not in eval_files:
            raise ValueError("eval/predictions.npz missing key 'truth'")
        if BENCHMARK_MODEL not in eval_files:
            raise ValueError(
                "eval/predictions.npz missing key '%s'" % BENCHMARK_MODEL
            )

        eval_truth = _validate_array(
            eval_npz["truth"], EXPECTED_CUBE_SHAPE, "eval/predictions.npz:truth"
        )
        eval_ham = _validate_array(
            eval_npz[BENCHMARK_MODEL],
            EXPECTED_CUBE_SHAPE,
            "eval/predictions.npz:%s" % BENCHMARK_MODEL,
        )

        eval_neural: Dict[str, np.ndarray] = {}
        expected_eval_shape = (len(SEEDS),) + EXPECTED_CUBE_SHAPE
        for model in neural_models:
            if model not in eval_files:
                raise ValueError(
                    "eval/predictions.npz missing key '%s'" % model
                )
            eval_neural[model] = _validate_array(
                eval_npz[model],
                expected_eval_shape,
                "eval/predictions.npz:%s" % model,
            )

    ref_s0: Optional[np.ndarray] = None
    ref_h: Optional[np.ndarray] = None
    ensembles: Dict[str, Dict[str, np.ndarray]] = {}
    max_eval_abs_diff: Dict[str, float] = {}
    sha256_verified_files = 0

    for model in neural_models:
        model_max_diff = 0.0
        sums: Dict[str, np.ndarray] = {
            key: np.zeros(EXPECTED_CUBE_SHAPE, dtype=np.float64)
            for key in ENSEMBLE_KEYS
        }

        for seed_idx, seed in enumerate(SEEDS):
            rel_base = "physical/%s/%d" % (model, seed)
            npz_path = physical_dir / model / ("%d.npz" % seed)
            json_path = physical_dir / model / ("%d.json" % seed)

            if not npz_path.is_file():
                raise FileNotFoundError("Missing required file: %s.npz" % rel_base)
            if not json_path.is_file():
                raise FileNotFoundError("Missing required file: %s.json" % rel_base)

            meta = _load_strict_json(json_path, "%s.json" % rel_base)
            if "sha256" not in meta:
                raise ValueError("%s.json missing required key 'sha256'" % rel_base)
            expected_sha = meta["sha256"]
            if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(
                expected_sha
            ):
                raise ValueError(
                    "%s.json 'sha256' must be a 64-character hex string" % rel_base
                )
            actual_sha = _sha256_file(npz_path)
            if actual_sha.lower() != expected_sha.lower():
                raise ValueError(
                    "SHA-256 mismatch for %s.npz: expected %s, got %s"
                    % (rel_base, expected_sha.lower(), actual_sha.lower())
                )
            sha256_verified_files += 1

            if "model" in meta:
                if not isinstance(meta["model"], str) or meta["model"] != model:
                    raise ValueError(
                        "%s.json 'model' mismatch: expected '%s', got %r"
                        % (rel_base, model, meta["model"])
                    )
            if "seed" in meta:
                if type(meta["seed"]) is not int or meta["seed"] != seed:
                    raise ValueError(
                        "%s.json 'seed' mismatch: expected %d, got %r"
                        % (rel_base, seed, meta["seed"])
                    )
            if "shape" in meta:
                shape_meta = meta["shape"]
                if (
                    not isinstance(shape_meta, list)
                    or not all(type(dim) is int for dim in shape_meta)
                    or shape_meta != list(EXPECTED_CUBE_SHAPE)
                ):
                    raise ValueError(
                        "%s.json 'shape' mismatch: expected %s, got %r"
                        % (rel_base, list(EXPECTED_CUBE_SHAPE), shape_meta)
                    )
            if "keys" in meta:
                keys_meta = meta["keys"]
                if not isinstance(keys_meta, list) or not all(
                    isinstance(k, str) for k in keys_meta
                ):
                    raise ValueError(
                        "%s.json 'keys' must be a list of strings" % rel_base
                    )
                missing_meta_keys = [k for k in REQUIRED_KEYS if k not in keys_meta]
                if missing_meta_keys:
                    raise ValueError(
                        "%s.json 'keys' missing required keys: %s"
                        % (rel_base, ", ".join(missing_meta_keys))
                    )
            if "digests" in meta:
                digests_meta = meta["digests"]
                if not isinstance(digests_meta, dict):
                    raise ValueError(
                        "%s.json 'digests' must be a JSON object" % rel_base
                    )
                if "physical_npz" in digests_meta:
                    phys_sha_meta = digests_meta["physical_npz"]
                    if (
                        not isinstance(phys_sha_meta, str)
                        or not _SHA256_RE.fullmatch(phys_sha_meta)
                    ):
                        raise ValueError(
                            "%s.json 'digests.physical_npz' must be a 64-character hex string"
                            % rel_base
                        )
                    if phys_sha_meta.lower() != actual_sha.lower():
                        raise ValueError(
                            "SHA-256 mismatch for %s.npz in digests.physical_npz"
                            % rel_base
                        )
                if "eval_predictions_npz" in digests_meta:
                    eval_sha_meta = digests_meta["eval_predictions_npz"]
                    if (
                        not isinstance(eval_sha_meta, str)
                        or not _SHA256_RE.fullmatch(eval_sha_meta)
                    ):
                        raise ValueError(
                            "%s.json 'digests.eval_predictions_npz' must be a 64-character hex string"
                            % rel_base
                        )
                    if eval_sha_meta.lower() != eval_sha.lower():
                        raise ValueError(
                            "SHA-256 mismatch for eval/predictions.npz in %s.json digests"
                            % rel_base
                        )
                if "selection_json" in digests_meta:
                    sel_sha_meta = digests_meta["selection_json"]
                    if (
                        not isinstance(sel_sha_meta, str)
                        or not _SHA256_RE.fullmatch(sel_sha_meta)
                    ):
                        raise ValueError(
                            "%s.json 'digests.selection_json' must be a 64-character hex string"
                            % rel_base
                        )
                    if (
                        selection_sha is not None
                        and sel_sha_meta.lower() != selection_sha.lower()
                    ):
                        raise ValueError(
                            "SHA-256 mismatch for selection.json in %s.json digests"
                            % rel_base
                        )
            if "checks" in meta:
                checks_meta = meta["checks"]
                if not isinstance(checks_meta, dict):
                    raise ValueError(
                        "%s.json 'checks' must be a JSON object" % rel_base
                    )
                if "donor_year_shift" in checks_meta:
                    shift_meta = checks_meta["donor_year_shift"]
                    if type(shift_meta) is not int or shift_meta != DONOR_YEAR_SHIFT:
                        raise ValueError(
                            "%s.json 'checks.donor_year_shift' mismatch: expected %d, got %r"
                            % (rel_base, DONOR_YEAR_SHIFT, shift_meta)
                        )
            if "perturbations" in meta:
                pert_meta = meta["perturbations"]
                if not isinstance(pert_meta, dict):
                    raise ValueError(
                        "%s.json 'perturbations' must be a JSON object" % rel_base
                    )
                if "delta" in pert_meta:
                    delta_meta = pert_meta["delta"]
                    expected_delta = PERTURB_SPAN / 2.0
                    if (
                        isinstance(delta_meta, bool)
                        or not isinstance(delta_meta, (int, float))
                        or not math.isfinite(float(delta_meta))
                        or not math.isclose(
                            float(delta_meta),
                            expected_delta,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                    ):
                        raise ValueError(
                            "%s.json 'perturbations.delta' mismatch: expected %g, got %r"
                            % (rel_base, expected_delta, delta_meta)
                        )

            with np.load(npz_path, allow_pickle=False) as phys_npz:
                phys_files = set(phys_npz.files)
                missing_keys = [k for k in REQUIRED_KEYS if k not in phys_files]
                if missing_keys:
                    raise ValueError(
                        "%s.npz missing required keys: %s"
                        % (rel_base, ", ".join(missing_keys))
                    )

                loaded: Dict[str, np.ndarray] = {}
                for key in REQUIRED_KEYS:
                    loaded[key] = _validate_array(
                        phys_npz[key],
                        EXPECTED_CUBE_SHAPE,
                        "%s.npz:%s" % (rel_base, key),
                    )

            truth_diff = float(np.max(np.abs(loaded["truth"] - eval_truth)))
            if truth_diff > REF_ATOL:
                raise ValueError(
                    "%s.npz:truth diverges from eval/predictions.npz:truth "
                    "(max_abs_diff=%.3e > %.1e)" % (rel_base, truth_diff, REF_ATOL)
                )

            if ref_s0 is None:
                ref_s0 = loaded["S0"].copy()
            else:
                s0_diff = float(np.max(np.abs(loaded["S0"] - ref_s0)))
                if s0_diff > REF_ATOL:
                    raise ValueError(
                        "%s.npz:S0 diverges from reference S0 "
                        "(max_abs_diff=%.3e > %.1e)" % (rel_base, s0_diff, REF_ATOL)
                    )

            if ref_h is None:
                ref_h = loaded["H"].copy()
            else:
                h_diff = float(np.max(np.abs(loaded["H"] - ref_h)))
                if h_diff > REF_ATOL:
                    raise ValueError(
                        "%s.npz:H diverges from reference H "
                        "(max_abs_diff=%.3e > %.1e)" % (rel_base, h_diff, REF_ATOL)
                    )

            base_diff = float(
                np.max(np.abs(loaded["base"] - eval_neural[model][seed_idx]))
            )
            if base_diff > EVAL_ATOL:
                raise ValueError(
                    "%s.npz:base diverges from eval/predictions.npz:%s[%d] "
                    "(max_abs_diff=%.3e > %.1e)"
                    % (rel_base, model, seed_idx, base_diff, EVAL_ATOL)
                )
            if base_diff > model_max_diff:
                model_max_diff = base_diff

            for key in ENSEMBLE_KEYS:
                sums[key] += loaded[key]

        n_seeds = float(len(SEEDS))
        ensembles[model] = {key: sums[key] / n_seeds for key in ENSEMBLE_KEYS}
        max_eval_abs_diff[model] = model_max_diff

    ensembles[BENCHMARK_MODEL] = {"base": eval_ham}

    assert ref_s0 is not None and ref_h is not None
    return (
        neural_models,
        all_models,
        eval_truth,
        ref_s0,
        ref_h,
        ensembles,
        sha256_verified_files,
        max_eval_abs_diff,
    )


def _full_sample_dispersion(
    pred_2d: np.ndarray,
    obs_2d: np.ndarray,
    rmse_2d: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute population SD, variance ratio, SD ratio, and nRMSE on full sample."""
    n = float(obs_2d.shape[0])
    obs_c = obs_2d - obs_2d.mean(axis=0, keepdims=True)
    pred_c = pred_2d - pred_2d.mean(axis=0, keepdims=True)

    v_oo = np.sum(obs_c * obs_c, axis=0)
    v_pp = np.sum(pred_c * pred_c, axis=0)
    m_o = np.sum(obs_2d * obs_2d, axis=0)

    obs_var = np.maximum(v_oo / n, 0.0)
    pred_var = np.maximum(v_pp / n, 0.0)
    obs_sd = np.sqrt(obs_var)
    pred_sd = np.sqrt(pred_var)

    obs_bad = (
        (v_oo <= np.maximum(ABS_VAR_TOL * n, REL_VAR_TOL * m_o))
        | (v_oo <= 0.0)
        | (~np.isfinite(v_oo))
        | (~np.isfinite(m_o))
    )
    safe_obs_var = np.where(obs_bad, 1.0, obs_var)
    safe_obs_sd = np.where(obs_bad, 1.0, obs_sd)

    var_ratio = np.where(obs_bad, np.nan, pred_var / safe_obs_var)
    sd_ratio = np.where(obs_bad, np.nan, pred_sd / safe_obs_sd)
    nrmse = np.where(obs_bad, np.nan, rmse_2d / safe_obs_sd)

    return {
        "obs_sd": obs_sd.reshape(N_SEASONS, N_LEADS),
        "pred_sd": pred_sd.reshape(N_SEASONS, N_LEADS),
        "var_ratio": var_ratio.reshape(N_SEASONS, N_LEADS),
        "sd_ratio": sd_ratio.reshape(N_SEASONS, N_LEADS),
        "nrmse": nrmse.reshape(N_SEASONS, N_LEADS),
    }


def _aggregate_bands_batch(values_2d: np.ndarray) -> np.ndarray:
    """Aggregate [B, 264] cell values into [B, 6] bands using strict equal-weight mean."""
    b_size = values_2d.shape[0]
    cube = values_2d.reshape(b_size, N_SEASONS, N_LEADS)
    out = np.empty((b_size, len(BANDS)), dtype=np.float64)
    for b_idx, (_, (lo_idx, hi_idx)) in enumerate(BANDS):
        out[:, b_idx] = np.mean(cube[:, :, lo_idx:hi_idx], axis=(1, 2))
    return out


def _summarize_bootstrap_draws(draws_1d: np.ndarray) -> Tuple[float, float, int]:
    """Compute marginal 2.5/97.5 percentiles over finite draws and count undefined draws."""
    finite_mask = np.isfinite(draws_1d)
    undefined = int(np.sum(~finite_mask))
    if np.any(finite_mask):
        lo, hi = np.percentile(draws_1d[finite_mask], [2.5, 97.5])
        return float(lo), float(hi), undefined
    return float("nan"), float("nan"), undefined


def _fmt_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    fval = float(value)
    if not math.isfinite(fval):
        return ""
    if fval == 0.0:
        fval = 0.0
    return repr(fval)


def _fmt_int(value: Optional[int]) -> str:
    if value is None:
        return ""
    return str(int(value))


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _render_csv(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def _applicable_metrics(model: str) -> Tuple[str, ...]:
    if model == BENCHMARK_MODEL:
        return BENCHMARK_METRICS
    return METRIC_COLUMNS


def diagnose_run(
    root: Path,
    out: Path,
    n_draws: int = DEFAULT_DRAWS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, Any]:
    """Validate artifacts, run physical diagnostics and block bootstrap, and write outputs."""
    n_draws_i = _require_pos_int(n_draws, "n_draws")
    batch_size_i = _require_pos_int(batch_size, "batch_size")

    root_path = Path(root)
    out_path = Path(out)

    (
        neural_models,
        all_models,
        truth_cube,
        s0_cube,
        h_cube,
        ensembles,
        sha256_verified_files,
        max_eval_abs_diff,
    ) = _load_and_validate_inputs(root_path)

    n_cells = N_SEASONS * N_LEADS
    truth_2d = truth_cube.reshape(N_YEARS, n_cells)
    s0_2d = s0_cube.reshape(N_YEARS, n_cells)
    h_2d = h_cube.reshape(N_YEARS, n_cells)

    base_2d: Dict[str, np.ndarray] = {}
    heat_sample_2d: Dict[str, np.ndarray] = {}
    tilt_sample_2d: Dict[str, np.ndarray] = {}
    indian_2d: Dict[str, np.ndarray] = {}
    atlantic_2d: Dict[str, np.ndarray] = {}

    for model in all_models:
        base_2d[model] = ensembles[model]["base"].reshape(N_YEARS, n_cells)
        if model != BENCHMARK_MODEL:
            heat_sample_2d[model] = (
                (ensembles[model]["heat_plus"] - ensembles[model]["heat_minus"])
                / PERTURB_SPAN
            ).reshape(N_YEARS, n_cells)
            tilt_sample_2d[model] = (
                (ensembles[model]["tilt_plus"] - ensembles[model]["tilt_minus"])
                / PERTURB_SPAN
            ).reshape(N_YEARS, n_cells)
            indian_2d[model] = ensembles[model]["indian"].reshape(N_YEARS, n_cells)
            atlantic_2d[model] = ensembles[model]["atlantic"].reshape(N_YEARS, n_cells)

    # Full-sample diagnostics
    w_full = np.ones((1, N_YEARS), dtype=np.float64)
    partial_obs_cell = weighted_partial_corr(w_full, h_2d, truth_2d, s0_2d)[0].reshape(
        N_SEASONS, N_LEADS
    )

    cell_metrics: Dict[str, Dict[str, np.ndarray]] = {}
    season_extra_metrics: Dict[str, Dict[str, np.ndarray]] = {}

    for model in all_models:
        m_cells: Dict[str, np.ndarray] = {
            "partial_obs": partial_obs_cell,
            "partial_pred": weighted_partial_corr(
                w_full, h_2d, base_2d[model], s0_2d
            )[0].reshape(N_SEASONS, N_LEADS),
        }

        r_2d = weighted_pearson_r(w_full, base_2d[model], truth_2d)[0]
        rmse_2d = weighted_rmse(w_full, base_2d[model], truth_2d)[0]
        r_cell = r_2d.reshape(N_SEASONS, N_LEADS)
        rmse_cell = rmse_2d.reshape(N_SEASONS, N_LEADS)

        disp = _full_sample_dispersion(base_2d[model], truth_2d, rmse_2d)
        season_extra_metrics[model] = {
            "r": r_cell,
            "rmse": rmse_cell,
            "obs_sd": disp["obs_sd"],
            "pred_sd": disp["pred_sd"],
            "var_ratio": disp["var_ratio"],
            "sd_ratio": disp["sd_ratio"],
            "nrmse": disp["nrmse"],
        }

        if model != BENCHMARK_MODEL:
            m_cells["heat_gain"] = (
                (w_full @ heat_sample_2d[model]) / float(N_YEARS)
            )[0].reshape(N_SEASONS, N_LEADS)
            m_cells["tilt_gain"] = (
                (w_full @ tilt_sample_2d[model]) / float(N_YEARS)
            )[0].reshape(N_SEASONS, N_LEADS)
            m_cells["indian_dr"] = (
                weighted_pearson_r(w_full, indian_2d[model], truth_2d)[0].reshape(
                    N_SEASONS, N_LEADS
                )
                - r_cell
            )
            m_cells["indian_drmse"] = (
                weighted_rmse(w_full, indian_2d[model], truth_2d)[0].reshape(
                    N_SEASONS, N_LEADS
                )
                - rmse_cell
            )
            m_cells["atlantic_dr"] = (
                weighted_pearson_r(w_full, atlantic_2d[model], truth_2d)[0].reshape(
                    N_SEASONS, N_LEADS
                )
                - r_cell
            )
            m_cells["atlantic_drmse"] = (
                weighted_rmse(w_full, atlantic_2d[model], truth_2d)[0].reshape(
                    N_SEASONS, N_LEADS
                )
                - rmse_cell
            )

        cell_metrics[model] = m_cells

    # Paired circular block bootstrap across bands
    indices = circular_block_indices(
        n_draws=n_draws_i,
        n_years=N_YEARS,
        block_len=BLOCK_LEN,
        seed=BOOTSTRAP_SEED,
    )
    n_bands = len(BANDS)
    boot_partial_obs = np.empty((n_draws_i, n_bands), dtype=np.float64)
    boot_models: Dict[str, Dict[str, np.ndarray]] = {}
    for model in all_models:
        boot_models[model] = {
            metric: np.empty((n_draws_i, n_bands), dtype=np.float64)
            for metric in _applicable_metrics(model)
            if metric != "partial_obs"
        }

    for start in range(0, n_draws_i, batch_size_i):
        stop = min(start + batch_size_i, n_draws_i)
        w_batch = multiplicity_matrix(indices[start:stop], n_years=N_YEARS)

        p_obs_b = weighted_partial_corr(w_batch, h_2d, truth_2d, s0_2d)
        boot_partial_obs[start:stop, :] = _aggregate_bands_batch(p_obs_b)

        for model in all_models:
            p_pred_b = weighted_partial_corr(w_batch, h_2d, base_2d[model], s0_2d)
            boot_models[model]["partial_pred"][start:stop, :] = _aggregate_bands_batch(
                p_pred_b
            )

            if model != BENCHMARK_MODEL:
                hg_b = (w_batch @ heat_sample_2d[model]) / float(N_YEARS)
                tg_b = (w_batch @ tilt_sample_2d[model]) / float(N_YEARS)
                boot_models[model]["heat_gain"][start:stop, :] = (
                    _aggregate_bands_batch(hg_b)
                )
                boot_models[model]["tilt_gain"][start:stop, :] = (
                    _aggregate_bands_batch(tg_b)
                )

                base_r_b = weighted_pearson_r(w_batch, base_2d[model], truth_2d)
                base_rmse_b = weighted_rmse(w_batch, base_2d[model], truth_2d)

                ind_dr_b = (
                    weighted_pearson_r(w_batch, indian_2d[model], truth_2d) - base_r_b
                )
                ind_drmse_b = (
                    weighted_rmse(w_batch, indian_2d[model], truth_2d) - base_rmse_b
                )
                atl_dr_b = (
                    weighted_pearson_r(w_batch, atlantic_2d[model], truth_2d) - base_r_b
                )
                atl_drmse_b = (
                    weighted_rmse(w_batch, atlantic_2d[model], truth_2d) - base_rmse_b
                )

                boot_models[model]["indian_dr"][start:stop, :] = (
                    _aggregate_bands_batch(ind_dr_b)
                )
                boot_models[model]["indian_drmse"][start:stop, :] = (
                    _aggregate_bands_batch(ind_drmse_b)
                )
                boot_models[model]["atlantic_dr"][start:stop, :] = (
                    _aggregate_bands_batch(atl_dr_b)
                )
                boot_models[model]["atlantic_drmse"][start:stop, :] = (
                    _aggregate_bands_batch(atl_drmse_b)
                )

    # Summarize bootstrap CIs and undefined counts
    partial_obs_ci: Dict[str, Tuple[float, float, int]] = {}
    for b_idx, (band_name, _) in enumerate(BANDS):
        partial_obs_ci[band_name] = _summarize_bootstrap_draws(
            boot_partial_obs[:, b_idx]
        )

    band_ci: Dict[str, Dict[str, Dict[str, Tuple[float, float, int]]]] = {}
    for model in all_models:
        band_ci[model] = {}
        for b_idx, (band_name, _) in enumerate(BANDS):
            band_ci[model][band_name] = {"partial_obs": partial_obs_ci[band_name]}
            for metric in _applicable_metrics(model):
                if metric == "partial_obs":
                    continue
                band_ci[model][band_name][metric] = _summarize_bootstrap_draws(
                    boot_models[model][metric][:, b_idx]
                )

    # Prepare cells.csv
    cells_header = ("model", "season", "lead") + METRIC_COLUMNS
    cells_rows: List[List[str]] = []
    for model in all_models:
        m_cells = cell_metrics[model]
        for s_idx in range(N_SEASONS):
            season_num = str(s_idx + 1)
            for l_idx in range(N_LEADS):
                lead_num = str(l_idx + LEAD_START)
                row = [model, season_num, lead_num]
                for metric in METRIC_COLUMNS:
                    if metric in m_cells:
                        row.append(_fmt_float(float(m_cells[metric][s_idx, l_idx])))
                    else:
                        row.append("")
                cells_rows.append(row)

    # Prepare leads.csv
    leads_header = ("model", "lead") + METRIC_COLUMNS
    leads_rows: List[List[str]] = []
    for model in all_models:
        m_cells = cell_metrics[model]
        for l_idx in range(N_LEADS):
            lead_num = str(l_idx + LEAD_START)
            row = [model, lead_num]
            for metric in METRIC_COLUMNS:
                if metric in m_cells:
                    row.append(_fmt_float(float(np.mean(m_cells[metric][:, l_idx]))))
                else:
                    row.append("")
            leads_rows.append(row)

    # Prepare bands.csv
    bands_header: List[str] = ["model", "band"]
    bands_header.extend(METRIC_COLUMNS)
    for metric in METRIC_COLUMNS:
        bands_header.append("%s_lo" % metric)
        bands_header.append("%s_hi" % metric)
    for metric in METRIC_COLUMNS:
        bands_header.append("%s_undefined" % metric)

    bands_rows: List[List[str]] = []
    for model in all_models:
        m_cells = cell_metrics[model]
        for band_name, (lo_idx, hi_idx) in BANDS:
            row = [model, band_name]
            for metric in METRIC_COLUMNS:
                if metric in m_cells:
                    val = float(np.mean(m_cells[metric][:, lo_idx:hi_idx]))
                    row.append(_fmt_float(val))
                else:
                    row.append("")
            for metric in METRIC_COLUMNS:
                if metric in band_ci[model][band_name]:
                    ci_lo, ci_hi, _ = band_ci[model][band_name][metric]
                    row.append(_fmt_float(ci_lo))
                    row.append(_fmt_float(ci_hi))
                else:
                    row.append("")
                    row.append("")
            for metric in METRIC_COLUMNS:
                if metric in band_ci[model][band_name]:
                    _, _, undef = band_ci[model][band_name][metric]
                    row.append(_fmt_int(undef))
                else:
                    row.append("")
            bands_rows.append(row)

    # Prepare seasons.csv and seasonal AMJ vs DJF summary
    seasons_header = ("model", "band", "season", "season_name") + SEASON_ALL_METRICS
    seasons_rows: List[List[str]] = []
    seasonal_amj_vs_djf: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]] = {}

    for model in all_models:
        m_cells = cell_metrics[model]
        m_extra = season_extra_metrics[model]
        seasonal_amj_vs_djf[model] = {}

        for band_name, (lo_idx, hi_idx) in BANDS:
            amj_dict: Dict[str, Optional[float]] = {}
            djf_dict: Dict[str, Optional[float]] = {}
            diff_dict: Dict[str, Optional[float]] = {}

            for s_idx, s_name in enumerate(SEASON_NAMES):
                row = [model, band_name, str(s_idx + 1), s_name]
                for metric in SEASON_ALL_METRICS:
                    if metric in m_cells:
                        val = float(np.mean(m_cells[metric][s_idx, lo_idx:hi_idx]))
                        row.append(_fmt_float(val))
                    elif metric in m_extra:
                        val = float(np.mean(m_extra[metric][s_idx, lo_idx:hi_idx]))
                        row.append(_fmt_float(val))
                    else:
                        val = None
                        row.append("")

                    if s_idx == AMJ_INDEX:
                        amj_dict[metric] = val
                    elif s_idx == DJF_INDEX:
                        djf_dict[metric] = val
                seasons_rows.append(row)

            for metric in SEASON_ALL_METRICS:
                amj_v = amj_dict[metric]
                djf_v = djf_dict[metric]
                if amj_v is None or djf_v is None:
                    diff_dict[metric] = None
                else:
                    diff_dict[metric] = amj_v - djf_v

            seasonal_amj_vs_djf[model][band_name] = {
                "AMJ": amj_dict,
                "DJF": djf_dict,
                "amj_minus_djf": diff_dict,
            }

    # Build summary.json
    undefined_cells: Dict[str, Dict[str, int]] = {}
    undefined_boot_bands: Dict[str, Dict[str, Dict[str, int]]] = {}
    for model in all_models:
        app_metrics = _applicable_metrics(model)
        undefined_cells[model] = {
            metric: int(np.sum(~np.isfinite(cell_metrics[model][metric])))
            for metric in app_metrics
        }
        undefined_boot_bands[model] = {
            band_name: {
                metric: int(band_ci[model][band_name][metric][2])
                for metric in app_metrics
            }
            for band_name, _ in BANDS
        }

    summary_raw: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "models": list(all_models),
        "seeds": list(SEEDS),
        "n_years": N_YEARS,
        "n_seasons": N_SEASONS,
        "n_leads": N_LEADS,
        "bands": {
            band_name: [lo_idx + LEAD_START, hi_idx + LEAD_START - 1]
            for band_name, (lo_idx, hi_idx) in BANDS
        },
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "block_length": BLOCK_LEN,
            "n_draws": n_draws_i,
            "ci_percentiles": [2.5, 97.5],
            "conditional_note": (
                "Cross-basin counterfactuals use fixed pre-swapped wrong-year donor "
                "pairings ((i + %d) mod %d); bootstrap confidence intervals measure "
                "year-sampling sensitivity conditional on those fixed donor pairings."
                % (DONOR_YEAR_SHIFT, N_YEARS)
            ),
        },
        "verification": {
            "eval_atol": EVAL_ATOL,
            "ref_atol": REF_ATOL,
            "sha256_verified_files": int(sha256_verified_files),
            "max_eval_abs_diff": max_eval_abs_diff,
        },
        "undefined_counts": {
            "cells": undefined_cells,
            "bootstrap_bands": undefined_boot_bands,
        },
        "seasonal_amj_vs_djf": seasonal_amj_vs_djf,
    }
    summary = _json_safe(summary_raw)

    # Atomic writes (all validation and computation succeeded)
    _atomic_write_text(out_path / "cells.csv", _render_csv(cells_header, cells_rows))
    _atomic_write_text(out_path / "leads.csv", _render_csv(leads_header, leads_rows))
    _atomic_write_text(out_path / "bands.csv", _render_csv(bands_header, bands_rows))
    _atomic_write_text(
        out_path / "seasons.csv", _render_csv(seasons_header, seasons_rows)
    )
    _atomic_write_text(
        out_path / "summary.json",
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
    )

    return summary


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer, got %r" % (raw,))
    if val < 1:
        raise argparse.ArgumentTypeError("expected a positive integer, got %d" % val)
    return val


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for ocean.diagnose."""
    parser = argparse.ArgumentParser(
        description="Compute physical diagnostics for ocean-only Nino3.4 hindcasts."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Run directory containing eval/ and physical/ artifacts.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (defaults to <root>/diagnostics).",
    )
    parser.add_argument(
        "--draws",
        type=_positive_int,
        default=DEFAULT_DRAWS,
        help="Number of synchronous circular block bootstrap draws.",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        help="Bootstrap batch size.",
    )
    args = parser.parse_args(argv)
    out_dir = args.out if args.out is not None else args.root / "diagnostics"
    diagnose_run(
        root=args.root,
        out=out_dir,
        n_draws=args.draws,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
