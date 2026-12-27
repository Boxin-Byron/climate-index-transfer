"""Standalone round-1 evaluation metrics for Niño3.4 ocean memory experiments.

Public API
----------
run_metrics(pred, truth, primary, out, *, n_boot=10000, seed=20261226) -> dict
    pred : Mapping[str, array_like] or str / os.PathLike pointing to an .npz file.
        When pred is an .npz path, truth=None loads "truth" from the archive;
        if truth is also passed, it is validated and checked for exact equality
        against any embedded "truth" array.
        When pred is a Mapping, truth may be passed explicitly (or omitted if
        "truth" is present inside pred); if both are provided, they must match
        exactly. Caller mappings and arrays are never mutated.
    primary : str
        Name of the primary candidate model present in pred (cannot be "truth").
    out : str or os.PathLike
        New output directory (must not already exist). Only aggregate CSVs and
        gate.json are written; no raw arrays or filesystem paths are persisted.
    n_boot : int, default 10000
        Number of synchronous circular 3-year block bootstrap draws.
    seed : int, default 20261226
        Seed for numpy.random.default_rng.

CLI
---
python -B -m ocean_memory.metrics --pred FILE.npz --primary B --out DIR
    [--n-boot 10000] [--seed 20261226]

Dimension convention
--------------------
- truth, Ham : (34, 12, 22) = (target_start_year, season_first_month_1..12, lead_2..23)
- other models : (5, 34, 12, 22) = (member_0..4, target_start_year, season_1..12, lead_2..23)

Aggregation conventions
-----------------------
- Ensemble mean first (axis=0 over 5 members), then score each cell across 34 years.
- Population SD/variance uses ddof=0.
- Group summaries average per-cell metrics equally: rmse is mean_rmse (mean of
  per-cell RMSEs), distinct from mse (mean_mse, mean of per-cell MSEs).
- MSE absolute decomposition per cell:
  mse == mse_bias2 + mse_reg + mse_uncorr
       = bias^2 + (pred_sd - r * obs_sd)^2 + obs_sd^2 * (1 - r^2)
- Constant obs or pred yields NaN for undefined metrics (never spurious r=0),
  explicitly counted via n_*_undef columns; undefined values propagate as NaN
  into aggregates and can never satisfy advancement gates.
- This module remains importable when NumPy is unavailable; NumPy is imported
  lazily inside execution functions. Compatible with Python 3.9+ and NumPy 1.21.5.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import unicodedata
import zipfile

N_YEARS = 34
N_SEASONS = 12
N_LEADS = 22
N_CELLS = N_SEASONS * N_LEADS
N_MEMBERS = 5
MIN_LEAD = 2
MAX_LEAD = 23
LEADS: Tuple[int, ...] = tuple(range(MIN_LEAD, MAX_LEAD + 1))
SEASONS: Tuple[int, ...] = tuple(range(1, N_SEASONS + 1))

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
GLOBAL_BAND = "2-23"

ORIGIN_SEASONS: Tuple[str, ...] = ("JFM", "AMJ", "JAS", "OND")

MIN_LEAD_WINS = 20
MIN_SEASON_WINS = 11
MIN_CELL_WINS = 212

DEFAULT_N_BOOT = 10000
DEFAULT_SEED = 20261226
BLOCK_LEN = 3
BOOTSTRAP_CHUNK_SIZE = 500
MARGINAL_PERCENTILES: Tuple[float, float] = (2.5, 97.5)
BONF_PERCENTILES: Tuple[float, float] = (0.625, 99.375)

KNOWN_MODEL_ORDER: Tuple[str, ...] = ("A", "B", "C", "Hu", "Ham")
REFERENCE_ORDER: Tuple[str, ...] = ("Ham", "Hu", "B", "C")
RESERVED_CANONICAL_NAMES: Dict[str, str] = {
    "truth": "truth",
    "ham": "Ham",
    "hu": "Hu",
    "b": "B",
    "c": "C",
}

_FOLD_SEP_RE = re.compile(r"[\s_\-]+")
_TINY_VAR_REL_TOL = 1e-11

CELLS_FIELDS: Tuple[str, ...] = (
    "model",
    "lead",
    "season",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "obs_sd",
    "nrmse",
    "pred_sd",
    "mse",
    "mse_bias2",
    "mse_reg",
    "mse_uncorr",
    "mse_decomp_err",
    "origin_month",
    "origin_season",
    "n_r_undef",
    "n_sd_ratio_undef",
    "n_nrmse_undef",
)

LEADS_FIELDS: Tuple[str, ...] = (
    "model",
    "lead",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "nrmse",
    "obs_sd",
    "pred_sd",
    "mse",
    "mse_bias2",
    "mse_reg",
    "mse_uncorr",
    "mse_decomp_err",
    "n_cells",
    "n_r_undef",
    "n_sd_ratio_undef",
    "n_nrmse_undef",
)

SEASONS_FIELDS: Tuple[str, ...] = (
    "model",
    "season",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "nrmse",
    "obs_sd",
    "pred_sd",
    "mse",
    "mse_bias2",
    "mse_reg",
    "mse_uncorr",
    "mse_decomp_err",
    "n_cells",
    "n_r_undef",
    "n_sd_ratio_undef",
    "n_nrmse_undef",
)

BANDS_FIELDS: Tuple[str, ...] = (
    "model",
    "band",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "nrmse",
    "obs_sd",
    "pred_sd",
    "mse",
    "mse_bias2",
    "mse_reg",
    "mse_uncorr",
    "mse_decomp_err",
    "n_cells",
    "n_r_undef",
    "n_sd_ratio_undef",
    "n_nrmse_undef",
    "member_mean_mse",
    "ens_var",
    "ens_spread_gap",
    "ens_decomp_err",
)

ORIGINS_FIELDS: Tuple[str, ...] = (
    "model",
    "band",
    "origin_season",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "nrmse",
    "obs_sd",
    "pred_sd",
    "mse",
    "mse_bias2",
    "mse_reg",
    "mse_uncorr",
    "mse_decomp_err",
    "n_cells",
    "n_r_undef",
    "n_sd_ratio_undef",
    "n_nrmse_undef",
)

SEEDS_FIELDS: Tuple[str, ...] = (
    "model",
    "seed",
    "band",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "nrmse",
    "obs_sd",
    "pred_sd",
    "mse",
    "mse_bias2",
    "mse_reg",
    "mse_uncorr",
    "mse_decomp_err",
    "n_cells",
    "n_r_undef",
    "n_sd_ratio_undef",
    "n_nrmse_undef",
)

SEEDS_LOO_FIELDS: Tuple[str, ...] = (
    "model",
    "dropped_seed",
    "band",
    "r",
    "rmse",
    "bias",
    "sd_ratio",
    "nrmse",
    "obs_sd",
    "pred_sd",
    "mse",
    "mse_bias2",
    "mse_reg",
    "mse_uncorr",
    "mse_decomp_err",
    "delta_r_vs_full",
    "delta_rmse_vs_full",
    "delta_mse_vs_full",
    "n_cells",
    "n_r_undef",
    "n_sd_ratio_undef",
    "n_nrmse_undef",
)

COVERAGE_FIELDS: Tuple[str, ...] = (
    "model",
    "reference",
    "band",
    "lead_wins",
    "lead_total",
    "season_wins",
    "season_total",
    "cell_wins",
    "cell_total",
    "r_lead_wins",
    "rmse_lead_wins",
    "r_season_wins",
    "rmse_season_wins",
    "r_cell_wins",
    "rmse_cell_wins",
    "n_lead_r_undef",
    "n_season_r_undef",
    "n_cell_r_undef",
    "global_r_win",
    "global_rmse_win",
    "global_win",
    "all_cells_finite",
    "coverage_met",
)

COMPARISONS_FIELDS: Tuple[str, ...] = (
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
    "delta_mse",
    "mse_lo",
    "mse_hi",
    "delta_mse_bias2",
    "mse_bias2_lo",
    "mse_bias2_hi",
    "delta_mse_reg",
    "mse_reg_lo",
    "mse_reg_hi",
    "delta_mse_uncorr",
    "mse_uncorr_lo",
    "mse_uncorr_hi",
    "n_boot",
    "r_n_undef_boot",
    "rmse_n_undef_boot",
    "mse_n_undef_boot",
    "mse_bias2_n_undef_boot",
    "mse_reg_n_undef_boot",
    "mse_uncorr_n_undef_boot",
)


def _require_numpy() -> Any:
    """Import and return numpy lazily so this module imports without numpy."""
    import numpy as np

    return np


def _normalize_name(name: str) -> str:
    return _FOLD_SEP_RE.sub("", unicodedata.normalize("NFKC", name).casefold())


def _validate_name(name: Any) -> str:
    if not isinstance(name, str):
        raise ValueError(f"Name must be a string, got {type(name).__name__}")
    if name == "":
        raise ValueError("Empty model/key name is not allowed")
    if name != name.strip():
        raise ValueError(f"Leading or trailing whitespace is not allowed in name: {name!r}")
    if name in (".", ".."):
        raise ValueError(f"Reserved path-like name is not allowed: {name!r}")
    for ch in name:
        if ord(ch) < 32 or ord(ch) == 127 or ch in ("/", "\\"):
            raise ValueError(f"Disallowed character in name: {name!r}")
    return name


def _validate_name_collection(names: Sequence[Any]) -> None:
    seen_exact: set[str] = set()
    seen_casefold: Dict[str, str] = {}
    seen_folded: Dict[str, str] = {}

    for raw in names:
        name = _validate_name(raw)
        if name in seen_exact:
            raise ValueError(f"Duplicate name detected: {name!r}")
        seen_exact.add(name)

        cf = unicodedata.normalize("NFKC", name).casefold()
        if cf in seen_casefold:
            raise ValueError(
                f"Ambiguous case/Unicode-duplicate names: {seen_casefold[cf]!r} and {name!r}"
            )
        seen_casefold[cf] = name

        folded = _normalize_name(name)
        if folded == "":
            raise ValueError(f"Name collapses to empty string after normalization: {name!r}")
        if folded in seen_folded:
            raise ValueError(
                f"Ambiguous normalized duplicate names: {seen_folded[folded]!r} and {name!r}"
            )
        seen_folded[folded] = name

        if folded in RESERVED_CANONICAL_NAMES and name != RESERVED_CANONICAL_NAMES[folded]:
            expected = RESERVED_CANONICAL_NAMES[folded]
            raise ValueError(
                f"Ambiguous variant of reserved name {expected!r}: got {name!r}"
            )


def _validate_int_param(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool), got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_array(arr: Any, expected_shape: Tuple[int, ...], label: str, np: Any) -> Any:
    if np.ma.isMaskedArray(arr):
        raise ValueError(f"Masked array is not allowed for {label!r}")
    a = np.asarray(arr)
    if a.ndim != len(expected_shape) or tuple(a.shape) != expected_shape:
        raise ValueError(
            f"Invalid shape for {label!r}: expected {expected_shape}, got {tuple(a.shape)}"
        )
    if np.iscomplexobj(a):
        raise ValueError(f"Complex dtype is not allowed for {label!r}: {a.dtype}")
    if not (np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.floating)):
        raise ValueError(
            f"Non-real numeric dtype is not allowed for {label!r}: {a.dtype}"
        )
    out = np.array(a, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Non-finite values (NaN/Inf) are not allowed for {label!r}")
    return out


def _load_npz_safe(path: Path, np: Any) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction .npz file not found: {path.name}")
    with open(path, "rb") as fh:
        with zipfile.ZipFile(fh, "r") as zf:
            infos = zf.infolist()
            seen_entries: set[str] = set()
            keys: List[str] = []
            for info in infos:
                entry = info.filename
                if entry in seen_entries:
                    raise ValueError(f"Duplicate entry in .npz archive: {entry!r}")
                seen_entries.add(entry)
                if "/" in entry or "\\" in entry or not entry.endswith(".npy"):
                    raise ValueError(f"Unexpected entry in .npz archive: {entry!r}")
                keys.append(entry[:-4])
            _validate_name_collection(keys)

        fh.seek(0)
        with np.load(fh, allow_pickle=False) as npz:
            if not isinstance(npz, np.lib.npyio.NpzFile):
                raise ValueError("Input path did not load as an .npz archive")
            loaded_keys = list(npz.files)
            if set(loaded_keys) != set(keys) or len(loaded_keys) != len(keys):
                raise ValueError("Archive keys mismatch between zip directory and np.load")
            arrays: Dict[str, Any] = {}
            for key in keys:
                raw = npz[key]
                expected = (
                    (N_YEARS, N_SEASONS, N_LEADS)
                    if key in ("truth", "Ham")
                    else (N_MEMBERS, N_YEARS, N_SEASONS, N_LEADS)
                )
                arrays[key] = _validate_array(raw, expected, key, np)
    return arrays


def _prepare_inputs(
    pred: Union[Mapping[str, Any], str, os.PathLike],
    truth: Any,
    primary: Any,
    np: Any,
) -> Tuple[Dict[str, Any], Any, List[str], str, str, str]:
    primary_name = _validate_name(primary)
    if primary_name == "truth":
        raise ValueError("primary cannot be 'truth'")

    raw_arrays: Dict[str, Any] = {}
    if isinstance(pred, (str, os.PathLike)):
        pred_mode = "npz"
        raw_arrays = _load_npz_safe(Path(pred), np)
        has_embedded_truth = "truth" in raw_arrays
        if truth is None:
            if not has_embedded_truth:
                raise ValueError("Missing 'truth' array in .npz archive and truth argument is None")
            truth_arr = raw_arrays.pop("truth")
            truth_source = "npz"
        else:
            ext_truth = _validate_array(truth, (N_YEARS, N_SEASONS, N_LEADS), "truth", np)
            if has_embedded_truth:
                emb_truth = raw_arrays.pop("truth")
                if not np.array_equal(ext_truth, emb_truth):
                    raise ValueError("Provided truth array disagrees with 'truth' stored in .npz")
                truth_source = "argument_verified_against_npz"
            else:
                truth_source = "argument"
            truth_arr = ext_truth
    elif isinstance(pred, Mapping):
        pred_mode = "mapping"
        keys = list(pred.keys())
        _validate_name_collection(keys)
        for key in keys:
            val = pred[key]
            expected = (
                (N_YEARS, N_SEASONS, N_LEADS)
                if key in ("truth", "Ham")
                else (N_MEMBERS, N_YEARS, N_SEASONS, N_LEADS)
            )
            raw_arrays[key] = _validate_array(val, expected, key, np)

        has_embedded_truth = "truth" in raw_arrays
        if truth is None:
            if not has_embedded_truth:
                raise ValueError("truth argument is None and 'truth' is not present in pred mapping")
            truth_arr = raw_arrays.pop("truth")
            truth_source = "mapping"
        else:
            ext_truth = _validate_array(truth, (N_YEARS, N_SEASONS, N_LEADS), "truth", np)
            if has_embedded_truth:
                emb_truth = raw_arrays.pop("truth")
                if not np.array_equal(ext_truth, emb_truth):
                    raise ValueError("Provided truth array disagrees with 'truth' in pred mapping")
                truth_source = "argument_verified_against_mapping"
            else:
                truth_source = "argument"
            truth_arr = ext_truth
    else:
        raise TypeError(
            f"pred must be a Mapping or .npz file path, got {type(pred).__name__}"
        )

    if not raw_arrays:
        raise ValueError("No forecast models found in pred")
    if primary_name not in raw_arrays:
        raise ValueError(f"primary model {primary_name!r} not found in available models")

    ordered = [m for m in KNOWN_MODEL_ORDER if m in raw_arrays]
    extras = sorted(m for m in raw_arrays if m not in KNOWN_MODEL_ORDER)
    models_scored = ordered + extras
    return raw_arrays, truth_arr, models_scored, primary_name, pred_mode, truth_source


def _origin_month(season: int, lead: int) -> int:
    return ((season - lead) % 12) + 1


def _origin_season_name(origin_month: int) -> str:
    return ORIGIN_SEASONS[(origin_month - 1) // 3]


def _cell_stats(pred: Any, obs: Any, np: Any) -> Dict[str, Any]:
    """Compute per-cell metrics across axis=0 (34 years) in float64."""
    diff = pred - obs
    bias = np.mean(diff, axis=0)
    mse = np.mean(diff * diff, axis=0)
    rmse = np.sqrt(mse)

    obs_ref = obs[0:1, :, :]
    pred_ref = pred[0:1, :, :]
    obs_const = np.all(obs == obs_ref, axis=0)
    pred_const = np.all(pred == pred_ref, axis=0)

    obs_s = obs - obs_ref
    pred_s = pred - pred_ref
    obs_c = obs_s - np.mean(obs_s, axis=0, keepdims=True)
    pred_c = pred_s - np.mean(pred_s, axis=0, keepdims=True)

    obs_var = np.where(obs_const, 0.0, np.mean(obs_c * obs_c, axis=0))
    pred_var = np.where(pred_const, 0.0, np.mean(pred_c * pred_c, axis=0))
    obs_sd = np.sqrt(obs_var)
    pred_sd = np.sqrt(pred_var)

    obs_pos = obs_sd > 0.0
    pred_pos = pred_sd > 0.0
    r_def = obs_pos & pred_pos

    sd_ratio = np.full((N_SEASONS, N_LEADS), np.nan, dtype=np.float64)
    sd_ratio[obs_pos] = pred_sd[obs_pos] / obs_sd[obs_pos]

    nrmse = np.full((N_SEASONS, N_LEADS), np.nan, dtype=np.float64)
    nrmse[obs_pos] = rmse[obs_pos] / obs_sd[obs_pos]

    cov = np.mean(pred_c * obs_c, axis=0)
    r = np.full((N_SEASONS, N_LEADS), np.nan, dtype=np.float64)
    r[r_def] = np.clip(cov[r_def] / (pred_sd[r_def] * obs_sd[r_def]), -1.0, 1.0)

    mse_bias2 = bias * bias
    mse_reg = np.full((N_SEASONS, N_LEADS), np.nan, dtype=np.float64)
    mse_uncorr = np.full((N_SEASONS, N_LEADS), np.nan, dtype=np.float64)
    mse_decomp_err = np.full((N_SEASONS, N_LEADS), np.nan, dtype=np.float64)

    mse_reg[r_def] = (pred_sd[r_def] - r[r_def] * obs_sd[r_def]) ** 2
    mse_uncorr[r_def] = obs_var[r_def] * (1.0 - r[r_def] ** 2)
    mse_decomp_err[r_def] = mse[r_def] - (
        mse_bias2[r_def] + mse_reg[r_def] + mse_uncorr[r_def]
    )

    return {
        "r": r,
        "rmse": rmse,
        "bias": bias,
        "sd_ratio": sd_ratio,
        "obs_sd": obs_sd,
        "pred_sd": pred_sd,
        "nrmse": nrmse,
        "mse": mse,
        "mse_bias2": mse_bias2,
        "mse_reg": mse_reg,
        "mse_uncorr": mse_uncorr,
        "mse_decomp_err": mse_decomp_err,
        "r_undef": ~r_def,
        "sd_ratio_undef": ~obs_pos,
        "nrmse_undef": ~obs_pos,
    }


def _aggregate_metrics(stats: Dict[str, Any], mask: Any, np: Any) -> Dict[str, Any]:
    """Equal-weight mean over masked cells; any NaN propagates cleanly."""
    n_cells = int(np.sum(mask))
    if n_cells == 0:
        return {
            "r": math.nan,
            "rmse": math.nan,
            "bias": math.nan,
            "sd_ratio": math.nan,
            "nrmse": math.nan,
            "obs_sd": math.nan,
            "pred_sd": math.nan,
            "mse": math.nan,
            "mse_bias2": math.nan,
            "mse_reg": math.nan,
            "mse_uncorr": math.nan,
            "mse_decomp_err": math.nan,
            "n_cells": 0,
            "n_r_undef": 0,
            "n_sd_ratio_undef": 0,
            "n_nrmse_undef": 0,
        }

    def _mean(key: str) -> float:
        return float(np.mean(stats[key][mask]))

    return {
        "r": _mean("r"),
        "rmse": _mean("rmse"),
        "bias": _mean("bias"),
        "sd_ratio": _mean("sd_ratio"),
        "nrmse": _mean("nrmse"),
        "obs_sd": _mean("obs_sd"),
        "pred_sd": _mean("pred_sd"),
        "mse": _mean("mse"),
        "mse_bias2": _mean("mse_bias2"),
        "mse_reg": _mean("mse_reg"),
        "mse_uncorr": _mean("mse_uncorr"),
        "mse_decomp_err": _mean("mse_decomp_err"),
        "n_cells": n_cells,
        "n_r_undef": int(np.sum(stats["r_undef"][mask])),
        "n_sd_ratio_undef": int(np.sum(stats["sd_ratio_undef"][mask])),
        "n_nrmse_undef": int(np.sum(stats["nrmse_undef"][mask])),
    }


def _ensemble_decomp(
    members: Any,
    ens_mse_cells: Any,
    obs: Any,
    mask: Any,
    np: Any,
) -> Dict[str, float]:
    """Verify member_mean_mse - ens_mse == mean population variance across members."""
    member_mses = []
    for idx in range(members.shape[0]):
        diff = members[idx] - obs
        member_mses.append(float(np.mean((diff * diff)[:, mask])))
    member_mean_mse = float(np.mean(member_mses))
    ens_mse = float(np.mean(ens_mse_cells[mask]))
    ens_var_cells = np.mean(np.var(members, axis=0, ddof=0), axis=0)
    ens_var = float(np.mean(ens_var_cells[mask]))
    gap = member_mean_mse - ens_mse
    return {
        "member_mean_mse": member_mean_mse,
        "ens_var": ens_var,
        "ens_spread_gap": gap,
        "ens_decomp_err": gap - ens_var,
    }


def _weighted_moments(
    x_flat: Any,
    counts: Any,
    w: Any,
    np: Any,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Compute weighted mean offset and population variance for a bootstrap chunk."""
    x_ref = x_flat[0:1, :]
    x_s = x_flat - x_ref
    x_s_mean = np.mean(x_s, axis=0, keepdims=True)
    x_mean = x_ref + x_s_mean
    x_c = x_s - x_s_mean

    mu = w @ x_c
    e2 = w @ (x_c * x_c)
    var = np.maximum(e2 - mu * mu, 0.0)

    const_cols = np.all(x_flat == x_ref, axis=0)
    var[:, const_cols] = 0.0

    scale = np.max(np.abs(x_c), axis=0)
    suspect = (
        var <= _TINY_VAR_REL_TOL * np.maximum(e2, scale[None, :] ** 2)
    ) & (~const_cols[None, :])
    if np.any(suspect):
        for bi, cj in np.argwhere(suspect):
            act = counts[bi] > 0
            vals = x_flat[act, cj]
            if np.all(vals == vals[0]):
                var[bi, cj] = 0.0
                mu[bi, cj] = float((vals[0] - x_ref[0, cj]) - x_s_mean[0, cj])
            else:
                w_act = w[bi, act]
                v_ref = vals[0]
                vs = vals - v_ref
                m_act = float(np.sum(w_act * vs))
                var[bi, cj] = max(float(np.sum(w_act * (vs - m_act) ** 2)), 0.0)
                mu[bi, cj] = float((v_ref - x_ref[0, cj]) + m_act - x_s_mean[0, cj])

    return mu, var, x_mean, x_c, suspect


def _comparison_pairs(models_scored: Sequence[str], primary: str) -> List[Tuple[str, str]]:
    """Build ordered, deduplicated comparison pairs."""
    model_set = set(models_scored)
    pairs: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()

    def _add(cand: str, ref: str) -> None:
        if cand in model_set and ref in model_set and cand != ref:
            pair = (cand, ref)
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)

    _add("C", "B")
    _add("B", "Ham")

    for model in models_scored:
        if model not in ("B", "C", "Ham", "Hu"):
            for ref in ("B", "C", "Ham", "Hu"):
                _add(model, ref)

    for ref in REFERENCE_ORDER:
        _add(primary, ref)

    return pairs


def _summarize_bootstrap_draws(
    draws: Any,
    is_primary_global: bool,
    np: Any,
) -> Dict[str, Any]:
    finite = np.isfinite(draws)
    n_valid = int(np.sum(finite))
    n_undef = int(draws.size - n_valid)
    result: Dict[str, Any] = {"n_undef": n_undef}
    if n_valid == 0:
        result["lo"] = math.nan
        result["hi"] = math.nan
        if is_primary_global:
            result["bonf_lo"] = math.nan
            result["bonf_hi"] = math.nan
        return result

    valid = draws[finite]
    q_lo, q_hi = np.percentile(valid, list(MARGINAL_PERCENTILES))
    result["lo"] = float(q_lo)
    result["hi"] = float(q_hi)
    if is_primary_global:
        b_lo, b_hi = np.percentile(valid, list(BONF_PERCENTILES))
        result["bonf_lo"] = float(b_lo)
        result["bonf_hi"] = float(b_hi)
    return result


def _run_bootstrap(
    ens_preds: Dict[str, Any],
    truth: Any,
    pairs: Sequence[Tuple[str, str]],
    band_indices: Dict[str, Any],
    primary: str,
    n_boot: int,
    seed: int,
    np: Any,
) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Run synchronous circular 3-year block bootstrap with shared draw weights."""
    if not pairs:
        return {}

    needed_models = sorted({m for pair in pairs for m in pair})
    boot_metrics = ("r", "rmse", "mse", "mse_bias2", "mse_reg", "mse_uncorr")

    band_draws: Dict[str, Dict[str, Dict[str, Any]]] = {
        m: {
            band_name: {k: np.empty(n_boot, dtype=np.float64) for k in boot_metrics}
            for band_name, _, _ in BANDS
        }
        for m in needed_models
    }

    obs_flat = truth.reshape(N_YEARS, N_CELLS)
    pred_flats = {m: ens_preds[m].reshape(N_YEARS, N_CELLS) for m in needed_models}
    diff_flats = {m: pred_flats[m] - obs_flat for m in needed_models}

    n_blocks = (N_YEARS + BLOCK_LEN - 1) // BLOCK_LEN
    offsets = np.arange(BLOCK_LEN, dtype=np.int64)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, N_YEARS, size=(n_boot, n_blocks))

    for b0 in range(0, n_boot, BOOTSTRAP_CHUNK_SIZE):
        b1 = min(b0 + BOOTSTRAP_CHUNK_SIZE, n_boot)
        c_len = b1 - b0

        s_chunk = starts[b0:b1]
        idx = (s_chunk[:, :, None] + offsets[None, None, :]) % N_YEARS
        idx = idx.reshape(c_len, n_blocks * BLOCK_LEN)[:, :N_YEARS]

        counts = np.zeros((c_len, N_YEARS), dtype=np.int64)
        rows = np.repeat(np.arange(c_len, dtype=np.int64), N_YEARS)
        np.add.at(counts, (rows, idx.ravel()), 1)
        w = counts.astype(np.float64) / float(N_YEARS)

        mu_o, var_o, _o_mean, o_c, o_suspect = _weighted_moments(obs_flat, counts, w, np)
        o_sd = np.sqrt(var_o)

        for model in needed_models:
            pf = pred_flats[model]
            df = diff_flats[model]

            mu_p, var_p, _p_mean, p_c, p_suspect = _weighted_moments(pf, counts, w, np)
            p_sd = np.sqrt(var_p)

            cov_po = (w @ (p_c * o_c)) - (mu_p * mu_o)
            po_fix = (o_suspect | p_suspect) & (o_sd > 0.0) & (p_sd > 0.0)
            if np.any(po_fix):
                for bi, cj in np.argwhere(po_fix):
                    act = counts[bi] > 0
                    w_act = w[bi, act]
                    p_act = pf[act, cj]
                    o_act = obs_flat[act, cj]
                    ps = p_act - p_act[0]
                    os_ = o_act - o_act[0]
                    pm = float(np.sum(w_act * ps))
                    om = float(np.sum(w_act * os_))
                    cov_po[bi, cj] = float(np.sum(w_act * (ps - pm) * (os_ - om)))

            r_def = (o_sd > 0.0) & (p_sd > 0.0)
            r = np.full((c_len, N_CELLS), np.nan, dtype=np.float64)
            r[r_def] = np.clip(cov_po[r_def] / (p_sd[r_def] * o_sd[r_def]), -1.0, 1.0)

            mu_d, var_d, d_mean, _d_c, d_suspect = _weighted_moments(df, counts, w, np)
            bias = d_mean + mu_d
            if np.any(d_suspect):
                for bi, cj in np.argwhere(d_suspect):
                    act = counts[bi] > 0
                    d_act = df[act, cj]
                    v0 = d_act[0]
                    bias[bi, cj] = float(v0 + np.sum(w[bi, act] * (d_act - v0)))

            mse_bias2 = bias * bias
            mse = mse_bias2 + var_d
            rmse = np.sqrt(mse)

            mse_reg = np.full((c_len, N_CELLS), np.nan, dtype=np.float64)
            mse_uncorr = np.full((c_len, N_CELLS), np.nan, dtype=np.float64)
            mse_reg[r_def] = (p_sd[r_def] - r[r_def] * o_sd[r_def]) ** 2
            mse_uncorr[r_def] = var_o[r_def] * (1.0 - r[r_def] ** 2)

            cell_arrays = {
                "r": r,
                "rmse": rmse,
                "mse": mse,
                "mse_bias2": mse_bias2,
                "mse_reg": mse_reg,
                "mse_uncorr": mse_uncorr,
            }
            for band_name, _, _ in BANDS:
                b_idx = band_indices[band_name]
                target = band_draws[model][band_name]
                for metric in boot_metrics:
                    target[metric][b0:b1] = np.mean(cell_arrays[metric][:, b_idx], axis=1)

    results: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for cand, ref in pairs:
        for band_name, _, _ in BANDS:
            is_primary_global = (
                cand == primary
                and cand not in ("Ham", "Hu")
                and ref in ("Ham", "Hu")
                and band_name == GLOBAL_BAND
            )
            entry: Dict[str, Any] = {}
            for metric in boot_metrics:
                delta_draws = band_draws[cand][band_name][metric] - band_draws[ref][band_name][metric]
                entry[metric] = _summarize_bootstrap_draws(
                    delta_draws,
                    is_primary_global=is_primary_global and metric in ("r", "rmse"),
                    np=np,
                )
            results[(cand, ref, band_name)] = entry
    return results


def _strict_gt(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and (a > b)


def _strict_lt(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and (a < b)


def _evaluate_coverage(
    model_cell_stats: Dict[str, Dict[str, Any]],
    models_scored: Sequence[str],
    band_masks: Dict[str, Any],
    np: Any,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str, str], Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    candidates = [m for m in models_scored if m not in ("Ham", "Hu")]
    for cand in candidates:
        c_stats = model_cell_stats[cand]
        for ref in REFERENCE_ORDER:
            if ref not in model_cell_stats or ref == cand:
                continue
            r_stats = model_cell_stats[ref]
            for band_name, lead_lo, lead_hi in BANDS:
                b_mask = band_masks[band_name]
                lead_total = lead_hi - lead_lo + 1
                season_total = N_SEASONS
                cell_total = int(np.sum(b_mask))

                r_lead_wins = 0
                rmse_lead_wins = 0
                lead_wins = 0
                n_lead_r_undef = 0
                for lead in range(lead_lo, lead_hi + 1):
                    l_idx = lead - MIN_LEAD
                    cr = float(np.mean(c_stats["r"][:, l_idx]))
                    rr = float(np.mean(r_stats["r"][:, l_idx]))
                    ce = float(np.mean(c_stats["rmse"][:, l_idx]))
                    re_ = float(np.mean(r_stats["rmse"][:, l_idx]))
                    if not (math.isfinite(cr) and math.isfinite(rr)):
                        n_lead_r_undef += 1
                    rw = _strict_gt(cr, rr)
                    ew = _strict_lt(ce, re_)
                    r_lead_wins += int(rw)
                    rmse_lead_wins += int(ew)
                    lead_wins += int(rw and ew)

                r_season_wins = 0
                rmse_season_wins = 0
                season_wins = 0
                n_season_r_undef = 0
                l_start = lead_lo - MIN_LEAD
                l_end = lead_hi - MIN_LEAD + 1
                for s_idx in range(N_SEASONS):
                    cr = float(np.mean(c_stats["r"][s_idx, l_start:l_end]))
                    rr = float(np.mean(r_stats["r"][s_idx, l_start:l_end]))
                    ce = float(np.mean(c_stats["rmse"][s_idx, l_start:l_end]))
                    re_ = float(np.mean(r_stats["rmse"][s_idx, l_start:l_end]))
                    if not (math.isfinite(cr) and math.isfinite(rr)):
                        n_season_r_undef += 1
                    rw = _strict_gt(cr, rr)
                    ew = _strict_lt(ce, re_)
                    r_season_wins += int(rw)
                    rmse_season_wins += int(ew)
                    season_wins += int(rw and ew)

                c_r_b = c_stats["r"][b_mask]
                r_r_b = r_stats["r"][b_mask]
                c_e_b = c_stats["rmse"][b_mask]
                r_e_b = r_stats["rmse"][b_mask]

                r_fin_mask = np.isfinite(c_r_b) & np.isfinite(r_r_b)
                e_fin_mask = np.isfinite(c_e_b) & np.isfinite(r_e_b)
                n_cell_r_undef = int(np.sum(~r_fin_mask))

                r_cell_win_mask = r_fin_mask & (c_r_b > r_r_b)
                e_cell_win_mask = e_fin_mask & (c_e_b < r_e_b)

                r_cell_wins = int(np.sum(r_cell_win_mask))
                rmse_cell_wins = int(np.sum(e_cell_win_mask))
                cell_wins = int(np.sum(r_cell_win_mask & e_cell_win_mask))

                all_cells_finite = bool(np.all(r_fin_mask & e_fin_mask))
                global_cr = float(np.mean(c_r_b))
                global_rr = float(np.mean(r_r_b))
                global_ce = float(np.mean(c_e_b))
                global_re = float(np.mean(r_e_b))
                global_r_win = _strict_gt(global_cr, global_rr)
                global_rmse_win = _strict_lt(global_ce, global_re)
                global_win = bool(global_r_win and global_rmse_win)

                coverage_met: Optional[bool]
                if band_name == GLOBAL_BAND:
                    coverage_met = bool(
                        global_win
                        and all_cells_finite
                        and lead_wins >= MIN_LEAD_WINS
                        and season_wins >= MIN_SEASON_WINS
                        and cell_wins >= MIN_CELL_WINS
                    )
                else:
                    coverage_met = None

                row: Dict[str, Any] = {
                    "model": cand,
                    "reference": ref,
                    "band": band_name,
                    "lead_wins": lead_wins,
                    "lead_total": lead_total,
                    "season_wins": season_wins,
                    "season_total": season_total,
                    "cell_wins": cell_wins,
                    "cell_total": cell_total,
                    "r_lead_wins": r_lead_wins,
                    "rmse_lead_wins": rmse_lead_wins,
                    "r_season_wins": r_season_wins,
                    "rmse_season_wins": rmse_season_wins,
                    "r_cell_wins": r_cell_wins,
                    "rmse_cell_wins": rmse_cell_wins,
                    "n_lead_r_undef": n_lead_r_undef,
                    "n_season_r_undef": n_season_r_undef,
                    "n_cell_r_undef": n_cell_r_undef,
                    "global_r_win": global_r_win,
                    "global_rmse_win": global_rmse_win,
                    "global_win": global_win,
                    "all_cells_finite": all_cells_finite,
                    "coverage_met": coverage_met,
                }
                rows.append(row)
                lookup[(cand, ref, band_name)] = row

    return rows, lookup


def _json_num(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f):
        return None
    if not math.isfinite(f):
        raise ValueError(f"Unexpected infinite value in JSON output: {val!r}")
    return f


def _build_gate_payload(
    primary: str,
    models_scored: Sequence[str],
    coverage_lookup: Dict[Tuple[str, str, str], Dict[str, Any]],
    comp_lookup: Dict[Tuple[str, str, str], Dict[str, Any]],
    model_global_bands: Dict[str, Dict[str, Any]],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    def _ref_summary(ref: str) -> Dict[str, Any]:
        if ref not in models_scored:
            return {
                "reference": ref,
                "present": False,
                "coverage_met": False,
                "reason": "missing_reference",
            }
        if primary == ref:
            return {
                "reference": ref,
                "present": True,
                "self_comparison": True,
                "global_win": False,
                "coverage_met": False,
                "reason": "self_reference",
            }
        if primary in ("Ham", "Hu"):
            return {
                "reference": ref,
                "present": True,
                "eligible_primary": False,
                "global_win": False,
                "coverage_met": False,
                "reason": "primary_is_reference",
            }
        cov = coverage_lookup[(primary, ref, GLOBAL_BAND)]
        comp = comp_lookup[(primary, ref, GLOBAL_BAND)]
        return {
            "reference": ref,
            "present": True,
            "lead_wins": cov["lead_wins"],
            "lead_total": cov["lead_total"],
            "season_wins": cov["season_wins"],
            "season_total": cov["season_total"],
            "cell_wins": cov["cell_wins"],
            "cell_total": cov["cell_total"],
            "r_lead_wins": cov["r_lead_wins"],
            "rmse_lead_wins": cov["rmse_lead_wins"],
            "r_season_wins": cov["r_season_wins"],
            "rmse_season_wins": cov["rmse_season_wins"],
            "r_cell_wins": cov["r_cell_wins"],
            "rmse_cell_wins": cov["rmse_cell_wins"],
            "n_lead_r_undef": cov["n_lead_r_undef"],
            "n_season_r_undef": cov["n_season_r_undef"],
            "n_cell_r_undef": cov["n_cell_r_undef"],
            "global_r_win": cov["global_r_win"],
            "global_rmse_win": cov["global_rmse_win"],
            "global_win": cov["global_win"],
            "all_cells_finite": cov["all_cells_finite"],
            "coverage_met": bool(cov["coverage_met"]),
            "delta_r": _json_num(comp["delta_r"]),
            "delta_rmse": _json_num(comp["delta_rmse"]),
            "delta_mse": _json_num(comp["delta_mse"]),
            "delta_mse_bias2": _json_num(comp["delta_mse_bias2"]),
            "delta_mse_reg": _json_num(comp["delta_mse_reg"]),
            "delta_mse_uncorr": _json_num(comp["delta_mse_uncorr"]),
            "r_lo": _json_num(comp["r_lo"]),
            "r_hi": _json_num(comp["r_hi"]),
            "rmse_lo": _json_num(comp["rmse_lo"]),
            "rmse_hi": _json_num(comp["rmse_hi"]),
            "r_bonf_lo": _json_num(comp["r_bonf_lo"]),
            "r_bonf_hi": _json_num(comp["r_bonf_hi"]),
            "rmse_bonf_lo": _json_num(comp["rmse_bonf_lo"]),
            "rmse_bonf_hi": _json_num(comp["rmse_bonf_hi"]),
            "r_n_undef_boot": comp["r_n_undef_boot"],
            "rmse_n_undef_boot": comp["rmse_n_undef_boot"],
        }

    vs_ham = _ref_summary("Ham")
    vs_hu = _ref_summary("Hu")
    coverage_met = bool(vs_ham.get("coverage_met", False) and vs_hu.get("coverage_met", False))

    undefined_summary = {
        m: {
            "n_r_undef": model_global_bands[m]["n_r_undef"],
            "n_sd_ratio_undef": model_global_bands[m]["n_sd_ratio_undef"],
            "n_nrmse_undef": model_global_bands[m]["n_nrmse_undef"],
            "any_undef": bool(
                model_global_bands[m]["n_r_undef"] > 0
                or model_global_bands[m]["n_sd_ratio_undef"] > 0
                or model_global_bands[m]["n_nrmse_undef"] > 0
            ),
        }
        for m in models_scored
    }

    return {
        "primary": primary,
        "coverage_met": coverage_met,
        "advance_authorized": False,
        "models_scored": list(models_scored),
        "references_present": [r for r in REFERENCE_ORDER if r in models_scored],
        "bands": [b[0] for b in BANDS],
        "n_years": N_YEARS,
        "n_seasons": N_SEASONS,
        "n_leads": N_LEADS,
        "n_cells": N_CELLS,
        "n_boot": n_boot,
        "seed": seed,
        "thresholds": {
            "min_lead_wins": MIN_LEAD_WINS,
            "min_season_wins": MIN_SEASON_WINS,
            "min_cell_wins": MIN_CELL_WINS,
        },
        "primary_vs_ham": vs_ham,
        "primary_vs_hu": vs_hu,
        "undefined_summary": undefined_summary,
    }


def _fmt_float(val: Any) -> str:
    if val is None:
        return ""
    f = float(val)
    if math.isnan(f):
        return "nan"
    if not math.isfinite(f):
        raise ValueError(f"Unexpected infinite value in CSV output: {val!r}")
    return repr(f)


def _fmt_int(val: Any) -> str:
    if val is None:
        return ""
    return str(int(val))


def _fmt_bool(val: Any) -> str:
    if val is None:
        return ""
    return "True" if bool(val) else "False"


def _fmt_cell(key: str, val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return _fmt_bool(val)
    if isinstance(val, int):
        return _fmt_int(val)
    if isinstance(val, float):
        return _fmt_float(val)
    return str(val)


def _serialize_csv(fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(fieldnames)
    for row in rows:
        writer.writerow([_fmt_cell(field, row.get(field)) for field in fieldnames])
    return buf.getvalue()


def _serialize_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def run_metrics(
    pred: Union[Mapping[str, Any], str, os.PathLike],
    truth: Any,
    primary: str,
    out: Union[str, os.PathLike],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Compute round-1 evaluation metrics and write aggregate artifacts to out."""
    np = _require_numpy()

    n_boot_i = _validate_int_param(n_boot, "n_boot", 1)
    seed_i = _validate_int_param(seed, "seed", 0)
    if not isinstance(out, (str, os.PathLike)):
        raise TypeError(f"out must be a path-like object, got {type(out).__name__}")
    out_path = Path(out)
    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError("Output directory already exists; refusing to overwrite")

    raw_arrays, truth_arr, models_scored, primary_name, pred_mode, truth_source = (
        _prepare_inputs(pred, truth, primary, np)
    )

    ens_preds: Dict[str, Any] = {}
    member_arrays: Dict[str, Any] = {}
    for model in models_scored:
        arr = raw_arrays[model]
        if arr.ndim == 4:
            member_arrays[model] = arr
            ens_preds[model] = np.mean(arr, axis=0)
        else:
            ens_preds[model] = arr

    season_grid, lead_grid = np.meshgrid(
        np.arange(1, N_SEASONS + 1, dtype=np.int64),
        np.arange(MIN_LEAD, MAX_LEAD + 1, dtype=np.int64),
        indexing="ij",
    )
    origin_month_grid = ((season_grid - lead_grid) % 12) + 1
    origin_season_idx_grid = (origin_month_grid - 1) // 3

    band_masks: Dict[str, Any] = {
        band_name: (lead_grid >= lead_lo) & (lead_grid <= lead_hi)
        for band_name, lead_lo, lead_hi in BANDS
    }
    band_indices: Dict[str, Any] = {
        band_name: np.flatnonzero(mask.ravel()) for band_name, mask in band_masks.items()
    }

    model_cell_stats: Dict[str, Dict[str, Any]] = {
        model: _cell_stats(ens_preds[model], truth_arr, np) for model in models_scored
    }

    cells_rows: List[Dict[str, Any]] = []
    leads_rows: List[Dict[str, Any]] = []
    seasons_rows: List[Dict[str, Any]] = []
    bands_rows: List[Dict[str, Any]] = []
    origins_rows: List[Dict[str, Any]] = []
    seeds_rows: List[Dict[str, Any]] = []
    seeds_loo_rows: List[Dict[str, Any]] = []

    model_band_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    model_global_bands: Dict[str, Dict[str, Any]] = {}

    for model in models_scored:
        stats = model_cell_stats[model]

        for l_idx, lead in enumerate(LEADS):
            for s_idx, season in enumerate(SEASONS):
                om = int(origin_month_grid[s_idx, l_idx])
                cells_rows.append(
                    {
                        "model": model,
                        "lead": lead,
                        "season": season,
                        "r": float(stats["r"][s_idx, l_idx]),
                        "rmse": float(stats["rmse"][s_idx, l_idx]),
                        "bias": float(stats["bias"][s_idx, l_idx]),
                        "sd_ratio": float(stats["sd_ratio"][s_idx, l_idx]),
                        "obs_sd": float(stats["obs_sd"][s_idx, l_idx]),
                        "nrmse": float(stats["nrmse"][s_idx, l_idx]),
                        "pred_sd": float(stats["pred_sd"][s_idx, l_idx]),
                        "mse": float(stats["mse"][s_idx, l_idx]),
                        "mse_bias2": float(stats["mse_bias2"][s_idx, l_idx]),
                        "mse_reg": float(stats["mse_reg"][s_idx, l_idx]),
                        "mse_uncorr": float(stats["mse_uncorr"][s_idx, l_idx]),
                        "mse_decomp_err": float(stats["mse_decomp_err"][s_idx, l_idx]),
                        "origin_month": om,
                        "origin_season": _origin_season_name(om),
                        "n_r_undef": int(stats["r_undef"][s_idx, l_idx]),
                        "n_sd_ratio_undef": int(stats["sd_ratio_undef"][s_idx, l_idx]),
                        "n_nrmse_undef": int(stats["nrmse_undef"][s_idx, l_idx]),
                    }
                )

        for l_idx, lead in enumerate(LEADS):
            mask = lead_grid == lead
            agg = _aggregate_metrics(stats, mask, np)
            leads_rows.append({"model": model, "lead": lead, **agg})

        for s_idx, season in enumerate(SEASONS):
            mask = season_grid == season
            agg = _aggregate_metrics(stats, mask, np)
            seasons_rows.append({"model": model, "season": season, **agg})

        for band_name, _, _ in BANDS:
            b_mask = band_masks[band_name]
            agg = _aggregate_metrics(stats, b_mask, np)
            row: Dict[str, Any] = {"model": model, "band": band_name, **agg}
            if model in member_arrays:
                decomp = _ensemble_decomp(
                    member_arrays[model], stats["mse"], truth_arr, b_mask, np
                )
                row.update(decomp)
            else:
                row.update(
                    {
                        "member_mean_mse": None,
                        "ens_var": None,
                        "ens_spread_gap": None,
                        "ens_decomp_err": None,
                    }
                )
            bands_rows.append(row)
            model_band_lookup[(model, band_name)] = row
            if band_name == GLOBAL_BAND:
                model_global_bands[model] = row

            for o_idx, o_name in enumerate(ORIGIN_SEASONS):
                o_mask = b_mask & (origin_season_idx_grid == o_idx)
                o_agg = _aggregate_metrics(stats, o_mask, np)
                origins_rows.append(
                    {"model": model, "band": band_name, "origin_season": o_name, **o_agg}
                )

        if model in member_arrays:
            members = member_arrays[model]
            for m_idx in range(N_MEMBERS):
                m_stats = _cell_stats(members[m_idx], truth_arr, np)
                for band_name, _, _ in BANDS:
                    m_agg = _aggregate_metrics(m_stats, band_masks[band_name], np)
                    seeds_rows.append(
                        {"model": model, "seed": m_idx, "band": band_name, **m_agg}
                    )

            for drop_idx in range(N_MEMBERS):
                keep = [i for i in range(N_MEMBERS) if i != drop_idx]
                loo_pred = np.mean(members[keep], axis=0)
                loo_stats = _cell_stats(loo_pred, truth_arr, np)
                for band_name, _, _ in BANDS:
                    l_agg = _aggregate_metrics(loo_stats, band_masks[band_name], np)
                    full_band = model_band_lookup[(model, band_name)]
                    seeds_loo_rows.append(
                        {
                            "model": model,
                            "dropped_seed": drop_idx,
                            "band": band_name,
                            **l_agg,
                            "delta_r_vs_full": l_agg["r"] - full_band["r"],
                            "delta_rmse_vs_full": l_agg["rmse"] - full_band["rmse"],
                            "delta_mse_vs_full": l_agg["mse"] - full_band["mse"],
                        }
                    )

    coverage_rows, coverage_lookup = _evaluate_coverage(
        model_cell_stats, models_scored, band_masks, np
    )

    pairs = _comparison_pairs(models_scored, primary_name)
    boot_summary = _run_bootstrap(
        ens_preds,
        truth_arr,
        pairs,
        band_indices,
        primary_name,
        n_boot_i,
        seed_i,
        np,
    )

    comparisons_rows: List[Dict[str, Any]] = []
    comp_lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for cand, ref in pairs:
        for band_name, _, _ in BANDS:
            cb = model_band_lookup[(cand, band_name)]
            rb = model_band_lookup[(ref, band_name)]
            bs = boot_summary[(cand, ref, band_name)]
            is_primary_test = bool(
                cand == primary_name
                and cand not in ("Ham", "Hu")
                and ref in ("Ham", "Hu")
                and band_name == GLOBAL_BAND
            )
            row = {
                "model": cand,
                "reference": ref,
                "band": band_name,
                "delta_r": cb["r"] - rb["r"],
                "delta_rmse": cb["rmse"] - rb["rmse"],
                "r_lo": bs["r"]["lo"],
                "r_hi": bs["r"]["hi"],
                "rmse_lo": bs["rmse"]["lo"],
                "rmse_hi": bs["rmse"]["hi"],
                "is_primary_test": is_primary_test,
                "r_bonf_lo": bs["r"].get("bonf_lo") if is_primary_test else None,
                "r_bonf_hi": bs["r"].get("bonf_hi") if is_primary_test else None,
                "rmse_bonf_lo": bs["rmse"].get("bonf_lo") if is_primary_test else None,
                "rmse_bonf_hi": bs["rmse"].get("bonf_hi") if is_primary_test else None,
                "delta_mse": cb["mse"] - rb["mse"],
                "mse_lo": bs["mse"]["lo"],
                "mse_hi": bs["mse"]["hi"],
                "delta_mse_bias2": cb["mse_bias2"] - rb["mse_bias2"],
                "mse_bias2_lo": bs["mse_bias2"]["lo"],
                "mse_bias2_hi": bs["mse_bias2"]["hi"],
                "delta_mse_reg": cb["mse_reg"] - rb["mse_reg"],
                "mse_reg_lo": bs["mse_reg"]["lo"],
                "mse_reg_hi": bs["mse_reg"]["hi"],
                "delta_mse_uncorr": cb["mse_uncorr"] - rb["mse_uncorr"],
                "mse_uncorr_lo": bs["mse_uncorr"]["lo"],
                "mse_uncorr_hi": bs["mse_uncorr"]["hi"],
                "n_boot": n_boot_i,
                "r_n_undef_boot": bs["r"]["n_undef"],
                "rmse_n_undef_boot": bs["rmse"]["n_undef"],
                "mse_n_undef_boot": bs["mse"]["n_undef"],
                "mse_bias2_n_undef_boot": bs["mse_bias2"]["n_undef"],
                "mse_reg_n_undef_boot": bs["mse_reg"]["n_undef"],
                "mse_uncorr_n_undef_boot": bs["mse_uncorr"]["n_undef"],
            }
            comparisons_rows.append(row)
            comp_lookup[(cand, ref, band_name)] = row

    gate_payload = _build_gate_payload(
        primary_name,
        models_scored,
        coverage_lookup,
        comp_lookup,
        model_global_bands,
        n_boot_i,
        seed_i,
    )

    table_specs: List[Tuple[str, Sequence[str], Sequence[Dict[str, Any]]]] = [
        ("cells.csv", CELLS_FIELDS, cells_rows),
        ("leads.csv", LEADS_FIELDS, leads_rows),
        ("seasons.csv", SEASONS_FIELDS, seasons_rows),
        ("bands.csv", BANDS_FIELDS, bands_rows),
        ("origins.csv", ORIGINS_FIELDS, origins_rows),
        ("seeds.csv", SEEDS_FIELDS, seeds_rows),
        ("seeds_loo.csv", SEEDS_LOO_FIELDS, seeds_loo_rows),
        ("coverage.csv", COVERAGE_FIELDS, coverage_rows),
        ("comparisons.csv", COMPARISONS_FIELDS, comparisons_rows),
    ]

    # Serialize and validate every artifact in memory before creating out_path.
    serialized_files: List[Tuple[str, str]] = []
    row_counts: Dict[str, int] = {}
    for filename, fields, rows in table_specs:
        serialized_files.append((filename, _serialize_csv(fields, rows)))
        row_counts[filename] = len(rows)
    serialized_files.append(("gate.json", _serialize_json(gate_payload)))

    out_path.mkdir(parents=True, exist_ok=False)
    files_written: List[str] = []
    for filename, text in serialized_files:
        _write_text(out_path / filename, text)
        files_written.append(filename)

    return {
        "gate": gate_payload,
        "files_written": files_written,
        "interface": {
            "pred_mode": pred_mode,
            "truth_source": truth_source,
            "n_boot": n_boot_i,
            "seed": seed_i,
        },
        "row_counts": row_counts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean_memory.metrics",
        description="Compute Niño3.4 round-1 evaluation metrics and bootstrap intervals.",
    )
    parser.add_argument("--pred", required=True, help="Path to input .npz archive.")
    parser.add_argument("--primary", required=True, help="Primary model name in the archive.")
    parser.add_argument("--out", required=True, help="New output directory (must not exist).")
    parser.add_argument(
        "--n-boot",
        type=int,
        default=DEFAULT_N_BOOT,
        help=f"Number of circular 3-year block bootstrap draws (default: {DEFAULT_N_BOOT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for numpy default_rng (default: {DEFAULT_SEED}).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_metrics(
        args.pred,
        None,
        args.primary,
        args.out,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
