"""Publication-quality 2x2 diagnostic figures for ocean-only Niño3.4 hindcasts.

CLI: python -B -m ocean.plots --root results/ocean --out <new_dir>
Reads scores/{gate.json,leads.csv,cells.csv,seasons.csv},
diagnostics/{leads.csv,bands.csv}, and analogs/lead_summary.csv.
Emits skill/memory/sensitivity PNG (~2596 px wide, <2 MB) and editable SVG.
Does not import torch, ocean.score, ocean.diagnose, or ocean.analogs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

N_YEARS, N_SEASONS, N_LEADS = 34, 12, 22
N_CELLS = N_SEASONS * N_LEADS
LEADS: Tuple[int, ...] = tuple(range(2, 24))
SEASON_INDICES: Tuple[int, ...] = tuple(range(1, 13))
SEASON_NAMES: Tuple[str, ...] = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
PLOT_BANDS: Tuple[str, ...] = ("2-6", "7-12", "13-18", "19-23")
CANDIDATE_MODELS: Tuple[str, ...] = ("A", "B", "C")
BASE_NEURAL_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
CONDITIONAL_MODEL, BENCHMARK_MODEL = "S", "Ham"
OUTPUT_FILES: Tuple[str, ...] = ("skill.png", "skill.svg", "memory.png", "memory.svg", "sensitivity.png", "sensitivity.svg")

FIG_WIDTH_IN, FIG_HEIGHT_IN, PNG_DPI = 11.8, 8.6, 220
MAX_PNG_BYTES = 2 * 1024 * 1024
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_CONSISTENCY_TOL, _BOUND_TOL = 1e-9, 1e-12
_LEAD_TICKS: Tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23)
_HEATMAP_TICKS: Tuple[int, ...] = tuple(t - 2 for t in _LEAD_TICKS)
_HEATMAP_LABELS: Tuple[str, ...] = tuple(str(t) for t in _LEAD_TICKS)
_INTERVENTION_METRICS: Tuple[str, ...] = ("heat_gain", "tilt_gain", "indian_drmse", "atlantic_drmse")

# Okabe-Ito / muted Tol colorblind-friendly palette with distinct markers & dashes.
_MODEL_PALETTE: Dict[str, Dict[str, Any]] = {
    "A": {"color": "#0072B2", "marker": "o", "ls": (0, (5.0, 2.0)), "ms": 4.2, "hollow": False, "z": 3.4},
    "B": {"color": "#D55E00", "marker": "s", "ls": (0, (5.0, 1.6, 1.2, 1.6)), "ms": 4.1, "hollow": False, "z": 3.5},
    "C": {"color": "#009E73", "marker": "^", "ls": (0, (1.5, 1.5)), "ms": 4.5, "hollow": False, "z": 3.6},
    "S": {"color": "#B37B00", "marker": "P", "ls": (0, (3.8, 1.4, 1.0, 1.4)), "ms": 4.8, "hollow": True, "z": 3.2},
    "Hu": {"color": "#882255", "marker": "D", "ls": (0, (3.0, 1.4, 1.0, 1.4, 1.0, 1.4)), "ms": 3.9, "hollow": False, "z": 3.1},
    "Ham": {"color": "#4F4F4F", "marker": "v", "ls": (0, (2.2, 1.4)), "ms": 4.3, "hollow": False, "z": 3.0},
}
_OBS_STYLE: Dict[str, Any] = {"color": "#111111", "marker": "o", "ls": "-", "lw": 2.5, "ms": 4.4, "mfc": "#111111", "zorder": 6.0}
_S0_STYLE: Dict[str, Any] = {"color": "#7F8C8D", "marker": "x", "ls": ":", "lw": 1.35, "ms": 4.4, "mfc": "#7F8C8D", "zorder": 2.8}
_RC_PARAMS: Dict[str, Any] = {
    "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333", "axes.linewidth": 0.85, "axes.titlesize": 10.2, "axes.titleweight": "bold",
    "axes.labelsize": 9.3, "xtick.labelsize": 8.3, "ytick.labelsize": 8.3, "xtick.color": "#222222",
    "ytick.color": "#222222", "legend.fontsize": 8.5, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True,
}


class PlotDataError(ValueError):
    """Raised when required inputs, schemas, keys, or values fail validation."""


def _reject_json_constant(token: str) -> Any:
    raise PlotDataError(f"Non-finite JSON constant: {token}")


def _no_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise PlotDataError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _parse_int(raw: str, label: str) -> int:
    text = raw.strip()
    body = text[1:] if text and text[0] in "+-" else text
    if not body or not (body.isascii() and body.isdigit()):
        raise PlotDataError(f"Invalid integer for {label}: {raw!r}")
    return int(text)


def _parse_float(raw: str, label: str) -> float:
    text = raw.strip()
    if not text:
        raise PlotDataError(f"Missing numeric value for {label}")
    try:
        val = float(text)
    except ValueError as exc:
        raise PlotDataError(f"Invalid float for {label}: {raw!r}") from exc
    if not math.isfinite(val):
        raise PlotDataError(f"Non-finite float for {label}: {raw!r}")
    return 0.0 if val == 0.0 else val


def _parse_bool(raw: str, label: str) -> bool:
    low = raw.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    raise PlotDataError(f"Invalid boolean for {label}: {raw!r}")


def _check_corr(val: float, label: str) -> float:
    if abs(val) > 1.0 + _BOUND_TOL:
        raise PlotDataError(f"Correlation out of [-1, 1] for {label}: {val}")
    return float(max(-1.0, min(1.0, val)))


def _model_style(model: str, primary: str) -> Dict[str, Any]:
    b, is_p = _MODEL_PALETTE[model], (model == primary)
    label = f"{model} (Primary)" if is_p else ("S (Conditional)" if model == CONDITIONAL_MODEL else model)
    return {
        "color": b["color"], "marker": b["marker"], "ls": "-" if is_p else b["ls"],
        "lw": 2.6 if is_p else 1.65, "ms": 4.9 if is_p else b["ms"],
        "mfc": "#FFFFFF" if b["hollow"] else b["color"],
        "zorder": 5.0 if is_p else b["z"], "label": label,
    }


def _line_kw(st: Mapping[str, Any], mew: float = 1.1) -> Dict[str, Any]:
    return {
        "color": st["color"], "linestyle": st["ls"], "linewidth": st["lw"],
        "marker": st["marker"], "markersize": st["ms"], "markerfacecolor": st["mfc"],
        "markeredgecolor": st["color"], "markeredgewidth": mew, "zorder": st["zorder"],
    }


def _check_regular_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise PlotDataError(f"Symlink rejected for required file: {label}")
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {label}")
    if not path.is_file():
        raise PlotDataError(f"Required path is not a regular file: {label}")


def _ensure_out_dir_clean(out_path: Path) -> None:
    if out_path.is_symlink() or (out_path.exists() and not out_path.is_dir()):
        raise FileExistsError("Output path exists and is not a regular directory")
    if out_path.is_dir():
        conflicts = [n for n in OUTPUT_FILES if (out_path / n).exists() or (out_path / n).is_symlink()]
        if conflicts:
            raise FileExistsError(f"Output directory contains existing file(s): {', '.join(conflicts)}; refusing to overwrite")
        if any(out_path.iterdir()):
            raise FileExistsError("Output directory is not empty; pass a fresh directory")


def _read_csv_rows(path: Path, label: str, required_cols: Sequence[str]) -> Tuple[List[str], List[Dict[str, str]]]:
    _check_regular_file(path, label)
    try:
        rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    except (OSError, UnicodeDecodeError) as exc:
        raise PlotDataError(f"Failed to read {label}: {exc}") from exc
    if not rows:
        raise PlotDataError(f"Empty CSV file: {label}")
    header = rows[0]
    if len(header) != len(set(header)):
        raise PlotDataError(f"Duplicate column name(s) in {label}")
    missing = [c for c in required_cols if c not in header]
    if missing:
        raise PlotDataError(f"Missing required column(s) in {label}: {', '.join(missing)}")
    width, records = len(header), []
    for idx, raw_row in enumerate(rows[1:], start=2):
        if len(raw_row) != width:
            raise PlotDataError(f"Malformed row width in {label} line {idx}: expected {width}, got {len(raw_row)}")
        records.append(dict(zip(header, raw_row)))
    return header, records


def _iter_model_rows(path: Path, label: str, required_cols: Sequence[str], all_models: Tuple[str, ...], key_cols: Tuple[str, ...], expected_per_model: int) -> List[Tuple[str, Tuple[int, ...], Dict[str, str]]]:
    _, rows = _read_csv_rows(path, label, required_cols)
    model_set, seen, out = set(all_models), set(), []
    for row in rows:
        model = row["model"].strip()
        if model not in model_set:
            raise PlotDataError(f"Unexpected model {model!r} in {label}")
        k_vals = tuple(_parse_int(row[c], f"{label}.{c}") for c in key_cols)
        for col, iv in zip(key_cols, k_vals):
            if iv not in (LEADS if col == "lead" else SEASON_INDICES):
                raise PlotDataError(f"Invalid {col}={iv} in {label}")
        key = (model,) + k_vals
        if key in seen:
            raise PlotDataError(f"Duplicate key {key} in {label}")
        seen.add(key)
        out.append((model, k_vals, row))
    if len(seen) != len(all_models) * expected_per_model:
        raise PlotDataError(f"Incomplete grid in {label}: expected {len(all_models) * expected_per_model} rows, got {len(seen)}")
    return out


def _check_consistent(by_model: Mapping[str, np.ndarray], all_models: Tuple[str, ...], field: str, label: str) -> np.ndarray:
    ref = by_model[all_models[0]]
    for model in all_models[1:]:
        if float(np.max(np.abs(by_model[model] - ref))) > _CONSISTENCY_TOL:
            raise PlotDataError(f"Inconsistent {field} across models in {label} ({model} vs {all_models[0]})")
    return ref


def _load_gate(root: Path) -> Dict[str, Any]:
    label, path = "scores/gate.json", root / "scores" / "gate.json"
    _check_regular_file(path, label)
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant, object_pairs_hook=_no_dup_keys)
    except PlotDataError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise PlotDataError(f"Failed to parse {label}: {exc}") from exc
    if not isinstance(data, dict):
        raise PlotDataError(f"{label} must contain a JSON object")
    primary, static_required = data.get("primary"), data.get("static_required")
    if not isinstance(primary, str) or primary not in CANDIDATE_MODELS:
        raise PlotDataError(f"{label} 'primary' must be one of {CANDIDATE_MODELS}, got {primary!r}")
    if not isinstance(static_required, bool):
        raise PlotDataError(f"{label} 'static_required' must be a boolean")
    neural = ("A", "B", "C", CONDITIONAL_MODEL, "Hu") if static_required else BASE_NEURAL_MODELS
    all_models = neural + (BENCHMARK_MODEL,)
    ms = data.get("models_scored")
    if not isinstance(ms, list) or not all(isinstance(m, str) for m in ms) or len(ms) != len(set(ms)) or set(ms) != set(all_models):
        raise PlotDataError(f"{label} 'models_scored' must match {list(all_models)}, got {ms!r}")
    for key, exp in (("n_years", N_YEARS), ("n_seasons", N_SEASONS), ("n_leads", N_LEADS), ("n_cells", N_CELLS)):
        v = data.get(key)
        if not (isinstance(v, int) and not isinstance(v, bool)) or v != exp:
            raise PlotDataError(f"{label} {key!r} must equal {exp}, got {v!r}")
    return {"primary": primary, "static_required": static_required, "neural_models": neural, "all_models": all_models}


def _load_scores_r_rmse(path: Path, label: str, all_models: Tuple[str, ...], has_season: bool) -> Dict[str, Dict[str, np.ndarray]]:
    key_cols = ("lead", "season") if has_season else ("lead",)
    shape = (N_SEASONS, N_LEADS) if has_season else (N_LEADS,)
    n_exp = N_CELLS if has_season else N_LEADS
    req = ("model", "lead", "season", "r", "rmse") if has_season else ("model", "lead", "r", "rmse")
    out = {m: {"r": np.full(shape, np.nan), "rmse": np.full(shape, np.nan)} for m in all_models}
    for model, keys, row in _iter_model_rows(path, label, req, all_models, key_cols, n_exp):
        tag = f"{label}[{model},{keys}]"
        r_val = _check_corr(_parse_float(row["r"], f"{tag}.r"), f"{tag}.r")
        rmse_val = _parse_float(row["rmse"], f"{tag}.rmse")
        if rmse_val < 0.0:
            raise PlotDataError(f"Negative rmse in {tag}: {rmse_val}")
        idx: Any = (keys[1] - 1, keys[0] - 2) if has_season else (keys[0] - 2)
        out[model]["r"][idx], out[model]["rmse"][idx] = r_val, rmse_val
    return out


def _load_score_seasons(path: Path, all_models: Tuple[str, ...]) -> Tuple[np.ndarray, Dict[str, Dict[str, np.ndarray]]]:
    label = "scores/seasons.csv"
    sd_by_m = {m: np.full(N_SEASONS, np.nan) for m in all_models}
    out = {m: {"rmse": np.full(N_SEASONS, np.nan), "nrmse": np.full(N_SEASONS, np.nan)} for m in all_models}
    for model, (season,), row in _iter_model_rows(path, label, ("model", "season", "rmse", "nrmse", "obs_sd"), all_models, ("season",), N_SEASONS):
        rmse_val = _parse_float(row["rmse"], f"{label}[{model},{season}].rmse")
        nrmse_val = _parse_float(row["nrmse"], f"{label}[{model},{season}].nrmse")
        sd_val = _parse_float(row["obs_sd"], f"{label}[{model},{season}].obs_sd")
        if rmse_val < 0.0 or nrmse_val < 0.0 or sd_val <= 0.0:
            raise PlotDataError(f"Invalid non-positive SD or negative error in {label}[{model},{season}]")
        out[model]["rmse"][season - 1], out[model]["nrmse"][season - 1], sd_by_m[model][season - 1] = rmse_val, nrmse_val, sd_val
    return _check_consistent(sd_by_m, all_models, "obs_sd", label), out


def _load_diag_leads(path: Path, all_models: Tuple[str, ...]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    label = "diagnostics/leads.csv"
    po_by_m = {m: np.full(N_LEADS, np.nan) for m in all_models}
    p_pred = {m: np.full(N_LEADS, np.nan) for m in all_models}
    for model, (lead,), row in _iter_model_rows(path, label, ("model", "lead", "partial_obs", "partial_pred"), all_models, ("lead",), N_LEADS):
        po_by_m[model][lead - 2] = _check_corr(_parse_float(row["partial_obs"], f"{label}[{model},{lead}].partial_obs"), f"{label}[{model},{lead}].partial_obs")
        p_pred[model][lead - 2] = _check_corr(_parse_float(row["partial_pred"], f"{label}[{model},{lead}].partial_pred"), f"{label}[{model},{lead}].partial_pred")
    return _check_consistent(po_by_m, all_models, "partial_obs", label), p_pred


def _load_diag_bands(path: Path, all_models: Tuple[str, ...], neural_models: Tuple[str, ...]) -> Dict[str, Dict[str, Dict[str, Tuple[float, float, float]]]]:
    label = "diagnostics/bands.csv"
    req_cols = ["model", "band"] + [c for m in _INTERVENTION_METRICS for c in (m, f"{m}_lo", f"{m}_hi")]
    _, rows = _read_csv_rows(path, label, req_cols)
    seen, model_set, neural_set, band_set = set(), set(all_models), set(neural_models), set(PLOT_BANDS)
    out: Dict[str, Dict[str, Dict[str, Tuple[float, float, float]]]] = {m: {} for m in neural_models}
    for row in rows:
        model, band = row["model"].strip(), row["band"].strip()
        if model not in model_set:
            raise PlotDataError(f"Unexpected model {model!r} in {label}")
        key = (model, band)
        if key in seen:
            raise PlotDataError(f"Duplicate key {key} in {label}")
        seen.add(key)
        if model not in neural_set or band not in band_set:
            continue
        entry: Dict[str, Tuple[float, float, float]] = {}
        for metric in _INTERVENTION_METRICS:
            val = _parse_float(row[metric], f"{label}[{key}].{metric}")
            lo = _parse_float(row[f"{metric}_lo"], f"{label}[{key}].{metric}_lo")
            hi = _parse_float(row[f"{metric}_hi"], f"{label}[{key}].{metric}_hi")
            if lo > hi + _BOUND_TOL:
                raise PlotDataError(f"Inverted CI in {label}[{key}].{metric}: [{lo}, {hi}]")
            entry[metric] = (val, lo, hi)
        out[model][band] = entry
    for model in all_models:
        for band in PLOT_BANDS:
            if (model, band) not in seen:
                raise PlotDataError(f"Missing ({model!r}, {band!r}) in {label}")
    return out


def _load_analogs_leads(path: Path, all_models: Tuple[str, ...], static_required: bool) -> Tuple[Dict[str, np.ndarray], Tuple[int, ...]]:
    label = "analogs/lead_summary.csv"
    req_cols = ["subset", "lead", "n_pairs", "n_cells", "n_cells_total", "is_empty", "diff_S0", "diff_H", "diff_truth"] + [f"diff_{m}" for m in all_models]
    header, rows = _read_csv_rows(path, label, req_cols)
    if ("diff_S" in header) != static_required:
        raise PlotDataError(f"{label} 'diff_S' presence conflicts with gate.json static_required ({static_required})")
    seen, leads_seen, empty_leads = set(), set(), []
    series_keys = ("diff_S0", "diff_truth") + tuple(f"diff_{m}" for m in all_models)
    out = {k: np.full(N_LEADS, np.nan) for k in series_keys}
    for row in rows:
        subset, lead = row["subset"].strip(), _parse_int(row["lead"], f"{label}.lead")
        if subset not in ("all", "warm", "cold"):
            raise PlotDataError(f"Unexpected subset {subset!r} in {label}")
        if lead not in LEADS:
            raise PlotDataError(f"Invalid lead {lead} in {label}")
        key = (subset, lead)
        if key in seen:
            raise PlotDataError(f"Duplicate key {key} in {label}")
        seen.add(key)
        if subset != "all":
            continue
        is_empty = _parse_bool(row["is_empty"], f"{label}[{key}].is_empty")
        n_pairs = _parse_int(row["n_pairs"], f"{label}[{key}].n_pairs")
        n_cells = _parse_int(row["n_cells"], f"{label}[{key}].n_cells")
        n_total = _parse_int(row["n_cells_total"], f"{label}[{key}].n_cells_total")
        if n_total != N_SEASONS:
            raise PlotDataError(f"Invalid n_cells_total={n_total} for {key} in {label}")
        leads_seen.add(lead)
        if is_empty:
            if n_pairs != 0 or n_cells != 0 or any(row[c].strip() != "" for c in ("diff_H",) + series_keys):
                raise PlotDataError(f"Contradictory empty analog lead row {key} in {label}")
            empty_leads.append(lead)
            continue
        if n_pairs <= 0 or n_cells <= 0 or n_pairs < n_cells or n_cells > n_total:
            raise PlotDataError(f"Invalid nonempty analog lead row {key} in {label}")
        _parse_float(row["diff_H"], f"{label}[{key}].diff_H")
        for col in series_keys:
            out[col][lead - 2] = _parse_float(row[col], f"{label}[{key}].{col}")
    if leads_seen != set(LEADS):
        raise PlotDataError(f"Missing subset=all lead(s) in {label}: {sorted(set(LEADS) - leads_seen)}")
    if len(empty_leads) == N_LEADS:
        raise PlotDataError(f"All {N_LEADS} subset=all leads are empty in {label}")
    return out, tuple(sorted(empty_leads))


def load_plot_inputs(root: Path) -> Dict[str, Any]:
    """Load and validate all aggregate inputs needed for the three 2x2 figures."""
    run_root = Path(root)
    if not run_root.is_dir():
        raise FileNotFoundError("Input root directory does not exist")
    gate = _load_gate(run_root)
    all_m, neural_m = gate["all_models"], gate["neural_models"]
    obs_sd, score_seasons = _load_score_seasons(run_root / "scores" / "seasons.csv", all_m)
    partial_obs, partial_pred = _load_diag_leads(run_root / "diagnostics" / "leads.csv", all_m)
    analogs, empty_leads = _load_analogs_leads(run_root / "analogs" / "lead_summary.csv", all_m, gate["static_required"])
    return {
        "gate": gate, "obs_sd": obs_sd, "score_seasons": score_seasons,
        "partial_obs": partial_obs, "partial_pred": partial_pred,
        "score_leads": _load_scores_r_rmse(run_root / "scores" / "leads.csv", "scores/leads.csv", all_m, False),
        "score_cells": _load_scores_r_rmse(run_root / "scores" / "cells.csv", "scores/cells.csv", all_m, True),
        "diag_bands": _load_diag_bands(run_root / "diagnostics" / "bands.csv", all_m, neural_m),
        "analogs": analogs, "analog_empty_leads": empty_leads,
    }


def _padded_ylim(arrays: Sequence[np.ndarray], *, include_vals: Sequence[float] = (), pin_zero_if_nonneg: bool = False, clamp: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
    vals = [float(v) for v in include_vals if math.isfinite(v)]
    for arr in arrays:
        a = np.asarray(arr, dtype=np.float64).ravel()
        vals.extend(float(x) for x in a[np.isfinite(a)])
    lo, hi = min(vals), max(vals)
    pad = max(0.1 * abs(hi), 0.08) if (hi - lo) < 1e-9 else 0.09 * (hi - lo)
    y_lo = 0.0 if (pin_zero_if_nonneg and lo >= 0.0) else lo - pad
    y_hi = hi + pad
    return (max(clamp[0], y_lo), min(clamp[1], y_hi)) if clamp is not None else (y_lo, y_hi)


def _style_line_axes(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _setup_lead_axes(ax: Any, zero_line: bool = False) -> None:
    _style_line_axes(ax)
    if zero_line:
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.95, zorder=1.0)
    ax.set_xlim(1.5, 23.5)
    ax.set_xticks(list(_LEAD_TICKS))
    ax.set_xlabel("Lead time (months)", labelpad=4)


def _finish_ax(ax: Any, ylabel: str, title: str, ylim: Optional[Tuple[float, float]] = None) -> None:
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=7)


def _new_figure() -> Tuple[Any, Any, Any]:
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    fig = Figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=PNG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    return fig, matplotlib, Line2D


def _make_handle(line2d_cls: Any, st: Mapping[str, Any], label: str) -> Any:
    return line2d_cls([0], [0], color=st["color"], linestyle=st["ls"], linewidth=st["lw"], marker=st["marker"], markersize=st["ms"], markerfacecolor=st.get("mfc", st["color"]), markeredgecolor=st["color"], markeredgewidth=1.2, label=label)


def _ref_label(ax: Any, x: float, y: float, text: str) -> None:
    ax.annotate(text, xy=(x, y), xytext=(3, 3), textcoords="offset points", fontsize=7.9, color="#444444", va="bottom", bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})


def _add_chrome(fig: Any, title: str, subtitle: str, footnote: str, sub_y: float = 0.930, foot_y: float = 0.013, foot_fs: float = 7.6) -> None:
    fig.suptitle(title, y=0.968, fontsize=13.5, fontweight="bold", color="#111111")
    fig.text(0.5, sub_y, subtitle, ha="center", va="top", fontsize=9.0, color="#444444")
    fig.text(0.5, foot_y, footnote, ha="center", va="bottom", fontsize=foot_fs, color="#444444", linespacing=1.35)


def _add_legend(fig: Any, handles: Sequence[Any], x: float, y: float, ncol: int, fs: float = 8.3, colsp: float = 1.4, hlen: float = 2.5) -> None:
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), ncol=ncol, frameon=False, handlelength=hlen, columnspacing=colsp, fontsize=fs)


def _render_figure_bytes(fig: Any, stem: str) -> Tuple[bytes, bytes]:
    png_buf, svg_buf = io.BytesIO(), io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=PNG_DPI, facecolor="white")
    fig.savefig(svg_buf, format="svg", facecolor="white")
    png_bytes = png_buf.getvalue()
    if not png_bytes.startswith(_PNG_SIG):
        raise PlotDataError(f"Generated {stem}.png is not a valid PNG")
    if len(png_bytes) >= MAX_PNG_BYTES:
        raise PlotDataError(f"Generated {stem}.png exceeds 2 MB limit ({len(png_bytes)} bytes)")
    return png_bytes, svg_buf.getvalue()


def _draw_interval_panel(ax: Any, neural_models: Tuple[str, ...], primary: str, diag_bands: Mapping[str, Any], metric: str) -> List[float]:
    _style_line_axes(ax)
    xs_base = np.arange(len(PLOT_BANDS), dtype=np.float64)
    offsets = np.linspace(-0.27, 0.27, len(neural_models)) if len(neural_models) > 1 else np.zeros(1)
    for sep in (0.5, 1.5, 2.5):
        ax.axvline(sep, color="#EFEFEF", linewidth=0.9, zorder=0.5)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.95, zorder=1.0)
    all_vals, cap = [0.0], 0.036
    for idx, model in enumerate(neural_models):
        st, x = _model_style(model, primary), xs_base + offsets[idx]
        vals = np.array([diag_bands[model][b][metric][0] for b in PLOT_BANDS], dtype=np.float64)
        los = np.array([diag_bands[model][b][metric][1] for b in PLOT_BANDS], dtype=np.float64)
        his = np.array([diag_bands[model][b][metric][2] for b in PLOT_BANDS], dtype=np.float64)
        lw_ci = 2.05 if model == primary else 1.4
        ax.vlines(x, los, his, colors=st["color"], linewidth=lw_ci, zorder=st["zorder"] - 0.1)
        ax.hlines(los, x - cap, x + cap, colors=st["color"], linewidth=lw_ci, zorder=st["zorder"] - 0.1)
        ax.hlines(his, x - cap, x + cap, colors=st["color"], linewidth=lw_ci, zorder=st["zorder"] - 0.1)
        ax.plot(x, vals, linestyle="none", marker=st["marker"], markersize=st["ms"] + 0.9, markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=1.4 if model == primary else 1.2, zorder=st["zorder"])
        all_vals.extend(float(v) for v in np.concatenate((vals, los, his)))
    ax.set_xlim(-0.55, len(PLOT_BANDS) - 0.45)
    ax.set_xticks(xs_base)
    ax.set_xticklabels(list(PLOT_BANDS))
    ax.set_xlabel("Lead-time band (months)", labelpad=4)
    return all_vals


def _build_skill_figure(data: Mapping[str, Any]) -> Tuple[bytes, bytes]:
    gate = data["gate"]
    primary, all_m, has_s = gate["primary"], gate["all_models"], gate["static_required"]
    score_leads, score_cells, leads_x = data["score_leads"], data["score_cells"], np.asarray(LEADS, dtype=np.float64)
    fig, mpl, line2d_cls = _new_figure()
    with mpl.rc_context(_RC_PARAMS):
        s_note = ", S" if has_s else ""
        _add_chrome(fig, f"Niño3.4 Hindcast Skill — Primary: {primary} (1984–2017, 34 target start years)", f"5-seed ensemble means (A, B, C, Hu{s_note}) vs. 40-member Ham baseline · 12 seasons (JFM–DJF) × 22 leads (2–23 mo)", "Dot = lower RMSE against the same reference. Panels (c) and (d) share a symmetric scale centered at 0.", foot_y=0.017, foot_fs=7.9)
        ax_r, ax_rmse = fig.add_axes([0.078, 0.540, 0.365, 0.278]), fig.add_axes([0.530, 0.540, 0.365, 0.278])
        ax_ham, ax_hu = fig.add_axes([0.078, 0.095, 0.365, 0.335]), fig.add_axes([0.530, 0.095, 0.365, 0.335])
        cax = fig.add_axes([0.912, 0.095, 0.016, 0.335])
        _setup_lead_axes(ax_r)
        _setup_lead_axes(ax_rmse)
        for model in all_m:
            kw = _line_kw(_model_style(model, primary))
            ax_r.plot(leads_x, score_leads[model]["r"], **kw)
            ax_rmse.plot(leads_x, score_leads[model]["rmse"], **kw)
        ax_r.axhline(0.5, color="#555555", linestyle="--", linewidth=1.05, zorder=1.5)
        _ref_label(ax_r, 2.0, 0.5, "r = 0.5")
        _finish_ax(ax_r, "Pearson correlation r", "(a) Correlation r vs. lead", _padded_ylim([score_leads[m]["r"] for m in all_m], include_vals=(0.5,), clamp=(-1.05, 1.05)))
        _finish_ax(ax_rmse, "Niño3.4 RMSE (°C)", "(b) RMSE vs. lead", _padded_ylim([score_leads[m]["rmse"] for m in all_m], pin_zero_if_nonneg=True))
        handles = [_make_handle(line2d_cls, _model_style(m, primary), _model_style(m, primary)["label"]) for m in all_m]
        _add_legend(fig, handles, 0.487, 0.880, len(handles), fs=8.5, colsp=1.5, hlen=2.7)

        dr_ham, dr_hu = score_cells[primary]["r"] - score_cells["Ham"]["r"], score_cells[primary]["r"] - score_cells["Hu"]["r"]
        vmax = float(max(np.max(np.abs(dr_ham)), np.max(np.abs(dr_hu))))
        vmax, im_ref = (0.05 if vmax < 1e-12 else vmax), None
        for ax, dr_mat, base_rmse, base_name, tag in ((ax_ham, dr_ham, score_cells["Ham"]["rmse"], "Ham", "(c)"), (ax_hu, dr_hu, score_cells["Hu"]["rmse"], "Hu", "(d)")):
            im_ref = ax.imshow(dr_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper", aspect="auto", interpolation="nearest")
            win_r, win_c = np.nonzero(score_cells[primary]["rmse"] < base_rmse)
            if win_r.size > 0:
                ax.scatter(win_c, win_r, s=10.5, marker="o", facecolor="#111111", edgecolor="white", linewidths=0.3, zorder=3)
            ax.set_xticks(list(_HEATMAP_TICKS))
            ax.set_xticklabels(list(_HEATMAP_LABELS))
            ax.set_yticks(list(range(N_SEASONS)))
            ax.set_yticklabels(list(SEASON_NAMES), fontsize=7.9)
            ax.set_xlabel("Lead time (months)", labelpad=4)
            _finish_ax(ax, "Target season", f"{tag} Δr = {primary} − {base_name}")
        cb = fig.colorbar(im_ref, cax=cax)
        cb.set_label(f"Δr = r({primary}) − r(reference), positive favors {primary}", fontsize=8.5, labelpad=6)
        cb.ax.tick_params(labelsize=8.0)
        return _render_figure_bytes(fig, "skill")


def _build_memory_figure(data: Mapping[str, Any]) -> Tuple[bytes, bytes]:
    gate = data["gate"]
    primary, all_m, neural_m = gate["primary"], gate["all_models"], gate["neural_models"]
    partial_obs, partial_pred = data["partial_obs"], data["partial_pred"]
    analogs, empty_leads = data["analogs"], data.get("analog_empty_leads", ())
    diag_bands, leads_x = data["diag_bands"], np.asarray(LEADS, dtype=np.float64)
    if not empty_leads:
        empty_note = ""
    elif len(empty_leads) <= 6:
        empty_note = f" Empty matched-pair lead(s) left blank: {', '.join(str(x) for x in empty_leads)}."
    else:
        empty_note = f" {len(empty_leads)} empty matched-pair leads left blank ({empty_leads[0]}–{empty_leads[-1]})."
    foot = (
        f"Panel (b): overlapping historical pairs (no significance tests). Panels (c)–(d): 95% block bootstrap intervals, Ham omitted.{empty_note}\n"
        "Panels (c)–(d) apply ±0.2 °C uniform or equatorial zero-mean pattern RMS T300 perturbations (5°S–5°N, 120°E–80°W), positive contrast = western warming / eastern cooling (200°E)."
    )
    fig, mpl, line2d_cls = _new_figure()
    with mpl.rc_context(_RC_PARAMS):
        _add_chrome(fig, f"Upper-Ocean Heat Memory Diagnostics — Primary: {primary} (1984–2017)", "H = equatorial Pacific T300 anomaly, S₀ = initial Niño3.4 SST anomaly, Y = observed or predicted Niño3.4", foot, sub_y=0.936, foot_fs=7.45)
        ax_p, ax_an = fig.add_axes([0.078, 0.542, 0.400, 0.258]), fig.add_axes([0.562, 0.542, 0.400, 0.258])
        ax_hg, ax_tg = fig.add_axes([0.078, 0.105, 0.400, 0.285]), fig.add_axes([0.562, 0.105, 0.400, 0.285])
        _setup_lead_axes(ax_p, zero_line=True)
        _setup_lead_axes(ax_an, zero_line=True)
        obs_kw = _line_kw(_OBS_STYLE, mew=1.0)
        ax_p.plot(leads_x, partial_obs, **obs_kw)
        ax_an.plot(leads_x, analogs["diff_truth"], **obs_kw)
        ax_an.plot(leads_x, analogs["diff_S0"], **_line_kw(_S0_STYLE, mew=1.0))
        for model in all_m:
            kw = _line_kw(_model_style(model, primary))
            ax_p.plot(leads_x, partial_pred[model], **kw)
            ax_an.plot(leads_x, analogs[f"diff_{model}"], **kw)
        _finish_ax(ax_p, "Partial r(H, Y | S₀)", "(a) Partial r(H, Y | S₀) vs. lead", _padded_ylim([partial_obs] + [partial_pred[m] for m in all_m], include_vals=(0.0,), clamp=(-1.05, 1.05)))
        _finish_ax(ax_an, "Difference (°C)", "(b) All matched pairs (high H − low H)", _padded_ylim([analogs["diff_truth"], analogs["diff_S0"]] + [analogs[f"diff_{m}"] for m in all_m], include_vals=(0.0,)))
        top_h = [_make_handle(line2d_cls, _OBS_STYLE, "Observed")] + [_make_handle(line2d_cls, _model_style(m, primary), _model_style(m, primary)["label"]) for m in all_m] + [_make_handle(line2d_cls, _S0_STYLE, "Initial SST difference")]
        _add_legend(fig, top_h, 0.52, 0.874, 4 if len(top_h) >= 7 else len(top_h), fs=8.0, colsp=1.3, hlen=2.4)
        _finish_ax(ax_hg, "Response (°C per °C)", "(c) Response to uniform warming", _padded_ylim([np.asarray(_draw_interval_panel(ax_hg, neural_m, primary, diag_bands, "heat_gain"))]))
        _finish_ax(ax_tg, "Response (°C per °C)", "(d) Response to west–east contrast", _padded_ylim([np.asarray(_draw_interval_panel(ax_tg, neural_m, primary, diag_bands, "tilt_gain"))]))
        bot_h = [_make_handle(line2d_cls, _model_style(m, primary), _model_style(m, primary)["label"]) for m in neural_m]
        _add_legend(fig, bot_h, 0.52, 0.456, len(bot_h), fs=8.3, colsp=1.5)
        return _render_figure_bytes(fig, "memory")


def _build_sensitivity_figure(data: Mapping[str, Any]) -> Tuple[bytes, bytes]:
    gate = data["gate"]
    primary, neural_m, has_s = gate["primary"], gate["neural_models"], gate["static_required"]
    diag_bands, obs_sd, score_seasons = data["diag_bands"], data["obs_sd"], data["score_seasons"]
    xs, season_models = np.arange(N_SEASONS, dtype=np.float64), [primary] + ([CONDITIONAL_MODEL] if has_s else []) + ["Hu", "Ham"]
    fig, mpl, line2d_cls = _new_figure()
    with mpl.rc_context(_RC_PARAMS):
        _add_chrome(fig, f"Cross-Basin Swap Sensitivity & Seasonal Error — Primary: {primary}", "17-year same-month basin swap sensitivity and seasonal Niño3.4 RMSE vs. observed standard deviation (1984–2017)", "Panels (a)–(b): fixed (i+17) mod 34 same-month input swap (20°S–20°N, IO 40–110°E, Atl 55–15°W) with 95% block bootstrap intervals, Ham omitted.\nPanels (c)–(d): JFM–DJF averages over leads 2–23 mo. Observed SD = observed standard deviation.")
        ax_io, ax_atl = fig.add_axes([0.078, 0.555, 0.400, 0.265]), fig.add_axes([0.562, 0.555, 0.400, 0.265])
        ax_sd, ax_nrmse = fig.add_axes([0.078, 0.105, 0.400, 0.285]), fig.add_axes([0.562, 0.105, 0.400, 0.285])
        shared_ylim = _padded_ylim([np.asarray(_draw_interval_panel(ax_io, neural_m, primary, diag_bands, "indian_drmse")), np.asarray(_draw_interval_panel(ax_atl, neural_m, primary, diag_bands, "atlantic_drmse"))])
        _finish_ax(ax_io, "ΔRMSE (°C, positive = worse)", "(a) Indian Ocean 17-yr swap (ΔRMSE)", shared_ylim)
        _finish_ax(ax_atl, "ΔRMSE (°C, positive = worse)", "(b) Atlantic Ocean 17-yr swap (ΔRMSE)", shared_ylim)
        top_h = [_make_handle(line2d_cls, _model_style(m, primary), _model_style(m, primary)["label"]) for m in neural_m]
        _add_legend(fig, top_h, 0.52, 0.880, len(top_h), fs=8.4, colsp=1.5)
        for ax in (ax_sd, ax_nrmse):
            _style_line_axes(ax)
            ax.set_xlim(-0.4, N_SEASONS - 0.6)
            ax.set_xticks(xs)
            ax.set_xticklabels(list(SEASON_NAMES), fontsize=8.0)
            ax.set_xlabel("Target season", labelpad=4)
        ax_sd.plot(xs, obs_sd, **_line_kw(_OBS_STYLE, mew=1.0))
        for model in season_models:
            kw = _line_kw(_model_style(model, primary), mew=1.15)
            ax_sd.plot(xs, score_seasons[model]["rmse"], **kw)
            ax_nrmse.plot(xs, score_seasons[model]["nrmse"], **kw)
        _finish_ax(ax_sd, "Niño3.4 RMSE or SD (°C)", "(c) Seasonal Niño3.4 RMSE and observed SD", _padded_ylim([obs_sd] + [score_seasons[m]["rmse"] for m in season_models], pin_zero_if_nonneg=True))
        ax_nrmse.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, zorder=1.2)
        _ref_label(ax_nrmse, 0.0, 1.0, "Ratio = 1.0")
        _finish_ax(ax_nrmse, "Niño3.4 RMSE / observed SD", "(d) Normalized Niño3.4 RMSE", _padded_ylim([score_seasons[m]["nrmse"] for m in season_models], include_vals=(1.0,), pin_zero_if_nonneg=True))
        bot_h = [_make_handle(line2d_cls, _OBS_STYLE, "Observed SD (c)")] + [_make_handle(line2d_cls, _model_style(m, primary), _model_style(m, primary)["label"]) for m in season_models]
        _add_legend(fig, bot_h, 0.52, 0.460, len(bot_h), fs=8.3, colsp=1.4)
        return _render_figure_bytes(fig, "sensitivity")


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp", delete=False) as h:
            tmp_path = Path(h.name)
            h.write(data)
            h.flush()
            os.fsync(h.fileno())
        os.replace(str(tmp_path), str(dest))
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def generate_plots(root: Path, out: Path) -> List[Path]:
    """Validate inputs, render all 3 figures (PNG + editable SVG), and write outputs."""
    out_path = Path(out)
    _ensure_out_dir_clean(out_path)
    data = load_plot_inputs(Path(root))
    payloads: Dict[str, bytes] = {}
    for stem, builder in (("skill", _build_skill_figure), ("memory", _build_memory_figure), ("sensitivity", _build_sensitivity_figure)):
        payloads[f"{stem}.png"], payloads[f"{stem}.svg"] = builder(data)
    _ensure_out_dir_clean(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for name in OUTPUT_FILES:
        dest = out_path / name
        _atomic_write_bytes(dest, payloads[name])
        written.append(dest)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m ocean.plots`."""
    parser = argparse.ArgumentParser(prog="python -B -m ocean.plots", description="Render 2x2 publication figures from public aggregate CSV tables.")
    parser.add_argument("--root", type=Path, required=True, help="Aggregate results directory containing scores/, diagnostics/, and analogs/.")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory for the six PNG/SVG figure files.")
    args = parser.parse_args(argv)
    try:
        generate_plots(args.root, args.out)
    except (PlotDataError, ValueError, FileExistsError, FileNotFoundError, OSError) as exc:
        print(f"ocean.plots error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
