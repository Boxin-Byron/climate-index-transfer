"""Generate the 4-panel pretraining-duration and regularization Nino3.4 figure."""

import argparse
from contextlib import suppress
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_INPUT = Path("results/nino34/duration")
CHECKSUMS_FILENAME = "checksums.sha256"
CELLS_FILENAME = "cells.csv"
PAIRED_FILENAME = "paired.csv"
SEEDS_FILENAME = "seeds.csv"
SUMMARY_FILENAME = "summary.csv"
MANIFEST_FILES: Tuple[str, ...] = (
    CELLS_FILENAME,
    PAIRED_FILENAME,
    SEEDS_FILENAME,
    SUMMARY_FILENAME,
)
OUT_FILENAME = "duration_controls.png"

TARGET_SCOPE = "ALL"
LEADS: Tuple[int, ...] = tuple(range(13, 24))
MONTHS: Tuple[int, ...] = tuple(range(1, 13))
SEASONS: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)

EXPECTED_CELLS = 132
EXPECTED_YEARS = 34
EXPECTED_BLOCK_YEARS = 3
EXPECTED_DRAWS = 10000
CORR_TOL = 1e-9
INTERVAL_TOL = 1e-12
CONSISTENCY_TOL = 1e-5

SUMMARY_HEADER: Tuple[str, ...] = (
    "scope", "method", "stage", "cells", "n_years", "r", "rmse", "bias", "sd_ratio",
)
CELLS_HEADER: Tuple[str, ...] = (
    "lead", "month", "season", "method", "stage", "n_years", "r", "rmse", "bias", "sd_ratio",
)
PAIRED_HEADER: Tuple[str, ...] = (
    "scope", "a", "b", "cells", "n_years", "block_years", "draws",
    "delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high",
    "delta_r", "r_low", "r_high",
)

# (method, stage, display_label, color, marker, markersize)
SUMMARY_SPECS: Tuple[Tuple[str, str, str, str, str, float], ...] = (
    ("plain24", "ft", "FNO 24 epochs", "#5B7C99", "s", 6.2),
    ("drop24", "ft", "FNO 24 + dropout", "#0072B2", "D", 5.8),
    ("plain08", "ft", "FNO 8 epochs", "#D55E00", "o", 6.5),
    ("drop08", "ft", "FNO 8 + dropout", "#CC79A7", "^", 6.8),
    ("xro_early", "ref", "Shared + XRO (50 steps)", "#009E73", "P", 6.8),
    ("ham", "ref", "Ham archived CNN", "#262626", "X", 6.5),
)

HEATMAP_A: Tuple[str, str] = ("plain08", "ft")
HEATMAP_B: Tuple[str, str] = ("plain24", "ft")

CONTRAST_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("plain08", "plain24", "8 \u2212 24 epochs"),
    ("drop24", "plain24", "Dropout \u2212 none (24)"),
    ("drop08", "plain08", "Dropout \u2212 none (8)"),
    ("drop08", "drop24", "8 \u2212 24 (dropout)"),
    ("drop08-plain08", "drop24-plain24", "Interaction (8 \u2212 24)"),
)

# ColorBrewer RdBu_r: blue = negative (better for 8 epochs), white = 0, red = positive (worse).
DIVERGING_COLORS: Tuple[str, ...] = (
    "#053061", "#2166AC", "#4393C3", "#92C5DE", "#D1E5F0",
    "#FFFFFF",
    "#FDDBC7", "#F4A582", "#D6604D", "#B2182B", "#67001F",
)

TITLE_TEXT = "Pretraining and regularization in long-lead Ni\u00f1o3.4 forecasts"
PANEL_A_TITLE = "(a) Mean RMSE across 132 cells\nLeads 13\u201323 months, lower is better"
PANEL_B_TITLE = "(b) Mean correlation across 132 cells\nLeads 13\u201323 months, higher is better"
PANEL_C_TITLE = "(c) Cell-level RMSE difference\n8 minus 24 epochs (blue favors 8 epochs)"
PANEL_D_TITLE = "(d) Paired \u0394RMSE contrasts\nNegative favors 8 epochs or dropout"

RMSE_XLABEL = "RMSE (\u00b0C)"
CORR_XLABEL = "Pearson r"
LEAD_XLABEL = "Lead time (months)"
SEASON_YLABEL = "Target season"
DELTA_LABEL = "\u0394RMSE (\u00b0C)"

FOOTNOTE_TEXT = (
    "GODAS 1984\u20132017 across 132 lead\u2013season cells (leads 13\u201323 months, 12 target seasons).\n"
    "FNO + Transformer rows average 3 seeds after 10 fine-tuning epochs, with Shared + XRO and Ham CNN as references.\n"
    "Thick and thin bars in (d) show pointwise and 16-contrast simultaneous 95% intervals (132-cell scope). Interaction is dropout effect at 8 minus 24 epochs."
)

SIM_BAR_COLOR = "#8C4A1E"
PW_BAR_COLOR = "#D55E00"
SIM_LINEWIDTH = 1.35
PW_LINEWIDTH = 3.40
PT_MARKERSIZE = 5.6

FIG_SIZE: Tuple[float, float] = (10.6, 7.8)
FIG_DPI = 300

_CHECKSUM_LINE_RE = re.compile(r"\A([0-9a-f]{64})  ([^\r\n]+)\Z")


def _parse_strict_uint(raw: str, name: str) -> int:
    token = raw.strip()
    if not token or not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise ValueError("Invalid integer for %s" % name)
    return int(token)


def _parse_float(raw: str, name: str) -> float:
    token = raw.strip()
    if not token:
        raise ValueError("Empty float for %s" % name)
    try:
        val = float(token)
    except ValueError as exc:
        raise ValueError("Invalid float for %s" % name) from exc
    if not math.isfinite(val):
        raise ValueError("Non-finite float for %s" % name)
    return val


def _read_regular_file_bytes(path: Path, filename: str) -> bytes:
    if path.is_symlink():
        raise ValueError("Symlink not allowed for %s" % filename)
    if path.is_dir():
        raise IsADirectoryError("Expected regular file is a directory: %s" % filename)
    if not path.is_file():
        raise FileNotFoundError("Required file does not exist: %s" % filename)
    return path.read_bytes()


def parse_checksums_manifest(text: str) -> Dict[str, str]:
    if "\r" in text:
        raise ValueError("Non-LF line ending in %s" % CHECKSUMS_FILENAME)
    if not text:
        raise ValueError("Empty %s" % CHECKSUMS_FILENAME)
    body = text[:-1] if text.endswith("\n") else text
    lines = body.split("\n")
    if len(lines) != len(MANIFEST_FILES):
        raise ValueError("Expected exactly %d lines in %s" % (len(MANIFEST_FILES), CHECKSUMS_FILENAME))
    digests: Dict[str, str] = {}
    for line, expected_name in zip(lines, MANIFEST_FILES):
        match = _CHECKSUM_LINE_RE.match(line)
        if match is None:
            raise ValueError("Invalid format in %s" % CHECKSUMS_FILENAME)
        digest, fname = match.group(1), match.group(2)
        if fname != expected_name:
            raise ValueError("Unexpected filename or order in %s" % CHECKSUMS_FILENAME)
        digests[fname] = digest
    return digests


def verify_and_read_inputs(input_dir: Path) -> Tuple[str, str, str]:
    if not input_dir.exists():
        raise FileNotFoundError("Input directory does not exist")
    if not input_dir.is_dir():
        raise NotADirectoryError("Input path is not a directory")

    manifest_raw = _read_regular_file_bytes(input_dir / CHECKSUMS_FILENAME, CHECKSUMS_FILENAME)
    try:
        manifest_text = manifest_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in %s" % CHECKSUMS_FILENAME) from exc
    expected_digests = parse_checksums_manifest(manifest_text)

    raw_by_name: Dict[str, bytes] = {}
    for fname in MANIFEST_FILES:
        raw = _read_regular_file_bytes(input_dir / fname, fname)
        actual_digest = hashlib.sha256(raw).hexdigest()
        if actual_digest != expected_digests[fname]:
            raise ValueError("SHA-256 mismatch for %s" % fname)
        raw_by_name[fname] = raw

    decoded: Dict[str, str] = {}
    for fname in (SUMMARY_FILENAME, CELLS_FILENAME, PAIRED_FILENAME):
        try:
            decoded[fname] = raw_by_name[fname].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in %s" % fname) from exc

    return decoded[SUMMARY_FILENAME], decoded[CELLS_FILENAME], decoded[PAIRED_FILENAME]


def _iter_csv_rows(text: str, expected_header: Tuple[str, ...], filename: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames or tuple(reader.fieldnames) != expected_header:
        raise ValueError("Invalid CSV header in %s" % filename)
    rows = list(reader)
    if any(None in row or any(row[col] is None for col in expected_header) for row in rows):
        raise ValueError("Malformed row width in %s" % filename)
    return rows


def parse_summary_csv(text: str) -> Dict[Tuple[str, str], Dict[str, float]]:
    target_keys = frozenset((spec[0], spec[1]) for spec in SUMMARY_SPECS)
    seen: Dict[Tuple[str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, SUMMARY_HEADER, SUMMARY_FILENAME):
        if row["scope"].strip() != TARGET_SCOPE:
            continue
        key = (row["method"].strip(), row["stage"].strip())
        if key not in target_keys:
            continue
        if _parse_strict_uint(row["cells"], "cells") != EXPECTED_CELLS:
            raise ValueError("Unexpected cells count in %s" % SUMMARY_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % SUMMARY_FILENAME)
        if key in seen:
            raise ValueError("Duplicate (method, stage) key %s in %s" % (key, SUMMARY_FILENAME))
        r_val = _parse_float(row["r"], "r")
        if r_val < -1.0 - CORR_TOL or r_val > 1.0 + CORR_TOL:
            raise ValueError("Out-of-range correlation value in %s" % SUMMARY_FILENAME)
        rmse_val = _parse_float(row["rmse"], "rmse")
        if rmse_val < 0.0:
            raise ValueError("Negative rmse value in %s" % SUMMARY_FILENAME)
        bias_val = _parse_float(row["bias"], "bias")
        sd_val = _parse_float(row["sd_ratio"], "sd_ratio")
        if sd_val < 0.0:
            raise ValueError("Negative sd_ratio value in %s" % SUMMARY_FILENAME)
        seen[key] = {
            "r": r_val,
            "rmse": rmse_val,
            "bias": bias_val,
            "sd_ratio": sd_val,
        }

    parsed: Dict[Tuple[str, str], Dict[str, float]] = {}
    for spec in SUMMARY_SPECS:
        key = (spec[0], spec[1])
        if key not in seen:
            raise ValueError("Missing required summary row %s in %s" % (key, SUMMARY_FILENAME))
        parsed[key] = seen[key]
    return parsed


def parse_cells_csv(text: str) -> Dict[str, object]:
    target_models = frozenset((HEATMAP_A, HEATMAP_B))
    lead_set = frozenset(LEADS)
    month_set = frozenset(MONTHS)
    seen: Dict[Tuple[Tuple[str, str], int, int], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, CELLS_HEADER, CELLS_FILENAME):
        model_key = (row["method"].strip(), row["stage"].strip())
        if model_key not in target_models:
            continue
        lead = _parse_strict_uint(row["lead"], "lead")
        if lead not in lead_set:
            raise ValueError("Out-of-range lead in %s" % CELLS_FILENAME)
        month = _parse_strict_uint(row["month"], "month")
        if month not in month_set:
            raise ValueError("Out-of-range month in %s" % CELLS_FILENAME)
        season = row["season"].strip()
        if season != SEASONS[month - 1]:
            raise ValueError("Season-month alignment mismatch in %s" % CELLS_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % CELLS_FILENAME)
        cell_key = (model_key, lead, month)
        if cell_key in seen:
            raise ValueError("Duplicate cell key %s in %s" % (cell_key, CELLS_FILENAME))
        r_val = _parse_float(row["r"], "r")
        if r_val < -1.0 - CORR_TOL or r_val > 1.0 + CORR_TOL:
            raise ValueError("Out-of-range correlation value in %s" % CELLS_FILENAME)
        rmse_val = _parse_float(row["rmse"], "rmse")
        if rmse_val < 0.0:
            raise ValueError("Negative rmse value in %s" % CELLS_FILENAME)
        bias_val = _parse_float(row["bias"], "bias")
        sd_val = _parse_float(row["sd_ratio"], "sd_ratio")
        if sd_val < 0.0:
            raise ValueError("Negative sd_ratio value in %s" % CELLS_FILENAME)
        seen[cell_key] = {
            "r": r_val,
            "rmse": rmse_val,
            "bias": bias_val,
            "sd_ratio": sd_val,
        }

    diff_grid: List[List[float]] = []
    sum_rmse_a = 0.0
    sum_rmse_b = 0.0
    sum_r_a = 0.0
    sum_r_b = 0.0
    for month in MONTHS:
        row_diffs: List[float] = []
        for lead in LEADS:
            key_a = (HEATMAP_A, lead, month)
            key_b = (HEATMAP_B, lead, month)
            if key_a not in seen:
                raise ValueError("Incomplete cells grid for %s in %s" % (HEATMAP_A, CELLS_FILENAME))
            if key_b not in seen:
                raise ValueError("Incomplete cells grid for %s in %s" % (HEATMAP_B, CELLS_FILENAME))
            rmse_a = seen[key_a]["rmse"]
            rmse_b = seen[key_b]["rmse"]
            sum_rmse_a += rmse_a
            sum_rmse_b += rmse_b
            sum_r_a += seen[key_a]["r"]
            sum_r_b += seen[key_b]["r"]
            row_diffs.append(rmse_a - rmse_b)
        diff_grid.append(row_diffs)

    mean_rmse_a = sum_rmse_a / float(EXPECTED_CELLS)
    mean_rmse_b = sum_rmse_b / float(EXPECTED_CELLS)
    mean_r_a = sum_r_a / float(EXPECTED_CELLS)
    mean_r_b = sum_r_b / float(EXPECTED_CELLS)
    return {
        "diff": diff_grid,
        "mean_rmse_a": mean_rmse_a,
        "mean_rmse_b": mean_rmse_b,
        "mean_r_a": mean_r_a,
        "mean_r_b": mean_r_b,
        "mean_diff": mean_rmse_a - mean_rmse_b,
    }


def parse_paired_csv(text: str) -> Dict[Tuple[str, str], Dict[str, float]]:
    contrast_keys = frozenset((a_key, b_key) for a_key, b_key, _label in CONTRAST_SPECS)
    seen: Dict[Tuple[str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, PAIRED_HEADER, PAIRED_FILENAME):
        if row["scope"].strip() != TARGET_SCOPE:
            continue
        key = (row["a"].strip(), row["b"].strip())
        if key not in contrast_keys:
            continue
        if _parse_strict_uint(row["cells"], "cells") != EXPECTED_CELLS:
            raise ValueError("Unexpected cells count in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["block_years"], "block_years") != EXPECTED_BLOCK_YEARS:
            raise ValueError("Unexpected block_years in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["draws"], "draws") != EXPECTED_DRAWS:
            raise ValueError("Unexpected draws count in %s" % PAIRED_FILENAME)
        if key in seen:
            raise ValueError("Duplicate (a, b) key %s in %s" % (key, PAIRED_FILENAME))
        delta_rmse = _parse_float(row["delta_rmse"], "delta_rmse")
        rmse_low = _parse_float(row["rmse_low"], "rmse_low")
        rmse_high = _parse_float(row["rmse_high"], "rmse_high")
        sim_low = _parse_float(row["sim_low"], "sim_low")
        sim_high = _parse_float(row["sim_high"], "sim_high")
        if not (
            sim_low <= rmse_low + INTERVAL_TOL
            and rmse_low <= delta_rmse + INTERVAL_TOL
            and delta_rmse <= rmse_high + INTERVAL_TOL
            and rmse_high <= sim_high + INTERVAL_TOL
        ):
            raise ValueError("Invalid interval ordering for %s in %s" % (key, PAIRED_FILENAME))
        seen[key] = {
            "delta_rmse": delta_rmse,
            "rmse_low": rmse_low,
            "rmse_high": rmse_high,
            "sim_low": sim_low,
            "sim_high": sim_high,
        }

    parsed: Dict[Tuple[str, str], Dict[str, float]] = {}
    for a_key, b_key, _label in CONTRAST_SPECS:
        key = (a_key, b_key)
        if key not in seen:
            raise ValueError("Missing required contrast %s in %s" % (key, PAIRED_FILENAME))
        parsed[key] = seen[key]
    return parsed


def validate_cross_table_consistency(
    summary: Dict[Tuple[str, str], Dict[str, float]],
    cells: Dict[str, object],
    paired: Dict[Tuple[str, str], Dict[str, float]],
) -> None:
    mean_rmse_a = float(cells["mean_rmse_a"])  # type: ignore[arg-type]
    mean_rmse_b = float(cells["mean_rmse_b"])  # type: ignore[arg-type]
    mean_r_a = float(cells["mean_r_a"])  # type: ignore[arg-type]
    mean_r_b = float(cells["mean_r_b"])  # type: ignore[arg-type]
    mean_diff = float(cells["mean_diff"])  # type: ignore[arg-type]

    if abs(mean_rmse_a - summary[HEATMAP_A]["rmse"]) > CONSISTENCY_TOL:
        raise ValueError("Cross-table RMSE mismatch between cells.csv and summary.csv for plain08")
    if abs(mean_rmse_b - summary[HEATMAP_B]["rmse"]) > CONSISTENCY_TOL:
        raise ValueError("Cross-table RMSE mismatch between cells.csv and summary.csv for plain24")
    if abs(mean_r_a - summary[HEATMAP_A]["r"]) > CONSISTENCY_TOL:
        raise ValueError("Cross-table correlation mismatch between cells.csv and summary.csv for plain08")
    if abs(mean_r_b - summary[HEATMAP_B]["r"]) > CONSISTENCY_TOL:
        raise ValueError("Cross-table correlation mismatch between cells.csv and summary.csv for plain24")

    p08 = summary[("plain08", "ft")]["rmse"]
    p24 = summary[("plain24", "ft")]["rmse"]
    d08 = summary[("drop08", "ft")]["rmse"]
    d24 = summary[("drop24", "ft")]["rmse"]

    expected_deltas: Dict[Tuple[str, str], float] = {
        ("plain08", "plain24"): p08 - p24,
        ("drop24", "plain24"): d24 - p24,
        ("drop08", "plain08"): d08 - p08,
        ("drop08", "drop24"): d08 - d24,
        ("drop08-plain08", "drop24-plain24"): (d08 - p08) - (d24 - p24),
    }
    for key, exp_val in expected_deltas.items():
        if abs(paired[key]["delta_rmse"] - exp_val) > CONSISTENCY_TOL:
            raise ValueError("Cross-table delta_rmse mismatch for contrast %s" % (key,))

    if abs(mean_diff - paired[("plain08", "plain24")]["delta_rmse"]) > CONSISTENCY_TOL:
        raise ValueError("Cross-table mismatch between heatmap mean difference and paired.csv")


def load_verified_data(input_dir: Path) -> Dict[str, object]:
    summary_text, cells_text, paired_text = verify_and_read_inputs(input_dir)
    summary = parse_summary_csv(summary_text)
    cells = parse_cells_csv(cells_text)
    paired = parse_paired_csv(paired_text)
    validate_cross_table_consistency(summary, cells, paired)
    return {
        "summary": summary,
        "cells": cells,
        "paired": paired,
    }


def _compute_limits_and_ticks(
    values: Sequence[float],
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    locator_cls: object,
    min_pad: float = 0.015,
    nbins: int = 5,
    steps: Optional[Sequence[float]] = None,
) -> Tuple[Tuple[float, float], List[float], List[str]]:
    vmin, vmax = min(values), max(values)
    pad = max(min_pad, 0.16 * (vmax - vmin))
    lo = vmin - pad if lower_bound is None else max(lower_bound, vmin - pad)
    hi = vmax + pad if upper_bound is None else min(upper_bound, vmax + pad)
    if hi <= lo:
        if upper_bound is not None and hi >= upper_bound:
            lo = upper_bound - 0.1 if lower_bound is None else max(lower_bound, upper_bound - 0.1)
        else:
            hi = lo + 0.1
    step_list = list(steps) if steps is not None else [1, 2, 2.5, 5, 10]
    locator = locator_cls(nbins=nbins, steps=step_list)
    raw_ticks = [float(t) for t in locator.tick_values(lo, hi) if lo - 1e-9 <= float(t) <= hi + 1e-9]
    ticks = [0.0 if abs(t) < 1e-12 else t for t in raw_ticks]
    if len(ticks) < 2:
        ticks = [0.0 if abs(lo) < 1e-12 else lo, 0.0 if abs(hi) < 1e-12 else hi]
    decimals = 3 if any(abs(t * 100.0 - round(t * 100.0)) > 1e-6 for t in ticks) else 2
    fmt = "%%.%df" % decimals
    labels = [fmt % (0.0 if abs(t) < 1e-12 else t) for t in ticks]
    return (lo, hi), ticks, labels


def _nice_symmetric_scale(max_abs: float) -> Tuple[float, List[float], List[str]]:
    if max_abs <= 1e-12:
        vmax = 0.04
    else:
        exp = math.floor(math.log10(max_abs))
        base = 10.0 ** exp
        scaled = max_abs / base
        chosen = 10.0
        for mult in (1.0, 1.2, 1.6, 2.0, 2.4, 4.0, 6.0, 8.0, 10.0):
            if mult >= scaled - 1e-12:
                chosen = mult
                break
        vmax = chosen * base
    ticks = [-vmax, -0.5 * vmax, 0.0, 0.5 * vmax, vmax]
    decimals = 2
    if any(abs(t * 100.0 - round(t * 100.0)) > 1e-6 for t in ticks):
        decimals = 3
    if any(abs(t * 1000.0 - round(t * 1000.0)) > 1e-6 for t in ticks):
        decimals = 4
    labels: List[str] = []
    for tick in ticks:
        if abs(tick) < 1e-12:
            labels.append(("%%.%df" % decimals) % 0.0)
        elif tick > 0.0:
            labels.append(("+%%.%df" % decimals) % tick)
        else:
            labels.append(("%%.%df" % decimals) % tick)
    return vmax, ticks, labels


def _configure_spines_and_base(ax: object, title: str, box_spines: bool = False) -> None:
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(box_spines)
    ax.spines["right"].set_visible(box_spines)
    for name in ("left", "bottom"):
        ax.spines[name].set(color="#333333", linewidth=0.75)
    if box_spines:
        for name in ("top", "right"):
            ax.spines[name].set(color="#333333", linewidth=0.75)
    ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", color="#1A1A1A", pad=5.5)


def _plot_summary_dot_panel(
    ax: object,
    summary_data: Dict[Tuple[str, str], Dict[str, float]],
    metric: str,
    title: str,
    xlabel: str,
    xlim: Tuple[float, float],
    xticks: List[float],
    xtick_labels: List[str],
    show_yticklabels: bool,
) -> None:
    _configure_spines_and_base(ax, title, box_spines=False)
    ax.set(xlim=xlim, ylim=(len(SUMMARY_SPECS) - 0.4, -0.6))
    ax.xaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.yaxis.grid(True, color="#F2F2F2", linestyle="-", linewidth=0.55, zorder=1)
    ax.axhline(
        3.5,
        color="#BDBDBD",
        linestyle=":",
        linewidth=0.95,
        zorder=2,
        label="_group_divider",
    )

    for idx, (method, stage, label, color, marker, msize) in enumerate(SUMMARY_SPECS):
        val = float(summary_data[(method, stage)][metric])
        y_pos = float(idx)
        ax.plot(
            [val],
            [y_pos],
            linestyle="None",
            color=color,
            marker=marker,
            markersize=msize,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.75,
            zorder=4,
            label=label,
        )
        display_val = 0.0 if abs(val) < 5e-4 else val
        ax.text(
            1.15,
            y_pos,
            "%.3f" % display_val,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.4,
            color="#222222",
            clip_on=False,
        )

    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.set_yticks(list(range(len(SUMMARY_SPECS))))
    if show_yticklabels:
        ax.set_yticklabels([spec[2] for spec in SUMMARY_SPECS])
        ax.tick_params(
            axis="y",
            which="major",
            direction="out",
            length=3.0,
            width=0.75,
            colors="#222222",
            labelsize=7.7,
            pad=3.0,
            labelleft=True,
        )
    else:
        ax.set_yticklabels([])
        ax.tick_params(
            axis="y",
            which="major",
            length=0.0,
            labelleft=False,
        )
    ax.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.5,
        pad=2.8,
        labelbottom=True,
    )
    ax.set_xlabel(xlabel, fontsize=8.2, color="#1A1A1A", labelpad=4.5)


def _plot_heatmap_panel(
    fig: object,
    ax: object,
    cax: object,
    diff_arr: object,
    cmap: object,
    vmax: float,
    cb_ticks: List[float],
    cb_labels: List[str],
) -> None:
    _configure_spines_and_base(ax, PANEL_C_TITLE, box_spines=True)
    im = ax.imshow(
        diff_arr,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_xticks(list(range(len(LEADS))))
    ax.set_xticklabels([str(lead) for lead in LEADS])
    ax.set_yticks(list(range(len(SEASONS))))
    ax.set_yticklabels(list(SEASONS))
    ax.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=2.8,
        width=0.75,
        colors="#222222",
        labelsize=7.4,
        pad=2.8,
        labelbottom=True,
    )
    ax.tick_params(
        axis="y",
        which="major",
        direction="out",
        length=2.8,
        width=0.75,
        colors="#222222",
        labelsize=7.2,
        pad=2.6,
        labelleft=True,
    )
    ax.set_xlabel(LEAD_XLABEL, fontsize=8.2, color="#1A1A1A", labelpad=4.5)
    ax.set_ylabel(SEASON_YLABEL, fontsize=8.2, color="#1A1A1A", labelpad=4.5)

    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(cb_ticks)
    cb.set_ticklabels(cb_labels)
    cb.ax.tick_params(
        axis="y",
        which="major",
        direction="out",
        length=2.5,
        width=0.7,
        colors="#222222",
        labelsize=7.1,
        pad=2.5,
    )
    cb.set_label(DELTA_LABEL, fontsize=7.8, color="#1A1A1A", labelpad=4.0)
    cb.outline.set_edgecolor("#333333")
    cb.outline.set_linewidth(0.7)


def _plot_contrast_panel(
    ax: object,
    paired_data: Dict[Tuple[str, str], Dict[str, float]],
    xlim: Tuple[float, float],
    xticks: List[float],
    xtick_labels: List[str],
) -> None:
    _configure_spines_and_base(ax, PANEL_D_TITLE, box_spines=False)
    ax.set(xlim=xlim, ylim=(len(CONTRAST_SPECS) - 0.4, -0.6))
    ax.xaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.yaxis.grid(False)

    ax.axhline(
        3.5,
        color="#BDBDBD",
        linestyle=":",
        linewidth=0.95,
        zorder=1,
        label="_interaction_divider",
    )
    ax.axvline(
        0.0,
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        zorder=2,
        label="_zero_line",
    )

    for idx, (a_key, b_key, _label) in enumerate(CONTRAST_SPECS):
        entry = paired_data[(a_key, b_key)]
        y_pos = float(idx)
        ax.plot(
            [entry["sim_low"], entry["sim_high"]],
            [y_pos, y_pos],
            color=SIM_BAR_COLOR,
            linestyle="-",
            linewidth=SIM_LINEWIDTH,
            solid_capstyle="butt",
            zorder=3,
            label="_sim_%d" % idx,
        )
        ax.plot(
            [entry["rmse_low"], entry["rmse_high"]],
            [y_pos, y_pos],
            color=PW_BAR_COLOR,
            linestyle="-",
            linewidth=PW_LINEWIDTH,
            solid_capstyle="butt",
            zorder=4,
            label="_pw_%d" % idx,
        )
        ax.plot(
            [entry["delta_rmse"]],
            [y_pos],
            linestyle="None",
            marker="o",
            markersize=PT_MARKERSIZE,
            markerfacecolor=PW_BAR_COLOR,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=5,
            label="_pt_%d" % idx,
        )

    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.set_yticks(list(range(len(CONTRAST_SPECS))))
    ax.set_yticklabels([spec[2] for spec in CONTRAST_SPECS])
    ax.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.5,
        pad=2.8,
        labelbottom=True,
    )
    ax.tick_params(
        axis="y",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.6,
        pad=3.0,
        labelleft=True,
    )
    ax.set_xlabel(DELTA_LABEL, fontsize=8.2, color="#1A1A1A", labelpad=4.5)


def build_figure(data: Dict[str, object]) -> object:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    summary_data = data["summary"]  # type: ignore[assignment]
    cells_data = data["cells"]  # type: ignore[assignment]
    paired_data = data["paired"]  # type: ignore[assignment]

    fig = Figure(figsize=FIG_SIZE, dpi=FIG_DPI, facecolor="white")
    FigureCanvasAgg(fig)

    # Explicit panel positions: [left, bottom, width, height]
    ax_a = fig.add_axes([0.188, 0.605, 0.308, 0.270])
    ax_b = fig.add_axes([0.608, 0.605, 0.308, 0.270])
    ax_c = fig.add_axes([0.092, 0.145, 0.346, 0.310])
    cax = fig.add_axes([0.452, 0.145, 0.015, 0.310])
    ax_d = fig.add_axes([0.678, 0.145, 0.284, 0.310])

    rmse_vals = [float(summary_data[(spec[0], spec[1])]["rmse"]) for spec in SUMMARY_SPECS]
    r_vals = [float(summary_data[(spec[0], spec[1])]["r"]) for spec in SUMMARY_SPECS]
    rmse_xlim, rmse_xticks, rmse_xlabels = _compute_limits_and_ticks(
        rmse_vals, 0.0, None, MaxNLocator, min_pad=0.015, nbins=5, steps=[1, 2, 2.5, 5, 10],
    )
    r_xlim, r_xticks, r_xlabels = _compute_limits_and_ticks(
        r_vals, -1.0, 1.0, MaxNLocator, min_pad=0.015, nbins=5, steps=[1, 2, 2.5, 5, 10],
    )

    _plot_summary_dot_panel(
        ax=ax_a,
        summary_data=summary_data,
        metric="rmse",
        title=PANEL_A_TITLE,
        xlabel=RMSE_XLABEL,
        xlim=rmse_xlim,
        xticks=rmse_xticks,
        xtick_labels=rmse_xlabels,
        show_yticklabels=True,
    )
    _plot_summary_dot_panel(
        ax=ax_b,
        summary_data=summary_data,
        metric="r",
        title=PANEL_B_TITLE,
        xlabel=CORR_XLABEL,
        xlim=r_xlim,
        xticks=r_xticks,
        xtick_labels=r_xlabels,
        show_yticklabels=False,
    )

    diff_arr = np.asarray(cells_data["diff"], dtype=float)
    max_abs = float(np.max(np.abs(diff_arr)))
    vmax, cb_ticks, cb_labels = _nice_symmetric_scale(max_abs)
    cmap = LinearSegmentedColormap.from_list("duration_rdbu_r", list(DIVERGING_COLORS), N=256)
    _plot_heatmap_panel(
        fig=fig,
        ax=ax_c,
        cax=cax,
        diff_arr=diff_arr,
        cmap=cmap,
        vmax=vmax,
        cb_ticks=cb_ticks,
        cb_labels=cb_labels,
    )

    contrast_x_vals = [0.0]
    for a_key, b_key, _label in CONTRAST_SPECS:
        entry = paired_data[(a_key, b_key)]
        contrast_x_vals.extend([
            float(entry["sim_low"]),
            float(entry["rmse_low"]),
            float(entry["delta_rmse"]),
            float(entry["rmse_high"]),
            float(entry["sim_high"]),
        ])
    dx_xlim, dx_xticks, dx_xlabels = _compute_limits_and_ticks(
        contrast_x_vals,
        None,
        None,
        MaxNLocator,
        min_pad=0.01,
        nbins=4,
        steps=[1, 2, 2.5, 5, 10],
    )
    _plot_contrast_panel(
        ax=ax_d,
        paired_data=paired_data,
        xlim=dx_xlim,
        xticks=dx_xticks,
        xtick_labels=dx_xlabels,
    )

    fig.text(
        0.505,
        0.978,
        TITLE_TEXT,
        ha="center",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color="#1A1A1A",
    )
    fig.text(
        0.042,
        0.014,
        FOOTNOTE_TEXT,
        ha="left",
        va="bottom",
        fontsize=7.0,
        color="#333333",
        linespacing=1.25,
    )
    return fig


def render_png_bytes(fig: object) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, facecolor="white", metadata={"Software": None})
    return buf.getvalue()


def write_png(out_dir: Path, png_bytes: bytes) -> Path:
    if os.path.lexists(str(out_dir)):
        raise FileExistsError("Output path already exists")
    created, cur = [], Path(os.path.abspath(str(out_dir)))  # type: Tuple[List[Path], Path]
    while not os.path.lexists(str(cur)) and cur.parent != cur:
        created.append(cur)
        cur = cur.parent
    out_dir.mkdir(parents=True, exist_ok=False)
    target = out_dir / OUT_FILENAME
    try:
        with open(str(target), "xb") as fh:
            fh.write(png_bytes)
    except BaseException:
        with suppress(OSError):
            os.unlink(str(target))
        for path in created:
            with suppress(OSError):
                path.rmdir()
        raise
    return target


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot pretraining-duration and regularization Nino3.4 figure for GODAS 1984-2017."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Verified duration results directory.")
    parser.add_argument("--out", type=Path, required=True, help="Brand-new output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if os.path.lexists(str(args.out)):
            raise FileExistsError("Output path already exists")
        write_png(args.out, render_png_bytes(build_figure(load_verified_data(args.input))))
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as exc:
        msg = (
            exc.args[0]
            if exc.args and getattr(exc, "filename", None) is None
            else (getattr(exc, "strerror", None) or type(exc).__name__)
        )
        sys.stderr.write("Error - %s\n" % msg)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
