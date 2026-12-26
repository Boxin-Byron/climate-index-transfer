"""Generate the 2x2 matched-transfer Nino3.4 figure for GODAS 1984-2017."""

import argparse
from contextlib import suppress
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

BANDS_SHA256 = "462a451c41cbc1760deaa432386656bec915be7b2822c3f59facad75304e8620"
LEADS_SHA256 = "626622d8944f15b98af16df2a558555b39dcb121e79b63167bf718d19189c049"
PAIRED_SHA256 = "5d58822e23cca5d3e7ab58512a08777c460a567ac62678c3eb8ef7fbb96d0f4a"

DEFAULT_INPUT = Path("results/nino34/matched_steps")
BANDS_FILENAME = "bands.csv"
LEADS_FILENAME = "leads.csv"
PAIRED_FILENAME = "paired.csv"
OUT_FILENAME = "matched_transfer.png"

TARGET_DATASET = "godas"
LEADS_TARGET_SEASON = "ALL"
BANDS_TARGET_BAND = "13-23"
PAIRED_TARGET_FAMILY = "teacher"

LEADS_EXPECTED_CELLS = 12
BANDS_EXPECTED_CELLS = 11
PAIRED_EXPECTED_CELLS = 132
EXPECTED_YEARS = 34
PAIRED_EXPECTED_DRAWS = 10000
PAIRED_EXPECTED_BLOCK_YEARS = 3
CORR_TOL = 1e-9
INTERVAL_TOL = 1e-12

LEADS_REQUIRED_COLUMNS = (
    "dataset", "lead", "season", "method", "cells", "n_years",
    "r", "rmse", "mae", "bias", "sd_ratio",
)
BANDS_REQUIRED_COLUMNS = (
    "dataset", "band", "season", "method", "cells", "n_years",
    "r", "rmse", "mae", "bias", "sd_ratio",
)
PAIRED_REQUIRED_COLUMNS = (
    "dataset", "family", "a", "b", "cells", "n_years", "draws", "block_years",
    "delta_rmse", "rmse_low", "rmse_high", "sim_low", "sim_high",
    "delta_r", "r_low", "r_high",
)

LEADS = tuple(range(2, 24))
LEAD_XTICKS = (2, 5, 8, 11, 14, 17, 20, 23)
LEAD_XLIM = (1.4, 23.6)
SHADE_WINDOW = (13.0, 23.0)
SHADE_COLOR = "#EFF3F7"

SEASONS = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
SEASON_XLIM = (-0.5, 11.5)

# (method_key, legend_label, color, linestyle, linewidth, marker, ms_lead, ms_season, ms_legend, zorder)
CURVE_SPECS = (
    ("ham", "Ham archived CNN", "#1A1A1A", "--", 1.45, "None", 0.0, 0.0, 0.0, 3),
    ("old", "Separate FNO + Transformer", "#5B7C99", "-", 1.45, "s", 3.2, 4.1, 4.8, 4),
    ("anc_full_final", "Shared, XRO annealed (620 steps)", "#009E73", "-", 1.55, "^", 3.4, 4.3, 5.0, 5),
    ("xro_early", "Shared, labels only (50 steps)", "#D55E00", "-", 2.25, "o", 3.8, 4.8, 5.4, 6),
)

CONTRAST_SPECS = (
    ("xro_pre", "both_pre", "No teacher, 0 steps"),
    ("xro_early", "both_early", "No teacher, 50"),
    ("xro_early", "shrink_early", "Zero target, 50"),
    ("xro_early", "ro_early", "Two-state RO, 50"),
    ("xro_early", "linear_early", "Linear, 50"),
)

TITLE_TEXT = "XRO pretraining and transfer for Ni\u00f1o3.4"
PANEL_A_TITLE = "(a) Lead-time correlation\nMean across 12 seasons at each lead"
PANEL_B_TITLE = "(b) Lead-time RMSE\nMean across 12 seasons at each lead"
PANEL_C_TITLE = "(c) Seasonal correlation\nMean across leads 13\u201323 months"
PANEL_D_TITLE = "(d) Pretraining contrasts (leads 13\u201323)\nXRO minus baseline (negative favors XRO)"

LEAD_XLABEL = "Lead time (months)"
SEASON_XLABEL = "Target season"
CORR_YLABEL = "Pearson r"
RMSE_YLABEL = "RMSE (\u00b0C)"
DELTA_XLABEL = "\u0394RMSE (\u00b0C)"

FOOTNOTE_TEXT = (
    "GODAS 1984\u20132017. Panels (a, b) show 12-season means, with shading over leads 13\u201323 months.\n"
    "Panel (d) compares pretraining targets at 0 or 50 label-only updates, leads 13\u201323 months.\n"
    "Thick and thin bars in (d) show pointwise and simultaneous 95% intervals (12 comparisons)."
)

SIM_BAR_COLOR = "#8C4A1E"
PW_BAR_COLOR = "#D55E00"
SIM_LINEWIDTH = 1.35
PW_LINEWIDTH = 3.40
PT_MARKERSIZE = 5.6

FIG_SIZE, FIG_DPI = (9.6, 7.0), 300


def _parse_strict_uint(raw: str, name: str) -> int:
    token = raw.strip()
    if not token or not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise ValueError("Invalid integer for %s" % name)
    return int(token)


def _parse_float(raw: str, name: str) -> float:
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError("Invalid float for %s" % name) from exc
    if not math.isfinite(val):
        raise ValueError("Non-finite float for %s" % name)
    return val


def _iter_csv_rows(text: str, required_columns: Sequence[str], filename: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if (
        not reader.fieldnames
        or any(not col.strip() for col in reader.fieldnames)
        or len(set(reader.fieldnames)) != len(reader.fieldnames)
    ):
        raise ValueError("Invalid CSV header in %s" % filename)
    if any(col not in reader.fieldnames for col in required_columns):
        raise ValueError("Missing required columns in %s" % filename)
    rows = list(reader)
    if any(None in row or any(row[col] is None for col in reader.fieldnames) for row in rows):
        raise ValueError("Malformed row width in %s" % filename)
    return rows


def _read_verified_csv(path: Path, filename: str, expected_sha256: str) -> str:
    if path.is_dir():
        raise IsADirectoryError("Expected CSV file is a directory: %s" % filename)
    if not path.is_file():
        raise FileNotFoundError("Required CSV file does not exist: %s" % filename)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = expected_sha256.lower()
    if digest != expected:
        raise ValueError("SHA-256 mismatch for %s (expected %s, got %s)" % (filename, expected, digest))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in %s" % filename) from exc


def verify_and_read_inputs(input_dir: Path) -> Tuple[str, str, str]:
    if not input_dir.exists():
        raise FileNotFoundError("Input directory does not exist")
    if not input_dir.is_dir():
        raise NotADirectoryError("Input path is not a directory")
    bands_text = _read_verified_csv(input_dir / BANDS_FILENAME, BANDS_FILENAME, BANDS_SHA256)
    leads_text = _read_verified_csv(input_dir / LEADS_FILENAME, LEADS_FILENAME, LEADS_SHA256)
    paired_text = _read_verified_csv(input_dir / PAIRED_FILENAME, PAIRED_FILENAME, PAIRED_SHA256)
    return bands_text, leads_text, paired_text


def parse_leads_csv(text: str) -> Dict[str, Dict[int, Dict[str, float]]]:
    methods = frozenset(spec[0] for spec in CURVE_SPECS)
    lead_set = frozenset(LEADS)
    seen: Dict[Tuple[int, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, LEADS_REQUIRED_COLUMNS, LEADS_FILENAME):
        if row["dataset"].strip() != TARGET_DATASET:
            continue
        if row["season"].strip() != LEADS_TARGET_SEASON:
            continue
        method = row["method"].strip()
        if method not in methods:
            continue
        lead = _parse_strict_uint(row["lead"], "lead")
        if lead not in lead_set:
            continue
        if _parse_strict_uint(row["cells"], "cells") != LEADS_EXPECTED_CELLS:
            raise ValueError("Unexpected cells count in %s" % LEADS_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % LEADS_FILENAME)
        key = (lead, method)
        if key in seen:
            raise ValueError("Duplicate (lead, method) key %s in %s" % (key, LEADS_FILENAME))
        r_val = _parse_float(row["r"], "r")
        if r_val < -1.0 - CORR_TOL or r_val > 1.0 + CORR_TOL:
            raise ValueError("Out-of-range correlation value in %s" % LEADS_FILENAME)
        rmse_val = _parse_float(row["rmse"], "rmse")
        if rmse_val < 0.0:
            raise ValueError("Negative rmse value in %s" % LEADS_FILENAME)
        seen[key] = {"r": r_val, "rmse": rmse_val}

    parsed: Dict[str, Dict[int, Dict[str, float]]] = {}
    for spec in CURVE_SPECS:
        method = spec[0]
        if any((lead, method) not in seen for lead in LEADS):
            raise ValueError("Incomplete lead set for %s in %s" % (method, LEADS_FILENAME))
        parsed[method] = {lead: seen[(lead, method)] for lead in LEADS}
    return parsed


def parse_bands_csv(text: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    methods = frozenset(spec[0] for spec in CURVE_SPECS)
    season_set = frozenset(SEASONS)
    seen: Dict[Tuple[str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, BANDS_REQUIRED_COLUMNS, BANDS_FILENAME):
        if row["dataset"].strip() != TARGET_DATASET:
            continue
        if row["band"].strip() != BANDS_TARGET_BAND:
            continue
        season = row["season"].strip()
        if season not in season_set:
            continue
        method = row["method"].strip()
        if method not in methods:
            continue
        if _parse_strict_uint(row["cells"], "cells") != BANDS_EXPECTED_CELLS:
            raise ValueError("Unexpected cells count in %s" % BANDS_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % BANDS_FILENAME)
        key = (season, method)
        if key in seen:
            raise ValueError("Duplicate (season, method) key %s in %s" % (key, BANDS_FILENAME))
        r_val = _parse_float(row["r"], "r")
        if r_val < -1.0 - CORR_TOL or r_val > 1.0 + CORR_TOL:
            raise ValueError("Out-of-range correlation value in %s" % BANDS_FILENAME)
        rmse_val = _parse_float(row["rmse"], "rmse")
        if rmse_val < 0.0:
            raise ValueError("Negative rmse value in %s" % BANDS_FILENAME)
        seen[key] = {"r": r_val, "rmse": rmse_val}

    parsed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for spec in CURVE_SPECS:
        method = spec[0]
        if any((season, method) not in seen for season in SEASONS):
            raise ValueError("Incomplete season set for %s in %s" % (method, BANDS_FILENAME))
        parsed[method] = {season: seen[(season, method)] for season in SEASONS}
    return parsed


def parse_paired_csv(text: str) -> Dict[Tuple[str, str], Dict[str, float]]:
    contrast_keys = frozenset((a_key, b_key) for a_key, b_key, _label in CONTRAST_SPECS)
    seen: Dict[Tuple[str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, PAIRED_REQUIRED_COLUMNS, PAIRED_FILENAME):
        if row["dataset"].strip() != TARGET_DATASET:
            continue
        if row["family"].strip() != PAIRED_TARGET_FAMILY:
            continue
        key = (row["a"].strip(), row["b"].strip())
        if key not in contrast_keys:
            continue
        if _parse_strict_uint(row["cells"], "cells") != PAIRED_EXPECTED_CELLS:
            raise ValueError("Unexpected cells count in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["draws"], "draws") != PAIRED_EXPECTED_DRAWS:
            raise ValueError("Unexpected draws count in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["block_years"], "block_years") != PAIRED_EXPECTED_BLOCK_YEARS:
            raise ValueError("Unexpected block_years in %s" % PAIRED_FILENAME)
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


def load_verified_data(input_dir: Path) -> Dict[str, object]:
    bands_text, leads_text, paired_text = verify_and_read_inputs(input_dir)
    return {
        "bands": parse_bands_csv(bands_text),
        "leads": parse_leads_csv(leads_text),
        "paired": parse_paired_csv(paired_text),
    }


def _compute_limits_and_ticks(
    values: Sequence[float],
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    locator_cls: object,
    min_pad: float = 0.02,
    nbins: int = 6,
    steps: Optional[Sequence[float]] = None,
) -> Tuple[Tuple[float, float], List[float], List[str]]:
    vmin, vmax = min(values), max(values)
    pad = max(min_pad, 0.14 * (vmax - vmin))
    lo = vmin - pad if lower_bound is None else max(lower_bound, vmin - pad)
    hi = vmax + pad if upper_bound is None else min(upper_bound, vmax + pad)
    if hi <= lo:
        if upper_bound is not None and hi >= upper_bound:
            lo = upper_bound - 0.1 if lower_bound is None else max(lower_bound, upper_bound - 0.1)
        else:
            hi = lo + 0.1
    step_list = list(steps) if steps is not None else [1, 1.5, 2, 2.5, 5, 10]
    locator = locator_cls(nbins=nbins, steps=step_list)
    raw_ticks = [float(t) for t in locator.tick_values(lo, hi) if lo - 1e-9 <= float(t) <= hi + 1e-9]
    ticks = [0.0 if abs(t) < 1e-12 else t for t in raw_ticks]
    if len(ticks) < 2:
        ticks = [0.0 if abs(lo) < 1e-12 else lo, 0.0 if abs(hi) < 1e-12 else hi]
    decimals = 3 if any(abs(t * 100.0 - round(t * 100.0)) > 1e-6 for t in ticks) else 2
    fmt = "%%.%df" % decimals
    labels = [fmt % (0.0 if abs(t) < 1e-12 else t) for t in ticks]
    return (lo, hi), ticks, labels


def _configure_spines_and_base(ax: object, title: str) -> None:
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set(color="#333333", linewidth=0.75)
    ax.spines["bottom"].set(color="#333333", linewidth=0.75)
    ax.set_title(title, loc="left", fontsize=7.8, fontweight="bold", color="#1A1A1A", pad=5.0)


def _plot_lead_panel(
    ax: object,
    lead_arr: object,
    leads_data: Dict[str, Dict[int, Dict[str, float]]],
    metric: str,
    ylabel: str,
    title: str,
    ylim: Tuple[float, float],
    yticks: List[float],
    ytick_labels: List[str],
) -> None:
    _configure_spines_and_base(ax, title)
    ax.set(xlim=LEAD_XLIM, ylim=ylim)
    ax.axvspan(
        SHADE_WINDOW[0],
        SHADE_WINDOW[1],
        facecolor=SHADE_COLOR,
        edgecolor="none",
        zorder=0,
        label="_long_lead_window",
    )
    ax.yaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.xaxis.grid(False)

    for method, label, color, lstyle, lwidth, marker, ms_lead, _ms_s, _ms_l, zorder in CURVE_SPECS:
        y_vals = [leads_data[method][lead][metric] for lead in LEADS]
        kwargs = {
            "color": color,
            "linestyle": lstyle,
            "linewidth": lwidth,
            "zorder": zorder,
            "label": label,
        }
        if marker != "None":
            kwargs.update({
                "marker": marker,
                "markersize": ms_lead,
                "markerfacecolor": color,
                "markeredgecolor": "white",
                "markeredgewidth": 0.45,
            })
        ax.plot(lead_arr, y_vals, **kwargs)

    ax.set_xticks(list(LEAD_XTICKS))
    ax.set_xticklabels([str(x) for x in LEAD_XTICKS])
    ax.set_yticks(yticks)
    ax.set_yticklabels(ytick_labels)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.6,
        pad=2.8,
        labelbottom=True,
        labelleft=True,
    )
    ax.set_xlabel(LEAD_XLABEL, fontsize=8.2, color="#1A1A1A", labelpad=4.5)
    ax.set_ylabel(ylabel, fontsize=8.2, color="#1A1A1A", labelpad=4.5)


def _plot_season_panel(
    ax: object,
    season_arr: object,
    bands_data: Dict[str, Dict[str, Dict[str, float]]],
    ylim: Tuple[float, float],
    yticks: List[float],
    ytick_labels: List[str],
) -> None:
    _configure_spines_and_base(ax, PANEL_C_TITLE)
    ax.set(xlim=SEASON_XLIM, ylim=ylim)
    ax.yaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.xaxis.grid(False)

    for method, label, color, lstyle, lwidth, marker, _ms_ld, ms_season, _ms_l, zorder in CURVE_SPECS:
        y_vals = [bands_data[method][season]["r"] for season in SEASONS]
        kwargs = {
            "color": color,
            "linestyle": lstyle,
            "linewidth": lwidth,
            "zorder": zorder,
            "label": label,
        }
        if marker != "None":
            kwargs.update({
                "marker": marker,
                "markersize": ms_season,
                "markerfacecolor": color,
                "markeredgecolor": "white",
                "markeredgewidth": 0.55,
            })
        ax.plot(season_arr, y_vals, **kwargs)

    ax.set_xticks(list(range(len(SEASONS))))
    ax.set_yticks(yticks)
    ax.set_yticklabels(ytick_labels)
    ax.tick_params(
        axis="y",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.6,
        pad=2.8,
        labelleft=True,
    )
    ax.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.0,
        pad=2.8,
        labelbottom=True,
    )
    ax.set_xticklabels(list(SEASONS), rotation=45, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax.set_xlabel(SEASON_XLABEL, fontsize=8.2, color="#1A1A1A", labelpad=4.5)
    ax.set_ylabel(CORR_YLABEL, fontsize=8.2, color="#1A1A1A", labelpad=4.5)


def _plot_contrast_panel(
    ax: object,
    paired_data: Dict[Tuple[str, str], Dict[str, float]],
    xlim: Tuple[float, float],
    xticks: List[float],
    xtick_labels: List[str],
) -> None:
    _configure_spines_and_base(ax, PANEL_D_TITLE)
    ax.set(xlim=xlim, ylim=(len(CONTRAST_SPECS) - 0.4, -0.6))
    ax.xaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.yaxis.grid(False)

    ax.axhline(
        0.5,
        color="#DCDCDC",
        linestyle=":",
        linewidth=0.8,
        zorder=1,
        label="_step_divider",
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
        labelsize=7.6,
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
        labelsize=7.5,
        pad=2.8,
        labelleft=True,
    )
    ax.set_xlabel(DELTA_XLABEL, fontsize=8.2, color="#1A1A1A", labelpad=4.5)


def build_figure(data: Dict[str, object]) -> object:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    leads_data = data["leads"]  # type: ignore[assignment]
    bands_data = data["bands"]  # type: ignore[assignment]
    paired_data = data["paired"]  # type: ignore[assignment]

    fig = Figure(figsize=FIG_SIZE, dpi=FIG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.080, right=0.976, bottom=0.185, top=0.805,
        wspace=0.45, hspace=0.62,
    )

    lead_arr = np.asarray(LEADS, dtype=float)
    season_arr = np.asarray(range(len(SEASONS)), dtype=float)

    lead_r_vals = [
        float(leads_data[spec[0]][lead]["r"])
        for spec in CURVE_SPECS
        for lead in LEADS
    ]
    lead_rmse_vals = [
        float(leads_data[spec[0]][lead]["rmse"])
        for spec in CURVE_SPECS
        for lead in LEADS
    ]
    season_r_vals = [
        float(bands_data[spec[0]][season]["r"])
        for spec in CURVE_SPECS
        for season in SEASONS
    ]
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

    r_ylim, r_yticks, r_ylabels = _compute_limits_and_ticks(lead_r_vals, -1.0, 1.0, MaxNLocator)
    rmse_ylim, rmse_yticks, rmse_ylabels = _compute_limits_and_ticks(lead_rmse_vals, 0.0, None, MaxNLocator)
    sr_ylim, sr_yticks, sr_ylabels = _compute_limits_and_ticks(season_r_vals, -1.0, 1.0, MaxNLocator)
    dx_xlim, dx_xticks, dx_xlabels = _compute_limits_and_ticks(
        contrast_x_vals,
        None,
        None,
        MaxNLocator,
        min_pad=0.01,
        nbins=5,
        steps=[1, 2, 2.5, 5, 10],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    _plot_lead_panel(
        ax=ax_a,
        lead_arr=lead_arr,
        leads_data=leads_data,
        metric="r",
        ylabel=CORR_YLABEL,
        title=PANEL_A_TITLE,
        ylim=r_ylim,
        yticks=r_yticks,
        ytick_labels=r_ylabels,
    )

    ax_b = fig.add_subplot(gs[0, 1])
    _plot_lead_panel(
        ax=ax_b,
        lead_arr=lead_arr,
        leads_data=leads_data,
        metric="rmse",
        ylabel=RMSE_YLABEL,
        title=PANEL_B_TITLE,
        ylim=rmse_ylim,
        yticks=rmse_yticks,
        ytick_labels=rmse_ylabels,
    )

    ax_c = fig.add_subplot(gs[1, 0])
    _plot_season_panel(
        ax=ax_c,
        season_arr=season_arr,
        bands_data=bands_data,
        ylim=sr_ylim,
        yticks=sr_yticks,
        ytick_labels=sr_ylabels,
    )

    ax_d = fig.add_subplot(gs[1, 1])
    _plot_contrast_panel(
        ax=ax_d,
        paired_data=paired_data,
        xlim=dx_xlim,
        xticks=dx_xticks,
        xtick_labels=dx_xlabels,
    )

    legend_handles = []
    for _method, label, color, lstyle, lwidth, marker, _ms_ld, _ms_s, ms_leg, _zorder in CURVE_SPECS:
        handle_kwargs = {
            "color": color,
            "linestyle": lstyle,
            "linewidth": lwidth,
            "label": label,
        }
        if marker != "None":
            handle_kwargs.update({
                "marker": marker,
                "markersize": ms_leg,
                "markerfacecolor": color,
                "markeredgecolor": "white",
                "markeredgewidth": 0.6,
            })
        legend_handles.append(Line2D([0], [0], **handle_kwargs))

    fig.text(0.528, 0.976, TITLE_TEXT, ha="center", va="top", fontsize=10.6, fontweight="bold", color="#1A1A1A")
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.528, 0.934),
        ncol=2,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.8,
        handlelength=2.4,
        handletextpad=0.55,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    fig.text(0.080, 0.014, FOOTNOTE_TEXT, fontsize=7.0, color="#333333", ha="left", va="bottom", linespacing=1.22)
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
    parser = argparse.ArgumentParser(description="Plot matched-transfer Nino3.4 figure for GODAS 1984-2017.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Verified matched_steps directory.")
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
