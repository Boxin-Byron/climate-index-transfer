"""Generate the 2x3 Nino3.4 long-lead transfer-step trajectory figure."""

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

EXPECTED_SHA256 = "72540cd6a3796243e0fb070c4b9c57cf9a5b897b6062aca433fd41212d99be8a"
DEFAULT_INPUT = Path("results/nino34/anchored/bands.csv")
OUT_FILENAME = "transfer_steps.png"
TARGET_BAND = "13-23"
TARGET_SEASON = "ALL"
EXPECTED_CELLS = 132
REQUIRED_COLUMNS = (
    "dataset", "band", "season", "method", "cells", "n_years", "r", "rmse", "mae", "bias", "sd_ratio",
)
CORE_METHODS = (
    "pre",
    "full_early", "full_final",
    "labels_early", "labels_final",
    "readout_early", "readout_final",
    "adapter_early", "adapter_final",
)
DATASET_SPECS = (
    ("soda", "(a) SODA 1950\u201372\nSODA training through 1946", "(d)", ("Initial", "40", "460"), 23, False),
    ("godas_short", "(b) GODAS 1984\u20132017\nSODA training through 1946", "(e)", ("Initial", "40", "460"), 34, True),
    ("godas_full", "(c) GODAS 1984\u20132017\nSODA training through 1972", "(f)", ("Initial", "50", "620"), 34, True),
)
MODE_SPECS = (
    ("labels", "Full, labels only", "#D55E00", "o", 2.30, 6.2, 6, 1.00),
    ("full", "Full + XRO", "#0072B2", "s", 1.50, 5.0, 5, 0.92),
    ("readout", "Readout", "#009E73", "^", 1.45, 5.2, 4, 0.90),
    ("adapter", "Adapter", "#7A5195", "D", 1.45, 4.6, 4, 0.90),
)
ROW_SPECS = (
    ("rmse", "RMSE (\u00b0C)", 0.0, None),
    ("r", "Pearson r", -1.0, 1.0),
)
X_POS = (0.0, 1.0, 2.0)
X_LIM = (-0.28, 2.28)
INITIAL_LABEL = "Shared initial (XRO)"
HAM_LABEL = "Ham archived CNN (GODAS)"
HAM_COLOR = "#8C8C8C"
TITLE_TEXT = "XRO pretraining | Ni\u00f1o3.4 at leads 13\u201323 months"
X_AXIS_LABEL = "Optimizer steps (categorical spacing)"
FOOTNOTE_TEXT = (
    "Each column covers 132 cells (leads 13\u201323, all 12 seasons), taking the three-seed mean before scoring.\n"
    "Categorical spacing spans unequal optimizer steps. Lines connect observed snapshots only, without continuous observations."
)
FIG_SIZE, FIG_DPI = (8.4, 5.8), 300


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


def _iter_csv_rows(text: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if (
        not reader.fieldnames
        or any(not col.strip() for col in reader.fieldnames)
        or len(set(reader.fieldnames)) != len(reader.fieldnames)
    ):
        raise ValueError("Invalid CSV header in bands.csv")
    if any(col not in reader.fieldnames for col in REQUIRED_COLUMNS):
        raise ValueError("Missing required columns in bands.csv")
    rows = list(reader)
    if any(None in row or any(row[col] is None for col in reader.fieldnames) for row in rows):
        raise ValueError("Malformed row width in bands.csv")
    return rows


def verify_and_read_input(path: Path) -> str:
    if path.is_dir():
        raise IsADirectoryError("Input path is a directory")
    if not path.is_file():
        raise FileNotFoundError("Input CSV file does not exist")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = EXPECTED_SHA256.lower()
    if digest != expected:
        raise ValueError("SHA-256 mismatch for bands.csv (expected %s, got %s)" % (expected, digest))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in bands.csv") from exc


def parse_bands_csv(text: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    dataset_meta = {spec[0]: (spec[4], spec[5]) for spec in DATASET_SPECS}
    relevant_methods = frozenset(CORE_METHODS) | frozenset(("ham",))
    seen: Dict[Tuple[str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text):
        dataset = row["dataset"].strip()
        if row["band"].strip() != TARGET_BAND or row["season"].strip() != TARGET_SEASON or dataset not in dataset_meta:
            continue
        method = row["method"].strip()
        if method not in relevant_methods:
            continue
        expected_n_years, require_ham = dataset_meta[dataset]
        if method == "ham" and not require_ham:
            raise ValueError("Unexpected ham row for dataset %s in bands.csv" % dataset)
        if _parse_strict_uint(row["cells"], "cells") != EXPECTED_CELLS:
            raise ValueError("Unexpected cells count in bands.csv")
        if _parse_strict_uint(row["n_years"], "n_years") != expected_n_years:
            raise ValueError("Unexpected n_years for dataset %s in bands.csv" % dataset)
        key = (dataset, method)
        if key in seen:
            raise ValueError("Duplicate (dataset, method) key %s in bands.csv" % (key,))
        r_val = _parse_float(row["r"], "r")
        if r_val < -1.0 - 1e-9 or r_val > 1.0 + 1e-9:
            raise ValueError("Out-of-range correlation value in bands.csv")
        rmse_val = _parse_float(row["rmse"], "rmse")
        if rmse_val < 0.0:
            raise ValueError("Negative rmse value in bands.csv")
        seen[key] = {"rmse": rmse_val, "r": r_val}

    parsed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for dataset, _top_t, _bot_t, _xlabels, _ny, require_ham in DATASET_SPECS:
        expected_methods = CORE_METHODS + (("ham",) if require_ham else ())
        if any((dataset, method) not in seen for method in expected_methods):
            raise ValueError("Incomplete method set for dataset %s in bands.csv" % dataset)
        parsed[dataset] = {method: seen[(dataset, method)] for method in expected_methods}
    return parsed


def load_verified_data(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    return parse_bands_csv(verify_and_read_input(path))


def _compute_row_limits_and_ticks(
    values: Sequence[float],
    lower_bound: float,
    upper_bound: Optional[float],
    locator_cls: object,
) -> Tuple[Tuple[float, float], List[float], List[str]]:
    vmin, vmax = min(values), max(values)
    pad = max(0.02, 0.14 * (vmax - vmin))
    lo = max(lower_bound, vmin - pad)
    hi = vmax + pad if upper_bound is None else min(upper_bound, vmax + pad)
    if hi <= lo:
        if upper_bound is not None and hi >= upper_bound:
            lo = max(lower_bound, upper_bound - 0.1)
        else:
            hi = lo + 0.1
    locator = locator_cls(nbins=6, steps=[1, 2, 2.5, 5, 10])
    raw_ticks = [float(t) for t in locator.tick_values(lo, hi) if lo - 1e-9 <= float(t) <= hi + 1e-9]
    ticks = [0.0 if abs(t) < 1e-12 else t for t in raw_ticks]
    if len(ticks) < 2:
        ticks = [lo, hi]
    decimals = 3 if any(abs(t * 100.0 - round(t * 100.0)) > 1e-6 for t in ticks) else 2
    fmt = "%%.%df" % decimals
    labels = [fmt % t for t in ticks]
    return (lo, hi), ticks, labels


def _plot_panel(
    ax: object,
    x_arr: object,
    ds_data: Dict[str, Dict[str, float]],
    metric: str,
    title: str,
    x_labels: Tuple[str, str, str],
    ylim: Tuple[float, float],
    yticks: List[float],
    ytick_labels: List[str],
    show_x: bool,
    show_y: bool,
    y_label: str,
    show_x_axis_label: bool,
    require_ham: bool,
) -> None:
    ax.set(facecolor="white", xlim=X_LIM, ylim=ylim)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.xaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set(color="#333333", linewidth=0.75)
    ax.spines["bottom"].set(color="#333333", linewidth=0.75)

    if require_ham:
        ax.axhline(
            ds_data["ham"][metric],
            color=HAM_COLOR,
            linestyle="--",
            linewidth=1.1,
            zorder=2,
            label=HAM_LABEL,
        )

    pre_val = ds_data["pre"][metric]
    for mode, label, color, marker, lwidth, msize, zorder, alpha in MODE_SPECS:
        y_vals = [pre_val, ds_data["%s_early" % mode][metric], ds_data["%s_final" % mode][metric]]
        ax.plot(
            x_arr,
            y_vals,
            color=color,
            marker=marker,
            markersize=msize,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=lwidth,
            linestyle="-",
            markevery=[1, 2],
            alpha=alpha,
            zorder=zorder,
            label=label,
        )

    ax.plot(
        [X_POS[0]],
        [pre_val],
        linestyle="None",
        marker="o",
        markersize=5.4,
        markerfacecolor="white",
        markeredgecolor="#1A1A1A",
        markeredgewidth=1.4,
        zorder=7,
        label=INITIAL_LABEL,
    )

    ax.set_xticks(list(X_POS))
    ax.set_xticklabels(list(x_labels))
    ax.set_yticks(yticks)
    ax.set_yticklabels(ytick_labels)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.8,
        pad=2.8,
        labelbottom=show_x,
        labelleft=show_y,
    )
    if show_y:
        ax.set_ylabel(y_label, fontsize=8.6, color="#1A1A1A", labelpad=5.0)
    if show_x_axis_label:
        ax.set_xlabel(X_AXIS_LABEL, fontsize=8.6, color="#1A1A1A", labelpad=4.5)
    ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", color="#1A1A1A", pad=4.5)


def build_figure(data: Dict[str, Dict[str, Dict[str, float]]]) -> object:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=FIG_SIZE, dpi=FIG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(2, 3, figure=fig, left=0.095, right=0.975, bottom=0.170, top=0.755, wspace=0.11, hspace=0.23)
    x_arr = np.asarray(X_POS, dtype=float)

    for row_idx, (metric, y_label, lower_bound, upper_bound) in enumerate(ROW_SPECS):
        row_values: List[float] = []
        for dataset, _top_t, _bot_t, _xlabels, _ny, require_ham in DATASET_SPECS:
            ds_data = data[dataset]
            for method in CORE_METHODS:
                row_values.append(float(ds_data[method][metric]))
            if require_ham:
                row_values.append(float(ds_data["ham"][metric]))
        ylim, yticks, ytick_labels = _compute_row_limits_and_ticks(
            row_values, lower_bound, upper_bound, MaxNLocator,
        )
        for col_idx, (dataset, top_title, bot_title, x_labels, _ny, require_ham) in enumerate(DATASET_SPECS):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            _plot_panel(
                ax=ax,
                x_arr=x_arr,
                ds_data=data[dataset],
                metric=metric,
                title=top_title if row_idx == 0 else bot_title,
                x_labels=x_labels,
                ylim=ylim,
                yticks=yticks,
                ytick_labels=ytick_labels,
                show_x=(row_idx == 1),
                show_y=(col_idx == 0),
                y_label=y_label,
                show_x_axis_label=(row_idx == 1 and col_idx == 1),
                require_ham=require_ham,
            )

    legend_handles = [
        Line2D(
            [0], [0], color=color, marker=marker, markersize=msize, markerfacecolor=color,
            markeredgecolor="white", markeredgewidth=0.6, linewidth=lwidth, linestyle="-",
            alpha=alpha, label=label,
        )
        for _mode, label, color, marker, lwidth, msize, _zorder, alpha in MODE_SPECS
    ]
    legend_handles.append(
        Line2D(
            [0], [0], linestyle="None", marker="o", markersize=5.4, markerfacecolor="white",
            markeredgecolor="#1A1A1A", markeredgewidth=1.4, label=INITIAL_LABEL,
        )
    )
    legend_handles.append(
        Line2D([0], [0], color=HAM_COLOR, linestyle="--", linewidth=1.1, label=HAM_LABEL)
    )

    fig.text(0.535, 0.975, TITLE_TEXT, ha="center", va="top", fontsize=10.2, fontweight="bold", color="#1A1A1A")
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.926),
        ncol=3,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.3,
        handlelength=2.1,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    fig.text(0.095, 0.015, FOOTNOTE_TEXT, fontsize=7.2, color="#333333", ha="left", va="bottom", linespacing=1.25)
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
    parser = argparse.ArgumentParser(description="Plot Nino3.4 long-lead transfer-step trajectory figure.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Verified bands.csv path.")
    parser.add_argument("--out", type=Path, required=True, help="Brand-new output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if os.path.lexists(str(args.out)):
            raise FileExistsError("Output path already exists")
        write_png(args.out, render_png_bytes(build_figure(load_verified_data(args.input))))
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as exc:
        msg = exc.args[0] if exc.args and getattr(exc, "filename", None) is None else (getattr(exc, "strerror", None) or type(exc).__name__)
        sys.stderr.write("Error - %s\n" % msg)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
