"""Generate the 3-panel Nino3.4 architecture controls figure."""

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

SUMMARY_SHA256 = "edc9ffa40ae30d62faf017307c66424b3e3c651c1f11e76ba3611ef7bd0d193f"
PAIRED_SHA256 = "6aca418db96729f01c6e3ea1de973769fcc7f01c27922bf8c3b91635fa42df7f"
DEFAULT_INPUT = Path("results/nino34/lead_controls")
SUMMARY_FILENAME = "summary.csv"
PAIRED_FILENAME = "paired.csv"
OUT_FILENAME = "architecture_controls.png"

SUMMARY_REQUIRED_COLUMNS = (
    "scope", "method", "variant", "stage", "cells", "n_years",
    "r", "rmse", "mse", "mae", "bias", "sd_ratio",
)
PAIRED_REQUIRED_COLUMNS = (
    "scope", "a", "b", "cells", "n_years", "block_years", "draws",
    "delta_rmse", "rmse_low", "rmse_high", "delta_r", "r_low", "r_high",
)

SUMMARY_EXPECTED_CELLS = 12
SUMMARY_EXPECTED_YEARS = 34
CORR_TOL = 1e-9

PAIRED_SCOPE = "LONG"
PAIRED_BASELINE = "fno_tf_post"
PAIRED_EXPECTED_CELLS = 48
PAIRED_EXPECTED_YEARS = 34
PAIRED_EXPECTED_BLOCK_YEARS = 3
PAIRED_EXPECTED_DRAWS = 10000
CI_TOL = 1e-12

LEAD_SPECS = (
    ("L03", 3),
    ("L07", 7),
    ("L12", 12),
    ("L15", 15),
    ("L18", 18),
    ("L21", 21),
    ("L23", 23),
)
LEAD_MONTHS = (3, 7, 12, 15, 18, 21, 23)
LEAD_XLIM = (1.5, 24.5)

SUMMARY_METHOD_SPECS = (
    ("fno_tf_post", "FNO + Transformer", "fno_tf", "post", "#D55E00", "o", "-"),
    ("drop_tf_post", "FNO + Transformer, 30% dropout", "drop_tf", "post", "#0072B2", "s", "-"),
    ("ham30_post", "CNN, C30H30", "ham30", "post", "#009E73", "^", "-"),
    ("ham", "Ham archived CNN", "ham", "baseline", "#222222", "D", "--"),
)

PAIRED_SPECS = (
    ("drop_tf_post", "FNO + Transformer, 30% dropout", "#0072B2", "s"),
    ("ham30_post", "CNN, C30H30", "#009E73", "^"),
    ("cnn_tf_post", "CNN + Transformer", "#CC79A7", "v"),
    ("early_fno_post", "Six-channel FNO", "#8C564B", "P"),
)

TITLE_TEXT = "Architecture controls for long-lead Ni\u00f1o3.4 forecasts"
PANEL_A_TITLE = "(a) 12-season mean Pearson r"
PANEL_B_TITLE = "(b) 12-season mean RMSE"
PANEL_C_TITLE = "(c) Long-lead RMSE difference vs. FNO + Transformer"
LEAD_XLABEL = "Lead (months)"
CORR_YLABEL = "Pearson r"
RMSE_YLABEL = "RMSE (\u00b0C)"
DELTA_XLABEL = "\u0394RMSE (\u00b0C, experiment minus FNO + Transformer, negative lowers error)"
RIGHT_COL_HEADER = "\u0394RMSE"
FOOTNOTE_TEXT = (
    "(a, b) GODAS 1984\u20132017 (34 start years), three seeds except Ham archive (40 members).\n"
    "(c) Leads 15, 18, 21, 23 \u00d7 12 seasons, pointwise 95% intervals, 3-year blocks."
)
FIG_SIZE, FIG_DPI = (8.4, 6.7), 300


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


def verify_and_read_inputs(input_dir: Path) -> Tuple[str, str]:
    if not input_dir.exists():
        raise FileNotFoundError("Input directory does not exist")
    if not input_dir.is_dir():
        raise NotADirectoryError("Input path is not a directory")
    summary_text = _read_verified_csv(input_dir / SUMMARY_FILENAME, SUMMARY_FILENAME, SUMMARY_SHA256)
    paired_text = _read_verified_csv(input_dir / PAIRED_FILENAME, PAIRED_FILENAME, PAIRED_SHA256)
    return summary_text, paired_text


def parse_summary_csv(text: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    lead_set = frozenset(spec[0] for spec in LEAD_SPECS)
    method_meta = {spec[0]: (spec[2], spec[3]) for spec in SUMMARY_METHOD_SPECS}
    seen: Dict[Tuple[str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, SUMMARY_REQUIRED_COLUMNS, SUMMARY_FILENAME):
        scope = row["scope"].strip()
        if scope not in lead_set:
            continue
        method = row["method"].strip()
        if method not in method_meta:
            continue
        exp_variant, exp_stage = method_meta[method]
        if row["variant"].strip() != exp_variant or row["stage"].strip() != exp_stage:
            raise ValueError("Unexpected variant or stage for %s in %s" % (method, SUMMARY_FILENAME))
        if _parse_strict_uint(row["cells"], "cells") != SUMMARY_EXPECTED_CELLS:
            raise ValueError("Unexpected cells in %s" % SUMMARY_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != SUMMARY_EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % SUMMARY_FILENAME)
        key = (scope, method)
        if key in seen:
            raise ValueError("Duplicate (scope, method) key %s in %s" % (key, SUMMARY_FILENAME))
        r_val = _parse_float(row["r"], "r")
        if r_val < -1.0 - CORR_TOL or r_val > 1.0 + CORR_TOL:
            raise ValueError("Out-of-range correlation value in %s" % SUMMARY_FILENAME)
        rmse_val = _parse_float(row["rmse"], "rmse")
        if rmse_val < 0.0:
            raise ValueError("Negative rmse value in %s" % SUMMARY_FILENAME)
        seen[key] = {"r": r_val, "rmse": rmse_val}

    parsed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for method, _lbl, _var, _stg, _col, _mk, _ls in SUMMARY_METHOD_SPECS:
        if any((scope, method) not in seen for scope, _mo in LEAD_SPECS):
            raise ValueError("Incomplete lead set for %s in %s" % (method, SUMMARY_FILENAME))
        parsed[method] = {scope: seen[(scope, method)] for scope, _mo in LEAD_SPECS}
    return parsed


def parse_paired_csv(text: str) -> Dict[str, Dict[str, float]]:
    paired_methods = frozenset(spec[0] for spec in PAIRED_SPECS)
    seen: Dict[Tuple[str, str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, PAIRED_REQUIRED_COLUMNS, PAIRED_FILENAME):
        scope = row["scope"].strip()
        if scope != PAIRED_SCOPE:
            continue
        b_method = row["b"].strip()
        if b_method != PAIRED_BASELINE:
            continue
        a_method = row["a"].strip()
        if a_method not in paired_methods:
            continue
        if _parse_strict_uint(row["cells"], "cells") != PAIRED_EXPECTED_CELLS:
            raise ValueError("Unexpected cells in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != PAIRED_EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["block_years"], "block_years") != PAIRED_EXPECTED_BLOCK_YEARS:
            raise ValueError("Unexpected block_years in %s" % PAIRED_FILENAME)
        if _parse_strict_uint(row["draws"], "draws") != PAIRED_EXPECTED_DRAWS:
            raise ValueError("Unexpected draws in %s" % PAIRED_FILENAME)
        key = (scope, a_method, b_method)
        if key in seen:
            raise ValueError("Duplicate (scope, a, b) key %s in %s" % (key, PAIRED_FILENAME))
        delta_rmse = _parse_float(row["delta_rmse"], "delta_rmse")
        rmse_low = _parse_float(row["rmse_low"], "rmse_low")
        rmse_high = _parse_float(row["rmse_high"], "rmse_high")
        if rmse_low > delta_rmse + CI_TOL or delta_rmse > rmse_high + CI_TOL:
            raise ValueError("Invalid interval ordering for %s in %s" % (key, PAIRED_FILENAME))
        seen[key] = {
            "delta_rmse": delta_rmse,
            "rmse_low": rmse_low,
            "rmse_high": rmse_high,
        }

    parsed: Dict[str, Dict[str, float]] = {}
    for a_method, _lbl, _col, _mk in PAIRED_SPECS:
        key = (PAIRED_SCOPE, a_method, PAIRED_BASELINE)
        if key not in seen:
            raise ValueError("Missing comparison %s in %s" % (a_method, PAIRED_FILENAME))
        parsed[a_method] = seen[key]
    return parsed


def load_verified_data(input_dir: Path) -> Dict[str, object]:
    summary_text, paired_text = verify_and_read_inputs(input_dir)
    return {
        "summary": parse_summary_csv(summary_text),
        "paired": parse_paired_csv(paired_text),
    }


def _compute_limits_and_ticks(
    values: Sequence[float],
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    locator_cls: object,
    min_pad: float = 0.015,
    pad_frac: float = 0.14,
) -> Tuple[Tuple[float, float], List[float], List[str]]:
    vmin, vmax = min(values), max(values)
    pad = max(min_pad, pad_frac * (vmax - vmin))
    lo = vmin - pad if lower_bound is None else max(lower_bound, vmin - pad)
    hi = vmax + pad if upper_bound is None else min(upper_bound, vmax + pad)
    if hi <= lo:
        if upper_bound is not None and hi >= upper_bound:
            lo = upper_bound - 0.1 if lower_bound is None else max(lower_bound, upper_bound - 0.1)
        else:
            hi = lo + 0.1
    locator = locator_cls(nbins=6, steps=[1, 2, 2.5, 5, 10])
    raw_ticks = [float(t) for t in locator.tick_values(lo, hi) if lo - 1e-9 <= float(t) <= hi + 1e-9]
    ticks = [0.0 if abs(t) < 1e-12 else t for t in raw_ticks]
    if len(ticks) < 2:
        ticks = [0.0 if abs(lo) < 1e-12 else lo, 0.0 if abs(hi) < 1e-12 else hi]
    decimals = 3 if any(abs(t * 100.0 - round(t * 100.0)) > 1e-6 for t in ticks) else 2
    fmt = "%%.%df" % decimals
    labels = [fmt % (0.0 if abs(t) < 1e-12 else t) for t in ticks]
    return (lo, hi), ticks, labels


def _plot_lead_panel(
    ax: object,
    lead_arr: object,
    summary_data: Dict[str, Dict[str, Dict[str, float]]],
    metric: str,
    title: str,
    ylabel: str,
    ylim: Tuple[float, float],
    yticks: List[float],
    ytick_labels: List[str],
) -> None:
    ax.set(facecolor="white", xlim=LEAD_XLIM, ylim=ylim)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.xaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set(color="#333333", linewidth=0.75)
    ax.spines["bottom"].set(color="#333333", linewidth=0.75)
    ax.set_xticks(list(LEAD_MONTHS))
    ax.set_xticklabels([str(m) for m in LEAD_MONTHS])
    ax.set_yticks(list(yticks))
    ax.set_yticklabels(list(ytick_labels))
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.8,
        pad=2.8,
        labelbottom=True,
        labelleft=True,
    )
    ax.set_xlabel(LEAD_XLABEL, fontsize=8.4, color="#1A1A1A", labelpad=4.5)
    ax.set_ylabel(ylabel, fontsize=8.4, color="#1A1A1A", labelpad=4.5)
    ax.set_title(title, loc="left", fontsize=8.4, fontweight="bold", color="#1A1A1A", pad=5.0)

    for method, label, _var, _stg, color, marker, linestyle in SUMMARY_METHOD_SPECS:
        y_vals = [summary_data[method][scope][metric] for scope, _mo in LEAD_SPECS]
        is_baseline = linestyle != "-"
        ax.plot(
            lead_arr,
            y_vals,
            color=color,
            marker=marker,
            markersize=4.8 if not is_baseline else 4.4,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            linewidth=1.75 if not is_baseline else 1.55,
            linestyle=linestyle,
            zorder=4 if not is_baseline else 3,
            label=label,
        )


def _plot_paired_panel(
    ax: object,
    np_mod: object,
    paired_data: Dict[str, Dict[str, float]],
    xlim: Tuple[float, float],
    xticks: List[float],
    xtick_labels: List[str],
) -> None:
    n_rows = len(PAIRED_SPECS)
    y_positions = list(range(n_rows))

    ax.set(facecolor="white", xlim=xlim, ylim=(n_rows - 0.45, -0.55))
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.yaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set(color="#333333", linewidth=0.75)
    ax.spines["bottom"].set(color="#333333", linewidth=0.75)
    ax.set_xticks(list(xticks))
    ax.set_xticklabels(list(xtick_labels))
    ax.set_yticks(y_positions)
    ax.set_yticklabels([spec[1] for spec in PAIRED_SPECS])
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.0,
        width=0.75,
        colors="#222222",
        labelsize=7.8,
        pad=3.2,
        labelbottom=True,
        labelleft=True,
    )
    ax.set_xlabel(DELTA_XLABEL, fontsize=8.0, color="#1A1A1A", labelpad=4.5)
    ax.set_title(PANEL_C_TITLE, loc="left", fontsize=8.4, fontweight="bold", color="#1A1A1A", pad=5.5)

    ax.axvline(
        0.0,
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        zorder=2,
        label="_zero_line",
    )

    val_transform = ax.get_yaxis_transform()
    ax.text(
        1.025,
        1.04,
        RIGHT_COL_HEADER,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color="#1A1A1A",
        clip_on=False,
    )

    for y_pos, (a_method, _label, color, marker) in enumerate(PAIRED_SPECS):
        entry = paired_data[a_method]
        delta_val = float(entry["delta_rmse"])
        low_val = float(entry["rmse_low"])
        high_val = float(entry["rmse_high"])
        left_err = max(0.0, delta_val - low_val)
        right_err = max(0.0, high_val - delta_val)

        plotline, caplines, _barcols = ax.errorbar(
            [delta_val],
            [float(y_pos)],
            xerr=np_mod.asarray([[left_err], [right_err]], dtype=float),
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.7,
            capsize=3.8,
            capthick=1.4,
            markersize=6.0,
            markerfacecolor=color,
            markeredgecolor="white",
            zorder=4,
            label="_ci_%s" % a_method,
        )
        plotline.set_markeredgewidth(0.7)
        plotline.set_zorder(5)
        for cap in caplines:
            cap.set_markeredgewidth(1.4)

        display_val = 0.0 if abs(delta_val) < 1e-12 else delta_val
        ax.text(
            1.025,
            float(y_pos),
            "%+.3f" % display_val,
            transform=val_transform,
            ha="left",
            va="center",
            fontsize=7.8,
            color="#1A1A1A",
            clip_on=False,
        )


def build_figure(data: Dict[str, object]) -> object:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    summary_data = data["summary"]  # type: ignore[assignment]
    paired_data = data["paired"]  # type: ignore[assignment]

    fig = Figure(figsize=FIG_SIZE, dpi=FIG_DPI, facecolor="white")
    FigureCanvasAgg(fig)

    gs_top = GridSpec(1, 2, figure=fig, left=0.095, right=0.965, bottom=0.495, top=0.815, wspace=0.28)
    gs_bot = GridSpec(1, 1, figure=fig, left=0.305, right=0.875, bottom=0.145, top=0.355)

    lead_arr = np.asarray(LEAD_MONTHS, dtype=float)

    r_vals = [
        float(summary_data[method][scope]["r"])
        for method, _lbl, _var, _stg, _col, _mk, _ls in SUMMARY_METHOD_SPECS
        for scope, _mo in LEAD_SPECS
    ]
    rmse_vals = [
        float(summary_data[method][scope]["rmse"])
        for method, _lbl, _var, _stg, _col, _mk, _ls in SUMMARY_METHOD_SPECS
        for scope, _mo in LEAD_SPECS
    ]
    paired_vals = [0.0] + [
        float(paired_data[a_method][field])
        for a_method, _lbl, _col, _mk in PAIRED_SPECS
        for field in ("rmse_low", "delta_rmse", "rmse_high")
    ]

    r_ylim, r_yticks, r_ylabels = _compute_limits_and_ticks(
        r_vals, -1.0, 1.0, MaxNLocator, min_pad=0.04, pad_frac=0.12
    )
    rmse_ylim, rmse_yticks, rmse_ylabels = _compute_limits_and_ticks(
        rmse_vals, 0.0, None, MaxNLocator, min_pad=0.03, pad_frac=0.12
    )
    delta_xlim, delta_xticks, delta_xlabels = _compute_limits_and_ticks(
        paired_vals, None, None, MaxNLocator, min_pad=0.01, pad_frac=0.14
    )

    ax_a = fig.add_subplot(gs_top[0, 0])
    _plot_lead_panel(
        ax=ax_a,
        lead_arr=lead_arr,
        summary_data=summary_data,
        metric="r",
        title=PANEL_A_TITLE,
        ylabel=CORR_YLABEL,
        ylim=r_ylim,
        yticks=r_yticks,
        ytick_labels=r_ylabels,
    )

    ax_b = fig.add_subplot(gs_top[0, 1])
    _plot_lead_panel(
        ax=ax_b,
        lead_arr=lead_arr,
        summary_data=summary_data,
        metric="rmse",
        title=PANEL_B_TITLE,
        ylabel=RMSE_YLABEL,
        ylim=rmse_ylim,
        yticks=rmse_yticks,
        ytick_labels=rmse_ylabels,
    )

    ax_c = fig.add_subplot(gs_bot[0, 0])
    _plot_paired_panel(
        ax=ax_c,
        np_mod=np,
        paired_data=paired_data,
        xlim=delta_xlim,
        xticks=delta_xticks,
        xtick_labels=delta_xlabels,
    )

    legend_handles = [
        Line2D(
            [0], [0],
            color=color,
            marker=marker,
            markersize=5.2 if linestyle == "-" else 4.8,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            linewidth=1.75 if linestyle == "-" else 1.55,
            linestyle=linestyle,
            label=label,
        )
        for _method, label, _var, _stg, color, marker, linestyle in SUMMARY_METHOD_SPECS
    ]

    fig.text(0.530, 0.978, TITLE_TEXT, ha="center", va="top", fontsize=10.5, fontweight="bold", color="#1A1A1A")
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.530, 0.935),
        ncol=2,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.8,
        handlelength=2.4,
        handletextpad=0.55,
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
    parser = argparse.ArgumentParser(description="Plot Nino3.4 architecture controls figure.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Verified lead_controls directory.")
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
