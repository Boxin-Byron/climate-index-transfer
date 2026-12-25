"""Generate the 2x2 CMIP5 pretraining time/member holdout figure."""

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

CURVES_SHA256 = "d7be2eb3b4cdf58d7905b2a858871ca60a5993aa6a45b996584d9f142dcdca5a"
DELTAS_SHA256 = "2b99e0a1bc40ddb0c7ac3d515231501d40ea92996200e4dc2bace458aa125466"
DEFAULT_INPUT = Path("results/nino34/member_holdout")
CURVES_FILENAME = "curves.csv"
DELTAS_FILENAME = "deltas.csv"
OUT_FILENAME = "pretraining_holdout.png"

CURVES_REQUIRED_COLUMNS = (
    "variant", "lead_group", "eval_group", "epoch",
    "n_cells", "n_members", "n_years", "rmse", "r",
)
DELTAS_REQUIRED_COLUMNS = (
    "variant", "lead_group", "eval_group",
    "n_cells", "n_members", "n_years", "rmse_ep8", "rmse_ep24", "delta_rmse",
)

CURVES_LEAD_GROUP = "LONG"
CURVES_EXPECTED_CELLS = 8
DELTAS_EVAL_GROUP = "time_val"
DELTAS_EXPECTED_CELLS = 4
DELTAS_EXPECTED_MEMBERS = 18
DELTAS_EXPECTED_YEARS = 27
DELTA_TOL = 1e-9

EPOCHS = (4, 8, 12, 16, 20, 24)
SNAPSHOT_EPOCHS = (8, 24)
EPOCH_XLIM = (2.6, 25.4)

LEAD_SPECS = (
    ("L03", 3),
    ("L07", 7),
    ("L15", 15),
    ("L22", 22),
)
LEAD_MONTHS = (3, 7, 15, 22)
LEAD_XLIM = (1.5, 23.5)

MODEL_SPECS = (
    ("fno_tf", "FNO + Transformer", "#D55E00", "o"),
    ("drop_tf", "FNO + Transformer, 30% dropout", "#0072B2", "s"),
    ("ham30", "CNN (C30H30)", "#009E73", "^"),
)
CURVE_PANEL_SPECS = (
    ("train_mon", 0, 0, "(a) Training subset\n18 training members, first 20 years", 18, 20),
    ("time_val", 0, 1, "(b) Held-out years\n18 training members, final 27 years", 18, 27),
    ("member_val", 1, 0, "(c) Held-out members\n3 unseen members, first 111 years", 3, 111),
)
DELTA_PANEL_TITLE = "(d) Change in held-out RMSE\nEpoch 24 minus epoch 8"

TITLE_TEXT = "CMIP5 pretraining | Generalization across time and members"
SNAPSHOT_LABEL = "Snapshots (epochs 8 & 24)"
RMSE_YLABEL = "RMSE (\u00b0C)"
DELTA_YLABEL = "\u0394RMSE (\u00b0C)"
EPOCH_XLABEL = "CMIP5 epoch"
LEAD_XLABEL = "Lead time (months)"
FOOTNOTE_TEXT = (
    "(a\u2013c) Leads 15 and 22 months, averaged over MAM, JJA, SON and DJF after ensembling three seeds.\n"
    "Panels b and c share an expanded RMSE scale. Dotted lines mark epochs 8 and 24.\n"
    "(d) Positive values indicate a higher error at epoch 24 on the 27 held-out years."
)
FIG_SIZE, FIG_DPI = (8.2, 6.2), 300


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
    curves_text = _read_verified_csv(input_dir / CURVES_FILENAME, CURVES_FILENAME, CURVES_SHA256)
    deltas_text = _read_verified_csv(input_dir / DELTAS_FILENAME, DELTAS_FILENAME, DELTAS_SHA256)
    return curves_text, deltas_text


def parse_curves_csv(text: str) -> Dict[str, Dict[str, Dict[int, Dict[str, float]]]]:
    eval_meta = {spec[0]: (spec[4], spec[5]) for spec in CURVE_PANEL_SPECS}
    variants = frozenset(spec[0] for spec in MODEL_SPECS)
    epoch_set = frozenset(EPOCHS)
    seen: Dict[Tuple[str, str, int], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, CURVES_REQUIRED_COLUMNS, CURVES_FILENAME):
        if row["lead_group"].strip() != CURVES_LEAD_GROUP:
            continue
        eval_group = row["eval_group"].strip()
        if eval_group not in eval_meta:
            continue
        variant = row["variant"].strip()
        if variant not in variants:
            continue
        epoch = _parse_strict_uint(row["epoch"], "epoch")
        if epoch not in epoch_set:
            continue
        if _parse_strict_uint(row["n_cells"], "n_cells") != CURVES_EXPECTED_CELLS:
            raise ValueError("Unexpected n_cells in %s" % CURVES_FILENAME)
        exp_members, exp_years = eval_meta[eval_group]
        if _parse_strict_uint(row["n_members"], "n_members") != exp_members:
            raise ValueError("Unexpected n_members for %s in %s" % (eval_group, CURVES_FILENAME))
        if _parse_strict_uint(row["n_years"], "n_years") != exp_years:
            raise ValueError("Unexpected n_years for %s in %s" % (eval_group, CURVES_FILENAME))
        key = (variant, eval_group, epoch)
        if key in seen:
            raise ValueError("Duplicate (variant, eval_group, epoch) key %s in %s" % (key, CURVES_FILENAME))
        rmse_val = _parse_float(row["rmse"], "rmse")
        if rmse_val < 0.0:
            raise ValueError("Negative rmse value in %s" % CURVES_FILENAME)
        r_val = _parse_float(row["r"], "r")
        if r_val < -1.0 - 1e-9 or r_val > 1.0 + 1e-9:
            raise ValueError("Out-of-range correlation value in %s" % CURVES_FILENAME)
        seen[key] = {"rmse": rmse_val, "r": r_val}

    parsed: Dict[str, Dict[str, Dict[int, Dict[str, float]]]] = {}
    for eval_group, _r, _c, _title, _nm, _ny in CURVE_PANEL_SPECS:
        parsed[eval_group] = {}
        for variant, _label, _color, _marker in MODEL_SPECS:
            if any((variant, eval_group, ep) not in seen for ep in EPOCHS):
                raise ValueError(
                    "Incomplete epoch set for (%s, %s) in %s" % (variant, eval_group, CURVES_FILENAME)
                )
            parsed[eval_group][variant] = {ep: seen[(variant, eval_group, ep)] for ep in EPOCHS}
    return parsed


def parse_deltas_csv(text: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    variants = frozenset(spec[0] for spec in MODEL_SPECS)
    lead_groups = frozenset(spec[0] for spec in LEAD_SPECS)
    seen: Dict[Tuple[str, str], Dict[str, float]] = {}

    for row in _iter_csv_rows(text, DELTAS_REQUIRED_COLUMNS, DELTAS_FILENAME):
        if row["eval_group"].strip() != DELTAS_EVAL_GROUP:
            continue
        lead_group = row["lead_group"].strip()
        if lead_group not in lead_groups:
            continue
        variant = row["variant"].strip()
        if variant not in variants:
            continue
        if _parse_strict_uint(row["n_cells"], "n_cells") != DELTAS_EXPECTED_CELLS:
            raise ValueError("Unexpected n_cells in %s" % DELTAS_FILENAME)
        if _parse_strict_uint(row["n_members"], "n_members") != DELTAS_EXPECTED_MEMBERS:
            raise ValueError("Unexpected n_members in %s" % DELTAS_FILENAME)
        if _parse_strict_uint(row["n_years"], "n_years") != DELTAS_EXPECTED_YEARS:
            raise ValueError("Unexpected n_years in %s" % DELTAS_FILENAME)
        key = (variant, lead_group)
        if key in seen:
            raise ValueError("Duplicate (variant, lead_group) key %s in %s" % (key, DELTAS_FILENAME))
        rmse_ep8 = _parse_float(row["rmse_ep8"], "rmse_ep8")
        if rmse_ep8 < 0.0:
            raise ValueError("Negative rmse_ep8 value in %s" % DELTAS_FILENAME)
        rmse_ep24 = _parse_float(row["rmse_ep24"], "rmse_ep24")
        if rmse_ep24 < 0.0:
            raise ValueError("Negative rmse_ep24 value in %s" % DELTAS_FILENAME)
        delta_rmse = _parse_float(row["delta_rmse"], "delta_rmse")
        if abs((rmse_ep24 - rmse_ep8) - delta_rmse) > DELTA_TOL:
            raise ValueError("Inconsistent delta_rmse for %s in %s" % (key, DELTAS_FILENAME))
        seen[key] = {
            "rmse_ep8": rmse_ep8,
            "rmse_ep24": rmse_ep24,
            "delta_rmse": delta_rmse,
        }

    parsed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for variant, _label, _color, _marker in MODEL_SPECS:
        if any((variant, lg) not in seen for lg, _mo in LEAD_SPECS):
            raise ValueError("Incomplete lead set for %s in %s" % (variant, DELTAS_FILENAME))
        parsed[variant] = {lg: seen[(variant, lg)] for lg, _mo in LEAD_SPECS}
    return parsed


def load_verified_data(input_dir: Path) -> Dict[str, object]:
    curves_text, deltas_text = verify_and_read_inputs(input_dir)
    return {
        "curves": parse_curves_csv(curves_text),
        "deltas": parse_deltas_csv(deltas_text),
    }


def _compute_limits_and_ticks(
    values: Sequence[float],
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    locator_cls: object,
    min_pad: float = 0.015,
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
    locator = locator_cls(nbins=6, steps=[1, 1.5, 2, 2.5, 5, 10])
    raw_ticks = [float(t) for t in locator.tick_values(lo, hi) if lo - 1e-9 <= float(t) <= hi + 1e-9]
    ticks = [0.0 if abs(t) < 1e-12 else t for t in raw_ticks]
    if len(ticks) < 2:
        ticks = [0.0 if abs(lo) < 1e-12 else lo, 0.0 if abs(hi) < 1e-12 else hi]
    decimals = 3 if any(abs(t * 100.0 - round(t * 100.0)) > 1e-6 for t in ticks) else 2
    fmt = "%%.%df" % decimals
    labels = [fmt % (0.0 if abs(t) < 1e-12 else t) for t in ticks]
    return (lo, hi), ticks, labels


def _style_axes(
    ax: object,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    xticks: Sequence[int],
    yticks: Sequence[float],
    ytick_labels: Sequence[str],
    xlabel: str,
    ylabel: str,
    title: str,
) -> None:
    ax.set(facecolor="white", xlim=xlim, ylim=ylim)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E6E6E6", linestyle="-", linewidth=0.6, zorder=1)
    ax.xaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set(color="#333333", linewidth=0.75)
    ax.spines["bottom"].set(color="#333333", linewidth=0.75)
    ax.set_xticks(list(xticks))
    ax.set_xticklabels([str(x) for x in xticks])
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
    ax.set_xlabel(xlabel, fontsize=8.4, color="#1A1A1A", labelpad=4.5)
    ax.set_ylabel(ylabel, fontsize=8.4, color="#1A1A1A", labelpad=4.5)
    ax.set_title(title, loc="left", fontsize=7.8, fontweight="bold", color="#1A1A1A", pad=4.5)


def _plot_curve_panel(
    ax: object,
    epoch_arr: object,
    snap_arr: object,
    panel_data: Dict[str, Dict[int, Dict[str, float]]],
    title: str,
    ylim: Tuple[float, float],
    yticks: List[float],
    ytick_labels: List[str],
) -> None:
    _style_axes(
        ax=ax,
        xlim=EPOCH_XLIM,
        ylim=ylim,
        xticks=EPOCHS,
        yticks=yticks,
        ytick_labels=ytick_labels,
        xlabel=EPOCH_XLABEL,
        ylabel=RMSE_YLABEL,
        title=title,
    )
    for ep in SNAPSHOT_EPOCHS:
        ax.axvline(
            ep,
            color="#8C8C8C",
            linestyle=":",
            linewidth=0.95,
            zorder=2,
            label="_snapshot_guide_%d" % ep,
        )
    for variant, label, color, marker in MODEL_SPECS:
        y_vals = [panel_data[variant][ep]["rmse"] for ep in EPOCHS]
        ax.plot(
            epoch_arr,
            y_vals,
            color=color,
            marker=marker,
            markersize=4.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.7,
            linestyle="-",
            zorder=4,
            label=label,
        )
        snap_vals = [panel_data[variant][ep]["rmse"] for ep in SNAPSHOT_EPOCHS]
        ax.plot(
            snap_arr,
            snap_vals,
            color=color,
            linestyle="None",
            marker=marker,
            markersize=6.4,
            markerfacecolor=color,
            markeredgecolor="#1A1A1A",
            markeredgewidth=1.2,
            zorder=6,
            label="_snapshot_%s" % variant,
        )


def _plot_delta_panel(
    ax: object,
    lead_arr: object,
    deltas_data: Dict[str, Dict[str, Dict[str, float]]],
    ylim: Tuple[float, float],
    yticks: List[float],
    ytick_labels: List[str],
) -> None:
    _style_axes(
        ax=ax,
        xlim=LEAD_XLIM,
        ylim=ylim,
        xticks=LEAD_MONTHS,
        yticks=yticks,
        ytick_labels=ytick_labels,
        xlabel=LEAD_XLABEL,
        ylabel=DELTA_YLABEL,
        title=DELTA_PANEL_TITLE,
    )
    ax.axhline(
        0.0,
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        zorder=2,
        label="_zero_line",
    )
    for variant, label, color, marker in MODEL_SPECS:
        y_vals = [deltas_data[variant][lg]["delta_rmse"] for lg, _mo in LEAD_SPECS]
        ax.plot(
            lead_arr,
            y_vals,
            color=color,
            marker=marker,
            markersize=5.6,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=1.8,
            linestyle="-",
            zorder=4,
            label=label,
        )


def build_figure(data: Dict[str, object]) -> object:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    curves = data["curves"]  # type: ignore[assignment]
    deltas = data["deltas"]  # type: ignore[assignment]

    fig = Figure(figsize=FIG_SIZE, dpi=FIG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    gs = GridSpec(2, 2, figure=fig, left=0.100, right=0.975, bottom=0.160, top=0.790, wspace=0.32, hspace=0.72)

    epoch_arr = np.asarray(EPOCHS, dtype=float)
    snap_arr = np.asarray(SNAPSHOT_EPOCHS, dtype=float)
    lead_arr = np.asarray(LEAD_MONTHS, dtype=float)

    train_vals = [
        float(curves["train_mon"][variant][ep]["rmse"])
        for variant, _lbl, _col, _mk in MODEL_SPECS
        for ep in EPOCHS
    ]
    shared_vals = [
        float(curves[eval_group][variant][ep]["rmse"])
        for eval_group in ("time_val", "member_val")
        for variant, _lbl, _col, _mk in MODEL_SPECS
        for ep in EPOCHS
    ]
    delta_vals = [0.0] + [
        float(deltas[variant][lg]["delta_rmse"])
        for variant, _lbl, _col, _mk in MODEL_SPECS
        for lg, _mo in LEAD_SPECS
    ]

    train_ylim, train_yticks, train_ylabels = _compute_limits_and_ticks(train_vals, 0.0, None, MaxNLocator)
    shared_ylim, shared_yticks, shared_ylabels = _compute_limits_and_ticks(shared_vals, 0.0, None, MaxNLocator)
    delta_ylim, delta_yticks, delta_ylabels = _compute_limits_and_ticks(delta_vals, None, None, MaxNLocator)

    panel_limits = {
        "train_mon": (train_ylim, train_yticks, train_ylabels),
        "time_val": (shared_ylim, shared_yticks, shared_ylabels),
        "member_val": (shared_ylim, shared_yticks, shared_ylabels),
    }

    for eval_group, row_idx, col_idx, title, _nm, _ny in CURVE_PANEL_SPECS:
        ax = fig.add_subplot(gs[row_idx, col_idx])
        ylim, yticks, ytick_labels = panel_limits[eval_group]
        _plot_curve_panel(
            ax=ax,
            epoch_arr=epoch_arr,
            snap_arr=snap_arr,
            panel_data=curves[eval_group],
            title=title,
            ylim=ylim,
            yticks=yticks,
            ytick_labels=ytick_labels,
        )

    ax_d = fig.add_subplot(gs[1, 1])
    _plot_delta_panel(
        ax=ax_d,
        lead_arr=lead_arr,
        deltas_data=deltas,
        ylim=delta_ylim,
        yticks=delta_yticks,
        ytick_labels=delta_ylabels,
    )

    legend_handles = [
        Line2D(
            [0], [0], color=color, marker=marker, markersize=5.4, markerfacecolor=color,
            markeredgecolor="white", markeredgewidth=0.6, linewidth=1.7, linestyle="-", label=label,
        )
        for _variant, label, color, marker in MODEL_SPECS
    ]
    legend_handles.append(
        Line2D(
            [0], [0], color="#8C8C8C", linestyle=":", linewidth=0.95, marker="o", markersize=6.2,
            markerfacecolor="white", markeredgecolor="#1A1A1A", markeredgewidth=1.2, label=SNAPSHOT_LABEL,
        )
    )

    fig.text(0.5375, 0.975, TITLE_TEXT, ha="center", va="top", fontsize=10.2, fontweight="bold", color="#1A1A1A")
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5375, 0.932),
        ncol=2,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.6,
        handlelength=2.2,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    fig.text(0.100, 0.012, FOOTNOTE_TEXT, fontsize=7.0, color="#333333", ha="left", va="bottom", linespacing=1.20)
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
    parser = argparse.ArgumentParser(description="Plot CMIP5 pretraining time and member holdout figure.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Verified member_holdout directory.")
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
