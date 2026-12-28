"""Render the development audit from aggregate rows only."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator

INK = "#14354C"
SUB = "#50667A"
GRID = "#D7E1E8"
TEAL = "#00796F"
RUST = "#AF4B22"
PURPLE = "#68569C"
MODEL_COLORS = {"A": "#146499", "B": "#B7520B", "C": TEAL}
PATHS = {
    "patch_raw": "Direct raw path",
    "fusion_raw": "Raw in fusion",
    "fusion_local": "Local CNN",
    "fusion_special": "Second branch",
}
SCHEDULES = (
    ((1, 0), "1 + 0   selected", INK, "-"),
    ((4, 0), "4 + 0", PURPLE, "--"),
    ((4, 24), "4 + 24", RUST, "-"),
)
LEADS = list(range(2, 24))


def lookup(root, file, *keys):
    path = root / file
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular aggregate table")
    with path.open(encoding="utf-8-sig", newline="") as fd:
        rows = list(csv.DictReader(fd))
    d = {tuple(r[k] for k in keys): r for r in rows}
    if len(d) != len(rows) or not rows:
        raise ValueError("Missing or duplicate rows")
    return d


def prepare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(color=GRID, labelcolor=SUB)
    ax.yaxis.grid(True, color=GRID, lw=0.65)
    ax.set_axisbelow(True)


def lead_axis(ax):
    prepare(ax)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 23])
    ax.set_xlim(1.4, 23.6)
    ax.set_xlabel("Lead (months)", color=SUB)
    for x in (6.5, 12.5):
        ax.axvline(x, c=SUB, alpha=0.45, lw=0.8, linestyle=":")


def lead_values(cells, p, t, k):
    a = np.array(
        [[float(cells["C", str(p), str(t), str(l), str(s)][k]) for s in range(1, 13)] for l in LEADS]
    )
    if not np.isfinite(a).all():
        raise ValueError("Undefined cell in diagnostic curve")
    return a.mean(axis=1)


def stopping(cells):
    fig = plt.figure(figsize=(11.4, 7.6))
    gs = fig.add_gridspec(2, 2, left=0.082, right=0.97, bottom=0.115, top=0.80, wspace=0.21, hspace=0.57)
    fig.text(0.036, 0.948, "Why the stopping point matters for Niño3.4", size=18, weight="bold", color=INK)
    fig.text(
        0.036,
        0.905,
        "Model C   /   SODA target start years 1950–1972   /   Five initializations averaged before scoring each season",
        size=10.5,
        color=SUB,
    )
    legend = []
    for i, (key, title, ylabel) in enumerate(
        (("r", "a    Correlation", "Pearson r"), ("rmse", "b    Forecast error", "RMSE (°C)"))
    ):
        ax = fig.add_subplot(gs[0, i])
        lead_axis(ax)
        for (p, t), label, col, style in SCHEDULES:
            (line,) = ax.plot(
                LEADS,
                lead_values(cells, p, t, key),
                color=col,
                linestyle=style,
                lw=1.8,
                marker="o" if not t else "s",
                ms=3.2,
                label=label,
            )
            if i == 0:
                legend.append(line)
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=8)
        ax.set_ylabel(ylabel, color=SUB)
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.026, 0.861),
        ncol=3,
        frameon=False,
        handlelength=2.3,
        columnspacing=1.7,
    )
    fig.text(0.614, 0.853, "CMIP5 epochs + SODA transfer epochs", color=SUB, size=10)
    ax = fig.add_subplot(gs[1, :])
    lead_axis(ax)
    ax.set_title("c    Change in RMSE from 1 + 0 to 4 + 24", loc="left", weight="bold", color=INK, pad=22)
    terms = (
        ("bias2_cost", "Bias term", RUST),
        ("amplitude_cost", "Scale mismatch", "#E2AE4D"),
        ("unexplained_cost", "Unexplained variance", "#4B9CAE"),
    )
    top = np.zeros(22)
    bottom = top.copy()
    for field, caption, col in terms:
        diff = lead_values(cells, 4, 24, field)
        ax.bar(LEADS, diff, bottom=np.where(diff >= 0, top, bottom), width=0.68, color=col, label=caption)
        top += np.maximum(0, diff)
        bottom += np.minimum(0, diff)
    net = lead_values(cells, 4, 24, "rmse") - lead_values(cells, 1, 0, "rmse")
    if np.max(abs(top + bottom - net)) > 1e-8:
        raise ValueError("Contributions do not reproduce the observed RMSE difference")
    ax.plot(LEADS, net, color=INK, marker="o", markersize=4, lw=1.4, label="Net change")
    ax.axhline(0, c=INK, lw=0.9)
    ax.set_ylabel("ΔRMSE (°C)", color=SUB)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.035),
        ncol=4,
        frameon=False,
        columnspacing=1,
        fontsize=8.8,
        borderaxespad=0,
        handlelength=1.5,
    )
    fig.text(
        0.035,
        0.019,
        "Negative values indicate lower error. Components are calculated for each season and lead before averaging over seasons.",
        color=SUB,
        size=9.7,
    )
    return fig


def branch_values(bands, p, k):
    values = np.array([[float(bands[m, str(p), "2-23", path][k]) for m in MODEL_COLORS] for path in PATHS])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete branch table")
    return values


def paths(bands):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.45))
    fig.subplots_adjust(left=0.183, bottom=0.188, top=0.72, right=0.965, wspace=0.105)
    fig.text(0.031, 0.923, "Which path changes the forecast?", color=INK, weight="bold", size=18)
    fig.text(
        0.031,
        0.856,
        "SODA target start years 1950–1972   /   One feature path cyclically shifted by 11 years   /   No SODA updates",
        color=SUB,
        size=10.5,
    )
    symbols = ("o", "^", "s")
    legend = [
        Line2D([0], [0], color=c, marker=m, linestyle="none", ms=6, label=label)
        for c, m, label in zip(
            MODEL_COLORS.values(),
            symbols,
            ("A   Fourier", "B   Regional exchange", "C   Local convolution"),
        )
    ]
    fig.legend(
        handles=legend,
        ncol=3,
        loc="center left",
        bbox_to_anchor=(0.021, 0.788),
        frameon=False,
        fontsize=9.8,
    )
    arrays = [branch_values(bands, p, "forecast_change_rms") for p in (1, 4)]
    lo, hi = float(np.min(arrays)), float(np.max(arrays))
    if lo < 0:
        raise ValueError("Negative RMS change")
    scale = "log" if lo > 0 else "linear"
    left, right = (lo / 1.8, hi * 3.5) if lo > 0 else (-0.04 * hi, max(1e-6, hi * 1.3))
    ticks = [float(q * 10.0**i) for i in range(-8, 3) for q in (1, 3) if left < q * 10.0**i < right]
    for j, (p, a) in enumerate(zip((1, 4), arrays)):
        ax = axes[j]
        prepare(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, lw=0.75)
        ax.set_xscale(scale)
        ax.set_xlim(left, right)
        if scale == "log":
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}"))
        ax.set_ylim(3.6, -0.65)
        ax.set_yticks(range(4))
        ax.set_yticklabels(list(PATHS.values()) if not j else [""] * 4)
        for y in (0.5, 1.5, 2.5):
            ax.axhline(y, color=GRID, lw=0.75)
        for k, (m, col) in enumerate(MODEL_COLORS.items()):
            positions = np.arange(4) + 0.24 * (k - 1)
            ax.scatter(a[:, k], positions, s=29, marker=symbols[k], c=col, zorder=3)
            for x, y in zip(a[:, k], positions):
                ax.annotate(
                    f"{x:.4f}", (x, y), xytext=(6, -3), textcoords="offset points", color=col, fontsize=8.2
                )
        ax.set_title(
            "a    After 1 CMIP5 epoch" if p == 1 else "b    After 4 CMIP5 epochs",
            color=INK,
            loc="left",
            fontsize=11.8,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel(f"RMS change in forecast (°C, {scale} scale)", color=SUB, labelpad=6)
    fig.text(
        0.031,
        0.044,
        "Each dot averages 264 cell-wise RMS changes. The second branch depends on the architecture. Larger movement does not imply better skill.",
        color=SUB,
        size=9,
    )
    return fig


def run(root, out):
    root, out = Path(root), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    cells = lookup(root, "error_audit/cells.csv", "model", "pre_epoch", "ft_epoch", "lead", "season")
    band_rows = lookup(root, "branch_audit/bands.csv", "model", "pre_epoch", "band", "path")
    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.7,
            "axes.titlesize": 11.8,
            "svg.hashsalt": "nino34-development-audit",
            "svg.fonttype": "path",
        }
    ):
        figs = {"stopping": stopping(cells), "paths": paths(band_rows)}
        out.mkdir(parents=True)
        for stem, fig in figs.items():
            for extension in ("png", "svg"):
                file = out / (stem + "." + extension)
                fig.savefig(
                    file,
                    dpi=178,
                    metadata={"Date": None} if extension == "svg" else {"Software": "Matplotlib"},
                )
                if file.stat().st_size >= 2 * 1024 * 1024:
                    raise ValueError("Oversized figure")
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.out)


if __name__ == "__main__":
    main()
