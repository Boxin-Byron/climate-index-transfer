"""Plot the post hoc calendar diagnostic from released aggregates only."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scripts.plot_geo_skill import INK, SUB, GRID, MODELS, COLORS, prepare, read_table, SEASONS
from scripts.plot_rank import LEADS, values, header

PERIODS = ("1875-1924", "1930-1944", "1950-1972")
PAIR = [(m, w) for m in MODELS for w in ("4", "8")]


def cube(rows):
    return np.array(
        [
            [
                [values(rows[period, m, w, "2-23", str(month)], "delta_rmse")[0] for month in range(1, 13)]
                for m, w in PAIR
            ]
            for period in PERIODS
        ]
    )


def figure(rows, cells):
    scores = cube(rows)
    bound = float(abs(scores).max()) or 1
    fig = plt.figure(figsize=(13.5, 8.4))
    header(
        fig,
        "How the effect of widening varies with the last input month",
        "Exploratory analysis    /    Target start years in SODA    /    Each month averages 22 leads, from 2 to 23 months",
    )
    cmap = LinearSegmentedColormap.from_list("error", ["#006C68", "#FAF9F5", "#B95113"])
    for i, period in enumerate(PERIODS):
        ax = fig.add_axes([0.077 + i * 0.309, 0.606, 0.279, 0.184])
        im = ax.imshow(
            scores[i], aspect="auto", interpolation="nearest", cmap=cmap, vmin=-bound, vmax=bound
        )
        ax.set_title(period.replace("-", "–"), loc="left", size=12, color=INK, weight="bold", pad=9)
        ax.set_xticks(range(12))
        ax.set_xticklabels("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), size=8.5)
        ax.set_yticks(range(6))
        ax.set_yticklabels([m + w if i == 0 else "" for m, w in PAIR])
        ax.tick_params(length=0, labelcolor=SUB, pad=5)
        for edge in ax.spines.values():
            edge.set_color(GRID)
        for y in (1.5, 3.5):
            ax.axhline(y, color="white", lw=1.7)
        ax.add_patch(plt.Rectangle((2.5, -0.5), 1, 6, fill=False, ec=INK, lw=1.15))
    cax = fig.add_axes([0.324, 0.512, 0.40, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, color=GRID, labelcolor=SUB)
    fig.text(0.077, 0.512, "Lower RMSE than rank cap 2", color="#006C68", weight="bold", size=10)
    fig.text(
        0.974, 0.512, "Higher RMSE than rank cap 2", color="#9C4612", weight="bold", ha="right", size=10
    )
    fig.text(0.524, 0.452, "ΔRMSE (°C)", ha="center", color=INK, size=10)
    fig.text(0.077, 0.391, "Bias for February–April inputs", size=13, weight="bold", color=INK)
    fig.text(
        0.077,
        0.36,
        "1950–1972    /    Rank cap 4 and two reference forecasts    /    Positive values mean a warm bias",
        color=SUB,
        size=9.8,
    )
    ax = fig.add_axes([0.077, 0.122, 0.73, 0.202])
    prepare(ax)
    ax.axhline(0, ls="-", lw=1, color=INK)
    # For an April input end month, the target season starts lead - 1 months later.
    start = (LEADS + 2) % 12
    styles = [(m + "4", m + "4", COLORS[m], "-") for m in MODELS] + [
        ("zero", "Zero anomaly", "#697782", "--"),
        ("persistence", "Persistence", "#765193", ":"),
    ]
    for m, label, color, style in styles:
        y = [values(cells[m, str(s + 1), str(l)], "bias")[0] for s, l in zip(start, LEADS)]
        ax.plot(
            LEADS, y, style, marker="o" if style == "-" else None, lw=1.9, ms=4, color=color, label=label
        )
    ax.set_xlim(1.65, 23.35)
    ax.set_xticks(LEADS)
    ax.set_xticklabels([str(l) + "\n" + SEASONS[s] for s, l in zip(start, LEADS)], fontsize=8.5)
    ax.set_xlabel("Lead (months) and corresponding target season", color=INK, labelpad=8)
    ax.set_ylabel("Mean error (°C)", color=INK)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, labelcolor=INK, fontsize=9.8)
    fig.text(
        0.077,
        0.019,
        "April was identified after inspecting the score maps. The three periods and all 12 input months are shown for context.",
        size=9,
        color=SUB,
    )
    return fig


def run(root, out):
    if root.is_symlink() or out.is_symlink() or (root / "scores").is_symlink():
        raise ValueError("Linked directory")
    rows = read_table(root / "origin.csv", ("period", "model", "width", "band", "month"))
    cells = read_table(root / "scores" / "cells.csv", ("model", "season", "lead"))
    if len(rows) != 864 or len(cells) != 4488:
        raise ValueError("Incomplete development tables")
    out.mkdir(parents=True, exist_ok=True)
    files = [out / ("origin." + ext) for ext in ("png", "svg")]
    if any(p.is_symlink() or p.exists() for p in files):
        raise FileExistsError("Calendar figure exists")
    with matplotlib.rc_context({"svg.hashsalt": "ocean-rank-origin", "font.family": "DejaVu Sans"}):
        fig = figure(rows, cells)
        try:
            for p in files:
                with p.open("xb") as dest:
                    fig.savefig(
                        dest,
                        format=p.suffix[1:],
                        dpi=160,
                        metadata={"Date": None} if p.suffix == ".svg" else {"Software": "Matplotlib"},
                    )
                if not 0 < p.stat().st_size < 2 * 1024 * 1024:
                    raise ValueError("Invalid output size")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.out)
