"""Plot geographic forecast skill from public aggregate SCORE CSV tables."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

MODELS = ("A", "B", "C")
COLORS = {"A": "#146499", "B": "#B7520B", "C": "#00796F"}
SEASONS = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
INK, SUB, GRID = "#14354C", "#50667A", "#D7E1E8"


def read_table(path, keys):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular SCORE table: " + str(path.name))
    with path.open(encoding="utf-8-sig", newline="") as fd:
        rows = list(csv.DictReader(fd))
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in result:
            raise ValueError("Duplicate SCORE row")
        result[key] = row
    if not result:
        raise ValueError("Empty SCORE table")
    return result


def number(row, key):
    value = float(row[key]) if row[key].strip() else float("nan")
    if np.isinf(value):
        raise ValueError("Infinite score")
    return value


def prepare(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(color=GRID, labelcolor=SUB)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def skill_figure(axes):
    fig, plots = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.77, bottom=0.10, wspace=0.26, hspace=0.40)
    fig.text(0.035, 0.95, "Forecast skill across lead and target season", color=INK, size=18, weight="bold")
    fig.text(
        0.035,
        0.905,
        "SODA target start years 1950–1972  /  Equal-cell means  /  Five initializations averaged before scoring",
        color=SUB,
        size=10,
    )
    handles = [
        Line2D([0], [0], color=COLORS[m], lw=2, label=label)
        for m, label in zip(MODELS, ("A  Spectral", "B  Regional", "C  Local"))
    ]
    handles += [
        Line2D([0], [0], color=INK, lw=1.8, label="This round"),
        Line2D([0], [0], color=INK, lw=1.1, ls="--", label="Previous round"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.028, 0.87),
        ncol=5,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.5,
    )
    for col, (axis, xvals) in enumerate((("lead", range(2, 24)), ("season", range(1, 13)))):
        for row, (metric, title, ylabel) in enumerate(
            (("r", "Correlation", "Pearson r"), ("rmse", "Forecast error", "RMSE (°C)"))
        ):
            ax = plots[row, col]
            prepare(ax)
            for model in MODELS:
                for suffix, style, width in (("_previous", "--", 1.1), ("", "-", 2.0)):
                    y = [number(axes[(model + suffix, axis, str(x))], metric) for x in xvals]
                    ax.plot(
                        list(xvals), y, color=COLORS[model], ls=style, lw=width, alpha=0.8 if suffix else 1
                    )
            ax.set_title(
                ("abcd"[row * 2 + col])
                + "    "
                + title
                + (" by lead" if col == 0 else " by target season"),
                loc="left",
                color=INK,
                weight="bold",
                fontsize=11,
            )
            ax.set_ylabel(ylabel, color=SUB)
            if col == 0:
                ax.set_xticks(list(range(2, 24, 2)) + [23])
                ax.set_xlim(1.5, 23.5)
                ax.set_xlabel("Lead (months)", color=SUB)
            else:
                ax.set_xticks(range(1, 13))
                ax.set_xticklabels(SEASONS, rotation=45, ha="right", fontsize=8)
                ax.set_xlabel("Target season (start month)", color=SUB)
    return fig


def gains_figure(cells, comparisons):
    data = {}
    for m in MODELS:
        old = m + "_previous"
        for metric in ("r", "rmse"):
            data[m, metric] = np.array(
                [
                    [
                        number(cells[(m, str(s), str(l))], metric)
                        - number(cells[(old, str(s), str(l))], metric)
                        for l in range(2, 24)
                    ]
                    for s in range(1, 13)
                ]
            )
    limits = {}
    for metric in ("r", "rmse"):
        values = np.concatenate([data[m, metric].ravel() for m in MODELS])
        finite = values[np.isfinite(values)]
        limits[metric] = max(float(np.max(np.abs(finite))) if finite.size else 0, 1e-12)
    fig, plots = plt.subplots(3, 2, figsize=(13, 10.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.82, bottom=0.17, wspace=0.12, hspace=0.28)
    fig.text(0.035, 0.965, "Changes in forecast skill by cell", color=INK, size=18, weight="bold")
    fig.text(
        0.035,
        0.93,
        "This round minus its corresponding previous model  /  SODA target start years 1950–1972",
        color=SUB,
        size=10,
    )
    fig.text(
        0.035,
        0.898,
        "A black dot marks higher r and lower RMSE. Coverage counts cells with both differences defined.",
        color=SUB,
        size=9.5,
    )
    for i, m in enumerate(MODELS):
        dr, de = data[m, "r"], data[m, "rmse"]
        valid = np.isfinite(dr) & np.isfinite(de)
        wins = valid & (dr > 0) & (de < 0)
        comparison = comparisons[(m, m + "_previous", "2-23")]
        if (
            int(comparison["cell_total"]) != 264
            or int(comparison["cell_wins"]) != int(wins.sum())
            or int(comparison["r_cell_wins"]) != int((np.isfinite(dr) & (dr > 0)).sum())
            or int(comparison["rmse_cell_wins"]) != int((np.isfinite(de) & (de < 0)).sum())
        ):
            raise ValueError("Cell improvement count disagrees with comparison table")
        for j, metric in enumerate(("r", "rmse")):
            ax = plots[i, j]
            # Reversing the second palette makes improvement teal for both metrics.
            base = plt.get_cmap("BrBG" if metric == "r" else "BrBG_r")
            cmap = ListedColormap(base(np.linspace(0.2, 0.8, 256)))
            cmap.set_bad("#D7E1E8")
            image = ax.imshow(
                np.ma.masked_invalid(data[m, metric]),
                aspect="auto",
                origin="upper",
                interpolation="nearest",
                cmap=cmap,
                vmin=-limits[metric],
                vmax=limits[metric],
            )
            yy, xx = np.where(wins)
            ax.scatter(xx, yy, s=5, c="black", linewidths=0)
            ax.set_title(
                (m + "   /   ")
                + ("Δr" if j == 0 else "ΔRMSE (°C)")
                + (
                    "   |   %d / 264 both improve   •   coverage %d / 264" % (wins.sum(), valid.sum())
                    if j == 0
                    else ""
                ),
                loc="left",
                color=INK,
                fontsize=9,
                weight="bold",
                pad=5,
            )
            ax.set_yticks(range(12))
            if j == 0:
                ax.set_yticklabels(SEASONS, fontsize=8)
                ax.set_ylabel("Target season", color=SUB, fontsize=9)
            ax.tick_params(length=0, labelcolor=SUB)
            if i == 2:
                ax.set_xticks(range(22))
                ax.set_xticklabels(range(2, 24), fontsize=7.5)
                ax.set_xlabel("Lead (months)", color=SUB)
            if i == 0:
                cax = fig.add_axes([0.14 + j * 0.45, 0.085, 0.30, 0.012])
                cb = fig.colorbar(image, cax=cax, orientation="horizontal")
                cb.ax.tick_params(labelsize=7, colors=SUB)
                cb.set_label("Δr" if j == 0 else "ΔRMSE (°C)", color=SUB, size=8)
    fig.text(
        0.035,
        0.015,
        "Teal indicates improvement and brown indicates deterioration. Grey cells have an undefined difference.",
        color=SUB,
        size=9,
    )
    return fig


def run(root, out):
    root, out = Path(root), Path(out)
    if out.is_symlink():
        raise ValueError("Output must not be a symlink")
    files = [out / (stem + "." + ext) for stem in ("skill", "gains") for ext in ("png", "svg")]
    if any(p.exists() or p.is_symlink() for p in files):
        raise FileExistsError("A requested figure already exists")
    score = root / "scores"
    cells = read_table(score / "cells.csv", ("model", "season", "lead"))
    axes = read_table(score / "axes.csv", ("model", "axis", "value"))
    read_table(score / "bands.csv", ("model", "band"))
    comparisons = read_table(score / "comparisons.csv", ("model", "reference", "band"))
    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "svg.hashsalt": "geo-skill-2026",
            "svg.fonttype": "path",
            "image.cmap": "BrBG",
        }
    ):
        figs = {"skill": skill_figure(axes), "gains": gains_figure(cells, comparisons)}
        out.mkdir(parents=True, exist_ok=True)
        for stem, fig in figs.items():
            for ext in ("png", "svg"):
                path = out / (stem + "." + ext)
                with path.open("xb") as fd:
                    fig.savefig(
                        fd,
                        format=ext,
                        dpi=160,
                        metadata={"Date": None} if ext == "svg" else {"Software": "Matplotlib"},
                    )
                if path.stat().st_size >= 2 * 1024 * 1024:
                    raise ValueError("Oversized figure")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.root, args.out)


if __name__ == "__main__":
    main()
