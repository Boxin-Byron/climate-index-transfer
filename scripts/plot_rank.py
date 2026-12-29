"""Figures for the matched-rank experiment. Only the public aggregate CSVs are read."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from scripts.plot_geo_skill import GRID, INK, SUB, MODELS, SEASONS, prepare, read_table

WIDTHS = ("2", "4", "8")
COLORS = {"2": "#647887", "4": "#007B76", "8": "#BA5415"}
NAMES = ("A    Spectral", "B    Regional", "C    Local")
BANDS = ("2-6", "7-12", "13-23")
LEADS = np.arange(2, 24)


def values(row, *keys):
    nums = [float(row[k]) for k in keys]
    if not np.isfinite(nums).all():
        raise ValueError("Missing finite score")
    return nums


def header(fig, title, description, legend=False):
    fig.text(0.04, 0.94, title, size=17, weight="bold", color=INK)
    fig.text(0.04, 0.89, description, size=10.5, color=SUB)
    if legend:
        handles = [
            Line2D([], [], marker="o", lw=1.8, color=COLORS[w], ms=5, label=label)
            for w, label in zip(
                WIDTHS,
                ("Rank cap 2   ·   baseline", "Rank cap 4   ·   primary", "Rank cap 8   ·   upper bound"),
            )
        ]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.03, 0.865),
            frameon=False,
            ncol=3,
            fontsize=10,
            labelcolor=INK,
        )


def leads(rows):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.08, right=0.975, top=0.75, bottom=0.105, hspace=0.18, wspace=0.14)
    header(
        fig,
        "Forecast skill across the 22 lead times",
        "SODA 1950–1972    /    Five seeds averaged first    /    Each point averages 12 target seasons",
        True,
    )
    for j, m in enumerate(MODELS):
        top, bottom = axes[:, j]
        top.set_title(NAMES[j], loc="left", size=12, color=INK, weight="bold", pad=10)
        for ax in (top, bottom):
            prepare(ax)
            ax.axvspan(12.5, 23.5, color="#F1F5F8", zorder=-2)
            ax.axhline(0, color=SUB, ls="--", lw=0.9)
            ax.set_xlim(1.6, 23.4)
            ax.set_xticks([2, 5, 8, 11, 14, 17, 20, 23])
        for width in WIDTHS:
            r, rmse = np.array([values(rows[m + width, "lead", str(l)], "r", "rmse") for l in LEADS]).T
            top.plot(LEADS, r, color=COLORS[width], lw=1.65, marker="o", ms=3.4)
            if width == "2":
                baseline = rmse
            else:
                bottom.plot(LEADS, rmse - baseline, color=COLORS[width], lw=1.6, marker="o", ms=3.4)
        bottom.set_xlabel("Lead (months)", color=INK)
    axes[0, 0].set_ylabel("Pearson r", color=INK)
    axes[1, 0].set_ylabel("ΔRMSE vs. rank cap 2 (°C)", color=INK)
    fig.text(
        0.08,
        0.018,
        "Shading marks 13–23 months. In the lower panels, negative values favor the wider readout.",
        color=SUB,
        size=9.4,
    )
    return fig


def grid(rows):
    delta = np.empty((3, 2, 12, 22))
    for i, m in enumerate(MODELS):
        for j, w in enumerate(WIDTHS[1:]):
            for s, l in np.ndindex(12, 22):
                cell = (str(s + 1), str(l + 2))
                delta[i, j, s, l] = (
                    values(rows[(m + w, *cell)], "rmse")[0] - values(rows[(m + "2", *cell)], "rmse")[0]
                )
    bound = float(abs(delta).max()) or 1
    cmap = LinearSegmentedColormap.from_list("paired", ["#006E68", "#FAFAF6", "#B95113"])
    fig, axes = plt.subplots(3, 2, figsize=(12.8, 9.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.119, right=0.977, bottom=0.15, top=0.807, hspace=0.17, wspace=0.08)
    header(
        fig,
        "Where does the wider readout change the forecast error?",
        "SODA 1950–1972    /    One cell per target season and lead    /    A common color scale covers all six panels",
    )
    for i, j in np.ndindex(3, 2):
        ax = axes[i, j]
        im = ax.imshow(
            delta[i, j], aspect="auto", interpolation="nearest", cmap=cmap, vmin=-bound, vmax=bound
        )
        ax.set_yticks(np.arange(12))
        ax.set_yticklabels(SEASONS, size=8)
        ax.set_xticks(np.arange(22))
        ax.set_xticklabels(LEADS, size=8.5)
        ax.tick_params(length=0, labelcolor=SUB)
        ax.axvline(10.5, color=INK, lw=0.85, ls="--")
        for spine in ax.spines.values():
            spine.set_color(GRID)
        if j == 0:
            ax.set_ylabel(NAMES[i], weight="bold", labelpad=9, color=INK)
        if i == 0:
            ax.set_title(
                "Rank cap " + WIDTHS[j + 1] + " minus rank cap 2", color=INK, size=12, weight="bold", pad=10
            )
        if i == 2:
            ax.set_xlabel("Lead (months)", color=INK)
    cax = fig.add_axes([0.315, 0.061, 0.46, 0.015])
    bar = fig.colorbar(im, cax=cax, orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, color=GRID, labelcolor=SUB)
    bar.ax.set_xlabel("ΔRMSE (°C)", color=INK, size=10)
    fig.text(0.115, 0.062, "Lower error", color="#006E68", weight="bold", size=11)
    fig.text(0.977, 0.062, "Higher error", ha="right", color="#A74613", weight="bold", size=11)
    return fig


def interval(ax, y, row, kind, color, metric="delta_rmse"):
    mean, lo, hi = values(row, metric, kind + "_lo", kind + "_hi")
    if lo > hi:
        raise ValueError("Reversed confidence limits")
    ax.hlines(y, lo, hi, color=color, lw=1.8)
    ax.vlines([lo, hi], y - 0.075, y + 0.075, color=color, lw=1.4)
    ax.plot(mean, y, "o", ms=7, mec="white", color=color, mew=1.1)


def paired(comparisons, west):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 6.25))
    fig.subplots_adjust(left=0.095, right=0.974, top=0.728, bottom=0.20, wspace=0.42)
    header(
        fig,
        "Three paired tests at 13–23 months",
        "SODA 1950–1972    /    132 lead–season cells    /    10,000 paired three-year block resamples",
    )
    panels = (
        ("1   Widen the readout", "Wider minus rank cap 2"),
        ("2   Remove extra directions", "Truncated minus full"),
        ("3   Add the western contrast", "With minus without contrast"),
    )
    for j, (ax, (title, note)) in enumerate(zip(axes, panels)):
        ax.set_title(title, loc="left", size=11.8, weight="bold", color=INK, pad=26)
        ax.text(0, 1.027, note, color=SUB, fontsize=9.7, transform=ax.transAxes)
        ax.axvline(0, ls="--", lw=1.2, color=SUB)
        ticks, labels = [], []
        group = WIDTHS if j == 2 else WIDTHS[1:]
        for i, m in enumerate(MODELS):
            if i == 1:
                ax.axhspan(0.53, 1.47, color="#F1F5F8", zorder=-3)
            for w, offset in zip(group, [-0.26, 0.0, 0.26] if j == 2 else [-0.16, 0.16]):
                key = (m + w, m + "2") if j == 0 else (m + w + "cut", m + w)
                row = west[w, m, "plus", "basic", "13-23"] if j == 2 else comparisons[(*key, "13-23")]
                interval(ax, i + offset, row, "delta_rmse" if j == 1 else "family", COLORS[w])
                ticks.append(i + offset)
                labels.append(m + "   d=" + w)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, color=INK, size=9.5)
        ax.tick_params(length=0, colors=SUB, pad=6)
        ax.set_ylim(2.49, -0.49)
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.set_axisbelow(True)
        ax.set_xlabel("ΔRMSE (°C)", color=INK, labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(
        0.04,
        0.065,
        "Panels 1 and 3 use separate 95% family intervals for 6 and 9 comparisons. Panel 2 uses pointwise 95% intervals.",
        size=9.8,
        color=SUB,
    )
    fig.text(
        0.04,
        0.027,
        "Negative favors widening or adding a contrast. Positive in panel 2 means truncation increased error.",
        size=9.8,
        color=SUB,
    )
    return fig


def branches(rows):
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.088, right=0.977, bottom=0.127, top=0.74, hspace=0.18, wspace=0.12)
    header(
        fig,
        "Forecast error after shifting one branch across years",
        "SODA 1950–1972    /    Average of four separately scored year shifts    /    Larger error after shifting indicates useful reliance",
        True,
    )
    for i, path in enumerate(("local", "second")):
        for j, m in enumerate(MODELS):
            ax = axes[i, j]
            prepare(ax)
            if not i:
                ax.set_title(NAMES[j], loc="left", weight="bold", color=INK, pad=9)
            if not j:
                ax.set_ylabel(("Local branch", "Second branch")[i] + "\nΔRMSE (°C)", color=INK)
            if i:
                ax.set_xlabel("Lead (months)", color=INK)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(("2–6", "7–12", "13–23"))
            ax.axhline(0, color=INK, ls="--", lw=0.9)
            ax.set_xlim(-0.48, 2.48)
            for w, offset in zip(WIDTHS, (-0.18, 0, 0.18)):
                for x, band in enumerate(BANDS):
                    row = rows[w, m, path, band]
                    y, lo, hi = values(
                        row, "delta_rmse", "delta_rmse_bonferroni_lo", "delta_rmse_bonferroni_hi"
                    )
                    if hi < lo:
                        raise ValueError("Reversed confidence limits")
                    ax.vlines(x + offset, lo, hi, color=COLORS[w], lw=1.8)
                    ax.plot(x + offset, y, "o", color=COLORS[w], ms=6, mec="white", mew=0.7)
    fig.text(
        0.088,
        0.021,
        "95% intervals are adjusted for 24 whole-branch comparisons per width, including the all-lead summary omitted here.",
        size=9.4,
        color=SUB,
    )
    return fig


def run(root, out):
    if root.is_symlink() or out.is_symlink():
        raise ValueError("Expected regular directories")
    score = root / "scores"
    if score.is_symlink():
        raise ValueError("Linked score directory")
    paths = {
        "leads": (leads, ("axes",)),
        "seasons": (grid, ("cells",)),
        "paired": (paired, ("comparisons", "west")),
        "branches": (branches, ("branch_effects",)),
    }
    keys = {
        "axes": ("model", "axis", "value"),
        "cells": ("model", "season", "lead"),
        "comparisons": ("model", "reference", "band"),
        "west": ("width", "model", "variant", "reference", "band"),
        "branch_effects": ("width", "model", "path", "band"),
    }
    inputs = {
        k: read_table((root if k == "west" else score) / (k + ".csv"), key) for k, key in keys.items()
    }
    out.mkdir(exist_ok=True, parents=True)
    files = {(stem, ext): out / f"{stem}.{ext}" for stem in paths for ext in ("png", "svg")}
    if any(p.exists() or p.is_symlink() for p in files.values()):
        raise FileExistsError("Figure already exists")
    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.hashsalt": "ocean-rank",
            "svg.fonttype": "path",
        }
    ):
        for stem, (plot, fields) in paths.items():
            fig = plot(*(inputs[k] for k in fields))
            try:
                for ext in ("png", "svg"):
                    path = files[stem, ext]
                    with path.open("xb") as stream:
                        fig.savefig(
                            stream,
                            format=ext,
                            dpi=160,
                            metadata={"Date": None} if ext == "svg" else {"Software": "Matplotlib"},
                        )
                    if not 0 < path.stat().st_size < 2 * 1024 * 1024:
                        raise ValueError("Invalid figure size")
            finally:
                plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.root, a.out)
