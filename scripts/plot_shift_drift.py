"""Frozen R4 drift contributions in the two prespecified period contrasts."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scripts.plot_geo_skill import INK, SUB, GRID, MODELS, plt, matplotlib, read_table
from scripts.plot_rank import header, values

BANDS = ("2-6", "7-12", "13-23")
COMPONENTS = ("mean", "pattern", "flanks", "outside", "variability")
PERIODS = {"early-middle": "1875–1924  to  1930–1944", "middle-late": "1930–1944  to  1950–1972"}
ROWS = [(b, m) for b in BANDS for m in MODELS]


def save(fig, out, stem):
    try:
        if out.is_symlink():
            raise ValueError("Linked destination")
        out.mkdir(exist_ok=True, parents=True)
        paths = [out / f"{stem}.{fmt}" for fmt in ("png", "svg")]
        if any(p.exists() or p.is_symlink() for p in paths):
            raise FileExistsError("Output exists")
        with matplotlib.rc_context({"svg.hashsalt": "enso-shift", "svg.fonttype": "path"}):
            for path in paths:
                with path.open("xb") as stream:
                    fig.savefig(
                        stream,
                        format=path.suffix[1:],
                        dpi=165,
                        metadata={"Date": None} if path.suffix == ".svg" else {"Software": "Matplotlib"},
                    )
                if not 0 < path.stat().st_size < 2 * 1024 * 1024:
                    raise ValueError("Invalid plot size")
    finally:
        plt.close(fig)


def matrices(rows):
    panels = []
    for period in PERIODS:
        entries = []
        for band, model in ROWS:
            row = rows[period, model, band, "0"]
            a = values(row, *COMPONENTS, "forecast_change", "target_change")
            if abs(sum(a[:5]) - a[5]) > 1e-10 or abs(a[5] - a[6] - float(row["bias_change"])) > 1e-10:
                raise ValueError("Attribution does not add up")
            entries.append(a)
        panels.append(entries)
    return np.array(panels)


def figure(rows):
    panels = matrices(rows)
    bound = max(abs(panels).max(), 0.01)
    colors = LinearSegmentedColormap.from_list("drift", ["#1F5C94", "#F7F9FB", "#B44916"])
    fig = plt.figure(figsize=(15.6, 7.6))
    header(
        fig,
        "Which input changes moved the forecast mean?",
        "Frozen R4 networks    /    Later period minus earlier period    /    All target seasons    /    Values in °C",
    )
    labels = [
        "Equator\nmean",
        "Equator\npattern",
        "Pacific\nflanks",
        "Other\nwaters",
        "Yearly\nvariation",
        "Forecast\nchange",
        "Target\nchange",
    ]
    for i, (title, mat) in enumerate(zip(PERIODS.values(), panels)):
        left = 0.09 + i * 0.465
        ax = fig.add_axes([left, 0.222, 0.425, 0.505])
        img = ax.imshow(mat, cmap=colors, vmin=-bound, vmax=bound, interpolation="nearest", aspect="auto")
        ax.set_xticks(np.arange(7))
        ax.set_xticklabels(labels, fontsize=10.7, fontweight="bold", color=INK)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(9))
        ax.set_yticklabels([m for b, m in ROWS], fontsize=11.5, color=INK, weight="bold")
        ax.tick_params(length=0, pad=6)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, color=INK, size=13.4, weight="bold", pad=12)
        ax.axvline(4.5, color=INK, lw=1.6)
        for y in (2.5, 5.5):
            ax.axhline(y, color="white", lw=3)
        for j, b in enumerate(BANDS):
            if i == 0:
                ax.text(
                    -1.1,
                    1 + 3 * j,
                    b.replace("-", "–") + " mo",
                    ha="right",
                    va="center",
                    fontsize=11,
                    weight="bold",
                    color=SUB,
                )
        for j, k in np.ndindex(mat.shape):
            v = mat[j, k]
            ax.text(
                k,
                j,
                f"{v:+.3f}".replace("-", "−"),
                ha="center",
                va="center",
                fontsize=10.2,
                color="white" if abs(v / bound) > 0.68 else INK,
                weight="bold" if k >= 5 else "normal",
            )
    bar = fig.colorbar(img, cax=fig.add_axes([0.347, 0.141, 0.36, 0.016]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, labelsize=9, color=GRID, labelcolor=SUB)
    fig.text(0.325, 0.144, "Cooler", ha="right", size=11, weight="bold", color="#1F5C94")
    fig.text(0.728, 0.144, "Warmer", size=11, weight="bold", color="#A23912")
    fig.text(
        0.04,
        0.059,
        "The first five terms sum to the forecast change before rounding. Yearly variation includes all distributional changes around the period mean maps.",
        size=10.3,
        color=SUB,
    )
    fig.text(
        0.04,
        0.024,
        "Pacific flanks cover 5°–20° north and south, within 120°E–280°E. The decomposition describes model responses, without identifying physical causes.",
        size=10.3,
        color=SUB,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    save(figure(read_table(a.root / "drift.csv", ("transition", "model", "band", "month"))), a.out, "drift")
