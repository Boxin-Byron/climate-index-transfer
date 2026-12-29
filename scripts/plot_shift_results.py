"""Visualize the prespecified shift contrasts from verified aggregate score tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scripts.plot_geo_skill import prepare, read_table, INK, SUB, GRID, SEASONS, MODELS, plt
from scripts.plot_rank import LEADS, NAMES, header, values
from scripts.plot_shift_drift import save

ARMS = ("R", "S", "P", "SP")
PALETTE = dict(zip(ARMS, ("#54677A", "#1571AE", "#B95819", "#00766A")))
LABELS = ("R    Reference R4", "S    Separate encoding", "P    Perturbation", "SP    Combined")
LONG = "13-23"
CHANGES = [(m, a) for m in MODELS for a in ARMS[1:]]
SEASONS_ORDER = np.arange(12)
PERIODS = ("1875-1924", "1930-1944", "1950-1972")


def legend(fig):
    markers = [
        Line2D([], [], color=PALETTE[a], lw=2 if a != "SP" else 2.6, marker="o", ms=5, label=label)
        for a, label in zip(ARMS, LABELS)
    ]
    fig.legend(
        handles=markers,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.865),
        columnspacing=2.0,
        frameon=False,
        labelcolor=INK,
        fontsize=10,
    )


def comparison(rows):
    """Lead profiles average 12 separately scored seasons, never pool their annual observations."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.079, right=0.975, top=0.745, bottom=0.12, hspace=0.21, wspace=0.12)
    header(
        fig,
        "Forecast skill from 2 to 23 months",
        "SODA target start years 1950–1972    /    Each point averages 12 target seasons after combining five initializations",
    )
    legend(fig)
    for j, m in enumerate(MODELS):
        top, low = axes[:, j]
        top.set_title(NAMES[j], loc="left", pad=10, size=12, weight="bold", color=INK)
        for ax in (top, low):
            prepare(ax)
            ax.axvspan(12.5, 23.5, color="#EFF5F7", zorder=-3)
            ax.axhline(0, color=SUB, lw=1, ls="--")
            ax.set_xlim(1.55, 23.45)
            ax.set_xticks([2, 5, 8, 11, 14, 17, 20, 23])
        for arm in ARMS:
            r, e = np.array([values(rows[m + "_" + arm, "lead", str(l)], "r", "rmse") for l in LEADS]).T
            style = dict(color=PALETTE[arm], marker="o", ms=3.2, lw=2.2 if arm == "SP" else 1.45)
            top.plot(LEADS, r, **style)
            if arm == "R":
                base = e
            else:
                low.plot(LEADS, e - base, **style)
        low.set_xlabel("Lead (months)", color=INK)
    axes[0, 0].set_ylabel("Pearson r", color=INK)
    axes[1, 0].set_ylabel("ΔRMSE vs. R (°C)", color=INK)
    fig.text(
        0.06,
        0.028,
        "Shading marks the primary 13–23 month range. Negative changes in RMSE favor the modified network.",
        size=10,
        color=SUB,
    )
    return fig


def paired(pairs, bands):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 7.4), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.969, top=0.744, bottom=0.206, wspace=0.135)
    header(
        fig,
        "Error changes at 13–23 months",
        "SODA 1950–1972    /    Each treatment minus the reference in its architecture    /    Lower values are favorable",
    )
    a.set_title("Mean cell RMSE difference", fontsize=12.5, loc="left", color=INK, weight="bold", pad=31)
    a.text(
        0,
        1.027,
        "Intervals from 10,000 paired three-year block resamples",
        color=SUB,
        fontsize=9.5,
        transform=a.transAxes,
    )
    b.set_title(
        "Contributions to the change in MSE", fontsize=12.5, loc="left", color=INK, weight="bold", pad=31
    )
    b.text(
        0,
        1.027,
        "The diamond is the signed sum of the two components",
        color=SUB,
        fontsize=9.5,
        transform=b.transAxes,
    )
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.axvline(0, color=SUB, lw=1)
        ax.axhspan(2.5, 5.5, color="#F1F5F8", zorder=-3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(length=0, labelcolor=SUB, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for i, (m, arm) in enumerate(CHANGES):
        name, ref = m + "_" + arm, m + "_R"
        row = pairs[name, ref, LONG]
        prefix = "family" if arm == "SP" else "delta_rmse"
        delta, lo, hi = values(row, "delta_rmse", prefix + "_lo", prefix + "_hi")
        if not lo <= hi:
            raise ValueError("Reversed interval")
        a.hlines(i, lo, hi, color=PALETTE[arm], lw=2)
        a.vlines((lo, hi), i - 0.08, i + 0.08, color=PALETTE[arm], lw=1.4)
        a.plot(delta, i, "o", color=PALETTE[arm], ms=8 if arm == "SP" else 6, mec="white")
        d, e = np.subtract(
            values(bands[name, LONG], "bias2", "mse"), values(bands[ref, LONG], "bias2", "mse")
        )
        b.barh(i - 0.17, d, height=0.31, color="#1A6FB0")
        b.barh(i + 0.17, e - d, height=0.31, color="#C7682D")
        b.plot(e, i, "D", color=INK, ms=6.5, mec="white", mew=0.7)
    a.set_ylim(8.57, -0.57)
    a.set_yticks(np.arange(9))
    a.set_yticklabels([m + "   " + arm for m, arm in CHANGES], weight="bold", color=INK, size=10.5)
    a.set_xlabel("ΔRMSE (°C)", color=INK, labelpad=8)
    b.set_xlabel("ΔMSE (°C²)", color=INK, labelpad=8)
    b.legend(
        handles=[
            Patch(color="#1A6FB0", label="Squared mean bias"),
            Patch(color="#C7682D", label="Centered error variance"),
            Line2D([], [], ls="", marker="D", color=INK, label="Total"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.156),
        ncol=3,
        frameon=False,
        fontsize=9.4,
        labelcolor=INK,
    )
    fig.text(0.065, 0.075, "SP uses a simultaneous 95% interval across A, B and C.", size=10, color=INK)
    fig.text(0.065, 0.04, "S and P intervals are pointwise 95% diagnostics.", size=10, color=SUB)
    return fig


def seasons(cells):
    change = np.empty((3, 3, 12, 22))
    for i, m in enumerate(MODELS):
        for j, arm in enumerate(ARMS[1:]):
            for s, l in np.ndindex(12, 22):
                coords = (str(s + 1), str(l + 2))
                change[i, j, s, l] = (
                    values(cells[(m + "_" + arm, *coords)], "rmse")[0]
                    - values(cells[(m + "_R", *coords)], "rmse")[0]
                )
    bound = abs(change).max() or 1.0
    cmap = LinearSegmentedColormap.from_list("error", ["#00695F", "#FAFAF6", "#B34F1A"])
    fig, axes = plt.subplots(3, 3, figsize=(14.2, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.110, right=0.981, top=0.798, bottom=0.165, wspace=0.076, hspace=0.135)
    header(
        fig,
        "Error differences by target season and lead time",
        "SODA 1950–1972    /    Each panel uses the same color scale    /    The dashed line separates leads 12 and 13",
    )
    for i, j in np.ndindex(3, 3):
        ax = axes[i, j]
        im = ax.imshow(
            change[i, j], aspect="auto", interpolation="nearest", cmap=cmap, vmin=-bound, vmax=bound
        )
        ax.axvline(10.5, ls="--", color=INK, lw=0.9)
        ax.set_yticks(SEASONS_ORDER)
        ax.set_yticklabels(SEASONS, fontsize=8.5)
        ax.set_xticks(np.arange(0, 22, 2))
        ax.set_xticklabels(LEADS[::2], fontsize=9)
        ax.tick_params(length=0, labelcolor=SUB)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        if i == 0:
            ax.set_title(LABELS[j + 1], color=INK, weight="bold", fontsize=11.4, pad=10)
        if j == 0:
            ax.set_ylabel(NAMES[i], color=INK, weight="bold", fontsize=11, labelpad=8)
        if i == 2:
            ax.set_xlabel("Lead (months)", color=INK)
    bar = fig.colorbar(im, cax=fig.add_axes([0.327, 0.069, 0.426, 0.016]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.set_xlabel("ΔRMSE vs. R (°C)", color=INK)
    bar.ax.tick_params(length=2, labelsize=9.4, color=GRID, labelcolor=SUB)
    fig.text(0.11, 0.073, "Lower error", color="#00695F", weight="bold", size=11)
    fig.text(0.97, 0.073, "Higher error", ha="right", color="#B34F1A", weight="bold", size=11)
    return fig


def generalization(rows):
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.974, top=0.75, bottom=0.136, wspace=0.155, hspace=0.18)
    header(
        fig,
        "What changes with three more training epochs?",
        "CMIP5 member check    /    Clean inputs    /    Six lead times and all 12 target seasons    /    Equal weight per member and cell",
    )
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker=marker, ms=7, color=color, label=label)
            for marker, color, label in (("o", "#166897", "Epoch 1"), ("s", "#B35318", "Epoch 4"))
        ],
        loc="upper left",
        bbox_to_anchor=(0.034, 0.865),
        ncol=2,
        frameon=False,
        labelcolor=INK,
    )
    for i, sub in enumerate(("train", "held")):
        for j, m in enumerate(MODELS):
            ax = axes[i, j]
            prepare(ax)
            ax.set_xlim(-0.48, 3.48)
            if i == 0:
                ax.set_title(NAMES[j], loc="left", weight="bold", color=INK, pad=10, fontsize=12)
            if j == 0:
                ax.set_ylabel(("18 training members", "3 held members")[i] + "\nRMSE (°C)", color=INK)
            ax.set_xticks(range(4))
            ax.set_xticklabels(ARMS)
            for k, arm in enumerate(ARMS):
                pts = [values(rows[m, arm, epoch, "0", sub], "rmse")[0] for epoch in ("1", "4")]
                ax.plot([k - 0.09, k + 0.09], pts, color="#88A2B1", lw=1.5)
                for x, y, marker, color in zip([k - 0.09, k + 0.09], pts, "os", ["#166897", "#B35318"]):
                    ax.plot(x, y, marker, color=color, ms=6.8, markeredgecolor="white", markeredgewidth=0.6)
    fig.text(
        0.065,
        0.057,
        "R = reference     S = separate encoding     P = peripheral perturbation     SP = both changes",
        size=10,
        color=INK,
    )
    fig.text(
        0.065,
        0.022,
        "Members 7, 14 and 21 were excluded from this training run. This comparison alone does not establish transfer to SODA.",
        size=9.7,
        color=SUB,
    )
    return fig


def background(rows, periods):
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 6.5), sharey=True)
    fig.subplots_adjust(left=0.086, right=0.974, top=0.70, bottom=0.18, wspace=0.19)
    header(
        fig,
        "Changes in mean predictions and sensitivity to background shifts",
        "1930–1944 to 1950–1972    /    SODA    /    Leads 13–23 months    /    Each response is averaged over 132 cells",
    )
    contrasts = (
        ("forecast_change", "Predicted change"),
        ("flank_shift", "Flanks alone"),
        ("outside_shift", "Other waters alone"),
    )
    y = np.arange(12)
    target = []
    for j, (key, title) in enumerate(contrasts):
        ax = axes[j]
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", color=INK, pad=10)
        ax.axhspan(3.5, 7.5, color="#F0F5F7", zorder=-2)
        ax.axvline(0, color=SUB, lw=1)
        for i, (m, arm) in enumerate((m, a) for m in MODELS for a in ARMS):
            row = rows[m, arm, "middle-late", LONG, "0"]
            val, dy = values(row, key, "target_change")
            target.append(dy)
            if j == 0:
                check = (
                    values(periods[m, arm, PERIODS[2], LONG], "forecast_mean")[0]
                    - values(periods[m, arm, PERIODS[1], LONG], "forecast_mean")[0]
                )
                if abs(val - check) > 1e-9:
                    raise ValueError("Cross-period means differ")
            ax.hlines(i, 0, val, lw=2, color=PALETTE[arm])
            ax.plot(val, i, "o", color=PALETTE[arm], ms=7, markeredgecolor="white")
        ax.set_yticks(y)
        ax.set_yticklabels([m + "   " + a for m in MODELS for a in ARMS], fontsize=9.3)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.7, color=GRID)
        ax.tick_params(length=0, labelcolor=SUB, pad=5)
        ax.set_ylim(11.55, -0.55)
        ax.set_xlabel("Mean difference (°C)" if j == 0 else "Mean response (°C)", color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for sp in ax.spines.values():
            sp.set_visible(False)
    if np.ptp(target) > 1e-10:
        raise ValueError("Reference change differs by arm")
    axes[0].axvline(target[0], ls="--", color=INK, lw=1.2)
    legend(fig)
    fig.text(
        0.04,
        0.071,
        "The dashed line is the observed mean change. The last two panels independently exchange static background maps outside the equatorial core.",
        color=SUB,
        size=9.8,
    )
    fig.text(
        0.04,
        0.031,
        "These two responses need not add up to the total change. All panels use frozen networks. Horizontal scales differ.",
        color=SUB,
        size=9.8,
    )
    return fig


def run(root, out):
    src = root / "scores"
    if src.is_symlink() or root.is_symlink():
        raise ValueError("Linked input directory")

    def table(name, *keys):
        return read_table(src / (name + ".csv"), keys)

    save(comparison(table("axes", "model", "axis", "value")), out, "leads")
    save(
        paired(table("comparisons", "model", "reference", "band"), table("bands", "model", "band")),
        out,
        "paired",
    )
    save(seasons(table("cells", "model", "season", "lead")), out, "seasons")
    save(generalization(table("members", "model", "arm", "epoch", "lead", "subset")), out, "members")
    save(
        background(
            table("transition", "model", "arm", "transition", "band", "month"),
            table("transfer", "model", "arm", "period", "band"),
        ),
        out,
        "background",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    run(args.root, args.out)
