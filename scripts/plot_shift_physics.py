"""Plot the two thermal responses and the sensitivity to re-estimated period maps."""

import argparse
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D

from scripts.plot_shift_results import (
    MODELS,
    INK,
    SUB,
    NAMES,
    LEADS,
    PALETTE,
    prepare,
    plt,
    read_table,
    header,
    values,
    save,
)


def thermal(rows):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.076, right=0.976, bottom=0.146, top=0.755, hspace=0.18, wspace=0.12)
    header(
        fig,
        "Response to upper-ocean warming and redistribution",
        "SODA 1950–1972    /    Signed change in the forecast per unit T300 anomaly    /    Average across 12 target seasons",
    )
    for j, m in enumerate(MODELS):
        upper, lower = axes[:, j]
        upper.set_title(NAMES[j], loc="left", fontsize=12, color=INK, fontweight="bold", pad=10)
        for ax, pattern in zip((upper, lower), ("heat", "tilt")):
            prepare(ax)
            ax.axvspan(6.5, 12.5, color="#EDF2F5", zorder=-3)
            ax.axhline(0, color=SUB, lw=1, ls="--")
            ax.set_xlim(1.5, 23.5)
            ax.set_xticks([2, 5, 8, 11, 14, 17, 20, 23])
            for a, label in (
                ("R", "Reference R4"),
                ("S", "Separate encoding"),
                ("P", "Peripheral perturbation"),
                ("SP", "Combined"),
            ):
                gains = [values(rows[m, a, pattern, "lead", str(l)], "gain")[0] for l in LEADS]
                observed = values(rows[m, a, pattern, "band", "7-12"], "gain")[0]
                if not np.isclose(np.mean(gains[5:11]), observed, atol=1e-10, rtol=0):
                    raise ValueError("Thermal band differs from its leads")
                ax.plot(
                    LEADS,
                    gains,
                    color=PALETTE[a],
                    linewidth=2.3 if a == "SP" else 1.8,
                    marker={"P": "^", "R": "o", "SP": "s", "S": "D"}[a],
                    ms=3.5,
                    ls="--" if a == "S" else "-",
                    label=f"{a}   {label}",
                )
        lower.set_xlabel("Lead (months)", color=INK)
    axes[0, 0].set_ylabel("Uniform warming gain", color=INK)
    axes[1, 0].set_ylabel("Redistribution gain", color=INK)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.033, 0.868),
        ncol=4,
        frameon=False,
        labelcolor=INK,
        fontsize=10,
        columnspacing=2,
    )
    fig.text(
        0.042,
        0.042,
        "Shading marks leads 7–12. The west-warm, east-cool pattern has zero area mean and unit RMS. Both tests keep SST fixed.",
        color=SUB,
        fontsize=10,
    )
    return fig


METRICS = (
    "mean",
    "pattern",
    "flanks",
    "outside",
    "variability",
    "forecast_change",
    "target_change",
    "bias_change",
)


def omissions(rows):
    labels = (
        "Equatorial mean",
        "Equatorial pattern",
        "Pacific flanks",
        "Other waters",
        "Yearly distribution",
        "Forecast change",
        "Target change",
        "Bias change",
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.16, right=0.975, top=0.718, bottom=0.17, wspace=0.1)
    header(
        fig,
        "Does one three-year interval account for the shift?",
        "Frozen R4 networks    /    1930–1944 to 1950–1972    /    Leads 13–23 months    /    Mean maps re-estimated after each omission",
    )
    color = "#006F69"
    for i, (m, ax) in enumerate(zip(MODELS, axes)):
        a = np.array([values(rows[str(k), m], *METRICS) for k in range(36)])
        if not np.allclose(a[:, :5].sum(1), a[:, 5], atol=1e-9, rtol=0) or not np.allclose(
            a[:, 5] - a[:, 6], a[:, 7], atol=1e-9, rtol=0
        ):
            raise ValueError("Deleted-year decomposition does not close")
        prepare(ax)
        ax.grid(False)
        ax.axhspan(4.5, 7.52, color="#EFF4F6", zorder=-3)
        ax.axvline(0, ls="--", color=SUB, lw=1)
        ax.set_title(NAMES[i], color=INK, loc="left", weight="bold", fontsize=12, pad=9)
        ax.set_yticks(range(8))
        ax.set_yticklabels(labels, color=INK, fontsize=10)
        ax.set_ylim(7.52, -0.52)
        ax.hlines(np.arange(8), a[1:35].min(0), a[1:35].max(0), color="#8EACBF", lw=4, zorder=1)
        ax.scatter(a[0], np.arange(8) - 0.09, c=color, s=42, zorder=3, edgecolor="white")
        ax.scatter(
            a[35], np.arange(8) + 0.09, c=PALETTE["P"], s=36, marker="D", zorder=3, edgecolor="white"
        )
        ax.set_xlabel("Change (°C)", color=INK)
    keys = [
        Line2D([], [], lw=4, color="#8EACBF", label="Range after removing one three-year interval"),
        Line2D([], [], ls="", marker="o", color=color, label="Full record"),
        Line2D(
            [], [], ls="", marker="D", color=PALETTE["P"], label="Strongest interval in each period removed"
        ),
    ]
    fig.legend(
        handles=keys,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.864),
        frameon=False,
        ncol=3,
        fontsize=10,
        columnspacing=2.0,
        labelcolor=INK,
    )
    fig.text(
        0.044,
        0.04,
        "The strongest interval has the largest mean squared observed anomaly. Ranges cover 34 overlapping omissions and are not confidence intervals.",
        color=SUB,
        fontsize=9.8,
    )
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--figure", choices=("thermal", "omissions", "both"), default="both")
    args = p.parse_args()
    if args.figure in ("thermal", "both"):
        saved = read_table(
            args.root / "scores" / "thermal.csv", ("model", "arm", "pattern", "scope", "group")
        )
        save(thermal(saved), args.out, "thermal")
    if args.figure in ("omissions", "both"):
        saved = read_table(args.root / "omissions.csv", ("case", "model"))
        save(omissions(saved), args.out, "omissions")
