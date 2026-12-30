"""Generate the phase-one physical-state figures from aggregate CSVs."""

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

ARMS = ("R", "p", "VG", "W")
COLORS = {"R": "#536783", "p": "#C36325", "VG": "#4772B1", "W": "#007469", "V": "#96639E"}
LEGEND = (
    "R   Matched R4",
    "p   Six physical coordinates",
    "VG   Unscaled model",
    "W   Primary forecast",
)
POINTS = ("o", "^", "D", "s")
BANDS = ("2-6", "7-12", "13-23")
LONG = BANDS[2]
CHANGE = LinearSegmentedColormap.from_list("difference", ["#A83F24", "#FFFDF7", "#006B65"])


def key(m, a):
    return "p" if a == "p" else m + "_" + a


def legend(fig, y=0.861):
    items = [
        Line2D([], [], marker=k, color=COLORS[arm], lw=2, label=label)
        for k, arm, label in zip(POINTS, ARMS, LEGEND)
    ]
    fig.legend(
        handles=items,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.034, y),
        frameon=False,
        labelcolor=INK,
        fontsize=10.3,
        columnspacing=2.5,
    )


def panel(title, description, labels, shaded=True):
    fig, ax = plt.subplots(2, 3, figsize=(13.6, 7.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.079, right=0.975, bottom=0.141, top=0.744, wspace=0.115, hspace=0.18)
    header(fig, title, description)
    for j in range(3):
        ax[0, j].set_title(NAMES[j], loc="left", weight="bold", fontsize=12, pad=11, color=INK)
        ax[1, j].set_xlabel("Lead (months)", color=INK)
        for i in range(2):
            plot = ax[i, j]
            prepare(plot)
            if shaded:
                plot.axvspan(12.5, 23.5, color="#EDF3F6", zorder=-4)
            plot.set_xlim(1.5, 23.5)
            plot.set_xticks([2, 5, 8, 11, 14, 17, 20, 23])
            if not j:
                plot.set_ylabel(labels[i], color=INK)
    return fig, ax


def skill(rows):
    fig, axes = panel(
        "Skill by forecast lead",
        "SODA 1950–1972    /    Ensemble mean scored separately in each of 12 target seasons",
        ("Pearson r", "ΔRMSE vs. R (°C)"),
    )
    legend(fig)
    for j, m in enumerate(MODELS):
        for ax in axes[:, j]:
            ax.axhline(0, ls="--", lw=0.9, color=SUB)
        for arm, k in zip(ARMS, POINTS):
            r, e = np.array([values(rows[key(m, arm), "lead", str(l)], "r", "rmse") for l in LEADS]).T
            opts = dict(
                lw=2.35 if arm == "W" else 1.55,
                ms=3.65,
                color=COLORS[arm],
                marker=k,
                ls="--" if arm == "p" else "-",
            )
            axes[0, j].plot(LEADS, r, **opts)
            if arm == "R":
                ref = e
            else:
                axes[1, j].plot(LEADS, e - ref, **opts)
    fig.text(
        0.043,
        0.043,
        "Shading marks the primary 13–23 month range. Negative ΔRMSE means lower error than the matched R4 network.",
        fontsize=10,
        color=SUB,
    )
    return fig


def seasons(rows):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.109, right=0.96, bottom=0.188, top=0.795, wspace=0.066, hspace=0.17)
    header(
        fig,
        "Which target seasons benefit from W?",
        "W minus matched R4    /    SODA 1950–1972    /    Greener means better in both rows",
    )
    z = np.empty((2, 3, 12, 22))
    for j, m in enumerate(MODELS):
        for i, t in np.ndindex(12, 22):
            w, r = [values(rows[key(m, a), str(i + 1), str(t + 2)], "rmse", "r") for a in ("W", "R")]
            z[:, j, i, t] = np.subtract(w, r)
    for i in range(2):
        bound = max(float(abs(z[i]).max()), 1e-8)
        for j in range(3):
            ax = axes[i, j]
            im = ax.imshow(
                z[i, j],
                interpolation="nearest",
                aspect="auto",
                cmap=CHANGE.reversed() if not i else CHANGE,
                vmin=-bound,
                vmax=bound,
            )
            ax.axvline(10.5, ls="--", color=INK, lw=0.9)
            ax.set_xticks(np.arange(0, 22, 2))
            ax.set_xticklabels(LEADS[::2], fontsize=9)
            ax.set_yticks(np.arange(12))
            ax.set_yticklabels(SEASONS, fontsize=8.7)
            ax.tick_params(length=0, labelcolor=SUB)
            for spine in ax.spines.values():
                spine.set_color(GRID)
            if not i:
                ax.set_title(NAMES[j], color=INK, loc="left", pad=10, weight="bold", fontsize=12)
            else:
                ax.set_xlabel("Lead (months)", color=INK)
            if not j:
                ax.set_ylabel(("ΔRMSE", "Δ correlation")[i], color=INK, weight="bold", labelpad=9)
        bar = fig.colorbar(
            im, cax=fig.add_axes([0.131 + 0.46 * i, 0.076, 0.336, 0.014]), orientation="horizontal"
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=2, labelsize=9.2, labelcolor=SUB, color=GRID)
        bar.ax.set_xlabel(("ΔRMSE (°C)", "Δ correlation")[i], color=INK)
    return fig


def amplitude(cells):
    fig, axes = panel(
        "Amplitude and the predictable signal",
        "SODA 1950–1972    /    q = forecast SD divided by target SD    /    r = Pearson correlation",
        ("Amplitude ratio q", "Mean q − max(r, 0)"),
    )
    legend(fig)
    for j, m in enumerate(MODELS):
        axes[1, j].axhline(0, color=SUB, lw=0.9, ls="--")
        axes[0, j].axhline(1, color=SUB, lw=0.9, ls=":")
        for arm, k in zip(ARMS, POINTS):
            q, r = np.array(
                [
                    [values(cells[key(m, arm), str(s), str(l)], "sd_ratio", "r") for s in range(1, 13)]
                    for l in LEADS
                ]
            ).T
            opts = dict(
                marker=k,
                ms=3.5,
                lw=2.25 if arm == "W" else 1.55,
                color=COLORS[arm],
                ls="--" if arm == "p" else "-",
            )
            axes[0, j].plot(LEADS, q.mean(0), **opts)
            axes[1, j].plot(LEADS, (q - np.maximum(r, 0)).mean(0), **opts)
    fig.text(
        0.041,
        0.04,
        "The lower row averages cell-wise departures from the optimal nonnegative scale at fixed correlation. Target data are used only for diagnosis.",
        fontsize=9.6,
        color=SUB,
    )
    return fig


def reliability(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.8), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.973, top=0.726, bottom=0.257, wspace=0.12)
    header(
        fig,
        "How much of the spatial increment is retained?",
        "One coefficient per architecture, lead and season    /    Estimated on six separate early CMIP5 members",
    )
    cmap = LinearSegmentedColormap.from_list("retention", ["#F8E8D6", "#78B2AF", "#07365A"])
    for j, m in enumerate(MODELS):
        ax = axes[j]
        field = np.empty((12, 22))
        for i, t in np.ndindex(12, 22):
            epoch = "4" if m != "A" and t + 2 <= 6 else "1"
            r = rows[m, epoch, str(i + 1), str(t + 2)]
            num, den, w = values(r, "numerator", "denominator", "weight")
            if (
                den < 0
                or not 0 <= w <= 1
                or abs((np.clip(num / den, 0, 1) if den > 1e-12 else 0) - w) > 1e-10
            ):
                raise ValueError("Incorrect reliability coefficient")
            field[i, t] = w
        im = ax.imshow(field, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_title(NAMES[j], loc="left", pad=11, fontsize=12, weight="bold", color=INK)
        ax.set_xticks(np.arange(0, 22, 2))
        ax.set_xticklabels(LEADS[::2])
        ax.set_yticks(np.arange(12))
        ax.set_yticklabels(SEASONS)
        ax.tick_params(length=0, labelcolor=SUB, labelsize=9)
        ax.axvline(10.5, ls="--", lw=0.9, color="white")
        ax.set_xlabel("Lead (months)", color=INK)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    bar = fig.colorbar(im, cax=fig.add_axes([0.332, 0.12, 0.37, 0.024]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelcolor=SUB, length=2, color=GRID)
    bar.ax.set_xlabel("Retained fraction λ", color=INK)
    fig.text(0.057, 0.121, "0   Physical forecast only", color="#975820", weight="bold", fontsize=10.8)
    fig.text(0.971, 0.121, "1   Full VG forecast", ha="right", color=INK, weight="bold", fontsize=10.8)
    return fig


def transfer(rows):
    groups = ("train", "held", "future", "both")
    labs = (
        "18 seen\nEarly",
        "3 held out\nEarly",
        "18 seen\nLater",
        "3 held out\nLater",
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.085, right=0.972, top=0.74, bottom=0.17, wspace=0.126, hspace=0.16)
    header(
        fig,
        "Source skill under member and time shifts",
        "CMIP5    /    Six lead times, 12 seasons, fixed checkpoints    /    Members scored separately before averaging",
    )
    legend(fig)
    for j, m in enumerate(MODELS):
        top, bottom = axes[:, j]
        top.set_title(NAMES[j], loc="left", fontsize=12, color=INK, weight="bold", pad=10)
        for ax in (top, bottom):
            prepare(ax)
            ax.set_xticks(range(4))
            ax.set_xticklabels(labs, fontsize=8.2)
            ax.set_xlim(-0.5, 3.5)
            ax.axvspan(0.5, 3.5, color="#EDF3F6", zorder=-3)
        for a, (arm, k) in enumerate(zip(ARMS, POINTS)):
            r, e = np.array([values(rows[m, arm, "locked", q, "0"], "r", "rmse") for q in groups]).T
            for ax, x in zip((top, bottom), (e, r)):
                ax.plot(
                    np.arange(4) + 0.17 * (a - 1.5),
                    x,
                    marker=k,
                    ls="none",
                    ms=7.8,
                    color=COLORS[arm],
                    mec="white",
                    mew=0.7,
                )
    axes[0, 0].set_ylabel("RMSE (°C)", color=INK)
    axes[1, 0].set_ylabel("Pearson r", color=INK)
    fig.text(
        0.043,
        0.045,
        "The network saw 18 members in 88 early years. The shaded groups use held-out members or 27 later years, or both.",
        color=SUB,
        fontsize=10,
    )
    return fig


def paired(pairs, bands):
    contrasts = [("W", "R"), ("W", "p"), ("W", "VG"), ("VG", "V"), ("V", "U")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 8), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.961, top=0.766, bottom=0.18, wspace=0.16)
    header(
        fig,
        "What changes the long-lead error?",
        "SODA 1950–1972    /    Leads 13–23 months    /    The first forecast minus the second in each pair",
    )
    for ax, title in ((left, "Mean RMSE difference and interval"), (right, "Change in mean squared error")):
        prepare(ax)
        ax.set_title(title, color=INK, weight="bold", loc="left", fontsize=12, pad=11)
        ax.axhspan(4.5, 9.5, color="#F0F5F7", zorder=-3)
        ax.axvline(0, lw=1, color=SUB)
        ax.grid(False)
        ax.xaxis.grid(True, lw=0.75, color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    labels = []
    for j, m in enumerate(MODELS):
        for q, (a, b) in enumerate(contrasts):
            i = j * 5 + q
            labels.append(f"{m}     {a} − {b}")
            row = pairs[key(m, a), key(m, b), LONG]
            point = values(row, "delta_rmse")[0]
            prefix = "family" if q == 0 else "delta_rmse"
            lo, hi = values(row, prefix + "_lo", prefix + "_hi")
            if lo > hi:
                raise ValueError("Reversed interval")
            color = "#006F69" if not q else "#476992"
            left.hlines(i, lo, hi, lw=2, color=color)
            left.plot(point, i, marker="o", color=color, ms=8 if not q else 6.5, mec="white", mew=0.9)
            d = np.subtract(*[values(bands[key(m, k), LONG], "mse", "bias2", "rmse") for k in (a, b)])
            if abs(d[2] - point) > 1e-10:
                raise ValueError("Mismatch between band and paired scores")
            right.barh(i - 0.156, d[1], height=0.29, color="#2967A0")
            right.barh(i + 0.156, d[0] - d[1], height=0.29, color="#BD5A19")
            right.plot(d[0], i, marker="D", ms=6.1, color=INK, mec="white", mew=0.8)
    left.set_ylim(14.66, -0.66)
    left.set_yticks(range(15))
    left.set_yticklabels(labels, fontsize=9.55, color=INK)
    for i in (0, 5, 10):
        left.get_yticklabels()[i].set_fontweight("bold")
    left.set_xlabel("ΔRMSE (°C)", color=INK)
    right.set_xlabel("ΔMSE (°C²)", color=INK)
    handles = [
        Patch(color="#2967A0", label="Squared bias"),
        Patch(color="#BD5A19", label="Centered MSE"),
        Line2D([], [], ls="", marker="D", color=INK, label="Total"),
    ]
    right.legend(
        handles=handles,
        ncol=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        labelcolor=INK,
        fontsize=9.5,
        columnspacing=1.4,
    )
    fig.text(
        0.06,
        0.075,
        "W − R uses simultaneous 95% intervals over the three architectures.",
        fontsize=9.7,
        color=INK,
    )
    fig.text(
        0.06,
        0.042,
        "Other intervals are pointwise. Each draw resamples target years in three-year blocks.",
        fontsize=9.25,
        color=SUB,
    )
    return fig


def coupling(physics, components, pairs):
    fig, axes = plt.subplots(1, 3, figsize=(14.1, 6.8), sharey=True)
    fig.subplots_adjust(left=0.113, right=0.967, top=0.74, bottom=0.186, wspace=0.18)
    header(
        fig,
        "Does a measurable heat interaction improve the forecast?",
        "VG with background removal    /    SODA 1950–1972    /    Lead ranges in months",
    )
    names = ("Heat × tilt tendency", "Gate contribution", "Error change with the gate")
    labels = ("Mean absolute mixed response (1/°C)", "Mean temporal SD (°C)", "ΔRMSE (°C)")
    for i, ax in enumerate(axes):
        prepare(ax)
        ax.grid(False)
        ax.xaxis.grid(True, lw=0.7, color=GRID)
        ax.axhspan(2.5, 5.5, color="#F1F5F8", zorder=-2)
        ax.axvline(0, lw=1, color=SUB)
        ax.set_title(names[i], fontsize=12, color=INK, weight="bold", loc="left", pad=12)
        ax.set_xlabel(labels[i], color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    labels = []
    direct, gate, skill = axes
    for j, m in enumerate(MODELS):
        for k, b in enumerate(BANDS):
            row = j * 3 + k
            labels.append(m + "     " + b.replace("-", "–"))
            a = values(physics[m, "VG", b], "dynamic_abs")[0]
            g = values(components[m, "VG", "1950-1972", b], "gate_sd")[0]
            if min(a, g) < 0:
                raise ValueError("Negative absolute response")
            direct.barh(row, a, height=0.47, color="#336F9C")
            gate.barh(row, g, height=0.47, color="#52677D")
            for q, ref in enumerate(("V", "VGcut")):
                mid, lo, hi = values(
                    pairs[key(m, "VG"), key(m, ref), b], "delta_rmse", "delta_rmse_lo", "delta_rmse_hi"
                )
                if hi < lo:
                    raise ValueError("Unordered interval")
                y = row + (-0.16 if q == 0 else 0.16)
                color = ("#007469", "#BC5617")[q]
                skill.hlines(y, lo, hi, color=color, lw=1.65)
                skill.plot(mid, y, marker=("o", "s")[q], ms=6.7, color=color, mec="white", mew=0.7)
    direct.set_yticks(range(9))
    direct.set_yticklabels(labels, color=INK)
    direct.set_ylim(8.55, -0.55)
    handles = [
        Line2D([], [], color=c, marker=k, label=lab)
        for c, k, lab in (
            ("#007469", "o", "VG − V    Separately fitted additive control"),
            ("#BC5617", "s", "VG − VGcut    Same weights, gate removed"),
        )
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.858),
        ncol=2,
        frameon=False,
        fontsize=10.2,
        columnspacing=2.6,
        labelcolor=INK,
    )
    fig.text(
        0.044,
        0.044,
        "The first panel tests only the explicit temperature product. The other panels include both gate terms. Intervals are pointwise 95% paired year-block estimates.",
        color=SUB,
        fontsize=9.7,
    )
    return fig


def run(root, out):
    def table(name, *keys):
        return read_table(root / "scores" / (name + ".csv"), keys)

    cells = table("cells", "model", "season", "lead")
    save(skill(table("axes", "model", "axis", "value")), out, "leads")
    save(seasons(cells), out, "seasons")
    save(amplitude(cells), out, "amplitude")
    save(reliability(table("calibration", "model", "epoch", "season", "lead")), out, "reliability")
    save(transfer(table("members", "model", "arm", "epoch", "sample", "lead")), out, "transfer")
    comparisons = table("comparisons", "model", "reference", "band")
    save(
        coupling(
            table("physics", "model", "arm", "band"),
            table("components", "model", "arm", "period", "band"),
            comparisons,
        ),
        out,
        "coupling",
    )
    save(
        paired(comparisons, table("bands", "model", "band")),
        out,
        "paired",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    run(options.root, options.out)
