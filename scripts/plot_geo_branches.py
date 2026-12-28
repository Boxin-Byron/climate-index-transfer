"""Plot model-path reliance and early stopping using only published diagnostics."""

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

from scripts.plot_geo_skill import INK, SUB, GRID, MODELS, COLORS, read_table, number

NAMES = {"A": "A   Spectral", "B": "B   Regional", "C": "C   Local"}
BANDS = ("2-6", "7-12", "13-23", "2-23")
LABELS = ("2–6", "7–12", "13–23", "All 2–23")
CHANNELS = (
    "local",
    "second",
    "local_physical",
    "local_learned",
    "second_physical",
    "second_learned",
    "local_conditional",
    "second_conditional",
)
CH_LABELS = (
    "Local branch",
    "Second branch",
    "Local · fixed",
    "Local · learned",
    "Second · fixed",
    "Second · learned",
    "Local · residual",
    "Second · residual",
)


def title(fig, heading, strapline):
    fig.text(0.035, 0.94, heading, fontsize=18, color=INK, weight="bold")
    fig.text(0.035, 0.889, strapline, fontsize=10.5, color=SUB)


def prepare(ax, axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(color=GRID, labelcolor=SUB)
    ax.grid(True, axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def finite(row, k):
    z = number(row, k)
    if not np.isfinite(z):
        raise ValueError("Expected finite RMSE diagnostics")
    return z


def forest(bands):
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.969, top=0.745, bottom=0.158, wspace=0.09)
    title(
        fig,
        "Do the two branches improve prediction?",
        "SODA development, 1950–1972    /    Positive ΔRMSE means that shifting the branch increased forecast error.",
    )
    items = [
        Line2D([], [], marker="o", color=INK, lw=2, ms=5, label="Whole branch"),
        Line2D(
            [], [], marker="D", mfc="white", color=SUB, lw=1.1, ms=4, label="Residual after conditioning"
        ),
        Line2D(
            [], [], color="#9DAEBA", lw=0.9, marker="|", ms=6, label="Bonferroni interval for whole branch"
        ),
    ]
    fig.legend(
        handles=items,
        loc="center left",
        bbox_to_anchor=(0.027, 0.841),
        frameon=False,
        ncol=3,
        fontsize=9.5,
        handlelength=2.4,
    )
    ticks = [i * 4.65 + j for i in range(3) for j in range(4)]
    for col, kind in enumerate(("local", "second")):
        ax = axes[col]
        prepare(ax)
        ax.set_title(
            ("a    Common local branch", "b    Architecture-specific second branch")[col],
            loc="left",
            fontsize=12,
            pad=10,
            weight="bold",
            color=INK,
        )
        ax.axvline(0, color=INK, linewidth=1.05, zorder=1)
        ax.set_ylim(ticks[-1] + 0.67, -0.73)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{m}   /   {lab}" for m in MODELS for lab in LABELS], fontsize=9)
        for sep in (3.82, 8.47):
            ax.axhline(sep, color=GRID, lw=1.0)
        for i, m in enumerate(MODELS):
            for j, b in enumerate(BANDS):
                y = ticks[i * 4 + j]
                for alt in (0, 1):
                    path = kind + ("_conditional" if alt else "")
                    rec = bands[m, path, b]
                    mid = finite(rec, "delta_rmse")
                    lo, hi = [finite(rec, "delta_rmse_" + k) for k in ("lo", "hi")]
                    if lo > hi:
                        raise ValueError("Reversed interval")
                    yy = y + (2 * alt - 1) * 0.17
                    if not alt:
                        b0, b1 = [finite(rec, "delta_rmse_bonferroni_" + k) for k in ("lo", "hi")]
                        if not b0 <= lo <= hi <= b1:
                            raise ValueError("Inconsistent multiplicity interval")
                        ax.plot(
                            [b0, b1],
                            [yy, yy],
                            marker="|",
                            markersize=6,
                            color="#98A9B5",
                            linestyle="-",
                            lw=0.9,
                            zorder=2,
                        )
                    ax.plot([lo, hi], [yy, yy], color=COLORS[m], lw=1.2 if alt else 2.8, zorder=3)
                    ax.plot(
                        mid,
                        yy,
                        marker="D" if alt else "o",
                        ms=4.3 if alt else 5.7,
                        mec=COLORS[m],
                        mfc="white" if alt else COLORS[m],
                        ls="none",
                        zorder=4,
                    )
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.set_xlabel("Shifted − normal RMSE (°C)", color=SUB)
    axes[0].set_ylabel("Model and lead (months)", labelpad=8, color=SUB)
    fig.text(
        0.035,
        0.057,
        "Coloured bars show paired 95% year-block intervals. Thin capped bars adjust for 24 whole-branch comparisons.",
        color=SUB,
        fontsize=9.3,
    )
    fig.text(
        0.035,
        0.027,
        "Residual shifts keep the part predicted from the other branch. Scores are averaged over four shifts, never over the shifted forecasts.",
        color=SUB,
        fontsize=9.3,
    )
    return fig


def channels(bands):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.2), sharey=True)
    fig.subplots_adjust(left=0.157, right=0.975, top=0.765, bottom=0.185, wspace=0.084)
    title(
        fig,
        "Fixed temperature fields and learned features",
        "Change in RMSE (°C) after a cyclic shift    /    Higher values indicate greater loss of forecast skill.",
    )
    data = np.array(
        [[[finite(bands[m, k, b], "delta_rmse") for b in BANDS] for k in CHANNELS] for m in MODELS]
    )
    # Each cell is explicitly annotated; there is no clipping of extreme values.
    limit = max(0.0001, float(np.max(abs(data))))
    cmap = LinearSegmentedColormap.from_list("signed_effect", ["#9F3F17", "#FFFEF8", "#026358"])
    for i, m in enumerate(MODELS):
        ax = axes[i]
        ax.set_title(NAMES[m], loc="left", weight="bold", color=COLORS[m], pad=9, fontsize=12)
        im = ax.imshow(
            data[i],
            origin="upper",
            aspect="auto",
            vmin=-limit,
            vmax=limit,
            cmap=cmap,
            interpolation="nearest",
        )
        ax.set_xticks(range(4))
        ax.set_xticklabels(LABELS, fontsize=9)
        ax.set_yticks(range(8))
        ax.set_yticklabels(CH_LABELS, fontsize=9.3)
        ax.tick_params(axis="both", colors=SUB, length=0, pad=7)
        ax.set_xlabel("Lead (months)", color=SUB)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row in (1.5, 3.5, 5.5):
            ax.axhline(row, lw=1, color="#A0B2B8")
        for k, j in np.ndindex(8, 4):
            v = data[i, k, j]
            txt = f"{v:+.4f}" if abs(v) >= 0.00005 else ("0" if v == 0 else ("+ε" if v > 0 else "−ε"))
            ax.text(
                j,
                k,
                txt.replace("-", "−"),
                ha="center",
                va="center",
                fontsize=9.4,
                color="white" if abs(v) > 0.58 * limit else INK,
                weight="bold" if j == 3 else "normal",
            )
    fig.text(
        0.035,
        0.043,
        "Positive values show lost skill (teal). Negative values show lower error (brown).  ε denotes a nonzero magnitude below 0.00005 °C.",
        fontsize=9.1,
        color=SUB,
    )
    return fig


def stopping(inner):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.7))
    fig.subplots_adjust(left=0.074, right=0.98, bottom=0.20, top=0.705, wspace=0.245)
    title(
        fig,
        "Which settings survived inner validation?",
        "SODA   /   Fit 1875–1924, validation 1930–1944    /    The last 23 years are excluded from selection.",
    )
    entries = [("Fit", SUB, ":"), ("Validation", INK, "-")]
    handles = [Line2D([0], [0], color=col, lw=1.8, ls=ls, label=lab) for lab, col, ls in entries]
    handles.extend([Line2D([], [], color=COLORS[m], lw=1.8, label=m) for m in MODELS])
    handles.append(Line2D([], [], color=INK, ms=8, marker="o", mfc="none", ls="none", label="Selected"))
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.028, 0.82),
        ncol=6,
        frameon=False,
        fontsize=9.3,
    )
    settings = (("1", "source"), ("1", "ridge"), ("4", "source"), ("4", "ridge"))
    for i, b in enumerate(BANDS[:3]):
        ax = axes[i]
        prepare(ax, "y")
        ax.set_title(
            chr(97 + i) + "    " + LABELS[i] + " months", loc="left", fontsize=12, weight="bold", color=INK
        )
        for j, m in enumerate(MODELS):
            rows = [inner[m, b, k, t] for k, t in settings]
            sel = [q for q, r in enumerate(rows) if r["selected"] == "1"]
            if len(sel) != 1 or rows[sel[0]]["eligible"] != "1":
                raise ValueError("Unexpected inner decision")
            x = np.arange(4) + (j - 1) * 0.055
            for field, ls in (("mean_fit_rmse", ":"), ("rmse", "-")):
                y = [finite(r, field) for r in rows]
                ax.plot(x, y, color=COLORS[m], ls=ls, lw=1.4, marker=".", ms=5)
            ax.scatter(
                [x[sel[0]]], [y[sel[0]]], s=76, edgecolors=COLORS[m], facecolors="none", lw=1.4, zorder=5
            )
        ax.axvline(1.5, color=GRID, lw=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["1\nSource", "1\nRidge", "4\nSource", "4\nRidge"], fontsize=9)
        ax.set_xlim(-0.32, 3.32)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylabel("Mean cell RMSE (°C)", color=SUB)
    fig.text(
        0.035,
        0.035,
        "Columns pair CMIP5 training epochs with readout adaptation. Fit and validation span different years. Each lead band has its own vertical scale.",
        fontsize=9.3,
        color=SUB,
    )
    return fig


def run(root, out):
    root, out = Path(root), Path(out)
    if out.is_symlink():
        raise ValueError("Linked output")
    inner = read_table(root / "inner.csv", ("model", "band", "pre_epoch", "mode"))
    bands = read_table(root / "scores" / "branch_effects.csv", ("model", "path", "band"))
    names = ("branches", "channels", "selection")
    if any(
        (out / (n + "." + e)).exists() or (out / (n + "." + e)).is_symlink()
        for n in names
        for e in ("png", "svg")
    ):
        raise FileExistsError("Chart already exists")
    out.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.7,
            "svg.fonttype": "path",
            "svg.hashsalt": "geo-soda-20261228",
        }
    ):
        for name, fn, rows in zip(names, (forest, channels, stopping), (bands, bands, inner)):
            fig = fn(rows)
            try:
                for ext in ("png", "svg"):
                    path = out / (name + "." + ext)
                    with path.open("xb") as fd:
                        fig.savefig(
                            fd,
                            format=ext,
                            dpi=170,
                            metadata={"Date": None} if ext == "svg" else {"Software": "Matplotlib"},
                        )
                    if path.stat().st_size >= 2 * 1024 * 1024:
                        raise ValueError("Oversized figure")
            finally:
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)


if __name__ == "__main__":
    main()
