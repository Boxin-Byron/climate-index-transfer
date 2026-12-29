"""Reconstruct the cross-period mean shifts from the signed public response table."""

import argparse
from pathlib import Path

import numpy as np
from scripts.plot_geo_skill import INK, SUB, GRID, COLORS, MODELS, prepare, read_table, plt
from scripts.plot_rank import WIDTHS, header, values, matplotlib
from scripts.plot_rank_origin import PERIODS


def figure(rows):
    labels = [m + w for m in MODELS for w in WIDTHS]
    data = np.array(
        [
            [
                values(rows[p, m, w, "13-23", "0"], "truth", "full", "null", "sst", "t300")
                for m in MODELS
                for w in WIDTHS
            ]
            for p in PERIODS
        ]
    )
    if (
        not np.allclose(data[:, :, 0], data[:, :1, 0], rtol=0, atol=1e-10)
        or not np.allclose(data[:, :, 1], data[:, :, 2:].sum(-1), rtol=0, atol=1e-10)
        or np.ptp(data[:, :, 2], axis=0).max() > 1e-5
    ):
        raise ValueError("Inconsistent targets, components or frozen zero response")
    shift = data[2] - data[1]
    if not np.allclose(shift[:, 1], shift[:, 3:].sum(-1), atol=1e-5, rtol=0) or np.any(shift[:, 3:] < 0):
        raise ValueError("Chart expects two nonnegative contributions to the observed forecast shift")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 6))
    fig.subplots_adjust(left=0.074, right=0.96, bottom=0.195, top=0.71, wspace=0.28)
    header(
        fig,
        "A shift in the forecast mean across SODA periods",
        "Niño3.4    /    Leads 13–23 months    /    132 cells per model    /    Descriptive development diagnostics",
    )
    a.set_title(
        "Period means for the primary readout", loc="left", color=INK, weight="bold", pad=38, size=12
    )
    x = np.arange(3)
    prepare(a)
    a.axhline(0, color=SUB, lw=1.0)
    for i, (model, y, color) in enumerate(
        [("Target", data[:, 0, 0], INK)]
        + [(m + "4", data[:, j * 3 + 1, 1], COLORS[m]) for j, m in enumerate(MODELS)]
    ):
        a.bar(x + 0.19 * (i - 1.5), y, width=0.175, label=model, color=color)
    a.set_xticks(x)
    a.set_xticklabels([p.replace("-", "–") for p in PERIODS])
    a.set_ylabel("Mean anomaly (°C)", color=INK)
    a.set_xlabel("Target start years", labelpad=9, color=INK)
    a.legend(
        loc="lower left", bbox_to_anchor=(-0.025, 1.0), ncol=4, frameon=False, fontsize=10, labelcolor=INK
    )
    b.set_title("Change from 1930–1944 to 1950–1972", loc="left", color=INK, weight="bold", pad=38, size=12)
    y = np.arange(9)
    b.barh(y, shift[:, 3], 0.68, color="#067B75", label="SSTa term")
    b.barh(y, shift[:, 4], 0.68, left=shift[:, 3], color="#DB9446", label="T300a term")
    b.axvline(shift[0, 0], ls="--", color=INK, lw=1.7, label="Target change")
    for i, x in enumerate(shift[:, 1]):
        b.text(x + 0.004, i, f"{x:+.3f}", ha="left", va="center", color=INK, size=9.5)
    b.set_xlim(min(0.0, shift[0, 0]) - 0.008, shift[:, 1].max() + 0.045)
    b.set_ylim(8.65, -0.65)
    b.set_yticks(y)
    b.set_yticklabels(labels)
    b.grid(axis="x", color=GRID, lw=0.75)
    b.set_axisbelow(True)
    b.tick_params(length=0, labelcolor=SUB, pad=5)
    for spine in b.spines.values():
        spine.set_visible(False)
    b.set_xlabel("Change in mean anomaly (°C)", labelpad=9, color=INK)
    b.legend(
        loc="lower left", bbox_to_anchor=(-0.025, 1.0), ncol=3, frameon=False, fontsize=9.5, labelcolor=INK
    )
    fig.text(
        0.04,
        0.057,
        "The two terms share the interaction equally. The zero-input response is constant for each frozen model.",
        color=SUB,
        size=10,
    )
    fig.text(
        0.04,
        0.019,
        "The split describes model output under a zero-anomaly reference. It cannot establish physical causation.",
        color=SUB,
        size=10,
    )
    return fig


def run(root, out):
    if root.is_symlink() or out.is_symlink():
        raise ValueError("Linked input or output path")
    rows = read_table(root / "offsets.csv", ("period", "model", "width", "band", "month"))
    files = [out / ("offsets." + fmt) for fmt in ("png", "svg")]
    if any(f.exists() or f.is_symlink() for f in files):
        raise FileExistsError("Figure exists")
    out.mkdir(exist_ok=True, parents=True)
    with matplotlib.rc_context({"svg.hashsalt": "ocean-rank-offsets", "font.family": "DejaVu Sans"}):
        fig = figure(rows)
        try:
            for path in files:
                with path.open("xb") as f:
                    fig.savefig(
                        f,
                        format=path.suffix[1:],
                        dpi=160,
                        metadata={"Date": None} if path.suffix == ".svg" else {"Software": "Matplotlib"},
                    )
                if not 0 < path.stat().st_size < 2 * 1024 * 1024:
                    raise ValueError("Invalid output size")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.out)
