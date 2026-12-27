"""Plot aggregate mechanism contrasts and ensemble-size diagnostics."""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "memory-mechanisms-v1",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
COLORS = ("#0072B2", "#D55E00")


def table(path, keys, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(keys + fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} missing columns {sorted(missing)}")
        result = {}
        for row in reader:
            key = tuple(row[k] for k in keys)
            if key in result:
                raise ValueError(f"{path} duplicate {key}")
            result[key] = row
    return result


def val(row, field):
    return float(row[field]) if row[field].strip() else np.nan


def interval(ax, row, y, fields, color, marker):
    x, low, high = [val(row, k) for k in fields]
    if np.isfinite([low, high]).all():
        ax.plot([low, high], [y, y], color=color, lw=1.4)
    if np.isfinite(x):
        ax.plot(x, y, marker=marker, color=color, markersize=5)


def mechanisms(root):
    projection = table(
        root / "previous_projection/differences.csv",
        ["band", "quarter", "contrast", "metric"],
        ["difference", "lower_95", "upper_95"],
    )
    contrast = table(
        root / "contrasts/estimates.csv", ["contrast", "group", "metric"], ["delta", "ci_low", "ci_high"]
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.5))
    for j, (pair, band) in enumerate((("B-Ham", "8-19"), ("C-B", "13-23"))):
        ax = axes[0, j]
        for i, metric in enumerate(("r", "r_state", "r_residual")):
            for z, (q, color, mark) in enumerate((("ALL", COLORS[0], "o"), ("JAS", COLORS[1], "s"))):
                interval(
                    ax,
                    projection[(band, q, pair, metric)],
                    i + (z - 0.5) * 0.22,
                    ("difference", "lower_95", "upper_95"),
                    color,
                    mark,
                )
        ax.set_yticks(range(3), ("Total", "S₀ and H projection", "Residual"))
        ax.set_title(f"({'a' if j == 0 else 'b'}) {pair.replace('-', ' − ')}   {band} months", loc="left")
        ax.invert_yaxis()
    labels = ("Flatten writeback", "Remove writeback", "Static routing", "B0 − B", "BU − B", "C2 − C")
    keys = ("B_flatwrite - B_base", "B_nowrite - B_base", "B_static - B_base", "B0 - B", "BU - B", "C2 - C")
    for j, band in enumerate(("8-19", "13-23")):
        ax = axes[1, j]
        for i, key in enumerate(keys):
            interval(
                ax,
                contrast[(key, band, "r")],
                i,
                ("delta", "ci_low", "ci_high"),
                COLORS[i >= 3],
                "o" if i < 3 else "s",
            )
        ax.set_yticks(range(6), labels)
        ax.invert_yaxis()
        ax.set_title(f"({'c' if j == 0 else 'd'}) {band} months", loc="left")
    for ax in axes.flat:
        ax.axvline(0, color="#555555", lw=0.7)
        ax.set_xlabel("Δr")
    fig.suptitle("Physical mechanisms and forecast differences", y=0.98, fontsize=12)
    fig.text(0.5, 0.925, "● All start months    ■ Last input month Jul–Sep", ha="center", fontsize=9)
    fig.text(
        0.5,
        0.055,
        "Bottom panels   Blue circles frozen interventions   Orange squares retrained controls\nPositive Δr favors the first term   Lines show paired 95% intervals from synchronized year blocks",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.17, top=0.85, wspace=0.5, hspace=0.58)
    return fig


def ensembles(root):
    sizes = table(root / "member_scores/sizes.csv", ["model", "band", "k", "metric"], ["mean", "n_groups"])
    groups = table(
        root / "member_scores/groups.csv",
        ["pair", "band", "group"],
        ["delta_r", "delta_rmse", "seed_start", "seed_end"],
    )
    comparisons = table(
        root / "member_scores/comparisons.csv", ["model", "reference", "band"], ["delta_r", "delta_rmse"]
    )
    bands = table(root / "previous_scores/bands.csv", ["model", "band"], ["r"])
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.5))
    for j, band in enumerate(("8-19", "13-23")):
        ax = axes[0, j]
        for i, model in enumerate(("B", "C")):
            rows = [sizes[(model, band, str(k), "r")] for k in (1, 5, 10, 20, 40)]
            ax.plot(
                (1, 5, 10, 20, 40),
                [val(r, "mean") for r in rows],
                color=COLORS[i],
                marker=("o", "s")[i],
                label=model,
            )
        ax.axhline(val(bands[("Ham", band)], "r"), color="#555555", ls="--", label="Ham")
        ax.set(xlabel="Members per group", ylabel="Correlation r", xticks=(1, 5, 10, 20, 40))
        ax.set_title(f"({'a' if j == 0 else 'b'}) {band} months", loc="left")
        pair = ("B-Ham", "C-B")[j]
        model, ref = (("B40", "Ham"), ("C40", "B40"))[j]
        ax = axes[1, j]
        for g in range(1, 9):
            row = groups[(pair, band, str(g))]
            original = row["seed_start"] == "42" and row["seed_end"] == "46"
            x, y = val(row, "delta_r"), val(row, "delta_rmse")
            if np.isfinite([x, y]).all():
                ax.scatter(
                    x,
                    y,
                    marker="s" if original else "o",
                    c=COLORS[1] if original else COLORS[0],
                    s=50 if original else 32,
                )
                ax.annotate(str(g), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        r = comparisons[(model, ref, band)]
        ax.scatter(val(r, "delta_r"), val(r, "delta_rmse"), marker="D", c="#222222", s=45)
        ax.axhline(0, color="#555555", lw=0.7)
        ax.axvline(0, color="#555555", lw=0.7)
        ax.set(xlabel="Δr", ylabel="ΔRMSE (°C)")
        ax.set_title(f"({'c' if j == 0 else 'd'}) {pair.replace('-', ' − ')}   {band} months", loc="left")
    fig.suptitle("Ensemble size and initialization differences", y=0.98, fontsize=12)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
    )
    counts = ", ".join(sizes[("B", "8-19", str(k), "r")]["n_groups"] for k in (1, 5, 10, 20, 40))
    fig.text(
        0.5,
        0.045,
        f"Group counts for 1, 5, 10, 20 and 40 members are {counts}\nCircles show five-member groups   Square marks seeds 42–46   Diamond marks all 40 members\nHigher Δr and lower ΔRMSE favor the first term   Group spread is not a year confidence interval",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.1, right=0.96, bottom=0.22, top=0.84, wspace=0.35, hspace=0.6)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    figs = (mechanisms(args.root), ensembles(args.root))
    args.out.mkdir(exist_ok=False)
    for name, fig in zip(("mechanisms", "ensembles"), figs):
        fig.savefig(args.out / (name + ".png"), dpi=220, facecolor="white")
        fig.savefig(args.out / (name + ".svg"), metadata={"Date": None}, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
