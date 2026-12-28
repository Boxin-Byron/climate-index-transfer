"""Plot archived B40/C40 member means against Ham from published cell summaries."""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ocean_memory.plots import SEASONS, heat

LEADS = tuple(range(2, 24))
MODELS = ("B40", "C40")
COLORS = {"B40": "#0072B2", "C40": "#D55E00"}
LINES = {"B40": "-", "C40": "--"}
plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "member-context-v1",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def read(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("{}: missing header".format(path))
        missing = set(required) - set(reader.fieldnames)
        if missing:
            raise ValueError("{}: missing columns {}".format(path, sorted(missing)))
        return list(reader)


def table(rows, keys, metrics, label):
    result = {}
    for row in rows:
        key = tuple(row[k].strip() for k in keys)
        if any(not part for part in key):
            raise ValueError("{}: empty key".format(label))
        if key in result:
            raise ValueError("{}: duplicate row {}".format(label, key))
        values = {}
        for metric in metrics:
            try:
                values[metric] = float(row[metric])
            except (TypeError, ValueError):
                raise ValueError("{}: invalid {} at {}".format(label, metric, key))
            if not np.isfinite(values[metric]):
                raise ValueError("{}: nonfinite {} at {}".format(label, metric, key))
        result[key] = values
    return result


def read_inputs(root):
    root = Path(root)
    ctx_rows = read(root / "member_context" / "cells.csv", ("model", "lead", "season", "r", "rmse"))
    ctx = table(ctx_rows, ("model", "lead", "season"), ("r", "rmse"), "member_context/cells.csv")
    expected_ctx = {
        (model, str(lead), str(season)) for model in MODELS for lead in LEADS for season in range(1, 13)
    }
    if set(ctx) != expected_ctx:
        raise ValueError("member_context/cells.csv must contain exactly the 528 B40/C40 cells")

    score_rows = read(root / "scores" / "cells.csv", ("model", "lead", "season", "r", "rmse"))
    scores = table(score_rows, ("model", "lead", "season"), ("r", "rmse"), "scores/cells.csv")
    ham = {key: value for key, value in scores.items() if key[0] == "Ham"}
    expected_ham = {("Ham", str(lead), str(season)) for lead in LEADS for season in range(1, 13)}
    if set(ham) != expected_ham:
        raise ValueError("scores/cells.csv must contain exactly 264 Ham cells")

    lead_rows = read(root / "member_scores" / "leads.csv", ("model", "lead", "r", "rmse"))
    leads = table(lead_rows, ("model", "lead"), ("r", "rmse"), "member_scores/leads.csv")
    expected_leads = {(model, str(lead)) for model in MODELS + ("Ham",) for lead in LEADS}
    if set(leads) != expected_leads:
        raise ValueError("member_scores/leads.csv must contain exactly B40, C40, and Ham leads 2–23")

    line = {}
    delta_r, delta_rmse, dots = {}, {}, {}
    for model in MODELS:
        line[model] = {
            metric: np.array(
                [leads[(model, str(lead))][metric] - leads[("Ham", str(lead))][metric] for lead in LEADS]
            )
            for metric in ("r", "rmse")
        }
        for metric in ("r", "rmse"):
            cell_means = np.array(
                [
                    np.mean([ctx[(model, str(lead), str(season))][metric] for season in range(1, 13)])
                    for lead in LEADS
                ]
            )
            ham_means = np.array(
                [
                    np.mean([ham[("Ham", str(lead), str(season))][metric] for season in range(1, 13)])
                    for lead in LEADS
                ]
            )
            if not np.allclose(
                cell_means, [leads[(model, str(lead))][metric] for lead in LEADS], rtol=1e-9, atol=1e-10
            ):
                raise ValueError("{} {} leads do not match member_context cell means".format(model, metric))
            if not np.allclose(
                ham_means, [leads[("Ham", str(lead))][metric] for lead in LEADS], rtol=1e-9, atol=1e-10
            ):
                raise ValueError("Ham {} leads do not match scores cell means".format(metric))
        dr = np.array(
            [
                [
                    ctx[(model, str(lead), str(season))]["r"] - ham[("Ham", str(lead), str(season))]["r"]
                    for lead in LEADS
                ]
                for season in range(1, 13)
            ]
        )
        de = np.array(
            [
                [
                    ctx[(model, str(lead), str(season))]["rmse"]
                    - ham[("Ham", str(lead), str(season))]["rmse"]
                    for lead in LEADS
                ]
                for season in range(1, 13)
            ]
        )
        delta_r[model], delta_rmse[model], dots[model] = dr, de, de < 0
    return line, delta_r, delta_rmse, dots


def figure(line, delta_r, dots):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric, ylabel, title in (
        (axes[0, 0], "r", "Δr (higher is better)", "(a) Correlation by lead"),
        (axes[0, 1], "rmse", "ΔRMSE (°C)    Lower is better", "(b) Error by lead"),
    ):
        for model in MODELS:
            ax.plot(
                LEADS,
                line[model][metric],
                color=COLORS[model],
                ls=LINES[model],
                lw=1.8,
                marker="o" if model == "B40" else "s",
                markersize=3.2,
                markevery=1,
                label=model + " − Ham",
            )
        ax.axhline(0, color="#30343b", lw=0.8, zorder=0)
        ax.set(
            title=title,
            xlabel="Forecast lead (months)",
            ylabel=ylabel,
            xlim=(1.7, 23.3),
            xticks=(2, 5, 8, 11, 14, 17, 20, 23),
        )
        ax.grid(axis="y", color="#d9dee5", lw=0.55)
    arrays = [delta_r[model] for model in MODELS]
    finite = np.concatenate([np.abs(a[np.isfinite(a)]) for a in arrays])
    limit = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    images = []
    for ax, model, panel in zip(axes[1], MODELS, ("(c)", "(d)")):
        im = heat(ax, delta_r[model], limit, panel + " " + model + " − Ham", SEASONS, LEADS, dots[model])
        ax.set(xlabel="Forecast lead (months)", ylabel="Target season")
        ax.set_xticks((0, 3, 6, 9, 12, 15, 18, 21), ("2", "5", "8", "11", "14", "17", "20", "23"))
        images.append(im)
    fig.subplots_adjust(left=0.085, right=0.885, bottom=0.15, top=0.84, hspace=0.46, wspace=0.31)
    cb = fig.colorbar(images[-1], cax=fig.add_axes([0.908, 0.15, 0.015, 0.28]))
    cb.set_label("Δr")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=2, frameon=False)
    fig.suptitle(
        "40-member hindcasts against Ham et al. (2019)", y=0.975, fontsize=14, fontweight="semibold"
    )
    fig.text(
        0.5,
        0.039,
        "Post hoc comparison, 1984–2017    /    Differences are measured against the archived Ham ensemble.\n"
        "Red indicates higher correlation. Blue indicates lower correlation. Black dots mark lower RMSE.",
        ha="center",
        fontsize=8.5,
    )
    return fig


def run(root, out):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError("Output already exists: {}".format(out))
    line, delta_r, _delta_rmse, dots = read_inputs(root)
    fig = figure(line, delta_r, dots)
    out.mkdir(parents=True, exist_ok=False)
    try:
        fig.savefig(out / "context.png", dpi=220, facecolor="white")
        fig.savefig(out / "context.svg", facecolor="white", metadata={"Date": None})
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.root, args.out)


if __name__ == "__main__":
    main()
