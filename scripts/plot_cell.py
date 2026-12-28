"""Render English figures from public aggregate CSVs only."""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("A", "B", "C", "Hu", "Ham")
COLORS = dict(A="#0072B2", B="#D55E00", C="#009E73", Hu="#CC79A7", Ham="#333333")
SEASONS = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")


def read(root, name):
    p = root / name
    if p.is_symlink() or not p.is_file():
        raise ValueError("Missing or linked public table: " + name)
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else float("nan")


def selected(rows, **query):
    found = [r for r in rows if all(r.get(k) == str(v) for k, v in query.items())]
    if len(found) != 1:
        raise ValueError("Expected one public summary row: " + str(query))
    return found[0]


def development(summary, pre):
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    values = np.array([number(r, "ensemble_rmse") for r in summary if r["model"] in MODELS[:3]])
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError("No finite development scores")
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        pad = max(abs(lo) * 1e-6, 1e-6)
        lo -= pad
        hi += pad
    for i, model in enumerate(MODELS[:3]):
        rows = [r for r in summary if r["model"] == model]
        pres = sorted({int(r["pre_epoch"]) for r in rows})
        fts = sorted({int(r["ft_epoch"]) for r in rows})
        chosen = [r for r in rows if r["selected"] == "1"]
        if len(chosen) != 1 or not pres or not fts:
            raise ValueError("Invalid development selection")
        z = np.array(
            [[number(selected(rows, pre_epoch=p, ft_epoch=f), "ensemble_rmse") for f in fts] for p in pres]
        )
        ax = axes[i, 0]
        im = ax.imshow(z, aspect="auto", cmap="viridis_r", vmin=lo, vmax=hi)
        ax.set_xticks(range(len(fts)))
        ax.set_xticklabels(fts)
        ax.set_yticks(range(len(pres)))
        ax.set_yticklabels(pres)
        ax.plot(
            fts.index(int(chosen[0]["ft_epoch"])),
            pres.index(int(chosen[0]["pre_epoch"])),
            marker="*",
            ms=13,
            color="red",
            markeredgecolor="white",
        )
        ax.set(
            xlabel="SODA transfer epochs",
            ylabel="CMIP5 epochs",
            title=model + " | ensemble validation RMSE (°C)",
        )
        fig.colorbar(im, ax=ax, fraction=0.05)
        p = int(chosen[0]["pre_epoch"])
        ax = axes[i, 1]
        for field, label, style in [
            ("mean_fit_rmse", "Fit, mean member", "--"),
            ("mean_seed_val_rmse", "Validation, mean member", "-"),
            ("ensemble_rmse", "Validation, ensemble", ":"),
        ]:
            ax.plot(
                fts,
                [number(selected(rows, pre_epoch=p, ft_epoch=f), field) for f in fts],
                style,
                marker="o",
                ms=3,
                label=label,
            )
        ax.axvline(int(chosen[0]["ft_epoch"]), color="0.5", lw=0.8)
        ax.set(xlabel="Transfer epochs", ylabel="RMSE (°C)", title="Selected pretraining %d epochs" % p)
        if i == 0:
            ax.legend(fontsize=7)
        curve = sorted([r for r in pre if r["model"] == model], key=lambda r: int(r["pre_epoch"]))
        if not curve:
            raise ValueError("Missing pretraining curve")
        axes[i, 2].plot(
            [int(r["pre_epoch"]) for r in curve],
            [number(r, "mean_cmip_mse") for r in curve],
            color=COLORS[model],
        )
        axes[i, 2].set(xlabel="CMIP5 epochs", ylabel="Mean training MSE (°C²)", title="Pretraining")
    return fig


def lead_season(leads, seasons):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for j, (rows, key, xs) in enumerate(((leads, "lead", range(2, 24)), (seasons, "season", range(1, 13)))):
        for i, metric in enumerate(("r", "rmse")):
            ax = axes[i, j]
            for model in MODELS:
                ax.plot(
                    list(xs),
                    [number(selected(rows, model=model, **{key: x}), metric) for x in xs],
                    label=model,
                    color=COLORS[model],
                    lw=1.7,
                    linestyle="--" if model in ("Hu", "Ham") else "-",
                )
            ax.set(
                xlabel="Lead (months)" if j == 0 else "Target season",
                ylabel="Correlation r" if i == 0 else "RMSE (°C)",
            )
            if j:
                ax.set_xticks(list(xs))
                ax.set_xticklabels(SEASONS, rotation=45, ha="right", fontsize=8)
    axes[0, 0].legend(ncol=5, fontsize=8)
    fig.suptitle("A–C independent cell models | Hu and Ham reference models")
    return fig


def cells_figure(cells, coverage):
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), constrained_layout=True)
    maps = []
    for model in MODELS[:3]:
        dr = np.full((12, 22), np.nan)
        de = dr.copy()
        for season in range(1, 13):
            for lead in range(2, 24):
                a = selected(cells, model=model, season=season, lead=lead)
                b = selected(cells, model="Ham", season=season, lead=lead)
                dr[season - 1, lead - 2] = number(a, "r") - number(b, "r")
                de[season - 1, lead - 2] = number(a, "rmse") - number(b, "rmse")
        win = np.isfinite(dr) & np.isfinite(de) & (dr > 0) & (de < 0)
        cov = selected(coverage, model=model, reference="Ham", band="2-23")
        if int(cov["cell_wins"]) != int(win.sum()) or int(cov["cell_total"]) != 264:
            raise ValueError("Coverage disagrees with cells")
        maps.append((dr, de, win, cov))
    limits = []
    for j in range(2):
        values = np.concatenate([row[j][np.isfinite(row[j])] for row in maps])
        limits.append(max(float(np.max(np.abs(values))) if values.size else 0, 1e-12))
    for i, model in enumerate(MODELS[:3]):
        dr, de, win, cov = maps[i]
        for j, (data, label) in enumerate(((dr, "Δr"), (de, "ΔRMSE (°C)"))):
            ax = axes[i, j]
            im = ax.imshow(
                data,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r" if j == 0 else "RdBu",
                vmin=-limits[j],
                vmax=limits[j],
            )
            ys, xs = np.where(win)
            ax.scatter(xs, ys, s=4, c="black", marker=".")
            ax.set_yticks(range(12))
            ax.set_yticklabels(SEASONS, fontsize=7)
            ax.set_xticks([0, 4, 9, 14, 19, 21])
            ax.set_xticklabels([2, 6, 11, 16, 21, 23])
            ax.set(
                xlabel="Lead (months)",
                title="%s vs Ham | %s | dual wins %s/264" % (model, label, cov["cell_wins"]),
            )
            fig.colorbar(im, ax=ax, fraction=0.035)
    fig.suptitle("Black dots indicate higher r and lower RMSE | red indicates improvement")
    return fig


def evolution(evo, skills):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), constrained_layout=True)
    groups = [(6, "8-19"), (6, "13-23"), (12, "14-23")]
    for model in MODELS:
        rr = [selected(evo, model=model, gap_months=g, band=b) for g, b in groups]
        for i, field in enumerate(("change_r", "change_rmse", "change_sd_ratio")):
            axes[i].plot(
                range(3),
                [number(r, field) for r in rr],
                marker="o",
                color=COLORS[model],
                label=model,
                linestyle="--" if model in ("Hu", "Ham") else "-",
            )
    for ax, label in zip(
        axes, ("Change correlation r", "Change RMSE (°C)", "Change SD ratio (forecast / observed)")
    ):
        ax.set_xticks(range(3))
        ax.set_xticklabels(["6 / 8–19", "6 / 13–23", "12 / 14–23"], rotation=25, ha="right")
        ax.set_ylabel(label)
        ax.set_xlabel("Gap / later lead band (months)")
    for model in MODELS:
        axes[3].plot(
            range(2, 24),
            [
                number(selected(skills, model=model, scope="lead", group=lead), "sd_ratio")
                for lead in range(2, 24)
            ],
            color=COLORS[model],
            linestyle="--" if model in ("Hu", "Ham") else "-",
        )
    axes[3].set(xlabel="Lead (months)", ylabel="Forecast SD / observed SD")
    axes[2].axhline(1, color="0.5", lw=0.7)
    axes[3].axhline(1, color="0.5", lw=0.7)
    axes[0].legend(ncol=5, fontsize=7)
    fig.suptitle("Same-issue target evolution and single-target amplitude")
    return fig


def run(root, out):
    root, out = Path(root), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    data = {
        name: read(root, name)
        for name in (
            "dev_summary.csv",
            "dev_pretrain.csv",
            "scores/cells.csv",
            "scores/leads.csv",
            "scores/seasons.csv",
            "scores/coverage.csv",
            "details/evolution.csv",
            "details/skills.csv",
        )
    }
    matplotlib.rcParams.update(
        {"svg.fonttype": "path", "svg.hashsalt": "ocean-cell-figures", "font.size": 9}
    )
    figs = [
        development(data["dev_summary.csv"], data["dev_pretrain.csv"]),
        lead_season(data["scores/leads.csv"], data["scores/seasons.csv"]),
        cells_figure(data["scores/cells.csv"], data["scores/coverage.csv"]),
        evolution(data["details/evolution.csv"], data["details/skills.csv"]),
    ]
    out.mkdir(parents=True, exist_ok=False)
    for name, fig in zip(("development", "lead_season", "cells", "evolution"), figs):
        for ext in ("png", "svg"):
            path = out / (name + "." + ext)
            fig.savefig(
                path, dpi=150, metadata={"Date": None} if ext == "svg" else {"Software": "Matplotlib"}
            )
            if path.stat().st_size >= 2 * 1024 * 1024:
                raise ValueError("Figure exceeds 2 MiB: " + path.name)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.root, a.out)


if __name__ == "__main__":
    main()
