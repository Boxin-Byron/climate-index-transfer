"""Two-panel horizontal forest plot for DJF Niño3.4 paired RMSE summaries."""

import argparse
import csv
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Interval = Tuple[float, float, float]
TOP_SPECS = (
    ("cnn_lstm_post", "CNN + LSTM"), ("cnn_transformer_post", "CNN + Transformer"),
    ("unet_lstm_post", "U-Net + LSTM"), ("unet_transformer_post", "U-Net + Transformer"),
    ("fno_lstm_post", "FNO + LSTM"), ("fno_transformer_post", "FNO + Transformer"),
)
TOP_Y, BOT_Y = (0.0, 1.0, 2.35, 3.35, 4.7, 5.7), (0.0, 1.0, 2.0, 3.0)
BACKBONES = (
    ("midterm_cnn", "Midterm CNN", -0.16, "#0072B2", "o"),
    ("factorial_ens", "Factorial ensemble", 0.16, "#D55E00", "s"),
)
AUX_SPECS = (
    ("B1_soi", "SOI"), ("B2_slp", "SLP gradient"),
    ("B3_olr_boxes", "OLR boxes"), ("B3_olr_index", "OLR index"),
)


def _read_rows(path: Path, req_cols: Sequence[str]) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing summary CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not set(req_cols).issubset(reader.fieldnames):
            raise ValueError(f"{path.name}: missing required columns {list(req_cols)}")
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise ValueError(f"{path.name}: malformed CSV row")
    return rows


def _strict_int(raw: str, ctx: str, field: str) -> int:
    if not re.fullmatch(r"[+-]?[0-9]+", raw.strip()):
        raise ValueError(f"{ctx}: invalid integer {field}={raw!r}")
    return int(raw.strip())


def _interval(row: Dict[str, str], cols: Tuple[str, str, str], ctx: str) -> Interval:
    delta, lo, hi = (float(row[c]) if row[c].strip() else math.nan for c in cols)
    if not (math.isfinite(delta) and math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{ctx}: missing or non-finite value in {cols}")
    if lo > delta or delta > hi:
        raise ValueError(f"{ctx}: invalid CI [{lo}, {hi}] for delta={delta}")
    return delta, lo, hi


def load_top_panel(csv_path: Path) -> List[Interval]:
    cols = ("comparison_group", "a", "b", "block_years", "n_years", "delta_rmse_C", "rmse_ci_low", "rmse_ci_high")
    expected, found = {k for k, _ in TOP_SPECS}, {}
    for row in _read_rows(csv_path, cols):
        key = row["a"].strip()
        if row["comparison_group"].strip() != "vs_midterm_post" or row["b"].strip() != "midterm_cnn_post" or key not in expected:
            continue
        ctx = f"{csv_path.name}:{key}"
        if _strict_int(row["block_years"], ctx, "block_years") != 3:
            continue
        if _strict_int(row["n_years"], ctx, "n_years") != 34 or key in found:
            raise ValueError(f"{ctx}: invalid n_years or duplicate entry")
        found[key] = _interval(row, ("delta_rmse_C", "rmse_ci_low", "rmse_ci_high"), ctx)
    if len(found) != len(TOP_SPECS):
        raise ValueError(f"{csv_path.name}: missing entries {[k for k, _ in TOP_SPECS if k not in found]}")
    return [found[k] for k, _ in TOP_SPECS]


def load_bottom_panel(csv_path: Path) -> Dict[str, List[Interval]]:
    cols = ("backbone", "experiment", "baseline", "n_test", "rmse_diff", "rmse_ci95_low", "rmse_ci95_high")
    bb_keys, aux_keys = {b for b, *_ in BACKBONES}, {k for k, _ in AUX_SPECS}
    found: Dict[Tuple[str, str], Interval] = {}
    for row in _read_rows(csv_path, cols):
        bb, exp = row["backbone"].strip(), row["experiment"].strip()
        if row["baseline"].strip() != "B0_cal" or bb not in bb_keys or exp not in aux_keys:
            continue
        ctx = f"{csv_path.name}:{bb}/{exp}"
        if _strict_int(row["n_test"], ctx, "n_test") != 18 or (bb, exp) in found:
            raise ValueError(f"{ctx}: invalid n_test or duplicate entry")
        found[(bb, exp)] = _interval(row, ("rmse_diff", "rmse_ci95_low", "rmse_ci95_high"), ctx)
    if len(found) != len(BACKBONES) * len(AUX_SPECS):
        raise ValueError(f"{csv_path.name}: missing entries {[(b, e) for b, *_ in BACKBONES for e, _ in AUX_SPECS if (b, e) not in found]}")
    return {b: [found[(b, e)] for e, _ in AUX_SPECS] for b, *_ in BACKBONES}


def _draw_bars(ax: plt.Axes, ys: Sequence[float], ivs: Sequence[Interval], fmt: str, color: str, label: Optional[str] = None) -> None:
    xerr = [[d - lo for d, lo, _ in ivs], [hi - d for d, _, hi in ivs]]
    ax.errorbar([d for d, _, _ in ivs], ys, xerr=xerr, fmt=fmt, color=color, ecolor=color, elinewidth=1.6, capsize=3.0, capthick=1.2, markersize=5.5, label=label, zorder=3)


def _style_panel(ax: plt.Axes, ys: Sequence[float], labels: Sequence[str], ylim: Tuple[float, float], ivs: Sequence[Interval], title: str, xlabel: str, seps: Sequence[float], pad: float) -> None:
    lo, hi = min(0.0, *(iv[1] for iv in ivs)), max(0.0, *(iv[2] for iv in ivs))
    xlim = (-0.1, 0.1) if hi == lo else (lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
    for y in seps:
        ax.axhline(y, color="#E2E2E2", linewidth=0.8, zorder=0)
    ax.axvline(0.0, color="#4D4D4D", linestyle="--", linewidth=1.0, zorder=1)
    ax.set(yticks=ys, ylim=ylim, xlim=xlim, xlabel=xlabel, axisbelow=True)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", pad=pad)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_comparison(scores_dir: Path, aux_dir: Path, out_path: Path) -> Path:
    top_iv, bot_iv = load_top_panel(scores_dir / "paired_comparisons.csv"), load_bottom_panel(aux_dir / "paired.csv")
    with plt.rc_context({"font.size": 10.0, "axes.titlesize": 10.5, "axes.labelsize": 10.0, "xtick.labelsize": 9.5, "ytick.labelsize": 9.8, "legend.fontsize": 9.5}):
        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.4, 7.2), gridspec_kw={"height_ratios": [1.35, 1.0]})
        try:
            fig.subplots_adjust(left=0.23, right=0.97, top=0.88, bottom=0.14, hspace=0.58)
            _draw_bars(ax_top, TOP_Y, top_iv, "o", "#2B4C7E")
            _style_panel(ax_top, TOP_Y, [lbl for _, lbl in TOP_SPECS], (-0.65, 6.35), top_iv, "(a) Ocean architectures vs. midterm CNN (DJF 1984\u20132017, n = 34)", "\u0394RMSE (\u00b0C) vs. midterm CNN  (positive = worse)", (1.675, 4.025), 8)
            for bb, label, offset, color, marker in BACKBONES:
                _draw_bars(ax_bot, [y + offset for y in BOT_Y], bot_iv[bb], marker, color, label=label)
            _style_panel(ax_bot, BOT_Y, [lbl for _, lbl in AUX_SPECS], (-0.6, 3.6), [iv for bb, *_ in BACKBONES for iv in bot_iv[bb]], "(b) Single atmospheric/satellite sources vs. B0_cal (DJF 2000\u20132017, n = 18)", "\u0394RMSE (\u00b0C) vs. calibrated ocean-only B0_cal  (positive = worse)", (0.5, 1.5, 2.5), 28)
            ax_bot.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), borderaxespad=0.15, ncol=2, frameon=False)
            fig.suptitle("DJF Ni\u00f1o3.4 Paired RMSE Differences (Lead 7 Months)", y=0.965, fontsize=12.0)
            fig.text(0.5, 0.018, "Points and bars show paired RMSE differences (\u00b0C) and 95% intervals from 3-year paired block bootstrap.\nPositive values indicate worse RMSE. DJF indexed by start month (Dec): 1984\u20132017 (n = 34) vs. 2000\u20132017 (n = 18).", ha="center", va="bottom", fontsize=8.8, color="#333333")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=300, metadata={"Software": None})
        finally:
            plt.close(fig)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plot two-panel DJF Ni\u00f1o3.4 paired RMSE comparison.")
    for flag, default in (("--scores", "results/nino34/winter"), ("--aux", "results/nino34/atmosphere"), ("--out", "results/nino34/comparison.png")):
        parser.add_argument(flag, type=Path, default=Path(default))
    args = parser.parse_args(argv)
    plot_comparison(args.scores, args.aux, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
