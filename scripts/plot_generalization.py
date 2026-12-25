"""Generate the 2x2 Niño3.4 generalization diagnostic figure."""

import argparse
from contextlib import suppress
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

EXPECTED_SHA256 = {
    "transfer_curve/bands.csv": "d5f5b7d96d5e7c5360a369507cd1d1ddd213468276d1363a27bdfe2af9f875bd",
    "transfer_curve/paired_leads.csv": "89766ce40a0abe9e729a1e82f16bfc98d87654085ccbc09de2efa6d1ed61a251",
    "memory_probes/lead_summary.csv": "e7a5af49df93a085e546ee201edc84da94695f58034f54961b2bd4a0fd0cbd99",
}
EPOCHS, DECODE_TARGETS = (0, 1, 3, 5, 10, 20), ("T", "H")
LEADS, LEAD_TICKS = tuple(range(2, 24)), [2, 5, 8, 11, 14, 17, 20, 23]
CONTRAST_SPECS = (
    ((10, 0), "net_10_minus_0", "Epoch 10 \u2212 0", "#D55E00", "-", "o", 1.7),
    ((20, 10), "post10_20_minus_10", "Epoch 20 \u2212 10", "#882255", "--", "^", 1.6),
)
FEATURE_SPECS = (
    ("spatial96_ref", "All spatial (96)", "#009E73", "--", "s", 1.55),
    ("spatial32", "Last spatial (32)", "#0072B2", "-", "o", 1.70),
    ("temporal32", "Final temporal (32)", "#1F2D5A", "-.", "^", 1.60),
)
CONTRAST_ROLES, FEATURE_KEYS = {s[0]: s[1] for s in CONTRAST_SPECS}, tuple(s[0] for s in FEATURE_SPECS)
FIG_SIZE, FIG_DPI, OUT_FILENAME = (9.2, 6.2), 250, "generalization.png"
FOOTNOTE_TEXT = (
    "SODA training 1873\u20131946, holdout 1950\u20131972. Shading shows 95% paired block intervals (3 years, 10,000 draws).\n"
    "GODAS 1984\u20132017. Ridge probes reconstruct the latest input from each layer of the fine-tuned model."
)


def _parse_int(raw: str, name: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError("Invalid integer for %s" % name) from exc


def _parse_float(raw: str, name: str) -> float:
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError("Invalid float for %s" % name) from exc
    if not math.isfinite(val):
        raise ValueError("Non-finite float for %s" % name)
    return val


def _check_ints(row: Dict[str, str], expected: Dict[str, int], label: str) -> None:
    for key, target in expected.items():
        if _parse_int(row[key], key) != target:
            raise ValueError("Unexpected %s in %s" % (key, label))


def _iter_csv_rows(text: str, required_cols: Sequence[str], label: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("Invalid CSV header in %s" % label)
    if any(col not in reader.fieldnames for col in required_cols):
        raise ValueError("Missing required columns in %s" % label)
    rows = list(reader)
    if any(None in row or any(row[col] is None for col in required_cols) for row in rows):
        raise ValueError("Malformed row in %s" % label)
    return rows


def verify_and_read_inputs(root: Path) -> Dict[str, str]:
    if not root.is_dir():
        raise FileNotFoundError("Input root directory does not exist")
    texts: Dict[str, str] = {}
    for rel_path, expected in EXPECTED_SHA256.items():
        path = root / rel_path
        if not path.is_file():
            raise FileNotFoundError("Missing required input file %s" % rel_path)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected:
            raise ValueError("SHA-256 mismatch for %s (expected %s, got %s)" % (rel_path, expected, digest))
        try:
            texts[rel_path] = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in %s" % rel_path) from exc
    return texts


def parse_bands_csv(text: str) -> Dict[str, List[float]]:
    cols = ("band", "epoch", "cells", "n_train", "train_rmse", "train_r", "n_val", "val_rmse", "val_r")
    by_epoch: Dict[int, Tuple[float, float]] = {}
    for row in _iter_csv_rows(text, cols, "bands.csv"):
        if row["band"].strip() != "13-23":
            continue
        epoch = _parse_int(row["epoch"], "epoch")
        if epoch not in EPOCHS:
            continue
        if epoch in by_epoch:
            raise ValueError("Duplicate band 13-23 epoch %d" % epoch)
        _check_ints(row, {"cells": 132, "n_train": 74, "n_val": 23}, "bands.csv")
        tr, va = _parse_float(row["train_rmse"], "train_rmse"), _parse_float(row["val_rmse"], "val_rmse")
        if tr < 0.0 or va < 0.0:
            raise ValueError("Negative RMSE in bands.csv")
        by_epoch[epoch] = (tr, va)
    if len(by_epoch) != len(EPOCHS):
        raise ValueError("Incomplete epochs in bands.csv")
    return {"train_rmse": [by_epoch[ep][0] for ep in EPOCHS], "val_rmse": [by_epoch[ep][1] for ep in EPOCHS]}


def parse_paired_leads_csv(text: str) -> Dict[Tuple[int, int], Dict[str, List[float]]]:
    cols = ("lead", "epoch_a", "epoch_b", "contrast_role", "cells", "n_val", "block_years", "draws", "val_rmse_a", "val_rmse_b", "delta_val_rmse", "ci_low", "ci_high", "train_delta_rmse")
    seen: Dict[Tuple[int, int, int], Tuple[float, float, float]] = {}
    for row in _iter_csv_rows(text, cols, "paired_leads.csv"):
        contrast = (_parse_int(row["epoch_a"], "epoch_a"), _parse_int(row["epoch_b"], "epoch_b"))
        if contrast not in CONTRAST_ROLES:
            continue
        lead = _parse_int(row["lead"], "lead")
        if lead not in LEADS:
            continue
        if row["contrast_role"].strip() != CONTRAST_ROLES[contrast]:
            raise ValueError("Unexpected contrast_role in paired_leads.csv")
        key = (lead, contrast[0], contrast[1])
        if key in seen:
            raise ValueError("Duplicate paired_leads key %s" % (key,))
        _check_ints(row, {"cells": 12, "n_val": 23, "block_years": 3, "draws": 10000}, "paired_leads.csv")
        delta, ci_lo, ci_hi = [_parse_float(row[k], k) for k in ("delta_val_rmse", "ci_low", "ci_high")]
        if ci_lo > ci_hi:
            raise ValueError("Invalid interval ci_low > ci_high")
        seen[key] = (delta, ci_lo, ci_hi)
    out: Dict[Tuple[int, int], Dict[str, List[float]]] = {}
    for ea, eb in CONTRAST_ROLES:
        if any((ld, ea, eb) not in seen for ld in LEADS):
            raise ValueError("Incomplete leads for contrast (%d, %d)" % (ea, eb))
        vals = [seen[(ld, ea, eb)] for ld in LEADS]
        out[(ea, eb)] = {"delta": [v[0] for v in vals], "ci_low": [v[1] for v in vals], "ci_high": [v[2] for v in vals]}
    return out


def parse_lead_summary_csv(text: str) -> Dict[Tuple[str, str], List[float]]:
    cols = ("period", "stage", "task", "feature_set", "target", "lead", "n_seasons", "n_eval_years", "r", "rmse")
    seen: Dict[Tuple[str, str, int], float] = {}
    for row in _iter_csv_rows(text, cols, "lead_summary.csv"):
        if (row["period"].strip(), row["stage"].strip(), row["task"].strip()) != ("godas_eval", "post", "decode"):
            continue
        target, feat = row["target"].strip(), row["feature_set"].strip()
        if target not in DECODE_TARGETS or feat not in FEATURE_KEYS:
            continue
        lead = _parse_int(row["lead"], "lead")
        if lead not in LEADS:
            continue
        key = (target, feat, lead)
        if key in seen:
            raise ValueError("Duplicate lead_summary key %s" % (key,))
        _check_ints(row, {"n_seasons": 12, "n_eval_years": 34}, "lead_summary.csv")
        corr = _parse_float(row["r"], "r")
        if corr < -1.0 - 1e-9 or corr > 1.0 + 1e-9:
            raise ValueError("Out-of-range correlation r in lead_summary.csv")
        seen[key] = corr
    out: Dict[Tuple[str, str], List[float]] = {}
    for target, feat in [(t, f) for t in DECODE_TARGETS for f in FEATURE_KEYS]:
        if any((target, feat, ld) not in seen for ld in LEADS):
            raise ValueError("Incomplete leads for %s/%s" % (target, feat))
        out[(target, feat)] = [seen[(target, feat, ld)] for ld in LEADS]
    return out


def load_verified_data(root: Path) -> Dict[str, object]:
    t = verify_and_read_inputs(root)
    return {"bands": parse_bands_csv(t["transfer_curve/bands.csv"]), "paired": parse_paired_leads_csv(t["transfer_curve/paired_leads.csv"]), "decode": parse_lead_summary_csv(t["memory_probes/lead_summary.csv"])}


def _style_axis(ax: object, title: str, xlabel: str, ylabel: str) -> None:
    ax.set(facecolor="white", axisbelow=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set(color="#333333", linewidth=0.85)
    ax.spines["bottom"].set(color="#333333", linewidth=0.85)
    ax.grid(True, color="#E6E6E6", linewidth=0.7)
    ax.tick_params(axis="both", labelsize=8.8, colors="#222222", length=3.5, width=0.8)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color="#1A1A1A", pad=5.5)
    ax.set_xlabel(xlabel, fontsize=9.1, color="#1A1A1A", labelpad=3.5)
    ax.set_ylabel(ylabel, fontsize=9.1, color="#1A1A1A", labelpad=3.5)


def build_figure(data: Dict[str, object]) -> object:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    fig = Figure(figsize=FIG_SIZE, dpi=FIG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    gs_kw = {"figure": fig, "left": 0.092, "right": 0.978, "wspace": 0.24}
    gs_top = GridSpec(1, 2, bottom=0.598, top=0.868, **gs_kw)
    gs_bot = GridSpec(1, 2, bottom=0.145, top=0.415, **gs_kw)
    ax_a, ax_b, ax_c, ax_d = fig.add_subplot(gs_top[0, 0]), fig.add_subplot(gs_top[0, 1]), fig.add_subplot(gs_bot[0, 0]), fig.add_subplot(gs_bot[0, 1])

    train_y, val_y = data["bands"]["train_rmse"], data["bands"]["val_rmse"]  # type: ignore[index]
    ax_a.axvline(10, color="#666666", linestyle=":", linewidth=1.1, zorder=1)
    ax_a.plot(EPOCHS, train_y, color="#555555", linestyle="--", marker="s", markersize=4.5, linewidth=1.6, zorder=2)
    ax_a.plot(EPOCHS, val_y, color="#D55E00", linestyle="-", marker="o", markersize=4.8, linewidth=1.8, zorder=3)
    a_span = max(max(train_y + val_y) - min(train_y + val_y), 0.1)
    y_lo_a, y_hi_a = max(0.0, min(train_y + val_y) - 0.22 * a_span), max(train_y + val_y) + 0.30 * a_span
    _style_axis(ax_a, "(a) SODA mean RMSE at leads 13\u201323", "Fine-tuning epoch", "RMSE (\u00b0C)")
    ax_a.set(xlim=(-2.4, 21.8), xticks=list(EPOCHS), ylim=(y_lo_a, y_hi_a))
    y_rng_a = y_hi_a - y_lo_a
    ax_a.text(10.35, y_hi_a - 0.035 * y_rng_a, "Original schedule", fontsize=8.3, color="#444444", ha="left", va="top")
    for ep, dx, ha in ((0, 0.0, "center"), (10, -5.0, "right"), (20, 0.0, "center")):
        val, trn = val_y[EPOCHS.index(ep)], train_y[EPOCHS.index(ep)]
        below = val < trn and (val - y_lo_a) / y_rng_a >= 0.20
        xytext, va = ((-5.0, -11.0) if ep == 0 else (dx, -8.0), "top") if below else ((dx, 7.0), "bottom")
        ax_a.annotate("%.3f" % val, xy=(ep, val), xytext=xytext, textcoords="offset points", fontsize=8.5, fontweight="bold", color="#B84E00", ha=ha, va=va)

    ax_b.axhline(0.0, color="#333333", linestyle="--", linewidth=0.95, zorder=1)
    all_b = [0.0]
    for contrast, _role, _lbl, color, ls, mk, lw in CONTRAST_SPECS:
        item = data["paired"][contrast]  # type: ignore[index]
        ax_b.fill_between(LEADS, item["ci_low"], item["ci_high"], color=color, alpha=0.18, linewidth=0.0, zorder=2)
        ax_b.plot(LEADS, item["delta"], color=color, linestyle=ls, marker=mk, markersize=3.6, linewidth=lw, zorder=3)
        all_b.extend(item["delta"] + item["ci_low"] + item["ci_high"])
    b_pad = max((max(all_b) - min(all_b)) * 0.12, 0.02)
    _style_axis(ax_b, "(b) SODA holdout \u0394RMSE (1950\u20131972)", "Lead (months)", "\u0394RMSE (\u00b0C)")
    ax_b.set(xlim=(1.3, 23.7), xticks=LEAD_TICKS, ylim=(min(all_b) - b_pad, max(all_b) + b_pad))

    decode = data["decode"]  # type: ignore[assignment]
    all_r = [val for vals in decode.values() for val in vals]
    r_span = max(max(all_r) - min(all_r), 0.1)
    y_lo_cd, y_hi_cd = max(-1.05, min(all_r) - 0.10 * r_span), min(1.05, max(all_r) + 0.10 * r_span)
    if y_hi_cd - y_lo_cd < 0.05:
        y_lo_cd, y_hi_cd = y_lo_cd - 0.05, y_hi_cd + 0.05
    for ax, target, title, ylabel in (
        (ax_c, "T", "(c) Reconstructing initial Ni\u00f1o3.4", "Reconstruction r"),
        (ax_d, "H", "(d) Reconstructing initial T300", "Reconstruction r"),
    ):
        if y_lo_cd < 0.0 < y_hi_cd:
            ax.axhline(0.0, color="#999999", linestyle=":", linewidth=0.8, zorder=1)
        for feat, _lbl, color, ls, mk, lw in FEATURE_SPECS:
            ax.plot(LEADS, decode[(target, feat)], color=color, linestyle=ls, marker=mk, markersize=3.5, linewidth=lw, zorder=3)
        _style_axis(ax, title, "Lead (months)", ylabel)
        ax.set(xlim=(1.3, 23.7), xticks=LEAD_TICKS, ylim=(y_lo_cd, y_hi_cd))

    leg_kw = {"frameon": False, "fontsize": 8.8, "handlelength": 2.2, "handletextpad": 0.5, "columnspacing": 1.2, "borderaxespad": 0.0, "borderpad": 0.2}
    h_a = [Line2D([], [], color="#555555", linestyle="--", marker="s", markersize=4.5, linewidth=1.6, label="Train (1873\u20131946)"),
           Line2D([], [], color="#D55E00", linestyle="-", marker="o", markersize=4.8, linewidth=1.8, label="Holdout (1950\u20131972)")]
    h_b = [Line2D([], [], color=c, linestyle=ls, marker=mk, markersize=3.6, linewidth=lw, label=lbl) for _k, _r, lbl, c, ls, mk, lw in CONTRAST_SPECS]
    h_cd = [Line2D([], [], color=c, linestyle=ls, marker=mk, markersize=3.5, linewidth=lw, label=lbl) for _f, lbl, c, ls, mk, lw in FEATURE_SPECS]
    for handles, loc, anchor, ncol in ((h_a, "lower left", (0.092, 0.928), 2), (h_b, "lower left", (0.5825, 0.928), 2), (h_cd, "center", (0.535, 0.490), 3)):
        fig.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, bbox_transform=fig.transFigure, ncol=ncol, **leg_kw)
    fig.text(0.092, 0.016, FOOTNOTE_TEXT, fontsize=8.0, color="#333333", ha="left", va="bottom", linespacing=1.28)
    return fig


def render_png_bytes(fig: object) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, facecolor="white", metadata={"Software": None})
    return buf.getvalue()


def write_png(out_dir: Path, png_bytes: bytes) -> Path:
    if os.path.lexists(str(out_dir)):
        raise FileExistsError("Output path already exists")
    created, cur = [], Path(os.path.abspath(str(out_dir)))  # type: Tuple[List[Path], Path]
    while not os.path.lexists(str(cur)) and cur.parent != cur:
        created.append(cur)
        cur = cur.parent
    out_dir.mkdir(parents=True, exist_ok=False)
    target = out_dir / OUT_FILENAME
    try:
        with open(str(target), "xb") as fh:
            fh.write(png_bytes)
    except BaseException:
        with suppress(OSError):
            os.unlink(str(target))
        for path in created:
            with suppress(OSError):
                path.rmdir()
        raise
    return target


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Niño3.4 generalization figure.")
    parser.add_argument("--root", type=Path, default=Path("results/nino34"), help="Verified results root.")
    parser.add_argument("--out", type=Path, required=True, help="Brand-new output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if os.path.lexists(str(args.out)):
            raise FileExistsError("Output path already exists")
        write_png(args.out, render_png_bytes(build_figure(load_verified_data(args.root))))
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as exc:
        msg = exc.args[0] if exc.args and getattr(exc, "filename", None) is None else (getattr(exc, "strerror", None) or type(exc).__name__)
        sys.stderr.write("Error - %s\n" % msg)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
