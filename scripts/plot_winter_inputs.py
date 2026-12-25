"""Plot FNO+Transformer DJF Niño3.4 atmospheric input increments."""

import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Callable, Dict, Optional, Sequence, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "results" / "nino34" / "fno_winter"
METRICS_PATH, PAIRED_PATH = DATA_DIR / "metrics.csv", DATA_DIR / "paired.csv"
OUTPUT_PATH = DATA_DIR / "winter_inputs_zh.png"
MEMBER, MEMBER_TYPE, SEEDS, BASELINE = "ens3_mean", "ensemble_mean", "42+43+44", "B0_raw"
HIGHLIGHT_EXP, N_TEST, EVAL_START, EVAL_END, DIFF_TOL = "B12_pressure", 18, 2000, 2017, 1e-6
SYNTHETIC_MARKER = ".synthetic-plot-input"
ROW_SPECS: Tuple[Tuple[str, str], ...] = (
    ("B1_soi", "南方涛动指数（B1_soi）"),
    ("B2_slp", "赤道海平面气压差（B2_slp）"),
    ("B12_pressure", "SOI + 赤道气压差（B12_pressure）"),
    ("B3_olr_index", "中太平洋 OLR 指数（B3_olr_index）"),
    ("B3_olr_boxes", "卫星 OLR 三分区（B3_olr_boxes）"),
    ("B4_joint", "双气压 + OLR 三分区（B4_joint）"),
    ("B0_cal", "仅海洋线性订正（B0_cal）"),
)
METRICS_COLS = (
    "member",
    "member_type",
    "seeds",
    "experiment",
    "n_test",
    "eval_start",
    "eval_end",
    "rmse",
)
PAIRED_COLS = (
    "member",
    "experiment",
    "compare",
    "n_test",
    "rmse_diff",
    "rmse_ci95_low",
    "rmse_ci95_high",
    "crosses_zero",
)
CJK_FONT_CANDIDATES: Tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "PingFang SC",
    "WenQuanYi Micro Hei",
    "STHeiti",
    "Arial Unicode MS",
)


@dataclass(frozen=True)
class RowResult:
    experiment: str
    label: str
    rmse: float
    rmse_diff: float
    ci95_low: float
    ci95_high: float
    crosses_zero: bool


@dataclass(frozen=True)
class WinterPlotData:
    member: str
    baseline: str
    n_test: int
    eval_start: int
    eval_end: int
    base_rmse: float
    rows: Tuple[RowResult, ...]


def format_rmse(val: float) -> str:
    s = f"{val:.3f}"
    return "0.000" if s == "-0.000" else s


def format_diff(val: float) -> str:
    s = f"{val:+.3f}"
    return "+0.000" if s == "-0.000" else s


def _fmt_tick(val: float, _pos: Optional[int] = None) -> str:
    s = f"{val:+.2f}"
    return "0.00" if s in ("+0.00", "-0.00") else s


def _index_csv(
    path: Path,
    name: str,
    required: Sequence[str],
    key_cols: Sequence[str],
    keep: Callable[[Tuple[str, ...]], bool],
) -> Dict[str, Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}")
    seen, out = set(), {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if (
            not reader.fieldnames
            or len(reader.fieldnames) != len(set(reader.fieldnames))
            or any(c not in reader.fieldnames for c in required)
        ):
            raise ValueError(f"{name}: missing or duplicate header columns")
        for idx, row in enumerate(reader, start=2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{name}: ragged row at line {idx}")
            key = tuple(row[c].strip() for c in key_cols)
            if key in seen:
                raise ValueError(f"{name}: duplicate row {key}")
            seen.add(key)
            if keep(key):
                out[key[1]] = row
    return out


def _parse_int(raw: str, name: str, field: str, expected: int) -> int:
    s = raw.strip()
    try:
        v = int(s)
    except ValueError as exc:
        raise ValueError(f"{name}: invalid int {field}={s!r}") from exc
    if v != expected or str(v) != s:
        raise ValueError(f"{name}: expected {field}={expected}, got {s!r}")
    return v


def _parse_float(raw: str, name: str, field: str) -> float:
    s = raw.strip()
    if "_" in s:
        raise ValueError(f"{name}: invalid float {field}={s!r}")
    try:
        v = float(s)
    except ValueError as exc:
        raise ValueError(f"{name}: invalid float {field}={s!r}") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name}: non-finite {field}={s!r}")
    return v


def load_winter_inputs(
    metrics_path: Path = METRICS_PATH, paired_path: Path = PAIRED_PATH
) -> WinterPlotData:
    m_path, p_path = Path(metrics_path), Path(paired_path)
    for label, path in (("metrics.csv", m_path), ("paired.csv", p_path)):
        if os.path.lexists(path.parent / SYNTHETIC_MARKER):
            raise ValueError(f"{label}: synthetic test marker present in input directory")
    m_ens = _index_csv(
        m_path,
        "metrics.csv",
        METRICS_COLS,
        ("member", "experiment"),
        lambda k: k[0] == MEMBER,
    )
    exp_rmse: Dict[str, float] = {}
    for exp in (BASELINE,) + tuple(c for c, _ in ROW_SPECS):
        if exp not in m_ens:
            raise ValueError(f"metrics.csv: missing {MEMBER}/{exp}")
        r = m_ens[exp]
        if r["member_type"].strip() != MEMBER_TYPE or r["seeds"].strip() != SEEDS:
            raise ValueError(f"metrics.csv: invalid member_type/seeds for {exp}")
        for col, want in (("n_test", N_TEST), ("eval_start", EVAL_START), ("eval_end", EVAL_END)):
            _parse_int(r[col], "metrics.csv", f"{exp}.{col}", want)
        val = _parse_float(r["rmse"], "metrics.csv", f"{exp}.rmse")
        if val < 0.0 or math.copysign(1.0, val) < 0.0:
            raise ValueError(f"metrics.csv: negative rmse for {exp}")
        exp_rmse[exp] = val
    p_ens = _index_csv(
        p_path,
        "paired.csv",
        PAIRED_COLS,
        ("member", "experiment", "compare"),
        lambda k: k[0] == MEMBER and k[2] == BASELINE,
    )
    base, results = exp_rmse[BASELINE], []
    for exp, label in ROW_SPECS:
        if exp not in p_ens:
            raise ValueError(f"paired.csv: missing {MEMBER}/{exp}/{BASELINE}")
        r = p_ens[exp]
        _parse_int(r["n_test"], "paired.csv", f"{exp}.n_test", N_TEST)
        d = _parse_float(r["rmse_diff"], "paired.csv", f"{exp}.rmse_diff")
        lo = _parse_float(r["rmse_ci95_low"], "paired.csv", f"{exp}.rmse_ci95_low")
        hi = _parse_float(r["rmse_ci95_high"], "paired.csv", f"{exp}.rmse_ci95_high")
        cz_s = r["crosses_zero"].strip().lower()
        if (
            not (lo <= hi)
            or cz_s not in ("true", "false")
            or (cz_s == "true") != (lo <= 0.0 <= hi)
        ):
            raise ValueError(f"paired.csv: invalid bounds/crosses_zero for {exp}")
        if abs((exp_rmse[exp] - base) - d) > DIFF_TOL:
            raise ValueError(f"paired.csv: rmse_diff inconsistent with metrics.csv for {exp}")
        results.append(RowResult(exp, label, exp_rmse[exp], d, lo, hi, cz_s == "true"))
    return WinterPlotData(MEMBER, BASELINE, N_TEST, EVAL_START, EVAL_END, base, tuple(results))


def select_cjk_font(available_families: Sequence[str]) -> str:
    lookup = {
        fam.strip().lower(): fam.strip() for fam in reversed(available_families) if fam.strip()
    }
    for cand in CJK_FONT_CANDIDATES:
        if cand.lower() in lookup:
            return lookup[cand.lower()]
    raise RuntimeError(
        "No supported CJK font found; install one of: " + ", ".join(CJK_FONT_CANDIDATES)
    )


def detect_cjk_font() -> str:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    return select_cjk_font([f.name for f in font_manager.fontManager.ttflist])


def render_figure(
    data: WinterPlotData, output_path: Path = OUTPUT_PATH, font_name: Optional[str] = None
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter

    font = font_name or detect_cjk_font()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.sans-serif": [font, "DejaVu Sans"], "axes.unicode_minus": False}):
        fig, ax = plt.subplots(figsize=(12.2, 5.8), dpi=240, facecolor="white")
        try:
            fig.subplots_adjust(left=0.31, right=0.74, top=0.72, bottom=0.19)
            fig.text(
                0.035,
                0.935,
                "气压和卫星资料能否改善冬季 Niño3.4 预报？",
                fontsize=14,
                fontweight="bold",
                color="#0F172A",
                va="center",
            )
            fig.text(
                0.035,
                0.872,
                f"FNO + Transformer    |    {data.eval_start}–{data.eval_end} 年共 {data.n_test} 个冬季    |    4–6 月海温与 3–5 月气象资料预测 12 月至次年 2 月，提前 7 个月",
                fontsize=9.5,
                color="#475569",
                va="center",
            )
            fig.text(
                0.035,
                0.806,
                f"零线代表原始海洋预报 {data.baseline}，RMSE 为 {format_rmse(data.base_rmse)} ℃",
                fontsize=10,
                fontweight="bold",
                color="#0F4C5C",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    facecolor="#F0F9F8",
                    edgecolor="#B2DFDB",
                    linewidth=0.9,
                ),
            )
            for xp, txt in ((-0.03, "预报输入（代号）"), (1.18, "RMSE (℃)"), (1.42, "ΔRMSE (℃)")):
                ax.text(
                    xp,
                    1.035,
                    txt,
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=9.3,
                    fontweight="bold",
                    color="#334155",
                    va="bottom",
                    clip_on=False,
                )
            ax.text(
                -0.004,
                1.035,
                "← 误差更小",
                transform=ax.get_xaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=9.2,
                color="#0F766E",
            )
            ax.text(
                0.004,
                1.035,
                "误差更大 →",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="bottom",
                fontsize=9.2,
                color="#64748B",
            )
            lo_min = min(min(r.ci95_low, r.rmse_diff) for r in data.rows)
            hi_max = max(max(r.ci95_high, r.rmse_diff) for r in data.rows)
            ax.set_xlim(min(-0.112, lo_min - 0.014), max(0.082, hi_max + 0.014))
            ax.set_ylim(len(data.rows) - 0.35, -0.65)
            if lo_min >= -0.11 and hi_max <= 0.08:
                ax.set_xticks([-0.10, -0.05, 0.00, 0.05])
            ax.xaxis.set_major_formatter(FuncFormatter(_fmt_tick))
            ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.4, zorder=2)
            ax.xaxis.grid(True, color="#E2E8F0", linestyle=":", linewidth=0.8, zorder=1)
            for i in range(len(data.rows) - 1):
                ax.axhline(i + 0.5, color="#F1F5F9", linewidth=0.8, zorder=0)
            for idx, row in enumerate(data.rows):
                hi = row.experiment == HIGHLIGHT_EXP
                if hi:
                    ax.add_patch(
                        Rectangle(
                            (-0.64, idx - 0.42),
                            2.09,
                            0.84,
                            transform=ax.get_yaxis_transform(),
                            clip_on=False,
                            facecolor="#E6F4F1",
                            edgecolor="#99D5C9",
                            linewidth=0.8,
                            zorder=0,
                        )
                    )
                col = "#0F766E" if hi else ("#1E7898" if row.rmse_diff < 0.0 else "#64748B")
                lw, cap, ct, mk, ms, mew = (
                    (2.3, 4.5, 1.6, "D", 7.0, 0.9) if hi else (1.7, 3.8, 1.2, "o", 5.8, 0.7)
                )
                ax.plot(
                    [row.ci95_low, row.ci95_high],
                    [idx, idx],
                    color=col,
                    linewidth=lw,
                    marker="|",
                    markersize=2.0 * cap,
                    markeredgewidth=ct,
                    zorder=3,
                )
                ax.plot(
                    row.rmse_diff,
                    idx,
                    marker=mk,
                    linestyle="none",
                    color=col,
                    markersize=ms,
                    markeredgecolor="white",
                    markeredgewidth=mew,
                    zorder=4,
                )
                wt, tc = ("bold", "#0F4C5C") if hi else ("normal", "#1E293B")
                for xp, txt, c in (
                    (-0.03, row.label, tc),
                    (1.18, format_rmse(row.rmse), tc),
                    (1.42, format_diff(row.rmse_diff), col),
                ):
                    ax.text(
                        xp,
                        idx,
                        txt,
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=9.8,
                        fontweight=wt,
                        color=c,
                        clip_on=False,
                    )
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#94A3B8")
            ax.tick_params(axis="x", colors="#334155", labelsize=9.3)
            ax.set_yticks([])
            ax.set_xlabel("ΔRMSE（相对 B0_raw，℃）", fontsize=10, color="#1E293B", labelpad=6)
            ci_note = (
                "所有区间均跨零，尚无法确认误差稳定下降。"
                if all(r.crosses_zero for r in data.rows)
                else "各项比较未作多重校正。"
            )
            fig.text(
                0.035,
                0.038,
                f"先平均三个随机种子的预报，再计算误差。横线为三年循环配对块重采样得到的 95% 区间。{ci_note}",
                fontsize=9,
                color="#475569",
                va="bottom",
            )
            fig.savefig(
                out, dpi=240, facecolor="white", metadata={"Title": "Niño3.4 冬季气象输入增量"}
            )
        finally:
            plt.close(fig)
    return font


def main(argv: Optional[Sequence[str]] = None) -> int:
    if list(sys.argv[1:] if argv is None else argv):
        raise SystemExit("Usage: python -B scripts/plot_winter_inputs.py")
    data = load_winter_inputs(METRICS_PATH, PAIRED_PATH)
    font = render_figure(data, OUTPUT_PATH)
    print(
        f"PLOT_WINTER_INPUTS_OK rows={len(data.rows)} base_rmse={format_rmse(data.base_rmse)} font={font}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
