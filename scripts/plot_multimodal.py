"""Publication-ready figures for the Nino3.4 multimodal and physical-sources study.

Usage
    python -B scripts/plot_multimodal.py --scores results/nino34/multimodal \\
        --out results/nino34/multimodal

Inputs (summary CSVs only; no raw runs, weights, or NetCDF files are read)
    --scores  directory containing complete metrics.csv (1001 rows) and
              paired.csv (1170 rows) produced by scripts/multimodal_score.py

Outputs (two PNG files written atomically via a temporary subdir of --out)
    source_effects.png  Grouped forest plot of 12 key 12-season mean contrasts
                        (3-year circular block bootstrap 95% intervals)
    joint_seasons.png   Shared-x 2-row curves of Pearson r and RMSE across the
                        12 target seasons (JFM..DJF)

Synthetic provenance guard
    Formal CLI execution (main / run_plots) unconditionally rejects the
    presence of .synthetic-plot-input in either --scores or --out (via
    os.path.lexists) before reading CSVs or writing any output. No CLI flag
    bypasses this check. Figure builders and renderers accept keyword-only
    synthetic=True solely for isolated test rendering, which stamps BOTH a
    prominent top banner and a large diagonal watermark reading
    "SYNTHETIC TEST DATA".

Python 3.9 compatible; depends only on stdlib, numpy, and matplotlib (Agg).
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import textwrap
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------- constants ---

FIGURE_FILES: Tuple[str, str] = ("source_effects.png", "joint_seasons.png")
DPI = 240
SYNTHETIC_MARKER = ".synthetic-plot-input"
SYNTHETIC_BANNER = "SYNTHETIC TEST DATA"
_BANNER_BG = "#B00020"
_BANNER_EDGE = "#6E0014"

N_YEARS = 18
PRIMARY_STEP = 60
STEPS: Tuple[int, ...] = (20, 60, 120)
BLOCKS: Tuple[int, ...] = (2, 3, 5)
PRIMARY_BLOCK = 3
DELTA_TOL = 1e-9
R_TOL = 1e-6

SEASONS: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
ALL_SEASONS: Tuple[str, ...] = SEASONS + ("ALL",)

VARIANTS: Tuple[str, ...] = (
    "ocean", "joint", "no_slp", "no_olr", "no_soi",
    "slp_only", "olr_only", "soi_only", "shift",
    "joint5", "shared5", "separate5", "swapped5", "uniform",
    "wind_month", "wind_daily", "wind_shuffled", "wind_shift",
    "salt_surface", "salt_depth", "salt_shift",
    "both", "both_mean", "both_surface", "both_shift",
)
BASELINES: Tuple[str, ...] = ("raw", "monthly_ocean")

_VARIANT_SET = frozenset(VARIANTS)
_BASELINE_SET = frozenset(BASELINES)
_STEP_SET = frozenset(STEPS)
_BLOCK_SET = frozenset(BLOCKS)
_ALL_SEASON_SET = frozenset(ALL_SEASONS)

PAIRED_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("joint", "ocean"),
    ("joint", "raw"),
    ("joint", "monthly_ocean"),
    ("ocean", "raw"),
    ("joint", "no_slp"),
    ("joint", "no_olr"),
    ("joint", "no_soi"),
    ("joint", "shift"),
    ("joint", "uniform"),
    ("joint", "joint5"),
    ("joint5", "swapped5"),
    ("joint5", "shared5"),
    ("joint5", "separate5"),
    ("separate5", "shared5"),
    ("both", "joint"),
    ("both", "raw"),
    ("both", "ocean"),
    ("both", "monthly_ocean"),
    ("both", "wind_daily"),
    ("both", "salt_depth"),
    ("both", "both_mean"),
    ("both", "both_surface"),
    ("both", "both_shift"),
    ("wind_daily", "wind_month"),
    ("wind_daily", "wind_shuffled"),
    ("wind_daily", "wind_shift"),
    ("wind_daily", "joint"),
    ("salt_depth", "salt_surface"),
    ("salt_depth", "salt_shift"),
    ("salt_depth", "joint"),
)
_PAIRED_PAIR_SET = frozenset(PAIRED_PAIRS)

METRICS_COLUMNS: Tuple[str, ...] = (
    "variant", "step", "season", "n_years", "windows", "members",
    "trainable", "rmse", "r", "mae", "bias", "sd_ratio",
)
PAIRED_COLUMNS: Tuple[str, ...] = (
    "a", "b", "season", "block_years", "delta_rmse", "rmse_low", "rmse_high",
    "delta_r", "r_low", "r_high", "loo_min", "loo_max", "excl_2015", "excl_2015_16",
)

_INT_RE = re.compile(r"0|[1-9][0-9]*")

# 12 curated contrasts in 3 groups for source_effects.png (no internal code labels).
SOURCE_EFFECT_GROUPS: Tuple[Tuple[str, str, Tuple[Tuple[str, str, str], ...]], ...] = (
    (
        "Added sources",
        "#0072B2",
        (
            ("joint", "ocean", "Joint (SLP, OLR, SOI) \u2212 Adapted ocean (primary)"),
            ("both", "joint", "All sources (+ wind, salinity) \u2212 Joint (primary)"),
            ("both", "ocean", "All sources \u2212 Adapted ocean (cumulative)"),
        ),
    ),
    (
        "Wind and salinity",
        "#009E73",
        (
            ("wind_daily", "wind_month", "Daily wind \u2212 Monthly-mean wind"),
            ("wind_daily", "wind_shuffled", "Daily wind \u2212 Shuffled daily wind"),
            ("salt_depth", "salt_surface", "Surface + vertical salinity \u2212 Surface only"),
            ("both", "both_mean", "All sources \u2212 All with monthly wind"),
            ("both", "both_surface", "All sources \u2212 All with surface salinity only"),
        ),
    ),
    (
        "Structure and controls",
        "#D55E00",
        (
            ("joint", "uniform", "Joint attention \u2212 Uniform weights"),
            ("joint5", "swapped5", "Matched 5\u00b0 encoders \u2212 Swapped 5\u00b0 encoders"),
            ("separate5", "shared5", "Separate 5\u00b0 encoders \u2212 Shared 5\u00b0 encoder"),
            ("both", "both_shift", "All sources \u2212 1-yr shifted wind & salinity"),
        ),
    ),
)

# 4 series for joint_seasons.png.
SEASON_SERIES: Tuple[Dict[str, Any], ...] = (
    {
        "variant": "ocean",
        "step": PRIMARY_STEP,
        "label": "Adapted ocean (step 60)",
        "short_label": "Adapted ocean",
        "color": "#0072B2",
        "ls": "-",
        "marker": "o",
    },
    {
        "variant": "joint",
        "step": PRIMARY_STEP,
        "label": "Joint (ocean + SLP, OLR, SOI)",
        "short_label": "Joint",
        "color": "#D55E00",
        "ls": "--",
        "marker": "s",
    },
    {
        "variant": "both",
        "step": PRIMARY_STEP,
        "label": "All sources (joint + wind + salinity)",
        "short_label": "All sources",
        "color": "#009E73",
        "ls": "-.",
        "marker": "D",
    },
    {
        "variant": "monthly_ocean",
        "step": 0,
        "label": "Season-specific ocean (3 seeds)",
        "short_label": "Season-specific ocean",
        "color": "#4D4D4D",
        "ls": ":",
        "marker": "^",
    },
)

MetricsKey = Tuple[str, int, str]
MetricsMap = Dict[MetricsKey, Dict[str, Any]]
PairedKey = Tuple[str, str, str, int]
PairedMap = Dict[PairedKey, Dict[str, float]]


class PlotDataError(ValueError):
    """Raised for any missing, synthetic-marked, malformed, or inconsistent input."""


# ------------------------------------------------------- parsing & loading ---

def _err(source: str, ctx: str, msg: str) -> PlotDataError:
    if ctx:
        return PlotDataError("%s [%s]: %s" % (source, ctx, msg))
    return PlotDataError("%s: %s" % (source, msg))


def _note(msg: str) -> None:
    sys.stderr.write("plot_multimodal.py: note: %s\n" % msg)


def _safe_name(path: Path, fallback: str) -> str:
    name = Path(path).name
    return name if name else fallback


def _read_file_text(path: Path, fallback: str) -> str:
    p = Path(path)
    label = _safe_name(p, fallback)
    try:
        st = p.lstat()
    except OSError:
        raise PlotDataError("%s: file not found" % label)
    if stat.S_ISLNK(st.st_mode):
        raise PlotDataError("%s: symlinks are not allowed" % label)
    if not stat.S_ISREG(st.st_mode):
        raise PlotDataError("%s: must be a regular file" % label)
    try:
        raw = p.read_bytes()
        return raw.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        raise PlotDataError("%s: file is not readable UTF-8 text" % label)


def _read_csv_text(
    text: str,
    required: Sequence[str],
    source: str,
) -> List[Dict[str, str]]:
    if not isinstance(text, str):
        raise PlotDataError("%s: CSV content must be text" % source)
    if text.startswith("\ufeff"):
        text = text[1:]
    if not text.strip():
        raise PlotDataError("%s: file is empty" % source)
    rows: List[Dict[str, str]] = []
    try:
        reader = csv.reader(io.StringIO(text, newline=""))
        header = next(reader, None)
        if header is None or not header:
            raise PlotDataError("%s: file is empty" % source)
        cleaned_header = [h.strip() for h in header]
        if any(not h for h in cleaned_header):
            raise PlotDataError("%s: blank column name in header" % source)
        if len(set(cleaned_header)) != len(cleaned_header):
            raise PlotDataError("%s: duplicate column names in header" % source)
        missing = [c for c in required if c not in cleaned_header]
        if missing:
            raise PlotDataError("%s: missing column(s) %s" % (source, ", ".join(missing)))
        expected_len = len(cleaned_header)
        for rec in reader:
            if not rec or all(not cell.strip() for cell in rec):
                continue
            if len(rec) != expected_len:
                raise PlotDataError(
                    "%s: row has %d fields, expected %d"
                    % (source, len(rec), expected_len)
                )
            rows.append(dict(zip(cleaned_header, (cell.strip() for cell in rec))))
    except csv.Error:
        raise PlotDataError("%s: file is not valid CSV" % source)
    if not rows:
        raise PlotDataError("%s: no data rows" % source)
    return rows


def parse_int(
    raw: Optional[str],
    source: str,
    ctx: str,
    field: str,
    lo: int,
    hi: int,
) -> int:
    """Strict non-negative plain integer (no sign, no leading zeros) within [lo, hi]."""
    s = ("" if raw is None else raw).strip()
    if not _INT_RE.fullmatch(s):
        raise _err(source, ctx, "column '%s' must be a plain integer, got %r" % (field, s[:30]))
    val = int(s)
    if val < lo or val > hi:
        raise _err(source, ctx, "column '%s' = %d outside %d..%d" % (field, val, lo, hi))
    return val


def parse_float(
    raw: Optional[str],
    source: str,
    ctx: str,
    field: str,
    allow_blank: bool = False,
) -> float:
    """Strict finite float; rejects underscores, non-numeric, and non-finite values."""
    s = ("" if raw is None else raw).strip()
    if s == "":
        if allow_blank:
            return math.nan
        raise _err(source, ctx, "blank value in column '%s'" % field)
    if "_" in s:
        raise _err(source, ctx, "invalid float in column '%s': %r" % (field, s[:30]))
    try:
        val = float(s)
    except ValueError:
        raise _err(source, ctx, "non-numeric value in column '%s': %r" % (field, s[:30]))
    if not math.isfinite(val):
        raise _err(source, ctx, "non-finite value in column '%s'" % field)
    return val


def _expected_metric_specs() -> List[Tuple[str, int]]:
    specs: List[Tuple[str, int]] = []
    for var in VARIANTS:
        for step in STEPS:
            specs.append((var, step))
    for base in BASELINES:
        specs.append((base, 0))
    return specs


def parse_metrics_text(text: str, source: str = "metrics.csv") -> MetricsMap:
    """Parse and strictly validate a complete 1001-row metrics.csv string."""
    rows = _read_csv_text(text, METRICS_COLUMNS, source)
    out: MetricsMap = {}
    trainable_by_variant: Dict[str, int] = {}

    for row in rows:
        var = row["variant"]
        season = row["season"]
        ctx = "variant=%s, step=%s, season=%s" % (
            var[:24], row["step"][:10], season[:10]
        )
        if var in _BASELINE_SET:
            is_baseline = True
            step = parse_int(row["step"], source, ctx, "step", 0, 0)
        elif var in _VARIANT_SET:
            is_baseline = False
            step = parse_int(row["step"], source, ctx, "step", min(STEPS), max(STEPS))
            if step not in _STEP_SET:
                raise _err(source, ctx, "invalid step %d for variant %r" % (step, var))
        else:
            raise _err(source, ctx, "unknown variant %r" % var[:24])

        if season not in _ALL_SEASON_SET:
            raise _err(source, ctx, "unknown season %r" % season[:12])

        key: MetricsKey = (var, step, season)
        if key in out:
            raise _err(source, ctx, "duplicate key")

        n_years = parse_int(row["n_years"], source, ctx, "n_years", N_YEARS, N_YEARS)
        want_windows = N_YEARS * 12 if season == "ALL" else N_YEARS
        windows = parse_int(row["windows"], source, ctx, "windows", want_windows, want_windows)
        want_members = 3 if is_baseline else 9
        members = parse_int(row["members"], source, ctx, "members", want_members, want_members)

        if is_baseline:
            trainable = parse_int(row["trainable"], source, ctx, "trainable", 0, 0)
        else:
            trainable = parse_int(row["trainable"], source, ctx, "trainable", 1, 10 ** 9)

        prev_trainable = trainable_by_variant.get(var)
        if prev_trainable is None:
            trainable_by_variant[var] = trainable
        elif trainable != prev_trainable:
            raise _err(
                source, ctx,
                "inconsistent trainable count (%d vs %d) for variant %r"
                % (trainable, prev_trainable, var),
            )

        rmse = parse_float(row["rmse"], source, ctx, "rmse")
        mae = parse_float(row["mae"], source, ctx, "mae")
        bias = parse_float(row["bias"], source, ctx, "bias")
        sd_ratio = parse_float(row["sd_ratio"], source, ctx, "sd_ratio")
        r_val = parse_float(row["r"], source, ctx, "r", allow_blank=True)

        if rmse < 0.0:
            raise _err(source, ctx, "rmse must be >= 0")
        if mae < 0.0:
            raise _err(source, ctx, "mae must be >= 0")
        if sd_ratio < 0.0:
            raise _err(source, ctx, "sd_ratio must be >= 0")
        if not math.isnan(r_val) and not (-1.0 - R_TOL <= r_val <= 1.0 + R_TOL):
            raise _err(source, ctx, "r out of [-1, 1]: %g" % r_val)

        out[key] = {
            "n_years": n_years,
            "windows": windows,
            "members": members,
            "trainable": trainable,
            "rmse": rmse,
            "r": r_val,
            "mae": mae,
            "bias": bias,
            "sd_ratio": sd_ratio,
        }

    specs = _expected_metric_specs()
    for var, step in specs:
        for season in ALL_SEASONS:
            if (var, step, season) not in out:
                raise _err(
                    source,
                    "variant=%s, step=%d, season=%s" % (var, step, season),
                    "required row missing",
                )

    for var, step in specs:
        all_row = out[(var, step, "ALL")]
        ctx = "variant=%s, step=%d, season=ALL" % (var, step)
        for col in ("rmse", "mae", "bias", "sd_ratio"):
            mean_val = sum(out[(var, step, s)][col] for s in SEASONS) / float(len(SEASONS))
            if abs(all_row[col] - mean_val) > DELTA_TOL:
                raise _err(
                    source, ctx,
                    "ALL.%s disagrees with 12-season mean" % col,
                )
        r_vals = [out[(var, step, s)]["r"] for s in SEASONS]
        if any(math.isnan(x) for x in r_vals):
            if not math.isnan(all_row["r"]):
                raise _err(source, ctx, "ALL.r must be blank when any seasonal r is blank")
        else:
            if math.isnan(all_row["r"]):
                raise _err(source, ctx, "ALL.r is blank although all seasonal r are finite")
            mean_r = sum(r_vals) / float(len(SEASONS))
            if abs(all_row["r"] - mean_r) > DELTA_TOL:
                raise _err(source, ctx, "ALL.r disagrees with 12-season mean")

    return out


def parse_paired_text(
    text: str,
    metrics_map: Mapping[MetricsKey, Mapping[str, Any]],
    source: str = "paired.csv",
) -> PairedMap:
    """Parse and strictly validate a complete 1170-row paired.csv string."""
    rows = _read_csv_text(text, PAIRED_COLUMNS, source)
    out: PairedMap = {}

    for row in rows:
        a = row["a"]
        b = row["b"]
        season = row["season"]
        ctx = "a=%s, b=%s, season=%s, block_years=%s" % (
            a[:20], b[:20], season[:10], row["block_years"][:10]
        )
        if (a, b) not in _PAIRED_PAIR_SET:
            raise _err(source, ctx, "unknown or disallowed directed pair (%r, %r)" % (a[:20], b[:20]))
        if season not in _ALL_SEASON_SET:
            raise _err(source, ctx, "unknown season %r" % season[:12])
        block = parse_int(row["block_years"], source, ctx, "block_years", min(BLOCKS), max(BLOCKS))
        if block not in _BLOCK_SET:
            raise _err(source, ctx, "invalid block_years %d" % block)

        key: PairedKey = (a, b, season, block)
        if key in out:
            raise _err(source, ctx, "duplicate key")

        delta_rmse = parse_float(row["delta_rmse"], source, ctx, "delta_rmse")
        rmse_low = parse_float(row["rmse_low"], source, ctx, "rmse_low")
        rmse_high = parse_float(row["rmse_high"], source, ctx, "rmse_high")
        if rmse_low > rmse_high:
            raise _err(source, ctx, "rmse_low > rmse_high")

        delta_r = parse_float(row["delta_r"], source, ctx, "delta_r", allow_blank=True)
        r_low = parse_float(row["r_low"], source, ctx, "r_low", allow_blank=True)
        r_high = parse_float(row["r_high"], source, ctx, "r_high", allow_blank=True)
        r_blanks = (math.isnan(delta_r), math.isnan(r_low), math.isnan(r_high))
        if any(r_blanks) and not all(r_blanks):
            raise _err(source, ctx, "delta_r, r_low, r_high must be all blank or all finite")
        if not all(r_blanks) and r_low > r_high:
            raise _err(source, ctx, "r_low > r_high")

        loo_min = parse_float(row["loo_min"], source, ctx, "loo_min")
        loo_max = parse_float(row["loo_max"], source, ctx, "loo_max")
        if loo_min > loo_max:
            raise _err(source, ctx, "loo_min > loo_max")
        excl_2015 = parse_float(row["excl_2015"], source, ctx, "excl_2015")
        if not (loo_min - DELTA_TOL <= excl_2015 <= loo_max + DELTA_TOL):
            raise _err(source, ctx, "excl_2015 outside [loo_min, loo_max]")
        excl_2015_16 = parse_float(row["excl_2015_16"], source, ctx, "excl_2015_16")

        step_a = 0 if a in _BASELINE_SET else PRIMARY_STEP
        step_b = 0 if b in _BASELINE_SET else PRIMARY_STEP
        ka: MetricsKey = (a, step_a, season)
        kb: MetricsKey = (b, step_b, season)
        if ka not in metrics_map or kb not in metrics_map:
            raise _err(source, ctx, "referenced metrics row missing for cross-check")
        ma = metrics_map[ka]
        mb = metrics_map[kb]

        expected_drmse = float(ma["rmse"]) - float(mb["rmse"])
        if abs(delta_rmse - expected_drmse) > DELTA_TOL:
            raise _err(source, ctx, "delta_rmse disagrees with metrics (a - b)")

        ra = float(ma["r"])
        rb = float(mb["r"])
        if math.isnan(ra) or math.isnan(rb):
            if not all(r_blanks):
                raise _err(
                    source, ctx,
                    "delta_r, r_low, r_high must be blank when metric r is undefined",
                )
        elif not all(r_blanks):
            expected_dr = ra - rb
            if abs(delta_r - expected_dr) > DELTA_TOL:
                raise _err(source, ctx, "delta_r disagrees with metrics (a - b)")

        out[key] = {
            "delta_rmse": delta_rmse,
            "rmse_low": rmse_low,
            "rmse_high": rmse_high,
            "delta_r": delta_r,
            "r_low": r_low,
            "r_high": r_high,
            "loo_min": loo_min,
            "loo_max": loo_max,
            "excl_2015": excl_2015,
            "excl_2015_16": excl_2015_16,
        }

    for a, b in PAIRED_PAIRS:
        for season in ALL_SEASONS:
            for block in BLOCKS:
                if (a, b, season, block) not in out:
                    raise _err(
                        source,
                        "a=%s, b=%s, season=%s, block_years=%d" % (a, b, season, block),
                        "required row missing",
                    )

    for a, b in PAIRED_PAIRS:
        for season in ALL_SEASONS:
            ref = out[(a, b, season, BLOCKS[0])]
            for block in BLOCKS[1:]:
                cur = out[(a, b, season, block)]
                ctx = "a=%s, b=%s, season=%s, block_years=%d" % (a, b, season, block)
                for col in ("loo_min", "loo_max", "excl_2015", "excl_2015_16"):
                    if abs(cur[col] - ref[col]) > DELTA_TOL:
                        raise _err(
                            source, ctx,
                            "%s differs across block_years values" % col,
                        )

    return out


def load_metrics(path: Path) -> MetricsMap:
    p = Path(path)
    return parse_metrics_text(_read_file_text(p, "metrics.csv"), source=_safe_name(p, "metrics.csv"))


def load_paired(
    path: Path,
    metrics_map: Mapping[MetricsKey, Mapping[str, Any]],
) -> PairedMap:
    p = Path(path)
    return parse_paired_text(
        _read_file_text(p, "paired.csv"),
        metrics_map,
        source=_safe_name(p, "paired.csv"),
    )


# ------------------------------------------------ extractors & formatting ---

def format_signed_3dec(value: float) -> str:
    """Format finite float as '+0.012', '\u22120.012', or '0.000' (no signed zero)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.floating))
        or not math.isfinite(float(value))
    ):
        raise PlotDataError("non-finite value for display formatting")
    v = float(value)
    mag = "%.3f" % abs(v)
    if mag == "0.000":
        return "0.000"
    return ("+" if v > 0.0 else "\u2212") + mag


def extract_source_effects(
    paired_map: Mapping[PairedKey, Mapping[str, float]],
) -> List[Dict[str, Any]]:
    """Extract the exact 12 grouped contrasts at season='ALL', block_years=3."""
    effects: List[Dict[str, Any]] = []
    for group_name, color, items in SOURCE_EFFECT_GROUPS:
        for a, b, label in items:
            key: PairedKey = (a, b, "ALL", PRIMARY_BLOCK)
            if key not in paired_map:
                raise PlotDataError(
                    "paired.csv [a=%s, b=%s, season=ALL, block_years=%d]: required row missing"
                    % (a, b, PRIMARY_BLOCK)
                )
            rec = paired_map[key]
            effects.append({
                "group": group_name,
                "color": color,
                "a": a,
                "b": b,
                "label": label,
                "delta_rmse": float(rec["delta_rmse"]),
                "rmse_low": float(rec["rmse_low"]),
                "rmse_high": float(rec["rmse_high"]),
                "delta_r": float(rec["delta_r"]),
                "r_low": float(rec["r_low"]),
                "r_high": float(rec["r_high"]),
            })
    return effects


def extract_joint_seasons(
    metrics_map: Mapping[MetricsKey, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Extract 12-season (JFM..DJF only, never ALL) r and RMSE arrays for 4 series."""
    series_list: List[Dict[str, Any]] = []
    for spec in SEASON_SERIES:
        var = spec["variant"]
        step = spec["step"]
        r_vals: List[float] = []
        rmse_vals: List[float] = []
        for season in SEASONS:
            key: MetricsKey = (var, step, season)
            if key not in metrics_map:
                raise PlotDataError(
                    "metrics.csv [variant=%s, step=%d, season=%s]: required row missing"
                    % (var, step, season)
                )
            rec = metrics_map[key]
            r_vals.append(float(rec["r"]))
            rmse_vals.append(float(rec["rmse"]))
        series_list.append({
            "variant": var,
            "step": step,
            "label": spec["label"],
            "short_label": spec["short_label"],
            "color": spec["color"],
            "ls": spec["ls"],
            "marker": spec["marker"],
            "r": np.asarray(r_vals, dtype=np.float64),
            "rmse": np.asarray(rmse_vals, dtype=np.float64),
        })
    return series_list


# ---------------------------------------------------------------- plotting ---

def _rc_params() -> Dict[str, Any]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.7,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }


def _limits(
    arrays: Sequence[Sequence[float]],
    pad: float = 0.08,
    include: Sequence[float] = (),
    lo_floor: Optional[float] = None,
    hi_cap: Optional[float] = None,
    zero_span: float = 0.1,
) -> Tuple[float, float]:
    pieces = [np.asarray(a, dtype=np.float64).ravel() for a in arrays]
    if pieces:
        vals = np.concatenate(pieces)
        vals = vals[np.isfinite(vals)]
    else:
        vals = np.asarray([], dtype=np.float64)
    if vals.size == 0:
        raise PlotDataError("no finite values available to scale an axis")
    lo = min([float(vals.min())] + [float(x) for x in include])
    hi = max([float(vals.max())] + [float(x) for x in include])
    span = hi - lo
    if span <= 0.0:
        span = zero_span
    lo -= pad * span
    hi += pad * span
    if lo_floor is not None:
        lo = max(lo, lo_floor)
    if hi_cap is not None:
        hi = min(hi, hi_cap)
    return lo, hi


def _add_synthetic_mark(fig: plt.Figure) -> None:
    """Stamp BOTH a prominent top banner (above y=1) and a diagonal watermark."""
    y_banner = 1.0 + 0.12 / fig.get_figheight()
    fig.text(
        0.5,
        y_banner,
        "  %s  " % SYNTHETIC_BANNER,
        ha="center",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color="white",
        zorder=12,
        bbox={
            "boxstyle": "square,pad=0.35",
            "facecolor": _BANNER_BG,
            "edgecolor": _BANNER_EDGE,
            "linewidth": 1.4,
        },
        transform=fig.transFigure,
    )
    fig.text(
        0.5,
        0.5,
        SYNTHETIC_BANNER,
        ha="center",
        va="center",
        fontsize=28,
        fontweight="bold",
        color=_BANNER_BG,
        alpha=0.18,
        rotation=24,
        zorder=10,
        transform=fig.transFigure,
    )


def _save(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(
        str(out_path),
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.12,
        metadata={"Software": None},
    )


def build_source_effects_figure(
    effects: Sequence[Mapping[str, Any]],
    *,
    synthetic: bool = False,
) -> plt.Figure:
    """Build Figure 1 (grouped forest plot, single axis) without saving to disk."""
    expected_n = sum(len(items) for _, _, items in SOURCE_EFFECT_GROUPS)
    if len(effects) != expected_n:
        raise PlotDataError("expected %d source effect contrasts, got %d" % (expected_n, len(effects)))

    with plt.rc_context(_rc_params()):
        fig = plt.figure(figsize=(8.2, 6.2))
        try:
            ax = fig.add_subplot(1, 1, 1)
            fig.subplots_adjust(left=0.38, right=0.84, top=0.84, bottom=0.14)

            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(0.75)
                ax.spines[side].set_color("#333333")

            ax.xaxis.grid(True, color="#E6E6E6", linewidth=0.65)
            ax.yaxis.grid(False)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", length=3.0, color="#333333")
            ax.tick_params(axis="y", length=0)

            # Assign y positions with spacer rows for group headers and thin dividers.
            y_cursor = 0.0
            row_positions: List[float] = []
            row_labels: List[str] = []
            divider_ys: List[float] = []
            header_specs: List[Tuple[float, str, str]] = []

            idx = 0
            for g_idx, (group_name, group_color, items) in enumerate(SOURCE_EFFECT_GROUPS):
                if g_idx > 0:
                    div_y = y_cursor - 0.30
                    divider_ys.append(div_y)
                    y_cursor += 0.30
                header_specs.append((y_cursor, group_name, group_color))
                y_cursor += 0.95
                for want_a, want_b, _ in items:
                    row = effects[idx]
                    if (row.get("a"), row.get("b")) != (want_a, want_b):
                        raise PlotDataError(
                            "source effect contrast order mismatch at index %d" % idx
                        )
                    idx += 1
                    y = y_cursor
                    y_cursor += 0.95
                    lo = float(row["rmse_low"])
                    hi = float(row["rmse_high"])
                    d = float(row["delta_rmse"])
                    color = str(row["color"])

                    # Draw interval bar + end caps separately from point estimate.
                    ax.plot(
                        [lo, hi], [y, y],
                        color=color, linewidth=2.0, solid_capstyle="butt", zorder=3,
                    )
                    for cap_x in (lo, hi):
                        ax.plot(
                            [cap_x, cap_x], [y - 0.14, y + 0.14],
                            color=color, linewidth=1.6, solid_capstyle="butt", zorder=3,
                        )
                    ax.plot(
                        [d], [y],
                        linestyle="none", marker="o", markersize=6.0,
                        markerfacecolor=color, markeredgecolor="white",
                        markeredgewidth=0.9, zorder=4,
                    )
                    row_positions.append(y)
                    row_labels.append(str(row["label"]))

            for div_y in divider_ys:
                ax.axhline(div_y, color="#D9D9D9", linewidth=0.85, zorder=1)

            y_trans = ax.get_yaxis_transform()
            for hy, gname, gcolor in header_specs:
                ax.text(
                    -0.02, hy, gname,
                    transform=y_trans, ha="right", va="center",
                    fontsize=8.3, fontweight="bold", color=gcolor,
                    clip_on=False,
                )

            right_col_x = 1.21
            ax.text(
                right_col_x, 1.012, "\u0394RMSE (\u00b0C)",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.0, fontweight="bold", color="#222222",
                clip_on=False,
            )
            for y, row in zip(row_positions, effects):
                ax.text(
                    right_col_x, y, format_signed_3dec(float(row["delta_rmse"])),
                    transform=y_trans, ha="right", va="center",
                    fontsize=7.8, color="#222222", clip_on=False,
                )

            x_vals: List[float] = [0.0]
            for row in effects:
                x_vals.extend([
                    float(row["delta_rmse"]),
                    float(row["rmse_low"]),
                    float(row["rmse_high"]),
                ])
            ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--", zorder=2)
            ax.set_xlim(*_limits([x_vals], pad=0.12, zero_span=0.1))
            ax.set_ylim(row_positions[-1] + 0.65, -0.55)
            ax.set_yticks(row_positions)
            ax.set_yticklabels(row_labels)
            ax.set_xlabel("\u0394RMSE (\u00b0C)  (negative = lower error)", labelpad=6)

            fig.text(
                0.03, 0.955,
                "Ni\u00f1o3.4 Source and Architecture Contrasts (12-Season Mean)",
                ha="left", va="top", fontsize=11.0, fontweight="bold", color="#111111",
            )
            fig.text(
                0.03, 0.908,
                "2000\u20132017 hindcasts (18 target start years), lead 7 months, "
                "3 \u00d7 3 members, step 60",
                ha="left", va="top", fontsize=8.3, color="#444444",
            )
            fig.text(
                0.03, 0.062,
                "The first two rows show the prespecified primary comparisons. "
                "The third shows their cumulative effect.\nAll intervals are unadjusted 95% paired "
                "3-year circular block-bootstrap intervals.",
                ha="left", va="top", fontsize=7.2, color="#444444", linespacing=1.32,
            )

            if synthetic:
                _add_synthetic_mark(fig)
            return fig
        except BaseException:
            plt.close(fig)
            raise


def build_joint_seasons_figure(
    series_list: Sequence[Mapping[str, Any]],
    *,
    synthetic: bool = False,
) -> plt.Figure:
    """Build Figure 2 (shared-x 2-row seasonal skill curves) without saving."""
    if len(series_list) != len(SEASON_SERIES):
        raise PlotDataError("expected %d seasonal series, got %d" % (len(SEASON_SERIES), len(series_list)))

    x = np.arange(len(SEASONS), dtype=np.float64)
    with plt.rc_context(_rc_params()):
        fig, (ax_r, ax_e) = plt.subplots(2, 1, sharex=True, figsize=(7.6, 5.8))
        try:
            fig.subplots_adjust(left=0.10, right=0.97, top=0.74, bottom=0.15, hspace=0.26)

            for ax in (ax_r, ax_e):
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                for side in ("left", "bottom"):
                    ax.spines[side].set_linewidth(0.75)
                    ax.spines[side].set_color("#333333")
                ax.grid(True, color="#E6E6E6", linewidth=0.65)
                ax.set_axisbelow(True)
                ax.tick_params(length=3.0, color="#333333")

            r_arrays: List[np.ndarray] = []
            rmse_arrays: List[np.ndarray] = []
            nan_notes: List[str] = []

            for spec in series_list:
                r_arr = np.asarray(spec["r"], dtype=np.float64)
                rmse_arr = np.asarray(spec["rmse"], dtype=np.float64)
                if r_arr.shape != (len(SEASONS),) or rmse_arr.shape != (len(SEASONS),):
                    raise PlotDataError("seasonal series must have exactly 12 entries")
                if not np.isfinite(rmse_arr).all():
                    raise PlotDataError("non-finite RMSE value in seasonal series")
                r_arrays.append(r_arr)
                rmse_arrays.append(rmse_arr)

                nan_idx = [i for i, val in enumerate(r_arr) if not math.isfinite(float(val))]
                if nan_idx:
                    seasons_str = ", ".join(SEASONS[i] for i in nan_idx)
                    nan_notes.append("%s (%s)" % (spec["short_label"], seasons_str))

                kw = {
                    "color": spec["color"],
                    "linestyle": spec["ls"],
                    "linewidth": 1.45,
                    "marker": spec["marker"],
                    "markersize": 4.8,
                    "markeredgecolor": "white",
                    "markeredgewidth": 0.5,
                    "zorder": 3,
                }
                ax_r.plot(x, r_arr, label=spec["label"], **kw)
                ax_e.plot(x, rmse_arr, **kw)

            # Smart y-limits for Pearson r, gracefully handling all-NaN series.
            all_r = np.concatenate(r_arrays)
            finite_r = all_r[np.isfinite(all_r)]
            if finite_r.size == 0:
                r_lo, r_hi = -0.1, 1.05
            else:
                include_r = [0.5]
                if float(finite_r.min()) < 0.2:
                    include_r.append(0.0)
                r_lo, r_hi = _limits([finite_r], pad=0.08, include=include_r, hi_cap=1.05)

            if r_lo <= 0.1:
                ax_r.axhline(0.0, color="#CCCCCC", linewidth=0.75, zorder=1)
            ax_r.axhline(0.5, color="#444444", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1.5)
            ax_r.text(
                11.32, 0.5, "r = 0.5",
                ha="right", va="bottom", fontsize=7.3, color="#333333",
                bbox={
                    "boxstyle": "square,pad=0.12",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
                zorder=2,
            )
            ax_r.set_ylim(r_lo, r_hi)
            ax_r.set_ylabel("Pearson r")
            ax_r.set_title("(a) Pearson correlation (r)", loc="left", pad=5, fontweight="bold")
            ax_r.tick_params(axis="x", labelbottom=False)

            e_lo, e_hi = _limits(rmse_arrays, pad=0.09, lo_floor=0.0)
            ax_e.set_ylim(e_lo, e_hi)
            ax_e.set_ylabel("RMSE (\u00b0C)")
            ax_e.set_title("(b) Root-mean-square error (RMSE, \u00b0C)", loc="left", pad=5, fontweight="bold")

            ax_e.set_xlim(-0.4, 11.4)
            ax_e.set_xticks(list(range(len(SEASONS))))
            ax_e.set_xticklabels(list(SEASONS))
            ax_e.set_xlabel("Target season (3-month mean, ordered by start month)", labelpad=5)

            ax_r.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.18),
                ncol=2,
                frameon=False,
                handlelength=2.8,
                columnspacing=1.8,
                labelspacing=0.45,
            )

            fig.text(
                0.04, 0.948,
                "Ni\u00f1o3.4 Forecast Skill by Target Season",
                ha="left", va="top", fontsize=11.0, fontweight="bold", color="#111111",
            )
            fig.text(
                0.04, 0.895,
                "2000\u20132017 hindcasts (18 target start years), lead 7 months, "
                "3 \u00d7 3 members for adapted models at step 60",
                ha="left", va="top", fontsize=8.1, color="#444444",
            )

            foot_lines = [
                "Each point is evaluated over 18 target start years (2000\u20132017) for that "
                "3-month season. Season-specific ocean averages a 3-member FNO+Transformer "
                "ensemble trained independently for each target season without an adapter."
            ]
            if nan_notes:
                foot_lines.append(
                    "Undefined Pearson r plotted as gaps: " + "; ".join(nan_notes) + "."
                )
            wrap_width = max(60, int((fig.get_figwidth() - 0.5) / (0.009 * 7.1)))
            wrapped_foot = "\n".join(textwrap.fill(line, width=wrap_width) for line in foot_lines)
            fig.text(
                0.04, 0.068,
                wrapped_foot,
                ha="left", va="top", fontsize=7.1, color="#444444", linespacing=1.32,
            )

            if synthetic:
                _add_synthetic_mark(fig)
            return fig
        except BaseException:
            plt.close(fig)
            raise


def plot_source_effects(
    effects: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    synthetic: bool = False,
) -> Path:
    fig = build_source_effects_figure(effects, synthetic=synthetic)
    try:
        _save(fig, Path(out_path))
    finally:
        plt.close(fig)
    return Path(out_path)


def plot_joint_seasons(
    series_list: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    synthetic: bool = False,
) -> Path:
    fig = build_joint_seasons_figure(series_list, synthetic=synthetic)
    try:
        _save(fig, Path(out_path))
    finally:
        plt.close(fig)
    return Path(out_path)


# ----------------------------------------------------------- orchestration ---

def _reject_synthetic_marker(directory: Path, role: str) -> None:
    if os.path.lexists(str(Path(directory) / SYNTHETIC_MARKER)):
        raise PlotDataError(
            "synthetic input marker %s is forbidden in formal %s directory"
            % (SYNTHETIC_MARKER, role)
        )


def _require_real_dir(path: Path, role: str) -> Path:
    p = Path(path)
    try:
        st = p.lstat()
    except OSError:
        raise PlotDataError("%s directory not found" % role)
    if stat.S_ISLNK(st.st_mode):
        raise PlotDataError("%s directory must not be a symlink" % role)
    if not stat.S_ISDIR(st.st_mode):
        raise PlotDataError("%s path is not a directory" % role)
    return p


def run_plots(scores_dir: Path, out_dir: Path) -> Tuple[Path, Path]:
    """Validate inputs, reject synthetic markers, and atomically write both PNGs."""
    scores_path = Path(scores_dir)
    out_path = Path(out_dir)

    # Unconditional synthetic-marker rejection before reading CSVs or creating outputs.
    _reject_synthetic_marker(scores_path, "scores")
    _reject_synthetic_marker(out_path, "output")

    if os.path.lexists(str(out_path)):
        _require_real_dir(out_path, "output")

    scores_path = _require_real_dir(scores_path, "scores")
    metrics_map = load_metrics(scores_path / "metrics.csv")
    paired_map = load_paired(scores_path / "paired.csv", metrics_map)
    effects = extract_source_effects(paired_map)
    series_list = extract_joint_seasons(metrics_map)

    out_path.mkdir(parents=True, exist_ok=True)
    # Re-check after mkdir in case of unusual directory state.
    _reject_synthetic_marker(out_path, "output")
    _require_real_dir(out_path, "output")

    tmp = Path(tempfile.mkdtemp(prefix=".plot_multimodal_tmp_", dir=str(out_path)))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plot_source_effects(effects, tmp / FIGURE_FILES[0], synthetic=False)
            plot_joint_seasons(series_list, tmp / FIGURE_FILES[1], synthetic=False)
        if caught:
            _note("%d warning(s) from the plotting libraries were suppressed" % len(caught))
        for fname in FIGURE_FILES:
            os.replace(str(tmp / fname), str(out_path / fname))
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)

    return out_path / FIGURE_FILES[0], out_path / FIGURE_FILES[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plot_multimodal.py",
        description="Nino3.4 multimodal and physical-sources figures (summary CSVs only).",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("results/nino34/multimodal"),
        help="directory with metrics.csv and paired.csv from multimodal_score.py",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/nino34/multimodal"),
        help="output directory for source_effects.png and joint_seasons.png",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_plots(args.scores, args.out)
    for fname in FIGURE_FILES:
        print(fname)
    return 0


def _cli() -> int:
    try:
        return main()
    except PlotDataError as exc:
        sys.stderr.write("plot_multimodal.py: error: %s\n" % exc)
    except Exception as exc:  # no tracebacks or host paths in user-visible output
        sys.stderr.write("plot_multimodal.py: error: %s\n" % type(exc).__name__)
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
