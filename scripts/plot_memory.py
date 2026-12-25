"""Figures for the Nino3.4 seasonal memory and long-lead error study.

Reads only the three verified public summary CSVs in ``results/nino34/calendar``
after verifying their exact SHA-256 digests on raw bytes before parsing:
    * band_pairs.csv
    * band_summary.csv
    * cell_metrics.csv

Outputs two publication-quality PNG figures into ``--out`` without overwriting
any existing file:
    * seasonality.png   2x2 seasonal profiles of Pearson r and NRMSE at lead 7
                        and equal-weight mean over leads 13-23.
    * long_errors.png   Composite 3-panel summary (no dual y-axes): (a) Pearson r
                        by lead band, (b) amplitude ratio by lead band, and
                        (c) paired Delta-MSE Murphy decomposition (FNO - Ham)
                        with 95% paired 3-year block-bootstrap intervals.

Usage
    python scripts/plot_memory.py
    python scripts/plot_memory.py --input results/nino34/calendar --out results/nino34/calendar/figures
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import math
import os
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import warnings

DEFAULT_INPUT_DIR = Path("results/nino34/calendar")
DEFAULT_OUT_DIR = Path("results/nino34/calendar/figures")
FIGURE_FILES = ("seasonality.png", "long_errors.png")

EXPECTED_SHA256 = {
    "band_pairs.csv": "0c043862ee6a59a0d740d8b4ab9f8881762d80cba987e551bcfe32b73714c88c",
    "band_summary.csv": "3590e90bc61ecf2e6c5dbb2bb1cc6b868f5e06e1db23f4d02cbaf9f386ea31c7",
    "cell_metrics.csv": "0e7857df96a7f9d07e971f061335244f59b9355908524c514a772920625b5767",
}

SEASONS = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
TARGET_MONTHS = tuple(range(1, 13))

LEAD_BANDS = ("2-6", "7-12", "13-18", "19-23")
LEAD_BAND_LABELS = ("2\u20136", "7\u201312", "13\u201318", "19\u201323")
BAND_EXPECTED_CELLS = {
    "2-6": 60,
    "7-12": 72,
    "13-18": 72,
    "19-23": 60,
}

LEAD_SHORT = 7
LONG_SEASONALITY_BAND = "13-23"
LONG_SEASONALITY_CELLS = 11
EXPECTED_N_YEARS = 34
EXPECTED_BLOCK_YEARS = 3
EXPECTED_DRAWS = 10000
MODELS = ("post", "ham")

R_BOUND_TOL = 1e-9
MURPHY_IDENTITY_TOL = 5e-6
CROSS_TABLE_TOL = 5e-6

DPI = 240
MAX_PNG_BYTES = 1000000
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CELL_METRICS_REQUIRED = (
    "lead", "target_month", "target_season", "method", "n_years", "r", "nrmse",
)
BAND_SUMMARY_REQUIRED = (
    "band", "group_by", "group_value", "group_label", "method",
    "cells", "n_years", "r", "nrmse", "sd_ratio",
    "mse", "murphy_bias_sq", "murphy_scale", "murphy_unexplained",
)
BAND_PAIRS_REQUIRED = (
    "band", "group_by", "group_value", "a", "b", "cells", "n_years",
    "block_years", "draws",
    "delta_mse", "delta_mse_low", "delta_mse_high",
    "delta_murphy_bias_sq", "delta_murphy_bias_sq_low", "delta_murphy_bias_sq_high",
    "delta_murphy_scale", "delta_murphy_scale_low", "delta_murphy_scale_high",
    "delta_murphy_unexplained", "delta_murphy_unexplained_low", "delta_murphy_unexplained_high",
)

MODEL_STYLE = {
    "post": {
        "label_season": "FNO+Transformer (fine-tuned, 3-seed)",
        "label_short": "FNO+Transformer (fine-tuned)",
        "color": "#D55E00",
        "linestyle": "-",
        "marker": "o",
        "markersize": 5.0,
        "zorder": 3.2,
    },
    "ham": {
        "label_season": "Ham archived CNN (40-member)",
        "label_short": "Ham archived CNN",
        "color": "#0072B2",
        "linestyle": "--",
        "marker": "^",
        "markersize": 5.2,
        "zorder": 3.0,
    },
}

MURPHY_ITEMS = (
    ("total", "Total \u0394MSE", "#111111", "D", -0.24, 1.8, 5.4, 0.042, 4.0),
    ("bias_sq", "Bias\u00b2", "#E69F00", "s", -0.08, 1.5, 4.9, 0.038, 3.6),
    ("scale", "Scale", "#009E73", "^", 0.08, 1.5, 5.2, 0.038, 3.6),
    ("unexplained", "Unexplained", "#CC79A7", "o", 0.24, 1.5, 4.9, 0.038, 3.6),
)


class PlotDataError(ValueError):
    """Raised for missing, checksum-failed, malformed, or inconsistent CSV input."""


class PlotOutputError(FileExistsError):
    """Raised when an output target would overwrite an existing file or fails checks."""


@dataclass(frozen=True)
class SeasonalitySeries:
    post_r: Tuple[float, ...]
    ham_r: Tuple[float, ...]
    post_nrmse: Tuple[float, ...]
    ham_nrmse: Tuple[float, ...]


@dataclass(frozen=True)
class SeasonalityData:
    seasons: Tuple[str, ...]
    lead7: SeasonalitySeries
    long_band: SeasonalitySeries
    n_years: int = EXPECTED_N_YEARS
    long_band_cells: int = LONG_SEASONALITY_CELLS


@dataclass(frozen=True)
class BandMetricSeries:
    post_r: Tuple[float, ...]
    ham_r: Tuple[float, ...]
    post_sd_ratio: Tuple[float, ...]
    ham_sd_ratio: Tuple[float, ...]


@dataclass(frozen=True)
class DeltaMseInterval:
    point: float
    low: float
    high: float


@dataclass(frozen=True)
class BandDeltaMse:
    band: str
    cells: int
    total: DeltaMseInterval
    bias_sq: DeltaMseInterval
    scale: DeltaMseInterval
    unexplained: DeltaMseInterval


@dataclass(frozen=True)
class LongErrorsData:
    bands: Tuple[str, ...]
    band_labels: Tuple[str, ...]
    metrics: BandMetricSeries
    delta_mse: Tuple[BandDeltaMse, ...]
    n_years: int = EXPECTED_N_YEARS
    block_years: int = EXPECTED_BLOCK_YEARS
    draws: int = EXPECTED_DRAWS


@dataclass(frozen=True)
class MemoryPlotData:
    seasonality: SeasonalityData
    long_errors: LongErrorsData


# ---------------------------------------------------------- parsing helpers ---

def _err(name: str, ctx: str, msg: str) -> PlotDataError:
    if ctx:
        return PlotDataError("%s [%s]: %s" % (name, ctx, msg))
    return PlotDataError("%s: %s" % (name, msg))


def _parse_int(raw: str, name: str, ctx: str, field: str, lo: int, hi: int) -> int:
    s = (raw or "").strip()
    if not re.fullmatch(r"[0-9]+", s):
        raise _err(name, ctx, "column '%s' must be a plain integer, got %r" % (field, s[:30]))
    val = int(s)
    if val < lo or val > hi:
        raise _err(name, ctx, "column '%s' = %d outside %d..%d" % (field, val, lo, hi))
    return val


def _parse_float(raw: str, name: str, ctx: str, field: str) -> float:
    s = (raw or "").strip()
    if s == "":
        raise _err(name, ctx, "blank value in column '%s'" % field)
    try:
        val = float(s)
    except ValueError:
        raise _err(name, ctx, "non-numeric value in column '%s': %r" % (field, s[:30]))
    if not math.isfinite(val):
        raise _err(name, ctx, "non-finite value in column '%s'" % field)
    return val


def _check_r_bounds(val: float, name: str, ctx: str, field: str = "r") -> float:
    if not math.isfinite(val):
        raise _err(name, ctx, "non-finite value in column '%s'" % field)
    if val < -1.0 - R_BOUND_TOL or val > 1.0 + R_BOUND_TOL:
        raise _err(name, ctx, "column '%s' = %g outside [-1, 1]" % (field, val))
    return val


def _check_non_negative(val: float, name: str, ctx: str, field: str) -> float:
    if not math.isfinite(val):
        raise _err(name, ctx, "non-finite value in column '%s'" % field)
    if val < 0.0:
        raise _err(name, ctx, "column '%s' = %g must be >= 0" % (field, val))
    return val


def read_csv_text(text: str, required: Sequence[str], name: str) -> List[Dict[str, str]]:
    """Parse UTF-8 CSV text into stripped row dicts with strict header/width checks."""
    rows: List[Dict[str, str]] = []
    try:
        reader = csv.reader(io.StringIO(text, newline=""))
        header = next(reader, None)
        if header is None:
            raise PlotDataError("%s: file is empty" % name)
        header = [h.strip() for h in header]
        if any(h == "" for h in header):
            raise PlotDataError("%s: blank column name in header" % name)
        if len(set(header)) != len(header):
            raise PlotDataError("%s: duplicate column names in header" % name)
        missing = [c for c in required if c not in header]
        if missing:
            raise PlotDataError("%s: missing column(s) %s" % (name, ", ".join(missing)))
        for rec in reader:
            if not rec or all(not x.strip() for x in rec):
                continue
            if len(rec) != len(header):
                raise PlotDataError(
                    "%s: a row has %d fields, expected %d" % (name, len(rec), len(header))
                )
            rows.append(dict(zip(header, [x.strip() for x in rec])))
    except csv.Error:
        raise PlotDataError("%s: file is not valid CSV" % name)
    if not rows:
        raise PlotDataError("%s: no data rows" % name)
    return rows


# -------------------------------------------------------- checksum & loading --

def verify_input_checksums(input_dir: Path) -> Dict[str, bytes]:
    """Verify exact SHA-256 digests on raw bytes of all 3 required CSVs.

    Returns a mapping ``{filename: raw_bytes}`` so subsequent parsing decodes
    the exact verified bytes without a TOCTOU window. Never leaks full paths.
    """
    directory = Path(input_dir)
    if not directory.is_dir():
        raise PlotDataError("input directory '%s' not found" % directory.name)
    verified: Dict[str, bytes] = {}
    for filename in sorted(EXPECTED_SHA256):
        expected = EXPECTED_SHA256[filename]
        target = directory / filename
        if not target.is_file():
            raise PlotDataError("%s: file not found" % filename)
        try:
            raw = target.read_bytes()
        except OSError:
            raise PlotDataError("%s: unable to read file" % filename)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected:
            raise PlotDataError(
                "%s: SHA-256 mismatch (expected %s, got %s)" % (filename, expected, digest)
            )
        verified[filename] = raw
    return verified


def parse_cell_metrics_text(text: str, name: str = "cell_metrics.csv") -> SeasonalitySeries:
    """Extract and validate lead-7 seasonal curves for post and ham."""
    rows = read_csv_text(text, CELL_METRICS_REQUIRED, name)
    seen = set()
    selected: Dict[str, Dict[int, Tuple[float, float]]] = {m: {} for m in MODELS}
    for row in rows:
        method = row["method"]
        ctx = "lead=%s, target_month=%s, method=%s" % (
            row["lead"][:10], row["target_month"][:10], method[:20]
        )
        lead = _parse_int(row["lead"], name, ctx, "lead", 1, 240)
        month = _parse_int(row["target_month"], name, ctx, "target_month", 1, 12)
        if not method:
            raise _err(name, ctx, "blank method")
        key = (lead, month, method)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)

        if lead != LEAD_SHORT or method not in selected:
            continue

        expected_season = SEASONS[month - 1]
        if row["target_season"] != expected_season:
            raise _err(
                name, ctx,
                "target_season %r != expected %r" % (row["target_season"][:12], expected_season),
            )
        _parse_int(row["n_years"], name, ctx, "n_years", EXPECTED_N_YEARS, EXPECTED_N_YEARS)
        r_val = _check_r_bounds(_parse_float(row["r"], name, ctx, "r"), name, ctx, "r")
        nrmse_val = _check_non_negative(
            _parse_float(row["nrmse"], name, ctx, "nrmse"), name, ctx, "nrmse"
        )
        selected[method][month] = (r_val, nrmse_val)

    for m in MODELS:
        for month in TARGET_MONTHS:
            if month not in selected[m]:
                raise _err(
                    name,
                    "lead=%d, target_month=%d, method=%s" % (LEAD_SHORT, month, m),
                    "required row missing",
                )

    return SeasonalitySeries(
        post_r=tuple(selected["post"][m][0] for m in TARGET_MONTHS),
        ham_r=tuple(selected["ham"][m][0] for m in TARGET_MONTHS),
        post_nrmse=tuple(selected["post"][m][1] for m in TARGET_MONTHS),
        ham_nrmse=tuple(selected["ham"][m][1] for m in TARGET_MONTHS),
    )


def parse_band_summary_text(
    text: str, name: str = "band_summary.csv"
) -> Tuple[SeasonalitySeries, BandMetricSeries, Dict[str, Dict[str, Tuple[float, float, float, float]]]]:
    """Extract leads 13-23 seasonality, 4-band ALL metrics, and Murphy terms per band."""
    rows = read_csv_text(text, BAND_SUMMARY_REQUIRED, name)
    seen = set()
    long_season: Dict[str, Dict[int, Tuple[float, float]]] = {m: {} for m in MODELS}
    band_all: Dict[str, Dict[str, Tuple[float, float]]] = {m: {} for m in MODELS}
    band_murphy: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {m: {} for m in MODELS}

    for row in rows:
        band = row["band"]
        group_by = row["group_by"]
        group_value = row["group_value"]
        method = row["method"]
        ctx = "band=%s, group_by=%s, group_value=%s, method=%s" % (
            band[:12], group_by[:16], group_value[:16], method[:20]
        )
        if not band or not group_by or not method:
            raise _err(name, ctx, "blank key column")
        key = (band, group_by, group_value, method)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)

        if method not in MODELS:
            continue

        if band == LONG_SEASONALITY_BAND and group_by == "target_month":
            month = _parse_int(group_value, name, ctx, "group_value", 1, 12)
            if month in long_season[method]:
                raise _err(name, ctx, "duplicate target_month entry for band 13-23")
            label = row["group_label"]
            if label in SEASONS and label != SEASONS[month - 1]:
                raise _err(
                    name, ctx,
                    "group_label %r != expected %r" % (label[:12], SEASONS[month - 1]),
                )
            _parse_int(
                row["cells"], name, ctx, "cells",
                LONG_SEASONALITY_CELLS, LONG_SEASONALITY_CELLS,
            )
            _parse_int(row["n_years"], name, ctx, "n_years", EXPECTED_N_YEARS, EXPECTED_N_YEARS)
            r_val = _check_r_bounds(_parse_float(row["r"], name, ctx, "r"), name, ctx, "r")
            nrmse_val = _check_non_negative(
                _parse_float(row["nrmse"], name, ctx, "nrmse"), name, ctx, "nrmse"
            )
            long_season[method][month] = (r_val, nrmse_val)
            continue

        if band in BAND_EXPECTED_CELLS and group_by == "ALL":
            if band in band_all[method]:
                raise _err(name, ctx, "multiple group_by=ALL rows for same (band, method)")
            exp_cells = BAND_EXPECTED_CELLS[band]
            _parse_int(row["cells"], name, ctx, "cells", exp_cells, exp_cells)
            _parse_int(row["n_years"], name, ctx, "n_years", EXPECTED_N_YEARS, EXPECTED_N_YEARS)
            r_val = _check_r_bounds(_parse_float(row["r"], name, ctx, "r"), name, ctx, "r")
            sd_ratio_val = _check_non_negative(
                _parse_float(row["sd_ratio"], name, ctx, "sd_ratio"), name, ctx, "sd_ratio"
            )
            mse_val = _check_non_negative(
                _parse_float(row["mse"], name, ctx, "mse"), name, ctx, "mse"
            )
            bias_sq_val = _parse_float(row["murphy_bias_sq"], name, ctx, "murphy_bias_sq")
            scale_val = _parse_float(row["murphy_scale"], name, ctx, "murphy_scale")
            unexp_val = _parse_float(row["murphy_unexplained"], name, ctx, "murphy_unexplained")
            decomp_sum = bias_sq_val + scale_val + unexp_val
            if abs(decomp_sum - mse_val) > MURPHY_IDENTITY_TOL:
                raise _err(
                    name, ctx,
                    "Murphy identity violated: bias_sq + scale + unexplained = %g != mse = %g"
                    % (decomp_sum, mse_val),
                )
            band_all[method][band] = (r_val, sd_ratio_val)
            band_murphy[method][band] = (mse_val, bias_sq_val, scale_val, unexp_val)

    for m in MODELS:
        for month in TARGET_MONTHS:
            if month not in long_season[m]:
                raise _err(
                    name,
                    "band=%s, target_month=%d, method=%s" % (LONG_SEASONALITY_BAND, month, m),
                    "required row missing",
                )
        for band in LEAD_BANDS:
            if band not in band_all[m]:
                raise _err(
                    name,
                    "band=%s, group_by=ALL, method=%s" % (band, m),
                    "required row missing",
                )

    long_series = SeasonalitySeries(
        post_r=tuple(long_season["post"][m][0] for m in TARGET_MONTHS),
        ham_r=tuple(long_season["ham"][m][0] for m in TARGET_MONTHS),
        post_nrmse=tuple(long_season["post"][m][1] for m in TARGET_MONTHS),
        ham_nrmse=tuple(long_season["ham"][m][1] for m in TARGET_MONTHS),
    )
    band_metrics = BandMetricSeries(
        post_r=tuple(band_all["post"][b][0] for b in LEAD_BANDS),
        ham_r=tuple(band_all["ham"][b][0] for b in LEAD_BANDS),
        post_sd_ratio=tuple(band_all["post"][b][1] for b in LEAD_BANDS),
        ham_sd_ratio=tuple(band_all["ham"][b][1] for b in LEAD_BANDS),
    )
    return long_series, band_metrics, band_murphy


def _parse_interval(
    row: Dict[str, str],
    name: str,
    ctx: str,
    pt_col: str,
    lo_col: str,
    hi_col: str,
) -> DeltaMseInterval:
    pt = _parse_float(row[pt_col], name, ctx, pt_col)
    lo = _parse_float(row[lo_col], name, ctx, lo_col)
    hi = _parse_float(row[hi_col], name, ctx, hi_col)
    if lo > hi:
        raise _err(name, ctx, "%s (%g) > %s (%g)" % (lo_col, lo, hi_col, hi))
    return DeltaMseInterval(point=pt, low=lo, high=hi)


def parse_band_pairs_text(text: str, name: str = "band_pairs.csv") -> Tuple[BandDeltaMse, ...]:
    """Extract and validate 4-band paired Delta-MSE decomposition (post vs ham, block=3)."""
    rows = read_csv_text(text, BAND_PAIRS_REQUIRED, name)
    seen = set()
    found: Dict[str, BandDeltaMse] = {}

    for row in rows:
        band = row["band"]
        group_by = row["group_by"]
        group_value = row["group_value"]
        a = row["a"]
        b = row["b"]
        ctx = "band=%s, group_by=%s, a=%s, b=%s, block_years=%s" % (
            band[:12], group_by[:16], a[:16], b[:16], row["block_years"][:10]
        )
        block_years = _parse_int(row["block_years"], name, ctx, "block_years", 1, 1000)
        key = (band, group_by, group_value, a, b, block_years)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)

        if (
            band not in BAND_EXPECTED_CELLS
            or group_by != "ALL"
            or a != "post"
            or b != "ham"
            or block_years != EXPECTED_BLOCK_YEARS
        ):
            continue

        if band in found:
            raise _err(name, ctx, "multiple group_by=ALL rows for same band")

        exp_cells = BAND_EXPECTED_CELLS[band]
        cells = _parse_int(row["cells"], name, ctx, "cells", exp_cells, exp_cells)
        _parse_int(row["n_years"], name, ctx, "n_years", EXPECTED_N_YEARS, EXPECTED_N_YEARS)
        _parse_int(row["draws"], name, ctx, "draws", EXPECTED_DRAWS, EXPECTED_DRAWS)

        total = _parse_interval(row, name, ctx, "delta_mse", "delta_mse_low", "delta_mse_high")
        bias_sq = _parse_interval(
            row, name, ctx,
            "delta_murphy_bias_sq", "delta_murphy_bias_sq_low", "delta_murphy_bias_sq_high",
        )
        scale = _parse_interval(
            row, name, ctx,
            "delta_murphy_scale", "delta_murphy_scale_low", "delta_murphy_scale_high",
        )
        unexplained = _parse_interval(
            row, name, ctx,
            "delta_murphy_unexplained",
            "delta_murphy_unexplained_low",
            "delta_murphy_unexplained_high",
        )

        decomp_sum = bias_sq.point + scale.point + unexplained.point
        if abs(decomp_sum - total.point) > MURPHY_IDENTITY_TOL:
            raise _err(
                name, ctx,
                "Murphy identity violated: bias_sq + scale + unexplained = %g != delta_mse = %g"
                % (decomp_sum, total.point),
            )

        found[band] = BandDeltaMse(
            band=band,
            cells=cells,
            total=total,
            bias_sq=bias_sq,
            scale=scale,
            unexplained=unexplained,
        )

    for band in LEAD_BANDS:
        if band not in found:
            raise _err(
                name,
                "band=%s, group_by=ALL, a=post, b=ham, block_years=%d"
                % (band, EXPECTED_BLOCK_YEARS),
                "required row missing",
            )

    return tuple(found[band] for band in LEAD_BANDS)


def _cross_check_band_murphy(
    band_murphy: Dict[str, Dict[str, Tuple[float, float, float, float]]],
    band_pairs: Sequence[BandDeltaMse],
) -> None:
    """Verify band_pairs point estimates match band_summary (post - ham) differences."""
    labels = ("delta_mse", "delta_murphy_bias_sq", "delta_murphy_scale", "delta_murphy_unexplained")
    for entry in band_pairs:
        post_vals = band_murphy["post"][entry.band]
        ham_vals = band_murphy["ham"][entry.band]
        pair_vals = (
            entry.total.point,
            entry.bias_sq.point,
            entry.scale.point,
            entry.unexplained.point,
        )
        for col, p_val, h_val, pair_val in zip(labels, post_vals, ham_vals, pair_vals):
            diff = p_val - h_val
            if abs(diff - pair_val) > CROSS_TABLE_TOL:
                raise PlotDataError(
                    "band_pairs.csv [band=%s]: %s (%g) disagrees with band_summary.csv "
                    "post - ham (%g)" % (entry.band, col, pair_val, diff)
                )


def load_memory_data(input_dir: Path) -> MemoryPlotData:
    """Verify SHA-256 digests and load all three summary CSVs into MemoryPlotData."""
    verified = verify_input_checksums(input_dir)
    decoded: Dict[str, str] = {}
    for filename, raw in verified.items():
        try:
            decoded[filename] = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise PlotDataError("%s: file is not valid UTF-8" % filename)

    lead7 = parse_cell_metrics_text(decoded["cell_metrics.csv"], name="cell_metrics.csv")
    long_band, band_metrics, band_murphy = parse_band_summary_text(
        decoded["band_summary.csv"], name="band_summary.csv"
    )
    band_pairs = parse_band_pairs_text(decoded["band_pairs.csv"], name="band_pairs.csv")
    _cross_check_band_murphy(band_murphy, band_pairs)

    data = MemoryPlotData(
        seasonality=SeasonalityData(
            seasons=SEASONS,
            lead7=lead7,
            long_band=long_band,
            n_years=EXPECTED_N_YEARS,
            long_band_cells=LONG_SEASONALITY_CELLS,
        ),
        long_errors=LongErrorsData(
            bands=LEAD_BANDS,
            band_labels=LEAD_BAND_LABELS,
            metrics=band_metrics,
            delta_mse=band_pairs,
            n_years=EXPECTED_N_YEARS,
            block_years=EXPECTED_BLOCK_YEARS,
            draws=EXPECTED_DRAWS,
        ),
    )
    validate_memory_plot_data(data)
    return data


# ------------------------------------------------------- in-memory validation -

def _validate_seasonality_series(series: SeasonalitySeries, label: str) -> None:
    for field_name, vals, is_r in (
        ("post_r", series.post_r, True),
        ("ham_r", series.ham_r, True),
        ("post_nrmse", series.post_nrmse, False),
        ("ham_nrmse", series.ham_nrmse, False),
    ):
        if len(vals) != 12:
            raise PlotDataError("%s.%s must have 12 values, got %d" % (label, field_name, len(vals)))
        for idx, val in enumerate(vals):
            ctx = "%s[%d]" % (label, idx)
            if is_r:
                _check_r_bounds(float(val), "SeasonalityData", ctx, field_name)
            else:
                _check_non_negative(float(val), "SeasonalityData", ctx, field_name)


def validate_seasonality_data(data: SeasonalityData) -> None:
    if tuple(data.seasons) != SEASONS:
        raise PlotDataError("SeasonalityData.seasons must equal standard JFM..DJF order")
    if data.n_years != EXPECTED_N_YEARS:
        raise PlotDataError("SeasonalityData.n_years must be %d" % EXPECTED_N_YEARS)
    if data.long_band_cells != LONG_SEASONALITY_CELLS:
        raise PlotDataError("SeasonalityData.long_band_cells must be %d" % LONG_SEASONALITY_CELLS)
    _validate_seasonality_series(data.lead7, "lead7")
    _validate_seasonality_series(data.long_band, "long_band")


def _validate_interval(interval: DeltaMseInterval, ctx: str, field: str) -> None:
    for part, val in (("point", interval.point), ("low", interval.low), ("high", interval.high)):
        if not math.isfinite(float(val)):
            raise PlotDataError("LongErrorsData [%s]: non-finite %s.%s" % (ctx, field, part))
    if interval.low > interval.high:
        raise PlotDataError(
            "LongErrorsData [%s]: %s.low (%g) > high (%g)"
            % (ctx, field, interval.low, interval.high)
        )


def validate_long_errors_data(data: LongErrorsData) -> None:
    if tuple(data.bands) != LEAD_BANDS:
        raise PlotDataError("LongErrorsData.bands must be ascending %r" % (LEAD_BANDS,))
    if len(data.band_labels) != len(LEAD_BANDS):
        raise PlotDataError("LongErrorsData.band_labels must have 4 entries")
    if data.n_years != EXPECTED_N_YEARS:
        raise PlotDataError("LongErrorsData.n_years must be %d" % EXPECTED_N_YEARS)
    if data.block_years != EXPECTED_BLOCK_YEARS:
        raise PlotDataError("LongErrorsData.block_years must be %d" % EXPECTED_BLOCK_YEARS)
    if data.draws != EXPECTED_DRAWS:
        raise PlotDataError("LongErrorsData.draws must be %d" % EXPECTED_DRAWS)

    for field_name, vals, is_r in (
        ("post_r", data.metrics.post_r, True),
        ("ham_r", data.metrics.ham_r, True),
        ("post_sd_ratio", data.metrics.post_sd_ratio, False),
        ("ham_sd_ratio", data.metrics.ham_sd_ratio, False),
    ):
        if len(vals) != len(LEAD_BANDS):
            raise PlotDataError("LongErrorsData.metrics.%s must have 4 values" % field_name)
        for idx, val in enumerate(vals):
            ctx = "band=%s" % LEAD_BANDS[idx]
            if is_r:
                _check_r_bounds(float(val), "LongErrorsData", ctx, field_name)
            else:
                _check_non_negative(float(val), "LongErrorsData", ctx, field_name)

    if len(data.delta_mse) != len(LEAD_BANDS):
        raise PlotDataError("LongErrorsData.delta_mse must have 4 entries")
    for expected_band, entry in zip(LEAD_BANDS, data.delta_mse):
        if entry.band != expected_band:
            raise PlotDataError(
                "LongErrorsData.delta_mse band %r != expected %r" % (entry.band, expected_band)
            )
        exp_cells = BAND_EXPECTED_CELLS[expected_band]
        if entry.cells != exp_cells:
            raise PlotDataError(
                "LongErrorsData.delta_mse [%s]: cells = %d != %d"
                % (expected_band, entry.cells, exp_cells)
            )
        ctx = "band=%s" % expected_band
        _validate_interval(entry.total, ctx, "total")
        _validate_interval(entry.bias_sq, ctx, "bias_sq")
        _validate_interval(entry.scale, ctx, "scale")
        _validate_interval(entry.unexplained, ctx, "unexplained")
        decomp_sum = entry.bias_sq.point + entry.scale.point + entry.unexplained.point
        if abs(decomp_sum - entry.total.point) > MURPHY_IDENTITY_TOL:
            raise PlotDataError(
                "LongErrorsData [%s]: Murphy decomposition sum %g != total %g"
                % (ctx, decomp_sum, entry.total.point)
            )


def validate_memory_plot_data(data: MemoryPlotData) -> None:
    validate_seasonality_data(data.seasonality)
    validate_long_errors_data(data.long_errors)


# -------------------------------------------------------------- plotting core -

def _require_plotting_libs():
    """Import numpy and headless matplotlib Agg primitives lazily."""
    import numpy as np
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    return np, matplotlib, Figure, FigureCanvasAgg, GridSpec, Line2D


def _rc_params() -> Dict[str, object]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#333333",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.unicode_minus": True,
    }


def _style_axes(ax, grid_axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.75)
        ax.spines[side].set_color("#333333")
    ax.grid(True, axis=grid_axis, color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.0, width=0.75)


def _compute_limits(
    arrays: Iterable[Sequence[float]],
    pad: float = 0.08,
    include: Sequence[float] = (),
    lo_floor: Optional[float] = None,
    hi_cap: Optional[float] = None,
) -> Tuple[float, float]:
    vals: List[float] = []
    for arr in arrays:
        for v in arr:
            fv = float(v)
            if math.isfinite(fv):
                vals.append(fv)
    if not vals:
        raise PlotDataError("no finite values available to scale an axis")
    lo = min(vals + [float(x) for x in include])
    hi = max(vals + [float(x) for x in include])
    span = hi - lo
    if span <= 0.0:
        span = 1.0
    lo -= pad * span
    hi += pad * span
    if lo_floor is not None:
        lo = max(lo, lo_floor)
    if hi_cap is not None:
        hi = min(hi, hi_cap)
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def build_seasonality_figure(data: SeasonalityData):
    """Build the 2x2 seasonality figure purely in memory (headless Agg Figure)."""
    validate_seasonality_data(data)
    np, matplotlib, Figure, FigureCanvasAgg, GridSpec, Line2D = _require_plotting_libs()

    x = np.arange(len(data.seasons), dtype=float)
    r_ylim = _compute_limits(
        (
            data.lead7.post_r,
            data.lead7.ham_r,
            data.long_band.post_r,
            data.long_band.ham_r,
        ),
        pad=0.08,
        include=(0.0, 0.5),
        lo_floor=-1.05,
        hi_cap=1.05,
    )
    nrmse_ylim = _compute_limits(
        (
            data.lead7.post_nrmse,
            data.lead7.ham_nrmse,
            data.long_band.post_nrmse,
            data.long_band.ham_nrmse,
        ),
        pad=0.08,
        include=(1.0,),
        lo_floor=0.0,
    )

    with matplotlib.rc_context(_rc_params()):
        fig = Figure(figsize=(8.8, 5.8), dpi=DPI, facecolor="white")
        FigureCanvasAgg(fig)
        gs = GridSpec(
            2, 2,
            figure=fig,
            left=0.082,
            right=0.975,
            top=0.870,
            bottom=0.195,
            wspace=0.22,
            hspace=0.25,
        )

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])

        panel_specs = (
            (ax_a, data.lead7.post_r, data.lead7.ham_r, True, False,
             "(a) Lead 7 correlation"),
            (ax_b, data.lead7.post_nrmse, data.lead7.ham_nrmse, False, False,
             "(b) Lead 7 NRMSE"),
            (ax_c, data.long_band.post_r, data.long_band.ham_r, True, True,
             "(c) Leads 13\u201323 correlation"),
            (ax_d, data.long_band.post_nrmse, data.long_band.ham_nrmse, False, True,
             "(d) Leads 13\u201323 NRMSE"),
        )

        for ax, post_vals, ham_vals, is_r, is_bottom, title in panel_specs:
            _style_axes(ax, grid_axis="both")
            for model, vals in (("post", post_vals), ("ham", ham_vals)):
                st = MODEL_STYLE[model]
                ax.plot(
                    x,
                    np.asarray(vals, dtype=float),
                    color=st["color"],
                    linestyle=st["linestyle"],
                    linewidth=1.6,
                    marker=st["marker"],
                    markersize=st["markersize"],
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    zorder=st["zorder"],
                )
            if is_r:
                ax.axhline(0.0, color="#B0B0B0", linewidth=0.75, linestyle="-", zorder=1.0)
                ax.axhline(0.5, color="#555555", linewidth=0.95, linestyle="--", zorder=1.5)
                ax.set_ylim(*r_ylim)
                ax.set_ylabel("Pearson r")
            else:
                ax.axhline(1.0, color="#555555", linewidth=0.95, linestyle="--", zorder=1.5)
                ax.set_ylim(*nrmse_ylim)
                ax.set_ylabel("NRMSE (RMSE / $\\sigma_{\\mathrm{obs}}$)")

            ax.set_xlim(-0.45, float(len(data.seasons) - 1) + 0.45)
            ax.set_xticks(x)
            if is_bottom:
                ax.set_xticklabels(list(data.seasons), rotation=45, ha="right", rotation_mode="anchor")
                ax.set_xlabel("Target season (3-month mean)", labelpad=5.0)
            else:
                ax.set_xticklabels(list(data.seasons))
                ax.tick_params(axis="x", labelbottom=False)
            ax.set_title(title, loc="left", pad=6.0)

        handles = [
            Line2D(
                [0], [0],
                color=MODEL_STYLE[m]["color"],
                linestyle=MODEL_STYLE[m]["linestyle"],
                linewidth=1.6,
                marker=MODEL_STYLE[m]["marker"],
                markersize=MODEL_STYLE[m]["markersize"],
                markeredgecolor="white",
                markeredgewidth=0.5,
                label=MODEL_STYLE[m]["label_season"],
            )
            for m in MODELS
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.525, 0.985),
            bbox_transform=fig.transFigure,
            ncol=2,
            frameon=False,
            handlelength=2.4,
            columnspacing=1.8,
            fontsize=8.4,
        )

        footnote = (
            "GODAS 1984\u20132017 (34 target years), cell-wise metrics averaged equally over "
            "leads 13\u201323 in (c, d), non-causal.\n"
            "Dashed lines mark r = 0.5 and NRMSE = 1.0."
        )
        fig.text(
            0.082, 0.015, footnote,
            ha="left", va="bottom",
            fontsize=7.4, color="#333333", linespacing=1.30,
        )
    return fig


def build_long_errors_figure(data: LongErrorsData):
    """Build the 3-panel composite long-lead error figure purely in memory (no dual y-axis)."""
    validate_long_errors_data(data)
    np, matplotlib, Figure, FigureCanvasAgg, GridSpec, Line2D = _require_plotting_libs()

    x = np.arange(len(data.bands), dtype=float)
    r_min = min(min(data.metrics.post_r), min(data.metrics.ham_r))
    r_include = (0.0, 0.5) if r_min <= 0.15 else (0.5,)
    r_ylim = _compute_limits(
        (data.metrics.post_r, data.metrics.ham_r),
        pad=0.10,
        include=r_include,
        lo_floor=-1.05,
        hi_cap=1.05,
    )
    sd_ylim = _compute_limits(
        (data.metrics.post_sd_ratio, data.metrics.ham_sd_ratio),
        pad=0.10,
        include=(1.0,),
        lo_floor=0.0,
    )

    dmse_values: List[float] = []
    for entry in data.delta_mse:
        for attr, _, _, _, _, _, _, _, _ in MURPHY_ITEMS:
            iv = getattr(entry, attr)
            dmse_values.extend((iv.point, iv.low, iv.high))
    dmse_ylim = _compute_limits((dmse_values,), pad=0.10, include=(0.0,))

    with matplotlib.rc_context(_rc_params()):
        fig = Figure(figsize=(9.4, 5.4), dpi=DPI, facecolor="white")
        FigureCanvasAgg(fig)
        gs = GridSpec(
            2, 2,
            figure=fig,
            width_ratios=[1.0, 1.35],
            height_ratios=[1.0, 1.0],
            left=0.082,
            right=0.980,
            top=0.810,
            bottom=0.175,
            wspace=0.26,
            hspace=0.30,
        )

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[:, 1])

        # (a) Correlation by lead band
        _style_axes(ax_a, grid_axis="both")
        for model, vals in (("post", data.metrics.post_r), ("ham", data.metrics.ham_r)):
            st = MODEL_STYLE[model]
            ax_a.plot(
                x, np.asarray(vals, dtype=float),
                color=st["color"], linestyle=st["linestyle"], linewidth=1.6,
                marker=st["marker"], markersize=st["markersize"],
                markeredgecolor="white", markeredgewidth=0.5, zorder=st["zorder"],
            )
        ax_a.axhline(0.5, color="#555555", linewidth=0.95, linestyle="--", zorder=1.5)
        if r_ylim[0] <= 0.0 <= r_ylim[1]:
            ax_a.axhline(0.0, color="#B0B0B0", linewidth=0.75, linestyle="-", zorder=1.0)
        ax_a.set_xlim(-0.35, float(len(data.bands) - 1) + 0.35)
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(list(data.band_labels))
        ax_a.tick_params(axis="x", labelbottom=False)
        ax_a.set_ylim(*r_ylim)
        ax_a.set_ylabel("Pearson r")
        ax_a.set_title("(a) Correlation by lead band", loc="left", pad=6.0)

        # (b) Amplitude ratio by lead band
        _style_axes(ax_b, grid_axis="both")
        for model, vals in (
            ("post", data.metrics.post_sd_ratio),
            ("ham", data.metrics.ham_sd_ratio),
        ):
            st = MODEL_STYLE[model]
            ax_b.plot(
                x, np.asarray(vals, dtype=float),
                color=st["color"], linestyle=st["linestyle"], linewidth=1.6,
                marker=st["marker"], markersize=st["markersize"],
                markeredgecolor="white", markeredgewidth=0.5, zorder=st["zorder"],
            )
        ax_b.axhline(1.0, color="#555555", linewidth=0.95, linestyle="--", zorder=1.5)
        ax_b.set_xlim(-0.35, float(len(data.bands) - 1) + 0.35)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(list(data.band_labels))
        ax_b.set_ylim(*sd_ylim)
        ax_b.set_ylabel("SD ratio ($\\sigma_{\\mathrm{p}} / \\sigma_{\\mathrm{o}}$)")
        ax_b.set_xlabel("Lead band (months)", labelpad=5.0)
        ax_b.set_title("(b) Amplitude ratio by lead band", loc="left", pad=6.0)

        # (c) Paired Delta-MSE decomposition (FNO - Ham)
        _style_axes(ax_c, grid_axis="y")
        ax_c.axhline(0.0, color="#333333", linewidth=1.05, linestyle="-", zorder=1.5)
        for sep in (0.5, 1.5, 2.5):
            ax_c.axvline(sep, color="#D4D4D4", linewidth=0.8, linestyle=":", zorder=1.0)

        for band_idx, entry in enumerate(data.delta_mse):
            for attr, _, color, marker, offset, lw, ms, cap_half, zorder in MURPHY_ITEMS:
                iv = getattr(entry, attr)
                xp = float(band_idx) + offset
                # Draw explicit [low, high] interval + caps independently of point estimate.
                ax_c.plot(
                    [xp, xp], [iv.low, iv.high],
                    color=color, linewidth=lw, solid_capstyle="butt", zorder=zorder - 0.2,
                )
                ax_c.plot(
                    [xp - cap_half, xp + cap_half], [iv.low, iv.low],
                    color=color, linewidth=lw * 0.9, solid_capstyle="butt", zorder=zorder - 0.2,
                )
                ax_c.plot(
                    [xp - cap_half, xp + cap_half], [iv.high, iv.high],
                    color=color, linewidth=lw * 0.9, solid_capstyle="butt", zorder=zorder - 0.2,
                )
                ax_c.plot(
                    [xp], [iv.point],
                    linestyle="none", marker=marker, markersize=ms,
                    color=color, markeredgecolor="white", markeredgewidth=0.5,
                    zorder=zorder,
                )

        ax_c.set_xlim(-0.5, float(len(data.bands) - 1) + 0.5)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(list(data.band_labels))
        ax_c.set_ylim(*dmse_ylim)
        ax_c.set_ylabel("\u0394MSE (\u00b0C\u00b2)")
        ax_c.set_xlabel("Lead band (months)", labelpad=5.0)
        ax_c.set_title("(c) Paired \u0394MSE decomposition (FNO \u2212 Ham)", loc="left", pad=6.0)

        # Left column legend above (a)
        left_handles = [
            Line2D(
                [0], [0],
                color=MODEL_STYLE[m]["color"],
                linestyle=MODEL_STYLE[m]["linestyle"],
                linewidth=1.6,
                marker=MODEL_STYLE[m]["marker"],
                markersize=MODEL_STYLE[m]["markersize"],
                markeredgecolor="white",
                markeredgewidth=0.5,
                label=MODEL_STYLE[m]["label_short"],
            )
            for m in MODELS
        ]
        fig.legend(
            handles=left_handles,
            loc="lower left",
            bbox_to_anchor=(0.078, 0.885),
            bbox_transform=fig.transFigure,
            ncol=2,
            frameon=False,
            handlelength=1.9,
            handletextpad=0.45,
            columnspacing=0.95,
            borderpad=0.2,
            fontsize=7.8,
        )

        # Right column legend above (c)
        right_handles = [
            Line2D(
                [0], [0],
                color=color,
                linestyle="-",
                linewidth=lw,
                marker=marker,
                markersize=ms,
                markeredgecolor="white",
                markeredgewidth=0.5,
                label=label,
            )
            for _, label, color, marker, _, lw, ms, _, _ in MURPHY_ITEMS
        ]
        fig.legend(
            handles=right_handles,
            loc="lower left",
            bbox_to_anchor=(0.523, 0.885),
            bbox_transform=fig.transFigure,
            ncol=2,
            frameon=False,
            handlelength=1.8,
            handletextpad=0.45,
            columnspacing=1.4,
            labelspacing=0.35,
            borderpad=0.2,
            fontsize=8.0,
        )

        footnote = (
            "GODAS 1984\u20132017 (34 target years), cell-wise metrics averaged equally per band, "
            "non-causal.\n"
            "Difference = FNO \u2212 Ham. Bars show 95% paired 3-year block-bootstrap intervals "
            "(10,000 draws)."
        )
        fig.text(
            0.082, 0.015, footnote,
            ha="left", va="bottom",
            fontsize=7.4, color="#333333", linespacing=1.30,
        )
    return fig


def _render_figure_to_png_bytes(fig, filename: str) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, format="png", metadata={"Software": None})
    payload = buf.getvalue()
    if not payload.startswith(PNG_MAGIC):
        raise PlotOutputError("%s: rendered output is not a valid PNG" % filename)
    if len(payload) >= MAX_PNG_BYTES:
        raise PlotOutputError(
            "%s: rendered PNG size %d bytes exceeds limit %d"
            % (filename, len(payload), MAX_PNG_BYTES)
        )
    return payload


def _check_out_dir_non_overwrite(out_dir: Path) -> None:
    if os.path.lexists(str(out_dir)) and not out_dir.is_dir():
        raise PlotOutputError("output target '%s' exists and is not a directory" % out_dir.name)
    existing = [fn for fn in FIGURE_FILES if os.path.lexists(str(out_dir / fn))]
    if existing:
        raise PlotOutputError(
            "refusing to overwrite existing output file(s): %s" % ", ".join(existing)
        )


def write_figures(data: MemoryPlotData, out_dir: Path) -> Tuple[Path, Path]:
    """Render and exclusively write seasonality.png and long_errors.png without overwriting."""
    validate_memory_plot_data(data)
    out_path = Path(out_dir)
    _check_out_dir_non_overwrite(out_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig_season = build_seasonality_figure(data.seasonality)
        png_season = _render_figure_to_png_bytes(fig_season, "seasonality.png")
        fig_errors = build_long_errors_figure(data.long_errors)
        png_errors = _render_figure_to_png_bytes(fig_errors, "long_errors.png")

    if caught:
        sys.stderr.write(
            "plot_memory.py: note: suppressed %d plotting warning(s)\n" % len(caught)
        )

    staged_payloads = (
        ("seasonality.png", png_season),
        ("long_errors.png", png_errors),
    )

    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise PlotOutputError("unable to create output directory '%s'" % out_path.name)

    _check_out_dir_non_overwrite(out_path)

    created_targets: List[Path] = []
    try:
        for fn, payload in staged_payloads:
            target = out_path / fn
            try:
                with open(str(target), "xb") as fh:
                    created_targets.append(target)
                    fh.write(payload)
            except FileExistsError:
                raise PlotOutputError("refusing to overwrite existing output file(s): %s" % fn)
            except OSError:
                raise PlotOutputError("%s: unable to write output file" % fn)
    except Exception:
        for created in created_targets:
            try:
                created.unlink()
            except OSError:
                pass
        raise

    return out_path / "seasonality.png", out_path / "long_errors.png"


# ---------------------------------------------------------------------- CLI ---

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate seasonality.png and long_errors.png from SHA-256 verified "
            "Nino3.4 calendar summary CSVs without overwriting existing outputs."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Input directory containing verified calendar summary CSVs (default: results/nino34/calendar)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for PNG figures; fails if target files already exist",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        data = load_memory_data(args.input)
        write_figures(data, args.out)
    except (PlotDataError, PlotOutputError) as exc:
        sys.stderr.write("plot_memory.py: error: %s\n" % exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
