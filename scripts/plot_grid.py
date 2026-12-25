"""Figures for the Nino3.4 lead x target-season grid study (summary CSVs only).

Usage
    python scripts/plot_grid.py --ocean results/nino34/grid
        --atm results/nino34/grid_atmosphere --winter results/nino34/fno_winter
        --out results/nino34/figures

Inputs (summary CSVs only; no .npz / .json / NetCDF / weights are read)
    --ocean   score_grid.py output: leads.csv, cells.csv, optional paired_cells.csv
    --atm     grid_aux.py output: leads.csv
    --winter  fno_winter_aux.py output: paired.csv
Outputs (three PNG files, overwritten if present; nothing else is left behind)
    lead_skill.png    Fig. 1  r and RMSE versus lead (1..23), 12-season mean
    season_skill.png  Fig. 2  lead (2..23) x target-season matrices of r and delta-r
    predictors.png    Fig. 3  (a) DJF lead-7 forest plot of added predictors,
                              (b) RMSE change versus lead for the main predictors
All inputs are validated first; the PNGs are rendered into a temporary
sub-directory of --out and moved into place only after all three rendered, so
a validation or rendering failure leaves existing outputs untouched.  The final
three moves are not transactional: a failure during them (e.g. a file held open
by a viewer on Windows) could leave a mixed old/new set.  Warnings raised by the
plotting libraries are suppressed and reported as a generic count (no paths).

Conventions
    * Ocean figures: GODAS 1984-2017, n = 34 years; FNO+Transformer = 3-seed mean
      (post = fine-tuned on SODA, pre = pre-trained on CMIP5); ham = the original
      authors' archived 40-member CNN ensemble (so FNO-vs-Ham differences cannot
      be attributed to architecture alone); persistence = same-definition anomaly
      ending at the last input month.  Lead statistics are equal-weight means
      over the 12 target seasons.
    * Lead-1 caveat: lead 1 is a 2-month-mean target (the FNO training labels
      are reconstructed from SSTa; Ham and persistence are unaffected); leads
      2..23 are 3-month-mean targets.  Lead 1 is drawn as separate open markers,
      never connected to the L2..23 lines, behind a grey separator.  Fig. 2
      contains leads 2..23 only.
    * delta-r = r(post) - r(ham): positive = FNO fine-tuned has the higher
      correlation, negative = Ham CNN higher.  Dots in Fig. 2(b) mark cells
      whose 95% 3-year block-bootstrap interval excludes 0; exploratory and
      not corrected for multiple comparisons.
    * RMSE differences (Fig. 3) are experiment minus B0_raw in degC, so
      negative = lower RMSE than B0_raw = better.  All contrasts are against
      B0_raw; B0_cal (ocean-only linear correction) is shown as a reference row
      / line, and the gain over calibration alone is the difference to it.  The
      95% intervals are bootstrap percentile intervals of the difference and
      need not contain the point estimate; point and interval are drawn
      separately.
    * The winter evaluation (2000-2017, n = 18) and the atmospheric lead grid
      (2000-2017) are not comparable with the 1984-2017 ocean figures.
    * Colours are assigned per figure, not shared between figures.
    * Blank r in score_grid CSVs (undefined correlation) is drawn as a gap and
      reported in a footnote.  Any other blank / non-numeric / non-finite
      value, any missing or duplicate key raises PlotDataError (file base name
      and key only; no paths are ever printed).
    * Aggregate rows ("2-23" in grid_aux leads.csv), the "zero" method and all
      *negctrl* experiments are never plotted.
    * Synthetic provenance: if a proper subset (not all) of --ocean, --atm,
      --winter contains .synthetic-plot-input, plot_grid.py rejects the run
      with PlotDataError before loading CSVs or writing outputs.  If all three
      contain it, all three PNGs display a top "SYNTHETIC TEST DATA" banner;
      if none contain it, normal behavior is unchanged.
"""
import argparse
import csv
import math
import os
import re
import shutil
import sys
import tempfile
import textwrap
import warnings
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FIGURE_FILES = ("lead_skill.png", "season_skill.png", "predictors.png")
DPI = 200
SYNTHETIC_MARKER = ".synthetic-plot-input"
SYNTHETIC_BANNER = "SYNTHETIC TEST DATA"
_BANNER_BG = "#B00020"
_BANNER_EDGE = "#6E0014"

ALL_LEADS = tuple(range(1, 24))
MIX_LEADS = tuple(range(2, 24))  # 3-month-target leads
N_LEADS = len(ALL_LEADS)
N_MIX = len(MIX_LEADS)
SEASONS_3 = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
SEASONS_2 = ("JF", "FM", "MA", "AM", "MJ", "JJ", "JA", "AS", "SO", "ON", "ND", "DJ")
N_YEARS_OCEAN = 34
N_TEST_WINTER = 18
PRIMARY_BLOCK = 3
DELTA_TOL = 1e-9
OVERALL_LABEL = "2-23"
OVERALL_CELLS = 264
LEAD_CELLS = 12
MAIN_MEMBER = "ens3_mean"
BASELINE_EXP = "B0_raw"
REFERENCE_EXP = "B0_cal"
OPTIONAL_EXP = "B1_soi"
XLIM = (0.0, 23.8)
NAN_LIST_LIMIT = 40

HAM_NOTE = ("FNO+Transformer averages three seeds. The archived Ham CNN averages 40 members. "
            "Ensemble size and training also differ.")

METHOD_ORDER = ("post", "pre", "ham", "persistence")
METHOD_STYLE = {
    "post": {"label": "FNO+Transformer\nfine-tuned (SODA)", "color": "#D55E00",
             "marker": "o", "ls": "-"},
    "pre": {"label": "FNO+Transformer\npre-trained (CMIP5)", "color": "#0072B2",
            "marker": "s", "ls": "--"},
    "ham": {"label": "Ham et al.\nCNN ensemble", "color": "#009E73",
            "marker": "^", "ls": "-."},
    "persistence": {"label": "Persistence", "color": "#555555",
                    "marker": "v", "ls": ":"},
}

PANEL_A_ORDER = ("B1_soi", "B2_slp", "B12_pressure", "B3_olr_index", "B3_olr_boxes", "B4_joint")
PANEL_A_REQUIRED = (REFERENCE_EXP, "B2_slp", "B12_pressure", "B3_olr_index", "B3_olr_boxes", "B4_joint")
PANEL_B_EXPS = ("B2_slp", "B12_pressure", "B3_olr_index", "B3_olr_boxes", "B4_joint")
EXP_STYLE = {
    "B0_cal": {"label": "B0_cal\nOcean only",
               "color": "#7F7F7F", "marker": "s", "ls": "-"},
    "B1_soi": {"label": "B1 SOI", "color": "#0072B2", "marker": "D", "ls": "-"},
    "B2_slp": {"label": "B2 SLP gradient", "color": "#E69F00", "marker": "o", "ls": "-"},
    "B12_pressure": {"label": "B12 SOI +\nSLP gradient", "color": "#56B4E9",
                     "marker": "s", "ls": "--"},
    "B3_olr_index": {"label": "B3 OLR index", "color": "#009E73", "marker": "^", "ls": "-."},
    "B3_olr_boxes": {"label": "B3 OLR boxes", "color": "#CC79A7", "marker": "v", "ls": ":"},
    "B4_joint": {"label": "B4 joint\n(pressure + OLR)", "color": "#000000",
                 "marker": "D", "ls": "-"},
}


class PlotDataError(ValueError):
    """Raised for any missing / malformed / inconsistent summary-CSV content."""


# ------------------------------------------------------------------ reading ---

def _err(name, ctx, msg):
    return PlotDataError("%s [%s]: %s" % (name, ctx, msg) if ctx else "%s: %s" % (name, msg))


def _note(msg):
    """One-line stderr note (never contains a path)."""
    sys.stderr.write("plot_grid.py: note: %s\n" % msg)


def read_csv_rows(path, required):
    """Read a CSV into a list of {column: stripped string}; validate header and widths."""
    path = Path(path)
    name = path.name
    if not path.is_file():
        raise PlotDataError("%s: file not found" % name)
    rows = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                raise PlotDataError("%s: file is empty" % name)
            header = [h.strip() for h in header]
            if len(set(header)) != len(header):
                raise PlotDataError("%s: duplicate column names in header" % name)
            missing = [c for c in required if c not in header]
            if missing:
                raise PlotDataError("%s: missing column(s) %s" % (name, ", ".join(missing)))
            for rec in reader:
                if not rec or all(not x.strip() for x in rec):
                    continue
                if len(rec) != len(header):
                    raise PlotDataError("%s: a row has %d fields, expected %d"
                                        % (name, len(rec), len(header)))
                rows.append(dict(zip(header, [x.strip() for x in rec])))
    except (UnicodeDecodeError, csv.Error):
        raise PlotDataError("%s: file is not valid UTF-8 CSV" % name)
    if not rows:
        raise PlotDataError("%s: no data rows" % name)
    return rows


def parse_int(raw, name, ctx, field, lo, hi):
    """Plain non-negative integer (no sign, no leading zeros) within [lo, hi]."""
    s = (raw or "").strip()
    if not re.fullmatch(r"0|[1-9][0-9]*", s):
        raise _err(name, ctx, "column '%s' must be a plain integer, got %r" % (field, s[:30]))
    v = int(s)
    if v < lo or v > hi:
        raise _err(name, ctx, "column '%s' = %d outside %d..%d" % (field, v, lo, hi))
    return v


def parse_float(raw, name, ctx, field, allow_blank=False):
    """Finite float; blank gives NaN only when allow_blank, else an error."""
    s = (raw or "").strip()
    if s == "":
        if allow_blank:
            return math.nan
        raise _err(name, ctx, "blank value in column '%s'" % field)
    try:
        v = float(s)
    except ValueError:
        raise _err(name, ctx, "non-numeric value in column '%s': %r" % (field, s[:30]))
    if not math.isfinite(v):
        raise _err(name, ctx, "non-finite value in column '%s'" % field)
    return v


def _need_dir(path, role):
    path = Path(path)
    if not path.is_dir():
        raise PlotDataError("%s directory '%s' not found" % (role, path.name))
    return path


def _has_synthetic_marker(directory):
    return os.path.lexists(str(Path(directory) / SYNTHETIC_MARKER))


def check_synthetic_inputs(ocean_dir, atm_dir, winter_dir):
    """Return True if all three dirs are marked synthetic, False if none are.

    Raises PlotDataError (without leaking paths) if only a subset is marked.
    """
    roles = (("ocean", ocean_dir), ("atmosphere", atm_dir), ("winter", winter_dir))
    status = [(role, _has_synthetic_marker(d)) for role, d in roles]
    marked = [role for role, is_marked in status if is_marked]
    unmarked = [role for role, is_marked in status if not is_marked]
    if marked and unmarked:
        raise PlotDataError(
            "mixed synthetic and unmarked inputs are forbidden "
            "(marker %s present in: %s; absent in: %s)"
            % (SYNTHETIC_MARKER, ", ".join(marked), ", ".join(unmarked))
        )
    return bool(marked)


# ------------------------------------------------------------------ loaders ---

def load_ocean_leads(path):
    """Read the lead curves and the zero-anomaly RMSE reference.

    Index 0 is lead 1.  Blank r becomes NaN (documented undefined correlation);
    blank RMSE is an error. The zero-anomaly forecast has undefined correlation.
    """
    name = Path(path).name
    rows = read_csv_rows(path, ("lead", "method", "target_months", "n_seasons", "r", "rmse"))
    seen = set()
    data = {}
    for row in rows:
        method = row["method"]
        ctx = "lead=%s, method=%s" % (row["lead"][:10], method[:20])
        lead = parse_int(row["lead"], name, ctx, "lead", 1, N_LEADS)
        key = (lead, method)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)
        tm = parse_int(row["target_months"], name, ctx, "target_months", 1, 12)
        if tm != (2 if lead == 1 else 3):
            raise _err(name, ctx, "target_months = %d does not match the lead definition" % tm)
        parse_int(row["n_seasons"], name, ctx, "n_seasons", 12, 12)
        rmse = parse_float(row["rmse"], name, ctx, "rmse")
        r = parse_float(row["r"], name, ctx, "r", allow_blank=True)
        if method in METHOD_ORDER + ("zero",):
            data.setdefault(method, {})[lead] = (r, rmse)
    out = {}
    for m in METHOD_ORDER + ("zero",):
        for lead in ALL_LEADS:
            if lead not in data.get(m, {}):
                raise _err(name, "lead=%d, method=%s" % (lead, m), "required row missing")
        out[m] = {"r": np.array([data[m][L][0] for L in ALL_LEADS], dtype=float),
                  "rmse": np.array([data[m][L][1] for L in ALL_LEADS], dtype=float)}
    return out


def load_ocean_cells(path):
    """score_grid cells.csv -> {"post": r[22, 12], "ham": r[22, 12]} (rows = lead 2..23).

    Columns = start month 1..12 (season label asserted).  Lead 1 is validated but
    never returned.  Undefined r (blank) is NaN.
    """
    name = Path(path).name
    rows = read_csv_rows(path, ("lead", "month", "season", "target_months", "method", "n",
                                "r", "rmse"))
    seen = set()
    r = {m: np.full((N_MIX, 12), np.nan) for m in ("post", "ham")}
    have = {m: np.zeros((N_MIX, 12), dtype=bool) for m in ("post", "ham")}
    for row in rows:
        method = row["method"]
        ctx = "lead=%s, month=%s, method=%s" % (row["lead"][:10], row["month"][:10], method[:20])
        lead = parse_int(row["lead"], name, ctx, "lead", 1, N_LEADS)
        month = parse_int(row["month"], name, ctx, "month", 1, 12)
        key = (lead, month, method)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)
        want_season = (SEASONS_2 if lead == 1 else SEASONS_3)[month - 1]
        if row["season"] != want_season:
            raise _err(name, ctx, "season label %r != expected %r" % (row["season"][:10],
                                                                       want_season))
        tm = parse_int(row["target_months"], name, ctx, "target_months", 1, 12)
        if tm != (2 if lead == 1 else 3):
            raise _err(name, ctx, "target_months = %d does not match the lead definition" % tm)
        parse_int(row["n"], name, ctx, "n", N_YEARS_OCEAN, N_YEARS_OCEAN)
        parse_float(row["rmse"], name, ctx, "rmse")
        val = parse_float(row["r"], name, ctx, "r", allow_blank=True)
        if lead >= 2 and method in r:
            r[method][lead - 2, month - 1] = val
            have[method][lead - 2, month - 1] = True
    for m in r:
        if not have[m].all():
            i, j = [int(x[0]) for x in np.nonzero(~have[m])]
            raise _err(name, "lead=%d, month=%d, method=%s" % (i + 2, j + 1, m),
                       "required row missing")
    return r


def cell_delta_r(cells):
    """delta-r = r(post) - r(ham) per (lead 2..23, month); NaN where either is undefined."""
    return cells["post"] - cells["ham"]


def load_paired_cells(path, cells):
    """Optional overlay mask from score_grid paired_cells.csv.

    Returns None if the file does not exist.  Otherwise returns
    (excludes_zero[22, 12] bool, n_ci_undefined).  Only block_years == 3 and
    leads 2..23 are used.  delta_r must equal r(post) - r(ham) of cells.csv
    within 1e-9; blank delta_r/r_low/r_high (all three) is allowed only when
    the interval is undefined (no dot); r_low <= r_high is required.
    """
    path = Path(path)
    if not path.is_file():
        return None
    name = path.name
    rows = read_csv_rows(path, ("lead", "month", "season", "block_years", "delta_r",
                                "r_low", "r_high"))
    expected = cell_delta_r(cells)
    seen = set()
    used = set()
    low = np.full((N_MIX, 12), np.nan)
    high = np.full((N_MIX, 12), np.nan)
    n_undef = 0
    for row in rows:
        ctx = "lead=%s, month=%s, block_years=%s" % (row["lead"][:10], row["month"][:10],
                                                     row["block_years"][:10])
        lead = parse_int(row["lead"], name, ctx, "lead", 1, N_LEADS)
        month = parse_int(row["month"], name, ctx, "month", 1, 12)
        block = parse_int(row["block_years"], name, ctx, "block_years", 1, 1000)
        key = (lead, month, block)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)
        if block != PRIMARY_BLOCK or lead < 2:
            continue
        if row["season"] != SEASONS_3[month - 1]:
            raise _err(name, ctx, "season label does not match the month")
        d = parse_float(row["delta_r"], name, ctx, "delta_r", allow_blank=True)
        lo = parse_float(row["r_low"], name, ctx, "r_low", allow_blank=True)
        hi = parse_float(row["r_high"], name, ctx, "r_high", allow_blank=True)
        i, j = lead - 2, month - 1
        used.add((i, j))
        blanks = [math.isnan(d), math.isnan(lo), math.isnan(hi)]
        if any(blanks) and not all(blanks):
            raise _err(name, ctx, "delta_r, r_low, r_high must be all blank or all numeric")
        if all(blanks):
            n_undef += 1
            continue
        if math.isnan(expected[i, j]):
            raise _err(name, ctx, "interval given although r is undefined in cells.csv")
        if abs(d - expected[i, j]) > DELTA_TOL:
            raise _err(name, ctx, "delta_r disagrees with r(post) - r(ham) of cells.csv")
        if lo > hi:
            raise _err(name, ctx, "r_low > r_high")
        low[i, j], high[i, j] = lo, hi
    if len(used) != N_MIX * 12:
        raise _err(name, "block_years=%d" % PRIMARY_BLOCK, "expected %d cells for leads 2..23, "
                   "found %d" % (N_MIX * 12, len(used)))
    with np.errstate(invalid="ignore"):
        excl = (low > 0.0) | (high < 0.0)
    return excl, n_undef


def load_atm_leads(path):
    """grid_aux leads.csv -> {"delta": {exp: [23]}, "n_min", "n_max"}.

    Experiments: PANEL_B_EXPS plus the reference B0_cal (all required for leads 1..23).
    The aggregate row (label "2-23", cells = 264) is dropped by exact label; any
    other non-integer label, or a wrong cell count, raises.
    """
    name = Path(path).name
    rows = read_csv_rows(path, ("lead", "experiment", "cells", "n_mean", "delta_raw"))
    wanted = PANEL_B_EXPS + (REFERENCE_EXP,)
    seen = set()
    delta = {e: {} for e in wanted}
    n_vals = []
    for row in rows:
        label, exp = row["lead"], row["experiment"]
        ctx = "lead=%s, experiment=%s" % (label[:10], exp[:30])
        key = (label, exp)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)
        cells = parse_int(row["cells"], name, ctx, "cells", 1, 100000)
        if label == OVERALL_LABEL:
            if cells != OVERALL_CELLS:
                raise _err(name, ctx, "aggregate row must have cells = %d" % OVERALL_CELLS)
            continue
        if not re.fullmatch(r"[1-9][0-9]*", label) or not 1 <= int(label) <= N_LEADS:
            raise _err(name, ctx, "unexpected lead label %r" % label[:10])
        lead = int(label)
        if cells != LEAD_CELLS:
            raise _err(name, ctx, "per-lead row must have cells = %d" % LEAD_CELLS)
        if exp in delta:
            d = parse_float(row["delta_raw"], name, ctx, "delta_raw")
            n_mean = parse_float(row["n_mean"], name, ctx, "n_mean")
            if not 0.0 < n_mean <= N_TEST_WINTER:
                raise _err(name, ctx, "n_mean outside (0, %d]" % N_TEST_WINTER)
            delta[exp][lead] = d
            n_vals.append(n_mean)
    out = {}
    for exp in wanted:
        for lead in ALL_LEADS:
            if lead not in delta[exp]:
                raise _err(name, "lead=%d, experiment=%s" % (lead, exp), "required row missing")
        out[exp] = np.array([delta[exp][L] for L in ALL_LEADS], dtype=float)
    result = {"delta": out, "n_min": float(min(n_vals)), "n_max": float(max(n_vals))}
    # A mean alone cannot establish how many seasons have each sample size.
    cells_file = Path(path).with_name("cells.csv")
    if cells_file.is_file():
        by_lead = {lead: {} for lead in ALL_LEADS}
        for row in read_csv_rows(cells_file, ("lead", "month", "n", "experiment")):
            if row["experiment"] != BASELINE_EXP:
                continue
            lead = parse_int(row["lead"], "cells.csv", BASELINE_EXP, "lead", 1, N_LEADS)
            month = parse_int(row["month"], "cells.csv", BASELINE_EXP, "month", 1, 12)
            if month in by_lead[lead]:
                raise _err("cells.csv", BASELINE_EXP, "duplicate lead and month")
            by_lead[lead][month] = parse_int(row["n"], "cells.csv", BASELINE_EXP, "n", 1, 18)
        if any(len(months) != 12 for months in by_lead.values()):
            raise _err("cells.csv", BASELINE_EXP, "expected twelve windows per lead")
        profiles = {tuple(sorted(months.values())) for months in by_lead.values()}
        if len(profiles) == 1:
            sizes = profiles.pop()
            if any(abs(sum(sizes) / 12 - n) > 1e-7 for n in n_vals):
                raise _err(name, "n_mean", "does not match cells.csv")
            if set(sizes) == {17, 18}:
                result["n17"] = sizes.count(17)
    return result


def load_winter_paired(path):
    """fno_winter_aux paired.csv -> ordered [(experiment, rmse_diff, low, high)].

    Rows member == ens3_mean, compare == B0_raw, n_test == 18; negative controls and
    B0_raw itself are skipped.  Order: PANEL_A_ORDER, then any other experiment
    alphabetically, then the reference B0_cal last.
    """
    name = Path(path).name
    rows = read_csv_rows(path, ("member", "experiment", "compare", "n_test", "rmse_diff",
                                "rmse_ci95_low", "rmse_ci95_high"))
    seen = set()
    found = {}
    for row in rows:
        member, exp, comp = row["member"], row["experiment"], row["compare"]
        ctx = "member=%s, experiment=%s, compare=%s" % (member[:20], exp[:30], comp[:20])
        key = (member, exp, comp)
        if key in seen:
            raise _err(name, ctx, "duplicate key")
        seen.add(key)
        if member != MAIN_MEMBER or comp != BASELINE_EXP:
            continue
        if exp == BASELINE_EXP or "negctrl" in exp.lower():
            continue
        parse_int(row["n_test"], name, ctx, "n_test", N_TEST_WINTER, N_TEST_WINTER)
        d = parse_float(row["rmse_diff"], name, ctx, "rmse_diff")
        lo = parse_float(row["rmse_ci95_low"], name, ctx, "rmse_ci95_low")
        hi = parse_float(row["rmse_ci95_high"], name, ctx, "rmse_ci95_high")
        if lo > hi:
            raise _err(name, ctx, "rmse_ci95_low > rmse_ci95_high")
        found[exp] = (d, lo, hi)
    for exp in PANEL_A_REQUIRED:
        if exp not in found:
            raise _err(name, "member=%s, experiment=%s, compare=%s"
                       % (MAIN_MEMBER, exp, BASELINE_EXP), "required row missing")
    main = [e for e in PANEL_A_ORDER if e in found]
    main += sorted(e for e in found if e not in PANEL_A_ORDER and e != REFERENCE_EXP)
    if REFERENCE_EXP in found:
        main.append(REFERENCE_EXP)
    return [(e,) + found[e] for e in main]


# ----------------------------------------------------------------- plotting ---

def _rc_params():
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.title_fontsize": 8.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.unicode_minus": True,
    }


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.7)
    ax.grid(True, color="#E3E3E3", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.0)


def _limits(arrays, pad=0.06, include=(), lo_floor=None, hi_cap=None):
    v = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise PlotDataError("no finite values available to scale an axis")
    lo = min([float(v.min())] + [float(x) for x in include])
    hi = max([float(v.max())] + [float(x) for x in include])
    span = hi - lo
    if span <= 0.0:
        span = 1.0
    lo -= pad * span
    hi += pad * span
    if lo_floor is not None:
        lo = max(lo, lo_floor)
    if hi_cap is not None:
        hi = min(hi, hi_cap)
    return lo, hi


def _footnote(fig, lines, fontsize=7.0):
    width = max(60, int((fig.get_figwidth() - 0.4) / (0.0085 * fontsize)))
    text = "\n".join(textwrap.fill(s, width=width) for s in lines)
    fig.text(0.01, -0.012, text, ha="left", va="top", fontsize=fontsize, color="#333333",
             linespacing=1.25)


def _add_synthetic_banner(fig):
    """Place a prominent top banner above y=1 so it never occludes the plot."""
    y = 1.0 + 0.18 / fig.get_figheight()
    fig.text(
        0.5, y, "  %s  " % SYNTHETIC_BANNER,
        ha="center", va="bottom",
        fontsize=10.5, fontweight="bold", color="white",
        bbox={
            "boxstyle": "square,pad=0.35",
            "facecolor": _BANNER_BG,
            "edgecolor": _BANNER_EDGE,
            "linewidth": 1.2,
        },
    )


def _save(fig, out_path):
    fig.savefig(str(out_path), dpi=DPI, bbox_inches="tight", pad_inches=0.12,
                metadata={"Software": None})


def _draw_lead_series(ax, y, style, label=None, ms=4.5, lw=1.3):
    """Leads 2..23 as a line; lead 1 as a separate open marker (never connected)."""
    y = np.asarray(y, dtype=float)
    kw = {"color": style["color"], "linestyle": style["ls"], "linewidth": lw,
          "marker": style["marker"], "markersize": ms, "zorder": 3}
    if label is not None:
        kw["label"] = label
    ax.plot(MIX_LEADS, y[1:], **kw)
    ax.plot([1], [y[0]], linestyle="none", marker=style["marker"], markersize=ms,
            markerfacecolor="none", markeredgecolor=style["color"], markeredgewidth=1.1,
            zorder=3)


def _mark_lead1(ax):
    """Light shading + dashed separator between lead 1 and lead 2, with a rotated label."""
    ax.axvspan(XLIM[0], 1.5, facecolor="#EBEBEB", linewidth=0, zorder=0)
    ax.axvline(1.5, color="#9A9A9A", linewidth=0.8, linestyle="--", zorder=1)
    ax.text(0.5, 0.5, "Two-month target", transform=ax.get_xaxis_transform(),
            rotation=90, ha="center", va="center", fontsize=7.5, color="#444444")


def _lead_axis(ax):
    ax.set_xlim(*XLIM)
    ax.set_xticks(list(ALL_LEADS))


_LEAD_XLABEL = "Lead (months)"



def lead_footnotes(ocean_leads):
    notes = [
        "Each point averages 12 target windows equally. Persistence uses the most recent "
        "anomaly averaged over the target duration. " + HAM_NOTE,
        "Open markers denote two-month targets at lead 1, where FNO training labels were "
        "reconstructed from SST anomalies. Leads 2\u201323 use three-month targets.",
    ]
    undef = [(m, int(np.isnan(ocean_leads[m]["r"]).sum())) for m in METHOD_ORDER]
    undef = [(m, n) for m, n in undef if n > 0]
    if undef:
        notes.append("r undefined for " + "; ".join(
            "{} lead(s) ({})".format(n, METHOD_STYLE[m]["label"].replace("\n", " "))
            for m, n in undef) + " \u2014 plotted as gaps.")
    return notes


def plot_lead_skill(ocean_leads, out_path, synthetic=False):
    """Fig. 1: r (top) and RMSE (bottom) versus lead, equal-weight 12-season means."""
    with plt.rc_context(_rc_params()):
        fig = plt.figure(figsize=(7.2, 6.0), constrained_layout=True)
        try:
            ax_r, ax_e = fig.subplots(2, 1, sharex=True)
            for ax in (ax_r, ax_e):
                _style_axes(ax)
                _lead_axis(ax)
                _mark_lead1(ax)
            for m in METHOD_ORDER:
                st = METHOD_STYLE[m]
                # Concentric markers keep overlapping pre/post estimates legible.
                size = {"post": 6.3, "pre": 3.2}.get(m, 4.0)
                _draw_lead_series(ax_r, ocean_leads[m]["r"], st, label=st["label"], ms=size)
                _draw_lead_series(ax_e, ocean_leads[m]["rmse"], st, ms=size)
            zero = ocean_leads["zero"]["rmse"]
            ax_e.plot(MIX_LEADS, zero[1:], color="#78629A", lw=1.2, ls="--",
                      label="Zero anomaly", zorder=2)
            ax_e.plot([1], zero[:1], color="#78629A", marker="D", ms=3.8, mfc="none", ls="none")
            ax_e.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0,
                        frameon=False, title="RMSE reference")
            ax_r.axhline(0.0, color="#B5B5B5", linewidth=0.7, zorder=1)
            ax_r.axhline(0.5, color="#333333", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1.5)
            ax_r.text(XLIM[1] - 0.1, 0.5, "r = 0.5", ha="right", va="bottom", fontsize=7.5,
                      color="#222222", zorder=1.6,
                      bbox={"boxstyle": "square,pad=0.15", "facecolor": "white",
                            "edgecolor": "none", "alpha": 0.8})
            ax_r.set_ylim(*_limits([ocean_leads[m]["r"] for m in METHOD_ORDER], pad=0.06,
                                   include=(0.0, 0.5), hi_cap=1.05))
            ax_e.set_ylim(*_limits([ocean_leads[m]["rmse"] for m in METHOD_ORDER] + [zero], pad=0.08,
                                   lo_floor=0.0))
            ax_r.set_ylabel("Pearson r\n(12-season mean)")
            ax_e.set_ylabel("RMSE (\u00b0C)\n(12-season mean)")
            ax_e.set_xlabel(_LEAD_XLABEL)
            ax_r.set_title("(a) Correlation skill, GODAS 1984\u20132017, n = 34 years",
                           loc="left")
            ax_e.set_title("(b) RMSE, GODAS 1984\u20132017, n = 34 years", loc="left")
            ax_r.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0,
                        frameon=False, title="Method", handlelength=2.6, labelspacing=0.8)
            _footnote(fig, lead_footnotes(ocean_leads))
            if synthetic:
                _add_synthetic_banner(fig)
            _save(fig, out_path)
        finally:
            plt.close(fig)
    return Path(out_path)


def _text_colour(rgba):
    r, g, b = rgba[0], rgba[1], rgba[2]
    return "#111111" if (0.2126 * r + 0.7152 * g + 0.0722 * b) > 0.5 else "white"


def season_limits(cells):
    """(vmin, vmax) for the r map and the symmetric half-range for the delta-r map."""
    post = cells["post"]
    delta = cell_delta_r(cells)
    if not np.isfinite(post).any():
        raise PlotDataError("no finite r values in the post matrix")
    if not np.isfinite(delta).any():
        raise PlotDataError("no finite delta-r values")
    vmin = min(0.0, math.floor(float(np.nanmin(post)) * 10.0) / 10.0)
    vmax = min(1.0, math.ceil(float(np.nanmax(post)) * 10.0) / 10.0)
    if vmax - vmin < 0.1:
        vmax = vmin + 0.1
    lim = math.ceil(float(np.nanmax(np.abs(delta))) * 20.0) / 20.0
    if lim <= 0.0:
        lim = 0.05
    return vmin, vmax, lim


def _matrix_axes(ax, data, cmap, norm, title, excl=None, contour_level=None,
                 show_ylabel=True):
    """Colour matrix with hatched grey NaN cells, optional contour and significance dots."""
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, norm=norm, aspect="auto",
                   interpolation="nearest")
    n_rows, n_cols = data.shape
    dots = {}
    for i in range(n_rows):
        for j in range(n_cols):
            v = data[i, j]
            if not np.isfinite(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor="#D3D3D3",
                                       edgecolor="#7A7A7A", hatch="////", linewidth=0.0,
                                       zorder=3))
            elif excl is not None and excl[i, j]:
                dots.setdefault(_text_colour(cmap(float(norm(v)))), []).append((j, i))
    for col, pts in dots.items():
        ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle="none", marker="o",
                markersize=2.6, markeredgewidth=0.0, color=col, zorder=5)
    if contour_level is not None:
        fin = data[np.isfinite(data)]
        if fin.size and float(fin.min()) < contour_level < float(fin.max()):
            xx, yy = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
            zz = np.ma.masked_invalid(data)
            for lw, col in ((2.6, "black"), (1.3, "white")):
                ax.contour(xx, yy, zz, levels=[contour_level], colors=col, linewidths=lw,
                           zorder=4)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(SEASONS_3, rotation=90)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([str(L) for L in MIX_LEADS])
    ax.set_xticks(np.arange(-0.5, n_cols, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1.0), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=2.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xlabel("Target season (3-month mean, start month)")
    if show_ylabel:
        ax.set_ylabel("Lead (months)")
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_title(title, loc="left")
    return im


def _cell_names(mask):
    return ["L%d %s" % (i + 2, SEASONS_3[j]) for i, j in zip(*np.nonzero(mask))]


def _list_text(names):
    if len(names) > NAN_LIST_LIMIT:
        return ", ".join(names[:NAN_LIST_LIMIT]) + ", and {} more".format(
            len(names) - NAN_LIST_LIMIT)
    return ", ".join(names)


def season_footnotes(cells, overlay):
    """Caption lines of Fig. 2.  overlay is None (no paired_cells.csv) or (excl, n_undef)."""
    post = cells["post"]
    delta = cell_delta_r(cells)
    notes = [
        "Each column represents a three-month season. The contour in (a) marks r = 0.5. "
        "Lead 1 uses two-month targets and is omitted. " + HAM_NOTE,
    ]
    nan_post = np.isnan(post)
    nan_delta = np.isnan(delta)
    if nan_post.any() or nan_delta.any():
        txt = "Hatched grey = undefined correlation."
        if nan_post.any():
            txt += " Left panel: " + _list_text(_cell_names(nan_post)) + "."
        if nan_delta.any():
            txt += (" Right panel (r undefined for FNO or Ham): "
                    + _list_text(_cell_names(nan_delta)) + ".")
        notes.append(txt)
    if overlay is None:
        notes.append("Significance dots unavailable (paired_cells.csv not found).")
    else:
        excl, n_undef = overlay
        txt = ("Dots in (b) indicate that the 95% 3-year block-bootstrap interval of \u0394r "
               "excludes 0 ({} cells). Intervals are not corrected for multiple comparisons.".format(
                   int(np.count_nonzero(excl))))
        if n_undef:
            txt += " Interval undefined (blank) in {} cell(s): no dot.".format(n_undef)
        notes.append(txt)
    return notes


def plot_season_skill(cells, overlay, out_path, synthetic=False):
    """Fig. 2: r of FNO fine-tuned (left) and delta-r versus Ham CNN (right), leads 2..23."""
    post = cells["post"]
    delta = cell_delta_r(cells)
    vmin, vmax, lim = season_limits(cells)
    cmap_r = plt.get_cmap("viridis")
    cmap_d = plt.get_cmap("RdBu")
    norm_r = Normalize(vmin=vmin, vmax=vmax)
    norm_d = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    excl = overlay[0] if overlay is not None else None
    sub = "GODAS 1984\u20132017, n = 34 years"
    with plt.rc_context(_rc_params()):
        fig = plt.figure(figsize=(7.2, 8.6), constrained_layout=True)
        try:
            ax_l, ax_d = fig.subplots(1, 2)
            im_l = _matrix_axes(ax_l, post, cmap_r, norm_r,
                                "(a) FNO fine-tuned: Pearson r\n" + sub, contour_level=0.5)
            im_d = _matrix_axes(ax_d, delta, cmap_d, norm_d,
                                "(b) \u0394r = r(FNO) \u2212 r(Ham CNN)\n" + sub,
                                excl=excl, show_ylabel=False)
            cb_l = fig.colorbar(im_l, ax=ax_l, shrink=0.9, pad=0.04, aspect=28)
            cb_l.set_label("Pearson r (yellow = higher, dark purple = lower)")
            cb_d = fig.colorbar(im_d, ax=ax_d, shrink=0.9, pad=0.04, aspect=28)
            cb_d.set_label("\u0394r = r(FNO fine-tuned) \u2212 r(Ham CNN)\n"
                           "positive (blue): FNO higher; negative (red): Ham higher")
            _footnote(fig, season_footnotes(cells, overlay))
            if synthetic:
                _add_synthetic_banner(fig)
            _save(fig, out_path)
        finally:
            plt.close(fig)
    return Path(out_path)


def _exp_style(key):
    st = EXP_STYLE.get(key)
    if st is None:
        return {"label": key, "color": "#444444", "marker": "o", "ls": "-"}
    return st


def _plot_forest(ax, rows):
    main = [r for r in rows if r[0] != REFERENCE_EXP]
    ref = [r for r in rows if r[0] == REFERENCE_EXP]
    placed = [(float(k), row) for k, row in enumerate(main)]
    if ref:
        y_ref = (len(main) - 1) + 1.7 if main else 0.0
        placed.append((y_ref, ref[0]))
        if main:
            ax.axhline(y_ref - 0.85, color="#CFCFCF", linewidth=0.8, zorder=1)
    vals = [0.0]
    ys, labels = [], []
    for y, (exp, d, lo, hi) in placed:
        st = _exp_style(exp)
        ax.plot([lo, hi], [y, y], color=st["color"], linewidth=2.0, solid_capstyle="butt",
                zorder=3)
        for x in (lo, hi):
            ax.plot([x, x], [y - 0.13, y + 0.13], color=st["color"], linewidth=1.6,
                    solid_capstyle="butt", zorder=3)
        ax.plot([d], [y], linestyle="none", marker=st["marker"], markersize=6.0,
                markerfacecolor=st["color"], markeredgecolor="white", markeredgewidth=0.8,
                zorder=4)
        ys.append(y)
        labels.append(st["label"])
        vals += [d, lo, hi]
    ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--", zorder=2)
    ax.set_xlim(*_limits([vals], pad=0.08))
    ax.set_ylim(max(ys) + 0.8, min(ys) - 0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", length=0)


def predictor_footnotes(atm, winter_rows):
    names = [r[0] for r in winter_rows]
    nlo, nhi = atm["n_min"], atm["n_max"]
    if "n17" in atm:
        coverage = ("At each lead, {} windows use 17 years and {} use 18 (mean {:.2f})."
                    .format(atm["n17"], 12 - atm["n17"], nlo))
    elif np.isclose(nlo, nhi):
        coverage = "Each lead averages {:.2f} valid years per target window.".format(nlo)
    else:
        coverage = "Mean coverage ranges from {:.2f} to {:.2f} years per window.".format(nlo, nhi)
    notes = [
        "All ridge corrections are relative to the raw ocean forecast (B0_raw). To assess "
        "the added value of a predictor, compare its error change with ocean-only calibration "
        "(B0_cal). Atmospheric inputs average the three months before the last ocean month "
        "(Mar\u2013May for DJF at lead 7).",
        "Bars in (a) show paired 95% intervals from a three-year circular block bootstrap. "
        "Panel (b) shows no intervals and omits the SOI-only correction. Points average "
        "12 target windows equally. " + coverage,
        "Open markers denote two-month targets at lead 1. Leads 2\u201323 use three-month targets. "
        "Samples account for OLR index gaps. Both panels omit the shifted-year control (B4_joint_negctrl).",
    ]
    if OPTIONAL_EXP not in names:
        notes.append("B1_soi is not present in paired.csv and is therefore not shown in (a).")
    return notes


def plot_predictors(winter_rows, atm, out_path, synthetic=False):
    """Fig. 3: (a) DJF lead-7 forest plot of rmse_diff vs B0_raw; (b) delta_raw versus lead."""
    with plt.rc_context(_rc_params()):
        fig = plt.figure(figsize=(7.2, 8.2), constrained_layout=True)
        try:
            ax_a, ax_b = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.0, 1.05]})
            _style_axes(ax_a)
            _plot_forest(ax_a, winter_rows)
            ax_a.set_xlabel("\u0394RMSE = RMSE(experiment) \u2212 RMSE(B0_raw) (\u00b0C)\n"
                            "negative = lower RMSE than B0_raw (better)")
            ax_a.set_title("(a) FNO+Transformer, DJF at lead 7 (Apr\u2013Jun ocean input)\n"
                           "2000\u20132017, n = 18 winters, 3-seed mean", loc="left")

            _style_axes(ax_b)
            _lead_axis(ax_b)
            _mark_lead1(ax_b)
            cal = _exp_style(REFERENCE_EXP)
            _draw_lead_series(ax_b, atm["delta"][REFERENCE_EXP], cal, label=cal["label"],
                              ms=3.2, lw=2.0)
            for exp in PANEL_B_EXPS:
                st = _exp_style(exp)
                _draw_lead_series(ax_b, atm["delta"][exp], st, label=st["label"], ms=3.8,
                                  lw=1.2)
            ax_b.axhline(0.0, color="#333333", linewidth=1.0, linestyle="--", zorder=2)
            ax_b.set_ylim(*_limits([atm["delta"][e] for e in PANEL_B_EXPS + (REFERENCE_EXP,)],
                                   pad=0.08, include=(0.0,)))
            ax_b.set_ylabel("\u0394RMSE vs. B0_raw (\u00b0C)\nnegative = better")
            ax_b.set_xlabel(_LEAD_XLABEL)
            ax_b.set_title("(b) Ridge correction of FNO+Transformer, 12-season mean\n"
                           "2000\u20132017 evaluation", loc="left")
            ax_b.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0,
                        frameon=False, title="Added predictors", handlelength=2.6,
                        labelspacing=0.7)
            _footnote(fig, predictor_footnotes(atm, winter_rows))
            if synthetic:
                _add_synthetic_banner(fig)
            _save(fig, out_path)
        finally:
            plt.close(fig)
    return Path(out_path)


# --------------------------------------------------------------------- main ---

def build_parser():
    p = argparse.ArgumentParser(prog="plot_grid.py",
                                description="Lead x season grid figures (summary CSVs only).")
    p.add_argument("--ocean", type=Path, default=Path("results/nino34/grid"),
                   help="score_grid summary CSVs (leads.csv, cells.csv, paired_cells.csv)")
    p.add_argument("--atm", type=Path, default=Path("results/nino34/grid_atmosphere"),
                   help="grid_aux summary CSVs (leads.csv)")
    p.add_argument("--winter", type=Path, default=Path("results/nino34/fno_winter"),
                   help="fno_winter_aux summary CSVs (paired.csv)")
    p.add_argument("--out", type=Path, default=Path("results/nino34/figures"),
                   help="output directory for the three PNG files")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    ocean = _need_dir(args.ocean, "ocean")
    atm_dir = _need_dir(args.atm, "atmosphere")
    winter_dir = _need_dir(args.winter, "winter")
    synthetic = check_synthetic_inputs(ocean, atm_dir, winter_dir)
    if synthetic:
        _note("all inputs marked synthetic (%s); stamping figures with %s"
              % (SYNTHETIC_MARKER, SYNTHETIC_BANNER))

    # Validate every input before anything is rendered.
    ocean_leads = load_ocean_leads(ocean / "leads.csv")
    cells = load_ocean_cells(ocean / "cells.csv")
    overlay = load_paired_cells(ocean / "paired_cells.csv", cells)
    if overlay is None:
        _note("paired_cells.csv not found; significance dots omitted")
    atm = load_atm_leads(atm_dir / "leads.csv")
    winter_rows = load_winter_paired(winter_dir / "paired.csv")
    if OPTIONAL_EXP not in [r[0] for r in winter_rows]:
        _note("%s not present in paired.csv; not shown" % OPTIONAL_EXP)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".plot_grid_tmp_", dir=str(out_dir)))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plot_lead_skill(ocean_leads, tmp / FIGURE_FILES[0], synthetic=synthetic)
            plot_season_skill(cells, overlay, tmp / FIGURE_FILES[1], synthetic=synthetic)
            plot_predictors(winter_rows, atm, tmp / FIGURE_FILES[2], synthetic=synthetic)
        if caught:
            _note("%d warning(s) from the plotting libraries were suppressed" % len(caught))
        for fname in FIGURE_FILES:
            os.replace(str(tmp / fname), str(out_dir / fname))
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)
    for fname in FIGURE_FILES:
        print(fname)
    return 0


def _cli():
    try:
        return main()
    except PlotDataError as exc:
        sys.stderr.write("plot_grid.py: error: %s\n" % exc)
    except Exception as exc:  # no tracebacks / paths in user-visible output
        sys.stderr.write("plot_grid.py: error: %s\n" % type(exc).__name__)
    return 1


if __name__ == "__main__":
    sys.exit(_cli())
