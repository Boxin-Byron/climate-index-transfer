"""Calendar, Murphy decomposition, 3-seed ensemble, LOYO, and spring-barrier diagnostics.

Operates strictly on leads 2..23 (3-month targets, 264 cells = 22 leads x 12
target seasons, 34 evaluation years 1984..2017) using the frozen scoring array
(grid.npz from scripts/score_grid.py) cross-checked against all 792 individual
3-seed run directories under runs-root (L02..L23, M01..M12, S42..S44).

CLI:
  python -B scripts/diagnose_calendar.py \
      --grid runs/lead-scores-v1/grid.npz \
      --runs-root runs/lead-v1 \
      --out runs/lead-calendar-diag-v1

Outputs (written atomically to a new or empty directory, never overwriting):
  - cell_metrics.csv        (1584 rows: 264 cells x 6 methods)
  - band_summary.csv        (900 rows: 6 bands x 25 groups x 6 methods)
  - band_pairs.csv          (300 rows: 6 bands x 25 groups x 2 pairs)
  - seed_ensemble.csv       (450 rows: 6 bands x 25 groups x 3 stages)
  - loyo_sensitivity.csv    (120 rows: 8 scopes/bands x 5 subjects x 3 metrics)
  - spring_within_lead.csv  (119 rows: 17 definition-lead rows x 7 subjects)
  - spring_transitions.csv  (435 rows: 87 step/range/transition rows x 5 subjects)

Key methodological conventions:
  - Lead 1 (index 0, 2-month target) is strictly excluded from ALL calculations
    and outputs.
  - Population SD (ddof=0) is used throughout, matching score_grid.py and
    Murphy (1988): MSE = bias^2 + (pred_sd - r * obs_sd)^2 + obs_var * (1 - r^2).
  - Weighting conventions are reported side-by-side: cell-equal arithmetic means
    (r, rmse, nrmse, bias, pred_sd, obs_sd, sd_ratio, mse, murphy_*) alongside
    variance/MSE-weighted pooled summaries (rms_rmse, rms_obs_sd, pooled_nrmse).
  - All bootstrap confidence intervals use ONE synchronized circular block
    index matrix (default: block_years=3, draws=10000, seed=20261225), matching
    score_grid.block_indices.
  - run.json["train_mse"] is validated as finite in-sample optimization loss
    ONLY; it is NEVER treated as out-of-sample error or mixed with GODAS scores.
  - Seasonal and spring-crossing differences are descriptive calendar
    associations on historical hindcasts, not causal attribution.

Python 3.9 compatible, stdlib-only at module top level (numpy imported lazily).
"""

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

N_LEADS = 23
N_LEADS_3MV = 22
LEADS_3MV: Tuple[int, ...] = tuple(range(2, N_LEADS + 1))
N_MONTHS = 12
MONTHS: Tuple[int, ...] = tuple(range(1, N_MONTHS + 1))
SEEDS: Tuple[int, ...] = (42, 43, 44)
N_SEEDS = len(SEEDS)
N_YEARS = 34
FIRST_YEAR = 1984
YEARS: Tuple[int, ...] = tuple(range(FIRST_YEAR, FIRST_YEAR + N_YEARS))
GRID_SHAPE: Tuple[int, int, int] = (N_LEADS, N_MONTHS, N_YEARS)

STAGES: Tuple[str, ...] = ("pre", "post", "scratch")
GRID_KEYS: Tuple[str, ...] = ("truth", "pre", "post", "scratch", "ham", "persistence")
METHODS: Tuple[str, ...] = ("post", "ham", "pre", "scratch", "persistence", "zero")
PAIRS: Tuple[Tuple[str, str], ...] = (("post", "ham"), ("post", "pre"))
PRED_HEADER: List[str] = ["year", "truth", "pre", "post", "scratch"]

SEASONS_3: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
MONTH_ABBR: Tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
SPRING_MONTHS = frozenset((3, 4, 5))

TINY = 1e-12
TRUTH_TOL = 1e-6
SEED_TRUTH_TOL = 1e-12
ENSEMBLE_TOL = 1e-10
IDENTITY_TOL = 1e-12

BOOTSTRAP_SEED = 20261225
DEFAULT_DRAWS = 10000
DEFAULT_BLOCK_YEARS = 3
DEFAULT_CHUNK = 500

# Lead bands (inclusive start/end leads in 2..23).
DISJOINT_BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
)
BANDS: Tuple[Tuple[str, int, int], ...] = (
    ("2-6", 2, 6),
    ("7-12", 7, 12),
    ("13-18", 13, 18),
    ("19-23", 19, 23),
    ("13-23", 13, 23),
    ("2-23", 2, 23),
)
BAND_PARTS: Dict[str, Tuple[int, ...]] = {
    "2-6": (0,),
    "7-12": (1,),
    "13-18": (2,),
    "19-23": (3,),
    "13-23": (2, 3),
    "2-23": (0, 1, 2, 3),
}

LOYO_SUBJECTS: Tuple[str, ...] = (
    "post", "ham", "pre", "post_minus_ham", "post_minus_pre",
)
LOYO_METRICS: Tuple[str, ...] = ("r", "rmse", "nrmse")

SPRING_METHODS: Tuple[str, ...] = ("post", "ham", "pre", "scratch", "persistence")
SPRING_SUBJECTS: Tuple[str, ...] = (
    "post", "ham", "pre", "scratch", "persistence",
    "post_minus_ham", "post_minus_pre",
)

TRANS_BASE_METHODS: Tuple[str, ...] = ("post", "ham", "pre")
TRANS_SUBJECTS: Tuple[str, ...] = (
    "post", "ham", "pre", "post_minus_ham", "post_minus_pre",
)

# 0-based origin_to indices for spring transition contrasts.
SPRING_TO_IDX: Tuple[int, ...] = (2, 3, 4)  # Feb->Mar, Mar->Apr, Apr->May
OTHER9_TO_IDX: Tuple[int, ...] = (0, 1, 5, 6, 7, 8, 9, 10, 11)
FEB_MAY_IDX = 4  # origin_to=5 (May), origin_from=2 (Feb)
OTHER11_TO_IDX: Tuple[int, ...] = tuple(i for i in range(N_MONTHS) if i != FEB_MAY_IDX)
NOSPRING7_TO_IDX: Tuple[int, ...] = (0, 1, 7, 8, 9, 10, 11)  # origin_to in {1,2,8..12}

CELL_METRICS_HEADER: Tuple[str, ...] = (
    "lead", "target_month", "target_season", "origin_month", "origin_label",
    "spring_months", "spring_episodes", "full_spring_episodes",
    "crosses_spring", "crosses_full_spring",
    "method", "n_years",
    "obs_sd", "obs_var", "pred_sd", "sd_ratio", "bias",
    "mse", "rmse", "nrmse", "r",
    "murphy_bias_sq", "murphy_scale", "murphy_unexplained",
)
BAND_SUMMARY_HEADER: Tuple[str, ...] = (
    "band", "group_by", "group_value", "group_label", "method", "cells", "n_years",
    "r", "rmse", "nrmse", "bias", "pred_sd", "obs_sd", "sd_ratio",
    "mse", "murphy_bias_sq", "murphy_scale", "murphy_unexplained",
    "rms_rmse", "rms_obs_sd", "pooled_nrmse",
)
BAND_PAIRS_HEADER: Tuple[str, ...] = (
    "band", "group_by", "group_value", "group_label", "a", "b",
    "cells", "n_years", "block_years", "draws",
    "delta_r", "delta_r_low", "delta_r_high",
    "delta_rmse", "delta_rmse_low", "delta_rmse_high",
    "delta_nrmse", "delta_nrmse_low", "delta_nrmse_high",
    "delta_mse", "delta_mse_low", "delta_mse_high",
    "delta_murphy_bias_sq", "delta_murphy_bias_sq_low", "delta_murphy_bias_sq_high",
    "delta_murphy_scale", "delta_murphy_scale_low", "delta_murphy_scale_high",
    "delta_murphy_unexplained", "delta_murphy_unexplained_low", "delta_murphy_unexplained_high",
    "delta_rms_rmse", "delta_rms_rmse_low", "delta_rms_rmse_high",
)
SEED_ENSEMBLE_HEADER: Tuple[str, ...] = (
    "band", "group_by", "group_value", "group_label", "stage",
    "cells", "n_years", "n_seeds",
    "mean_member_r", "ensemble_r", "mean_member_rmse", "ensemble_rmse",
    "mean_member_mse", "ensemble_mse", "ensemble_spread_var", "ensemble_spread_sd",
    "identity_residual", "mse_reduction_pct",
)
LOYO_SENSITIVITY_HEADER: Tuple[str, ...] = (
    "scope", "band", "subject", "metric", "n_years_full", "n_loyo_runs",
    "full_val", "loyo_min", "loyo_min_year", "loyo_max", "loyo_max_year",
    "loyo_median", "loyo_iqr",
    "max_abs_shift", "max_abs_shift_year",
    "second_max_abs_shift", "second_max_abs_shift_year",
    "n_sign_flips",
)
SPRING_WITHIN_LEAD_HEADER: Tuple[str, ...] = (
    "definition", "lead", "subject", "n_cross", "n_nocross",
    "n_years", "block_years", "draws",
    "cross_r", "nocross_r", "diff_r", "diff_r_low", "diff_r_high",
    "cross_rmse", "nocross_rmse", "diff_rmse", "diff_rmse_low", "diff_rmse_high",
    "cross_nrmse", "nocross_nrmse", "diff_nrmse", "diff_nrmse_low", "diff_nrmse_high",
)
SPRING_TRANSITIONS_HEADER: Tuple[str, ...] = (
    "step_months", "lead_range", "transition_type",
    "origin_from", "origin_to", "label", "subject",
    "n_pairs", "n_years", "block_years", "draws",
    "delta_r", "delta_r_low", "delta_r_high",
    "delta_rmse", "delta_rmse_low", "delta_rmse_high",
    "delta_nrmse", "delta_nrmse_low", "delta_nrmse_high",
)

OUTPUT_FILES: Tuple[str, ...] = (
    "cell_metrics.csv",
    "band_summary.csv",
    "band_pairs.csv",
    "seed_ensemble.csv",
    "loyo_sensitivity.csv",
    "spring_within_lead.csv",
    "spring_transitions.csv",
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")


# ---------------------------------------------------------------------------
# Lazy numpy import (zero import-time side effects)
# ---------------------------------------------------------------------------
def _np() -> Any:
    import numpy as np

    return np


# ---------------------------------------------------------------------------
# Basic validation, formatting, and output safety helpers
# ---------------------------------------------------------------------------
def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_nonneg_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _validate_int_array(arr: Any, name: str) -> None:
    np = _np()
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer (non-bool) dtype, got {arr.dtype}")


def _emit_or_collect(msg: str, diagnostics: Optional[List[str]]) -> None:
    if diagnostics is not None:
        diagnostics.append(msg)
    else:
        print("WARNING: " + msg, file=sys.stderr)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed")


def _check_output_dir(out_dir: Path) -> None:
    """Reject results/ archive paths, existing files, and non-empty directories."""
    out_resolved = out_dir.expanduser().resolve()
    results_resolved = (REPO_ROOT / "results").resolve()
    try:
        out_resolved.relative_to(results_resolved)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Refusing to write inside read-only results/ archive; choose a new directory under runs/."
        )
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
    if any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {out_dir}"
        )


def _fmt_cell(value: Any, allow_nan: bool, context: str) -> str:
    if isinstance(value, bool):
        raise ValueError(f"Unexpected boolean in CSV output ({context})")
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    np = _np()
    if isinstance(value, np.integer):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v):
            if allow_nan:
                return ""
            raise ValueError(f"Unexpected NaN in CSV output ({context})")
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value {v!r} in CSV output ({context})")
        if v == 0.0:
            v = 0.0
        return repr(v)
    raise ValueError(f"Unsupported CSV cell type {type(value).__name__} ({context})")


def _serialize_csv(
    header: Sequence[str],
    rows: Sequence[Sequence[Any]],
    nan_cols: Sequence[str] = (),
) -> str:
    """Serialize CSV in memory with LF endings, blank NaN for allowed cols, no paths."""
    allowed = set(nan_cols)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(header))
    for r_idx, row in enumerate(rows):
        if len(row) != len(header):
            raise ValueError(
                f"CSV row {r_idx} has {len(row)} fields, expected {len(header)}"
            )
        formatted = [
            _fmt_cell(val, col in allowed, f"row={r_idx},col={col}")
            for col, val in zip(header, row)
        ]
        writer.writerow(formatted)
    text = buf.getvalue()
    if _PATHLIKE.search(text):
        raise ValueError("Path-like string detected in CSV output")
    return text


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 LF text atomically via an exclusively created sibling .tmp file."""
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {path}")
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if path.exists():
            raise FileExistsError(f"Output file appeared concurrently: {path}")
        os.replace(str(tmp_path), str(path))
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _resolve_bootstrap_params(
    draws: Optional[int],
    seed: Optional[int],
    block_years: Optional[int],
    chunk: Optional[int],
) -> Tuple[int, int, int, int]:
    d = DEFAULT_DRAWS if draws is None else draws
    s = BOOTSTRAP_SEED if seed is None else seed
    b = DEFAULT_BLOCK_YEARS if block_years is None else block_years
    c = DEFAULT_CHUNK if chunk is None else chunk
    for name, val in (
        ("draws", d),
        ("seed", s),
        ("block_years", b),
        ("chunk", c),
    ):
        if not _is_strict_int(val):
            raise ValueError(f"{name} must be an integer, got {val!r}")
    if d < 1:
        raise ValueError(f"draws must be >= 1, got {d}")
    if not 0 <= s < 2 ** 32:
        raise ValueError(f"seed must be in 0..2**32-1, got {s}")
    if not 1 <= b <= N_YEARS:
        raise ValueError(f"block_years must be in 1..{N_YEARS}, got {b}")
    if c < 1:
        raise ValueError(f"chunk must be >= 1, got {c}")
    return d, s, b, c


def block_indices(n: int, block: int, draws: int, seed: int) -> Any:
    """Circular block bootstrap year indices [draws, n] (matches score_grid.block_indices)."""
    np = _np()
    if not _is_strict_int(n) or not _is_strict_int(block) or not _is_strict_int(draws) or not _is_strict_int(seed):
        raise ValueError("bootstrap parameters must be strict integers")
    if n < 1 or not 1 <= block <= n or draws < 1 or not 0 <= seed < 2 ** 32:
        raise ValueError("invalid bootstrap configuration")
    rng = np.random.RandomState([seed, block])
    n_blocks = -(-n // block)
    starts = rng.randint(0, n, size=(draws, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(draws, n_blocks * block)[:, :n].astype(np.intp)


# ---------------------------------------------------------------------------
# Calendar geometry and spring-barrier labels (L=2..23, k=1..12)
# ---------------------------------------------------------------------------
def calendar_cell_info(lead: int, target_month: int) -> Dict[str, Any]:
    """Calendar geometry and spring-barrier labels for one cell (L=2..23, k=1..12).

    Uses 1-based absolute months where target start month is t = 24 + k,
    target center month is t + 1 = 25 + k, and last input / forecast-origin
    month is o = t + 1 - L = 25 + k - L.
    """
    if not _is_strict_int(lead) or not 2 <= lead <= N_LEADS:
        raise ValueError(f"lead must be an integer in 2..{N_LEADS}, got {lead!r}")
    if not _is_strict_int(target_month) or not 1 <= target_month <= N_MONTHS:
        raise ValueError(f"target_month must be an integer in 1..12, got {target_month!r}")
    k = target_month
    t_center = 25 + k
    origin_abs = t_center - lead
    origin_month = ((origin_abs - 1) % 12) + 1
    spring_months = 0
    spring_episodes = 0
    full_spring_episodes = 0
    run_len = 0
    for m in range(origin_abs + 1, t_center + 1):
        cal_m = ((m - 1) % 12) + 1
        if cal_m in SPRING_MONTHS:
            spring_months += 1
            if run_len == 0:
                spring_episodes += 1
            run_len += 1
            if run_len == 3:
                full_spring_episodes += 1
        else:
            run_len = 0
    return {
        "lead": lead,
        "target_month": k,
        "target_season": SEASONS_3[k - 1],
        "origin_month": origin_month,
        "origin_label": MONTH_ABBR[origin_month - 1],
        "spring_months": spring_months,
        "spring_episodes": spring_episodes,
        "full_spring_episodes": full_spring_episodes,
        "crosses_spring": 1 if spring_months > 0 else 0,
        "crosses_full_spring": 1 if full_spring_episodes >= 1 else 0,
    }


def build_calendar_table() -> List[List[Dict[str, Any]]]:
    """22 x 12 table indexed by [lead - 2][target_month - 1]."""
    return [
        [calendar_cell_info(lead, m) for m in MONTHS]
        for lead in LEADS_3MV
    ]


def target_k0_for_origin(lead: int, origin_month: int) -> int:
    """0-based target season index k0 in 0..11 with origin_month(lead, k0+1) == origin_month."""
    return (origin_month + lead - 2) % 12


def _iter_band_groups() -> List[Tuple[str, Any, str]]:
    """Ordered 25 grouping descriptors per band: 12 target_month, 12 origin_month, ALL."""
    groups: List[Tuple[str, Any, str]] = []
    for m in MONTHS:
        groups.append(("target_month", m, SEASONS_3[m - 1]))
    for om in MONTHS:
        groups.append(("origin_month", om, MONTH_ABBR[om - 1]))
    groups.append(("ALL", "ALL", "ALL"))
    return groups


def _group_cell_indices(
    l_start: int,
    l_end: int,
    group_by: str,
    group_val: Any,
) -> Tuple[Any, Any]:
    """Return (li22_arr, k0_arr) indexing cells of a (22, 12) array for a group."""
    np = _np()
    if group_by == "target_month":
        k0 = int(group_val) - 1
        li_list = [L - 2 for L in range(l_start, l_end + 1)]
        k_list = [k0] * len(li_list)
    elif group_by == "origin_month":
        om = int(group_val)
        li_list = [L - 2 for L in range(l_start, l_end + 1)]
        k_list = [target_k0_for_origin(L, om) for L in range(l_start, l_end + 1)]
    elif group_by == "ALL":
        li_list = []
        k_list = []
        for L in range(l_start, l_end + 1):
            for k0 in range(N_MONTHS):
                li_list.append(L - 2)
                k_list.append(k0)
    else:
        raise ValueError(f"Unknown group_by {group_by!r}")
    return np.asarray(li_list, dtype=np.intp), np.asarray(k_list, dtype=np.intp)


def _spring_coexisting_specs(
    cal_table: Sequence[Sequence[Mapping[str, Any]]],
) -> Dict[str, List[Tuple[int, List[int], List[int]]]]:
    """Return coexisting leads and (cross_k0s, nocross_k0s) for both spring definitions."""
    specs: Dict[str, List[Tuple[int, List[int], List[int]]]] = {
        "any_spring_vs_none": [],
        "full_spring_vs_none": [],
    }
    for lead in LEADS_3MV:
        row = cal_table[lead - 2]
        nocross = [k0 for k0 in range(N_MONTHS) if row[k0]["spring_months"] == 0]
        any_cross = [k0 for k0 in range(N_MONTHS) if row[k0]["spring_months"] > 0]
        full_cross = [k0 for k0 in range(N_MONTHS) if row[k0]["full_spring_episodes"] >= 1]
        if any_cross and nocross:
            specs["any_spring_vs_none"].append((lead, any_cross, nocross))
        if full_cross and nocross:
            specs["full_spring_vs_none"].append((lead, full_cross, nocross))
    # Sanity verify exact expected coexisting lead sets.
    any_leads = tuple(item[0] for item in specs["any_spring_vs_none"])
    full_leads = tuple(item[0] for item in specs["full_spring_vs_none"])
    if any_leads != tuple(range(2, 10)):
        raise AssertionError(f"Unexpected any_spring_vs_none coexisting leads: {any_leads}")
    if full_leads != tuple(range(3, 10)):
        raise AssertionError(f"Unexpected full_spring_vs_none coexisting leads: {full_leads}")
    return specs


# ---------------------------------------------------------------------------
# Strict read-only loaders & cross-validation (grid.npz + runs-root)
# ---------------------------------------------------------------------------
def load_grid_npz(path: Path) -> Dict[str, Any]:
    """Read and strictly validate grid.npz from scripts/score_grid.py."""
    np = _np()
    path = Path(path)
    out: Dict[str, Any] = {}
    with np.load(str(path), allow_pickle=False) as data:
        missing = [k for k in GRID_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"grid.npz missing required keys: {', '.join(missing)}")
        for key in GRID_KEYS:
            arr = data[key]
            if arr.dtype != np.float64:
                raise ValueError(f"grid[{key!r}] must be float64, got {arr.dtype}")
            if arr.shape != GRID_SHAPE:
                raise ValueError(
                    f"grid[{key!r}] must have shape {GRID_SHAPE}, got {arr.shape}"
                )
            if not bool(np.isfinite(arr).all()):
                raise ValueError(f"grid[{key!r}] contains non-finite values")
            out[key] = arr.copy()
        if "years" in data.files:
            years = data["years"]
            _validate_int_array(years, "grid['years']")
            if years.shape != (N_YEARS,):
                raise ValueError(
                    f"grid['years'] must have shape ({N_YEARS},), got {years.shape}"
                )
            if not bool(
                np.array_equal(years.astype(np.int64), np.asarray(YEARS, dtype=np.int64))
            ):
                raise ValueError(f"grid['years'] must equal {FIRST_YEAR}..{YEARS[-1]}")
    truth_std = out["truth"][1:].std(axis=-1)
    if bool(np.any(truth_std <= TINY)):
        raise ValueError(
            "grid['truth'] has zero variance on one or more cells in leads 2..23"
        )
    return out


def _validate_run_json(
    info: Any,
    lead: int,
    month: int,
    seed: int,
    name: str,
) -> Optional[str]:
    """Validate one run.json for leads 2..23; return canonical code_sha256 str or None.

    NOTE: train_mse is validated strictly as in-sample optimization loss ONLY
    and is NEVER treated as out-of-sample error or mixed with GODAS scores.
    """
    if not isinstance(info, dict):
        raise ValueError(f"{name}: run.json must be a JSON object")
    if "schema_version" in info and info["schema_version"] != "grid_v1":
        raise ValueError(
            f"{name}: schema_version must be 'grid_v1' if present, "
            f"got {info['schema_version']!r}"
        )
    if info.get("status") != "completed":
        raise ValueError(f"{name}: status must be 'completed', got {info.get('status')!r}")
    if info.get("smoke") is not False:
        raise ValueError(f"{name}: smoke must be false, got {info.get('smoke')!r}")
    if "synthetic" in info and info["synthetic"] is not False:
        raise ValueError(
            f"{name}: synthetic must be false if present, got {info['synthetic']!r}"
        )
    if "error" in info and info["error"] is not None:
        raise ValueError(
            f"{name}: error must be null if present, got {info['error']!r}"
        )

    expected_tid = ((lead - 1) * N_MONTHS + (month - 1)) * N_SEEDS + (seed - SEEDS[0])
    for field, expected in (
        ("lead", lead),
        ("month", month),
        ("seed", seed),
        ("task_id", expected_tid),
        ("months", 3),
        ("n_eval", N_YEARS),
    ):
        val = info.get(field)
        if not _is_strict_int(val) or val != expected:
            raise ValueError(f"{name}: {field} must be {expected}, got {val!r}")

    if info.get("label_kind") != "3mv":
        raise ValueError(f"{name}: label_kind must be '3mv', got {info.get('label_kind')!r}")

    expected_tm = [((month - 1 + i) % 12) + 1 for i in range(3)]
    tm = info.get("target_months")
    if not (isinstance(tm, list) and all(_is_strict_int(x) for x in tm) and tm == expected_tm):
        raise ValueError(f"{name}: target_months must be {expected_tm}, got {tm!r}")

    expected_slice = [23 - lead + (month - 1), 26 - lead + (month - 1)]
    sl = info.get("input_slice")
    if not (isinstance(sl, list) and all(_is_strict_int(x) for x in sl) and sl == expected_slice):
        raise ValueError(f"{name}: input_slice must be {expected_slice}, got {sl!r}")

    if info.get("weights_saved_before_eval") is not True:
        raise ValueError(
            f"{name}: weights_saved_before_eval must be true, "
            f"got {info.get('weights_saved_before_eval')!r}"
        )

    # Validate in-sample training loss records only (never used as out-of-sample error).
    train_mse = info.get("train_mse")
    if not isinstance(train_mse, dict):
        raise ValueError(f"{name}: train_mse must be a dict")
    for stage in STAGES:
        vals = train_mse.get(stage)
        if not isinstance(vals, list) or len(vals) == 0:
            raise ValueError(f"{name}: train_mse[{stage!r}] must be a non-empty list")
        for v in vals:
            if not _is_finite_nonneg_num(v):
                raise ValueError(
                    f"{name}: train_mse[{stage!r}] contains non-finite or negative value {v!r}"
                )

    if "code_sha256" in info:
        csh = info["code_sha256"]
        if (
            not isinstance(csh, dict)
            or len(csh) == 0
            or not all(
                isinstance(k, str) and isinstance(v, str) and _HEX64.match(v)
                for k, v in csh.items()
            )
        ):
            raise ValueError(
                f"{name}: code_sha256 must be a non-empty dict of 64-hex strings"
            )
        return json.dumps(csh, sort_keys=True)
    return None


def _read_predictions_csv(path: Path, name: str) -> Dict[str, Any]:
    """Read and validate one task's predictions.csv."""
    np = _np()
    if not path.is_file():
        raise ValueError(f"{name}: predictions.csv missing")
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != PRED_HEADER:
        raise ValueError(
            f"{name}: predictions.csv header must be {','.join(PRED_HEADER)}"
        )
    body = rows[1:]
    if len(body) != N_YEARS or any(len(r) != len(PRED_HEADER) for r in body):
        raise ValueError(
            f"{name}: predictions.csv must have exactly {N_YEARS} complete rows"
        )
    years: List[int] = []
    for r in body:
        try:
            y = int(r[0])
        except ValueError as exc:
            raise ValueError(f"{name}: non-integer year {r[0]!r} in predictions.csv") from exc
        years.append(y)
    if years != list(YEARS):
        raise ValueError(
            f"{name}: predictions.csv years must be {FIRST_YEAR}..{YEARS[-1]} ascending"
        )
    out: Dict[str, Any] = {}
    for col_idx, col_name in enumerate(PRED_HEADER[1:], start=1):
        try:
            arr = np.asarray([float(r[col_idx]) for r in body], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(
                f"{name}: non-numeric {col_name} in predictions.csv"
            ) from exc
        if not bool(np.isfinite(arr).all()):
            raise ValueError(f"{name}: non-finite {col_name} in predictions.csv")
        out[col_name] = arr
    return out


def load_runs_root(
    runs_root: Path,
    grid: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate all 792 L02..L23 runs under runs_root and cross-check against grid.npz.

    Tolerates L01-*, smoke, and logs entries in runs_root without reading them.
    Returns (seeds_22, verification) where seeds_22[stage] has shape (22, 12, 3, 34).
    """
    np = _np()
    runs_root = Path(runs_root)
    if not runs_root.is_dir():
        raise FileNotFoundError(f"runs-root is not an existing directory: {runs_root}")

    seeds_22: Dict[str, Any] = {
        s: np.empty((N_LEADS_3MV, N_MONTHS, N_SEEDS, N_YEARS), dtype=np.float64)
        for s in STAGES
    }
    max_seed_truth_diff = 0.0
    max_grid_truth_diff = 0.0
    code_hash_state: Optional[Tuple[bool, Optional[str]]] = None
    n_runs_checked = 0

    for lead in LEADS_3MV:
        li22 = lead - 2
        li23 = lead - 1
        for month in MONTHS:
            k0 = month - 1
            cell_first_truth: Optional[Any] = None
            grid_truth = grid["truth"][li23, k0]
            for s_idx, seed in enumerate(SEEDS):
                name = f"L{lead:02d}-M{month:02d}-S{seed:02d}"
                run_dir = runs_root / name
                if not run_dir.is_dir():
                    raise ValueError(f"{name}: missing run directory")
                run_json_path = run_dir / "run.json"
                if not run_json_path.is_file():
                    if (run_dir / "failed.json").is_file():
                        raise ValueError(
                            f"{name}: failed run (failed.json present, no run.json)"
                        )
                    raise ValueError(f"{name}: run.json missing")
                try:
                    raw_text = run_json_path.read_text(encoding="utf-8")
                    info = json.loads(raw_text, parse_constant=_reject_json_constant)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{name}: invalid run.json: {exc}") from exc

                canon_hash = _validate_run_json(info, lead, month, seed, name)
                cur_state = (canon_hash is not None, canon_hash)
                if code_hash_state is None:
                    code_hash_state = cur_state
                elif code_hash_state != cur_state:
                    raise ValueError(f"{name}: code_sha256 is not identical across all 792 runs")

                pred = _read_predictions_csv(run_dir / "predictions.csv", name)
                if cell_first_truth is None:
                    cell_first_truth = pred["truth"]
                else:
                    s_diff = float(np.max(np.abs(pred["truth"] - cell_first_truth)))
                    if not s_diff <= SEED_TRUTH_TOL:
                        raise ValueError(
                            f"{name}: truth differs across seeds by {s_diff:.3g} "
                            f"(tol {SEED_TRUTH_TOL:.1g})"
                        )
                    if s_diff > max_seed_truth_diff:
                        max_seed_truth_diff = s_diff

                g_diff = float(np.max(np.abs(pred["truth"] - grid_truth)))
                if not g_diff <= TRUTH_TOL:
                    raise ValueError(
                        f"{name}: truth differs from grid.npz by {g_diff:.3g} "
                        f"(tol {TRUTH_TOL:.1g})"
                    )
                if g_diff > max_grid_truth_diff:
                    max_grid_truth_diff = g_diff

                for stage in STAGES:
                    seeds_22[stage][li22, k0, s_idx] = pred[stage]
                n_runs_checked += 1

    ensemble_diffs: Dict[str, float] = {}
    for stage in STAGES:
        ens_mean = seeds_22[stage].mean(axis=2)
        diff = float(np.max(np.abs(ens_mean - grid[stage][1:])))
        if not diff <= ENSEMBLE_TOL:
            raise ValueError(
                f"3-seed mean for stage {stage!r} differs from grid.npz by {diff:.3g} "
                f"(tol {ENSEMBLE_TOL:.1g})"
            )
        ensemble_diffs[stage] = diff

    verification = {
        "n_runs_checked": n_runs_checked,
        "max_seed_truth_diff": max_seed_truth_diff,
        "max_grid_truth_diff": max_grid_truth_diff,
        "max_ensemble_diff_by_stage": ensemble_diffs,
        "max_ensemble_diff": max(ensemble_diffs.values()),
        "code_sha256_checked": bool(code_hash_state and code_hash_state[0]),
    }
    return seeds_22, verification


def _slice_grid_22(grid: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract leads 2..23 (indices 1..22) and attach zero baseline; lead 1 excluded."""
    np = _np()
    out: Dict[str, Any] = {k: grid[k][1:].copy() for k in GRID_KEYS}
    out["zero"] = np.zeros_like(out["truth"])
    return out


# ---------------------------------------------------------------------------
# Core cell-level and bootstrap metric kernels (population ddof=0)
# ---------------------------------------------------------------------------
def _cell_metrics(pred: Any, truth: Any) -> Dict[str, Any]:
    """Compute per-cell metrics and Murphy (1988) decomposition along axis=-1."""
    np = _np()
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    err = p - t
    bias = err.mean(axis=-1)
    mse = (err * err).mean(axis=-1)
    rmse = np.sqrt(mse)
    pd = p - p.mean(axis=-1, keepdims=True)
    td = t - t.mean(axis=-1, keepdims=True)
    obs_var = (td * td).mean(axis=-1)
    obs_sd = np.sqrt(obs_var)
    if bool(np.any(obs_sd <= TINY)):
        raise ValueError("zero-variance truth")
    pred_sd = np.sqrt((pd * pd).mean(axis=-1))
    sd_ratio = pred_sd / obs_sd
    nrmse = rmse / obs_sd
    murphy_bias_sq = bias * bias
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(pred_sd > TINY, (pd * td).mean(axis=-1) / (pred_sd * obs_sd), np.nan)
        murphy_scale = np.where(pred_sd > TINY, (pred_sd - r * obs_sd) ** 2, np.nan)
        one_minus_r2 = 1.0 - r * r
        one_minus_r2 = np.where(
            (one_minus_r2 < 0.0) & (one_minus_r2 > -1e-12), 0.0, one_minus_r2
        )
        murphy_unexplained = np.where(pred_sd > TINY, obs_var * one_minus_r2, np.nan)
    return {
        "obs_sd": obs_sd,
        "obs_var": obs_var,
        "pred_sd": pred_sd,
        "sd_ratio": sd_ratio,
        "bias": bias,
        "mse": mse,
        "rmse": rmse,
        "nrmse": nrmse,
        "r": r,
        "murphy_bias_sq": murphy_bias_sq,
        "murphy_scale": murphy_scale,
        "murphy_unexplained": murphy_unexplained,
    }


def _boot_lead_metrics_full(pred_12: Any, truth_12: Any, sel: Any) -> Dict[str, Any]:
    """Bootstrap chunk metrics for one lead: pred_12/truth_12 [12, 34], sel [c, 34]."""
    np = _np()
    p = pred_12[:, sel]   # [12, c, 34]
    t = truth_12[:, sel]  # [12, c, 34]
    err = p - t
    bias = err.mean(axis=-1)
    mse = (err * err).mean(axis=-1)
    rmse = np.sqrt(mse)
    pd = p - p.mean(axis=-1, keepdims=True)
    td = t - t.mean(axis=-1, keepdims=True)
    obs_var = (td * td).mean(axis=-1)
    obs_sd = np.sqrt(obs_var)
    if bool(np.any(obs_sd <= TINY)):
        raise ValueError("zero-variance truth in a bootstrap resample")
    pred_sd = np.sqrt((pd * pd).mean(axis=-1))
    nrmse = rmse / obs_sd
    murphy_bias_sq = bias * bias
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(pred_sd > TINY, (pd * td).mean(axis=-1) / (pred_sd * obs_sd), np.nan)
        murphy_scale = np.where(pred_sd > TINY, (pred_sd - r * obs_sd) ** 2, np.nan)
        one_minus_r2 = 1.0 - r * r
        one_minus_r2 = np.where(
            (one_minus_r2 < 0.0) & (one_minus_r2 > -1e-12), 0.0, one_minus_r2
        )
        murphy_unexplained = np.where(pred_sd > TINY, obs_var * one_minus_r2, np.nan)
    return {
        "r": r.T,
        "rmse": rmse.T,
        "nrmse": nrmse.T,
        "mse": mse.T,
        "murphy_bias_sq": murphy_bias_sq.T,
        "murphy_scale": murphy_scale.T,
        "murphy_unexplained": murphy_unexplained.T,
    }


def _boot_lead_metrics_basic(pred_12: Any, truth_12: Any, sel: Any) -> Dict[str, Any]:
    """Bootstrap chunk (r, rmse, nrmse) for one lead: pred_12/truth_12 [12, 34], sel [c, 34]."""
    np = _np()
    p = pred_12[:, sel]   # [12, c, 34]
    t = truth_12[:, sel]  # [12, c, 34]
    err = p - t
    rmse = np.sqrt((err * err).mean(axis=-1))
    pd = p - p.mean(axis=-1, keepdims=True)
    td = t - t.mean(axis=-1, keepdims=True)
    obs_sd = np.sqrt((td * td).mean(axis=-1))
    if bool(np.any(obs_sd <= TINY)):
        raise ValueError("zero-variance truth in a bootstrap resample")
    pred_sd = np.sqrt((pd * pd).mean(axis=-1))
    nrmse = rmse / obs_sd
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(pred_sd > TINY, (pd * td).mean(axis=-1) / (pred_sd * obs_sd), np.nan)
    return {
        "r": r.T,
        "rmse": rmse.T,
        "nrmse": nrmse.T,
    }


def _boot_interval(point_val: float, boot_draws: Any) -> Tuple[float, float, float, int]:
    """Return (point, low, high, n_nan_draws) following strict NaN policy."""
    np = _np()
    nan_f = float("nan")
    if math.isinf(point_val) or bool(np.isinf(boot_draws).any()):
        raise ValueError("Infinite value encountered in bootstrap interval")
    n_nan = int(np.isnan(boot_draws).sum())
    if math.isnan(point_val):
        return nan_f, nan_f, nan_f, n_nan
    if n_nan > 0:
        return float(point_val), nan_f, nan_f, n_nan
    lo, hi = np.percentile(boot_draws, [2.5, 97.5])
    return float(point_val), float(lo), float(hi), 0


# ---------------------------------------------------------------------------
# Output 1: cell_metrics.csv
# ---------------------------------------------------------------------------
def compute_cell_metrics(
    grid_22: Mapping[str, Any],
    cal_table: Sequence[Sequence[Mapping[str, Any]]],
    diagnostics: Optional[List[str]] = None,
) -> Tuple[List[List[Any]], Dict[str, Dict[str, Any]]]:
    """Compute per-cell metrics and Murphy decomposition for all 264 cells x 6 methods."""
    np = _np()
    truth_22 = grid_22["truth"]
    per_method: Dict[str, Dict[str, Any]] = {}
    for method in METHODS:
        m = _cell_metrics(grid_22[method], truth_22)
        for col in ("obs_sd", "obs_var", "pred_sd", "sd_ratio", "bias", "mse", "rmse", "nrmse", "murphy_bias_sq"):
            if not bool(np.isfinite(m[col]).all()):
                raise ValueError(f"Non-finite {col} for method {method!r}")
        for col in ("r", "murphy_scale", "murphy_unexplained"):
            if bool(np.isinf(m[col]).any()):
                raise ValueError(f"Infinite {col} for method {method!r}")
        # Verify exact Murphy (1988) identity wherever r is finite.
        fin = np.isfinite(m["r"])
        if bool(fin.any()):
            recon = (
                m["murphy_bias_sq"][fin]
                + m["murphy_scale"][fin]
                + m["murphy_unexplained"][fin]
            )
            diff = np.abs(recon - m["mse"][fin])
            scale = np.maximum(1.0, m["mse"][fin])
            if bool(np.any(diff > IDENTITY_TOL * scale)):
                raise ValueError(
                    f"Murphy decomposition identity violated for method {method!r} "
                    f"(max diff {float(np.max(diff)):.3g})"
                )
        if method != "zero":
            n_nan = int(np.isnan(m["r"]).sum())
            if n_nan > 0:
                _emit_or_collect(
                    f"cell_metrics.csv: undefined r for method={method} "
                    f"({n_nan}/{N_LEADS_3MV * N_MONTHS} cells NaN); "
                    "r, murphy_scale, murphy_unexplained left blank on affected cells",
                    diagnostics,
                )
        per_method[method] = m

    rows: List[List[Any]] = []
    for lead in LEADS_3MV:
        li22 = lead - 2
        for k0 in range(N_MONTHS):
            cinfo = cal_table[li22][k0]
            for method in METHODS:
                m = per_method[method]
                rows.append([
                    cinfo["lead"],
                    cinfo["target_month"],
                    cinfo["target_season"],
                    cinfo["origin_month"],
                    cinfo["origin_label"],
                    cinfo["spring_months"],
                    cinfo["spring_episodes"],
                    cinfo["full_spring_episodes"],
                    cinfo["crosses_spring"],
                    cinfo["crosses_full_spring"],
                    method,
                    N_YEARS,
                    float(m["obs_sd"][li22, k0]),
                    float(m["obs_var"][li22, k0]),
                    float(m["pred_sd"][li22, k0]),
                    float(m["sd_ratio"][li22, k0]),
                    float(m["bias"][li22, k0]),
                    float(m["mse"][li22, k0]),
                    float(m["rmse"][li22, k0]),
                    float(m["nrmse"][li22, k0]),
                    float(m["r"][li22, k0]),
                    float(m["murphy_bias_sq"][li22, k0]),
                    float(m["murphy_scale"][li22, k0]),
                    float(m["murphy_unexplained"][li22, k0]),
                ])
    return rows, per_method


# ---------------------------------------------------------------------------
# Output 2: band_summary.csv
# ---------------------------------------------------------------------------
def compute_band_summary(
    per_method: Mapping[str, Mapping[str, Any]],
) -> List[List[Any]]:
    """Compute band x (target_month, origin_month, ALL) x method summaries."""
    np = _np()
    groups = _iter_band_groups()
    rows: List[List[Any]] = []
    for band_name, l_start, l_end in BANDS:
        for group_by, group_val, group_label in groups:
            li_arr, k_arr = _group_cell_indices(l_start, l_end, group_by, group_val)
            cells = int(li_arr.size)
            for method in METHODS:
                m = per_method[method]
                r_val = float(np.mean(m["r"][li_arr, k_arr]))
                rmse_val = float(np.mean(m["rmse"][li_arr, k_arr]))
                nrmse_val = float(np.mean(m["nrmse"][li_arr, k_arr]))
                bias_val = float(np.mean(m["bias"][li_arr, k_arr]))
                pred_sd_val = float(np.mean(m["pred_sd"][li_arr, k_arr]))
                obs_sd_val = float(np.mean(m["obs_sd"][li_arr, k_arr]))
                sd_ratio_val = float(np.mean(m["sd_ratio"][li_arr, k_arr]))
                mse_val = float(np.mean(m["mse"][li_arr, k_arr]))
                mb_val = float(np.mean(m["murphy_bias_sq"][li_arr, k_arr]))
                ms_val = float(np.mean(m["murphy_scale"][li_arr, k_arr]))
                mu_val = float(np.mean(m["murphy_unexplained"][li_arr, k_arr]))
                rms_rmse = math.sqrt(mse_val)
                rms_obs_sd = math.sqrt(float(np.mean(m["obs_var"][li_arr, k_arr])))
                pooled_nrmse = rms_rmse / rms_obs_sd
                rows.append([
                    band_name, group_by, group_val, group_label, method, cells, N_YEARS,
                    r_val, rmse_val, nrmse_val, bias_val, pred_sd_val, obs_sd_val, sd_ratio_val,
                    mse_val, mb_val, ms_val, mu_val,
                    rms_rmse, rms_obs_sd, pooled_nrmse,
                ])
    return rows


# ---------------------------------------------------------------------------
# Output 3: band_pairs.csv (synchronized circular block bootstrap)
# ---------------------------------------------------------------------------
def _disjoint_band_idx(li22: int) -> int:
    lead = li22 + 2
    for idx_b, (_, l_start, l_end) in enumerate(DISJOINT_BANDS):
        if l_start <= lead <= l_end:
            return idx_b
    raise ValueError(f"Lead {lead} outside disjoint bands")


def compute_band_pairs(
    grid_22: Mapping[str, Any],
    per_method: Mapping[str, Mapping[str, Any]],
    idx: Any,
    block_years: int,
    chunk: int,
    diagnostics: Optional[List[str]] = None,
) -> List[List[Any]]:
    """Compute synchronized paired bootstrap intervals for post-vs-ham and post-vs-pre.

    Processes one pair at a time in chunks over the 4 disjoint lead bands so peak
    RAM remains well under 100 MB even at 10,000 draws.
    """
    np = _np()
    draws = int(idx.shape[0])
    truth_22 = grid_22["truth"]
    groups = _iter_band_groups()
    linear_metrics = (
        "r", "rmse", "nrmse", "mse",
        "murphy_bias_sq", "murphy_scale", "murphy_unexplained",
    )
    nan_allowed_metrics = frozenset(("r", "murphy_scale", "murphy_unexplained"))

    # Precompute k0 -> om0 mapping per lead index (li22 = 0..21).
    k0_for_om_by_lead = [
        np.asarray([target_k0_for_origin(li22 + 2, om) for om in MONTHS], dtype=np.intp)
        for li22 in range(N_LEADS_3MV)
    ]
    b_idx_by_lead = [_disjoint_band_idx(li22) for li22 in range(N_LEADS_3MV)]

    rows_by_key: Dict[Tuple[str, str, Any, str, str], List[Any]] = {}

    for a_name, b_name in PAIRS:
        # Sums across leads inside each of the 4 disjoint bands: shape (draws, 4, 12).
        sum_t: Dict[str, Any] = {
            met: np.zeros((draws, len(DISJOINT_BANDS), N_MONTHS), dtype=np.float64)
            for met in linear_metrics
        }
        sum_o: Dict[str, Any] = {
            met: np.zeros((draws, len(DISJOINT_BANDS), N_MONTHS), dtype=np.float64)
            for met in linear_metrics
        }
        mse_a_t = np.zeros((draws, len(DISJOINT_BANDS), N_MONTHS), dtype=np.float64)
        mse_b_t = np.zeros((draws, len(DISJOINT_BANDS), N_MONTHS), dtype=np.float64)
        mse_a_o = np.zeros((draws, len(DISJOINT_BANDS), N_MONTHS), dtype=np.float64)
        mse_b_o = np.zeros((draws, len(DISJOINT_BANDS), N_MONTHS), dtype=np.float64)

        for start in range(0, draws, chunk):
            end = min(start + chunk, draws)
            sel = idx[start:end]
            for li22 in range(N_LEADS_3MV):
                b_idx = b_idx_by_lead[li22]
                k0_om = k0_for_om_by_lead[li22]
                t_12 = truth_22[li22]
                bm_a = _boot_lead_metrics_full(grid_22[a_name][li22], t_12, sel)
                bm_b = _boot_lead_metrics_full(grid_22[b_name][li22], t_12, sel)
                for met in linear_metrics:
                    diff = bm_a[met] - bm_b[met]  # [c, 12]
                    sum_t[met][start:end, b_idx, :] += diff
                    sum_o[met][start:end, b_idx, :] += diff[:, k0_om]
                mse_a_t[start:end, b_idx, :] += bm_a["mse"]
                mse_b_t[start:end, b_idx, :] += bm_b["mse"]
                mse_a_o[start:end, b_idx, :] += bm_a["mse"][:, k0_om]
                mse_b_o[start:end, b_idx, :] += bm_b["mse"][:, k0_om]

        ma = per_method[a_name]
        mb = per_method[b_name]

        for band_name, l_start, l_end in BANDS:
            parts = BAND_PARTS[band_name]
            n_leads = l_end - l_start + 1
            for group_by, group_val, group_label in groups:
                li_arr, k_arr = _group_cell_indices(l_start, l_end, group_by, group_val)
                cells = int(li_arr.size)
                row: List[Any] = [
                    band_name, group_by, group_val, group_label,
                    a_name, b_name, cells, N_YEARS, block_years, draws,
                ]
                for met in linear_metrics:
                    pt_val = float(np.mean(ma[met][li_arr, k_arr] - mb[met][li_arr, k_arr]))
                    if group_by == "target_month":
                        k0 = int(group_val) - 1
                        boot_vec = sum(sum_t[met][:, b_i, k0] for b_i in parts) / float(n_leads)
                    elif group_by == "origin_month":
                        om0 = int(group_val) - 1
                        boot_vec = sum(sum_o[met][:, b_i, om0] for b_i in parts) / float(n_leads)
                    else:
                        boot_vec = (
                            sum(sum_t[met][:, b_i, :].sum(axis=1) for b_i in parts)
                            / float(n_leads * N_MONTHS)
                        )
                    pt_out, lo_out, hi_out, n_nan = _boot_interval(pt_val, boot_vec)
                    if met not in nan_allowed_metrics and (math.isnan(pt_out) or n_nan > 0):
                        raise ValueError(
                            f"Unexpected NaN in band_pairs {met} for "
                            f"{band_name}/{group_by}/{group_label}/{a_name}-{b_name}"
                        )
                    if met == "r" and (math.isnan(pt_val) or n_nan > 0):
                        _emit_or_collect(
                            f"band_pairs.csv: undefined r for band={band_name}, "
                            f"group={group_by}:{group_label}, pair={a_name}-vs-{b_name} "
                            f"(point_nan={math.isnan(pt_val)}, nan_draws={n_nan}/{draws})",
                            diagnostics,
                        )
                    row.extend([pt_out, lo_out, hi_out])

                # delta_rms_rmse = sqrt(mean(mse_a)) - sqrt(mean(mse_b))
                pt_rms_a = math.sqrt(float(np.mean(ma["mse"][li_arr, k_arr])))
                pt_rms_b = math.sqrt(float(np.mean(mb["mse"][li_arr, k_arr])))
                pt_drms = pt_rms_a - pt_rms_b
                if group_by == "target_month":
                    k0 = int(group_val) - 1
                    ba_mse = sum(mse_a_t[:, b_i, k0] for b_i in parts) / float(n_leads)
                    bb_mse = sum(mse_b_t[:, b_i, k0] for b_i in parts) / float(n_leads)
                elif group_by == "origin_month":
                    om0 = int(group_val) - 1
                    ba_mse = sum(mse_a_o[:, b_i, om0] for b_i in parts) / float(n_leads)
                    bb_mse = sum(mse_b_o[:, b_i, om0] for b_i in parts) / float(n_leads)
                else:
                    ba_mse = (
                        sum(mse_a_t[:, b_i, :].sum(axis=1) for b_i in parts)
                        / float(n_leads * N_MONTHS)
                    )
                    bb_mse = (
                        sum(mse_b_t[:, b_i, :].sum(axis=1) for b_i in parts)
                        / float(n_leads * N_MONTHS)
                    )
                boot_drms = np.sqrt(ba_mse) - np.sqrt(bb_mse)
                pt_out, lo_out, hi_out, n_nan = _boot_interval(pt_drms, boot_drms)
                if math.isnan(pt_out) or n_nan > 0:
                    raise ValueError(
                        f"Unexpected NaN in band_pairs delta_rms_rmse for "
                        f"{band_name}/{group_by}/{group_label}/{a_name}-{b_name}"
                    )
                row.extend([pt_out, lo_out, hi_out])
                rows_by_key[(band_name, group_by, group_val, a_name, b_name)] = row

        del sum_t, sum_o, mse_a_t, mse_b_t, mse_a_o, mse_b_o

    rows: List[List[Any]] = []
    for band_name, _, _ in BANDS:
        for group_by, group_val, _ in groups:
            for a_name, b_name in PAIRS:
                rows.append(rows_by_key[(band_name, group_by, group_val, a_name, b_name)])
    return rows


# ---------------------------------------------------------------------------
# Output 4: seed_ensemble.csv
# ---------------------------------------------------------------------------
def compute_seed_ensemble(
    grid_22: Mapping[str, Any],
    seeds_22: Mapping[str, Any],
) -> Tuple[List[List[Any]], float]:
    """Compute exact 3-seed ensemble MSE + spread decomposition across all bands/groups.

    Verifies abs(mean_member_mse - (ensemble_mse + ensemble_spread_var))
    <= 1e-12 * max(1, mean_member_mse) on every one of the 792 cell-stage pairs
    (264 cells x 3 stages).
    """
    np = _np()
    truth_22 = grid_22["truth"]  # [22, 12, 34]
    truth_b = np.broadcast_to(truth_22[:, :, None, :], (N_LEADS_3MV, N_MONTHS, N_SEEDS, N_YEARS))

    per_stage: Dict[str, Dict[str, Any]] = {}
    max_cell_identity_res = 0.0

    for stage in STAGES:
        f = seeds_22[stage]  # [22, 12, 3, 34]
        f_bar = f.mean(axis=2)  # [22, 12, 34]
        member_mse = ((f - truth_b) ** 2).mean(axis=-1)  # [22, 12, 3]
        cell_mean_member_mse = member_mse.mean(axis=-1)  # [22, 12]
        cell_ensemble_mse = ((f_bar - truth_22) ** 2).mean(axis=-1)  # [22, 12]
        cell_spread_var = ((f - f_bar[:, :, None, :]) ** 2).mean(axis=2).mean(axis=-1)  # [22, 12]

        cell_res = np.abs(cell_mean_member_mse - (cell_ensemble_mse + cell_spread_var))
        cell_scale = np.maximum(1.0, cell_mean_member_mse)
        stage_max_res = float(np.max(cell_res))
        if bool(np.any(cell_res > IDENTITY_TOL * cell_scale)):
            raise ValueError(
                f"3-seed MSE decomposition identity violated for stage {stage!r}: "
                f"max residual {stage_max_res:.3g} > scaled tol {IDENTITY_TOL:.1g}"
            )
        if stage_max_res > max_cell_identity_res:
            max_cell_identity_res = stage_max_res

        cell_mean_member_rmse = np.sqrt(member_mse).mean(axis=-1)
        cell_ensemble_rmse = np.sqrt(cell_ensemble_mse)
        member_r = _cell_metrics(f, truth_b)["r"]  # [22, 12, 3]
        cell_mean_member_r = member_r.mean(axis=-1)
        cell_ensemble_r = _cell_metrics(f_bar, truth_22)["r"]

        per_stage[stage] = {
            "mean_member_r": cell_mean_member_r,
            "ensemble_r": cell_ensemble_r,
            "mean_member_rmse": cell_mean_member_rmse,
            "ensemble_rmse": cell_ensemble_rmse,
            "mean_member_mse": cell_mean_member_mse,
            "ensemble_mse": cell_ensemble_mse,
            "spread_var": cell_spread_var,
        }

    groups = _iter_band_groups()
    rows: List[List[Any]] = []
    for band_name, l_start, l_end in BANDS:
        for group_by, group_val, group_label in groups:
            li_arr, k_arr = _group_cell_indices(l_start, l_end, group_by, group_val)
            cells = int(li_arr.size)
            for stage in STAGES:
                st = per_stage[stage]
                mm_r = float(np.mean(st["mean_member_r"][li_arr, k_arr]))
                ens_r = float(np.mean(st["ensemble_r"][li_arr, k_arr]))
                mm_rmse = float(np.mean(st["mean_member_rmse"][li_arr, k_arr]))
                ens_rmse = float(np.mean(st["ensemble_rmse"][li_arr, k_arr]))
                mm_mse = float(np.mean(st["mean_member_mse"][li_arr, k_arr]))
                ens_mse = float(np.mean(st["ensemble_mse"][li_arr, k_arr]))
                spread_var = float(np.mean(st["spread_var"][li_arr, k_arr]))
                spread_sd = math.sqrt(spread_var)
                id_res = abs(mm_mse - (ens_mse + spread_var))
                mse_red_pct = (100.0 * spread_var / mm_mse) if mm_mse > TINY else float("nan")
                rows.append([
                    band_name, group_by, group_val, group_label, stage,
                    cells, N_YEARS, N_SEEDS,
                    mm_r, ens_r, mm_rmse, ens_rmse,
                    mm_mse, ens_mse, spread_var, spread_sd,
                    id_res, mse_red_pct,
                ])
    return rows, max_cell_identity_res


# ---------------------------------------------------------------------------
# Output 5: loyo_sensitivity.csv (all 34 leave-one-year-out runs, aggregated)
# ---------------------------------------------------------------------------
def _loyo_snapshot(
    truth_sub: Any,
    preds_sub: Mapping[str, Any],
    spring_specs: Mapping[str, Sequence[Tuple[int, List[int], List[int]]]],
) -> Dict[Tuple[str, str, str, str], float]:
    """Evaluate all LOYO target statistics on one synchronized year subset."""
    np = _np()
    cm = {m: _cell_metrics(preds_sub[m], truth_sub) for m in ("post", "ham", "pre")}
    out: Dict[Tuple[str, str, str, str], float] = {}

    for band_name, l_start, l_end in BANDS:
        sl = slice(l_start - 2, l_end - 1)
        for met in LOYO_METRICS:
            vals = {m: float(np.mean(cm[m][met][sl, :])) for m in ("post", "ham", "pre")}
            for m in ("post", "ham", "pre"):
                out[("band_all", band_name, m, met)] = vals[m]
            out[("band_all", band_name, "post_minus_ham", met)] = vals["post"] - vals["ham"]
            out[("band_all", band_name, "post_minus_pre", met)] = vals["post"] - vals["pre"]

    spring_band_map = (
        ("any_spring_vs_none_L2_9", spring_specs["any_spring_vs_none"]),
        ("full_spring_vs_none_L3_9", spring_specs["full_spring_vs_none"]),
    )
    for band_label, lead_list in spring_band_map:
        for met in LOYO_METRICS:
            vals = {}
            for m in ("post", "ham", "pre"):
                diffs = [
                    float(np.mean(cm[m][met][lead - 2, c_ks]) - np.mean(cm[m][met][lead - 2, nc_ks]))
                    for lead, c_ks, nc_ks in lead_list
                ]
                vals[m] = float(np.mean(diffs))
            for m in ("post", "ham", "pre"):
                out[("spring_within_lead", band_label, m, met)] = vals[m]
            out[("spring_within_lead", band_label, "post_minus_ham", met)] = (
                vals["post"] - vals["ham"]
            )
            out[("spring_within_lead", band_label, "post_minus_pre", met)] = (
                vals["post"] - vals["pre"]
            )
    return out


def compute_loyo_sensitivity(
    grid_22: Mapping[str, Any],
    spring_specs: Mapping[str, Sequence[Tuple[int, List[int], List[int]]]],
) -> List[List[Any]]:
    """Compute aggregated Leave-One-Year-Out sensitivity across all 34 years."""
    np = _np()
    truth_22 = grid_22["truth"]
    preds_3 = {m: grid_22[m] for m in ("post", "ham", "pre")}

    full_snap = _loyo_snapshot(truth_22, preds_3, spring_specs)
    loyo_snaps: List[Dict[Tuple[str, str, str, str], float]] = []
    for drop_idx in range(N_YEARS):
        keep = [i for i in range(N_YEARS) if i != drop_idx]
        t_sub = truth_22[:, :, keep]
        p_sub = {m: preds_3[m][:, :, keep] for m in ("post", "ham", "pre")}
        loyo_snaps.append(_loyo_snapshot(t_sub, p_sub, spring_specs))

    ordered_scopes: List[Tuple[str, str]] = [
        ("band_all", band_name) for band_name, _, _ in BANDS
    ] + [
        ("spring_within_lead", "any_spring_vs_none_L2_9"),
        ("spring_within_lead", "full_spring_vs_none_L3_9"),
    ]

    nan_f = float("nan")
    rows: List[List[Any]] = []
    for scope, band_label in ordered_scopes:
        for subject in LOYO_SUBJECTS:
            for met in LOYO_METRICS:
                key = (scope, band_label, subject, met)
                full_val = full_snap[key]
                loyo_vals = np.asarray([snap[key] for snap in loyo_snaps], dtype=np.float64)
                if met != "r" and (not math.isfinite(full_val) or not bool(np.isfinite(loyo_vals).all())):
                    raise ValueError(f"Non-finite LOYO {met} for {key!r}")
                if math.isinf(full_val) or bool(np.isinf(loyo_vals).any()):
                    raise ValueError(f"Infinite LOYO {met} for {key!r}")

                if bool(np.isnan(loyo_vals).any()):
                    rows.append([
                        scope, band_label, subject, met, N_YEARS, N_YEARS,
                        full_val, nan_f, "", nan_f, "", nan_f, nan_f,
                        nan_f, "", nan_f, "", "",
                    ])
                    continue

                min_i = int(np.argmin(loyo_vals))
                max_i = int(np.argmax(loyo_vals))
                loyo_min = float(loyo_vals[min_i])
                loyo_min_year = YEARS[min_i]
                loyo_max = float(loyo_vals[max_i])
                loyo_max_year = YEARS[max_i]
                q25, q50, q75 = np.percentile(loyo_vals, [25.0, 50.0, 75.0])
                loyo_median = float(q50)
                loyo_iqr = float(q75 - q25)

                if math.isnan(full_val):
                    rows.append([
                        scope, band_label, subject, met, N_YEARS, N_YEARS,
                        full_val, loyo_min, loyo_min_year, loyo_max, loyo_max_year,
                        loyo_median, loyo_iqr,
                        nan_f, "", nan_f, "", "",
                    ])
                    continue

                abs_shifts = np.abs(loyo_vals - full_val)
                order = sorted(range(N_YEARS), key=lambda i: (-float(abs_shifts[i]), i))
                i1, i2 = order[0], order[1]
                max_shift = float(abs_shifts[i1])
                max_shift_year = YEARS[i1]
                second_shift = float(abs_shifts[i2])
                second_shift_year = YEARS[i2]
                if full_val > 0.0:
                    n_flips = int(np.sum(loyo_vals < 0.0))
                elif full_val < 0.0:
                    n_flips = int(np.sum(loyo_vals > 0.0))
                else:
                    n_flips = 0

                rows.append([
                    scope, band_label, subject, met, N_YEARS, N_YEARS,
                    full_val, loyo_min, loyo_min_year, loyo_max, loyo_max_year,
                    loyo_median, loyo_iqr,
                    max_shift, max_shift_year, second_shift, second_shift_year,
                    n_flips,
                ])
    return rows


# ---------------------------------------------------------------------------
# Output 6: spring_within_lead.csv (within-lead crossing vs non-crossing)
# ---------------------------------------------------------------------------
def compute_spring_within_lead(
    grid_22: Mapping[str, Any],
    per_method: Mapping[str, Mapping[str, Any]],
    spring_specs: Mapping[str, Sequence[Tuple[int, List[int], List[int]]]],
    idx: Any,
    block_years: int,
    chunk: int,
    diagnostics: Optional[List[str]] = None,
) -> List[List[Any]]:
    """Compute within-lead spring-crossing contrasts and DiD on coexisting leads."""
    np = _np()
    draws = int(idx.shape[0])
    truth_22 = grid_22["truth"]
    def_names = ("any_spring_vs_none", "full_spring_vs_none")
    metrics_3 = ("r", "rmse", "nrmse")

    # Map lead -> position inside each definition's coexisting lead list.
    pos_map: Dict[str, Dict[int, Tuple[int, List[int], List[int]]]] = {
        dn: {
            lead: (pos, c_ks, nc_ks)
            for pos, (lead, c_ks, nc_ks) in enumerate(spring_specs[dn])
        }
        for dn in def_names
    }
    coex_leads_union = sorted(
        {lead for dn in def_names for lead, _, _ in spring_specs[dn]}
    )

    boot_diff: Dict[str, Dict[str, Dict[str, Any]]] = {
        dn: {
            m: {
                met: np.empty((draws, len(spring_specs[dn])), dtype=np.float64)
                for met in metrics_3
            }
            for m in SPRING_METHODS
        }
        for dn in def_names
    }

    for start in range(0, draws, chunk):
        end = min(start + chunk, draws)
        sel = idx[start:end]
        for lead in coex_leads_union:
            li22 = lead - 2
            t_12 = truth_22[li22]
            for m in SPRING_METHODS:
                bm = _boot_lead_metrics_basic(grid_22[m][li22], t_12, sel)
                for dn in def_names:
                    entry = pos_map[dn].get(lead)
                    if entry is None:
                        continue
                    pos, c_ks, nc_ks = entry
                    for met in metrics_3:
                        boot_diff[dn][m][met][start:end, pos] = (
                            bm[met][:, c_ks].mean(axis=1)
                            - bm[met][:, nc_ks].mean(axis=1)
                        )

    rows: List[List[Any]] = []
    for dn in def_names:
        lead_list = spring_specs[dn]
        # Precompute point cross/nocross/diff arrays [n_coex] per method & metric.
        pt_cross: Dict[str, Dict[str, List[float]]] = {
            m: {met: [] for met in metrics_3} for m in SPRING_METHODS
        }
        pt_nocross: Dict[str, Dict[str, List[float]]] = {
            m: {met: [] for met in metrics_3} for m in SPRING_METHODS
        }
        pt_diff: Dict[str, Dict[str, List[float]]] = {
            m: {met: [] for met in metrics_3} for m in SPRING_METHODS
        }
        for lead, c_ks, nc_ks in lead_list:
            li22 = lead - 2
            for m in SPRING_METHODS:
                pm = per_method[m]
                for met in metrics_3:
                    c_val = float(np.mean(pm[met][li22, c_ks]))
                    nc_val = float(np.mean(pm[met][li22, nc_ks]))
                    pt_cross[m][met].append(c_val)
                    pt_nocross[m][met].append(nc_val)
                    pt_diff[m][met].append(c_val - nc_val)

        # Individual coexisting leads + COEXISTING_MEAN.
        lead_entries: List[Tuple[str, Optional[int], int, int]] = [
            (str(lead), pos, len(c_ks), len(nc_ks))
            for pos, (lead, c_ks, nc_ks) in enumerate(lead_list)
        ]
        lead_entries.append((
            "COEXISTING_MEAN",
            None,
            sum(len(c_ks) for _, c_ks, _ in lead_list),
            sum(len(nc_ks) for _, _, nc_ks in lead_list),
        ))

        for lead_label, pos, n_cross, n_nocross in lead_entries:
            for subject in SPRING_SUBJECTS:
                row: List[Any] = [
                    dn, lead_label, subject, n_cross, n_nocross,
                    N_YEARS, block_years, draws,
                ]
                for met in metrics_3:
                    if subject in SPRING_METHODS:
                        if pos is not None:
                            c_v = pt_cross[subject][met][pos]
                            nc_v = pt_nocross[subject][met][pos]
                            d_v = pt_diff[subject][met][pos]
                            b_vec = boot_diff[dn][subject][met][:, pos]
                        else:
                            c_v = float(np.mean(pt_cross[subject][met]))
                            nc_v = float(np.mean(pt_nocross[subject][met]))
                            d_v = float(np.mean(pt_diff[subject][met]))
                            b_vec = boot_diff[dn][subject][met].mean(axis=1)
                    else:
                        other = "ham" if subject == "post_minus_ham" else "pre"
                        if pos is not None:
                            c_v = pt_cross["post"][met][pos] - pt_cross[other][met][pos]
                            nc_v = pt_nocross["post"][met][pos] - pt_nocross[other][met][pos]
                            d_v = pt_diff["post"][met][pos] - pt_diff[other][met][pos]
                            b_vec = (
                                boot_diff[dn]["post"][met][:, pos]
                                - boot_diff[dn][other][met][:, pos]
                            )
                        else:
                            c_v = float(np.mean(pt_cross["post"][met]) - np.mean(pt_cross[other][met]))
                            nc_v = float(np.mean(pt_nocross["post"][met]) - np.mean(pt_nocross[other][met]))
                            d_v = float(np.mean(pt_diff["post"][met]) - np.mean(pt_diff[other][met]))
                            b_vec = (
                                boot_diff[dn]["post"][met].mean(axis=1)
                                - boot_diff[dn][other][met].mean(axis=1)
                            )

                    pt_out, lo_out, hi_out, n_nan = _boot_interval(d_v, b_vec)
                    if met != "r" and (
                        not math.isfinite(c_v)
                        or not math.isfinite(nc_v)
                        or math.isnan(pt_out)
                        or n_nan > 0
                    ):
                        raise ValueError(
                            f"Non-finite spring_within_lead {met} for {dn}/{lead_label}/{subject}"
                        )
                    if met == "r" and (math.isnan(d_v) or n_nan > 0):
                        _emit_or_collect(
                            f"spring_within_lead.csv: undefined r for def={dn}, "
                            f"lead={lead_label}, subject={subject} "
                            f"(point_nan={math.isnan(d_v)}, nan_draws={n_nan}/{draws})",
                            diagnostics,
                        )
                    row.extend([c_v, nc_v, pt_out, lo_out, hi_out])
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Output 7: spring_transitions.csv (fixed-target-season origin transitions)
# ---------------------------------------------------------------------------
def compute_spring_transitions(
    grid_22: Mapping[str, Any],
    per_method: Mapping[str, Mapping[str, Any]],
    idx: Any,
    block_years: int,
    chunk: int,
    diagnostics: Optional[List[str]] = None,
) -> List[List[Any]]:
    """Compute fixed-target-season origin transitions (step=1 and step=3).

    Sign convention: delta_metric(L_later, k) = metric(L_later, k) - metric(L_earlier, k)
    where L_earlier = L_later + step_months (advancing forecast origin from
    origin_from to origin_to on the exact same target season k).
    """
    np = _np()
    draws = int(idx.shape[0])
    truth_22 = grid_22["truth"]
    metrics_3 = ("r", "rmse", "nrmse")

    # Disjoint sub-ranges of L_later for step=1 and step=3.
    sub_ranges: Dict[Tuple[int, str], List[int]] = {
        (1, "2-11"): list(range(2, 12)),
        (1, "12-22"): list(range(12, 23)),
        (3, "2-11"): list(range(2, 12)),
        (3, "12-20"): list(range(12, 21)),
    }
    range_defs: Dict[int, Tuple[Tuple[str, Tuple[str, ...]], ...]] = {
        1: (
            ("2-22", ("2-11", "12-22")),
            ("2-11", ("2-11",)),
            ("12-22", ("12-22",)),
        ),
        3: (
            ("2-20", ("2-11", "12-20")),
            ("2-11", ("2-11",)),
            ("12-20", ("12-20",)),
        ),
    }

    # Precompute index triples (li_later, li_earlier, k0) per (step, sub_name, om0).
    sub_triples: Dict[Tuple[int, str], List[Tuple[Any, Any, Any]]] = {}
    for (step, sub_name), leads_later in sub_ranges.items():
        per_om: List[Tuple[Any, Any, Any]] = []
        for om in MONTHS:
            li_lat = np.asarray([L - 2 for L in leads_later], dtype=np.intp)
            li_ear = np.asarray([L + step - 2 for L in leads_later], dtype=np.intp)
            k0_arr = np.asarray([target_k0_for_origin(L, om) for L in leads_later], dtype=np.intp)
            per_om.append((li_lat, li_ear, k0_arr))
        sub_triples[(step, sub_name)] = per_om

    # Point sums per (step, sub_name, method, metric) -> shape (12,).
    pt_sub_sum: Dict[Tuple[int, str, str, str], Any] = {}
    for (step, sub_name), per_om in sub_triples.items():
        for m in TRANS_BASE_METHODS:
            pm = per_method[m]
            for met in metrics_3:
                arr12 = np.empty(N_MONTHS, dtype=np.float64)
                for om0, (li_lat, li_ear, k0_arr) in enumerate(per_om):
                    arr12[om0] = float(
                        np.sum(pm[met][li_lat, k0_arr] - pm[met][li_ear, k0_arr])
                    )
                pt_sub_sum[(step, sub_name, m, met)] = arr12

    # Bootstrap sums per (step, sub_name, method, metric) -> shape (draws, 12).
    bt_sub_sum: Dict[Tuple[int, str, str, str], Any] = {
        (step, sub_name, m, met): np.empty((draws, N_MONTHS), dtype=np.float64)
        for step, sub_name in sub_ranges
        for m in TRANS_BASE_METHODS
        for met in metrics_3
    }

    for start in range(0, draws, chunk):
        end = min(start + chunk, draws)
        sel = idx[start:end]
        c_size = end - start
        for m in TRANS_BASE_METHODS:
            chunk_m = {
                met: np.empty((c_size, N_LEADS_3MV, N_MONTHS), dtype=np.float64)
                for met in metrics_3
            }
            for li22 in range(N_LEADS_3MV):
                bm = _boot_lead_metrics_basic(grid_22[m][li22], truth_22[li22], sel)
                for met in metrics_3:
                    chunk_m[met][:, li22, :] = bm[met]
            for (step, sub_name), per_om in sub_triples.items():
                for met in metrics_3:
                    buf = bt_sub_sum[(step, sub_name, m, met)]
                    cm_arr = chunk_m[met]
                    for om0, (li_lat, li_ear, k0_arr) in enumerate(per_om):
                        buf[start:end, om0] = (
                            cm_arr[:, li_lat, k0_arr] - cm_arr[:, li_ear, k0_arr]
                        ).sum(axis=1)
            del chunk_m

    def _subject_arrays(
        step: int,
        sub_parts: Tuple[str, ...],
        n_leads: int,
        subject: str,
        met: str,
    ) -> Tuple[Any, Any]:
        denom = float(n_leads)
        if subject in TRANS_BASE_METHODS:
            pt12 = sum(pt_sub_sum[(step, sp, subject, met)] for sp in sub_parts) / denom
            bt12 = sum(bt_sub_sum[(step, sp, subject, met)] for sp in sub_parts) / denom
            return pt12, bt12
        other = "ham" if subject == "post_minus_ham" else "pre"
        pt_a = sum(pt_sub_sum[(step, sp, "post", met)] for sp in sub_parts) / denom
        pt_b = sum(pt_sub_sum[(step, sp, other, met)] for sp in sub_parts) / denom
        bt_a = sum(bt_sub_sum[(step, sp, "post", met)] for sp in sub_parts) / denom
        bt_b = sum(bt_sub_sum[(step, sp, other, met)] for sp in sub_parts) / denom
        return pt_a - pt_b, bt_a - bt_b

    rows: List[List[Any]] = []
    for step in (1, 3):
        indiv_type = "single_month" if step == 1 else "three_month"
        for range_label, sub_parts in range_defs[step]:
            n_leads = sum(len(sub_ranges[(step, sp)]) for sp in sub_parts)
            # Precompute (pt12, bt12) per subject & metric for this (step, range_label).
            subj_data: Dict[Tuple[str, str], Tuple[Any, Any]] = {
                (subj, met): _subject_arrays(step, sub_parts, n_leads, subj, met)
                for subj in TRANS_SUBJECTS
                for met in metrics_3
            }

            # 12 individual origin transitions.
            for om in MONTHS:
                om0 = om - 1
                o_from = ((om - 1 - step) % 12) + 1
                lbl = f"{MONTH_ABBR[o_from - 1]}->{MONTH_ABBR[om - 1]}"
                for subj in TRANS_SUBJECTS:
                    row: List[Any] = [
                        step, range_label, indiv_type, o_from, om, lbl, subj,
                        n_leads, N_YEARS, block_years, draws,
                    ]
                    for met in metrics_3:
                        pt12, bt12 = subj_data[(subj, met)]
                        pt_out, lo_out, hi_out, n_nan = _boot_interval(
                            float(pt12[om0]), bt12[:, om0]
                        )
                        if met != "r" and (math.isnan(pt_out) or n_nan > 0):
                            raise ValueError(
                                f"Non-finite spring_transitions {met} for "
                                f"step={step}/{range_label}/{lbl}/{subj}"
                            )
                        if met == "r" and (math.isnan(float(pt12[om0])) or n_nan > 0):
                            _emit_or_collect(
                                f"spring_transitions.csv: undefined r for step={step}, "
                                f"range={range_label}, label={lbl}, subject={subj} "
                                f"(point_nan={math.isnan(float(pt12[om0]))}, nan_draws={n_nan}/{draws})",
                                diagnostics,
                            )
                        row.extend([pt_out, lo_out, hi_out])
                    rows.append(row)

            # Summary transition contrast rows.
            if step == 1:
                summary_specs = (
                    (
                        "spring_mean", "2-4", "3-5",
                        "Spring_mean(Feb->Mar..Apr->May)", 3 * n_leads,
                        lambda pt12, bt12: (
                            float(pt12[list(SPRING_TO_IDX)].mean()),
                            bt12[:, list(SPRING_TO_IDX)].mean(axis=1),
                        ),
                    ),
                    (
                        "other_mean", "OTHER9", "OTHER9",
                        "Other9_mean", 9 * n_leads,
                        lambda pt12, bt12: (
                            float(pt12[list(OTHER9_TO_IDX)].mean()),
                            bt12[:, list(OTHER9_TO_IDX)].mean(axis=1),
                        ),
                    ),
                    (
                        "spring_vs_other", "ALL", "ALL",
                        "Spring_minus_Other9", 12 * n_leads,
                        lambda pt12, bt12: (
                            float(pt12[list(SPRING_TO_IDX)].mean() - pt12[list(OTHER9_TO_IDX)].mean()),
                            bt12[:, list(SPRING_TO_IDX)].mean(axis=1)
                            - bt12[:, list(OTHER9_TO_IDX)].mean(axis=1),
                        ),
                    ),
                )
            else:
                summary_specs = (
                    (
                        "feb_may_vs_other11", "2_vs_OTHER11", "5_vs_OTHER11",
                        "Feb->May_minus_Other11", 12 * n_leads,
                        lambda pt12, bt12: (
                            float(pt12[FEB_MAY_IDX] - pt12[list(OTHER11_TO_IDX)].mean()),
                            bt12[:, FEB_MAY_IDX] - bt12[:, list(OTHER11_TO_IDX)].mean(axis=1),
                        ),
                    ),
                    (
                        "feb_may_vs_nospring7", "2_vs_NOSPRING7", "5_vs_NOSPRING7",
                        "Feb->May_minus_NoSpring7", 8 * n_leads,
                        lambda pt12, bt12: (
                            float(pt12[FEB_MAY_IDX] - pt12[list(NOSPRING7_TO_IDX)].mean()),
                            bt12[:, FEB_MAY_IDX] - bt12[:, list(NOSPRING7_TO_IDX)].mean(axis=1),
                        ),
                    ),
                )

            for trans_type, o_from_s, o_to_s, lbl, n_pairs, fn in summary_specs:
                for subj in TRANS_SUBJECTS:
                    row = [
                        step, range_label, trans_type, o_from_s, o_to_s, lbl, subj,
                        n_pairs, N_YEARS, block_years, draws,
                    ]
                    for met in metrics_3:
                        pt12, bt12 = subj_data[(subj, met)]
                        pt_v, bt_v = fn(pt12, bt12)
                        pt_out, lo_out, hi_out, n_nan = _boot_interval(pt_v, bt_v)
                        if met != "r" and (math.isnan(pt_out) or n_nan > 0):
                            raise ValueError(
                                f"Non-finite spring_transitions {met} for "
                                f"step={step}/{range_label}/{trans_type}/{subj}"
                            )
                        if met == "r" and (math.isnan(pt_v) or n_nan > 0):
                            _emit_or_collect(
                                f"spring_transitions.csv: undefined r for step={step}, "
                                f"range={range_label}, type={trans_type}, subject={subj} "
                                f"(point_nan={math.isnan(pt_v)}, nan_draws={n_nan}/{draws})",
                                diagnostics,
                            )
                        row.extend([pt_out, lo_out, hi_out])
                    rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Summary formatting (stdout, no paths, no per-year values)
# ---------------------------------------------------------------------------
def _fmt_f(val: float, signed: bool = False) -> str:
    if math.isnan(val):
        return "NaN"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _extract_summary_highlights(
    band_summary_rows: Sequence[Sequence[Any]],
    band_pairs_rows: Sequence[Sequence[Any]],
    spring_within_rows: Sequence[Sequence[Any]],
    spring_trans_rows: Sequence[Sequence[Any]],
) -> Dict[str, Any]:
    bs_idx = {col: i for i, col in enumerate(BAND_SUMMARY_HEADER)}
    bp_idx = {col: i for i, col in enumerate(BAND_PAIRS_HEADER)}
    sw_idx = {col: i for i, col in enumerate(SPRING_WITHIN_LEAD_HEADER)}
    st_idx = {col: i for i, col in enumerate(SPRING_TRANSITIONS_HEADER)}

    overall_methods: Dict[str, Dict[str, float]] = {}
    for r in band_summary_rows:
        if r[0] == "2-23" and r[1] == "ALL" and r[4] in ("post", "ham", "pre"):
            overall_methods[str(r[4])] = {
                "r": float(r[bs_idx["r"]]),
                "rmse": float(r[bs_idx["rmse"]]),
                "nrmse": float(r[bs_idx["nrmse"]]),
                "rms_rmse": float(r[bs_idx["rms_rmse"]]),
                "pooled_nrmse": float(r[bs_idx["pooled_nrmse"]]),
            }

    overall_pairs: Dict[str, Dict[str, float]] = {}
    for r in band_pairs_rows:
        if r[0] == "2-23" and r[1] == "ALL":
            key = f"{r[4]}_minus_{r[5]}"
            overall_pairs[key] = {
                "delta_r": float(r[bp_idx["delta_r"]]),
                "delta_r_low": float(r[bp_idx["delta_r_low"]]),
                "delta_r_high": float(r[bp_idx["delta_r_high"]]),
                "delta_rmse": float(r[bp_idx["delta_rmse"]]),
                "delta_rmse_low": float(r[bp_idx["delta_rmse_low"]]),
                "delta_rmse_high": float(r[bp_idx["delta_rmse_high"]]),
                "delta_nrmse": float(r[bp_idx["delta_nrmse"]]),
                "delta_rms_rmse": float(r[bp_idx["delta_rms_rmse"]]),
            }

    spring_within: Dict[Tuple[str, str], Dict[str, float]] = {}
    for r in spring_within_rows:
        if r[1] == "COEXISTING_MEAN" and r[2] in ("post", "ham", "post_minus_ham"):
            spring_within[(str(r[0]), str(r[2]))] = {
                "diff_r": float(r[sw_idx["diff_r"]]),
                "diff_r_low": float(r[sw_idx["diff_r_low"]]),
                "diff_r_high": float(r[sw_idx["diff_r_high"]]),
                "diff_rmse": float(r[sw_idx["diff_rmse"]]),
                "diff_rmse_low": float(r[sw_idx["diff_rmse_low"]]),
                "diff_rmse_high": float(r[sw_idx["diff_rmse_high"]]),
            }

    spring_trans: Dict[Tuple[int, str, str, str], Dict[str, float]] = {}
    for r in spring_trans_rows:
        if (
            (r[0] == 1 and r[1] == "2-22" and r[2] == "spring_vs_other")
            or (r[0] == 3 and r[1] == "2-20" and r[2] == "feb_may_vs_nospring7")
        ) and r[6] in ("post", "ham", "post_minus_ham"):
            spring_trans[(int(r[0]), str(r[1]), str(r[2]), str(r[6]))] = {
                "delta_r": float(r[st_idx["delta_r"]]),
                "delta_r_low": float(r[st_idx["delta_r_low"]]),
                "delta_r_high": float(r[st_idx["delta_r_high"]]),
                "delta_rmse": float(r[st_idx["delta_rmse"]]),
                "delta_rmse_low": float(r[st_idx["delta_rmse_low"]]),
                "delta_rmse_high": float(r[st_idx["delta_rmse_high"]]),
            }

    return {
        "overall_methods": overall_methods,
        "overall_pairs": overall_pairs,
        "spring_within": spring_within,
        "spring_trans": spring_trans,
    }


def format_summary(res: Mapping[str, Any]) -> str:
    """Format concise, reproducible stdout report (no personal paths, no per-year values)."""
    ver = res["verification"]
    hl = res["highlights"]
    row_counts = res["row_counts"]
    lines: List[str] = [
        "DIAGNOSE_CALENDAR_OK",
        (
            "Verification (L=2..23, lead 1 excluded): %d runs checked; "
            "max_seed_truth_diff=%.3e; max_grid_truth_diff=%.3e; "
            "max_ensemble_diff=%.3e; max_seed_mse_identity_residual=%.3e; "
            "code_sha256_checked=%s"
            % (
                ver["n_runs_checked"],
                ver["max_seed_truth_diff"],
                ver["max_grid_truth_diff"],
                ver["max_ensemble_diff"],
                res["max_seed_identity_residual"],
                "yes" if ver["code_sha256_checked"] else "no",
            )
        ),
        (
            "Caveats: run.json train_mse is in-sample optimization loss ONLY "
            "(never treated as out-of-sample error or mixed with GODAS scores). "
            "Seasonal and spring-crossing differences are descriptive calendar associations "
            "on 1984-2017 hindcasts, not causal attribution."
        ),
        (
            "Weighting: cell_equal arithmetic means (r, rmse, nrmse, murphy_*) are reported "
            "alongside MSE- and variance-weighted pooled metrics (rms_rmse, rms_obs_sd, pooled_nrmse)."
        ),
        (
            "Bootstrap: synchronized %d-year circular block, draws=%d, seed=%d."
            % (res["block_years"], res["draws"], res["seed"])
        ),
        "--- 2-23 ALL (264 cells) ---",
    ]
    for m in ("post", "ham", "pre"):
        d = hl["overall_methods"][m]
        lines.append(
            "  %s: r=%s rmse=%s nrmse=%s rms_rmse=%s pooled_nrmse=%s"
            % (
                m,
                _fmt_f(d["r"]),
                _fmt_f(d["rmse"]),
                _fmt_f(d["nrmse"]),
                _fmt_f(d["rms_rmse"]),
                _fmt_f(d["pooled_nrmse"]),
            )
        )
    for key, label in (("post_minus_ham", "post - ham"), ("post_minus_pre", "post - pre")):
        d = hl["overall_pairs"][key]
        lines.append(
            "  %s: delta_r=%s [%s, %s] delta_rmse=%s [%s, %s] delta_nrmse=%s delta_rms_rmse=%s"
            % (
                label,
                _fmt_f(d["delta_r"], signed=True),
                _fmt_f(d["delta_r_low"], signed=True),
                _fmt_f(d["delta_r_high"], signed=True),
                _fmt_f(d["delta_rmse"], signed=True),
                _fmt_f(d["delta_rmse_low"], signed=True),
                _fmt_f(d["delta_rmse_high"], signed=True),
                _fmt_f(d["delta_nrmse"], signed=True),
                _fmt_f(d["delta_rms_rmse"], signed=True),
            )
        )

    lines.append("--- Within-lead spring-crossing calendar associations (COEXISTING_MEAN) ---")
    for dn, lead_tag in (("any_spring_vs_none", "L2..9"), ("full_spring_vs_none", "L3..9")):
        for subj in ("post", "ham", "post_minus_ham"):
            d = hl["spring_within"][(dn, subj)]
            lines.append(
                "  %s (%s) %s: diff_r=%s [%s, %s] diff_rmse=%s [%s, %s]"
                % (
                    dn,
                    lead_tag,
                    subj,
                    _fmt_f(d["diff_r"], signed=True),
                    _fmt_f(d["diff_r_low"], signed=True),
                    _fmt_f(d["diff_r_high"], signed=True),
                    _fmt_f(d["diff_rmse"], signed=True),
                    _fmt_f(d["diff_rmse_low"], signed=True),
                    _fmt_f(d["diff_rmse_high"], signed=True),
                )
            )

    lines.append("--- Fixed-target-season spring transition calendar associations ---")
    for key, desc in (
        ((1, "2-22", "spring_vs_other"), "step=1 (2-22) spring_vs_other"),
        ((3, "2-20", "feb_may_vs_nospring7"), "step=3 (2-20) Feb->May_vs_nospring7"),
    ):
        for subj in ("post", "ham", "post_minus_ham"):
            d = hl["spring_trans"][(key[0], key[1], key[2], subj)]
            lines.append(
                "  %s %s: delta_r=%s [%s, %s] delta_rmse=%s [%s, %s]"
                % (
                    desc,
                    subj,
                    _fmt_f(d["delta_r"], signed=True),
                    _fmt_f(d["delta_r_low"], signed=True),
                    _fmt_f(d["delta_r_high"], signed=True),
                    _fmt_f(d["delta_rmse"], signed=True),
                    _fmt_f(d["delta_rmse_low"], signed=True),
                    _fmt_f(d["delta_rmse_high"], signed=True),
                )
            )

    lines.append("Outputs:")
    for fname in OUTPUT_FILES:
        lines.append(f"  {fname}: {row_counts[fname]} rows")

    summary_text = "\n".join(lines)
    if _PATHLIKE.search(summary_text):
        raise ValueError("Path-like string detected in stdout summary")
    return summary_text


# ---------------------------------------------------------------------------
# Pipeline and CLI
# ---------------------------------------------------------------------------
def run(
    grid_path: Path,
    runs_root: Path,
    out_dir: Path,
    draws: Optional[int] = None,
    seed: Optional[int] = None,
    block_years: Optional[int] = None,
    chunk: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate inputs, compute all seven diagnostic tables, and write atomically."""
    grid_path = Path(grid_path)
    runs_root = Path(runs_root)
    out_dir = Path(out_dir)
    _check_output_dir(out_dir)

    d, s, b, c = _resolve_bootstrap_params(draws, seed, block_years, chunk)
    grid = load_grid_npz(grid_path)
    seeds_22, verification = load_runs_root(runs_root, grid)
    grid_22 = _slice_grid_22(grid)

    cal_table = build_calendar_table()
    spring_specs = _spring_coexisting_specs(cal_table)
    idx = block_indices(N_YEARS, b, d, s)

    diagnostics: List[str] = []
    cell_rows, per_method = compute_cell_metrics(grid_22, cal_table, diagnostics=diagnostics)
    band_summary_rows = compute_band_summary(per_method)
    band_pairs_rows = compute_band_pairs(
        grid_22, per_method, idx, b, c, diagnostics=diagnostics
    )
    seed_ensemble_rows, max_seed_id_res = compute_seed_ensemble(grid_22, seeds_22)
    loyo_rows = compute_loyo_sensitivity(grid_22, spring_specs)
    spring_within_rows = compute_spring_within_lead(
        grid_22, per_method, spring_specs, idx, b, c, diagnostics=diagnostics
    )
    spring_trans_rows = compute_spring_transitions(
        grid_22, per_method, idx, b, c, diagnostics=diagnostics
    )

    payloads: Dict[str, str] = {
        "cell_metrics.csv": _serialize_csv(
            CELL_METRICS_HEADER,
            cell_rows,
            nan_cols=("r", "murphy_scale", "murphy_unexplained"),
        ),
        "band_summary.csv": _serialize_csv(
            BAND_SUMMARY_HEADER,
            band_summary_rows,
            nan_cols=("r", "murphy_scale", "murphy_unexplained"),
        ),
        "band_pairs.csv": _serialize_csv(
            BAND_PAIRS_HEADER,
            band_pairs_rows,
            nan_cols=(
                "delta_r", "delta_r_low", "delta_r_high",
                "delta_murphy_scale", "delta_murphy_scale_low", "delta_murphy_scale_high",
                "delta_murphy_unexplained", "delta_murphy_unexplained_low",
                "delta_murphy_unexplained_high",
            ),
        ),
        "seed_ensemble.csv": _serialize_csv(
            SEED_ENSEMBLE_HEADER,
            seed_ensemble_rows,
            nan_cols=("mean_member_r", "ensemble_r", "mse_reduction_pct"),
        ),
        "loyo_sensitivity.csv": _serialize_csv(
            LOYO_SENSITIVITY_HEADER,
            loyo_rows,
            nan_cols=(
                "full_val", "loyo_min", "loyo_max", "loyo_median", "loyo_iqr",
                "max_abs_shift", "second_max_abs_shift",
            ),
        ),
        "spring_within_lead.csv": _serialize_csv(
            SPRING_WITHIN_LEAD_HEADER,
            spring_within_rows,
            nan_cols=("cross_r", "nocross_r", "diff_r", "diff_r_low", "diff_r_high"),
        ),
        "spring_transitions.csv": _serialize_csv(
            SPRING_TRANSITIONS_HEADER,
            spring_trans_rows,
            nan_cols=("delta_r", "delta_r_low", "delta_r_high"),
        ),
    }

    row_counts = {
        "cell_metrics.csv": len(cell_rows),
        "band_summary.csv": len(band_summary_rows),
        "band_pairs.csv": len(band_pairs_rows),
        "seed_ensemble.csv": len(seed_ensemble_rows),
        "loyo_sensitivity.csv": len(loyo_rows),
        "spring_within_lead.csv": len(spring_within_rows),
        "spring_transitions.csv": len(spring_trans_rows),
    }
    highlights = _extract_summary_highlights(
        band_summary_rows,
        band_pairs_rows,
        spring_within_rows,
        spring_trans_rows,
    )

    # Re-check output directory immediately before writing; emit warnings only after success.
    _check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in OUTPUT_FILES:
        _atomic_write_text(out_dir / fname, payloads[fname])

    for msg in diagnostics:
        print("WARNING: " + msg, file=sys.stderr)

    return {
        "row_counts": row_counts,
        "verification": verification,
        "max_seed_identity_residual": max_seed_id_res,
        "draws": d,
        "seed": s,
        "block_years": b,
        "chunk": c,
        "highlights": highlights,
        "warnings": diagnostics,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calendar, Murphy decomposition, 3-seed ensemble, LOYO, and "
            "spring-barrier diagnostics for the Nino3.4 grid (leads 2..23)."
        )
    )
    parser.add_argument(
        "--grid", type=Path, required=True, help="Path to grid.npz from score_grid.py."
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        required=True,
        help="Path to runs root containing all 792 L02..L23 run directories.",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New or empty output directory."
    )
    parser.add_argument(
        "--draws", type=int, default=DEFAULT_DRAWS, help="Bootstrap draws (default 10000)."
    )
    parser.add_argument(
        "--seed", type=int, default=BOOTSTRAP_SEED, help="Bootstrap seed (default 20261225)."
    )
    parser.add_argument(
        "--block-years",
        type=int,
        default=DEFAULT_BLOCK_YEARS,
        help="Circular block length in years (default 3).",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=DEFAULT_CHUNK,
        help="Bootstrap chunk size in draws (default 500).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run(
        args.grid,
        args.runs_root,
        args.out,
        draws=args.draws,
        seed=args.seed,
        block_years=args.block_years,
        chunk=args.chunk,
    )
    print(format_summary(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
