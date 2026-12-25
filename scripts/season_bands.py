"""Lead-band and target-season summary tables for the Nino3.4 grid.

Implements the "target season and lead band" section of docs/lead-season.md
using the frozen ocean scoring array (grid.npz from scripts/score_grid.py) and
the atmospheric auxiliary array (yearly_arrays.npz from scripts/grid_aux.py).

CLI:
  python -B scripts/season_bands.py \
      --grid runs/lead-scores-v1/grid.npz \
      --atmosphere runs/lead-aux-v1/yearly_arrays.npz \
      --out runs/lead-bands-v1

Outputs (written atomically to a new or empty directory):
  - seasons.csv           (325 data rows: 5 bands x 13 seasons x 5 methods)
  - season_pairs.csv      (130 data rows: 5 bands x 13 seasons x 2 pairs)
  - season_atmosphere.csv (585 data rows: 5 bands x 13 seasons x 9 experiments)

Conventions:
  - Lead 1 (index 0, two-month target) is strictly excluded from all outputs.
  - Lead bands: "2-6" (idx 1:6), "7-12" (idx 6:12), "13-18" (idx 12:18),
    "19-23" (idx 18:23), and "2-23" (idx 1:23).
  - Target seasons: JFM..DJF followed by ALL (equal-weight mean across the
    12 seasons and all leads in the band).
  - Correlation r uses plain arithmetic mean (never nanmean, never 0-filled).
    Undefined r propagates as NaN (blank CSV field) with warnings on stderr.
  - Paired bootstrap reuses score_grid.block_indices and score_grid.boot_metrics
    with synchronized year indices (defaults: 10,000 draws, seed 20261225,
    3-year circular block).
  - Simultaneous 95% bands are computed per (band, pair, metric) across the
    12 individual seasons only; ALL rows leave all 6 *_sim_* fields blank.
  - Atmosphere output is descriptive only (no bootstrap) over each cell's
    valid evaluation years (2000..2017).

Python 3.9 compatible, cross-platform, stdlib-only at import time (numpy,
score_grid, and grid_aux are imported lazily).
"""

import argparse
import csv
import io
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

N_LEADS = 23
N_MONTHS = 12
N_YEARS = 34
FIRST_YEAR = 1984
YEARS: Tuple[int, ...] = tuple(range(FIRST_YEAR, FIRST_YEAR + N_YEARS))
EVAL_FIRST_YEAR = 2000
EVAL_OFFSET = EVAL_FIRST_YEAR - FIRST_YEAR  # 16
EVAL_YEARS: Tuple[int, ...] = tuple(range(EVAL_FIRST_YEAR, FIRST_YEAR + N_YEARS))
N_EVAL = len(EVAL_YEARS)  # 18

GRID_SHAPE: Tuple[int, int, int] = (N_LEADS, N_MONTHS, N_YEARS)
AVAIL_SHAPE: Tuple[int, int, int] = (N_LEADS, N_MONTHS, N_EVAL)
N_EXP = 9
PRED_SHAPE: Tuple[int, int, int, int] = (N_LEADS, N_MONTHS, N_EXP, N_EVAL)
TRUTH_TOL = 1e-6

GRID_KEYS: Tuple[str, ...] = ("truth", "pre", "post", "scratch", "ham", "persistence")
ATM_KEYS: Tuple[str, ...] = ("truth", "pred", "avail", "eval_years", "experiments")
EXP_NAMES: Tuple[str, ...] = (
    "B0_raw",
    "B0_cal",
    "B1_soi",
    "B2_slp",
    "B3_olr_boxes",
    "B3_olr_index",
    "B4_joint",
    "B4_joint_negctrl",
    "B12_pressure",
)
RAW_IDX = EXP_NAMES.index("B0_raw")
CAL_IDX = EXP_NAMES.index("B0_cal")

SEASONS_3: Tuple[str, ...] = (
    "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA",
    "JAS", "ASO", "SON", "OND", "NDJ", "DJF",
)
SEASON_LABELS: Tuple[str, ...] = SEASONS_3 + ("ALL",)

OCEAN_METHODS: Tuple[str, ...] = ("post", "ham", "pre", "scratch", "persistence")
OCEAN_PAIRS: Tuple[Tuple[str, str], ...] = (("post", "ham"), ("post", "pre"))

# Disjoint bands covering leads 2..23 (0-based indices 1..22; lead 1 excluded).
DISJOINT_BANDS: Tuple[Tuple[str, slice], ...] = (
    ("2-6", slice(1, 6)),
    ("7-12", slice(6, 12)),
    ("13-18", slice(12, 18)),
    ("19-23", slice(18, 23)),
)
OVERALL_BAND: Tuple[str, slice] = ("2-23", slice(1, 23))
ALL_BANDS: Tuple[Tuple[str, slice], ...] = DISJOINT_BANDS + (OVERALL_BAND,)

SEASONS_HEADER: Tuple[str, ...] = (
    "band", "season", "method", "cells", "n_years",
    "r", "rmse", "mae", "bias", "sd_ratio",
)
SEASON_PAIRS_HEADER: Tuple[str, ...] = (
    "band", "season", "a", "b", "cells", "n_years", "block_years", "draws",
    "delta_r", "r_low", "r_high", "r_sim_half_width", "r_sim_low", "r_sim_high",
    "delta_rmse", "rmse_low", "rmse_high",
    "rmse_sim_half_width", "rmse_sim_low", "rmse_sim_high",
)
SEASON_ATM_HEADER: Tuple[str, ...] = (
    "band", "season", "experiment", "cells", "valid_cell_years",
    "total_cell_years", "n_years_mean", "rmse", "delta_raw", "delta_cal",
)

OUTPUT_FILES: Tuple[str, ...] = (
    "seasons.csv",
    "season_pairs.csv",
    "season_atmosphere.csv",
)

_PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")


# ---------------------------------------------------------------------------
# Lazy imports (zero import-time side effects)
# ---------------------------------------------------------------------------
def _np() -> Any:
    import numpy as np

    return np


def _score_grid() -> Any:
    if __package__:
        from . import score_grid as sg
    else:
        import score_grid as sg
    return sg


def _grid_aux() -> Any:
    if __package__:
        from . import grid_aux as ga
    else:
        import grid_aux as ga
    return ga


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _emit_or_collect(msg: str, diagnostics: Optional[List[str]]) -> None:
    if diagnostics is not None:
        diagnostics.append(msg)
    else:
        print("WARNING: " + msg, file=sys.stderr)


def _check_output_dir(out_dir: Path) -> None:
    """Allow a new or existing empty directory; reject files and non-empty dirs."""
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
    if any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {out_dir}"
        )


def _decode_string_array(arr: Any, name: str) -> Tuple[str, ...]:
    """Convert a 1-D unicode or bytes numpy array to a tuple of str."""
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.dtype.kind == "U":
        return tuple(str(x) for x in arr.tolist())
    if arr.dtype.kind == "S":
        out: List[str] = []
        for item in arr.tolist():
            try:
                out.append(item.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise ValueError(f"{name} contains invalid UTF-8 bytes") from exc
        return tuple(out)
    raise ValueError(f"{name} must have string/bytes dtype, got {arr.dtype}")


def _validate_int_array(arr: Any, name: str) -> None:
    np = _np()
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer (non-bool) dtype, got {arr.dtype}")


def _lead_index_to_band(li: int) -> str:
    for name, sl in DISJOINT_BANDS:
        if sl.start <= li < sl.stop:
            return name
    raise ValueError(f"Lead index {li} is outside leads 2..23 (indices 1..22)")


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
    """Write UTF-8 LF text atomically via a sibling .tmp file."""
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------------
# Strict read-only loaders & validation
# ---------------------------------------------------------------------------
def load_grid_npz(path: Path) -> Dict[str, Any]:
    """Read and validate grid.npz from scripts/score_grid.py (read-only)."""
    np = _np()
    sg = _score_grid()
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
                raise ValueError(
                    f"grid['years'] must equal {FIRST_YEAR}..{YEARS[-1]}"
                )
    truth_std = out["truth"][1:].std(axis=-1)
    if bool(np.any(truth_std <= sg.TINY)):
        raise ValueError("grid['truth'] has zero variance on one or more cells in leads 2..23")
    return out


def load_atmosphere_npz(path: Path, grid: Mapping[str, Any]) -> Dict[str, Any]:
    """Read and validate yearly_arrays.npz from scripts/grid_aux.py (read-only)."""
    np = _np()
    ga = _grid_aux()
    path = Path(path)
    expected_eval = tuple(int(y) for y in ga.EVAL_YEARS)
    expected_exps = tuple(str(x) for x in ga.EXP_NAMES)
    if expected_eval != EVAL_YEARS:
        raise ValueError("Internal mismatch between expected EVAL_YEARS and grid_aux.EVAL_YEARS")
    if expected_exps != EXP_NAMES:
        raise ValueError("Internal mismatch between expected EXP_NAMES and grid_aux.EXP_NAMES")

    with np.load(str(path), allow_pickle=False) as data:
        missing = [k for k in ATM_KEYS if k not in data.files]
        if missing:
            raise ValueError(
                f"yearly_arrays.npz missing required keys: {', '.join(missing)}"
            )
        eval_years = data["eval_years"]
        _validate_int_array(eval_years, "atmosphere['eval_years']")
        if eval_years.shape != (N_EVAL,):
            raise ValueError(
                f"atmosphere['eval_years'] must have shape ({N_EVAL},), got {eval_years.shape}"
            )
        if not bool(
            np.array_equal(
                eval_years.astype(np.int64), np.asarray(expected_eval, dtype=np.int64)
            )
        ):
            raise ValueError(
                f"atmosphere['eval_years'] must equal {expected_eval[0]}..{expected_eval[-1]}"
            )

        experiments = _decode_string_array(data["experiments"], "atmosphere['experiments']")
        if experiments != expected_exps:
            raise ValueError(
                f"atmosphere['experiments'] must match {expected_exps!r}, got {experiments!r}"
            )

        avail = data["avail"]
        if avail.dtype != np.bool_:
            raise ValueError(f"atmosphere['avail'] must have bool dtype, got {avail.dtype}")
        if avail.shape != AVAIL_SHAPE:
            raise ValueError(
                f"atmosphere['avail'] must have shape {AVAIL_SHAPE}, got {avail.shape}"
            )
        if bool(np.any(avail[1:].sum(axis=2) < 1)):
            raise ValueError(
                "atmosphere['avail'] has at least one cell with zero valid years in leads 2..23"
            )

        truth = data["truth"]
        if truth.dtype != np.float64:
            raise ValueError(f"atmosphere['truth'] must be float64, got {truth.dtype}")
        if truth.shape != AVAIL_SHAPE:
            raise ValueError(
                f"atmosphere['truth'] must have shape {AVAIL_SHAPE}, got {truth.shape}"
            )

        pred = data["pred"]
        if pred.dtype != np.float64:
            raise ValueError(f"atmosphere['pred'] must be float64, got {pred.dtype}")
        if pred.shape != PRED_SHAPE:
            raise ValueError(
                f"atmosphere['pred'] must have shape {PRED_SHAPE}, got {pred.shape}"
            )

        if "n_train" in data.files:
            n_train = data["n_train"]
            _validate_int_array(n_train, "atmosphere['n_train']")
            if n_train.shape != AVAIL_SHAPE:
                raise ValueError(
                    f"atmosphere['n_train'] must have shape {AVAIL_SHAPE}, got {n_train.shape}"
                )
            if bool(np.any(n_train < 0)):
                raise ValueError("atmosphere['n_train'] contains negative values")

        avail_copy = avail.copy()
        truth_copy = truth.copy()
        pred_copy = pred.copy()
        eval_years_copy = eval_years.copy()

    # Validate valid positions (avail == True) safely without NaN bypass.
    atm_truth_valid = truth_copy[avail_copy]
    grid_truth_valid = grid["truth"][:, :, EVAL_OFFSET:][avail_copy]
    if not bool(np.isfinite(atm_truth_valid).all()):
        raise ValueError("atmosphere['truth'] contains non-finite values where avail is True")
    truth_diff = np.abs(atm_truth_valid - grid_truth_valid)
    if bool(np.any(truth_diff > TRUTH_TOL)):
        max_dev = float(np.max(truth_diff))
        raise ValueError(
            f"atmosphere['truth'] disagrees with grid['truth'] where avail is True "
            f"(max diff {max_dev:.3g} > tol {TRUTH_TOL:.1g})"
        )

    avail_exp = np.broadcast_to(avail_copy[:, :, None, :], pred_copy.shape)
    if not bool(np.isfinite(pred_copy[avail_exp]).all()):
        raise ValueError("atmosphere['pred'] contains non-finite values where avail is True")

    raw_valid = pred_copy[:, :, RAW_IDX, :][avail_copy]
    post_valid = grid["post"][:, :, EVAL_OFFSET:][avail_copy]
    raw_diff = np.abs(raw_valid - post_valid)
    if bool(np.any(raw_diff > TRUTH_TOL)):
        max_dev = float(np.max(raw_diff))
        raise ValueError(
            f"atmosphere['pred'] (B0_raw) disagrees with grid['post'] where avail is True "
            f"(max diff {max_dev:.3g} > tol {TRUTH_TOL:.1g})"
        )

    return {
        "truth": truth_copy,
        "pred": pred_copy,
        "avail": avail_copy,
        "eval_years": eval_years_copy,
        "experiments": experiments,
    }


# ---------------------------------------------------------------------------
# Output 1: seasons.csv
# ---------------------------------------------------------------------------
def compute_seasons(
    grid: Mapping[str, Any],
    diagnostics: Optional[List[str]] = None,
) -> List[List[Any]]:
    """Compute equal-weight per-cell ocean metrics for each (band, season, method)."""
    np = _np()
    sg = _score_grid()

    truth_22 = grid["truth"][1:]
    per_method: Dict[str, Dict[str, Any]] = {}
    for method in OCEAN_METHODS:
        m = sg.metrics(grid[method][1:], truth_22)
        if bool(np.isinf(m["r"]).any()):
            raise ValueError(f"Infinite r encountered for method {method!r}")
        for col in ("rmse", "mae", "bias", "sd_ratio"):
            if not bool(np.isfinite(m[col]).all()):
                raise ValueError(f"Non-finite {col} encountered for method {method!r}")
        per_method[method] = m

    rows: List[List[Any]] = []
    for band_name, sl in ALL_BANDS:
        bo = slice(sl.start - 1, sl.stop - 1)
        for season in SEASON_LABELS:
            for method in OCEAN_METHODS:
                m = per_method[method]
                if season == "ALL":
                    r_slice = m["r"][bo, :]
                    cells = int(r_slice.size)
                    r_val = float(np.mean(r_slice))
                    rmse_val = float(np.mean(m["rmse"][bo, :]))
                    mae_val = float(np.mean(m["mae"][bo, :]))
                    bias_val = float(np.mean(m["bias"][bo, :]))
                    sd_val = float(np.mean(m["sd_ratio"][bo, :]))
                else:
                    k = SEASONS_3.index(season)
                    r_slice = m["r"][bo, k]
                    cells = int(r_slice.size)
                    r_val = float(np.mean(r_slice))
                    rmse_val = float(np.mean(m["rmse"][bo, k]))
                    mae_val = float(np.mean(m["mae"][bo, k]))
                    bias_val = float(np.mean(m["bias"][bo, k]))
                    sd_val = float(np.mean(m["sd_ratio"][bo, k]))
                nan_count = int(np.isnan(r_slice).sum())
                if nan_count > 0:
                    _emit_or_collect(
                        f"seasons.csv: undefined r for band={band_name}, "
                        f"season={season}, method={method} "
                        f"({nan_count}/{cells} cells NaN); r left blank",
                        diagnostics,
                    )
                for col_name, val in (
                    ("rmse", rmse_val),
                    ("mae", mae_val),
                    ("bias", bias_val),
                    ("sd_ratio", sd_val),
                ):
                    if not math.isfinite(val):
                        raise ValueError(
                            f"Non-finite {col_name} for band={band_name}, "
                            f"season={season}, method={method}"
                        )
                rows.append([
                    band_name, season, method, cells, N_YEARS,
                    r_val, rmse_val, mae_val, bias_val, sd_val,
                ])
    return rows


# ---------------------------------------------------------------------------
# Output 2: season_pairs.csv
# ---------------------------------------------------------------------------
def _resolve_bootstrap_params(
    draws: Optional[int],
    seed: Optional[int],
    block_years: Optional[int],
    chunk: Optional[int],
) -> Tuple[int, int, int, int]:
    sg = _score_grid()
    d = sg.DEFAULT_DRAWS if draws is None else draws
    s = sg.BOOTSTRAP_SEED if seed is None else seed
    b = sg.PRIMARY_BLOCK if block_years is None else block_years
    c = sg.CHUNK_DRAWS if chunk is None else chunk
    for name, val in (
        ("draws", d),
        ("seed", s),
        ("block_years", b),
        ("chunk", c),
    ):
        if not _is_strict_int(val):
            raise ValueError(f"{name} must be an integer, got {val!r}")
    if c < 1:
        raise ValueError(f"chunk must be >= 1, got {c}")
    if not 1 <= b <= N_YEARS:
        raise ValueError(f"block_years must be in 1..{N_YEARS}, got {b}")
    if d < 1:
        raise ValueError(f"draws must be >= 1, got {d}")
    if not 0 <= s < 2 ** 32:
        raise ValueError(f"seed must be in 0..2**32-1, got {s}")
    return d, s, b, c


def _simultaneous_bounds(point_12: Any, boot_12: Any) -> Tuple[float, Any, Any]:
    np = _np()
    max_dev = np.max(np.abs(boot_12 - point_12[None, :]), axis=1)
    hw = float(np.percentile(max_dev, 95.0))
    return hw, point_12 - hw, point_12 + hw


def compute_season_pairs(
    grid: Mapping[str, Any],
    draws: Optional[int] = None,
    seed: Optional[int] = None,
    block_years: Optional[int] = None,
    chunk: Optional[int] = None,
    diagnostics: Optional[List[str]] = None,
) -> List[List[Any]]:
    """Compute synchronized paired bootstrap intervals and 12-season simultaneous bands.

    Note on undefined r (deliberate difference from score_grid._r_interval):
    when a point delta_r is finite while one or more bootstrap draws are NaN,
    this function retains the finite point delta_r and blanks only
    (r_low, r_high) (plus all 12 simultaneous r_sim_* bounds), whereas
    score_grid._r_interval blanks all three (delta_r, r_low, r_high).
    When the point delta_r itself is NaN, all three are blanked.
    """
    np = _np()
    sg = _score_grid()
    d, s, b, c = _resolve_bootstrap_params(draws, seed, block_years, chunk)
    if any(a_name != "post" for a_name, _ in OCEAN_PAIRS):
        raise ValueError(
            f"OCEAN_PAIRS must use 'post' as the first element, got {OCEAN_PAIRS!r}"
        )

    # Point estimates over leads 2..23 (indices 1..22).
    truth_22 = grid["truth"][1:]
    point_methods = ("post",) + tuple(other for _, other in OCEAN_PAIRS)
    point: Dict[str, Dict[str, Any]] = {}
    for m in point_methods:
        pm = sg.metrics(grid[m][1:], truth_22)
        if bool(np.isinf(pm["r"]).any()):
            raise ValueError(f"Infinite point r for method {m!r}")
        if not bool(np.isfinite(pm["rmse"]).all()):
            raise ValueError(f"Non-finite point rmse for method {m!r}")
        point[m] = pm

    # Single shared circular block index matrix across all leads, seasons, and methods.
    idx = sg.block_indices(N_YEARS, b, d, s)

    # Four disjoint-band accumulators of shape (draws, 12) per (pair, metric).
    acc: Dict[Tuple[str, str, str], Any] = {
        (bname, other, metric): np.zeros((d, N_MONTHS), dtype=np.float64)
        for bname, _ in DISJOINT_BANDS
        for _, other in OCEAN_PAIRS
        for metric in ("r", "rmse")
    }
    for li in range(1, N_LEADS):
        bname = _lead_index_to_band(li)
        t_li = grid["truth"][li]
        r_post, rmse_post = sg.boot_metrics(grid["post"][li], t_li, idx, chunk=c)
        if bool(np.isinf(r_post).any()):
            raise ValueError(f"Infinite bootstrap r for post at lead {li + 1}")
        if not bool(np.isfinite(rmse_post).all()):
            raise ValueError(f"Non-finite bootstrap rmse for post at lead {li + 1}")
        for _, other in OCEAN_PAIRS:
            r_other, rmse_other = sg.boot_metrics(grid[other][li], t_li, idx, chunk=c)
            if bool(np.isinf(r_other).any()):
                raise ValueError(f"Infinite bootstrap r for {other} at lead {li + 1}")
            if not bool(np.isfinite(rmse_other).all()):
                raise ValueError(f"Non-finite bootstrap rmse for {other} at lead {li + 1}")
            acc[(bname, other, "r")] += r_post - r_other
            acc[(bname, other, "rmse")] += rmse_post - rmse_other
            del r_other, rmse_other
        del r_post, rmse_post

    nan_f = float("nan")
    rows: List[List[Any]] = []
    for band_name, sl in ALL_BANDS:
        n_leads = sl.stop - sl.start
        bo = slice(sl.start - 1, sl.stop - 1)
        for a_name, b_name in OCEAN_PAIRS:
            # Build band-average (draws, 12) arrays.
            if band_name == OVERALL_BAND[0]:
                boot_r_sum = sum(acc[(dn, b_name, "r")] for dn, _ in DISJOINT_BANDS)
                boot_rmse_sum = sum(acc[(dn, b_name, "rmse")] for dn, _ in DISJOINT_BANDS)
                boot_r_12 = boot_r_sum / float(n_leads)
                boot_rmse_12 = boot_rmse_sum / float(n_leads)
                del boot_r_sum, boot_rmse_sum
            else:
                boot_r_12 = acc[(band_name, b_name, "r")] / float(n_leads)
                boot_rmse_12 = acc[(band_name, b_name, "rmse")] / float(n_leads)

            if bool(np.isinf(boot_r_12).any()):
                raise ValueError(
                    f"Infinite bootstrap delta_r for band={band_name}, {a_name} vs {b_name}"
                )
            if not bool(np.isfinite(boot_rmse_12).all()):
                raise ValueError(
                    f"Non-finite bootstrap delta_rmse for band={band_name}, {a_name} vs {b_name}"
                )

            diff_r_slice = point[a_name]["r"][bo, :] - point[b_name]["r"][bo, :]
            diff_rmse_slice = point[a_name]["rmse"][bo, :] - point[b_name]["rmse"][bo, :]
            point_r_12 = np.mean(diff_r_slice, axis=0)
            point_rmse_12 = np.mean(diff_rmse_slice, axis=0)
            if bool(np.isinf(point_r_12).any()):
                raise ValueError(
                    f"Infinite point delta_r for band={band_name}, {a_name} vs {b_name}"
                )
            if not bool(np.isfinite(point_rmse_12).all()):
                raise ValueError(
                    f"Non-finite point delta_rmse for band={band_name}, {a_name} vs {b_name}"
                )

            # Simultaneous 95% bands across the 12 individual seasons.
            rmse_hw, rmse_sim_lo, rmse_sim_hi = _simultaneous_bounds(point_rmse_12, boot_rmse_12)
            pt_r_nan = np.isnan(point_r_12)
            draw_r_nan_counts = np.isnan(boot_r_12).sum(axis=0)
            any_r_nan_12 = bool(np.any(pt_r_nan)) or bool(np.any(draw_r_nan_counts > 0))
            if any_r_nan_12:
                r_hw = nan_f
                r_sim_lo = np.full(N_MONTHS, nan_f, dtype=np.float64)
                r_sim_hi = np.full(N_MONTHS, nan_f, dtype=np.float64)
                pt_seasons = [SEASONS_3[k] for k in range(N_MONTHS) if bool(pt_r_nan[k])]
                draw_seasons = [
                    f"{SEASONS_3[k]}({int(draw_r_nan_counts[k])}/{d})"
                    for k in range(N_MONTHS)
                    if int(draw_r_nan_counts[k]) > 0
                ]
                parts: List[str] = []
                if pt_seasons:
                    parts.append("point NaN seasons=" + ",".join(pt_seasons))
                if draw_seasons:
                    parts.append("bootstrap NaN draws=" + ",".join(draw_seasons))
                _emit_or_collect(
                    f"season_pairs.csv: undefined r for band={band_name}, "
                    f"pair={a_name}-vs-{b_name} ({'; '.join(parts)}); "
                    "affected pointwise CIs and all 12 simultaneous r bounds left blank",
                    diagnostics,
                )
            else:
                r_hw, r_sim_lo, r_sim_hi = _simultaneous_bounds(point_r_12, boot_r_12)

            # 12 individual seasons.
            for k, season in enumerate(SEASONS_3):
                pt_r = float(point_r_12[k])
                if math.isnan(pt_r):
                    dr_out, r_lo, r_hi = nan_f, nan_f, nan_f
                elif int(draw_r_nan_counts[k]) > 0:
                    dr_out, r_lo, r_hi = pt_r, nan_f, nan_f
                else:
                    lo, hi = np.percentile(boot_r_12[:, k], [2.5, 97.5])
                    dr_out, r_lo, r_hi = pt_r, float(lo), float(hi)

                dm_out = float(point_rmse_12[k])
                ml, mh = np.percentile(boot_rmse_12[:, k], [2.5, 97.5])
                rows.append([
                    band_name, season, a_name, b_name, n_leads, N_YEARS, b, d,
                    dr_out, r_lo, r_hi, r_hw, float(r_sim_lo[k]), float(r_sim_hi[k]),
                    dm_out, float(ml), float(mh),
                    rmse_hw, float(rmse_sim_lo[k]), float(rmse_sim_hi[k]),
                ])

            # ALL row: equal-weight average across all (n_leads * 12) cells;
            # simultaneous columns are left blank (NaN).
            pt_r_all = float(np.mean(diff_r_slice))
            boot_r_all = np.mean(boot_r_12, axis=1)
            all_r_nan_draws = int(np.isnan(boot_r_all).sum())
            if math.isnan(pt_r_all):
                dr_all, r_lo_all, r_hi_all = nan_f, nan_f, nan_f
                _emit_or_collect(
                    f"season_pairs.csv: undefined r for band={band_name}, "
                    f"season=ALL, pair={a_name}-vs-{b_name} "
                    f"(point NaN; bootstrap NaN draws={all_r_nan_draws}/{d}); "
                    "ALL delta_r and pointwise r CI left blank",
                    diagnostics,
                )
            elif all_r_nan_draws > 0:
                dr_all, r_lo_all, r_hi_all = pt_r_all, nan_f, nan_f
                _emit_or_collect(
                    f"season_pairs.csv: undefined bootstrap r for band={band_name}, "
                    f"season=ALL, pair={a_name}-vs-{b_name} "
                    f"(bootstrap NaN draws={all_r_nan_draws}/{d}); "
                    "finite ALL delta_r kept and pointwise r CI left blank",
                    diagnostics,
                )
            else:
                lo, hi = np.percentile(boot_r_all, [2.5, 97.5])
                dr_all, r_lo_all, r_hi_all = pt_r_all, float(lo), float(hi)

            dm_all = float(np.mean(diff_rmse_slice))
            boot_rmse_all = np.mean(boot_rmse_12, axis=1)
            if not math.isfinite(dm_all) or not bool(np.isfinite(boot_rmse_all).all()):
                raise ValueError(
                    f"Non-finite ALL delta_rmse for band={band_name}, {a_name} vs {b_name}"
                )
            ml_all, mh_all = np.percentile(boot_rmse_all, [2.5, 97.5])
            rows.append([
                band_name, "ALL", a_name, b_name, n_leads * N_MONTHS, N_YEARS, b, d,
                dr_all, r_lo_all, r_hi_all, nan_f, nan_f, nan_f,
                dm_all, float(ml_all), float(mh_all), nan_f, nan_f, nan_f,
            ])
            del boot_r_12, boot_rmse_12, boot_r_all, boot_rmse_all
    band_order = {name: i for i, (name, _) in enumerate(ALL_BANDS)}
    season_order = {name: i for i, name in enumerate(SEASON_LABELS)}
    pair_order = {pair: i for i, pair in enumerate(OCEAN_PAIRS)}
    rows.sort(
        key=lambda r: (band_order[r[0]], season_order[r[1]], pair_order[(r[2], r[3])])
    )
    return rows


# ---------------------------------------------------------------------------
# Output 3: season_atmosphere.csv (descriptive only, no bootstrap)
# ---------------------------------------------------------------------------
def compute_season_atmosphere(atm: Mapping[str, Any]) -> List[List[Any]]:
    """Compute descriptive atmosphere RMSE summaries over valid evaluation years."""
    np = _np()
    avail_full = atm["avail"]
    if avail_full.dtype != np.bool_:
        raise ValueError(f"atmosphere['avail'] must have bool dtype, got {avail_full.dtype}")
    exp_names = tuple(str(x) for x in atm["experiments"])
    if "B0_raw" not in exp_names or "B0_cal" not in exp_names:
        raise ValueError(
            f"atmosphere['experiments'] must contain 'B0_raw' and 'B0_cal', got {exp_names!r}"
        )
    raw_idx = exp_names.index("B0_raw")
    cal_idx = exp_names.index("B0_cal")

    truth_22 = atm["truth"][1:]  # [22, 12, 18]
    pred_22 = atm["pred"][1:]    # [22, 12, 9, 18]
    avail_22 = avail_full[1:]    # [22, 12, 18] bool

    n_valid = avail_22.sum(axis=-1)  # [22, 12]
    if bool(np.any(n_valid < 1)):
        raise ValueError("Zero valid years found in leads 2..23 of atmosphere array")

    mask = avail_22[:, :, None, :]
    with np.errstate(invalid="ignore", over="ignore"):
        err = np.where(mask, pred_22 - truth_22[:, :, None, :], 0.0)
    cell_rmse = np.sqrt((err * err).sum(axis=-1) / n_valid[:, :, None])  # [22, 12, 9]
    if not bool(np.isfinite(cell_rmse).all()):
        raise ValueError("Non-finite cell RMSE in atmosphere array")

    rows: List[List[Any]] = []
    for band_name, sl in ALL_BANDS:
        bo = slice(sl.start - 1, sl.stop - 1)
        for season in SEASON_LABELS:
            if season == "ALL":
                rmse_slice = cell_rmse[bo, :, :]
                avail_slice = avail_22[bo, :, :]
                cells = int(rmse_slice.shape[0] * N_MONTHS)
                rmse_vec = np.mean(rmse_slice, axis=(0, 1))
            else:
                k = SEASONS_3.index(season)
                rmse_slice = cell_rmse[bo, k, :]
                avail_slice = avail_22[bo, k, :]
                cells = int(rmse_slice.shape[0])
                rmse_vec = np.mean(rmse_slice, axis=0)
            valid_cell_years = int(avail_slice.sum())
            total_cell_years = int(avail_slice.size)
            n_years_mean = valid_cell_years / float(cells)
            rmse_raw = float(rmse_vec[raw_idx])
            rmse_cal = float(rmse_vec[cal_idx])
            for e, exp_name in enumerate(exp_names):
                rmse_e = float(rmse_vec[e])
                delta_raw = 0.0 if e == raw_idx else rmse_e - rmse_raw
                delta_cal = 0.0 if e == cal_idx else rmse_e - rmse_cal
                for val_name, val in (
                    ("n_years_mean", n_years_mean),
                    ("rmse", rmse_e),
                    ("delta_raw", delta_raw),
                    ("delta_cal", delta_cal),
                ):
                    if not math.isfinite(val):
                        raise ValueError(
                            f"Non-finite {val_name} for band={band_name}, "
                            f"season={season}, experiment={exp_name}"
                        )
                rows.append([
                    band_name, season, exp_name, cells,
                    valid_cell_years, total_cell_years,
                    n_years_mean, rmse_e, delta_raw, delta_cal,
                ])
    return rows


# ---------------------------------------------------------------------------
# Pipeline and CLI
# ---------------------------------------------------------------------------
def run(
    grid_path: Path,
    atmosphere_path: Path,
    out_dir: Path,
    draws: Optional[int] = None,
    seed: Optional[int] = None,
    block_years: Optional[int] = None,
    chunk: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate inputs, compute all three tables, and write them to out_dir.

    Existing files and non-empty directories are rejected both before reading
    and immediately before writing. Each CSV file is written atomically via a
    sibling ``.tmp`` file, ``fsync``, and ``os.replace`` (per-file atomicity
    so existing empty directories are supported cleanly). Anomaly diagnostics
    are emitted to stderr only after all writes succeed.
    """
    grid_path = Path(grid_path)
    atmosphere_path = Path(atmosphere_path)
    out_dir = Path(out_dir)
    _check_output_dir(out_dir)

    grid = load_grid_npz(grid_path)
    atm = load_atmosphere_npz(atmosphere_path, grid)

    diagnostics: List[str] = []
    seasons_rows = compute_seasons(grid, diagnostics=diagnostics)
    pairs_rows = compute_season_pairs(
        grid,
        draws=draws,
        seed=seed,
        block_years=block_years,
        chunk=chunk,
        diagnostics=diagnostics,
    )
    atm_rows = compute_season_atmosphere(atm)

    seasons_text = _serialize_csv(SEASONS_HEADER, seasons_rows, nan_cols=("r",))
    pairs_text = _serialize_csv(
        SEASON_PAIRS_HEADER,
        pairs_rows,
        nan_cols=(
            "delta_r", "r_low", "r_high",
            "r_sim_half_width", "r_sim_low", "r_sim_high",
            "rmse_sim_half_width", "rmse_sim_low", "rmse_sim_high",
        ),
    )
    atm_text = _serialize_csv(SEASON_ATM_HEADER, atm_rows)

    # Re-check output directory immediately before writing; emit warnings only after success.
    _check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_dir / "seasons.csv", seasons_text)
    _atomic_write_text(out_dir / "season_pairs.csv", pairs_text)
    _atomic_write_text(out_dir / "season_atmosphere.csv", atm_text)
    for msg in diagnostics:
        print("WARNING: " + msg, file=sys.stderr)
    return {
        "n_seasons_rows": len(seasons_rows),
        "n_season_pairs_rows": len(pairs_rows),
        "n_season_atmosphere_rows": len(atm_rows),
        "warnings": diagnostics,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute lead-band and target-season summary tables "
            "(seasons.csv, season_pairs.csv, season_atmosphere.csv)."
        )
    )
    parser.add_argument(
        "--grid", type=Path, required=True, help="Path to grid.npz from score_grid.py."
    )
    parser.add_argument(
        "--atmosphere",
        type=Path,
        required=True,
        help="Path to yearly_arrays.npz from grid_aux.py.",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New or empty output directory."
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run(args.grid, args.atmosphere, args.out)
    print(
        "SEASON_BANDS_OK seasons=%d season_pairs=%d season_atmosphere=%d"
        % (
            res["n_seasons_rows"],
            res["n_season_pairs_rows"],
            res["n_season_atmosphere_rows"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
