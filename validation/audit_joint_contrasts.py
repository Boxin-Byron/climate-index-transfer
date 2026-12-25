"""Independent verification of paired joint-model Nino3.4 contrasts.

Reconstructs [27, 12, 18] forecasts and [12, 18] truth from the 162 multimodal
and 36 L07 reference predictions.csv files, verifies all 1170 rows of paired.csv
via a frequency-matrix circular block bootstrap, and writes familywise.csv
(56 rows) and periods.csv (120 rows). Python 3.9+, numpy + stdlib only.

CLI:
    python -B validation/audit_joint_contrasts.py --runs-root runs/mm-v1 \\
        --reference runs/lead-v1 --scores runs/mm-scores-v1 \\
        --out runs/mm-diagnostics-v1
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIRST_YEAR, N_YEARS = 2000, 18
YEARS = tuple(range(2000, 2018))
REF_YEARS = tuple(range(1984, 2018))
OCEAN_SEEDS, ADAPTER_SEEDS = (42, 43, 44), (101, 102, 103)
PRIMARY_STEP = 60
SKIP_STEPS = frozenset((20, 120))
SEASONS = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
VARIANTS = (
    "ocean", "joint", "no_slp", "no_olr", "no_soi", "slp_only", "olr_only", "soi_only",
    "shift", "joint5", "shared5", "separate5", "swapped5", "uniform", "wind_month",
    "wind_daily", "wind_shuffled", "wind_shift", "salt_surface", "salt_depth", "salt_shift",
    "both", "both_mean", "both_surface", "both_shift",
)
_VARIANT_SET = frozenset(VARIANTS)
MODELS = ("raw", "monthly_ocean") + VARIANTS
MODEL_INDEX = {m: i for i, m in enumerate(MODELS)}
PAIRED_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("joint", "ocean"), ("joint", "raw"), ("joint", "monthly_ocean"), ("ocean", "raw"),
    ("joint", "no_slp"), ("joint", "no_olr"), ("joint", "no_soi"), ("joint", "shift"),
    ("joint", "uniform"), ("joint", "joint5"), ("joint5", "swapped5"), ("joint5", "shared5"),
    ("joint5", "separate5"), ("separate5", "shared5"), ("both", "joint"), ("both", "raw"),
    ("both", "ocean"), ("both", "monthly_ocean"), ("both", "wind_daily"), ("both", "salt_depth"),
    ("both", "both_mean"), ("both", "both_surface"), ("both", "both_shift"),
    ("wind_daily", "wind_month"), ("wind_daily", "wind_shuffled"), ("wind_daily", "wind_shift"),
    ("wind_daily", "joint"), ("salt_depth", "salt_surface"), ("salt_depth", "salt_shift"),
    ("salt_depth", "joint"),
)
PRIMARY_PAIRS: Tuple[Tuple[str, str], ...] = (("joint", "ocean"), ("both", "joint"))
BLOCKS, FAMILYWISE_BLOCK = (2, 3, 5), 3
PERIODS: Tuple[Tuple[int, int], ...] = ((2000, 2006), (2007, 2017))
BOOTSTRAP_SEED, DEFAULT_DRAWS = 20261225, 10000
TRUTH_TOL, RAW_TOL, STAT_TOL, TINY = 1e-6, 1e-6, 1e-7, 1e-12
PROTECTED_DIRS = ("data", "scripts", "models", "tests", ".git", "results")
PRED_HEADER = ["year", "month", "ocean_seed", "adapter_seed", "variant", "step", "truth", "pred"]
REF_HEADER = ["year", "truth", "pre", "post", "scratch"]
PAIRED_HEADER = [
    "a", "b", "season", "block_years", "delta_rmse", "rmse_low", "rmse_high",
    "delta_r", "r_low", "r_high", "loo_min", "loo_max", "excl_2015", "excl_2015_16",
]
PAIRED_NUM_COLS = tuple(PAIRED_HEADER[4:])
_OPT_COLS = frozenset(("delta_r", "r_low", "r_high"))
FAMILYWISE_HEADER = [
    "family", "a", "b", "season", "n_contrasts", "delta_rmse", "half_width", "sim_low", "sim_high",
]
PERIODS_HEADER = [
    "first_year", "last_year", "n_years", "a", "b", "season", "rmse_a", "rmse_b", "delta_rmse",
]
_INT_RE = re.compile(r"^-?\d+$")
_SELECTED_PER_TASK = 12 * (1 + len(VARIANTS))  # 312
_REF_YEAR_SET = frozenset(REF_YEARS)
_RECOMPUTE_CHUNK = 2048


def _parse_int(text: str, label: str) -> int:
    if not _INT_RE.fullmatch(text):
        raise ValueError(f"invalid integer for {label}")
    return int(text)


def _parse_float(text: str, label: str) -> float:
    if text != text.strip() or "_" in text:
        raise ValueError(f"invalid float for {label}")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"invalid float for {label}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite float for {label}")
    return val


def _parse_opt_float(text: str, label: str) -> float:
    return math.nan if text == "" else _parse_float(text, label)


def _read_csv_checked(path: Path, header: Sequence[str], label: str) -> List[List[str]]:
    try:
        st = path.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"missing {label}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
        raise ValueError(f"invalid file {label}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != list(header):
        raise ValueError(f"{label}: invalid header")
    body = rows[1:]
    n_cols = len(header)
    if any(len(r) != n_cols for r in body):
        raise ValueError(f"{label}: wrong column count")
    return body


def load_forecasts(runs_root: Path, reference: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load [27, 12, 18] ensemble forecasts and [12, 18] truth from raw CSV files."""
    runs_root, reference = Path(runs_root), Path(reference)
    if not runs_root.is_dir():
        raise FileNotFoundError("missing runs_root directory")
    if not reference.is_dir():
        raise FileNotFoundError("missing reference directory")

    n_o, n_a = len(OCEAN_SEEDS), len(ADAPTER_SEEDS)
    n_members, n_sel_m = float(n_o * n_a), 1 + len(VARIANTS)
    truth_min = np.full((12, N_YEARS), np.inf, dtype=np.float64)
    truth_max = np.full((12, N_YEARS), -np.inf, dtype=np.float64)
    truth_sum = np.zeros((12, N_YEARS), dtype=np.float64)
    raw_members = np.full((12, N_YEARS, n_o, n_a), np.nan, dtype=np.float64)
    forecasts = np.zeros((len(MODELS), 12, N_YEARS), dtype=np.float64)

    for y_idx, year in enumerate(YEARS):
        for s_idx, oseed in enumerate(OCEAN_SEEDS):
            for a_idx, aseed in enumerate(ADAPTER_SEEDS):
                tname = f"Y{year}-S{oseed}-A{aseed}"
                label = f"{tname}/predictions.csv"
                body = _read_csv_checked(runs_root / tname / "predictions.csv", PRED_HEADER, label)
                seen: Set[Tuple[int, str, int]] = set()
                t_task = np.zeros(12, dtype=np.float64)
                for row in body:
                    r_year = _parse_int(row[0], f"{label} year")
                    r_month = _parse_int(row[1], f"{label} month")
                    r_oseed = _parse_int(row[2], f"{label} ocean_seed")
                    r_aseed = _parse_int(row[3], f"{label} adapter_seed")
                    r_var, r_step = row[4], _parse_int(row[5], f"{label} step")
                    if (
                        (r_year, r_oseed, r_aseed) != (year, oseed, aseed)
                        or not 1 <= r_month <= 12
                    ):
                        raise ValueError(f"{label}: row metadata mismatch")
                    if r_var == "raw":
                        if r_step != 0:
                            raise ValueError(f"{label}: raw requires step 0")
                    elif r_var in _VARIANT_SET:
                        if r_step in SKIP_STEPS:
                            continue
                        if r_step != PRIMARY_STEP:
                            raise ValueError(f"{label}: invalid variant step")
                    else:
                        raise ValueError(f"{label}: unknown variant")
                    r_truth = _parse_float(row[6], f"{label} truth")
                    r_pred = _parse_float(row[7], f"{label} pred")
                    key = (r_month, r_var, r_step)
                    if key in seen:
                        raise ValueError(f"{label}: duplicate key")
                    seen.add(key)
                    m_idx = r_month - 1
                    truth_min[m_idx, y_idx] = min(truth_min[m_idx, y_idx], r_truth)
                    truth_max[m_idx, y_idx] = max(truth_max[m_idx, y_idx], r_truth)
                    t_task[m_idx] += r_truth
                    if r_var == "raw":
                        raw_members[m_idx, y_idx, s_idx, a_idx] = r_pred
                    else:
                        forecasts[MODEL_INDEX[r_var], m_idx, y_idx] += r_pred
                if len(seen) != _SELECTED_PER_TASK:
                    raise ValueError(f"{label}: incomplete key set")
                truth_sum[:, y_idx] += t_task / float(n_sel_m)

    mm_dev = float((truth_max - truth_min).max())
    if not (mm_dev <= TRUTH_TOL):
        raise ValueError(f"multimodal truth mismatch: {mm_dev:.3e} > {TRUTH_TOL:.3e}")
    raw_dev = float((raw_members.max(axis=3) - raw_members.min(axis=3)).max())
    if not (raw_dev <= RAW_TOL):
        raise ValueError(f"raw step 0 adapter divergence: {raw_dev:.3e} > {RAW_TOL:.3e}")
    forecasts[0] = raw_members.mean(axis=3).mean(axis=2)  # 3 ocean-seed members
    forecasts[2:] /= n_members

    for month in range(1, 13):
        m_idx = month - 1
        for oseed in OCEAN_SEEDS:
            rname = f"L07-M{month:02d}-S{oseed:02d}"
            label = f"{rname}/predictions.csv"
            body = _read_csv_checked(reference / rname / "predictions.csv", REF_HEADER, label)
            by_truth: Dict[int, float] = {}
            by_post: Dict[int, float] = {}
            for row in body:
                r_year = _parse_int(row[0], f"{label} year")
                if r_year in by_truth:
                    raise ValueError(f"{label}: duplicate year")
                by_truth[r_year] = _parse_float(row[1], f"{label} truth")
                _parse_float(row[2], f"{label} pre")
                by_post[r_year] = _parse_float(row[3], f"{label} post")
                _parse_float(row[4], f"{label} scratch")
            if frozenset(by_truth.keys()) != _REF_YEAR_SET:
                raise ValueError(f"{label}: invalid year set")
            for y_idx, year in enumerate(YEARS):
                t_val = by_truth[year]
                truth_min[m_idx, y_idx] = min(truth_min[m_idx, y_idx], t_val)
                truth_max[m_idx, y_idx] = max(truth_max[m_idx, y_idx], t_val)
                forecasts[1, m_idx, y_idx] += by_post[year]
    forecasts[1] /= float(n_o)

    all_dev = float((truth_max - truth_min).max())
    if not (all_dev <= TRUTH_TOL):
        raise ValueError(f"reference truth mismatch: {all_dev:.3e} > {TRUTH_TOL:.3e}")
    truth = truth_sum / n_members
    if not (np.isfinite(forecasts).all() and np.isfinite(truth).all()):
        raise ValueError("non-finite values in reconstructed forecasts or truth")
    return forecasts, truth


def block_weights(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    """Build [draws, n] frequency-matrix weights for a circular block bootstrap."""
    if not (1 <= block <= n) or draws < 1 or not (0 <= seed < 2 ** 32):
        raise ValueError("invalid bootstrap configuration")
    rng = np.random.RandomState([seed, block])
    n_blocks = (n + block - 1) // block
    starts = rng.randint(0, n, size=(draws, n_blocks))
    freq = np.zeros((draws, n), dtype=np.int64)
    rows = np.arange(draws)
    for b in range(n_blocks):
        col = starts[:, b]
        for offset in range(min(block, n - b * block)):
            np.add.at(freq, (rows, (col + offset) % n), 1)
    if not np.all(freq.sum(axis=1) == n):
        raise ValueError("bootstrap frequency row sums mismatch")
    return freq.astype(np.float64) / float(n)


def weighted_rmse_r(
    pred: np.ndarray, truth: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute weighted (r, rmse) of shape [K, 12] from [12, 18] inputs and [K, 18] weights."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    rmse = np.sqrt(np.maximum(w @ ((p - t) ** 2).T, 0.0))

    p_c, t_c = p - p.mean(axis=1, keepdims=True), t - t.mean(axis=1, keepdims=True)
    m1_p, m2_p = w @ p_c.T, w @ (p_c * p_c).T
    m1_t, m2_t = w @ t_c.T, w @ (t_c * t_c).T
    var_p, var_t = m2_p - m1_p * m1_p, m2_t - m1_t * m1_t
    cov = (w @ (p_c * t_c).T) - m1_p * m1_t

    tiny2 = TINY * TINY
    suspect = ((m2_p > tiny2) & (var_p <= np.maximum(tiny2, 1e-12 * m2_p))) | (
        (m2_t > tiny2) & (var_t <= np.maximum(tiny2, 1e-12 * m2_t))
    )
    if np.any(suspect):
        d_idx, k_idx = np.nonzero(suspect)
        for start in range(0, len(d_idx), _RECOMPUTE_CHUNK):
            ds, ks = d_idx[start:start + _RECOMPUTE_CHUNK], k_idx[start:start + _RECOMPUTE_CHUNK]
            ws, ps, ts = w[ds], p[ks], t[ks]
            dp = ps - (ws * ps).sum(axis=1, keepdims=True)
            dt = ts - (ws * ts).sum(axis=1, keepdims=True)
            var_p[ds, ks] = (ws * dp * dp).sum(axis=1)
            var_t[ds, ks] = (ws * dt * dt).sum(axis=1)
            cov[ds, ks] = (ws * dp * dt).sum(axis=1)

    sp, st = np.sqrt(np.maximum(var_p, 0.0)), np.sqrt(np.maximum(var_t, 0.0))
    if np.any(st <= TINY):
        raise ValueError("zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sp > TINY, cov / (sp * st), np.nan)
    return r, rmse


def read_paired_csv(path: Path) -> Dict[Tuple[str, str, str, int], Tuple[float, ...]]:
    """Read and validate the exact 1170-row paired.csv keyed by (a, b, season, block)."""
    body = _read_csv_checked(path, PAIRED_HEADER, "paired.csv")
    expected_keys = {
        (a, b, s, bl) for a, b in PAIRED_PAIRS for s in SEASONS + ("ALL",) for bl in BLOCKS
    }
    parsed: Dict[Tuple[str, str, str, int], Tuple[float, ...]] = {}
    for row in body:
        key = (row[0], row[1], row[2], _parse_int(row[3], "paired.csv block_years"))
        if key not in expected_keys:
            raise ValueError("paired.csv: unexpected key")
        if key in parsed:
            raise ValueError("paired.csv: duplicate key")
        parsed[key] = tuple(
            _parse_opt_float(v, f"paired.csv {c}")
            if c in _OPT_COLS
            else _parse_float(v, f"paired.csv {c}")
            for c, v in zip(PAIRED_NUM_COLS, row[4:])
        )
    if len(parsed) != len(expected_keys):
        raise ValueError(f"paired.csv: missing {len(expected_keys) - len(parsed)} required rows")
    return parsed


def build_familywise_rows(
    pt_rmse: Mapping[str, np.ndarray], boot_rmse: Mapping[str, np.ndarray]
) -> List[List[Any]]:
    """Build exact 56 simultaneous-band rows at fixed block=3."""
    families = (
        ("primary", [(a, b, "ALL") for a, b in PRIMARY_PAIRS]),
        ("all_pairs", [(a, b, "ALL") for a, b in PAIRED_PAIRS]),
        ("seasonal", [(a, b, s) for a, b in PRIMARY_PAIRS for s in SEASONS]),
    )
    out: List[List[Any]] = []
    for fam_name, items in families:
        deltas: List[float] = []
        devs: List[np.ndarray] = []
        for a, b, season in items:
            if season == "ALL":
                delta = float(pt_rmse[a].mean() - pt_rmse[b].mean())
                draws_c = (boot_rmse[a] - boot_rmse[b]).mean(axis=1)
            else:
                k = SEASONS.index(season)
                delta = float(pt_rmse[a][k] - pt_rmse[b][k])
                draws_c = boot_rmse[a][:, k] - boot_rmse[b][:, k]
            if not math.isfinite(delta) or not np.isfinite(draws_c).all():
                raise ValueError(f"non-finite familywise statistic in {fam_name}")
            deltas.append(delta)
            devs.append(np.abs(draws_c - delta))
        half_width = float(np.percentile(np.column_stack(devs).max(axis=1), 95.0))
        if not math.isfinite(half_width):
            raise ValueError(f"non-finite half_width in {fam_name}")
        for (a, b, season), delta in zip(items, deltas):
            lo, hi = delta - half_width, delta + half_width
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"non-finite simultaneous band in {fam_name}")
            out.append([fam_name, a, b, season, len(items), delta, half_width, lo, hi])
    return out


def build_periods_rows(forecasts: np.ndarray, truth: np.ndarray) -> List[List[Any]]:
    """Build exact 120 descriptive period-split RMSE rows (ALL and DJF)."""
    needed = sorted({m for pair in PAIRED_PAIRS for m in pair})
    out: List[List[Any]] = []
    for first_year, last_year in PERIODS:
        start, end = first_year - FIRST_YEAR, last_year - FIRST_YEAR + 1
        p_rmse = {
            m: np.sqrt(
                ((forecasts[MODEL_INDEX[m], :, start:end] - truth[:, start:end]) ** 2).mean(1)
            )
            for m in needed
        }
        for a, b in PAIRED_PAIRS:
            for season, ra, rb in (
                ("ALL", float(p_rmse[a].mean()), float(p_rmse[b].mean())),
                ("DJF", float(p_rmse[a][11]), float(p_rmse[b][11])),
            ):
                delta = ra - rb
                if not all(math.isfinite(x) for x in (ra, rb, delta)):
                    raise ValueError(f"non-finite period RMSE for {a} vs {b} ({season})")
                out.append([first_year, last_year, end - start, a, b, season, ra, rb, delta])
    return out


def _csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([
            repr(float(v)) if isinstance(v, (float, np.floating)) else str(v) for v in row
        ])
    return buf.getvalue()


def _validate_out_dir(
    out: Path, runs_root: Path, reference: Path, scores: Path, repo_root: Path = REPO_ROOT
) -> Path:
    out_path = Path(out)
    if not out_path.name or out_path.name in (".", ".."):
        raise ValueError("output directory path must have a valid directory name")
    if out_path.is_symlink():
        raise FileExistsError("output directory already exists as symlink")
    resolved = out_path.resolve()
    partial = resolved.with_name(resolved.name + ".partial")
    if resolved.exists() or resolved.is_symlink():
        raise FileExistsError("output directory already exists; never overwritten")
    if partial.exists() or partial.is_symlink():
        raise FileExistsError("stale .partial directory present")
    repo_resolved = Path(repo_root).resolve()
    if resolved == repo_resolved:
        raise ValueError("output directory must not be the repository root")
    for name in PROTECTED_DIRS:
        target = repo_resolved / name
        if resolved == target or target in resolved.parents:
            raise ValueError(f"output directory must not be inside {name}")
    for label, inp in (("runs_root", runs_root), ("reference", reference), ("scores", scores)):
        inp_res = Path(inp).resolve()
        if resolved == inp_res or inp_res in resolved.parents or resolved in inp_res.parents:
            raise ValueError(f"output directory overlaps {label}")
    return resolved


def run_audit(
    runs_root: Path,
    reference: Path,
    scores: Path,
    out: Path,
    draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    tol: float = STAT_TOL,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Verify paired.csv against raw predictions and publish diagnostic summaries."""
    out_path = _validate_out_dir(
        Path(out), Path(runs_root), Path(reference), Path(scores), repo_root=repo_root
    )
    if draws < 1 or not (0 <= seed < 2 ** 32) or not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError("invalid audit parameters")

    forecasts, truth = load_forecasts(Path(runs_root), Path(reference))
    paired_data = read_paired_csv(Path(scores) / "paired.csv")
    needed = sorted({m for pair in PAIRED_PAIRS for m in pair})

    w_full = np.full((1, N_YEARS), 1.0 / float(N_YEARS), dtype=np.float64)
    w_loo = (1.0 - np.eye(N_YEARS, dtype=np.float64)) / float(N_YEARS - 1)
    w_1516 = np.full((1, N_YEARS), 1.0 / float(N_YEARS - 2), dtype=np.float64)
    w_1516[0, 15:17] = 0.0

    pt_r: Dict[str, np.ndarray] = {}
    pt_rmse: Dict[str, np.ndarray] = {}
    loo_rmse: Dict[str, np.ndarray] = {}
    rmse_1516: Dict[str, np.ndarray] = {}
    for m in needed:
        p = forecasts[MODEL_INDEX[m]]
        r_f, rm_f = weighted_rmse_r(p, truth, w_full)
        pt_r[m], pt_rmse[m] = r_f[0], rm_f[0]
        loo_rmse[m] = weighted_rmse_r(p, truth, w_loo)[1]
        rmse_1516[m] = weighted_rmse_r(p, truth, w_1516)[1][0]

    season_labels = SEASONS + ("ALL",)
    verified_rows, max_err = 0, 0.0
    fw_rows: Optional[List[List[Any]]] = None

    for block in BLOCKS:
        w_boot = block_weights(N_YEARS, block, draws, seed)
        boot_r: Dict[str, np.ndarray] = {}
        boot_rmse: Dict[str, np.ndarray] = {}
        for m in needed:
            boot_r[m], boot_rmse[m] = weighted_rmse_r(forecasts[MODEL_INDEX[m]], truth, w_boot)

        for a, b in PAIRED_PAIRS:
            loo_diff = loo_rmse[a] - loo_rmse[b]
            loo_all, d1516 = loo_diff.mean(axis=1), rmse_1516[a] - rmse_1516[b]
            for k, season in enumerate(season_labels):
                if k < 12:
                    d_rmse = float(pt_rmse[a][k] - pt_rmse[b][k])
                    d_r_pt = float(pt_r[a][k] - pt_r[b][k])
                    l_min, l_max = float(loo_diff[:, k].min()), float(loo_diff[:, k].max())
                    ex_15, ex_1516 = float(loo_diff[15, k]), float(d1516[k])
                    rm_draws = boot_rmse[a][:, k] - boot_rmse[b][:, k]
                    r_draws = boot_r[a][:, k] - boot_r[b][:, k]
                else:
                    d_rmse = float(pt_rmse[a].mean() - pt_rmse[b].mean())
                    d_r_pt = float(pt_r[a].mean() - pt_r[b].mean())
                    l_min, l_max = float(loo_all.min()), float(loo_all.max())
                    ex_15, ex_1516 = float(loo_all[15]), float(d1516.mean())
                    rm_draws = (boot_rmse[a] - boot_rmse[b]).mean(axis=1)
                    r_draws = (boot_r[a] - boot_r[b]).mean(axis=1)

                ml_v, mh_v = np.percentile(rm_draws, [2.5, 97.5])
                ml, mh = float(ml_v), float(mh_v)
                if not all(
                    math.isfinite(x) for x in (d_rmse, ml, mh, l_min, l_max, ex_15, ex_1516)
                ):
                    raise ValueError(f"non-finite RMSE stat for {a} vs {b} ({season}, B={block})")
                if math.isnan(d_r_pt) or np.isnan(r_draws).any():
                    dr = rl = rh = math.nan
                else:
                    rl_v, rh_v = np.percentile(r_draws, [2.5, 97.5])
                    dr, rl, rh = d_r_pt, float(rl_v), float(rh_v)
                    if not all(math.isfinite(x) for x in (dr, rl, rh)):
                        raise ValueError(f"non-finite r stat for {a} vs {b} ({season}, B={block})")

                expected = (d_rmse, ml, mh, dr, rl, rh, l_min, l_max, ex_15, ex_1516)
                for col, act_v, exp_v in zip(
                    PAIRED_NUM_COLS, paired_data[(a, b, season, block)], expected
                ):
                    if math.isnan(act_v) and math.isnan(exp_v):
                        continue
                    if math.isnan(act_v) != math.isnan(exp_v):
                        raise ValueError(
                            f"paired.csv {col} NaN mismatch for {a} vs {b} ({season}, B={block})"
                        )
                    err = abs(act_v - exp_v)
                    if not (err <= tol):
                        raise ValueError(
                            f"paired.csv {col} mismatch for {a} vs {b} ({season}, B={block}): "
                            f"err={err:.3e} > {tol:.3e}"
                        )
                    if err > max_err:
                        max_err = err
                verified_rows += 1

        if block == FAMILYWISE_BLOCK:
            fw_rows = build_familywise_rows(pt_rmse, boot_rmse)
        del w_boot, boot_r, boot_rmse

    if verified_rows != len(paired_data) or fw_rows is None:
        raise ValueError("incomplete paired verification")

    pd_rows = build_periods_rows(forecasts, truth)
    fw_text = _csv_text(FAMILYWISE_HEADER, fw_rows)
    pd_text = _csv_text(PERIODS_HEADER, pd_rows)

    partial = out_path.with_name(out_path.name + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir(mode=0o700, parents=False, exist_ok=False)
    try:
        with (partial / "familywise.csv").open("x", encoding="utf-8", newline="") as fh:
            fh.write(fw_text)
        with (partial / "periods.csv").open("x", encoding="utf-8", newline="") as fh:
            fh.write(pd_text)
        if out_path.exists() or out_path.is_symlink():
            raise FileExistsError("output directory appeared during audit")
        os.rename(str(partial), str(out_path))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise

    return {
        "rows": verified_rows,
        "max_err": max_err,
        "familywise_rows": len(fw_rows),
        "period_rows": len(pd_rows),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify paired joint-model contrasts.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    res = run_audit(
        args.runs_root, args.reference, args.scores, args.out, draws=DEFAULT_DRAWS
    )
    print(f"rows={res['rows']} max_err={res['max_err']:.3e} PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
