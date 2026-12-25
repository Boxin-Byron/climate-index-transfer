"""Lead-by-target-season interaction analysis for Nino3.4 (leads 2..23).

Computes 12-season skill profiles (r, RMSE, NRMSE) and 17-year halves
(1984-2000, 2001-2017), four season contrasts with pointwise and simultaneous
95% circular block bootstrap intervals (66-pair within-scope and 22x66 across
leads 2..23), and 12-season correlation profile similarity.
Outputs (written atomically to a new directory; never overwrites):
  season_profiles.csv, season_contrasts.csv, profile_similarity.csv
Python 3.9 compatible; stdlib-only top-level imports (lazy numpy import).
"""
import argparse, csv, io, math, os, re, shutil, sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
N_GRID_LEADS, N_LEADS, N_SEASONS, N_YEARS, N_HALF, FIRST_YEAR = 23, 22, 12, 34, 17, 1984
YEARS, LEADS = tuple(range(FIRST_YEAR, FIRST_YEAR + N_YEARS)), tuple(range(2, 24))
SEASONS_3 = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
BANDS = (("13-18", slice(11, 17)), ("19-23", slice(17, 22)), ("13-23", slice(11, 22)))
SCOPES: Tuple[Tuple[str, str, int, slice], ...] = (
    tuple(("lead", str(L), 1, slice(L - 2, L - 1)) for L in LEADS)
    + tuple(("band", name, sl.stop - sl.start, sl) for name, sl in BANDS)
)
METRICS, GRID_KEYS, XRO_KEYS, XRO_SEEDS = ("r", "rmse", "nrmse"), ("truth", "post", "ham"), ("truth", "post"), (42, 43, 44)
BASE_QUANTITIES: Tuple[Tuple[str, str, Optional[str]], ...] = (("post", "post", None), ("ham", "ham", None), ("post-ham", "post", "ham"))
HORIZON_QUANTITIES: Tuple[Tuple[str, str, Optional[str]], ...] = BASE_QUANTITIES + (("xro", "xro", None), ("xro-ham", "xro", "ham"), ("xro-post", "xro", "post"))
BASE_SIM_PAIRS, HORIZON_SIM_PAIRS = (("post", "ham"),), (("post", "ham"), ("xro", "ham"))
FIXED_CONTRASTS = (
    ("DJF_minus_AMJ", 11, 3, "exploratory_seen_in_L7_hindcast"),
    ("DJF_minus_JJA", 11, 5, "hindcast_contrast_nonindependent"),
    ("MAM_minus_JJA", 2, 5, "hindcast_contrast_nonindependent"),
)
RANGE_CONTRAST_NOTE = "exploratory_posthoc_max_minus_min"
SIM66_FAMILY = "same_metric_quantity_scope_66pairs"
SIM22X66_LEAD_FAMILY, SIM22X66_BAND_FAMILY = "same_metric_quantity_22leads_x_66pairs", "not_applicable_merged_band"
TRUTH_TOL, TINY, NAN = 1e-6, 1e-12, float("nan")
DEFAULT_DRAWS, DEFAULT_SEED, DEFAULT_BLOCK_YEARS, DEFAULT_CHUNK = 10000, 20261225, 3, 500
OUTPUT_FILES = ("season_profiles.csv", "season_contrasts.csv", "profile_similarity.csv")
PROFILES_HEADER = (
    "scope_type", "scope", "cells", "quantity", "metric", "season", "month", "n_years", "value", "ci_low", "ci_high",
    "first_half_1984_2000", "second_half_2001_2017", "n_years_half", "block_years", "draws", "seed", "resample_scheme",
)
PROFILES_NAN_COLS = PROFILES_HEADER[8:13]
CONTRASTS_HEADER = (
    "scope_type", "scope", "cells", "quantity", "metric", "contrast", "contrast_note", "season_a", "season_b",
    "n_years", "diff", "ci_low", "ci_high", "sim66_half_width", "sim66_low", "sim66_high", "sim66_family",
    "sim22x66_half_width", "sim22x66_low", "sim22x66_high", "sim22x66_family",
    "first_half_1984_2000_diff", "second_half_2001_2017_diff", "n_years_half", "block_years", "draws", "seed", "resample_scheme",
)
CONTRASTS_NAN_COLS = CONTRASTS_HEADER[10:16] + CONTRASTS_HEADER[17:20] + CONTRASTS_HEADER[21:23]
SIMILARITY_HEADER = (
    "scope_type", "scope", "cells", "a", "b", "n_seasons", "n_years", "sd_ddof",
    "profile_r", "profile_r_low", "profile_r_high", "profile_r_first_half_1984_2000", "profile_r_second_half_2001_2017",
    "a_season_sd", "a_season_sd_low", "a_season_sd_high", "b_season_sd", "b_season_sd_low", "b_season_sd_high",
    "diff_season_sd", "diff_season_sd_low", "diff_season_sd_high", "block_years", "draws", "seed", "resample_scheme",
)
SIMILARITY_NAN_COLS = SIMILARITY_HEADER[8:22]
_PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|[\\/]")

def _np() -> Any:
    import numpy as np
    return np
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _validate_params(draws: int, seed: int, block_years: int, chunk: int) -> None:
    if not all(_is_int(x) for x in (draws, seed, block_years, chunk)):
        raise ValueError("draws, seed, block_years, and chunk must be strict integers")
    if draws < 1 or not (0 <= seed < 2 ** 32) or not (1 <= block_years <= N_YEARS) or chunk < 1:
        raise ValueError("Invalid bootstrap parameters")

def _fmt_val(v: Any, allow_nan: bool, ctx: str) -> str:
    if isinstance(v, bool): raise ValueError(f"Unexpected bool in CSV ({ctx})")
    if isinstance(v, (str, int)): return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            if allow_nan: return ""
            raise ValueError(f"Unexpected NaN in CSV ({ctx})")
        if not math.isfinite(v): raise ValueError(f"Non-finite float in CSV ({ctx})")
        return repr(0.0 if v == 0.0 else v)
    raise ValueError(f"Unsupported CSV type {type(v).__name__} ({ctx})")

def _serialize_csv(header: Sequence[str], rows: Sequence[Sequence[Any]], nan_cols: Sequence[str] = ()) -> str:
    allowed, buf = set(nan_cols), io.StringIO()
    w = csv.writer(buf, lineterminator="\n"); w.writerow(list(header))
    for i, row in enumerate(rows):
        if len(row) != len(header): raise ValueError(f"CSV row {i} length {len(row)} != {len(header)}")
        w.writerow([_fmt_val(v, col in allowed, f"row={i},col={col}") for col, v in zip(header, row)])
    text = buf.getvalue()
    if _PATHLIKE.search(text): raise ValueError("Path-like string detected in CSV output")
    return text

def _ensure_safe_out(out: Path, repo_root: Path) -> Tuple[Path, Path]:
    out_p, res_dir = Path(out), (Path(repo_root) / "results").resolve()
    out_res = out_p.resolve()
    if out_res == res_dir or res_dir in out_res.parents: raise ValueError("Refusing to write output under results/")
    partial = out_p.with_name(out_p.name + ".partial")
    if out_p.exists() or out_p.is_symlink() or partial.exists() or partial.is_symlink():
        raise FileExistsError("Output or stale .partial path already exists")
    return out_p, partial

def _check_truth_variance(truth_22: Any) -> None:
    np = _np()
    t = np.asarray(truth_22, dtype=np.float64)
    if t.shape != (N_LEADS, N_SEASONS, N_YEARS): raise ValueError(f"truth shape must be {(N_LEADS, N_SEASONS, N_YEARS)}, got {t.shape}")
    if not bool(np.isfinite(t).all()): raise ValueError("truth contains non-finite values")
    for label, seg in (("full", t), ("first_half", t[:, :, :N_HALF]), ("second_half", t[:, :, N_HALF:])):
        if not bool(np.all(seg.std(axis=-1) > TINY)): raise ValueError(f"zero-variance truth in leads 2..23 ({label})")

def load_grid(path: Path) -> Dict[str, Any]:
    """Read grid.npz (allow_pickle=False), validate required keys, and exclude lead 1."""
    np, out = _np(), {}
    with np.load(str(Path(path)), allow_pickle=False) as z:
        missing = [k for k in GRID_KEYS if k not in z.files]
        if missing: raise ValueError(f"grid.npz missing required keys: {', '.join(missing)}")
        for k in GRID_KEYS:
            arr = z[k]
            if arr.dtype != np.float64 or arr.shape != (N_GRID_LEADS, N_SEASONS, N_YEARS) or not bool(np.isfinite(arr).all()):
                raise ValueError(f"grid[{k!r}] must be finite float64 (23, 12, 34), got {arr.dtype} {arr.shape}")
            out[k] = arr[1:].copy()
        if "years" in z.files:
            yrs = z["years"]
            if yrs.dtype == np.bool_ or not np.issubdtype(yrs.dtype, np.integer) or yrs.shape != (N_YEARS,):
                raise ValueError(f"grid['years'] must be integer shape (34,), got {yrs.dtype} {yrs.shape}")
            if not bool(np.array_equal(yrs.astype(np.int64), np.asarray(YEARS, dtype=np.int64))):
                raise ValueError(f"grid['years'] must equal {FIRST_YEAR}..{YEARS[-1]}")
    _check_truth_variance(out["truth"])
    return out

def load_horizon_xro(horizon_dir: Path, grid_truth: Any) -> Any:
    """Load xro S42/S43/S44 godas.npz, verify truth alignment, and average post in float64."""
    np, base, truths, posts = _np(), Path(horizon_dir) / "xro", [], []
    for s in XRO_SEEDS:
        p = base / f"S{s}" / "godas.npz"
        if not p.is_file(): raise FileNotFoundError(f"Missing horizon file: xro/S{s}/godas.npz")
        with np.load(str(p), allow_pickle=False) as z:
            if not set(XRO_KEYS).issubset(z.files): raise ValueError(f"xro S{s} godas.npz missing required keys")
            loaded = {}
            for k in XRO_KEYS:
                arr = z[k]
                if not np.issubdtype(arr.dtype, np.floating) or arr.shape != (N_LEADS, N_SEASONS, N_YEARS):
                    raise ValueError(f"xro S{s} [{k!r}] bad dtype {arr.dtype} or shape {arr.shape}")
                f64 = np.asarray(arr, dtype=np.float64)
                if not bool(np.isfinite(f64).all()): raise ValueError(f"xro S{s} [{k!r}] contains non-finite values")
                loaded[k] = f64.copy()
        for ref_lbl, ref_t in [("grid", grid_truth)] + [(f"S{XRO_SEEDS[i]}", t) for i, t in enumerate(truths)]:
            if not (float(np.abs(loaded["truth"] - ref_t).max()) <= TRUTH_TOL):
                raise ValueError(f"xro S{s} truth differs from {ref_lbl} beyond {TRUTH_TOL:.1g}")
        truths.append(loaded["truth"]); posts.append(loaded["post"])
    return (posts[0] + posts[1] + posts[2]) / 3.0

def cell_metrics(pred: Any, truth: Any) -> Dict[str, Any]:
    """Per-cell r, rmse, and nrmse along the last axis (float64, ddof=0)."""
    np = _np()
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    pd, td = p - p.mean(axis=-1, keepdims=True), t - t.mean(axis=-1, keepdims=True)
    sd_p, sd_obs = np.sqrt((pd * pd).mean(axis=-1)), np.sqrt((td * td).mean(axis=-1))
    if not bool(np.all(sd_obs > TINY)): raise ValueError("zero-variance truth")
    rmse = np.sqrt(((p - t) ** 2).mean(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sd_p > TINY, (pd * td).mean(axis=-1) / (sd_p * sd_obs), np.nan)
    return {"r": r, "rmse": rmse, "nrmse": rmse / sd_obs}

def block_indices(n: int, block: int, draws: int, seed: int) -> Any:
    """Synchronized circular block bootstrap year indices [draws, n] in [0, n)."""
    np = _np()
    if not all(_is_int(x) for x in (n, block, draws, seed)) or not (1 <= block <= n and draws >= 1 and 0 <= seed < 2 ** 32):
        raise ValueError("invalid bootstrap configuration")
    rng, n_blk = np.random.RandomState([seed, block]), -(-n // block)
    starts = rng.randint(0, n, size=(draws, n_blk))
    return ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(draws, n_blk * block)[:, :n].astype(np.intp)

def boot_metric_cells(models: Mapping[str, Any], truth: Any, idx: Any, metric: str, chunk: int = DEFAULT_CHUNK) -> Dict[str, Any]:
    """Chunked moment-matrix bootstrap for one metric, returning {m: (draws, 22, 12)}."""
    np = _np()
    t2 = np.asarray(truth, dtype=np.float64).reshape(-1, N_YEARS)
    draws, n_cells = int(idx.shape[0]), int(t2.shape[0])
    tc = t2 - t2.mean(axis=1, keepdims=True)
    tc2, pre, t_thr = tc * tc, {}, TINY * TINY
    for name, arr in models.items():
        p2 = np.asarray(arr, dtype=np.float64).reshape(n_cells, N_YEARS)
        if metric == "r": pc = p2 - p2.mean(axis=1, keepdims=True); pre[name] = (pc, pc * pc, pc * tc)
        else: pre[name] = ((p2 - t2) ** 2,)
    out = {name: np.empty((draws, N_LEADS, N_SEASONS), dtype=np.float64) for name in models}
    for a in range(0, draws, chunk):
        b = min(a + chunk, draws); sel, c = idx[a:b], b - a
        w = np.bincount((sel + (np.arange(c, dtype=np.intp) * N_YEARS)[:, None]).ravel(), minlength=c * N_YEARS).reshape(c, N_YEARS) * (1.0 / N_YEARS)
        m_t, m_tt = w @ tc.T, w @ tc2.T
        var_t = m_tt - m_t * m_t
        if not bool(np.all(var_t > np.maximum(t_thr, 1e-14 * m_tt))): raise ValueError("zero-variance truth in bootstrap resample")
        sd_t = np.sqrt(var_t) if metric == "nrmse" else None
        for name, tup in pre.items():
            if metric == "r":
                m_p, m_pp = w @ tup[0].T, w @ tup[1].T
                var_p, cov_pt = m_pp - m_p * m_p, (w @ tup[2].T) - m_p * m_t
                with np.errstate(invalid="ignore", divide="ignore"):
                    vals = np.where(var_p > np.maximum(t_thr, 1e-14 * m_pp), cov_pt / np.sqrt(np.maximum(0.0, var_p) * var_t), np.nan)
            else:
                vals = np.sqrt(np.maximum(0.0, w @ tup[0].T))
                if sd_t is not None: vals = vals / sd_t
            out[name][a:b] = vals.reshape(c, N_LEADS, N_SEASONS)
    return out

def _ci_95(point: float, draws: Any) -> Tuple[float, float, float]:
    np = _np()
    if math.isnan(point): return NAN, NAN, NAN
    if bool(np.isnan(draws).any()): return float(point), NAN, NAN
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)

def _scope_profile(arr_map: Mapping[str, Any], qa: str, qb: Optional[str], stype: str, sl: slice, is_boot: bool) -> Any:
    def _one(k: str) -> Any:
        a = arr_map[k]
        if stype == "lead": return a[:, sl.start, :] if is_boot else a[sl.start]
        return a[:, sl, :].mean(axis=1) if is_boot else a[sl].mean(axis=0)
    return _one(qa) if qb is None else _one(qa) - _one(qb)

def _sim66_dev(pt_12: Any, bt_12: Any) -> Optional[Any]:
    np = _np()
    if bool(np.isnan(pt_12).any()) or bool(np.isnan(bt_12).any()): return None
    dev = bt_12 - pt_12[None, :]
    return dev.max(axis=1) - dev.min(axis=1)

def _profile_stats(u: Any, v: Any) -> Tuple[Any, Any, Any, Any]:
    """Pearson r and ddof=0 SDs for u, v, and (u - v) along axis=-1 (NaN-safe)."""
    np = _np()
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    u_bad, v_bad = np.isnan(u).any(axis=-1), np.isnan(v).any(axis=-1)
    u_s, v_s = np.where(u_bad[..., None], 0.0, u), np.where(v_bad[..., None], 0.0, v)
    d_s = u_s - v_s
    uc, vc, dc = (x - x.mean(axis=-1, keepdims=True) for x in (u_s, v_s, d_s))
    sd_u, sd_v, sd_d = (np.where(np.all(s == s[..., :1], axis=-1) | (raw <= TINY), 0.0, raw)
                        for s, c in ((u_s, uc), (v_s, vc), (d_s, dc)) for raw in (np.sqrt((c * c).mean(axis=-1)),))
    both_ok = (~u_bad) & (~v_bad)
    with np.errstate(invalid="ignore", divide="ignore"):
        pr = np.where(both_ok & (sd_u > TINY) & (sd_v > TINY), (uc * vc).mean(axis=-1) / (sd_u * sd_v), np.nan)
    return pr, np.where(u_bad, np.nan, sd_u), np.where(v_bad, np.nan, sd_v), np.where(both_ok, sd_d, np.nan)

def compute_tables(
    truth: Any, models: Mapping[str, Any], draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED, block_years: int = DEFAULT_BLOCK_YEARS, chunk: int = DEFAULT_CHUNK,
) -> Tuple[List[List[Any]], List[List[Any]], List[List[Any]]]:
    """Compute (season_profiles, season_contrasts, profile_similarity) row tables."""
    np = _np()
    _validate_params(draws, seed, block_years, chunk); _check_truth_variance(truth)
    quantities, sim_pairs = (HORIZON_QUANTITIES, HORIZON_SIM_PAIRS) if "xro" in models else (BASE_QUANTITIES, BASE_SIM_PAIRS)
    scheme = f"year_sync_circular_block_{block_years}y_{draws}_seed{seed}"
    pt_m = {m: cell_metrics(arr, truth) for m, arr in models.items()}
    h1_m = {m: cell_metrics(arr[:, :, :N_HALF], truth[:, :, :N_HALF]) for m, arr in models.items()}
    h2_m = {m: cell_metrics(arr[:, :, N_HALF:], truth[:, :, N_HALF:]) for m, arr in models.items()}
    idx = block_indices(N_YEARS, block_years, draws, seed)
    prof_items: List[Tuple[Tuple[int, int, int, int], List[Any]]] = []
    cont_items: List[Tuple[Tuple[int, int, int, int], List[Any]]] = []
    sim_rows: List[List[Any]] = []
    for mi, metric in enumerate(METRICS):
        boot_cells = boot_metric_cells(models, truth, idx, metric, chunk)
        pt_map, h1_map, h2_map = ({m: src[m][metric] for m in models} for src in (pt_m, h1_m, h2_m))
        for qi, (qname, qa, qb) in enumerate(quantities):
            lead_hw66, max_22x66, any_lead_nan = [], np.zeros(draws, dtype=np.float64), False
            for _, _, _, sl in SCOPES[:N_LEADS]:
                md = _sim66_dev(_scope_profile(pt_map, qa, qb, "lead", sl, False), _scope_profile(boot_cells, qa, qb, "lead", sl, True))
                if md is None: lead_hw66.append(NAN); any_lead_nan = True
                else: lead_hw66.append(float(np.percentile(md, 95.0))); np.maximum(max_22x66, md, out=max_22x66)
            sim22_hw = NAN if any_lead_nan else float(np.percentile(max_22x66, 95.0))
            for si, (stype, sname, cells, sl) in enumerate(SCOPES):
                pt_12, h1_12, h2_12 = (_scope_profile(mp, qa, qb, stype, sl, False) for mp in (pt_map, h1_map, h2_map))
                bt_12 = _scope_profile(boot_cells, qa, qb, stype, sl, True)
                for k, season in enumerate(SEASONS_3):
                    val, lo, hi = _ci_95(float(pt_12[k]), bt_12[:, k]); v1, v2 = float(h1_12[k]), float(h2_12[k])
                    if metric != "r" and not all(math.isfinite(x) for x in (val, lo, hi, v1, v2)):
                        raise ValueError(f"Non-finite {metric} in season_profiles ({sname}, {qname}, {season})")
                    prof_items.append(((si, qi, mi, k), [stype, sname, cells, qname, metric, season, k + 1, N_YEARS, val, lo, hi, v1, v2, N_HALF, block_years, draws, seed, scheme]))
                if stype == "lead": hw66, hw22, fam22 = lead_hw66[si], sim22_hw, SIM22X66_LEAD_FAMILY
                else:
                    md_b = _sim66_dev(pt_12, bt_12)
                    hw66, hw22, fam22 = (NAN if md_b is None else float(np.percentile(md_b, 95.0))), NAN, SIM22X66_BAND_FAMILY
                range_spec = (("range_max_min", None, None, RANGE_CONTRAST_NOTE) if bool(np.isnan(pt_12).any())
                              else ("range_max_min", int(np.argmax(pt_12)), int(np.argmin(pt_12)), RANGE_CONTRAST_NOTE))
                for ci, (cname, ia, ib, cnote) in enumerate((range_spec,) + FIXED_CONTRASTS):
                    if ia is None or ib is None:
                        sa = sb = ""; diff = lo = hi = h1_d = h2_d = hw66_r = s66_l = s66_h = hw22_r = s22_l = s22_h = NAN
                    else:
                        sa, sb = SEASONS_3[ia], SEASONS_3[ib]
                        diff, lo, hi = _ci_95(float(pt_12[ia] - pt_12[ib]), bt_12[:, ia] - bt_12[:, ib])
                        h1_d, h2_d, hw66_r, hw22_r = float(h1_12[ia] - h1_12[ib]), float(h2_12[ia] - h2_12[ib]), hw66, hw22
                        s66_l, s66_h = (NAN, NAN) if (math.isnan(diff) or math.isnan(hw66_r)) else (diff - hw66_r, diff + hw66_r)
                        s22_l, s22_h = (NAN, NAN) if (math.isnan(diff) or math.isnan(hw22_r)) else (diff - hw22_r, diff + hw22_r)
                    if metric != "r" and not all(math.isfinite(x) for x in [diff, lo, hi, hw66_r, s66_l, s66_h, h1_d, h2_d] + ([hw22_r, s22_l, s22_h] if stype == "lead" else [])):
                        raise ValueError(f"Non-finite {metric} in season_contrasts ({sname}, {qname}, {cname})")
                    cont_items.append(((si, qi, mi, ci), [stype, sname, cells, qname, metric, cname, cnote, sa, sb, N_YEARS, diff, lo, hi, hw66_r, s66_l, s66_h, SIM66_FAMILY, hw22_r, s22_l, s22_h, fam22, h1_d, h2_d, N_HALF, block_years, draws, seed, scheme]))
        if metric == "r":
            for stype, sname, cells, sl in SCOPES:
                for pa, pb in sim_pairs:
                    pr_p, sda_p, sdb_p, sdd_p = _profile_stats(_scope_profile(pt_map, pa, None, stype, sl, False), _scope_profile(pt_map, pb, None, stype, sl, False))
                    pr_h1 = float(_profile_stats(_scope_profile(h1_map, pa, None, stype, sl, False), _scope_profile(h1_map, pb, None, stype, sl, False))[0])
                    pr_h2 = float(_profile_stats(_scope_profile(h2_map, pa, None, stype, sl, False), _scope_profile(h2_map, pb, None, stype, sl, False))[0])
                    pr_b, sda_b, sdb_b, sdd_b = _profile_stats(_scope_profile(boot_cells, pa, None, stype, sl, True), _scope_profile(boot_cells, pb, None, stype, sl, True))
                    sim_rows.append([stype, sname, cells, pa, pb, N_SEASONS, N_YEARS, 0, *_ci_95(float(pr_p), pr_b), pr_h1, pr_h2, *_ci_95(float(sda_p), sda_b), *_ci_95(float(sdb_p), sdb_b), *_ci_95(float(sdd_p), sdd_b), block_years, draws, seed, scheme])
        del boot_cells
    prof_items.sort(key=lambda item: item[0]); cont_items.sort(key=lambda item: item[0])
    return [r for _, r in prof_items], [r for _, r in cont_items], sim_rows

def run(
    grid: Path, out: Path, horizon: Optional[Path] = None, draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED, block_years: int = DEFAULT_BLOCK_YEARS, chunk: int = DEFAULT_CHUNK, repo_root: Path = REPO_ROOT,
) -> Path:
    """Validate inputs, compute interaction tables, and publish atomically to a new directory."""
    _validate_params(draws, seed, block_years, chunk)
    out_p, partial = _ensure_safe_out(out, repo_root)
    loaded = load_grid(grid)
    truth, models = loaded["truth"], {"post": loaded["post"], "ham": loaded["ham"]}
    if horizon is not None: models["xro"] = load_horizon_xro(horizon, truth)
    prof_rows, cont_rows, sim_rows = compute_tables(truth, models, draws, seed, block_years, chunk)
    tables = (("season_profiles.csv", PROFILES_HEADER, prof_rows, PROFILES_NAN_COLS),
              ("season_contrasts.csv", CONTRASTS_HEADER, cont_rows, CONTRASTS_NAN_COLS),
              ("profile_similarity.csv", SIMILARITY_HEADER, sim_rows, SIMILARITY_NAN_COLS))
    payloads = [(fn, _serialize_csv(hdr, rows, n_cols).encode("utf-8")) for fn, hdr, rows, n_cols in tables]
    out_p.parent.mkdir(parents=True, exist_ok=True); partial.mkdir(parents=False, exist_ok=False)
    try:
        for fname, raw in payloads:
            with (partial / fname).open("xb") as fh: fh.write(raw)
        if out_p.exists() or out_p.is_symlink(): raise FileExistsError("Output directory appeared during computation")
        os.rename(str(partial), str(out_p))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True); raise
    return out_p

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Lead-by-target-season interaction analysis for Nino3.4 (leads 2..23).")
    for flag, kw in (("--grid", {"type": Path, "required": True}), ("--out", {"type": Path, "required": True}),
                     ("--horizon", {"type": Path, "default": None}), ("--draws", {"type": int, "default": DEFAULT_DRAWS}),
                     ("--seed", {"type": int, "default": DEFAULT_SEED}), ("--block-years", {"type": int, "default": DEFAULT_BLOCK_YEARS}),
                     ("--chunk", {"type": int, "default": DEFAULT_CHUNK})): ap.add_argument(flag, **kw)
    return ap

def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    out = run(a.grid, a.out, horizon=a.horizon, draws=a.draws, seed=a.seed, block_years=a.block_years, chunk=a.chunk)
    print(f"wrote {len(OUTPUT_FILES)} files to {out.name}"); return 0

if __name__ == "__main__": sys.exit(main())
