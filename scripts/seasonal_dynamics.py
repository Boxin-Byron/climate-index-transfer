"""Supplemental seasonal dynamics diagnostics inside the 10-state XRO model.

Probes physical and calendar sources of seasonal dependence INSIDE the
deterministic 10-state Extended Recharge Oscillator (XRO) via 7 single-factor
variants and +/-0.05 degC T/H sensitivities on SODA-dev and GODAS splits.
All baseline-vs-perturbation differences and sensitivities are internal model
diagnostics, NOT real-world causal claims. Python 3.9; stdlib-only top level.
"""

import argparse, csv, io, math, numbers, os, re, shutil, sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SODA_DEV_STOP, SODA_EVAL_FIRST, GODAS_EVAL_FIRST = 74, 77, 2
LEADS, MONTHS, SPRING_MONTHS = tuple(range(2, 24)), tuple(range(1, 13)), frozenset((3, 4, 5))
SEASONS_3 = tuple("JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split())
MONTH_ABBR = tuple("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
VARIANTS = ("full", "flat", "phase6", "noT", "noH", "noRemote", "decoupled")
NON_FULL_VARIANTS, NPZ_KEYS = VARIANTS[1:], ("truth",) + VARIANTS + ("sens_T", "sens_H")
LEAD_BANDS = (("2-6", 2, 6), ("7-12", 7, 12), ("13-18", 13, 18), ("19-23", 19, 23), ("13-23", 13, 23), ("2-23", 2, 23))
PERTURB_EPS, PERTURB_DENOM, TINY, TRUTH_TOL, PRED_TOL = 0.05, 0.1, 1e-12, 1e-6, 1e-5
BOOTSTRAP_SEED, DEFAULT_DRAWS, DEFAULT_BLOCK_YEARS, CHUNK_DRAWS = 20261225, 10000, 3, 2000
CELL_METRICS_HEADER = tuple("split lead target_month target_season origin_month origin_label crosses_spring variant n_years r rmse nrmse delta_r delta_rmse delta_nrmse sens_T_signed sens_T_abs sens_H_signed sens_H_abs".split())
BAND_SUMMARY_HEADER = tuple("split band group_by group_value group_label variant n_cells n_years r rmse nrmse delta_r delta_rmse delta_nrmse sens_T_signed sens_T_abs sens_H_signed sens_H_abs".split())
SPRING_BARRIER_HEADER = tuple("split variant lead_scope n_leads n_years block_years draws cross_r nocross_r diff_r diff_r_low diff_r_high vs_full_diff_r vs_full_diff_r_low vs_full_diff_r_high".split())
BAND_PAIRS_HEADER = tuple("split band lead_start lead_end variant ref_variant n_cells n_years block_years draws delta_r delta_r_low delta_r_high delta_rmse delta_rmse_low delta_rmse_high delta_nrmse delta_nrmse_low delta_nrmse_high".split())
_INIT_ZERO, _PATHLIKE = {"noT": slice(0, 1), "noH": slice(1, 2), "noRemote": slice(2, 10)}, re.compile(r"[A-Za-z]:[\\/]|[\\/]")


def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)


def check_output_paths(out_dir: Path) -> Tuple[Path, Path]:
    """Reject results/ archive paths, existing --out, or stale <out>.partial."""
    out = Path(out_dir).expanduser().resolve()
    if out.is_relative_to((REPO_ROOT / "results").resolve()): raise ValueError("Refusing to write inside results/ archive")
    partial = out.with_name(out.name + ".partial")
    if out.exists() or partial.exists(): raise FileExistsError(f"Output or stale partial directory exists: {out.name}")
    return out, partial


def serialize_csv(header: Sequence[str], rows: Sequence[Sequence[Any]], nan_cols: Sequence[str] = ()) -> str:
    """Serialize CSV as UTF-8 LF text, rejecting path-like strings and unexpected NaNs."""
    allowed, buf = set(nan_cols), io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(list(header))

    def _fmt(col: str, v: Any) -> str:
        if isinstance(v, bool): raise ValueError("Unexpected boolean in CSV output")
        if isinstance(v, str): return v
        if isinstance(v, numbers.Integral): return str(int(v))
        fv = float(v)
        if math.isnan(fv) and col in allowed: return ""
        if math.isfinite(fv): return repr(0.0 if fv == 0.0 else fv)
        raise ValueError(f"Invalid value {fv!r} in CSV column {col}")

    for row in rows:
        if len(row) != len(header): raise ValueError(f"Row width {len(row)} != header width {len(header)}")
        w.writerow([_fmt(c, v) for c, v in zip(header, row)])
    text = buf.getvalue()
    if _PATHLIKE.search(text): raise ValueError("Path-like string detected in CSV output")
    return text


def calendar_cell_info(lead: int, target_month: int) -> Dict[str, Any]:
    """Return calendar geometry and spring-crossing flag for (lead in 2..23, month in 1..12)."""
    if not (_is_int(lead) and 2 <= lead <= 23 and _is_int(target_month) and 1 <= target_month <= 12):
        raise ValueError(f"Invalid calendar cell (lead={lead!r}, target_month={target_month!r})")
    t_center, origin_abs = 25 + target_month, 25 + target_month - lead
    om = ((origin_abs - 1) % 12) + 1
    crosses = int(any(((m - 1) % 12) + 1 in SPRING_MONTHS for m in range(origin_abs + 1, t_center + 1)))
    return {"lead": lead, "target_month": target_month, "target_season": SEASONS_3[target_month - 1],
            "origin_month": om, "origin_label": MONTH_ABBR[om - 1], "crosses_spring": crosses}


def build_calendar_table() -> Tuple[List[List[Dict[str, Any]]], List[Tuple[int, List[int], List[int]]]]:
    """Build 22x12 calendar table and verify coexisting spring/non-spring leads are 2..9."""
    table = [[calendar_cell_info(L, m) for m in MONTHS] for L in LEADS]
    coex = [(L, [k for k in range(12) if table[li][k]["crosses_spring"]],
             [k for k in range(12) if not table[li][k]["crosses_spring"]]) for li, L in enumerate(LEADS)]
    coex = [x for x in coex if x[1] and x[2]]
    if tuple(x[0] for x in coex) != tuple(range(2, 10)):
        raise AssertionError("Coexisting spring/non-spring leads must be strictly 2..9")
    return table, coex


def build_variant_operators(full_coeff: Any) -> Dict[str, Any]:
    """Construct operators for all 7 single-factor variants without mutating full_coeff."""
    import numpy as np
    base = np.array(full_coeff, dtype=np.float64, copy=True)
    if base.shape != (12, 10, 13) or not bool(np.all(np.isfinite(base))): raise ValueError(f"Invalid operator: {base.shape}")
    flat, dec = np.broadcast_to(base.mean(axis=0, keepdims=True), base.shape).copy(), base.copy()
    dec[:, :2, 2:10], dec[:, 2:10, :2] = 0.0, 0.0
    if not bool(np.all(np.isfinite(flat))): raise ValueError("Non-finite flat operator")
    return {"full": base, "flat": flat, "phase6": np.roll(base, 6, axis=0).copy(),
            "noT": base.copy(), "noH": base.copy(), "noRemote": base.copy(), "decoupled": dec}


def build_variant_init(init_s: Any, variant: str) -> Any:
    """Return float64 initial-state copy for one variant (unrestricted evolution thereafter)."""
    import numpy as np
    arr = np.array(init_s, dtype=np.float64, copy=True)
    if variant not in VARIANTS or arr.ndim != 2 or arr.shape[1] != 10 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid variant {variant!r} or non-finite initial states {arr.shape}")
    if variant in _INIT_ZERO: arr[:, _INIT_ZERO[variant]] = 0.0
    return arr


def compute_sensitivity(full_coeff: Any, init_s: Any, origin: Any, col: int) -> Any:
    """Symmetric +/-0.05 degC finite-difference seasonal Nino3.4 sensitivity for col in {0,1}."""
    import numpy as np
    from models.recharge import forecast
    coeff, base = np.array(full_coeff, dtype=np.float64, copy=False), build_variant_init(init_s, "full")
    if not (_is_int(col) and col in (0, 1)) or coeff.shape != (12, 10, 13) or not bool(np.all(np.isfinite(coeff))):
        raise ValueError("Invalid col or non-finite operator for sensitivity")
    pair: List[Any] = []
    with np.errstate(over="ignore", invalid="ignore"):
        for sign in (1.0, -1.0):
            x0 = base.copy()
            x0[:, col] += sign * PERTURB_EPS
            if not bool(np.all(np.isfinite(x0))): raise ValueError("Non-finite perturbed initial states")
            traj = forecast(coeff, x0, origin)
            s64 = (traj[:, :-2, 0] + traj[:, 1:-1, 0] + traj[:, 2:, 0]) / 3.0
            if not (bool(np.all(np.isfinite(traj))) and bool(np.all(np.isfinite(s64))) and bool(np.all(np.isfinite(s64.astype(np.float32))))):
                raise ValueError("Non-finite or float32-overflow sensitivity forecast")
            pair.append(s64)
        sens = (pair[0] - pair[1]) / PERTURB_DENOM
        if not (bool(np.all(np.isfinite(sens))) and bool(np.all(np.isfinite(sens.astype(np.float32))))):
            raise ValueError("Non-finite or float32-overflow sensitivity")
    return sens


def hindcast_split(full_coeff: Any, states: Any, labels: Any, first: int, stop: int, *, min_origin: Optional[int] = None) -> Dict[str, Any]:
    """Run all 7 variants and T/H sensitivities over rows [first, stop) into (22, 12, n_years)."""
    import numpy as np
    from models.recharge import forecast, seasonal
    from scripts.horizon_data import issue_index
    s_arr, l_arr = np.asarray(states), np.asarray(labels)
    n_rows = int(l_arr.shape[1]) if l_arr.ndim == 3 else -1
    if (l_arr.shape != (1, n_rows, 12) or s_arr.shape != (1, 12 * n_rows + 24, 10)
            or not (bool(np.all(np.isfinite(s_arr))) and bool(np.all(np.isfinite(l_arr))))):
        raise ValueError(f"Invalid or non-finite states/labels: {s_arr.shape}, {l_arr.shape}")
    member, origin, row, month, valid = issue_index(1, n_rows, first, stop)
    if min_origin is not None and int(origin.min()) < min_origin:
        raise ValueError(f"Causal violation: earliest origin {int(origin.min())} < {min_origin}")
    shape, (i_idx, l_idx) = (22, 12, stop - first), np.nonzero(valid)
    t_row, t_mon, counts = row[i_idx, l_idx] - first, month[i_idx, l_idx], np.zeros(shape, dtype=np.int64)
    np.add.at(counts, (l_idx, t_mon, t_row), 1)
    if not bool(np.all(counts == 1)):
        raise ValueError("Issue-to-grid mapping is not a bijection")

    def _scatter(vals: Any, name: str) -> Any:
        grid = np.empty(shape, dtype=np.float32)
        grid[l_idx, t_mon, t_row] = np.asarray(vals, dtype=np.float32)
        if not bool(np.all(np.isfinite(grid))): raise ValueError(f"Non-finite scattered values for {name}")
        return grid

    truth = _scatter(l_arr[0, row[i_idx, l_idx], t_mon], "truth")
    if not bool(np.array_equal(truth, np.broadcast_to(l_arr[0, first:stop].T[None, :, :].astype(np.float32), shape))):
        raise ValueError("Scattered truth mismatch")
    ops, init_s, out = build_variant_operators(full_coeff), s_arr[member, origin], {"truth": truth}
    for v in VARIANTS:
        traj = forecast(ops[v], build_variant_init(init_s, v), origin)
        if not bool(np.all(np.isfinite(traj))): raise ValueError(f"Non-finite trajectory for variant {v!r}")
        out[v] = _scatter(seasonal(traj)[i_idx, l_idx], v)
    for key, col in (("sens_T", 0), ("sens_H", 1)):
        out[key] = _scatter(compute_sensitivity(ops["full"], init_s, origin, col)[i_idx, l_idx], key)
    return out


def verify_reference(ref_dir: Path, split: str, computed: Mapping[str, Any]) -> None:
    """Cross-check truth, full (vs xro), and decoupled against reference NPZ."""
    import numpy as np
    ref_path = Path(ref_dir) / f"{split}.npz"
    if not ref_path.is_file(): raise FileNotFoundError(f"Reference file not found: {ref_path.name}")
    shape = tuple(computed["truth"].shape)
    with np.load(str(ref_path), allow_pickle=False) as ref:
        for ck, rk, tol in (("truth", "truth", TRUTH_TOL), ("full", "xro", PRED_TOL), ("decoupled", "decoupled", PRED_TOL)):
            if rk not in ref.files or ck not in computed: raise ValueError(f"Reference {ref_path.name} missing key {rk!r}")
            arr, comp = np.asarray(ref[rk], dtype=np.float64), np.asarray(computed[ck], dtype=np.float64)
            if arr.shape != shape or comp.shape != shape or not (bool(np.all(np.isfinite(arr))) and bool(np.all(np.isfinite(comp)))) or not (float(np.max(np.abs(comp - arr))) <= tol):
                raise ValueError(f"Reference mismatch or invalid data on {split}/{ck} vs {rk}")


def cell_metrics(pred: Any, truth: Any) -> Dict[str, Any]:
    """Compute ddof=0 obs_sd, pred_sd, r, rmse, nrmse along last axis."""
    import numpy as np
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if p.shape != t.shape or p.ndim < 1 or p.shape[-1] < 2 or not (bool(np.all(np.isfinite(p))) and bool(np.all(np.isfinite(t)))): raise ValueError("Invalid arrays")
    td, pd = t - t.mean(axis=-1, keepdims=True), p - p.mean(axis=-1, keepdims=True)
    obs_sd, pred_sd, rmse = np.sqrt((td * td).mean(axis=-1)), np.sqrt((pd * pd).mean(axis=-1)), np.sqrt(((p - t) ** 2).mean(axis=-1))
    if bool(np.any(obs_sd <= TINY)): raise ValueError("Zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(pred_sd > TINY, (pd * td).mean(axis=-1) / (pred_sd * obs_sd), np.nan)
    return {"obs_sd": obs_sd, "pred_sd": pred_sd, "r": r, "rmse": rmse, "nrmse": rmse / obs_sd}


def block_indices(n_years: int, block_years: int, draws: int, seed: int) -> Any:
    """Circular block bootstrap year indices [draws, n_years] via RandomState([seed, block])."""
    import numpy as np
    if not (all(_is_int(v) for v in (n_years, block_years, draws, seed)) and n_years >= 2 and 1 <= block_years <= n_years and draws >= 1 and 0 <= seed < 2 ** 32):
        raise ValueError("Invalid bootstrap configuration")
    rng, n_blocks = np.random.RandomState([seed, block_years]), -(-n_years // block_years)
    starts = rng.randint(0, n_years, size=(draws, n_blocks))
    return ((starts[:, :, None] + np.arange(block_years)[None, None, :]) % n_years).reshape(draws, n_blocks * block_years)[:, :n_years].astype(np.intp)


def frequency_weights(idx: Any, n_years: int) -> Any:
    """Convert index matrix [draws, n_years] to float64 frequency weights summing to 1."""
    import numpy as np
    idx_arr = np.asarray(idx, dtype=np.intp)
    counts = np.zeros((idx_arr.shape[0], n_years), dtype=np.int64)
    np.add.at(counts, (np.arange(idx_arr.shape[0], dtype=np.intp)[:, None], idx_arr), 1)
    return counts.astype(np.float64) / float(n_years)


def _boot_chunk(t0_t: Any, t0_sq_t: Any, precomp: Sequence[Tuple[Any, ...]], wc: Any) -> List[Tuple[Any, Any, Any]]:
    import numpy as np
    mt, m2t = wc @ t0_t, wc @ t0_sq_t
    vt = m2t - mt * mt
    if bool(np.any(vt < -TINY * np.maximum(1.0, m2t))): raise ValueError("Negative truth variance in bootstrap resample")
    st = np.sqrt(np.where(vt < 0.0, 0.0, vt))
    if bool(np.any(st <= TINY)): raise ValueError("Zero-variance truth in bootstrap resample")
    out: List[Tuple[Any, Any, Any]] = []
    for p0_t, p0_sq_t, p0_t0_t, err2_t in precomp:
        mp, m2p = wc @ p0_t, wc @ p0_sq_t
        vp, cov, mse = m2p - mp * mp, wc @ p0_t0_t - mp * mt, wc @ err2_t
        if bool(np.any(vp < -TINY * np.maximum(1.0, m2p))) or bool(np.any(mse < -TINY)): raise ValueError("Negative prediction variance or MSE")
        sp, rmse = np.sqrt(np.where(vp < 0.0, 0.0, vp)), np.sqrt(np.where(mse < 0.0, 0.0, mse))
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((np.where(sp > TINY, cov / (sp * st), np.nan), rmse, rmse / st))
    return out


def boot_metrics_weighted(pred: Any, truth: Any, weights: Any, chunk: int = CHUNK_DRAWS) -> Tuple[Any, Any, Any]:
    """Compute (r, rmse, nrmse) of shape [draws, n_cells] via frequency-weight matmuls."""
    import numpy as np
    p, t, w = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    if (p.shape != t.shape or p.ndim != 2 or p.shape[1] < 2 or w.ndim != 2 or w.shape[1] != p.shape[1]
            or not (bool(np.all(np.isfinite(p))) and bool(np.all(np.isfinite(t))) and bool(np.all(np.isfinite(w))))):
        raise ValueError("Invalid arrays")
    draws, n_cells, t0, p0 = w.shape[0], p.shape[0], t - t.mean(axis=-1, keepdims=True), p - p.mean(axis=-1, keepdims=True)
    mats, (r_out, rm_out, nr_out) = [(p0.T, (p0 * p0).T, (p0 * t0).T, ((p - t) ** 2).T)], tuple(np.empty((draws, n_cells)) for _ in range(3))
    for a in range(0, draws, chunk):
        b = min(a + chunk, draws)
        r_out[a:b], rm_out[a:b], nr_out[a:b] = _boot_chunk(t0.T, (t0 * t0).T, mats, w[a:b])[0]
    return r_out, rm_out, nr_out


def build_split_tables(
    split: str, arrays: Mapping[str, Any], cal_table: Sequence[Sequence[Mapping[str, Any]]],
    coex: Sequence[Tuple[int, List[int], List[int]]], draws: int, block_years: int, seed: int, chunk: int = CHUNK_DRAWS,
) -> Dict[str, List[List[Any]]]:
    """Compute all 4 summary CSV row lists for one split using synchronized bootstrap."""
    import numpy as np
    truth = np.asarray(arrays["truth"], dtype=np.float64)
    n_years, pts = int(truth.shape[2]), {v: cell_metrics(arrays[v], truth) for v in VARIANTS}
    s_t, s_h = np.asarray(arrays["sens_T"], dtype=np.float64), np.asarray(arrays["sens_H"], dtype=np.float64)
    sens = (s_t.mean(axis=-1), np.abs(s_t).mean(axis=-1), s_h.mean(axis=-1), np.abs(s_h).mean(axis=-1))
    cell_rows = [
        [split, L, m, info["target_season"], info["origin_month"], info["origin_label"], info["crosses_spring"], v, n_years,
         *(float(pts[v][c][li, k0]) for c in ("r", "rmse", "nrmse")),
         *(float(pts[v][c][li, k0] - pts["full"][c][li, k0]) for c in ("r", "rmse", "nrmse")),
         *([float(g[li, k0]) for g in sens] if v == "full" else ["", "", "", ""])]
        for li, L in enumerate(LEADS) for k0, m in enumerate(MONTHS) for info in (cal_table[li][k0],) for v in VARIANTS
    ]
    groups = [("origin_month", om, MONTH_ABBR[om - 1]) for om in MONTHS] + [("target_month", m, SEASONS_3[m - 1]) for m in MONTHS] + [("ALL", "ALL", "ALL")]
    band_rows: List[List[Any]] = []
    for band, lo, hi in LEAD_BANDS:
        l_rng = range(lo, hi + 1)
        for g_by, g_val, g_lab in groups:
            li_i = [L - 2 for L in l_rng for _ in range(12)] if g_by == "ALL" else [L - 2 for L in l_rng]
            k_i = ([k for _ in l_rng for k in range(12)] if g_by == "ALL"
                   else ([(int(g_val) + L - 2) % 12 for L in l_rng] if g_by == "origin_month" else [int(g_val) - 1] * len(li_i)))
            f_m = [float(np.mean(pts["full"][c][li_i, k_i])) for c in ("r", "rmse", "nrmse")]
            for v in VARIANTS:
                v_m = [float(np.mean(pts[v][c][li_i, k_i])) for c in ("r", "rmse", "nrmse")]
                sv: List[Any] = [float(np.mean(g[li_i, k_i])) for g in sens] if v == "full" else ["", "", "", ""]
                band_rows.append([split, band, g_by, g_val, g_lab, v, len(li_i), n_years, *v_m, *(v_m[i] - f_m[i] for i in range(3)), *sv])

    weights, t_flat = frequency_weights(block_indices(n_years, block_years, draws, seed), n_years), truth.reshape(264, n_years)
    t0 = t_flat - t_flat.mean(axis=-1, keepdims=True)
    precomp = [(p0.T, (p0 * p0).T, (p0 * t0).T, ((pf - t_flat) ** 2).T) for v in VARIANTS
               for pf in (np.asarray(arrays[v], dtype=np.float64).reshape(264, n_years),) for p0 in (pf - pf.mean(axis=-1, keepdims=True),)]
    sp_boot, bd_boot = np.empty((len(VARIANTS), len(coex), draws)), np.empty((len(VARIANTS), len(LEAD_BANDS), 3, draws))
    for a in range(0, draws, chunk):
        b = min(a + chunk, draws)
        for vi, (rc, rmc, nrc) in enumerate(_boot_chunk(t0.T, (t0 * t0).T, precomp, weights[a:b])):
            r3, rm3, nr3 = rc.reshape(b - a, 22, 12), rmc.reshape(b - a, 22, 12), nrc.reshape(b - a, 22, 12)
            for si, (L, ck, nk) in enumerate(coex):
                sp_boot[vi, si, a:b] = r3[:, L - 2, ck].mean(axis=1) - r3[:, L - 2, nk].mean(axis=1)
            for bi, (_, lo, hi) in enumerate(LEAD_BANDS):
                sl = slice(lo - 2, hi - 1)
                bd_boot[vi, bi, :, a:b] = np.vstack((r3[:, sl].mean(axis=(1, 2)), rm3[:, sl].mean(axis=(1, 2)), nr3[:, sl].mean(axis=(1, 2))))

    def _ci(pt: float, dr: Any) -> Tuple[float, float, float]:
        if math.isnan(pt) or bool(np.isnan(dr).any()): return math.nan, math.nan, math.nan
        lo_v, hi_v = np.percentile(dr, [2.5, 97.5])
        return float(pt), float(lo_v), float(hi_v)

    spring_rows: List[List[Any]] = []
    f_c, f_nc = [float(np.mean(pts["full"]["r"][L - 2, ck])) for L, ck, _ in coex], [float(np.mean(pts["full"]["r"][L - 2, nk])) for L, _, nk in coex]
    f_d, f_d29, f_b29 = [c - nc for c, nc in zip(f_c, f_nc)], float(np.mean(f_c)) - float(np.mean(f_nc)), sp_boot[0].mean(axis=0)
    for vi, v in enumerate(VARIANTS):
        vc, vnc = [float(np.mean(pts[v]["r"][L - 2, ck])) for L, ck, _ in coex], [float(np.mean(pts[v]["r"][L - 2, nk])) for L, _, nk in coex]
        for si, (L, _, _) in enumerate(coex):
            spring_rows.append([split, v, str(L), 1, n_years, block_years, draws, vc[si], vnc[si],
                                *_ci(vc[si] - vnc[si], sp_boot[vi, si]), *_ci((vc[si] - vnc[si]) - f_d[si], sp_boot[vi, si] - sp_boot[0, si])])
        mc, mnc, b29 = float(np.mean(vc)), float(np.mean(vnc)), sp_boot[vi].mean(axis=0)
        spring_rows.append([split, v, "2-9", len(coex), n_years, block_years, draws, mc, mnc, *_ci(mc - mnc, b29), *_ci((mc - mnc) - f_d29, b29 - f_b29)])
    pair_rows = [
        [split, band, lo, hi, v, "full", (hi - lo + 1) * 12, n_years, block_years, draws,
         *(x for mi, c in enumerate(("r", "rmse", "nrmse"))
           for x in _ci(float(np.mean(pts[v][c][lo - 2:hi - 1])) - float(np.mean(pts["full"][c][lo - 2:hi - 1])),
                        bd_boot[vi, bi, mi] - bd_boot[0, bi, mi]))]
        for bi, (band, lo, hi) in enumerate(LEAD_BANDS) for vi, v in enumerate(VARIANTS) if v != "full"
    ]
    return {"cell_metrics.csv": cell_rows, "band_summary.csv": band_rows, "spring_barrier.csv": spring_rows, "band_pairs.csv": pair_rows}


def run_diagnostics(
    data_dir: Path, reference_dir: Path, out_dir: Path, *,
    draws: int = DEFAULT_DRAWS, seed: int = BOOTSTRAP_SEED, block_years: int = DEFAULT_BLOCK_YEARS,
    soda_dev_stop: int = SODA_DEV_STOP, soda_eval_first: int = SODA_EVAL_FIRST, godas_eval_first: int = GODAS_EVAL_FIRST,
    load_source_fn: Optional[Callable[[Path, str], Tuple[Any, Any, Any]]] = None,
) -> Dict[str, Any]:
    """Run causal SODA-dev and GODAS seasonal dynamics diagnostics and publish atomically."""
    import numpy as np
    from models.recharge import fit_operator
    from scripts.horizon_data import load_source

    out, partial = check_output_paths(out_dir)
    if not (all(_is_int(v) for v in (draws, seed, block_years, soda_dev_stop, soda_eval_first, godas_eval_first)) and draws >= 1 and block_years >= 1 and 0 <= seed < 2 ** 32):
        raise ValueError("Invalid bootstrap or split parameters")
    loader = load_source if load_source_fn is None else load_source_fn

    def _load(src: str, first: int, stop: Optional[int] = None) -> Tuple[Any, Any, int]:
        _, lab, st = loader(Path(data_dir), src)
        n = int(lab.shape[1]) if lab.ndim == 3 else -1
        if lab.shape != (1, n, 12) or st.shape != (1, 12 * n + 24, 10) or (n - first) < 2 or not ((0 < stop < first < n) if stop is not None else (0 <= first < n)):
            raise ValueError(f"Invalid {src} shapes or split boundaries")
        return lab, st, n

    soda_l, soda_s, soda_n = _load("SODA", soda_eval_first, soda_dev_stop)
    dev_m = 12 * soda_dev_stop + 24
    dev_arr = hindcast_split(fit_operator(soda_s[0, :dev_m], variant="xro"), soda_s, soda_l, soda_eval_first, soda_n, min_origin=dev_m)
    verify_reference(reference_dir, "dev", dev_arr)
    full_coeff = fit_operator(soda_s[0], variant="xro")
    # Strict causality: load GODAS ONLY AFTER fitting the full SODA operator.
    godas_l, godas_s, godas_n = _load("GODAS", godas_eval_first)
    godas_arr = hindcast_split(full_coeff, godas_s, godas_l, godas_eval_first, godas_n)
    verify_reference(reference_dir, "godas", godas_arr)

    cal_table, coex = build_calendar_table()
    t_dev, t_god = (build_split_tables(s, a, cal_table, coex, draws, block_years, seed) for s, a in (("dev", dev_arr), ("godas", godas_arr)))
    specs = (("cell_metrics.csv", CELL_METRICS_HEADER, ("r", "delta_r")), ("band_summary.csv", BAND_SUMMARY_HEADER, ("r", "delta_r")),
             ("spring_barrier.csv", SPRING_BARRIER_HEADER, SPRING_BARRIER_HEADER[7:]), ("band_pairs.csv", BAND_PAIRS_HEADER, ("delta_r", "delta_r_low", "delta_r_high")))
    csv_texts = {f: serialize_csv(h, t_dev[f] + t_god[f], nan_cols=n) for f, h, n in specs}

    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir(parents=False, exist_ok=False)
    try:
        for fn, arrs in (("dev.npz", dev_arr), ("godas.npz", godas_arr)):
            with (partial / fn).open("xb") as fh: np.savez(fh, **{k: np.asarray(arrs[k], dtype=np.float32) for k in NPZ_KEYS})
        for fn, text in csv_texts.items():
            with (partial / fn).open("x", encoding="utf-8", newline="\n") as fh: fh.write(text)
        if out.exists(): raise FileExistsError(f"Output directory appeared concurrently: {out.name}")
        os.rename(str(partial), str(out))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return {"out_dir": out, "dev": dev_arr, "godas": godas_arr}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Seasonal dynamics diagnostics for the 10-state XRO model.")
    for f, d in (("--data", "data"), ("--reference", "runs/xro-alone-v1"), ("--out", "runs/calendar-mech-v1")): ap.add_argument(f, type=Path, default=Path(d))
    for f, d in (("--draws", DEFAULT_DRAWS), ("--seed", BOOTSTRAP_SEED), ("--block-years", DEFAULT_BLOCK_YEARS)): ap.add_argument(f, type=int, default=d)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_parser().parse_args(argv)
    run_diagnostics(a.data, a.reference, a.out, draws=a.draws, seed=a.seed, block_years=a.block_years)


if __name__ == "__main__":
    main()
