"""Independent read-only numerical auditor for lead-control and size-control stats.

Recomputes paired circular block bootstrap intervals via direct integer-index
chunked resampling (no moment-matrix shortcut) and exact C(40, 3) = 9,880
member-combination triplet quantiles from raw run outputs and grid.npz.
Uses only the Python 3.9 standard library and NumPy.
"""
from __future__ import annotations

import argparse, csv, itertools, math, sys, zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np

POINT_TOL, CI_TOL, TRUTH_TOL, TINY = 1e-8, 1e-7, 1e-6, 1e-12
N_YEARS, SODA_N = 34, 100
YEARS: Tuple[int, ...] = tuple(range(1984, 1984 + N_YEARS))
DEFAULT_DRAWS, DEFAULT_BLOCK, DEFAULT_SEED, DEFAULT_CHUNK = 10000, 3, 20261225, 200
IGNORED_DIRS = frozenset({"smoke", "logs"})
SEASONS: Tuple[str, ...] = tuple("JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split())

CONTROL_VARIANTS: Tuple[str, ...] = ("ham30", "cnn_tf", "drop_tf", "fno_tf", "early_fno")
CONTROL_LEADS: Tuple[int, ...] = (3, 7, 12, 15, 18, 21, 23)
LONG_LEADS = frozenset({15, 18, 21, 23})
CONTROL_MONTHS: Tuple[int, ...] = tuple(range(1, 13))
CONTROL_SEEDS: Tuple[int, ...] = (42, 43, 44)
EXPECTED_EPOCHS = np.array([4, 8, 12, 16, 20, 24], dtype=np.int32)
EXPECTED_SODA_ROWS = np.arange(SODA_N, dtype=np.int32)
CONTROL_PRED_HEADER = ["year", "truth", "pre", "post"]
CONTROL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("ham30_post", "fno_tf_post"), ("cnn_tf_post", "fno_tf_post"), ("drop_tf_post", "fno_tf_post"), ("early_fno_post", "fno_tf_post"),
    ("ham30_post", "ham"), ("fno_tf_post", "ham"), ("ham30_post", "ham30_pre"), ("cnn_tf_post", "cnn_tf_pre"),
    ("drop_tf_post", "drop_tf_pre"), ("fno_tf_post", "fno_tf_pre"), ("early_fno_post", "early_fno_pre"),
)
CONTROL_PAIRED_HEADER = "scope a b cells n_years block_years draws delta_rmse rmse_low rmse_high delta_r r_low r_high".split()
SODA_DRIFT_HEADER = "scope variant epoch_a epoch_b cells n_years block_years draws delta_rmse rmse_low rmse_high delta_r r_low r_high".split()

SIZE_CELLS: Tuple[Tuple[int, int], ...] = ((15, 4), (15, 12), (21, 4), (21, 12))
SIZE_SEEDS: Tuple[int, ...] = tuple(range(42, 82))
SIZE_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("ft24_n40_minus_ft24_n3", "ft24_n40", "ft24_n3"), ("ft24_n40_minus_ham", "ft24_n40", "ham"),
    ("ft08_n40_minus_ft24_n40", "ft08_n40", "ft24_n40"), ("ft08_n3_minus_ft24_n3", "ft08_n3", "ft24_n3"),
)
SIZE_PAIRED_HEADER = "scope lead month season comparison a b block_years draws seed delta_r r_low r_high delta_rmse rmse_low rmse_high".split()
TRIPLET_DIST_KIND = "member_combination_quantiles_not_time_ci"
TRIPLET_PCTS: Tuple[float, ...] = (0.0, 2.5, 5.0, 25.0, 50.0, 75.0, 95.0, 97.5, 100.0)
TRIPLET_Q_SUFFIXES: Tuple[str, ...] = ("min", "q025", "q05", "q25", "q50", "q75", "q95", "q975", "max")
SIZE_TRIPLETS_HEADER = (
    "scope lead month season stage distribution_kind n_triplets n_valid_r fixed3_r r_mean r_sd".split()
    + [f"r_{s}" for s in TRIPLET_Q_SUFFIXES] + "fixed3_rmse rmse_mean rmse_sd".split() + [f"rmse_{s}" for s in TRIPLET_Q_SUFFIXES]
)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

def _check(cond: bool, msg: str, exc: Type[Exception] = ValueError) -> None:
    if not cond:
        raise exc(msg)

def cell_metrics(pred: np.ndarray, truth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Pearson r and RMSE along the last axis (float64, ddof=0)."""
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    _check(p.ndim >= 1 and t.ndim >= 1 and p.shape[-1] > 0 and p.shape[-1] == t.shape[-1], f"incompatible shapes: {p.shape} vs {t.shape}")
    _check(bool(np.isfinite(p).all()) and bool(np.isfinite(t).all()), "non-finite values in cell_metrics input")
    pd, td = p - p.mean(axis=-1, keepdims=True), t - t.mean(axis=-1, keepdims=True)
    sp, st = np.sqrt((pd * pd).mean(axis=-1)), np.sqrt((td * td).mean(axis=-1))
    _check(not bool(np.any(st <= TINY)), "zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sp > TINY, (pd * td).mean(axis=-1) / (sp * st), np.nan)
    return r, np.sqrt(((p - t) ** 2).mean(axis=-1))

def circular_block_indices(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    """Circular block bootstrap indices [draws, n] via RandomState([seed, block])."""
    _check(all(_is_int(v) for v in (n, block, draws, seed)), "bootstrap parameters must be integers")
    _check(1 <= block <= n and draws >= 1 and 0 <= seed < 2 ** 32, f"invalid bootstrap config: n={n}, block={block}, draws={draws}, seed={seed}")
    n_blocks = -(-n // block)
    starts = np.random.RandomState([seed, block]).randint(0, n, size=(draws, n_blocks))
    return ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(draws, n_blocks * block)[:, :n].astype(np.intp)

def direct_boot_metrics(pred: np.ndarray, truth: np.ndarray, idx: np.ndarray, chunk: int = DEFAULT_CHUNK) -> Tuple[np.ndarray, np.ndarray]:
    """Direct integer-index chunked bootstrap r and RMSE of shape [draws, n_cells]."""
    _check(_is_int(chunk) and chunk >= 1, f"chunk must be a positive integer, got {chunk!r}")
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    _check(p.ndim == 2 and t.ndim == 2 and p.shape == t.shape and idx.ndim == 2 and idx.shape[1] == p.shape[1], f"incompatible shapes: {p.shape}, {t.shape}, {idx.shape}")
    draws, n_cells = int(idx.shape[0]), int(p.shape[0])
    r_out, rmse_out = np.empty((draws, n_cells)), np.empty((draws, n_cells))
    for start in range(0, draws, chunk):
        ps, ts = p[:, idx[start:start + chunk]], t[:, idx[start:start + chunk]]
        pd, td = ps - ps.mean(axis=-1, keepdims=True), ts - ts.mean(axis=-1, keepdims=True)
        sp, st = np.sqrt((pd * pd).mean(axis=-1)), np.sqrt((td * td).mean(axis=-1))
        _check(not bool((st <= TINY).any()), "zero-variance truth in a bootstrap resample")
        with np.errstate(invalid="ignore", divide="ignore"):
            r_out[start:start + chunk] = np.where(sp > TINY, (pd * td).mean(axis=-1) / (sp * st), np.nan).T
        rmse_out[start:start + chunk] = np.sqrt(((ps - ts) ** 2).mean(axis=-1)).T
    _check(bool(np.isfinite(rmse_out).all()), "non-finite bootstrap RMSE")
    return r_out, rmse_out

def r_interval(point: float, draw_diffs: np.ndarray, *, blank_point_on_nan_draw: bool) -> Tuple[float, float, float]:
    """Return (delta_r, r_low, r_high) honoring controls vs size NaN-draw rules."""
    pt = float(point)
    if math.isnan(pt):
        return float("nan"), float("nan"), float("nan")
    _check(math.isfinite(pt), f"non-finite point delta_r: {pt!r}")
    if bool(np.isnan(draw_diffs).any()):
        return (float("nan"), float("nan"), float("nan")) if blank_point_on_nan_draw else (pt, float("nan"), float("nan"))
    _check(bool(np.isfinite(draw_diffs).all()), "non-finite bootstrap delta_r draw")
    lo, hi = np.percentile(draw_diffs, [2.5, 97.5])
    return pt, float(lo), float(hi)

def load_grid(grid_path: Path) -> Dict[str, np.ndarray]:
    """Load grid.npz (allow_pickle=False) and verify float64 (23, 12, 34) truth & ham."""
    gp = Path(grid_path)
    _check(gp.is_file(), f"grid.npz not found: {gp.name}", FileNotFoundError)
    with np.load(str(gp), allow_pickle=False) as npz:
        out: Dict[str, np.ndarray] = {}
        for key in ("truth", "ham"):
            _check(key in npz.files and npz[key].shape == (23, 12, N_YEARS) and npz[key].dtype == np.float64 and bool(np.isfinite(npz[key]).all()), f"grid.npz[{key}] malformed")
            out[key] = np.array(npz[key], dtype=np.float64, copy=True)
    return out

def read_csv_keyed(path: Path, expected_header: Sequence[str], key_cols: Sequence[str]) -> Dict[Tuple[str, ...], Dict[str, str]]:
    """Read CSV verifying exact header, row widths, and unique composite keys."""
    fp, exp = Path(path), list(expected_header)
    _check(fp.is_file(), f"CSV file not found: {fp.name}", FileNotFoundError)
    with fp.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    _check(bool(rows) and rows[0] == exp, f"{fp.name}: header mismatch")
    out: Dict[Tuple[str, ...], Dict[str, str]] = {}
    for line_no, row in enumerate(rows[1:], start=2):
        _check(len(row) == len(exp), f"{fp.name} row {line_no}: expected {len(exp)} cols, got {len(row)}")
        rec = dict(zip(exp, row))
        key = tuple(rec[c] for c in key_cols)
        _check(key not in out, f"{fp.name} row {line_no}: duplicate key {key!r}")
        out[key] = rec
    return out

def check_num(raw: str, expected: float, tol: float, *, allow_blank: bool, label: str) -> float:
    """Validate a serialized float/blank cell against expected value and tolerance."""
    if raw == "":
        _check(math.isnan(expected) and allow_blank, f"{label}: unexpected blank (expected {expected!r})")
        return 0.0
    _check(raw == raw.strip(), f"{label}: unexpected whitespace in {raw!r}")
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{label}: invalid float {raw!r}") from exc
    _check(math.isfinite(val), f"{label}: non-finite float string {raw!r}")
    _check(not math.isnan(expected), f"{label}: expected blank for NaN, got {raw!r}")
    err = abs(val - float(expected))
    _check(math.isfinite(err) and err <= tol, f"{label}: got {val!r}, expected {expected!r} (err={err:.3e} > tol={tol:.1e})")
    return err

def check_int_field(raw: str, expected: int, label: str) -> None:
    """Verify exact canonical integer string representation."""
    _check(raw == str(int(expected)), f"{label}: expected integer {expected!r}, got {raw!r}")

def _check_exact_dirs(parent: Path, expected: Sequence[str], *, ignore_dirs: frozenset = frozenset(), label: str) -> None:
    _check(parent.is_dir(), f"{label} is not a directory", FileNotFoundError)
    want, have = set(expected), {p.name for p in parent.iterdir() if not (p.name in ignore_dirs and p.is_dir())}
    _check(want == have and all((parent / n).is_dir() for n in want), f"{label} dir mismatch: {len(want - have)} missing, {len(have - want)} extra")

def _track_bounds(bounds: Dict[Any, List[np.ndarray]], key: Any, arr: np.ndarray, tol: float, label: str) -> None:
    if key not in bounds:
        bounds[key] = [arr.copy(), arr.copy()]
        return
    np.minimum(bounds[key][0], arr, out=bounds[key][0])
    np.maximum(bounds[key][1], arr, out=bounds[key][1])
    _check(float(np.max(bounds[key][1] - bounds[key][0])) <= tol, f"{label}: inconsistent truth for {key!r}")

def _check_boot_row(
    rec: Dict[str, str], int_fields: Sequence[Tuple[str, int]], pt_rm: float, pt_r: float,
    rm_d: np.ndarray, r_d: np.ndarray, *, blank_point_on_nan_draw: bool, label: str
) -> Tuple[float, float]:
    for col, want in int_fields:
        check_int_field(rec[col], want, f"{label}.{col}")
    _check(bool(np.isfinite(rm_d).all()), f"{label}: non-finite bootstrap RMSE diffs")
    ml, mh = np.percentile(rm_d, [2.5, 97.5])
    dr, rl, rh = r_interval(pt_r, r_d, blank_point_on_nan_draw=blank_point_on_nan_draw)
    pe = max(check_num(rec["delta_rmse"], pt_rm, POINT_TOL, allow_blank=False, label=f"{label}.delta_rmse"),
             check_num(rec["delta_r"], dr, POINT_TOL, allow_blank=True, label=f"{label}.delta_r"))
    ce = max(check_num(rec["rmse_low"], float(ml), CI_TOL, allow_blank=False, label=f"{label}.rmse_low"),
             check_num(rec["rmse_high"], float(mh), CI_TOL, allow_blank=False, label=f"{label}.rmse_high"),
             check_num(rec["r_low"], rl, CI_TOL, allow_blank=True, label=f"{label}.r_low"),
             check_num(rec["r_high"], rh, CI_TOL, allow_blank=True, label=f"{label}.r_high"))
    return pe, ce


# --------------------------------------------------------------------------- controls audit
def _read_control_task(tdir: Path) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    pcsv, cnpz = tdir / "predictions.csv", tdir / "pretrain_curves.npz"
    _check(pcsv.is_file() and cnpz.is_file(), f"missing task artifact in {tdir.name}", FileNotFoundError)
    with pcsv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    _check(bool(rows) and rows[0] == CONTROL_PRED_HEADER and len(rows) == N_YEARS + 1 and all(len(r) == 4 for r in rows[1:]), f"{pcsv.name}: malformed")
    for i, row in enumerate(rows[1:]):
        check_int_field(row[0], YEARS[i], f"{pcsv.name}.year[{i}]")
    pred = {c: np.array([float(r[j]) if r[j] and r[j] == r[j].strip() else float("nan") for r in rows[1:]], dtype=np.float64)
            for j, c in enumerate(CONTROL_PRED_HEADER[1:], start=1)}
    _check(all(bool(np.isfinite(a).all()) for a in pred.values()), f"{pcsv.name}: non-finite value")
    with np.load(str(cnpz), allow_pickle=False) as npz:
        _check(all(k in npz.files for k in ("epochs", "soda_rows", "soda_truth", "soda_pred")), f"{cnpz.name}: missing array")
        ep, sr, st, sp = npz["epochs"], npz["soda_rows"], npz["soda_truth"], npz["soda_pred"]
        _check(ep.dtype == np.int32 and ep.shape == EXPECTED_EPOCHS.shape and np.array_equal(ep, EXPECTED_EPOCHS), f"{cnpz.name}: invalid epochs")
        _check(sr.dtype == np.int32 and sr.shape == EXPECTED_SODA_ROWS.shape and np.array_equal(sr, EXPECTED_SODA_ROWS), f"{cnpz.name}: invalid soda_rows")
        _check(st.dtype == np.float32 and st.shape == (SODA_N,) and bool(np.isfinite(st).all()), f"{cnpz.name}: invalid soda_truth")
        _check(sp.dtype == np.float32 and sp.shape == (len(EXPECTED_EPOCHS), SODA_N) and bool(np.isfinite(sp).all()), f"{cnpz.name}: invalid soda_pred")
        return pred, st.astype(np.float64), sp[int(np.nonzero(ep == 24)[0][0])].astype(np.float64), sp[int(np.nonzero(ep == 8)[0][0])].astype(np.float64)

def audit_controls(
    runs_root: Path, grid_path: Path, scores_dir: Path, *, leads: Sequence[int] = CONTROL_LEADS,
    months: Sequence[int] = CONTROL_MONTHS, draws: int = DEFAULT_DRAWS, block: int = DEFAULT_BLOCK,
    seed: int = DEFAULT_SEED, chunk: int = DEFAULT_CHUNK,
) -> Dict[str, Any]:
    """Independently audit lead-control paired.csv and soda_drift.csv against raw runs."""
    runs_root, scores_dir = Path(runs_root), Path(scores_dir)
    _check(scores_dir.is_dir(), "scores-dir is not a directory", FileNotFoundError)
    _check(bool(leads) and all(_is_int(L) and 1 <= L <= 23 for L in leads) and len(set(leads)) == len(leads), f"invalid leads: {leads!r}")
    _check(bool(months) and all(_is_int(M) and 1 <= M <= 12 for M in months) and len(set(months)) == len(months), f"invalid months: {months!r}")
    leads_t, months_t = tuple(leads), tuple(months)
    _check_exact_dirs(runs_root, CONTROL_VARIANTS, ignore_dirs=IGNORED_DIRS, label="runs-root")
    task_names = [f"L{L:02d}-M{M:02d}-S{S:02d}" for L in leads_t for M in months_t for S in CONTROL_SEEDS]
    for v in CONTROL_VARIANTS:
        _check_exact_dirs(runs_root / v, task_names, label=f"variant {v}")

    grid = load_grid(grid_path)
    idx_lm = np.ix_([L - 1 for L in leads_t], [M - 1 for M in months_t])
    truth, ham = grid["truth"][idx_lm], grid["ham"][idx_lm]
    n_v, n_l, n_m, n_s = len(CONTROL_VARIANTS), len(leads_t), len(months_t), len(CONTROL_SEEDS)
    n_cells = n_l * n_m
    pre_m, post_m = np.zeros((n_v, n_l, n_m, N_YEARS)), np.zeros((n_v, n_l, n_m, N_YEARS))
    s24_m, s08_m = np.zeros((n_v, n_l, n_m, SODA_N)), np.zeros((n_v, n_l, n_m, SODA_N))
    soda_truth, cell_truth, soda_bounds = np.full((n_l, n_m, SODA_N), np.nan), {}, {}
    for vi, v in enumerate(CONTROL_VARIANTS):
        for li, L in enumerate(leads_t):
            for mi, M in enumerate(months_t):
                for S in CONTROL_SEEDS:
                    tag = f"{v}/L{L:02d}-M{M:02d}-S{S:02d}"
                    pred, st, sp24, sp08 = _read_control_task(runs_root / tag)
                    _check(float(np.max(np.abs(pred["truth"] - truth[li, mi]))) <= TRUTH_TOL, f"{tag}: truth deviates from grid.npz")
                    _check(np.array_equal(cell_truth.setdefault((L, M), pred["truth"]), pred["truth"]), f"{tag}: truth differs across runs")
                    pre_m[vi, li, mi] += pred["pre"]
                    post_m[vi, li, mi] += pred["post"]
                    if math.isnan(float(soda_truth[li, mi, 0])):
                        soda_truth[li, mi] = st
                    _track_bounds(soda_bounds, M, st, TRUTH_TOL, f"{tag}: soda_truth")
                    s24_m[vi, li, mi] += sp24
                    s08_m[vi, li, mi] += sp08
    for arr in (pre_m, post_m, s24_m, s08_m):
        arr /= float(n_s)

    methods: Dict[str, np.ndarray] = {"ham": ham}
    for vi, v in enumerate(CONTROL_VARIANTS):
        methods[f"{v}_pre"], methods[f"{v}_post"] = pre_m[vi], post_m[vi]
    scopes: List[Tuple[str, List[int]]] = [(f"L{L:02d}", [i]) for i, L in enumerate(leads_t)]
    long_idx = [i for i, L in enumerate(leads_t) if L in LONG_LEADS]
    if long_idx:
        scopes.append(("LONG", long_idx))
    scopes.append(("ALL", list(range(n_l))))
    scope_cells = [(sn, li, [i * n_m + j for i in li for j in range(n_m)]) for sn, li in scopes]

    paired_rows = read_csv_keyed(scores_dir / "paired.csv", CONTROL_PAIRED_HEADER, ("scope", "a", "b"))
    _check(set(paired_rows) == {(sn, a, b) for sn, _ in scopes for a, b in CONTROL_PAIRS}, "paired.csv: key mismatch")
    drift_rows = read_csv_keyed(scores_dir / "soda_drift.csv", SODA_DRIFT_HEADER, ("scope", "variant"))
    _check(set(drift_rows) == {(sn, v) for sn, _ in scopes for v in CONTROL_VARIANTS}, "soda_drift.csv: key mismatch")

    used = sorted({m for pair in CONTROL_PAIRS for m in pair})
    pt_g = {m: cell_metrics(methods[m], truth) for m in used}
    g_idx, truth_2d = circular_block_indices(N_YEARS, block, draws, seed), truth.reshape(n_cells, N_YEARS)
    boot_g = {m: direct_boot_metrics(methods[m].reshape(n_cells, N_YEARS), truth_2d, g_idx, chunk=chunk) for m in used}
    max_pt_err = max_ci_err = 0.0
    for sn, li, ci in scope_cells:
        for a, b in CONTROL_PAIRS:
            pe, ce = _check_boot_row(
                paired_rows[(sn, a, b)], (("cells", len(ci)), ("n_years", N_YEARS), ("block_years", block), ("draws", draws)),
                float(pt_g[a][1][li, :].mean() - pt_g[b][1][li, :].mean()), float(pt_g[a][0][li, :].mean() - pt_g[b][0][li, :].mean()),
                (boot_g[a][1][:, ci] - boot_g[b][1][:, ci]).mean(axis=1), (boot_g[a][0][:, ci] - boot_g[b][0][:, ci]).mean(axis=1),
                blank_point_on_nan_draw=False, label=f"paired[{sn},{a},{b}]",
            )
            max_pt_err, max_ci_err = max(max_pt_err, pe), max(max_ci_err, ce)
    del boot_g

    s_idx, s_truth_2d = circular_block_indices(SODA_N, block, draws, seed), soda_truth.reshape(n_cells, SODA_N)
    for vi, v in enumerate(CONTROL_VARIANTS):
        (r24, m24), (r08, m08) = cell_metrics(s24_m[vi], soda_truth), cell_metrics(s08_m[vi], soda_truth)
        ba = direct_boot_metrics(s24_m[vi].reshape(n_cells, SODA_N), s_truth_2d, s_idx, chunk=chunk)
        bb = direct_boot_metrics(s08_m[vi].reshape(n_cells, SODA_N), s_truth_2d, s_idx, chunk=chunk)
        for sn, li, ci in scope_cells:
            pe, ce = _check_boot_row(
                drift_rows[(sn, v)], (("epoch_a", 24), ("epoch_b", 8), ("cells", len(ci)), ("n_years", SODA_N), ("block_years", block), ("draws", draws)),
                float(m24[li, :].mean() - m08[li, :].mean()), float(r24[li, :].mean() - r08[li, :].mean()),
                (ba[1][:, ci] - bb[1][:, ci]).mean(axis=1), (ba[0][:, ci] - bb[0][:, ci]).mean(axis=1),
                blank_point_on_nan_draw=False, label=f"soda_drift[{sn},{v}]",
            )
            max_pt_err, max_ci_err = max(max_pt_err, pe), max(max_ci_err, ce)
    return {"kind": "controls", "tasks": n_v * n_l * n_m * n_s, "paired_rows": len(paired_rows),
            "soda_drift_rows": len(drift_rows), "max_point_err": max_pt_err, "max_ci_err": max_ci_err}


# --------------------------------------------------------------------------- size audit
def _check_triplet_row(rec: Dict[str, str], season: str, r_vec: np.ndarray, rmse_vec: np.ndarray, label: str) -> float:
    _check(rec["season"] == season and rec["distribution_kind"] == TRIPLET_DIST_KIND, f"{label}: season/distribution_kind mismatch")
    n_trip = int(r_vec.shape[0])
    check_int_field(rec["n_triplets"], n_trip, f"{label}.n_triplets")
    errs: List[float] = []
    for pfx, vec, blank_ok in (("r", r_vec, True), ("rmse", rmse_vec, False)):
        v = np.asarray(vec, dtype=np.float64)
        v = v[np.isfinite(v)]
        if pfx == "r":
            check_int_field(rec["n_valid_r"], int(v.size), f"{label}.n_valid_r")
        else:
            _check(int(v.size) == n_trip, f"{label}: non-finite triplet RMSE")
        mean_v, sd_v = (float(v.mean()), float(v.std(ddof=0))) if v.size else (float("nan"), float("nan"))
        qs = [float(q) for q in np.percentile(v, TRIPLET_PCTS)] if v.size else [float("nan")] * len(TRIPLET_PCTS)
        errs.extend(check_num(rec[col], exp, POINT_TOL, allow_blank=blank_ok, label=f"{label}.{col}")
                    for col, exp in ((f"fixed3_{pfx}", float(vec[0])), (f"{pfx}_mean", mean_v), (f"{pfx}_sd", sd_v)))
        errs.extend(check_num(rec[f"{pfx}_{s}"], q, CI_TOL, allow_blank=blank_ok, label=f"{label}.{pfx}_{s}") for s, q in zip(TRIPLET_Q_SUFFIXES, qs))
    return max(errs)

def audit_size(
    runs_root: Path, grid_path: Path, scores_dir: Path, *,
    draws: int = DEFAULT_DRAWS, block: int = DEFAULT_BLOCK, seed: int = DEFAULT_SEED, chunk: int = DEFAULT_CHUNK,
) -> Dict[str, Any]:
    """Independently audit size-control paired.csv and triplets.csv against raw runs."""
    runs_root, scores_dir = Path(runs_root), Path(scores_dir)
    _check(scores_dir.is_dir(), "scores-dir is not a directory", FileNotFoundError)
    _check_exact_dirs(runs_root, [f"L{L:02d}-M{M:02d}-S{S}" for L, M in SIZE_CELLS for S in SIZE_SEEDS], ignore_dirs=IGNORED_DIRS, label="runs-root")
    grid, want_years = load_grid(grid_path), np.arange(YEARS[0], YEARS[-1] + 1, dtype=np.int64)
    n_c, n_s = len(SIZE_CELLS), len(SIZE_SEEDS)
    truth4, ham4, ft08, ft24 = np.empty((n_c, N_YEARS)), np.empty((n_c, N_YEARS)), np.empty((n_c, n_s, N_YEARS)), np.empty((n_c, n_s, N_YEARS))
    truth_bounds: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for ci, (L, M) in enumerate(SIZE_CELLS):
        g_t, ham4[ci] = grid["truth"][L - 1, M - 1], grid["ham"][L - 1, M - 1]
        for si, S in enumerate(SIZE_SEEDS):
            tag, pfile = f"L{L:02d}-M{M:02d}-S{S}", runs_root / f"L{L:02d}-M{M:02d}-S{S}" / "predictions.npz"
            _check(pfile.is_file(), f"{tag}: missing predictions.npz", FileNotFoundError)
            with np.load(str(pfile), allow_pickle=False) as z:
                _check("years" in z.files and z["years"].shape == (N_YEARS,) and np.issubdtype(z["years"].dtype, np.integer) and np.array_equal(z["years"], want_years), f"{tag}: invalid years")
                for key in ("truth", "ft08", "ft24"):
                    _check(key in z.files and z[key].shape == (N_YEARS,) and z[key].dtype == np.float64 and bool(np.isfinite(z[key]).all()), f"{tag}: invalid {key!r}")
                t_arr = np.array(z["truth"], dtype=np.float64, copy=True)
                _check(float(np.max(np.abs(t_arr - g_t))) <= TRUTH_TOL, f"{tag}: truth deviates from grid.npz")
                _track_bounds(truth_bounds, (L, M), t_arr, TRUTH_TOL, f"{tag}: truth")
                if si == 0:
                    truth4[ci] = t_arr
                ft08[ci, si], ft24[ci, si] = z["ft08"], z["ft24"]

    ens = {"ft08_n3": ft08[:, :3, :].mean(axis=1), "ft08_n40": ft08.mean(axis=1),
           "ft24_n3": ft24[:, :3, :].mean(axis=1), "ft24_n40": ft24.mean(axis=1), "ham": ham4}
    scopes = [("cell", str(L), str(M), SEASONS[M - 1], ci) for ci, (L, M) in enumerate(SIZE_CELLS)] + [("mean4", "", "", "MEAN4", None)]
    paired_rows = read_csv_keyed(scores_dir / "paired.csv", SIZE_PAIRED_HEADER, ("scope", "lead", "month", "comparison"))
    _check(set(paired_rows) == {(sc, ld, mo, c) for sc, ld, mo, _, _ in scopes for c, _, _ in SIZE_COMPARISONS}, "paired.csv: key mismatch")
    triplet_rows = read_csv_keyed(scores_dir / "triplets.csv", SIZE_TRIPLETS_HEADER, ("scope", "lead", "month", "stage"))
    _check(set(triplet_rows) == {(sc, ld, mo, st) for sc, ld, mo, _, _ in scopes for st in ("ft08", "ft24")}, "triplets.csv: key mismatch")

    pt, idx = {k: cell_metrics(v, truth4) for k, v in ens.items()}, circular_block_indices(N_YEARS, block, draws, seed)
    boot = {k: direct_boot_metrics(ens[k], truth4, idx, chunk=chunk) for k in ens}
    max_pt_err = max_ci_err = 0.0
    for comp, a, b in SIZE_COMPARISONS:
        (ra, ma), (rb, mb), (pt_ra, pt_ma), (pt_rb, pt_mb) = boot[a], boot[b], pt[a], pt[b]
        for sc, ld, mo, season, ci in scopes:
            rec, lbl = paired_rows[(sc, ld, mo, comp)], f"paired[{sc},{ld},{mo},{comp}]"
            _check(rec["season"] == season and rec["a"] == a and rec["b"] == b, f"{lbl}: metadata mismatch")
            rm_pt, r_pt = (float(pt_ma.mean() - pt_mb.mean()), float(pt_ra.mean() - pt_rb.mean())) if ci is None else (float(pt_ma[ci] - pt_mb[ci]), float(pt_ra[ci] - pt_rb[ci]))
            rm_d, r_d = ((ma - mb).mean(axis=1), (ra - rb).mean(axis=1)) if ci is None else (ma[:, ci] - mb[:, ci], ra[:, ci] - rb[:, ci])
            pe, ce = _check_boot_row(rec, (("block_years", block), ("draws", draws), ("seed", seed)), rm_pt, r_pt, rm_d, r_d, blank_point_on_nan_draw=True, label=lbl)
            max_pt_err, max_ci_err = max(max_pt_err, pe), max(max_ci_err, ce)

    combos, max_trip_err = np.array(list(itertools.combinations(range(n_s), 3)), dtype=np.intp), 0.0
    for st, stage_arr in (("ft08", ft08), ("ft24", ft24)):
        r_all, m_all = np.empty((n_c, combos.shape[0])), np.empty((n_c, combos.shape[0]))
        for ci, (L, M) in enumerate(SIZE_CELLS):
            arr = stage_arr[ci]
            r_all[ci], m_all[ci] = cell_metrics((arr[combos[:, 0]] + arr[combos[:, 1]] + arr[combos[:, 2]]) / 3.0, truth4[ci])
            max_trip_err = max(max_trip_err, _check_triplet_row(triplet_rows[("cell", str(L), str(M), st)], SEASONS[M - 1], r_all[ci], m_all[ci], f"triplets[L{L},M{M},{st}]"))
        max_trip_err = max(max_trip_err, _check_triplet_row(triplet_rows[("mean4", "", "", st)], "MEAN4", r_all.mean(axis=0), m_all.mean(axis=0), f"triplets[mean4,{st}]"))
    return {"kind": "size", "tasks": n_c * n_s, "paired_rows": len(paired_rows), "triplets_rows": len(triplet_rows),
            "max_point_err": max_pt_err, "max_ci_err": max_ci_err, "max_triplet_err": max_trip_err}


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Independent read-only numerical auditor for budget stats.")
    p.add_argument("--kind", choices=("controls", "size"), required=True)
    for flag in ("--runs-root", "--grid", "--scores"):
        p.add_argument(flag, type=Path, required=True)
    for flag, val in (("--draws", DEFAULT_DRAWS), ("--block", DEFAULT_BLOCK), ("--seed", DEFAULT_SEED), ("--chunk", DEFAULT_CHUNK)):
        p.add_argument(flag, type=int, default=val)
    a = p.parse_args(argv)
    try:
        if a.kind == "controls":
            r = audit_controls(a.runs_root, a.grid, a.scores, draws=a.draws, block=a.block, seed=a.seed, chunk=a.chunk)
            print(f"PASS controls tasks={r['tasks']} paired_rows={r['paired_rows']} soda_drift_rows={r['soda_drift_rows']} max_point_err={r['max_point_err']:.3e} max_ci_err={r['max_ci_err']:.3e}")
        else:
            r = audit_size(a.runs_root, a.grid, a.scores, draws=a.draws, block=a.block, seed=a.seed, chunk=a.chunk)
            print(f"PASS size tasks={r['tasks']} paired_rows={r['paired_rows']} triplets_rows={r['triplets_rows']} max_point_err={r['max_point_err']:.3e} max_ci_err={r['max_ci_err']:.3e} max_triplet_err={r['max_triplet_err']:.3e}")
        return 0
    except (ValueError, FileNotFoundError, KeyError, OSError, EOFError, zipfile.BadZipFile) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
