"""Score the 5-variant lead-control suite (1,260 frozen runs) against GODAS and SODA.

Validates 5 variants x 7 leads x 12 seasons x 3 seeds under --runs-root against
lead_controls_v1 and grid.npz, checks fno_tf parity with grid.npz, deep-validates
pretrain_curves.npz, scores 3-seed means and per-seed summaries across 9 scopes,
and runs synchronized 3-year circular block bootstraps (GODAS paired + SODA drift).
Never imports torch or models.lead_controls; writes atomically via <out>.partial.
"""

import argparse, csv, hashlib, json, math, os, platform, shutil, sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import lead_controls as lc, score_grid as sg, train_grid as tg  # noqa: E402

SCRIPT_VERSION = "lead_controls_score_v1"
LEADS: Tuple[int, ...] = (3, 7, 12, 15, 18, 21, 23)
LONG_LEADS: Tuple[int, ...] = (15, 18, 21, 23)
MONTHS: Tuple[int, ...] = tuple(range(1, 13))
SEEDS, VARIANTS, STAGES = tg.SEEDS, lc.VARIANTS, lc.STAGES
EXPECTED_PARAMETERS: Dict[str, int] = {
    "ham30": 117511, "cnn_tf": 43165, "drop_tf": 75155, "fno_tf": 75155, "early_fno": 66491,
}
N_YEARS, YEARS, SEASONS = sg.N_YEARS, sg.YEARS, sg.SEASONS_3
IGNORED_DIRS, TRUTH_TOL, TINY = sg.IGNORED_DIRS, sg.TRUTH_TOL, lc.TINY
PARITY_TOL, CURVE_METRIC_TOL = 2e-5, 1e-5
PRIMARY_BLOCK, DEFAULT_DRAWS, BOOTSTRAP_SEED = sg.PRIMARY_BLOCK, sg.DEFAULT_DRAWS, sg.BOOTSTRAP_SEED
CURVE_EPOCHS = lc.CHECKPOINT_EPOCHS
CURVE_KEYS = frozenset({"epochs", "soda_rows", "soda_truth", "soda_pred", "cmip5_rows", "cmip5_truth", "cmip5_pred"})
SODA_N, CMIP5_N, CMIP5_SEGMENT, CMIP5_SUBSET_N = 100, 2961, 141, 420
CMIP5_PER_MEMBER, SODA_DRIFT_EPOCH_A, SODA_DRIFT_EPOCH_B = lc.CMIP5_MONITOR_PER_MEMBER, 24, 8
EXPECTED_EPOCHS_ARR = np.asarray(CURVE_EPOCHS, dtype=np.int32)
EXPECTED_SODA_ROWS = np.arange(SODA_N, dtype=np.int32)
EXPECTED_CMIP5_ROWS = np.asarray(lc.cmip5_monitor_rows(CMIP5_N, CMIP5_SEGMENT, CMIP5_PER_MEMBER, smoke=False), dtype=np.int32)
METRIC_COLS: Tuple[str, ...] = ("r", "rmse", "mse", "mae", "bias", "sd_ratio")
METHOD_SPECS: Tuple[Tuple[str, str, str], ...] = tuple(
    [(f"{v}_{s}", v, s) for v in VARIANTS for s in STAGES]
    + [(b, b, "baseline") for b in ("ham", "persistence", "zero")]
)
PAIRED_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("ham30_post", "fno_tf_post"), ("cnn_tf_post", "fno_tf_post"), ("drop_tf_post", "fno_tf_post"),
    ("early_fno_post", "fno_tf_post"), ("ham30_post", "ham"), ("fno_tf_post", "ham"),
    ("ham30_post", "ham30_pre"), ("cnn_tf_post", "cnn_tf_pre"), ("drop_tf_post", "drop_tf_pre"),
    ("fno_tf_post", "fno_tf_pre"), ("early_fno_post", "early_fno_pre"),
)
RECIPE_INTS = {"months": tg.MONTHS, "n_eval": N_YEARS, "pre_epochs": 24, "ft_epochs": 10,
               "pre_batch_size": 128, "ft_batch_size": 20}
RECIPE_FLOATS = {"pre_lr": 0.002, "ft_lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0}
EXPECTED_INPUT_FILES = {s: tg.SOURCES[s]["input"] for s in ("CMIP5", "SODA", "GODAS")}
EXPECTED_LABEL_FILES = {s: tg.SOURCES[s]["label"] for s in ("CMIP5", "SODA", "GODAS")}
EXPECTED_N_TRAIN = {"CMIP5": CMIP5_N, "SODA": SODA_N}
TASK_ARTIFACTS: Tuple[str, ...] = ("pre.pt", "post.pt", lc.CURVES_FILENAME, "predictions.csv")
CELLS_HEADER = ["lead", "month", "season", "method", "variant", "stage", "n_years", *METRIC_COLS]
SUMMARY_HEADER = ["scope", "method", "variant", "stage", "cells", "n_years", *METRIC_COLS]
SEEDS_HEADER = ["variant", "stage", "seed", "scope", "cells", "n_years", *METRIC_COLS]
CURVES_HEADER = ["dataset", "variant", "epoch", "scope", "cells", "n_samples",
                 "r", "rmse", "mse", "delta_rmse_vs_ep8", "delta_r_vs_ep8"]
PAIRED_HEADER = ["scope", "a", "b", "cells", "n_years", "block_years", "draws",
                 "delta_rmse", "rmse_low", "rmse_high", "delta_r", "r_low", "r_high"]
SODA_DRIFT_HEADER = ["scope", "variant", "epoch_a", "epoch_b", "cells", "n_years", "block_years", "draws",
                     "delta_rmse", "rmse_low", "rmse_high", "delta_r", "r_low", "r_high"]


def expected_tasks() -> List[Tuple[str, int, int, int, int, str]]:
    """All expected (variant, lead, month, seed, task_id, dirname) tuples (1,260 full)."""
    return [(v, L, M, S, tg.encode_task(L, M, S), sg.run_name(L, M, S))
            for v in VARIANTS for L in LEADS for M in MONTHS for S in SEEDS]


def scope_defs() -> List[Tuple[str, List[int]]]:
    """Ordered (scope_name, lead_indices) for per-lead, LONG, and ALL scopes."""
    out: List[Tuple[str, List[int]]] = [(f"L{L:02d}", [i]) for i, L in enumerate(LEADS)]
    long_idx = [i for i, L in enumerate(LEADS) if L in LONG_LEADS]
    if long_idx:
        out.append(("LONG", long_idx))
    return out + [("ALL", list(range(len(LEADS))))]


def compute_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute r, rmse, mse, mae, bias, sd_ratio along last axis (float64, ddof=0)."""
    out = sg.metrics(pred, truth)
    err = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    out["mse"] = (err * err).mean(-1)
    if any(not np.isfinite(out[k]).all() for k in ("rmse", "mse", "mae", "bias", "sd_ratio")):
        raise ValueError("non-finite metric value")
    return out


def bootstrap_weights(idx: np.ndarray, n: int) -> np.ndarray:
    """Normalized frequency matrix W [draws, n] for resampled indices idx [draws, n]."""
    draws = int(idx.shape[0])
    flat = ((np.arange(draws, dtype=np.intp) * n)[:, None] + idx).ravel()
    return np.bincount(flat, minlength=draws * n).reshape(draws, n).astype(np.float64) / float(n)


def boot_metrics_moments(
    pred: np.ndarray, truth: np.ndarray, W: np.ndarray, idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Moment-matrix bootstrap r and RMSE [draws, n_cells] with exact fallback on near-zero var."""
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    rmse = np.sqrt(np.maximum(W @ ((p - t) ** 2).T, 0.0))
    if not np.isfinite(rmse).all():
        raise ValueError("non-finite bootstrap RMSE")
    pc, tc = p - p.mean(-1, keepdims=True), t - t.mean(-1, keepdims=True)
    mp, mt = W @ pc.T, W @ tc.T
    mpp, mtt, mpt = W @ (pc * pc).T, W @ (tc * tc).T, W @ (pc * tc).T
    vp, vt, cov = mpp - mp * mp, mtt - mt * mt, mpt - mp * mt
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(np.maximum(vp, 0.0) * np.maximum(vt, 0.0))
    bad = (~(vt > np.maximum(TINY * TINY, 1e-12 * mtt))) | (~(vp > np.maximum(TINY * TINY, 1e-12 * mpp)))
    if bad.any():
        bad_d, bad_c = np.nonzero(bad)
        for s in range(0, len(bad_d), 4096):
            bd, bc = bad_d[s:s + 4096], bad_c[s:s + 4096]
            p_sub, t_sub = p[bc[:, None], idx[bd]], t[bc[:, None], idx[bd]]
            pd_s, td_s = p_sub - p_sub.mean(-1, keepdims=True), t_sub - t_sub.mean(-1, keepdims=True)
            sp_s, st_s = np.sqrt((pd_s * pd_s).mean(-1)), np.sqrt((td_s * td_s).mean(-1))
            if (st_s <= TINY).any():
                raise ValueError("zero-variance truth in a bootstrap resample")
            with np.errstate(invalid="ignore", divide="ignore"):
                r[bd, bc] = np.where(sp_s > TINY, (pd_s * td_s).mean(-1) / (sp_s * st_s), np.nan)
    return r, rmse


def _r_interval(point: float, draws: np.ndarray) -> Tuple[float, float, float]:
    """Blank all if point is NaN; keep finite point and blank CI if any draw is NaN."""
    if math.isnan(point):
        return float("nan"), float("nan"), float("nan")
    if np.isnan(draws).any():
        return float(point), float("nan"), float("nan")
    lo, hi = sg._ci(draws)
    return float(point), lo, hi


def validate_manifest(info: Any, variant: str, lead: int, month: int, seed: int, tid: int) -> None:
    """Validate one lead_controls_v1 run.json record; raises ValueError listing all faults."""
    if not isinstance(info, dict):
        raise ValueError("run.json must be a JSON object")
    spec = tg.window_spec(lead, month)
    checks: List[Tuple[bool, str]] = [
        (info.get(k) == want, f"{k} mismatch") for k, want in (
            ("schema_version", lc.SCHEMA_VERSION), ("status", "completed"), ("variant", variant),
            ("label_kind", "3mv"), ("train_label_source", "archive_3mv"),
            ("godas_label_file", tg.SOURCES["GODAS"]["label"]), ("input_files", EXPECTED_INPUT_FILES),
            ("label_files", EXPECTED_LABEL_FILES), ("weights", lc.WEIGHT_FILENAMES),
            ("predictions_file", "predictions.csv"),
        )
    ] + [
        (sg._is_int(info.get(k)) and info[k] == want, f"{k} must be {want}") for k, want in (
            ("lead", lead), ("month", month), ("seed", seed), ("task_id", tid),
            ("parameters", EXPECTED_PARAMETERS[variant]), *RECIPE_INTS.items(),
        )
    ] + [(sg._close(info.get(k), want), f"{k} must be {want}") for k, want in RECIPE_FLOATS.items()]
    nt, tmse, fmse, ch = info.get("n_train"), info.get("train_mse"), info.get("final_train_mse"), info.get("code_sha256")
    mse_lens = {"pre": RECIPE_INTS["pre_epochs"], "post": RECIPE_INTS["ft_epochs"]}
    mse_ok = isinstance(tmse, dict) and set(tmse) == set(mse_lens) and all(
        isinstance(tmse[s], list) and len(tmse[s]) == n and all(sg._is_num(x) and float(x) >= 0.0 for x in tmse[s])
        for s, n in mse_lens.items()
    )
    checks.extend([
        (info.get("smoke") is False, "smoke must be false"),
        (info.get("weights_saved_before_eval") is True, "weights_saved_before_eval must be true"),
        ("synthetic" not in info or info["synthetic"] is False, "synthetic must be false"),
        ("error" not in info or info["error"] is None, "error must be null"),
        (sg._int_list(info.get("target_months"), list(spec["target_months"])), "target_months mismatch"),
        (sg._int_list(info.get("input_slice"), list(spec["input_slice"])), "input_slice mismatch"),
        (isinstance(nt, dict) and nt == EXPECTED_N_TRAIN and all(sg._is_int(x) for x in nt.values()), "n_train mismatch"),
        (mse_ok, "train_mse must have finite >=0 pre(24)/post(10) lists"),
        (mse_ok and isinstance(fmse, dict) and set(fmse) == set(mse_lens)
         and all(sg._close(fmse[s], float(tmse[s][-1])) for s in mse_lens), "final_train_mse mismatch"),
        (isinstance(info.get("pretrain_curves"), dict), "pretrain_curves must be an object"),
        (isinstance(ch, dict) and set(ch) == set(lc.CODE_FILES)
         and all(isinstance(v, str) and bool(sg._HEX64.match(v)) for v in ch.values()), "code_sha256 invalid"),
    ])
    faults = [msg for ok, msg in checks if not ok]
    if faults:
        raise ValueError("; ".join(faults))


def load_grid_npz(grid_path: Path) -> Tuple[Dict[str, np.ndarray], str]:
    """Load and validate runs/lead-scores-v1/grid.npz (float64 [23, 12, 34])."""
    gp = Path(grid_path)
    if not gp.is_file():
        raise FileNotFoundError(f"grid.npz not found: {gp.name}")
    digest, out = sg._sha(gp), {}
    with np.load(str(gp), allow_pickle=False) as npz:
        if any(k not in npz.files for k in sg.ARRAY_KEYS):
            raise ValueError(f"grid.npz missing required keys: {[k for k in sg.ARRAY_KEYS if k not in npz.files]}")
        for k in sg.ARRAY_KEYS:
            arr = npz[k]
            if arr.shape != (tg.N_LEADS, tg.N_START_MONTHS, N_YEARS) or arr.dtype != np.float64 or not bool(np.isfinite(arr).all()):
                raise ValueError(f"grid.npz[{k}] must be finite float64 (23, 12, 34)")
            out[k] = np.array(arr, dtype=np.float64, copy=True)
    if np.any(out["truth"][np.ix_([L - 1 for L in LEADS], [M - 1 for M in MONTHS])].std(axis=-1) <= TINY):
        raise ValueError("grid.npz truth has zero variance on scored leads")
    return out, digest


def read_predictions(path: Path) -> Dict[str, np.ndarray]:
    """Read predictions.csv (header year,truth,pre,post; 34 ascending years 1984..2017)."""
    hdr = list(lc.PREDICTIONS_HEADER)
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != hdr or len(rows) != N_YEARS + 1 or any(len(r) != len(hdr) for r in rows[1:]):
        raise ValueError(f"predictions.csv must have header {','.join(hdr)} and {N_YEARS} complete rows")
    if [int(r[0]) for r in rows[1:]] != list(YEARS):
        raise ValueError(f"predictions.csv years must be {YEARS[0]}..{YEARS[-1]} ascending")
    out = {name: np.array([float(r[j]) for r in rows[1:]], dtype=np.float64) for j, name in enumerate(hdr[1:], 1)}
    if any(not bool(np.isfinite(a).all()) for a in out.values()):
        raise ValueError("non-finite value in predictions.csv")
    return out


def load_pretrain_curves(
    path: Path, pc_meta: Mapping[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Deep-validate pretrain_curves.npz and cross-check against run.json['pretrain_curves']."""
    if pc_meta.get("file") != lc.CURVES_FILENAME or not sg._int_list(pc_meta.get("epochs"), list(CURVE_EPOCHS)):
        raise ValueError("pretrain_curves file/epochs mismatch")
    for k, want in (("soda_n", SODA_N), ("cmip5_subset_n", CMIP5_SUBSET_N), ("cmip5_monitor_per_member", CMIP5_PER_MEMBER)):
        if not (sg._is_int(pc_meta.get(k)) and pc_meta[k] == want):
            raise ValueError(f"pretrain_curves.{k} mismatch")

    with np.load(str(path), allow_pickle=False) as npz:
        if set(npz.files) != CURVE_KEYS:
            raise ValueError(f"pretrain_curves.npz keys mismatch: {sorted(npz.files)}")
        a = {k: npz[k] for k in CURVE_KEYS}
        for k, exp in (("epochs", EXPECTED_EPOCHS_ARR), ("soda_rows", EXPECTED_SODA_ROWS), ("cmip5_rows", EXPECTED_CMIP5_ROWS)):
            if a[k].dtype != np.int32 or a[k].shape != exp.shape or not np.array_equal(a[k], exp):
                raise ValueError(f"pretrain_curves.npz {k} mismatch")
        for k, shp in (("soda_truth", (SODA_N,)), ("soda_pred", (len(CURVE_EPOCHS), SODA_N)),
                       ("cmip5_truth", (CMIP5_SUBSET_N,)), ("cmip5_pred", (len(CURVE_EPOCHS), CMIP5_SUBSET_N))):
            if a[k].dtype != np.float32 or a[k].shape != shp or not bool(np.isfinite(a[k]).all()):
                raise ValueError(f"pretrain_curves.npz {k} must be finite float32 {shp}")
        st, sp = a["soda_truth"].astype(np.float64), a["soda_pred"].astype(np.float64)
        ct, cp = a["cmip5_truth"].astype(np.float64), a["cmip5_pred"].astype(np.float64)

    max_diff = 0.0
    for prefix, pred_arr, truth_arr in (("soda", sp, st), ("cmip5_subset", cp, ct)):
        calc = compute_metrics(pred_arr, np.broadcast_to(truth_arr, pred_arr.shape))
        for mname in ("mse", "rmse", "r"):
            key, vals = f"{prefix}_{mname}", pc_meta.get(f"{prefix}_{mname}")
            if not isinstance(vals, list) or len(vals) != len(CURVE_EPOCHS):
                raise ValueError(f"pretrain_curves.{key} must have length {len(CURVE_EPOCHS)}")
            for j, (got, exp) in enumerate(zip(vals, calc[mname])):
                exp_f = float(exp)
                if mname == "r" and math.isnan(exp_f):
                    if got is not None:
                        raise ValueError(f"pretrain_curves.{key}[{j}] expected null for undefined r")
                elif not sg._is_num(got) or abs(float(got) - exp_f) > CURVE_METRIC_TOL:
                    raise ValueError(f"pretrain_curves.{key}[{j}] disagrees with npz")
                else:
                    max_diff = max(max_diff, abs(float(got) - exp_f))
    return st, sp, ct, cp, max_diff


def check_listing(runs_root: Path) -> None:
    """Validate exact variant dirs under runs_root and exact task dirs under each variant."""
    if not runs_root.is_dir():
        raise FileNotFoundError("runs-root is not a directory")
    have_top = {p.name for p in runs_root.iterdir() if not (p.name in IGNORED_DIRS and p.is_dir())}
    if have_top != set(VARIANTS):
        raise ValueError(f"runs-root mismatch: missing={sorted(set(VARIANTS) - have_top)}, extra={sorted(have_top - set(VARIANTS))}")
    want_tasks = {sg.run_name(L, M, S) for L in LEADS for M in MONTHS for S in SEEDS}
    for v in VARIANTS:
        vdir = runs_root / v
        if not vdir.is_dir():
            raise ValueError(f"{v} is not a directory")
        have_tasks = {p.name for p in vdir.iterdir()}
        if have_tasks != want_tasks or any(not (vdir / name).is_dir() for name in want_tasks):
            raise ValueError(f"{v}: task dir mismatch ({len(want_tasks - have_tasks)} missing, {len(have_tasks - want_tasks)} unexpected)")


def _track_month_truth(bounds: Dict[int, List[np.ndarray]], month: int, arr: np.ndarray, tag: str, label: str) -> None:
    if month not in bounds:
        bounds[month] = [arr.copy(), arr.copy()]
        return
    np.minimum(bounds[month][0], arr, out=bounds[month][0])
    np.maximum(bounds[month][1], arr, out=bounds[month][1])
    if float(np.max(bounds[month][1] - bounds[month][0])) > TRUTH_TOL:
        raise ValueError(f"{tag}: {label} inconsistent for month {month}")


def load_all(
    runs_root: Path, grid_path: Path, repo_root: Path = ROOT, allow_code_hash_drift: bool = False
) -> Dict[str, Any]:
    """Validate all tasks, grid.npz, fno_tf parity, and pretrain_curves.npz."""
    runs_root = Path(runs_root)
    check_listing(runs_root)
    grid, grid_sha256 = load_grid_npz(grid_path)

    n_v, n_l, n_m, n_s, n_ep = len(VARIANTS), len(LEADS), len(MONTHS), len(SEEDS), len(CURVE_EPOCHS)
    lead_idx, month_idx = [L - 1 for L in LEADS], [M - 1 for M in MONTHS]
    v_pos, l_pos = {v: i for i, v in enumerate(VARIANTS)}, {L: i for i, L in enumerate(LEADS)}
    m_pos, s_pos = {M: i for i, M in enumerate(MONTHS)}, {S: i for i, S in enumerate(SEEDS)}

    truth = grid["truth"][np.ix_(lead_idx, month_idx)]
    seed_preds = {s: np.full((n_v, n_l, n_m, n_s, N_YEARS), np.nan) for s in STAGES}
    soda_sum, cmip5_sum = np.zeros((n_v, n_l, n_m, n_ep, SODA_N)), np.zeros((n_v, n_l, n_m, n_ep, CMIP5_SUBSET_N))
    soda_truth, cmip5_truth = np.full((n_l, n_m, SODA_N), np.nan), np.full((n_l, n_m, CMIP5_SUBSET_N), np.nan)
    soda_bounds, cmip5_bounds, cell_truth, codes, fingerprint = {}, {}, {}, {}, []
    max_truth_dev = max_curve_json_diff = 0.0

    tasks = expected_tasks()
    for v, L, M, S, tid, name in tasks:
        rd, tag = runs_root / v / name, f"{v}/{name}"
        if (rd / "failed.json").exists() or (rd / "failed.json").is_symlink():
            raise ValueError(f"{tag}: failed.json present")
        if not (rd / "run.json").is_file():
            raise ValueError(f"{tag}: run.json missing")
        try:
            info = sg._load_json_strict(rd / "run.json")
            validate_manifest(info, v, L, M, S, tid)
            for fname in TASK_ARTIFACTS:
                if not (rd / fname).is_file() or (rd / fname).stat().st_size <= 0:
                    raise ValueError(f"missing or empty {fname}")
            pred = read_predictions(rd / "predictions.csv")
            st, sp, ct, cp, jdiff = load_pretrain_curves(rd / lc.CURVES_FILENAME, info["pretrain_curves"])
        except (ValueError, OSError, EOFError) as exc:
            raise ValueError(f"{tag}: {exc}") from exc

        vi, li, mi, si = v_pos[v], l_pos[L], m_pos[M], s_pos[S]
        dev = float(np.max(np.abs(pred["truth"] - truth[li, mi])))
        if not dev <= TRUTH_TOL:
            raise ValueError(f"{tag}: truth differs from grid.npz by {dev:.3g}")
        if not np.array_equal(cell_truth.setdefault((L, M), pred["truth"]), pred["truth"]):
            raise ValueError(f"{tag}: truth differs across variants/seeds in cell (L={L}, M={M})")
        max_truth_dev, max_curve_json_diff = max(max_truth_dev, dev), max(max_curve_json_diff, jdiff)
        for s in STAGES:
            seed_preds[s][vi, li, mi, si] = pred[s]
        soda_sum[vi, li, mi] += sp
        cmip5_sum[vi, li, mi] += cp
        if np.isnan(soda_truth[li, mi, 0]):
            soda_truth[li, mi], cmip5_truth[li, mi] = st, ct
        _track_month_truth(soda_bounds, M, st, tag, "soda_truth")
        _track_month_truth(cmip5_bounds, M, ct, tag, "cmip5_truth")
        codes[json.dumps(info["code_sha256"], sort_keys=True)] = info["code_sha256"]
        fingerprint.append((v, name, sg._sha(rd / "run.json"), sg._sha(rd / "predictions.csv"), sg._sha(rd / lc.CURVES_FILENAME)))

    if len(codes) != 1:
        raise ValueError(f"code_sha256 is not identical across tasks ({len(codes)} variants)")
    code, on_disk = next(iter(codes.values())), lc.compute_code_sha256(Path(repo_root))
    drift = code != on_disk
    if drift and not allow_code_hash_drift:
        raise ValueError(f"recorded code_sha256 differs from disk ({', '.join(sorted(k for k in code if code[k] != on_disk[k]))})")
    fp = hashlib.sha256()
    for item in sorted(fingerprint):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))

    mean_preds = {s: seed_preds[s].mean(axis=3) for s in STAGES}
    fno_idx = v_pos["fno_tf"]
    diffs = {s: float(np.max(np.abs(mean_preds[s][fno_idx] - grid[s][np.ix_(lead_idx, month_idx)]))) for s in STAGES}
    if any(not (math.isfinite(d) and d <= PARITY_TOL) for d in diffs.values()):
        raise ValueError(f"fno_tf parity violation vs grid.npz: pre={diffs['pre']:.3e}, post={diffs['post']:.3e}, tol={PARITY_TOL:.1e}")
    methods = {
        m_name: ((np.zeros_like(truth) if v == "zero" else grid[v][np.ix_(lead_idx, month_idx)])
                 if s == "baseline" else mean_preds[s][v_pos[v]])
        for m_name, v, s in METHOD_SPECS
    }
    return {
        "truth": truth, "methods": methods, "seed_preds": seed_preds,
        "soda_truth": soda_truth, "soda_pred": soda_sum / float(n_s),
        "cmip5_truth": cmip5_truth, "cmip5_pred": cmip5_sum / float(n_s),
        "parity": {"max_pre_abs_diff": diffs["pre"], "max_post_abs_diff": diffs["post"],
                   "max_abs_diff": max(diffs.values()), "tol": PARITY_TOL, "passed": True},
        "audit_base": {
            "n_tasks": len(tasks), "n_variants": n_v, "n_leads": n_l, "n_months": n_m, "n_cells": n_l * n_m,
            "n_seeds": n_s, "variants": list(VARIANTS), "leads": list(LEADS),
            "long_leads": [L for L in LEADS if L in LONG_LEADS], "months": list(MONTHS), "seeds": list(SEEDS),
            "expected_parameters": dict(EXPECTED_PARAMETERS),
            "code_sha256": {k.replace("/", "__"): val for k, val in code.items()},
            "code_sha256_on_disk": {k.replace("/", "__"): val for k, val in on_disk.items()},
            "code_sha256_key_note": "slash replaced by double underscore for path-free audit",
            "code_hash_drift": drift, "allow_code_hash_drift": bool(allow_code_hash_drift),
            "unique_code_sha256_variants": len(codes), "grid_sha256": grid_sha256,
            "input_fingerprint": fp.hexdigest(),
            "input_fingerprint_spec": "sha256 over sorted (variant, run_dir, sha256 run.json, sha256 predictions.csv, sha256 pretrain_curves.npz), NUL-joined, newline-terminated",
            "max_truth_dev_vs_grid": max_truth_dev, "truth_tol": TRUTH_TOL,
            "pretrain_curves_audit": {
                "epochs": list(CURVE_EPOCHS), "soda_n": SODA_N, "cmip5_subset_n": CMIP5_SUBSET_N,
                "cmip5_monitor_per_member": CMIP5_PER_MEMBER,
                "max_soda_truth_dev": max(float(np.max(soda_bounds[M][1] - soda_bounds[M][0])) for M in MONTHS),
                "max_cmip5_truth_dev": max(float(np.max(cmip5_bounds[M][1] - cmip5_bounds[M][0])) for M in MONTHS),
                "truth_tol": TRUTH_TOL, "max_json_metric_diff": max_curve_json_diff, "json_metric_tol": CURVE_METRIC_TOL,
            },
        },
    }


def _boot_diff_stats(
    pt_rm_a: np.ndarray, pt_rm_b: np.ndarray, pt_r_a: np.ndarray, pt_r_b: np.ndarray,
    ba: Tuple[np.ndarray, np.ndarray], bb: Tuple[np.ndarray, np.ndarray], c_idx: List[int],
) -> List[float]:
    dm = float(pt_rm_a.mean() - pt_rm_b.mean())
    ml, mh = sg._ci((ba[1][:, c_idx] - bb[1][:, c_idx]).mean(axis=1))
    dr, rl, rh = _r_interval(float(pt_r_a.mean() - pt_r_b.mean()), (ba[0][:, c_idx] - bb[0][:, c_idx]).mean(axis=1))
    return [dm, ml, mh, dr, rl, rh]


def _build_all_tables(data: Dict[str, Any], draws: int, seed: int) -> Tuple[Dict[str, str], Dict[str, Any]]:
    truth, methods, seed_preds = data["truth"], data["methods"], data["seed_preds"]
    n_l, n_m = len(LEADS), len(MONTHS)
    n_cells, scopes = n_l * n_m, scope_defs()

    method_m = {name: compute_metrics(methods[name], truth) for name, _, _ in METHOD_SPECS}
    cells_rows = [[L, M, SEASONS[M - 1], m_name, v, s, N_YEARS] + [method_m[m_name][c][li, mi] for c in METRIC_COLS]
                  for li, L in enumerate(LEADS) for mi, M in enumerate(MONTHS) for m_name, v, s in METHOD_SPECS]
    summary_rows = [[sname, m_name, v, s, len(l_idx) * n_m, N_YEARS] + [method_m[m_name][c][l_idx, :].mean() for c in METRIC_COLS]
                    for sname, l_idx in scopes for m_name, v, s in METHOD_SPECS]

    truth_seed = np.broadcast_to(truth[:, :, None, :], (n_l, n_m, len(SEEDS), N_YEARS))
    seed_undef, seeds_rows = {}, []
    for vi, v in enumerate(VARIANTS):
        for s in STAGES:
            sm = compute_metrics(seed_preds[s][vi], truth_seed)
            seed_undef[f"{v}_{s}"] = int(np.isnan(sm["r"]).sum())
            seeds_rows.extend([v, s, sd, sname, len(l_idx) * n_m, N_YEARS] + [sm[c][l_idx, :, si].mean() for c in METRIC_COLS]
                              for si, sd in enumerate(SEEDS) for sname, l_idx in scopes)

    ep8_idx, ep24_idx = CURVE_EPOCHS.index(SODA_DRIFT_EPOCH_B), CURVE_EPOCHS.index(SODA_DRIFT_EPOCH_A)
    curves_rows, curves_undef, soda_cell_m = [], {}, {}
    for ds_name, pred_all, truth_all, n_samp in (("cmip5_subset", data["cmip5_pred"], data["cmip5_truth"], CMIP5_SUBSET_N),
                                                 ("soda", data["soda_pred"], data["soda_truth"], SODA_N)):
        t_bcast = np.broadcast_to(truth_all[:, :, None, :], pred_all.shape[1:])
        curves_undef[ds_name] = {}
        for vi, v in enumerate(VARIANTS):
            cm = compute_metrics(pred_all[vi], t_bcast)
            curves_undef[ds_name][v] = int(np.isnan(cm["r"]).sum())
            if ds_name == "soda":
                soda_cell_m[v] = cm
            for ei, ep in enumerate(CURVE_EPOCHS):
                for sname, l_idx in scopes:
                    r_v, rm_v, ms_v = (float(cm[k][l_idx, :, ei].mean()) for k in ("r", "rmse", "mse"))
                    curves_rows.append([ds_name, v, ep, sname, len(l_idx) * n_m, n_samp, r_v, rm_v, ms_v,
                                        rm_v - float(cm["rmse"][l_idx, :, ep8_idx].mean()),
                                        r_v - float(cm["r"][l_idx, :, ep8_idx].mean())])

    scope_cells = [(sn, li, [i * n_m + j for i in li for j in range(n_m)]) for sn, li in scopes]
    g_idx = sg.block_indices(N_YEARS, PRIMARY_BLOCK, draws, seed)
    g_W, truth_2d = bootstrap_weights(g_idx, N_YEARS), truth.reshape(n_cells, N_YEARS)
    boot_g = {m: boot_metrics_moments(methods[m].reshape(n_cells, N_YEARS), truth_2d, g_W, g_idx)
              for m in sorted({m for pair in PAIRED_COMPARISONS for m in pair})}
    paired_rows = [
        [sn, a, b, len(ci), N_YEARS, PRIMARY_BLOCK, draws] + _boot_diff_stats(
            method_m[a]["rmse"][li, :], method_m[b]["rmse"][li, :],
            method_m[a]["r"][li, :], method_m[b]["r"][li, :], boot_g[a], boot_g[b], ci)
        for sn, li, ci in scope_cells for a, b in PAIRED_COMPARISONS
    ]

    s_idx = sg.block_indices(SODA_N, PRIMARY_BLOCK, draws, seed)
    s_W, s_truth_2d = bootstrap_weights(s_idx, SODA_N), data["soda_truth"].reshape(n_cells, SODA_N)
    soda_drift_rows = []
    for vi, v in enumerate(VARIANTS):
        ba = boot_metrics_moments(data["soda_pred"][vi, :, :, ep24_idx, :].reshape(n_cells, SODA_N), s_truth_2d, s_W, s_idx)
        bb = boot_metrics_moments(data["soda_pred"][vi, :, :, ep8_idx, :].reshape(n_cells, SODA_N), s_truth_2d, s_W, s_idx)
        cm = soda_cell_m[v]
        soda_drift_rows.extend(
            [sn, v, SODA_DRIFT_EPOCH_A, SODA_DRIFT_EPOCH_B, len(ci), SODA_N, PRIMARY_BLOCK, draws]
            + _boot_diff_stats(cm["rmse"][li, :, ep24_idx], cm["rmse"][li, :, ep8_idx],
                               cm["r"][li, :, ep24_idx], cm["r"][li, :, ep8_idx], ba, bb, ci)
            for sn, li, ci in scope_cells
        )

    csv_files = {
        "cells.csv": sg._csv_text(CELLS_HEADER, cells_rows), "summary.csv": sg._csv_text(SUMMARY_HEADER, summary_rows),
        "seeds.csv": sg._csv_text(SEEDS_HEADER, seeds_rows), "curves.csv": sg._csv_text(CURVES_HEADER, curves_rows),
        "paired.csv": sg._csv_text(PAIRED_HEADER, paired_rows), "soda_drift.csv": sg._csv_text(SODA_DRIFT_HEADER, soda_drift_rows),
    }
    audit = dict(
        data["audit_base"], script_version=SCRIPT_VERSION, script_sha256=sg._sha(Path(__file__)),
        schema_version=lc.SCHEMA_VERSION, versions={"python": platform.python_version(), "numpy": str(np.__version__)},
        methods=[m[0] for m in METHOD_SPECS], scopes=[s[0] for s in scopes],
        n_years=N_YEARS, first_year=YEARS[0], last_year=YEARS[-1], fno_tf_parity=data["parity"],
        undefined_r_counts={
            "godas_cells": {m[0]: int(np.isnan(method_m[m[0]]["r"]).sum()) for m in METHOD_SPECS},
            "godas_seed_cells": seed_undef, "curves_cells": curves_undef,
        },
        bootstrap={
            "generator": "numpy.random.RandomState([seed, block_years])", "seed": int(seed), "draws": int(draws),
            "block_years": PRIMARY_BLOCK, "godas_n_years": N_YEARS, "soda_n_years": SODA_N,
            "soda_drift_epochs": [SODA_DRIFT_EPOCH_A, SODA_DRIFT_EPOCH_B],
            "ci": "percentile 2.5 and 97.5 (linear)", "pairs": [[a, b] for a, b in PAIRED_COMPARISONS],
        },
        rows={k: len(v.splitlines()) - 1 for k, v in csv_files.items()},
    )
    return csv_files, audit


def run_scoring(
    runs_root: Path, grid_path: Path, out: Path, draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED, repo_root: Path = ROOT, allow_code_hash_drift: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Validate, score, and publish atomically into brand-new directory `out`."""
    if not sg._is_int(draws) or draws < 1:
        raise ValueError(f"draws must be a positive integer, got {draws!r}")
    if not sg._is_int(seed) or not (0 <= seed < 2 ** 32):
        raise ValueError(f"seed must be in 0..2^32-1, got {seed!r}")
    out_dir = sg.ensure_unarchived(Path(out))
    partial = out_dir.with_name(out_dir.name + ".partial")
    if out_dir.exists() or partial.exists():
        raise FileExistsError("output or .partial directory already exists; never overwritten")

    data = load_all(runs_root, grid_path, repo_root=repo_root, allow_code_hash_drift=allow_code_hash_drift)
    csv_files, audit = _build_all_tables(data, draws=draws, seed=seed)
    sg.check_json_clean(audit)
    audit_text = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n"

    tmp = sg.new_directory(partial)
    try:
        for name, text in list(csv_files.items()) + [("audit.json", audit_text)]:
            with (tmp / name).open("x", encoding="utf-8", newline="") as fh:
                fh.write(text)
        if out_dir.exists():
            raise FileExistsError("output directory appeared during scoring")
        os.rename(str(tmp), str(out_dir))
    except BaseException:
        shutil.rmtree(str(tmp), ignore_errors=True)
        raise
    return out_dir, audit


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs-root", type=Path, default=Path("runs/controls-v1"))
    ap.add_argument("--grid", type=Path, default=Path("runs/lead-scores-v1/grid.npz"))
    ap.add_argument("--out", type=Path, default=Path("runs/controls-scores-v1"))
    ap.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--allow-code-hash-drift", action="store_true", help="allow recorded code_sha256 != disk")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    out_dir, audit = run_scoring(a.runs_root, a.grid, a.out, a.draws, a.seed, allow_code_hash_drift=a.allow_code_hash_drift)
    p = audit["fno_tf_parity"]
    print(f"fno_tf parity max_abs_diff={p['max_abs_diff']:.3e} (pre={p['max_pre_abs_diff']:.3e}, "
          f"post={p['max_post_abs_diff']:.3e}, tol={p['tol']:.1e}); wrote {len(os.listdir(str(out_dir)))} files to {out_dir.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
