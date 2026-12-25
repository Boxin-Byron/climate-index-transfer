"""Score the 9-variant x 3-seed multi-horizon (L=2..23) Nino3.4 experiment.

Validates 27 frozen runs (train_horizon.py, horizon_v1) and grid.npz baselines,
averages 3 seeds before ensemble scoring, computes Murphy MSE decompositions,
cell-then-average summaries, single-seed tables, chunked moment-matrix circular
block bootstrap CIs, simultaneous 95% bands, and LOYO extrema.
Python 3.9 compatible; stdlib-only top-level imports (lazy numpy import).
"""
import argparse, csv, hashlib, io, json, math, os, re, shutil, sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_VERSION, SCHEMA_VERSION = "horizon_score_v1", "horizon_v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = ("blind", "shared", "local", "state", "both", "ro", "xro", "shrink", "linear")
SEEDS: Tuple[int, ...] = (42, 43, 44)
DISTILL_VARIANTS: Tuple[str, ...] = ("ro", "xro", "linear", "shrink")
PHYSICS_VARIANTS: Tuple[str, ...] = ("ro", "xro", "linear")
_FMAP = {"blind": (False, False, False), "shared": (False, False, True),
         "local": (True, False, True), "state": (False, True, True)}
VARIANT_FLAGS: Dict[str, Dict[str, bool]] = {v: dict(zip(("local", "state", "season"), _FMAP.get(v, (True, True, True)))) for v in VARIANTS}
IGNORED_TOP_DIRS, N_LEADS, N_SEASONS = ("smoke", "logs"), 22, 12
LEADS, MONTHS = tuple(range(2, 24)), tuple(range(1, 13))
SEASONS_3 = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
SEASON_LABELS = SEASONS_3 + ("ALL",)
N_GODAS_YEARS, GODAS_FIRST_YEAR, N_SODA_YEARS, SODA_FIRST_YEAR = 34, 1984, 23, 1950
BANDS: Tuple[Tuple[str, slice], ...] = (("2-6", slice(0, 5)), ("7-12", slice(5, 11)), ("13-18", slice(11, 17)),
                                        ("19-23", slice(17, 22)), ("13-23", slice(11, 22)), ("2-23", slice(0, 22)))
MAIN_BAND, PRE_EPOCHS, FT_EPOCHS = "13-23", 24, 10
EXP_HYPER_INTS = {"pre_epochs": 24, "ft_epochs": 10, "pre_batch_size": 128, "ft_batch_size": 20, "threads": 1}
EXP_HYPER_FLOATS = {"pre_lr": 0.002, "ft_lr": 0.0005, "weight_decay": 0.0001, "grad_clip": 1.0}
EXP_SPLITS = {"cmip": [0, 141], "soda_dev_train": [0, 74], "soda_dev_val": [77, 100], "soda_post_train": [0, 100], "godas_eval": [2, 36]}
EXP_SAMPLES = {"cmip_members": 21, "pre_issues": 35973, "pre_valid_targets": 781704, "dev_issues": 909,
               "dev_valid_targets": 19536, "post_issues": 1221, "post_valid_targets": 26400, "dev_val_issues": 297,
               "dev_val_valid_targets": 6072, "godas_issues": 429, "godas_valid_targets": 8976}
EXP_PHYS_SAMPLES = {"cmip_phys_months": 1716, "soda_dev_phys_months": 912, "soda_post_phys_months": 1224}
EXP_WEIGHTS = {"pre": "pre.pt", "dev": "dev.pt", "post": "post.pt"}
EXP_OUTPUTS = {"dev": "dev.npz", "godas": "godas.npz"}
ELAPSED_KEYS = ("pre", "dev", "post", "dev_eval", "godas_eval", "total")
REQUIRED_CODE_FILES = ("train_horizon.py", "horizon_data.py", "horizon.py", "recharge.py")
GRID_REQUIRED_KEYS = ("truth", "pre", "post", "ham", "persistence")
TRUTH_TOL, TINY = 1e-6, 1e-12
BOOTSTRAP_SEED, DEFAULT_DRAWS, DEFAULT_CHUNK = 20261225, 10000, 500
PRIMARY_BLOCKS, PAIRED_BLOCK, MAX_CSV_BYTES = (3, 2, 5), 3, 1850000
METRIC_COLS = ("r", "rmse", "bias", "mae", "sd_ratio", "obs_sd", "pred_sd",
               "murphy_bias", "murphy_scale", "murphy_unexplained")
NAN_METRIC_COLS = ("r", "murphy_scale", "murphy_unexplained")
GODAS_METHODS = (tuple((v, "pre") for v in VARIANTS) + tuple((v, "post") for v in VARIANTS)
                 + (("old", "post"), ("old_pre", "pre"), ("ham", "ref"), ("persistence", "ref")))
SODA_METHODS = tuple((v, "pre") for v in VARIANTS) + tuple((v, "dev") for v in VARIANTS)
PRIMARY_GODAS_PAIRS = (("xro", "post", "old", "post"), ("xro", "post", "ham", "ref"), ("xro", "post", "both", "post"))
PRIMARY_SODA_PAIR = ("xro", "dev", "both", "dev")
_POST_PAIRS = (
    ("xro", "old"), ("xro", "ham"), ("xro", "both"), ("xro", "shrink"), ("xro", "ro"), ("xro", "linear"),
    ("shared", "blind"), ("shared", "old"), ("shared", "ham"), ("local", "shared"), ("state", "shared"),
    ("both", "shared"), ("both", "local"), ("both", "state"), ("both", "old"), ("both", "ham"),
    ("xro", "shared"), ("old", "ham"),
)
GODAS_PAIRED = (tuple((a, "post", b, "ref" if b == "ham" else "post") for a, b in _POST_PAIRS)
                + (("xro", "post", "xro", "pre"), ("both", "post", "both", "pre")))
SODA_PAIRED = tuple((a, "dev" if ast == "post" else ast, b, "dev" if bst == "post" else bst)
                    for a, ast, b, bst in GODAS_PAIRED if a not in ("old", "ham") and b not in ("old", "ham"))
CELLS_HEADER = ("dataset", "lead", "month", "season", "method", "stage", "n_years", *METRIC_COLS)
LEADS_HEADER = ("dataset", "lead", "season", "method", "stage", "cells", "n_years", *METRIC_COLS)
BANDS_HEADER = ("dataset", "band", "season", "method", "stage", "cells", "n_years", *METRIC_COLS)
MEMBER_BANDS_HEADER = ("dataset", "band", "season", "variant", "stage", "seed", "cells", "n_years", *METRIC_COLS)
MEMBER_LEADS_HEADER = ("dataset", "lead", "season", "variant", "stage", "seed", "cells", "n_years", *METRIC_COLS)
PRIMARY_HEADER = ("dataset", "band", "season", "metric", "a", "a_stage", "b", "b_stage", "block_years",
                  "draws", "n_years", "cells", "delta", "ci_low", "ci_high", "sim_half_width",
                  "sim_low", "sim_high", "loyo_min", "loyo_min_year", "loyo_max", "loyo_max_year",
                  "seed42_delta", "seed43_delta", "seed44_delta")
PAIRED_HEADER = ("dataset", "band", "season", "a", "a_stage", "b", "b_stage", "block_years", "draws",
                 "n_years", "cells", "delta_r", "r_low", "r_high", "delta_rmse", "rmse_low",
                 "rmse_high", "loyo_rmse_min", "loyo_rmse_max")
_HEX64, _PATHLIKE = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"[A-Za-z]:[\\/]|[\\/]")

def _np() -> Any:
    import numpy as np
    return np

def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _close(v: Any, x: float) -> bool: return _is_num(v) and abs(float(v) - x) <= 1e-12
def _is_hex64(v: Any) -> bool: return isinstance(v, str) and bool(_HEX64.match(v))
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""): h.update(chunk)
    return h.hexdigest()
def _load_json_strict(path: Path) -> Any:
    def _bad(tok: str) -> None: raise ValueError(f"Non-finite JSON constant {tok!r} in {path.name}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad)
def expected_lambda_schedule(variant: str, stage: str, epochs: int) -> List[float]:
    if variant not in DISTILL_VARIANTS: return [0.0] * epochs
    return [0.5] * epochs if stage == "pre" else [max(0.0, 0.5 - 0.125 * i) for i in range(epochs)]
def check_json_clean(obj: Any, max_list: int = 22) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items(): check_json_clean(k, max_list); check_json_clean(v, max_list)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > max_list: raise ValueError(f"List length {len(obj)} exceeds audit limit {max_list}")
        for v in obj: check_json_clean(v, max_list)
    elif isinstance(obj, str) and _PATHLIKE.search(obj):
        raise ValueError("Path-like string detected in audit output")

# ------------------------------------------------------------ validation ---
def check_runs_listing(runs_root: Path) -> None:
    root = Path(runs_root)
    if not root.is_dir(): raise FileNotFoundError(f"runs-root is not a directory: {root}")
    want_v = set(VARIANTS)
    have_v = {p.name for p in root.iterdir() if not (p.name in IGNORED_TOP_DIRS and p.is_dir())}
    if have_v != want_v:
        raise ValueError(f"variant dir mismatch: missing={sorted(want_v - have_v)}, extra={sorted(have_v - want_v)}")
    want_s = {f"S{s}" for s in SEEDS}
    for v in VARIANTS:
        vdir = root / v
        if not vdir.is_dir(): raise ValueError(f"Variant entry is not a directory: {v}")
        have_s = {p.name for p in vdir.iterdir()}
        if have_s != want_s or any(not (vdir / sd).is_dir() for sd in want_s):
            raise ValueError(f"{v}: seed dir mismatch: missing={sorted(want_s - have_s)}, extra={sorted(have_s - want_s)}")

def validate_run_json(info: Any, variant: str, seed: int) -> None:
    if not isinstance(info, dict): raise ValueError("run.json must be a JSON object")
    err: List[str] = []
    def req(cond: bool, msg: str) -> None:
        if not cond: err.append(msg)

    mf, hp, samp = info.get("model_flags"), info.get("hyperparams"), info.get("samples")
    el, es, sha, pr = info.get("epoch_losses"), info.get("elapsed_seconds"), info.get("sha256"), info.get("save_before_eval_proof")
    req(info.get("schema_version") == SCHEMA_VERSION, "schema_version mismatch")
    req(info.get("status") == "completed" and info.get("smoke") is False, "status/smoke invalid")
    req(info.get("variant") == variant and _is_int(info.get("seed")) and info.get("seed") == seed, "variant/seed mismatch")
    req(isinstance(mf, dict) and mf == VARIANT_FLAGS[variant] and all(type(v) is bool for v in mf.values()), "model_flags mismatch")
    req(info.get("distill_mode") == (variant if variant in DISTILL_VARIANTS else None), "distill_mode mismatch")
    req(_is_int(info.get("parameters")) and info["parameters"] > 0, "parameters must be positive int")
    exp_ls = {s: expected_lambda_schedule(variant, s, PRE_EPOCHS if s == "pre" else FT_EPOCHS) for s in ("pre", "dev", "post")}
    req(isinstance(hp, dict) and all(_is_int(hp.get(k)) and hp[k] == w for k, w in EXP_HYPER_INTS.items())
        and all(_close(hp.get(k), w) for k, w in EXP_HYPER_FLOATS.items()) and hp.get("deterministic") is True,
        "hyperparams scalar mismatch")
    ls, sp = (hp.get("lambda_schedule"), hp.get("splits")) if isinstance(hp, dict) else (None, None)
    req(isinstance(ls, dict) and set(ls) == set(exp_ls)
        and all(isinstance(ls[s], list) and len(ls[s]) == len(w) and all(_close(a, b) for a, b in zip(ls[s], w))
                for s, w in exp_ls.items()), "lambda_schedule mismatch")
    req(isinstance(sp, dict) and set(sp) == set(EXP_SPLITS)
        and all(isinstance(sp[k], list) and len(sp[k]) == 2 and all(_is_int(x) for x in sp[k]) and sp[k] == w
                for k, w in EXP_SPLITS.items()), "splits mismatch")
    exp_samp = dict(EXP_SAMPLES, **{k: (w if variant in PHYSICS_VARIANTS else None) for k, w in EXP_PHYS_SAMPLES.items()})
    req(isinstance(samp, dict) and set(samp) == set(exp_samp)
        and all((samp[k] is None if w is None else (_is_int(samp[k]) and samp[k] == w))
                for k, w in exp_samp.items()), "samples mismatch")
    el_lens, is_distill = {"pre": PRE_EPOCHS, "dev": FT_EPOCHS, "post": FT_EPOCHS}, variant in DISTILL_VARIANTS
    req(isinstance(el, dict) and set(el) == set(el_lens)
        and all(isinstance(el[s], list) and len(el[s]) == n
                and all(isinstance(e, dict) and _is_num(e.get("loss")) and e["loss"] >= 0
                        and _is_num(e.get("obs_mse")) and e["obs_mse"] >= 0
                        and ("distill_mse" in e and ((_is_num(e["distill_mse"]) and e["distill_mse"] >= 0) if is_distill else (e["distill_mse"] is None)))
                        for e in el[s]) for s, n in el_lens.items()), "epoch_losses invalid")
    req(isinstance(es, dict) and set(es) == set(ELAPSED_KEYS) and all(_is_num(es[k]) and es[k] >= 0 for k in ELAPSED_KEYS), "elapsed_seconds invalid")
    req(info.get("weights") == EXP_WEIGHTS and info.get("outputs") == EXP_OUTPUTS, "weights/outputs manifest mismatch")
    csha, wsha, osha = (sha.get("code"), sha.get("weights"), sha.get("outputs")) if isinstance(sha, dict) else (None, None, None)
    req(isinstance(csha, dict) and set(REQUIRED_CODE_FILES).issubset(csha) and all(_is_hex64(v) for v in csha.values()), "sha256.code invalid")
    req(isinstance(wsha, dict) and set(wsha) == set(EXP_WEIGHTS.values()) and all(_is_hex64(v) for v in wsha.values()), "sha256.weights invalid")
    req(isinstance(osha, dict) and set(osha) == set(EXP_OUTPUTS.values()) and all(_is_hex64(v) for v in osha.values()), "sha256.outputs invalid")
    t0, t1, t2 = ((pr.get("weights_saved_at_monotonic"), pr.get("dev_eval_started_at_monotonic"),
                   pr.get("godas_opened_at_monotonic")) if isinstance(pr, dict) else (None, None, None))
    req(isinstance(pr, dict) and pr.get("weights_saved_before_eval") is True and pr.get("godas_opened") is True
        and pr.get("weights_unchanged_after_eval") is True
        and _is_num(t0) and _is_num(t1) and _is_num(t2) and t0 <= t1 <= t2
        and isinstance(wsha, dict) and pr.get("pre_eval_weight_sha256") == pr.get("post_eval_weight_sha256") == wsha,
        "save_before_eval_proof invalid")
    if err: raise ValueError("; ".join(err))

def load_npz_strict(path: Path, keys: Sequence[str], shape: Tuple[int, ...], exact_keys: bool = True) -> Dict[str, Any]:
    np, out = _np(), {}
    with np.load(str(path), allow_pickle=False) as z:
        have, want = set(z.files), set(keys)
        if (exact_keys and have != want) or (not exact_keys and not want.issubset(have)):
            raise ValueError(f"{path.name}: key mismatch (have={sorted(have)}, want={sorted(want)})")
        for k in keys:
            arr = z[k]
            if not np.issubdtype(arr.dtype, np.floating) or arr.shape != shape:
                raise ValueError(f"{path.name}[{k}]: bad dtype {arr.dtype} or shape {arr.shape}")
            f64 = np.asarray(arr, dtype=np.float64)
            if not bool(np.isfinite(f64).all()): raise ValueError(f"{path.name}[{k}]: non-finite values")
            out[k] = f64.copy()
    return out

def load_all(runs_root: Path, grid_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Validate all 27 runs and grid.npz; return (godas_data, soda_data, audit_meta)."""
    np, runs_root, grid_path = _np(), Path(runs_root), Path(grid_path)
    check_runs_listing(runs_root)
    if not grid_path.is_file() or grid_path.stat().st_size <= 0:
        raise FileNotFoundError(f"grid.npz missing or empty: {grid_path}")
    grid = load_npz_strict(grid_path, GRID_REQUIRED_KEYS, (23, N_SEASONS, N_GODAS_YEARS), exact_keys=False)
    grid_truth = grid["truth"][1:]
    if bool(np.any(grid_truth.std(axis=-1) <= TINY)):
        raise ValueError("grid.npz truth has zero-variance cell in leads 2..23")

    g_seeds = {(v, st): np.empty((len(SEEDS), N_LEADS, N_SEASONS, N_GODAS_YEARS), dtype=np.float64) for v in VARIANTS for st in ("pre", "post")}
    s_seeds = {(v, st): np.empty((len(SEEDS), N_LEADS, N_SEASONS, N_SODA_YEARS), dtype=np.float64) for v in VARIANTS for st in ("pre", "dev")}
    params_by_var, code_hashes, fp_items = {}, {}, []
    ref_soda, ref_godas, max_s_dev, max_g_dev, max_grid_dev = None, None, 0.0, 0.0, 0.0
    for v in VARIANTS:
        for si, seed in enumerate(SEEDS):
            tag, rdir = f"{v}/S{seed}", runs_root / v / f"S{seed}"
            rj = rdir / "run.json"
            if (rdir / "failed.json").exists() or not rj.is_file():
                raise ValueError(f"{tag}: failed.json present or run.json missing")
            try:
                info = _load_json_strict(rj)
                validate_run_json(info, v, seed)
                for lbl, smap in (("weight", info["sha256"]["weights"]), ("output", info["sha256"]["outputs"])):
                    for fn, want in smap.items():
                        p = rdir / fn
                        if not p.is_file() or p.stat().st_size <= 0 or _sha256_file(p) != want:
                            raise ValueError(f"{lbl} missing, empty, or sha256 mismatch: {fn}")
                dev_a = load_npz_strict(rdir / "dev.npz", ("truth", "pre", "dev"), (N_LEADS, N_SEASONS, N_SODA_YEARS))
                god_a = load_npz_strict(rdir / "godas.npz", ("truth", "pre", "post"), (N_LEADS, N_SEASONS, N_GODAS_YEARS))
            except (ValueError, OSError) as exc:
                raise ValueError(f"{tag}: {exc}") from exc

            p_cnt = int(info["parameters"])
            if params_by_var.setdefault(v, p_cnt) != p_cnt:
                raise ValueError(f"{tag}: parameter count {p_cnt} != {params_by_var[v]}")
            code_hashes[json.dumps(info["sha256"]["code"], sort_keys=True)] = info["sha256"]["code"]
            if bool(np.any(dev_a["truth"].std(axis=-1) <= TINY)) or bool(np.any(god_a["truth"].std(axis=-1) <= TINY)):
                raise ValueError(f"{tag}: zero-variance truth")
            ref_soda = dev_a["truth"].copy() if ref_soda is None else ref_soda
            ref_godas = god_a["truth"].copy() if ref_godas is None else ref_godas
            d_s, d_g = float(np.abs(dev_a["truth"] - ref_soda).max()), float(np.abs(god_a["truth"] - ref_godas).max())
            d_gr = float(np.abs(god_a["truth"] - grid_truth).max())
            if not (d_s <= TRUTH_TOL and d_g <= TRUTH_TOL and d_gr <= TRUTH_TOL):
                raise ValueError(f"{tag}: truth mismatch (soda={d_s:.3g}, godas={d_g:.3g}, grid={d_gr:.3g})")
            max_s_dev, max_g_dev, max_grid_dev = max(max_s_dev, d_s), max(max_g_dev, d_g), max(max_grid_dev, d_gr)
            g_seeds[(v, "pre")][si], g_seeds[(v, "post")][si] = god_a["pre"], god_a["post"]
            s_seeds[(v, "pre")][si], s_seeds[(v, "dev")][si] = dev_a["pre"], dev_a["dev"]
            fp_items.append((v, f"S{seed}", _sha256_file(rj), info["sha256"]["outputs"]["dev.npz"], info["sha256"]["outputs"]["godas.npz"]))

    if len(code_hashes) != 1:
        raise ValueError(f"sha256.code differs across runs ({len(code_hashes)} sets)")
    g_ens: Dict[Tuple[str, str], Any] = {k: arr.mean(axis=0) for k, arr in g_seeds.items()}
    for (name, st), gk in ((("old", "post"), "post"), (("old_pre", "pre"), "pre"), (("ham", "ref"), "ham"), (("persistence", "ref"), "persistence")):
        g_ens[(name, st)] = grid[gk][1:].copy()
    s_ens: Dict[Tuple[str, str], Any] = {k: arr.mean(axis=0) for k, arr in s_seeds.items()}
    fp = hashlib.sha256()
    for item in sorted(fp_items): fp.update(("\0".join(item) + "\n").encode("utf-8"))
    meta = {"n_variants": len(VARIANTS), "n_seeds": len(SEEDS), "n_runs": len(VARIANTS) * len(SEEDS),
            "variants": list(VARIANTS), "seeds": list(SEEDS), "parameters_by_variant": params_by_var,
            "code_sha256": next(iter(code_hashes.values())), "input_fingerprint": fp.hexdigest(),
            "grid_sha256": _sha256_file(grid_path), "max_soda_truth_dev": max_s_dev,
            "max_godas_truth_dev": max_g_dev, "max_godas_vs_grid_dev": max_grid_dev, "truth_tol": TRUTH_TOL}
    return {"truth": grid_truth.copy(), "ens": g_ens, "seeds": g_seeds}, {"truth": ref_soda, "ens": s_ens, "seeds": s_seeds}, meta

# ------------------------------------------------------ metrics & boot -----
def compute_metrics(pred: Any, truth: Any) -> Dict[str, Any]:
    """Per-cell metrics along last axis (float64, ddof=0) + Murphy 3-term MSE decomposition."""
    np = _np()
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    err = p - t
    bias, rmse, mae = err.mean(axis=-1), np.sqrt((err * err).mean(axis=-1)), np.abs(err).mean(axis=-1)
    pd, td = p - p.mean(axis=-1, keepdims=True), t - t.mean(axis=-1, keepdims=True)
    obs_var = (td * td).mean(axis=-1)
    pred_sd, obs_sd = np.sqrt((pd * pd).mean(axis=-1)), np.sqrt(obs_var)
    if bool(np.any(obs_sd <= TINY)): raise ValueError("zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(pred_sd > TINY, (pd * td).mean(axis=-1) / (pred_sd * obs_sd), np.nan)
        m_scale = np.where(np.isnan(r), np.nan, (pred_sd - r * obs_sd) ** 2)
        m_unexp = np.where(np.isnan(r), np.nan, obs_var * np.maximum(0.0, 1.0 - r * r))
    return {"r": r, "rmse": rmse, "bias": bias, "mae": mae, "sd_ratio": pred_sd / obs_sd,
            "obs_sd": obs_sd, "pred_sd": pred_sd, "murphy_bias": bias * bias,
            "murphy_scale": m_scale, "murphy_unexplained": m_unexp}

def block_indices(n: int, block: int, draws: int, seed: int) -> Any:
    """Synchronized circular block bootstrap year indices [draws, n] in [0, n)."""
    np = _np()
    if not all(_is_int(x) for x in (n, block, draws, seed)) or not (1 <= block <= n and draws >= 1 and 0 <= seed < 2 ** 32):
        raise ValueError("invalid bootstrap configuration")
    rng, n_blk = np.random.RandomState([seed, block]), -(-n // block)
    starts = rng.randint(0, n, size=(draws, n_blk))
    return ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(draws, n_blk * block)[:, :n].astype(np.intp)

def boot_band_stats(
    preds: Mapping[Any, Any], truth: Any, idx: Any, band_specs: Sequence[Tuple[str, slice]],
    chunk: int = DEFAULT_CHUNK, need_r: bool = True,
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Dict[str, Any]]]:
    """Chunked moment-matrix bootstrap for cell-then-average band RMSE and r."""
    np = _np()
    t_arr = np.asarray(truth, dtype=np.float64)
    n_s = int(t_arr.shape[1]) if t_arr.ndim == 3 else N_SEASONS
    t2 = t_arr.reshape(-1, t_arr.shape[-1])
    n, draws = int(t2.shape[1]), int(idx.shape[0])
    tc = t2 - t2.mean(axis=1, keepdims=True)
    tc2, f_sl = tc * tc, [(bn, slice(sl.start * n_s, sl.stop * n_s)) for bn, sl in band_specs]
    pre = {}
    for k, arr in preds.items():
        p2 = np.asarray(arr, dtype=np.float64).reshape(-1, n)
        pc = (p2 - p2.mean(axis=1, keepdims=True)) if need_r else None
        pre[k] = ((p2 - t2) ** 2, pc, pc * pc, pc * tc) if need_r else ((p2 - t2) ** 2,)
    out_rmse = {k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in f_sl} for k in preds}
    out_r = {k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in f_sl} for k in preds} if need_r else {}
    t_thr = TINY * TINY
    for a in range(0, draws, chunk):
        b = min(a + chunk, draws)
        sel, c = idx[a:b], min(chunk, draws - a)
        w = np.bincount((sel + (np.arange(c, dtype=np.intp) * n)[:, None]).ravel(), minlength=c * n).reshape(c, n) * (1.0 / n)
        m_t, m_tt = w @ tc.T, w @ tc2.T
        var_t = m_tt - m_t * m_t
        if bool(np.any(var_t <= np.maximum(t_thr, 1e-14 * m_tt))): raise ValueError("zero-variance truth in bootstrap resample")
        for k, tup in pre.items():
            rm = np.sqrt(np.maximum(0.0, w @ tup[0].T))
            for bn, sl in f_sl: out_rmse[k][bn][a:b] = rm[:, sl].mean(axis=1)
            if need_r:
                m_p, m_pp = w @ tup[1].T, w @ tup[2].T
                var_p, cov_pt = m_pp - m_p * m_p, (w @ tup[3].T) - m_p * m_t
                with np.errstate(invalid="ignore", divide="ignore"):
                    rc = np.where(var_p > np.maximum(t_thr, 1e-14 * m_pp), cov_pt / np.sqrt(var_p * var_t), np.nan)
                for bn, sl in f_sl: out_r[k][bn][a:b] = rc[:, sl].mean(axis=1)
    return out_r, out_rmse

def loyo_band_rmse(preds: Mapping[Any, Any], truth: Any, band_specs: Sequence[Tuple[str, slice]]) -> Dict[Any, Dict[str, Any]]:
    """Leave-one-year-out cell-then-average band RMSE via weight matrix W_loyo."""
    np = _np()
    t_arr = np.asarray(truth, dtype=np.float64)
    n_s = int(t_arr.shape[1]) if t_arr.ndim == 3 else N_SEASONS
    t2 = t_arr.reshape(-1, t_arr.shape[-1])
    n = int(t2.shape[1])
    w_loyo = (1.0 - np.eye(n, dtype=np.float64)) / float(n - 1)
    f_sl = [(bn, slice(sl.start * n_s, sl.stop * n_s)) for bn, sl in band_specs]
    return {k: {bn: rm[:, sl].mean(axis=1) for bn, sl in f_sl} for k, arr in preds.items()
            for rm in (np.sqrt(np.maximum(0.0, w_loyo @ ((np.asarray(arr, dtype=np.float64).reshape(-1, n) - t2) ** 2).T)),)}

# -------------------------------------------------------- table builders ---
def _mvals(m: Mapping[str, Any], idx: Any, ctx: str, mean: bool = True) -> List[float]:
    vals = [float(m[c][idx].mean() if mean else m[c][idx]) for c in METRIC_COLS]
    for col, v in zip(METRIC_COLS, vals):
        if (col not in NAN_METRIC_COLS and not math.isfinite(v)) or math.isinf(v):
            raise ValueError(f"Non-finite {col} in {ctx}")
    return vals

def _build_summary_tables(
    ds: str, n_yr: int, methods: Sequence[Tuple[str, str]], stages: Sequence[str],
    met: Mapping[Tuple[str, str], Dict[str, Any]], smet: Mapping[Tuple[str, str], Dict[str, Any]],
) -> Tuple[List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]]]:
    cells = [[ds, ld, m_num, SEASONS_3[k], meth, st, n_yr] + _mvals(met[(meth, st)], (li, k), f"{ds} L{ld} M{m_num} {meth}:{st}", False)
             for li, ld in enumerate(LEADS) for k, m_num in enumerate(MONTHS) for meth, st in methods]
    leads = [[ds, ld, "ALL", meth, st, N_SEASONS, n_yr] + _mvals(met[(meth, st)], (li, slice(None)), f"{ds} L{ld} {meth}:{st}")
             for li, ld in enumerate(LEADS) for meth, st in methods]
    bands = [[ds, bn, season, meth, st, (sl.stop - sl.start) * (N_SEASONS if season == "ALL" else 1), n_yr]
             + _mvals(met[(meth, st)], (sl, slice(None) if season == "ALL" else SEASONS_3.index(season)), f"{ds} {bn} {season} {meth}:{st}")
             for bn, sl in BANDS for season in SEASON_LABELS for meth, st in methods]
    m_bands = [[ds, bn, "ALL", v, st, sd, (sl.stop - sl.start) * N_SEASONS, n_yr]
               + _mvals(smet[(v, st)], (si, sl, slice(None)), f"{ds} {bn} {v}:{st} S{sd}")
               for v in VARIANTS for st in stages for si, sd in enumerate(SEEDS) for bn, sl in BANDS]
    m_leads = [[ds, ld, "ALL", v, st, sd, N_SEASONS, n_yr]
               + _mvals(smet[(v, st)], (si, li, slice(None)), f"{ds} L{ld} {v}:{st} S{sd}")
               for v in VARIANTS for st in stages for si, sd in enumerate(SEEDS) for li, ld in enumerate(LEADS)]
    return cells, leads, bands, m_bands, m_leads

def _build_primary_and_paired(
    g_data: Mapping[str, Any], s_data: Mapping[str, Any],
    g_met: Mapping[Tuple[str, str], Dict[str, Any]], s_met: Mapping[Tuple[str, str], Dict[str, Any]],
    g_smet: Mapping[Tuple[str, str], Dict[str, Any]], s_smet: Mapping[Tuple[str, str], Dict[str, Any]],
    draws: int, seed: int, chunk: int,
) -> Tuple[List[List[Any]], List[List[Any]]]:
    np, main_sl, nan_f = _np(), dict(BANDS)[MAIN_BAND], float("nan")
    main_spec, main_cells = [(MAIN_BAND, main_sl)], (main_sl.stop - main_sl.start) * N_SEASONS
    g_keys = sorted({(a, ast) for a, ast, _, _ in GODAS_PAIRED} | {(b, bst) for _, _, b, bst in GODAS_PAIRED})
    s_keys = sorted({(a, ast) for a, ast, _, _ in SODA_PAIRED} | {(b, bst) for _, _, b, bst in SODA_PAIRED})
    g_loyo = loyo_band_rmse({k: g_data["ens"][k] for k in g_keys}, g_data["truth"], BANDS)
    s_loyo = loyo_band_rmse({k: s_data["ens"][k] for k in s_keys}, s_data["truth"], BANDS)
    g_br3, g_bm3 = boot_band_stats({k: g_data["ens"][k] for k in g_keys}, g_data["truth"],
                                   block_indices(N_GODAS_YEARS, PAIRED_BLOCK, draws, seed), BANDS, chunk, True)
    s_br3, s_bm3 = boot_band_stats({k: s_data["ens"][k] for k in s_keys}, s_data["truth"],
                                   block_indices(N_SODA_YEARS, PAIRED_BLOCK, draws, seed), BANDS, chunk, True)

    def _p_row(ds: str, fy: int, n_yr: int, pair: Tuple[str, str, str, str], blk: int, d0: float, bt: Any,
               ld: Any, hw: float, sm: Mapping[Tuple[str, str], Dict[str, Any]], em: Mapping[Tuple[str, str], Dict[str, Any]]) -> List[Any]:
        a, ast, b, bst = pair
        lo, hi = (float(x) for x in np.percentile(bt, [2.5, 97.5]))
        imin, imax = int(np.argmin(ld)), int(np.argmax(ld))
        ra = [float(sm[(a, ast)]["rmse"][si, main_sl, :].mean()) for si in range(len(SEEDS))]
        rb = ([float(sm[(b, bst)]["rmse"][si, main_sl, :].mean()) for si in range(len(SEEDS))]
              if (b, bst) in sm else [float(em[(b, bst)]["rmse"][main_sl, :].mean())] * len(SEEDS))
        slo, shi = (nan_f, nan_f) if math.isnan(hw) else (d0 - hw, d0 + hw)
        return [ds, MAIN_BAND, "ALL", "rmse", a, ast, b, bst, blk, draws, n_yr, main_cells, d0, lo, hi,
                hw, slo, shi, float(ld[imin]), fy + imin, float(ld[imax]), fy + imax, ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]]

    g_pk = sorted({(a, ast) for a, ast, _, _ in PRIMARY_GODAS_PAIRS} | {(b, bst) for _, _, b, bst in PRIMARY_GODAS_PAIRS})
    s_pk = [(PRIMARY_SODA_PAIR[0], PRIMARY_SODA_PAIR[1]), (PRIMARY_SODA_PAIR[2], PRIMARY_SODA_PAIR[3])]
    primary: List[List[Any]] = []
    for blk in PRIMARY_BLOCKS:
        bm_g = ({k: g_bm3[k][MAIN_BAND] for k in g_pk} if blk == PAIRED_BLOCK else
                {k: v[MAIN_BAND] for k, v in boot_band_stats({k: g_data["ens"][k] for k in g_pk}, g_data["truth"],
                 block_indices(N_GODAS_YEARS, blk, draws, seed), main_spec, chunk, False)[1].items()})
        bm_s = ({k: s_bm3[k][MAIN_BAND] for k in s_pk} if blk == PAIRED_BLOCK else
                {k: v[MAIN_BAND] for k, v in boot_band_stats({k: s_data["ens"][k] for k in s_pk}, s_data["truth"],
                 block_indices(N_SODA_YEARS, blk, draws, seed), main_spec, chunk, False)[1].items()})
        pt3 = np.array([float(g_met[(a, ast)]["rmse"][main_sl, :].mean() - g_met[(b, bst)]["rmse"][main_sl, :].mean())
                        for a, ast, b, bst in PRIMARY_GODAS_PAIRS], dtype=np.float64)
        bt3 = np.column_stack([bm_g[(a, ast)] - bm_g[(b, bst)] for a, ast, b, bst in PRIMARY_GODAS_PAIRS])
        hw = float(np.percentile(np.max(np.abs(bt3 - pt3[None, :]), axis=1), 95.0))
        for j, pair in enumerate(PRIMARY_GODAS_PAIRS):
            a, ast, b, bst = pair
            primary.append(_p_row("godas", GODAS_FIRST_YEAR, N_GODAS_YEARS, pair, blk, float(pt3[j]), bt3[:, j],
                                  g_loyo[(a, ast)][MAIN_BAND] - g_loyo[(b, bst)][MAIN_BAND], hw, g_smet, g_met))
        a, ast, b, bst = PRIMARY_SODA_PAIR
        primary.append(_p_row("soda", SODA_FIRST_YEAR, N_SODA_YEARS, PRIMARY_SODA_PAIR, blk,
                              float(s_met[(a, ast)]["rmse"][main_sl, :].mean() - s_met[(b, bst)]["rmse"][main_sl, :].mean()),
                              bm_s[(a, ast)] - bm_s[(b, bst)], s_loyo[(a, ast)][MAIN_BAND] - s_loyo[(b, bst)][MAIN_BAND],
                              nan_f, s_smet, s_met))
    paired: List[List[Any]] = []
    for ds, n_yr, pairs, met, br, bm, loyo in (("godas", N_GODAS_YEARS, GODAS_PAIRED, g_met, g_br3, g_bm3, g_loyo),
                                               ("soda", N_SODA_YEARS, SODA_PAIRED, s_met, s_br3, s_bm3, s_loyo)):
        for bn, sl in BANDS:
            nc = (sl.stop - sl.start) * N_SEASONS
            for a, ast, b, bst in pairs:
                ka, kb = (a, ast), (b, bst)
                dr, b_dr = float(met[ka]["r"][sl, :].mean() - met[kb]["r"][sl, :].mean()), br[ka][bn] - br[kb][bn]
                rl, rh = (nan_f, nan_f) if (math.isnan(dr) or bool(np.isnan(b_dr).any())) else tuple(float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
                dm = float(met[ka]["rmse"][sl, :].mean() - met[kb]["rmse"][sl, :].mean())
                ml, mh = (float(x) for x in np.percentile(bm[ka][bn] - bm[kb][bn], [2.5, 97.5]))
                ld = loyo[ka][bn] - loyo[kb][bn]
                paired.append([ds, bn, "ALL", a, ast, b, bst, PAIRED_BLOCK, draws, n_yr, nc, dr, rl, rh, dm, ml, mh, float(ld.min()), float(ld.max())])
    return primary, paired

# ----------------------------------------------------------- I/O & CLI -----
def _fmt_csv_val(v: Any, allow_nan: bool, ctx: str) -> str:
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
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(list(header))
    for i, row in enumerate(rows):
        if len(row) != len(header): raise ValueError(f"CSV row {i} length {len(row)} != {len(header)}")
        w.writerow([_fmt_csv_val(v, c in allowed, f"row={i},col={c}") for c, v in zip(header, row)])
    text = buf.getvalue()
    if _PATHLIKE.search(text): raise ValueError("Path-like string detected in CSV output")
    return text

def _write_csv_guarded(
    out_dir: Path, filename: str, header: Sequence[str], rows: Sequence[Sequence[Any]],
    nan_cols: Sequence[str] = (), max_bytes: int = MAX_CSV_BYTES,
) -> Dict[str, Dict[str, Any]]:
    raw = _serialize_csv(header, rows, nan_cols).encode("utf-8")
    if len(raw) <= max_bytes:
        with (out_dir / filename).open("xb") as fh: fh.write(raw)
        return {filename: {"rows": len(rows), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}}
    stem, suffix, meta, part, start = Path(filename).stem, Path(filename).suffix, {}, 1, 0
    while start < len(rows):
        lo, hi, best = 1, len(rows) - start, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if len(_serialize_csv(header, rows[start:start + mid], nan_cols).encode("utf-8")) <= max_bytes: best, lo = mid, mid + 1
            else: hi = mid - 1
        if best < 1: raise ValueError(f"Single CSV row exceeds max_bytes={max_bytes} in {filename}")
        c_raw, pname = _serialize_csv(header, rows[start:start + best], nan_cols).encode("utf-8"), f"{stem}_part{part}{suffix}"
        with (out_dir / pname).open("xb") as fh: fh.write(c_raw)
        meta[pname] = {"rows": best, "bytes": len(c_raw), "sha256": hashlib.sha256(c_raw).hexdigest()}
        start, part = start + best, part + 1
    return meta

def _ensure_safe_out(out: Path, repo_root: Path) -> Tuple[Path, Path]:
    out_p, res_dir = Path(out), (Path(repo_root) / "results").resolve()
    out_res = out_p.resolve()
    if out_res == res_dir or res_dir in out_res.parents: raise ValueError("Refusing to write scoring output under results/")
    partial = out_p.with_name(out_p.name + ".partial")
    if out_p.exists() or out_p.is_symlink() or partial.exists() or partial.is_symlink():
        raise FileExistsError("Output or stale .partial path already exists")
    return out_p, partial

def run_scoring(
    runs_root: Path = Path("runs/horizon-v1"), grid_path: Path = Path("runs/lead-scores-v1/grid.npz"),
    out: Path = Path("runs/horizon-scores-v1"), draws: int = DEFAULT_DRAWS, seed: int = BOOTSTRAP_SEED,
    chunk: int = DEFAULT_CHUNK, repo_root: Path = REPO_ROOT, max_csv_bytes: int = MAX_CSV_BYTES,
) -> Path:
    """Validate, score, bootstrap, and atomically publish into a brand-new directory."""
    np = _np()
    if not (_is_int(draws) and draws >= 1 and _is_int(seed) and 0 <= seed < 2 ** 32
            and _is_int(chunk) and chunk >= 1 and _is_int(max_csv_bytes) and max_csv_bytes >= 1):
        raise ValueError("Invalid scoring parameters")
    out_p, partial = _ensure_safe_out(out, repo_root)
    g_data, s_data, meta = load_all(runs_root, grid_path)
    g_met = {k: compute_metrics(g_data["ens"][k], g_data["truth"]) for k in GODAS_METHODS}
    s_met = {k: compute_metrics(s_data["ens"][k], s_data["truth"]) for k in SODA_METHODS}
    g_smet = {k: compute_metrics(arr, np.broadcast_to(g_data["truth"][None, ...], arr.shape)) for k, arr in g_data["seeds"].items()}
    s_smet = {k: compute_metrics(arr, np.broadcast_to(s_data["truth"][None, ...], arr.shape)) for k, arr in s_data["seeds"].items()}
    g_c, g_l, g_b, g_mb, g_ml = _build_summary_tables("godas", N_GODAS_YEARS, GODAS_METHODS, ("pre", "post"), g_met, g_smet)
    s_c, s_l, s_b, s_mb, s_ml = _build_summary_tables("soda", N_SODA_YEARS, SODA_METHODS, ("pre", "dev"), s_met, s_smet)
    primary_rows, paired_rows = _build_primary_and_paired(g_data, s_data, g_met, s_met, g_smet, s_smet, draws, seed, chunk)
    tables = (("godas_cells.csv", CELLS_HEADER, g_c, NAN_METRIC_COLS), ("soda_cells.csv", CELLS_HEADER, s_c, NAN_METRIC_COLS),
              ("leads.csv", LEADS_HEADER, g_l + s_l, NAN_METRIC_COLS), ("bands.csv", BANDS_HEADER, g_b + s_b, NAN_METRIC_COLS),
              ("member_bands.csv", MEMBER_BANDS_HEADER, g_mb + s_mb, NAN_METRIC_COLS),
              ("member_leads.csv", MEMBER_LEADS_HEADER, g_ml + s_ml, NAN_METRIC_COLS),
              ("primary.csv", PRIMARY_HEADER, primary_rows, ("sim_half_width", "sim_low", "sim_high")),
              ("paired.csv", PAIRED_HEADER, paired_rows, ("delta_r", "r_low", "r_high")))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir(parents=False, exist_ok=False)
    try:
        csv_meta: Dict[str, Dict[str, Any]] = {}
        for fname, hdr, rows, n_cols in tables:
            csv_meta.update(_write_csv_guarded(partial, fname, hdr, rows, n_cols, max_csv_bytes))
        audit: Dict[str, Any] = dict(
            meta, script_version=SCRIPT_VERSION, script_sha256=_sha256_file(Path(__file__)), schema_version=SCHEMA_VERSION,
            n_godas_years=N_GODAS_YEARS, godas_year_range=[GODAS_FIRST_YEAR, GODAS_FIRST_YEAR + N_GODAS_YEARS - 1],
            n_soda_years=N_SODA_YEARS, soda_year_range=[SODA_FIRST_YEAR, SODA_FIRST_YEAR + N_SODA_YEARS - 1],
            max_csv_bytes=max_csv_bytes, csv_files=csv_meta,
            undefined_r_cells={"godas": {f"{m}:{st}": int(np.isnan(g_met[(m, st)]["r"]).sum()) for m, st in GODAS_METHODS},
                               "soda": {f"{m}:{st}": int(np.isnan(s_met[(m, st)]["r"]).sum()) for m, st in SODA_METHODS}},
            undefined_r_seed_cells={"godas": {f"{v}:{st}": int(np.isnan(g_smet[(v, st)]["r"]).sum()) for v in VARIANTS for st in ("pre", "post")},
                                    "soda": {f"{v}:{st}": int(np.isnan(s_smet[(v, st)]["r"]).sum()) for v in VARIANTS for st in ("pre", "dev")}},
            bootstrap={"generator": "numpy.random.RandomState([seed, block_years])", "seed": seed, "draws": draws,
                       "chunk": chunk, "primary_blocks": list(PRIMARY_BLOCKS), "paired_block": PAIRED_BLOCK,
                       "ci": "percentile 2.5 and 97.5 (linear)",
                       "simultaneous": "percentile 95 of max_j |boot_j - point_j| across 3 main GODAS comparisons"},
        )
        check_json_clean(audit, max_list=22)
        with (partial / "audit.json").open("xb") as fh: fh.write((json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        if out_p.exists(): raise FileExistsError("Output directory appeared during scoring")
        os.rename(str(partial), str(out_p))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True)
        raise
    return out_p

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score the 9-variant x 3-seed multi-horizon Nino3.4 runs.")
    for flag, typ, default in (
        ("--runs-root", Path, Path("runs/horizon-v1")), ("--grid", Path, Path("runs/lead-scores-v1/grid.npz")),
        ("--out", Path, Path("runs/horizon-scores-v1")), ("--draws", int, DEFAULT_DRAWS),
        ("--seed", int, BOOTSTRAP_SEED), ("--chunk", int, DEFAULT_CHUNK),
    ):
        p.add_argument(flag, type=typ, default=default)
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    out = run_scoring(a.runs_root, a.grid, a.out, a.draws, a.seed, a.chunk)
    print(f"wrote {len(os.listdir(str(out)))} files to {out.name}")
    return 0

if __name__ == "__main__": sys.exit(main())
