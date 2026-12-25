"""Score the 7-variant x 3-seed routed Nino3.4 experiment (L=2..23).

Validates 21 frozen routed runs, reference XRO experts, grid.npz, and horizon-v1
baselines, averages 3 seeds before metrics, tabulates mean routing weights, and
runs synchronized 3-year block bootstrap with simultaneous 95% CIs on L=13-23.
"""
import argparse, csv, hashlib, io, json, math, os, re, shutil, sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_VERSION, SCHEMA_VERSION, REPO_ROOT = "routed_score_v1", "routed_v1", Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = ("static", "calendar", "dual", "full_only", "cut_only", "shrink", "plain")
SEEDS: Tuple[int, ...] = (42, 43, 44)
IGNORED_TOP_DIRS, N_LEADS, N_SEASONS, N_EXPERTS = ("smoke", "logs"), 22, 12, 4
LEADS, SEASONS_3 = tuple(range(2, 24)), tuple("JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split())
SEASON_LABELS, N_SODA_YEARS, SODA_FIRST_YEAR, N_GODAS_YEARS, GODAS_FIRST_YEAR = SEASONS_3 + ("ALL",), 23, 1950, 34, 1984
BANDS: Tuple[Tuple[str, slice], ...] = (("2-6", slice(0, 5)), ("7-12", slice(5, 11)), ("13-18", slice(11, 17)), ("19-23", slice(17, 22)), ("13-23", slice(11, 22)), ("2-23", slice(0, 22)))
MAIN_BAND, ROUTED_NPZ_KEYS, REQ_WEIGHTS, REQ_OUTPUTS = "13-23", ("truth", "pred", "ocean", "full", "cut", "weights"), ("dev.pt", "post.pt"), ("dev.npz", "godas.npz")
FT_EPOCHS, EXP_SPLITS = 10, {"soda_dev_train": [0, 74], "soda_dev_val": [77, 100], "soda_post_train": [0, 100], "godas_eval": [2, 36]}
MASKED_COLS: Dict[str, Tuple[int, ...]] = {"plain": (1, 2, 3), "shrink": (1, 2), "full_only": (2,), "cut_only": (1,), "static": (), "calendar": (), "dual": ()}
TRUTH_TOL, REF_TOL, WEIGHT_TOL, MASK_TOL, RECON_TOL, PLAIN_TOL, TINY = 1e-6, 1e-5, 1e-5, 1e-12, 1e-5, 2e-5, 1e-12
BOOTSTRAP_SEED, DEFAULT_DRAWS, DEFAULT_CHUNK, BLOCK_YEARS = 20261225, 10000, 500, 3
METRIC_COLS, MULTI_SEED_METHODS = ("r", "rmse", "mae", "bias", "sd_ratio"), VARIANTS + ("xro_soft",)
GODAS_METHODS = tuple((v, "post") for v in VARIANTS) + (("xro_soft", "post"), ("old_fno", "post"), ("ham", "ref"))
SODA_METHODS = tuple((v, "dev") for v in VARIANTS) + (("xro_soft", "dev"),)
SODA_PAIRS = tuple(("dual", "dev", b, "dev") for b in ("plain", "shrink", "static", "calendar", "full_only", "cut_only", "xro_soft"))
GODAS_PAIRS = tuple(("dual", "post", b, "ref" if b == "ham" else "post") for b in ("plain", "shrink", "static", "calendar", "full_only", "cut_only", "xro_soft", "old_fno", "ham"))
BANDS_HEADER = ("dataset", "band", "season", "method", "stage", "cells", "n_years", *METRIC_COLS)
LEADS_HEADER = ("dataset", "lead", "season", "method", "stage", "cells", "n_years", *METRIC_COLS)
MEMBER_BANDS_HEADER = ("dataset", "band", "season", "method", "stage", "seed", "cells", "n_years", *METRIC_COLS)
WEIGHTS_HEADER = tuple("dataset band season variant stage cells n_years n_seeds w_ocean w_full w_cut w_zero".split())
PAIRED_HEADER = tuple("dataset band season a a_stage b b_stage block_years draws n_years cells delta_r r_low r_high delta_rmse rmse_low rmse_high sim_family_size sim_half_width sim_low sim_high".split())
WEIGHTS_NOTE = "Mean routing weights (w_ocean, w_full, w_cut, w_zero) are convex mixing coefficients, NOT independent or causal contributions."
_HEX64, _PATHLIKE = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"[A-Za-z]:[\\/]|[\\/]")

def _np() -> Any:
    import numpy as np; return np
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _close(v: Any, x: float) -> bool: return _is_num(v) and abs(float(v) - x) <= 1e-12
def _is_hex64(v: Any) -> bool: return isinstance(v, str) and bool(_HEX64.match(v))
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""): h.update(chunk)
    return h.hexdigest()
def check_json_clean(obj: Any, max_list: Optional[int] = 22, check_paths: bool = True) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items(): check_json_clean(k, max_list, check_paths); check_json_clean(v, max_list, check_paths)
    elif isinstance(obj, (list, tuple)):
        if max_list is not None and len(obj) > max_list: raise ValueError(f"List length {len(obj)} exceeds limit {max_list}")
        for v in obj: check_json_clean(v, max_list, check_paths)
    elif isinstance(obj, float) and not math.isfinite(obj): raise ValueError("Non-finite float in JSON")
    elif check_paths and isinstance(obj, str) and _PATHLIKE.search(obj): raise ValueError("Path-like string in audit output")
def _load_json_strict(path: Path) -> Any:
    def _bad(tok: str) -> None: raise ValueError(f"Non-finite JSON constant {tok!r} in {path.name}")
    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad)
    check_json_clean(obj, max_list=None, check_paths=False); return obj

# ------------------------------------------------------------ validation ---
def check_runs_listing(runs_root: Path) -> None:
    root = Path(runs_root)
    if not root.is_dir(): raise FileNotFoundError(f"runs-root is not a directory: {root}")
    want_v, want_s = set(VARIANTS), {f"S{s}" for s in SEEDS}
    have_v = {p.name for p in root.iterdir() if not (p.name in IGNORED_TOP_DIRS and p.is_dir())}
    if have_v != want_v: raise ValueError(f"variant dir mismatch: missing={sorted(want_v - have_v)}, extra={sorted(have_v - want_v)}")
    for v in VARIANTS:
        vdir = root / v
        if not vdir.is_dir() or {p.name for p in vdir.iterdir()} != want_s or any(not (vdir / sd).is_dir() for sd in want_s): raise ValueError(f"{v}: seed dir mismatch")
def _verify_sha_map(rdir: Path, smap: Any, label: str, required_keys: Sequence[str] = ()) -> Dict[str, str]:
    if not isinstance(smap, dict) or not smap or not set(required_keys).issubset(smap): raise ValueError(f"{label} sha256 map missing required keys")
    for fn, want in smap.items():
        if not (isinstance(fn, str) and fn and fn not in (".", "..") and not _PATHLIKE.search(fn)) or not _is_hex64(want): raise ValueError(f"{label} invalid entry: {fn!r}")
        p = rdir / fn
        if not p.is_file() or p.stat().st_size <= 0 or _sha256_file(p) != want: raise ValueError(f"{label} sha256 mismatch: {fn}")
    return dict(smap)
def _check_common_meta(info: Any, variant: str, seed: int) -> None:
    if not isinstance(info, dict): raise ValueError("run.json must be a JSON object")
    check_json_clean(info, max_list=None, check_paths=False)
    if (info.get("status") != "completed" or info.get("smoke", False) is not False or info.get("synthetic", False) is not False
            or info.get("error") is not None or info.get("variant") != variant or not _is_int(info.get("seed")) or info["seed"] != seed):
        raise ValueError("invalid status/smoke/synthetic/error/variant/seed")

def validate_routed_run_json(info: Any, variant: str, seed: int, rdir: Path, expected_source: Mapping[str, str]) -> Dict[str, str]:
    _check_common_meta(info, variant, seed)
    if info.get("schema_version") != SCHEMA_VERSION: raise ValueError("schema_version mismatch")
    for fn in (*REQ_WEIGHTS, *REQ_OUTPUTS):
        if not (rdir / fn).is_file() or (rdir / fn).stat().st_size <= 0: raise ValueError(f"Missing/empty file: {fn}")
    hp, is_plain = info.get("hyperparams"), (variant == "plain")
    sp = hp.get("splits") if isinstance(hp, dict) else None
    if not (isinstance(hp, dict) and _is_int(hp.get("ft_epochs")) and hp["ft_epochs"] == FT_EPOCHS and hp.get("deterministic") is True
            and _is_int(hp.get("threads")) and hp["threads"] == 1 and _is_int(hp.get("ft_batch_size")) and hp["ft_batch_size"] == 20
            and _close(hp.get("ocean_lr"), 0.0005) and _close(hp.get("weight_decay"), 1e-4) and _close(hp.get("grad_clip"), 1.0)
            and (hp.get("gate_lr") is None if is_plain else _close(hp.get("gate_lr"), 0.005))
            and (hp.get("crossfit_folds") is None if is_plain else (_is_int(hp.get("crossfit_folds")) and hp["crossfit_folds"] == 10))
            and isinstance(sp, dict) and set(sp) == set(EXP_SPLITS)
            and all(isinstance(sp[k], list) and len(sp[k]) == 2 and all(_is_int(x) for x in sp[k]) and sp[k] == w for k, w in EXP_SPLITS.items())):
        raise ValueError("hyperparams/splits mismatch")
    sha = info.get("sha256")
    if not isinstance(sha, dict): raise ValueError("sha256 must be a dict")
    w_ver = _verify_sha_map(rdir, sha["weights"] if "weights" in sha else info.get("weight_sha256"), "sha256.weights", REQ_WEIGHTS)
    _verify_sha_map(rdir, sha["outputs"] if "outputs" in sha else info.get("output_sha256"), "sha256.outputs", REQ_OUTPUTS)
    cmap = sha.get("code")
    if not isinstance(cmap, dict) or not cmap or not all(isinstance(k, str) and k and not _PATHLIKE.search(k) and _is_hex64(v) for k, v in cmap.items()):
        raise ValueError("sha256.code must be non-empty dict of hex64")
    src = next((v for v in (sha.get("source"), sha.get("source_pre"), sha.get("pre"), info.get("source_pre_sha256"), info.get("source_sha256")) if v is not None), None)
    if isinstance(src, str):
        if not _is_hex64(src) or src != expected_source["pre.pt"]: raise ValueError("source pre.pt sha256 mismatch")
    elif isinstance(src, dict):
        if not _is_hex64(src.get("pre.pt")) or src["pre.pt"] != expected_source["pre.pt"]: raise ValueError("sha256.source[pre.pt] mismatch")
        if "run.json" in src and (not _is_hex64(src["run.json"]) or src["run.json"] != expected_source["run.json"]): raise ValueError("sha256.source[run.json] mismatch")
        if not all(_is_hex64(v) for v in src.values()): raise ValueError("sha256.source contains non-hex64")
    else: raise ValueError("Missing sha256.source pre.pt digest")
    proof = info.get("save_before_eval_proof") if info.get("save_before_eval_proof") is not None else info.get("freeze_proof")
    if not isinstance(proof, dict) or proof.get("weights_saved_before_eval") is not True or proof.get("weights_unchanged_after_eval") is not True or proof.get("godas_opened") is not True:
        raise ValueError("save_before_eval_proof invalid or incomplete")
    t0, t1, t2 = proof.get("weights_saved_at_monotonic"), proof.get("dev_eval_started_at_monotonic"), proof.get("godas_opened_at_monotonic")
    if not (_is_num(t0) and _is_num(t1) and _is_num(t2) and float(t0) <= float(t1) <= float(t2)): raise ValueError("Monotonic freeze timestamps missing or out of order")
    pre_w = _verify_sha_map(rdir, proof.get("pre_eval_weight_sha256"), "pre_eval_weight", REQ_WEIGHTS)
    post_w = _verify_sha_map(rdir, proof.get("post_eval_weight_sha256"), "post_eval_weight", REQ_WEIGHTS)
    if not (pre_w == post_w == w_ver): raise ValueError("pre/post eval weight sha256 mismatch")
    elap = info["elapsed_seconds"] if "elapsed_seconds" in info else info.get("elapsed")
    if not isinstance(elap, dict) or not elap or not all(_is_num(v) and float(v) >= 0.0 for v in elap.values()): raise ValueError("elapsed invalid")
    losses = info["epoch_losses"] if "epoch_losses" in info else info.get("losses")
    if not isinstance(losses, dict) or not {"dev", "post"}.issubset(losses): raise ValueError("losses invalid")
    for st in ("dev", "post"):
        if not isinstance(losses[st], list) or len(losses[st]) != FT_EPOCHS or any(not ((bool([k for k in ("loss", "obs_mse") if k in it]) and all(_is_num(it[k]) and float(it[k]) >= 0.0 for k in ("loss", "obs_mse") if k in it)) if isinstance(it, dict) else (_is_num(it) and float(it) >= 0.0)) for it in losses[st]):
            raise ValueError(f"Invalid losses[{st}] (expected {FT_EPOCHS} finite entries)")
    return dict(cmap)

def load_npz_strict(path: Path, key_shapes: Mapping[str, Tuple[int, ...]], exact_keys: bool = True) -> Dict[str, Any]:
    np, out = _np(), {}
    if not path.is_file() or path.stat().st_size <= 0: raise FileNotFoundError(f"NPZ missing or empty: {path.name}")
    with np.load(str(path), allow_pickle=False) as z:
        have, want = set(z.files), set(key_shapes)
        if (exact_keys and have != want) or (not exact_keys and not want.issubset(have)): raise ValueError(f"{path.name}: key mismatch")
        for k, shape in key_shapes.items():
            arr = z[k]
            if not np.issubdtype(arr.dtype, np.floating) or arr.shape != shape: raise ValueError(f"{path.name}[{k}]: bad dtype/shape")
            f64 = np.asarray(arr, dtype=np.float64)
            if not bool(np.isfinite(f64).all()): raise ValueError(f"{path.name}[{k}]: non-finite values")
            out[k] = f64.copy()
    return out
def validate_weights_and_recon(variant: str, arrs: Mapping[str, Any]) -> Tuple[float, float]:
    np, w = _np(), arrs["weights"]
    if not bool(np.all(w >= 0.0)): raise ValueError(f"{variant}: negative routing weight")
    sum_err = float(np.abs(w.sum(axis=-1) - 1.0).max())
    if sum_err > WEIGHT_TOL: raise ValueError(f"{variant}: weight sum deviation {sum_err:.3e}")
    if any(float(np.abs(w[..., col]).max()) > MASK_TOL for col in MASKED_COLS[variant]): raise ValueError(f"{variant}: non-zero masked weight")
    if variant == "plain" and float(np.abs(w[..., 0] - 1.0).max()) > WEIGHT_TOL: raise ValueError("plain: w[...,0] != 1")
    rec_err = float(np.abs(arrs["pred"] - (w[..., 0] * arrs["ocean"] + w[..., 1] * arrs["full"] + w[..., 2] * arrs["cut"])).max())
    if rec_err > RECON_TOL: raise ValueError(f"{variant}: pred != weighted expert sum ({rec_err:.3e})")
    return sum_err, rec_err

def _load_horizon_baselines(hroot: Path, ref_s: Mapping[str, Any], ref_g: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[int, Dict[str, str]]]:
    np, soda_l, godas_l, both_src = _np(), {"xro": [], "both": []}, {"xro": [], "both": []}, {}
    for hv in ("xro", "both"):
        for seed in SEEDS:
            tag, rdir = f"horizon/{hv}/S{seed}", Path(hroot) / hv / f"S{seed}"
            rj = rdir / "run.json"
            if (rdir / "failed.json").exists() or not rj.is_file(): raise ValueError(f"{tag}: failed.json or missing run.json")
            try:
                info = _load_json_strict(rj); _check_common_meta(info, hv, seed)
                sha = info.get("sha256")
                if not isinstance(sha, dict): raise ValueError("horizon sha256 must be a dict")
                _verify_sha_map(rdir, sha.get("outputs"), "horizon.outputs", REQ_OUTPUTS)
                if hv == "both":
                    w_pre = _verify_sha_map(rdir, sha.get("weights"), "horizon.weights", ("pre.pt",))["pre.pt"]
                    both_src[seed] = {"pre.pt": w_pre, "run.json": _sha256_file(rj)}
                dev_a = load_npz_strict(rdir / "dev.npz", {k: (N_LEADS, N_SEASONS, N_SODA_YEARS) for k in ("truth", "pre", "dev")})
                god_a = load_npz_strict(rdir / "godas.npz", {k: (N_LEADS, N_SEASONS, N_GODAS_YEARS) for k in ("truth", "pre", "post")})
                if max(float(np.abs(dev_a["truth"] - ref_s["truth"]).max()), float(np.abs(god_a["truth"] - ref_g["truth"]).max())) > TRUTH_TOL:
                    raise ValueError("truth mismatch vs reference")
            except (ValueError, OSError) as exc: raise ValueError(f"{tag}: {exc}") from exc
            soda_l[hv].append(dev_a["dev"]); godas_l[hv].append(god_a["post"])
    return {k: np.stack(v) for k, v in soda_l.items()}, {k: np.stack(v) for k, v in godas_l.items()}, both_src

def load_all(runs_root: Path, horizon_root: Path, grid_path: Path, reference_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Validate routed runs, reference experts, grid.npz, and horizon baselines."""
    np, runs_root, grid_path, ref_dir = _np(), Path(runs_root), Path(grid_path), Path(reference_dir)
    check_runs_listing(runs_root)
    ref_s = load_npz_strict(ref_dir / "dev.npz", {k: (N_LEADS, N_SEASONS, N_SODA_YEARS) for k in ("truth", "xro", "decoupled")}, False)
    ref_g = load_npz_strict(ref_dir / "godas.npz", {k: (N_LEADS, N_SEASONS, N_GODAS_YEARS) for k in ("truth", "xro", "decoupled")}, False)
    grid = load_npz_strict(grid_path, {k: (23, N_SEASONS, N_GODAS_YEARS) for k in ("truth", "post", "ham")}, False)
    grid_truth = grid["truth"][1:]
    if any(bool(np.any(t.std(axis=-1) <= TINY)) for t in (ref_s["truth"], ref_g["truth"], grid_truth)): raise ValueError("Zero-variance truth")
    max_grid_dev = float(np.abs(grid_truth - ref_g["truth"]).max())
    if max_grid_dev > TRUTH_TOL: raise ValueError(f"grid truth mismatch vs reference ({max_grid_dev:.3e})")
    h_soda, h_godas, both_src = _load_horizon_baselines(horizon_root, ref_s, ref_g)
    s_sh, g_sh = ({k: (N_LEADS, N_SEASONS, ny, N_EXPERTS) if k == "weights" else (N_LEADS, N_SEASONS, ny) for k in ROUTED_NPZ_KEYS} for ny in (N_SODA_YEARS, N_GODAS_YEARS))
    s_seeds, g_seeds, s_w, g_w, code_hashes, fp_items, max_d = {}, {}, {}, {}, {}, [], [0.0, 0.0, 0.0, 0.0]
    for v in VARIANTS:
        sp, gp, sw, gw = [], [], [], []
        for seed in SEEDS:
            tag, rdir = f"{v}/S{seed}", runs_root / v / f"S{seed}"
            if (rdir / "failed.json").exists() or not (rdir / "run.json").is_file(): raise ValueError(f"{tag}: failed.json or missing run.json")
            try:
                cmap = validate_routed_run_json(_load_json_strict(rdir / "run.json"), v, seed, rdir, both_src[seed])
                dev_a, god_a = load_npz_strict(rdir / "dev.npz", s_sh), load_npz_strict(rdir / "godas.npz", g_sh)
                for lbl, arrs, ref in (("dev", dev_a, ref_s), ("godas", god_a, ref_g)):
                    dt, df, dc = (float(np.abs(arrs[a] - ref[b]).max()) for a, b in (("truth", "truth"), ("full", "xro"), ("cut", "decoupled")))
                    if dt > TRUTH_TOL or df > REF_TOL or dc > REF_TOL: raise ValueError(f"{lbl} ref mismatch ({dt:.3e},{df:.3e},{dc:.3e})")
                    ws, rc = validate_weights_and_recon(v, arrs)
                    max_d = [max(max_d[0], dt), max(max_d[1], df, dc), max(max_d[2], ws), max(max_d[3], rc)]
            except (ValueError, OSError) as exc: raise ValueError(f"{tag}: {exc}") from exc
            code_hashes[json.dumps(cmap, sort_keys=True)] = cmap
            sp.append(dev_a["pred"]); gp.append(god_a["pred"]); sw.append(dev_a["weights"]); gw.append(god_a["weights"])
            fp_items.append((v, f"S{seed}", _sha256_file(rdir / "run.json"), _sha256_file(rdir / "dev.npz"), _sha256_file(rdir / "godas.npz")))
        s_seeds[(v, "dev")], g_seeds[(v, "post")], s_w[v], g_w[v] = np.stack(sp), np.stack(gp), np.stack(sw), np.stack(gw)
    if len(code_hashes) != 1: raise ValueError(f"sha256.code differs across runs ({len(code_hashes)} sets)")
    s_seeds[("xro_soft", "dev")], g_seeds[("xro_soft", "post")] = h_soda["xro"], h_godas["xro"]
    s_ens, g_ens = {k: a.mean(axis=0) for k, a in s_seeds.items()}, {k: a.mean(axis=0) for k, a in g_seeds.items()}
    g_ens[("old_fno", "post")], g_ens[("ham", "ref")] = grid["post"][1:].copy(), grid["ham"][1:].copy()
    parity: Dict[str, Any] = {"tol": PLAIN_TOL, "all_within_tol": True, "soda": {}, "godas": {}}
    for ds, p_arr, b_arr in (("soda", s_seeds[("plain", "dev")], h_soda["both"]), ("godas", g_seeds[("plain", "post")], h_godas["both"])):
        for lbl, ax, bx in (*((f"S{sd}", p_arr[i], b_arr[i]) for i, sd in enumerate(SEEDS)), ("ensemble", p_arr.mean(axis=0), b_arr.mean(axis=0))):
            d = ax - bx; mx = float(np.abs(d).max())
            parity[ds][lbl] = {"max_abs_diff": mx, "mean_abs_diff": float(np.abs(d).mean()), "rmse_diff": float(np.sqrt((d * d).mean())), "within_tol": bool(mx <= PLAIN_TOL)}
            if mx > PLAIN_TOL:
                parity["all_within_tol"] = False
                if lbl != "ensemble": print(f"WARNING: plain vs horizon/both exceeded {PLAIN_TOL:.0e} on {ds} {lbl} (max_abs_diff={mx:.3e})", flush=True)
    fp = hashlib.sha256()
    for item in sorted(fp_items): fp.update(("\0".join(item) + "\n").encode("utf-8"))
    meta = {"n_variants": len(VARIANTS), "n_seeds": len(SEEDS), "n_runs": len(VARIANTS) * len(SEEDS), "variants": list(VARIANTS),
            "seeds": list(SEEDS), "code_sha256": next(iter(code_hashes.values())), "input_fingerprint": fp.hexdigest(),
            "grid_sha256": _sha256_file(grid_path), "plain_parity": parity,
            "tolerances": {"truth": TRUTH_TOL, "ref": REF_TOL, "weight_sum": WEIGHT_TOL, "mask": MASK_TOL, "recon": RECON_TOL, "plain_parity": PLAIN_TOL},
            "max_deviations": {"truth_vs_ref": max_d[0], "grid_truth_vs_ref": max_grid_dev, "expert_vs_ref": max_d[1], "weight_sum": max_d[2], "pred_recon": max_d[3]}}
    return {"truth": grid_truth.copy(), "ens": g_ens, "seeds": g_seeds, "weights": g_w}, {"truth": ref_s["truth"].copy(), "ens": s_ens, "seeds": s_seeds, "weights": s_w}, meta

# ------------------------------------------------------ metrics & boot -----
def compute_metrics(pred: Any, truth: Any) -> Dict[str, Any]:
    np = _np(); p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    err, pd, td = p - t, p - p.mean(axis=-1, keepdims=True), t - t.mean(axis=-1, keepdims=True)
    pred_sd, obs_sd = np.sqrt((pd * pd).mean(axis=-1)), np.sqrt((td * td).mean(axis=-1))
    if bool(np.any(obs_sd <= TINY)): raise ValueError("zero-variance truth")
    with np.errstate(invalid="ignore", divide="ignore"): r = np.where(pred_sd > TINY, (pd * td).mean(axis=-1) / (pred_sd * obs_sd), np.nan)
    return {"r": r, "rmse": np.sqrt((err * err).mean(axis=-1)), "mae": np.abs(err).mean(axis=-1), "bias": err.mean(axis=-1), "sd_ratio": pred_sd / obs_sd}
def block_indices(n: int, block: int, draws: int, seed: int) -> Any:
    np = _np()
    if not all(_is_int(x) for x in (n, block, draws, seed)) or not (1 <= block <= n and draws >= 1 and 0 <= seed < 2 ** 32): raise ValueError("invalid bootstrap config")
    rng, n_blk = np.random.RandomState([seed, block]), -(-n // block)
    return ((rng.randint(0, n, size=(draws, n_blk))[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(draws, n_blk * block)[:, :n].astype(np.intp)
def boot_band_stats(preds: Mapping[Any, Any], truth: Any, idx: Any, band_specs: Sequence[Tuple[str, slice]], chunk: int = DEFAULT_CHUNK, need_r: bool = True) -> Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Dict[str, Any]]]:
    np = _np(); t_arr = np.asarray(truth, dtype=np.float64)
    n_s, t2 = (int(t_arr.shape[1]) if t_arr.ndim == 3 else N_SEASONS), t_arr.reshape(-1, t_arr.shape[-1])
    n, draws, tc = int(t2.shape[1]), int(idx.shape[0]), t2 - t2.mean(axis=1, keepdims=True)
    tc2, f_sl, t_thr = tc * tc, [(bn, slice(sl.start * n_s, sl.stop * n_s)) for bn, sl in band_specs], TINY * TINY
    pre = {k: ((p2 - t2) ** 2, pc, pc * pc, pc * tc) if need_r else ((p2 - t2) ** 2,)
           for k, arr in preds.items() for p2 in (np.asarray(arr, dtype=np.float64).reshape(-1, n),) for pc in ((p2 - p2.mean(axis=1, keepdims=True)) if need_r else None,)}
    out_rmse, out_r = ({k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in f_sl} for k in preds},
                       {k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in f_sl} for k in preds} if need_r else {})
    for a in range(0, draws, chunk):
        b = min(a + chunk, draws); c = b - a
        w = np.bincount((idx[a:b] + (np.arange(c, dtype=np.intp) * n)[:, None]).ravel(), minlength=c * n).reshape(c, n) * (1.0 / n)
        m_t, m_tt = w @ tc.T, w @ tc2.T; var_t = m_tt - m_t * m_t
        if bool(np.any(var_t <= np.maximum(t_thr, 1e-14 * m_tt))): raise ValueError("zero-variance truth in bootstrap resample")
        for k, tup in pre.items():
            rm = np.sqrt(np.maximum(0.0, w @ tup[0].T))
            for bn, sl in f_sl: out_rmse[k][bn][a:b] = rm[:, sl].mean(axis=1)
            if need_r:
                m_p, m_pp = w @ tup[1].T, w @ tup[2].T; var_p, cov_pt = m_pp - m_p * m_p, (w @ tup[3].T) - m_p * m_t
                with np.errstate(invalid="ignore", divide="ignore"): rc = np.where(var_p > np.maximum(t_thr, 1e-14 * m_pp), cov_pt / np.sqrt(var_p * var_t), np.nan)
                for bn, sl in f_sl: out_r[k][bn][a:b] = rc[:, sl].mean(axis=1)
    return out_r, out_rmse

# ---------------------------------------------------- tables, I/O & CLI ----
def _mvals(m: Mapping[str, Any], idx: Any, ctx: str) -> List[float]:
    vals = [float(m[c][idx].mean()) for c in METRIC_COLS]
    if any((c != "r" and not math.isfinite(v)) or math.isinf(v) for c, v in zip(METRIC_COLS, vals)): raise ValueError(f"Non-finite metric in {ctx}")
    return vals
def _build_all_tables(g_data: Mapping[str, Any], s_data: Mapping[str, Any], g_met: Mapping[Any, Any], s_met: Mapping[Any, Any],
                      g_smet: Mapping[Any, Any], s_smet: Mapping[Any, Any], draws: int, seed: int, chunk: int) -> Dict[str, List[List[Any]]]:
    np, main_sl, nan_f = _np(), dict(BANDS)[MAIN_BAND], float("nan")
    bands_r, leads_r, mbands_r, weights_r, paired_r = [], [], [], [], []
    for ds, st_d, n_yr, methods, pairs, data, met, smet in (
        ("godas", "post", N_GODAS_YEARS, GODAS_METHODS, GODAS_PAIRS, g_data, g_met, g_smet),
        ("soda", "dev", N_SODA_YEARS, SODA_METHODS, SODA_PAIRS, s_data, s_met, s_smet),
    ):
        bands_r.extend([ds, bn, season, m, st, (sl.stop - sl.start) * (N_SEASONS if season == "ALL" else 1), n_yr]
                       + _mvals(met[(m, st)], (sl, slice(None) if season == "ALL" else SEASONS_3.index(season)), f"{ds} {bn} {m}")
                       for bn, sl in BANDS for season in SEASON_LABELS for m, st in methods)
        leads_r.extend([ds, ld, "ALL", m, st, N_SEASONS, n_yr] + _mvals(met[(m, st)], (li, slice(None)), f"{ds} L{ld} {m}")
                       for li, ld in enumerate(LEADS) for m, st in methods)
        mbands_r.extend([ds, bn, "ALL", m, st_d, sd, (sl.stop - sl.start) * N_SEASONS, n_yr]
                        + _mvals(smet[(m, st_d)], (si, sl, slice(None)), f"{ds} {bn} {m} S{sd}")
                        for m in MULTI_SEED_METHODS for si, sd in enumerate(SEEDS) for bn, sl in BANDS)
        weights_r.extend([ds, bn, season, v, st_d, (sl.stop - sl.start) * (N_SEASONS if season == "ALL" else 1), n_yr, len(SEEDS)]
                         + [float(x) for x in (data["weights"][v][:, sl, :, :, :].mean(axis=(0, 1, 2, 3)) if season == "ALL"
                                               else data["weights"][v][:, sl, SEASONS_3.index(season), :, :].mean(axis=(0, 1, 2)))]
                         for v in VARIANTS for bn, sl in BANDS for season in SEASON_LABELS)
        keys = sorted({(a, ast) for a, ast, _, _ in pairs} | {(b, bst) for _, _, b, bst in pairs})
        br, bm = boot_band_stats({k: data["ens"][k] for k in keys}, data["truth"], block_indices(n_yr, BLOCK_YEARS, draws, seed), BANDS, chunk, True)
        pt = np.array([float(met[(a, ast)]["rmse"][main_sl, :].mean() - met[(b, bst)]["rmse"][main_sl, :].mean()) for a, ast, b, bst in pairs], dtype=np.float64)
        bt = np.column_stack([bm[(a, ast)][MAIN_BAND] - bm[(b, bst)][MAIN_BAND] for a, ast, b, bst in pairs])
        hw = float(np.percentile(np.max(np.abs(bt - pt[None, :]), axis=1), 95.0))
        for bn, sl in BANDS:
            for j, (a, ast, b, bst) in enumerate(pairs):
                ka, kb = (a, ast), (b, bst)
                dr, b_dr = float(met[ka]["r"][sl, :].mean() - met[kb]["r"][sl, :].mean()), br[ka][bn] - br[kb][bn]
                rl, rh = (nan_f, nan_f) if (math.isnan(dr) or bool(np.isnan(b_dr).any())) else tuple(float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
                dm, (ml, mh) = float(met[ka]["rmse"][sl, :].mean() - met[kb]["rmse"][sl, :].mean()), tuple(float(x) for x in np.percentile(bm[ka][bn] - bm[kb][bn], [2.5, 97.5]))
                sim: List[Any] = [len(pairs), hw, float(pt[j]) - hw, float(pt[j]) + hw] if bn == MAIN_BAND else ["", nan_f, nan_f, nan_f]
                paired_r.append([ds, bn, "ALL", a, ast, b, bst, BLOCK_YEARS, draws, n_yr, (sl.stop - sl.start) * N_SEASONS, dr, rl, rh, dm, ml, mh, *sim])
    return {"bands.csv": bands_r, "leads.csv": leads_r, "member_bands.csv": mbands_r, "weights.csv": weights_r, "paired.csv": paired_r}

def _serialize_csv(header: Sequence[str], rows: Sequence[Sequence[Any]], nan_cols: Sequence[str] = ()) -> str:
    allowed, buf = set(nan_cols), io.StringIO()
    w = csv.writer(buf, lineterminator="\n"); w.writerow(list(header))
    def _fmt(c: str, v: Any) -> str:
        if isinstance(v, (str, int)) and not isinstance(v, bool): return str(v)
        if isinstance(v, float) and math.isnan(v) and c in allowed: return ""
        if isinstance(v, float) and math.isfinite(v): return repr(0.0 if v == 0.0 else v)
        raise ValueError(f"Invalid CSV value {v!r} in col {c}")
    for i, row in enumerate(rows):
        if len(row) != len(header): raise ValueError(f"CSV row {i} length {len(row)} != {len(header)}")
        w.writerow([_fmt(c, v) for c, v in zip(header, row)])
    text = buf.getvalue()
    if _PATHLIKE.search(text): raise ValueError("Path-like string detected in CSV output")
    return text
def _ensure_safe_out(out: Path, repo_root: Path) -> Tuple[Path, Path]:
    out_p, res_dir = Path(out), (Path(repo_root) / "results").resolve()
    if out_p.resolve() == res_dir or res_dir in out_p.resolve().parents: raise ValueError("Refusing to write under results/")
    partial = out_p.with_name(out_p.name + ".partial")
    if out_p.exists() or out_p.is_symlink() or partial.exists() or partial.is_symlink(): raise FileExistsError("Output or .partial already exists")
    return out_p, partial

def run_scoring(runs_root: Path = Path("runs/routed-v1"), horizon_root: Path = Path("runs/horizon-v1"),
                grid_path: Path = Path("runs/lead-scores-v1/grid.npz"), reference_dir: Path = Path("runs/xro-alone-v1"),
                out: Path = Path("runs/routed-scores-v1"), draws: int = DEFAULT_DRAWS, seed: int = BOOTSTRAP_SEED,
                chunk: int = DEFAULT_CHUNK, repo_root: Path = REPO_ROOT) -> Path:
    """Validate, score, bootstrap, and atomically publish into a brand-new directory."""
    np = _np()
    if not (_is_int(draws) and draws >= 1 and _is_int(seed) and 0 <= seed < 2 ** 32 and _is_int(chunk) and chunk >= 1): raise ValueError("Invalid params")
    out_p, partial = _ensure_safe_out(out, repo_root)
    g_data, s_data, meta = load_all(runs_root, horizon_root, grid_path, reference_dir)
    g_met, s_met = ({k: compute_metrics(d["ens"][k], d["truth"]) for k in ms} for d, ms in ((g_data, GODAS_METHODS), (s_data, SODA_METHODS)))
    g_smet, s_smet = ({k: compute_metrics(a, np.broadcast_to(d["truth"][None, ...], a.shape)) for k, a in d["seeds"].items()} for d in (g_data, s_data))
    tables = _build_all_tables(g_data, s_data, g_met, s_met, g_smet, s_smet, draws, seed, chunk)
    specs = (("bands.csv", BANDS_HEADER, ("r",)), ("leads.csv", LEADS_HEADER, ("r",)), ("member_bands.csv", MEMBER_BANDS_HEADER, ("r",)),
             ("weights.csv", WEIGHTS_HEADER, ()), ("paired.csv", PAIRED_HEADER, ("delta_r", "r_low", "r_high", "sim_half_width", "sim_low", "sim_high")))
    out_p.parent.mkdir(parents=True, exist_ok=True); partial.mkdir(parents=False, exist_ok=False)
    try:
        csv_meta: Dict[str, Dict[str, Any]] = {}
        for fn, hdr, n_cols in specs:
            raw = _serialize_csv(hdr, tables[fn], n_cols).encode("utf-8")
            with (partial / fn).open("xb") as fh: fh.write(raw)
            csv_meta[fn] = {"rows": len(tables[fn]), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        audit = dict(meta, script_version=SCRIPT_VERSION, script_sha256=_sha256_file(Path(__file__)), schema_version=SCHEMA_VERSION,
                     n_godas_years=N_GODAS_YEARS, godas_year_range=[GODAS_FIRST_YEAR, GODAS_FIRST_YEAR + N_GODAS_YEARS - 1],
                     n_soda_years=N_SODA_YEARS, soda_year_range=[SODA_FIRST_YEAR, SODA_FIRST_YEAR + N_SODA_YEARS - 1],
                     weights_note=WEIGHTS_NOTE, csv_files=csv_meta,
                     undefined_r_cells={"godas": {f"{m}:{st}": int(np.isnan(g_met[(m, st)]["r"]).sum()) for m, st in GODAS_METHODS},
                                        "soda": {f"{m}:{st}": int(np.isnan(s_met[(m, st)]["r"]).sum()) for m, st in SODA_METHODS}},
                     undefined_r_seed_cells={"godas": {f"{m}:post": int(np.isnan(g_smet[(m, "post")]["r"]).sum()) for m in MULTI_SEED_METHODS},
                                             "soda": {f"{m}:dev": int(np.isnan(s_smet[(m, "dev")]["r"]).sum()) for m in MULTI_SEED_METHODS}},
                     bootstrap={"generator": "numpy.random.RandomState([seed, block_years])", "seed": seed, "draws": draws, "chunk": chunk,
                                "block_years": BLOCK_YEARS, "ci": "percentile 2.5 and 97.5 (linear)", "simultaneous_band": MAIN_BAND,
                                "simultaneous_family": {"soda": len(SODA_PAIRS), "godas": len(GODAS_PAIRS)},
                                "simultaneous": "percentile 95 of max_j |boot_j - point_j| per dataset family"})
        check_json_clean(audit, max_list=22)
        with (partial / "audit.json").open("xb") as fh: fh.write((json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        if out_p.exists() or out_p.is_symlink(): raise FileExistsError("Output directory appeared during scoring")
        os.rename(str(partial), str(out_p))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True); raise
    return out_p

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score the 7-variant x 3-seed routed Nino3.4 runs.")
    for f, t, d in (("--runs-root", Path, Path("runs/routed-v1")), ("--horizon", Path, Path("runs/horizon-v1")), ("--grid", Path, Path("runs/lead-scores-v1/grid.npz")),
                    ("--reference", Path, Path("runs/xro-alone-v1")), ("--out", Path, Path("runs/routed-scores-v1")), ("--draws", int, DEFAULT_DRAWS), ("--seed", int, BOOTSTRAP_SEED), ("--chunk", int, DEFAULT_CHUNK)):
        p.add_argument(f, type=t, default=d)
    return p
def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    out = run_scoring(a.runs_root, a.horizon, a.grid, a.reference, a.out, a.draws, a.seed, a.chunk)
    print(f"wrote {len(os.listdir(str(out)))} files to {out.name}"); return 0
if __name__ == "__main__": sys.exit(main())
