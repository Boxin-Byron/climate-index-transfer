"""Score the 4-mode x 3-seed anchored Nino3.4 fine-tuning experiment (L=2..23).

Validates 12 frozen anchored runs (full, labels, readout, adapter x S42..S44),
horizon-v1 xro/both baselines, and grid.npz; enforces strict full-vs-xro parity
(<= 2e-5); averages 3 seeds before metrics; runs synchronized 3-year circular
block bootstrap on SODA (23y) and GODAS (34y, shared across godas_short,
godas_full, and post_vs_dev) with simultaneous 95% CIs on the 4-pair family.
"""
import argparse, csv, hashlib, io, json, math, os, re, shutil, sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_VERSION, SCHEMA_VERSION, REPO_ROOT = "anchored_score_v1", "anchored_v1", Path(__file__).resolve().parents[1]
MODES, SEEDS, IGNORED_TOP_DIRS = ("full", "labels", "readout", "adapter"), (42, 43, 44), ("smoke", "logs")
N_LEADS, N_SEASONS, LEADS = 22, 12, tuple(range(2, 24))
SEASONS_3 = tuple("JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split())
SEASON_LABELS, N_SODA_YEARS, SODA_FIRST_YEAR, N_GODAS_YEARS, GODAS_FIRST_YEAR = SEASONS_3 + ("ALL",), 23, 1950, 34, 1984
BANDS: Tuple[Tuple[str, slice], ...] = (("2-6", slice(0, 5)), ("7-12", slice(5, 11)), ("13-18", slice(11, 17)), ("19-23", slice(17, 22)), ("13-23", slice(11, 22)), ("2-23", slice(0, 22)))
MAIN_BAND, REQ_WEIGHTS, REQ_OUTPUTS = "13-23", ("dev_early.pt", "dev_final.pt", "post_early.pt", "post_final.pt"), ("dev.npz", "godas.npz")
DEV_KEYS_FULL, DEV_KEYS_OTHER = ("truth", "dev_early", "dev_final", "dev_mid"), ("truth", "dev_early", "dev_final")
GODAS_KEYS_FULL, GODAS_KEYS_OTHER = ("truth", "dev_early", "dev_final", "dev_mid", "post_early", "post_final", "post_mid"), ("truth", "dev_early", "dev_final", "post_early", "post_final")
FT_EPOCHS, FT_LR, WEIGHT_DECAY, GRAD_CLIP, FT_BATCH_SIZE = 10, 0.0005, 0.0001, 1.0, 20
EXP_STEPS, EXP_SPLITS = {"dev_early": 40, "dev_final": 460, "post_early": 50, "post_final": 620}, {"soda_dev_train": [0, 74], "soda_dev_val": [77, 100], "soda_post_train": [0, 100], "godas_eval": [2, 36]}
EXP_LAMBDA_LABELS, EXP_LAMBDA_PHYS = [0.0] * FT_EPOCHS, [0.5, 0.375, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
EXP_PHYS_MONTHS, TRUTH_TOL, FULL_PARITY_TOL, TINY = {"soda_dev_phys_months": 912, "soda_post_phys_months": 1224}, 1e-6, 2e-5, 1e-12
BOOTSTRAP_SEED, DEFAULT_DRAWS, DEFAULT_CHUNK, BLOCK_YEARS, METRIC_COLS = 20261225, 10000, 500, 3, ("r", "rmse", "mae", "bias", "sd_ratio")
MULTI_SEED_METHODS = ("pre", "both_pre", "full_early", "full_final", "labels_early", "labels_final", "readout_early", "readout_final", "adapter_early", "adapter_final", "full_mid", "out_mid")
SODA_METHODS, GODAS_METHODS = MULTI_SEED_METHODS, MULTI_SEED_METHODS + ("old", "ham")
COMMON_PAIRS: Tuple[Tuple[str, str], ...] = (("full_final", "pre"), ("pre", "both_pre"), ("full_early", "full_final"), ("labels_early", "labels_final"), ("labels_final", "full_final"), ("readout_final", "full_final"), ("readout_final", "pre"), ("adapter_final", "readout_final"), ("adapter_final", "full_final"), ("adapter_final", "pre"), ("full_mid", "full_final"), ("out_mid", "full_mid"))
GODAS_EXTRA_PAIRS: Tuple[Tuple[str, str], ...] = (("pre", "old"), ("pre", "ham"), ("adapter_final", "old"), ("adapter_final", "ham"))
SODA_PAIRS, GODAS_PAIRS, PRIMARY_PAIRS = COMMON_PAIRS, COMMON_PAIRS + GODAS_EXTRA_PAIRS, (("adapter_final", "full_final"), ("adapter_final", "pre"), ("adapter_final", "old"), ("adapter_final", "ham"))
BANDS_HEADER, LEADS_HEADER = ("dataset", "band", "season", "method", "cells", "n_years", *METRIC_COLS), ("dataset", "lead", "season", "method", "cells", "n_years", *METRIC_COLS)
MEMBER_BANDS_HEADER, MEMBER_LEADS_HEADER = ("dataset", "band", "season", "method", "seed", "cells", "n_years", *METRIC_COLS), ("dataset", "lead", "season", "method", "seed", "cells", "n_years", *METRIC_COLS)
PRIMARY_HEADER = tuple("dataset band season metric a b block_years draws n_years cells delta ci_low ci_high sim_family_size sim_half_width sim_low sim_high seed42_delta seed43_delta seed44_delta".split())
PAIRED_HEADER = tuple("dataset band season a b block_years draws n_years cells delta_r r_low r_high delta_rmse rmse_low rmse_high sim_family_size sim_half_width sim_low sim_high".split())
POST_VS_DEV_HEADER = tuple("dataset band season mode a_branch b_branch a_steps b_steps block_years draws n_years cells delta_r r_low r_high delta_rmse rmse_low rmse_high".split())
POST_VS_DEV_NOTE = "post_vs_dev.csv compares godas_full post_final (620 steps, SODA 1873-1972) minus godas_short dev_final (460 steps, SODA 1873-1946) on the same 34 GODAS years (1984-2017) using the synchronized GODAS block bootstrap; this contrast reflects a joint change of training span and update count."
EARLY_STEP_NOTE = "Early checkpoints at 40 steps (dev) and 50 steps (post) are update-matched checkpoints within epoch 1, not a full epoch."
GODAS_SHORT_BASELINE_NOTE = "In godas_short, the external old baseline was trained on SODA through 1972 whereas godas_short dev models were fine-tuned on SODA through 1946."
_HEX64, _PATHLIKE = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"[A-Za-z]:[\\/]|[\\/]")

def _np() -> Any:
    import numpy as np; return np
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _close(v: Any, x: float) -> bool: return _is_num(v) and abs(float(v) - x) <= 1e-12
def _is_hex64(v: Any) -> bool: return isinstance(v, str) and bool(_HEX64.match(v))
def _is_clean_name(v: Any) -> bool: return isinstance(v, str) and bool(v) and v not in (".", "..") and not _PATHLIKE.search(v)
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
    want_m, want_s = set(MODES), {f"S{s}" for s in SEEDS}
    have_m = {p.name for p in root.iterdir() if not (p.name in IGNORED_TOP_DIRS and p.is_dir())}
    if have_m != want_m: raise ValueError(f"mode dir mismatch: missing={sorted(want_m - have_m)}, extra={sorted(have_m - want_m)}")
    for mode in MODES:
        mdir = root / mode
        if not mdir.is_dir() or {p.name for p in mdir.iterdir()} != want_s or any(not (mdir / sd).is_dir() for sd in want_s): raise ValueError(f"{mode}: seed dir mismatch")
def _verify_sha_map(rdir: Path, smap: Any, label: str, required_keys: Sequence[str] = ()) -> Dict[str, str]:
    if not isinstance(smap, dict) or not smap or not set(required_keys).issubset(smap): raise ValueError(f"{label} sha256 map missing required keys")
    for fn, want in smap.items():
        if not _is_clean_name(fn) or not _is_hex64(want): raise ValueError(f"{label} invalid entry: {fn!r}")
        p = rdir / fn
        if not p.is_file() or p.stat().st_size <= 0 or _sha256_file(p) != want: raise ValueError(f"{label} sha256 mismatch: {fn}")
    return dict(smap)
def _check_common_meta(info: Any, expected_name: str, seed: int, allow_mode: bool = False) -> Optional[str]:
    if not isinstance(info, dict): raise ValueError("run.json must be a JSON object")
    check_json_clean(info, max_list=None, check_paths=False)
    if allow_mode and "mode" in info and "variant" in info and info["mode"] != info["variant"]: raise ValueError("mode and variant disagree")
    got = (info["mode"] if "mode" in info else info.get("variant")) if allow_mode else info.get("variant")
    if (info.get("status") != "completed" or info.get("smoke", False) is not False or info.get("synthetic", False) is not False or info.get("error") is not None or got != expected_name or not _is_int(info.get("seed")) or info["seed"] != seed):
        raise ValueError("invalid status/smoke/synthetic/error/mode/seed")
    if allow_mode:
        if info.get("schema_version") != SCHEMA_VERSION: raise ValueError("schema_version mismatch")
        return SCHEMA_VERSION
    if "schema_version" in info and not _is_clean_name(info["schema_version"]): raise ValueError("schema_version must be non-empty clean string")
    return str(info["schema_version"]) if "schema_version" in info else None
def _extract_steps(info: Mapping[str, Any], hp: Mapping[str, Any]) -> Dict[str, int]:
    for es in (box["early_steps"] for box in (hp, info) if "early_steps" in box):
        if not (isinstance(es, dict) and set(es) == {"dev", "post"} and _is_int(es["dev"]) and es["dev"] == EXP_STEPS["dev_early"] and _is_int(es["post"]) and es["post"] == EXP_STEPS["post_early"]): raise ValueError("early_steps mismatch")
    def _flat(d: Mapping[str, Any]) -> Optional[Dict[str, int]]:
        als = {"dev_early": ("dev_early_step", "dev_early"), "dev_final": ("dev_total_steps", "dev_final_step", "dev_final"), "post_early": ("post_early_step", "post_early"), "post_final": ("post_total_steps", "post_final_step", "post_final")}
        found = {k: next((d[ak] for ak in aks if ak in d), None) for k, aks in als.items()}
        if not any(v is not None for v in found.values()): return None
        if not all(_is_int(v) for v in found.values()): raise ValueError("step counts must be plain ints")
        return {k: int(v) for k, v in found.items()}
    for obj in (box[k] for box in (info, hp) for k in ("steps", "update_steps") if k in box):
        if not isinstance(obj, dict): raise ValueError("steps container must be a dict")
        if "dev" in obj or "post" in obj:
            dv, pv = obj.get("dev"), obj.get("post")
            if not (isinstance(dv, dict) and isinstance(pv, dict)): raise ValueError("nested steps require dev and post dicts")
            got: Dict[str, int] = {}
            for b, d in (("dev", dv), ("post", pv)):
                ev, fv = next((d[k] for k in ("early_step", "early") if k in d), None), next((d[k] for k in ("total_steps", "final", "final_step") if k in d), None)
                if not (_is_int(ev) and _is_int(fv)) or ("early_epoch" in d and not (_is_int(d["early_epoch"]) and d["early_epoch"] == 1)) or ("steps_per_epoch" in d and not (_is_int(d["steps_per_epoch"]) and d["steps_per_epoch"] * FT_EPOCHS == fv)):
                    raise ValueError(f"nested step metadata invalid for {b}")
                got[f"{b}_early"], got[f"{b}_final"] = int(ev), int(fv)
        else:
            got_f = _flat(obj)
            if got_f is None: raise ValueError("steps container missing step keys")
            got = got_f
        if got != EXP_STEPS: raise ValueError(f"step counts mismatch: {got} != {EXP_STEPS}")
        return got
    for res in (r for box in (hp, info) for r in (_flat(box),) if r is not None):
        if res != EXP_STEPS: raise ValueError(f"step counts mismatch: {res} != {EXP_STEPS}")
        return res
    raise ValueError("missing required step counts")
def _extract_params(info: Mapping[str, Any], mode: str) -> Dict[str, int]:
    raw, tr, tot = (info["trainable_parameters"] if "trainable_parameters" in info else info.get("parameters")), None, None
    def _from_dict(d: Mapping[str, Any], tr_v: int) -> Optional[int]:
        if "trainable" in d and not (_is_int(d["trainable"]) and d["trainable"] == tr_v): raise ValueError("parameters.trainable mismatch")
        t_v = d.get("total")
        if t_v is not None and not _is_int(t_v): raise ValueError("parameters.total invalid")
        if "frozen" in d and not (t_v is not None and _is_int(d["frozen"]) and d["frozen"] == int(t_v) - tr_v): raise ValueError("parameters.frozen mismatch")
        return int(t_v) if t_v is not None else None
    if _is_int(raw) and raw > 0:
        tr = int(raw)
        if "trainable_parameters" in info and "parameters" in info:
            alt = info["parameters"]
            if _is_int(alt): tot = int(alt)
            elif isinstance(alt, dict): tot = _from_dict(alt, tr)
            else: raise ValueError("parameters must be int or dict")
    elif isinstance(raw, dict) and _is_int(raw.get("trainable")) and raw["trainable"] > 0:
        tr = int(raw["trainable"]); tot = _from_dict(raw, tr)
    if tr is None: raise ValueError("trainable_parameters/parameters missing or invalid")
    if tot is not None:
        if (mode in ("full", "labels") and tr != tot) or (mode in ("readout", "adapter") and not (tr < tot)): raise ValueError(f"{mode}: trainable/total invariant failed")
        return {"trainable": tr, "total": tot, "frozen": tot - tr}
    return {"trainable": tr}

def validate_anchored_run_json(info: Any, mode: str, seed: int, rdir: Path, expected_source: Mapping[str, str]) -> Tuple[str, Dict[str, str], Dict[str, int]]:
    sv = _check_common_meta(info, mode, seed, allow_mode=True)
    if sv is None or any(not (rdir / fn).is_file() or (rdir / fn).stat().st_size <= 0 for fn in (*REQ_WEIGHTS, *REQ_OUTPUTS)): raise ValueError("Missing/empty required file")
    hp = info["hyperparams"] if "hyperparams" in info else info.get("config")
    if not isinstance(hp, dict): raise ValueError("hyperparams/config must be a dict")
    ep, lr, bs = (hp["ft_epochs"] if "ft_epochs" in hp else hp.get("epochs")), (hp["ft_lr"] if "ft_lr" in hp else hp.get("lr")), (hp["ft_batch_size"] if "ft_batch_size" in hp else hp.get("batch_size"))
    if not (_is_int(ep) and ep == FT_EPOCHS and _close(lr, FT_LR) and _close(hp.get("weight_decay"), WEIGHT_DECAY) and _close(hp.get("grad_clip"), GRAD_CLIP) and _is_int(bs) and bs == FT_BATCH_SIZE): raise ValueError("hyperparams scalar mismatch")
    for k, chk in (("order_seed", lambda v: _is_int(v) and v == seed + 1), ("deterministic", lambda v: v is True), ("threads", lambda v: _is_int(v) and v == 1)):
        if not ((k in hp or k in info) and chk(hp[k] if k in hp else info[k])): raise ValueError(f"missing or invalid {k}")
    if "adapter_init_seed" in hp and ((mode == "adapter" and not (_is_int(hp["adapter_init_seed"]) and hp["adapter_init_seed"] == seed + 20)) or (mode != "adapter" and hp["adapter_init_seed"] is not None)): raise ValueError("adapter_init_seed mismatch")
    sp = hp["splits"] if "splits" in hp else info.get("splits")
    if not (isinstance(sp, dict) and set(sp) == set(EXP_SPLITS) and all(isinstance(sp[k], list) and len(sp[k]) == 2 and all(_is_int(x) for x in sp[k]) and sp[k] == w for k, w in EXP_SPLITS.items())): raise ValueError("splits missing or mismatch")
    ls, want_ls = (hp["lambda_schedule"] if "lambda_schedule" in hp else info.get("lambda_schedule")), (EXP_LAMBDA_LABELS if mode == "labels" else EXP_LAMBDA_PHYS)
    ok_l = lambda seq: isinstance(seq, list) and len(seq) == FT_EPOCHS and all(_close(a, b) for a, b in zip(seq, want_ls))
    if not (ok_l(ls) or (isinstance(ls, dict) and set(ls) == {"dev", "post"} and ok_l(ls["dev"]) and ok_l(ls["post"]))): raise ValueError("lambda_schedule missing or mismatch")
    samp = info["samples"] if "samples" in info else hp.get("samples")
    if not (isinstance(samp, dict) and set(EXP_PHYS_MONTHS).issubset(samp) and all((samp[k] is None if mode == "labels" else (_is_int(samp[k]) and samp[k] == w)) for k, w in EXP_PHYS_MONTHS.items())): raise ValueError("samples phys_months missing or mismatch")
    _extract_steps(info, hp); params = _extract_params(info, mode)
    if "source_xro" in info:
        sx = info["source_xro"]
        if not (isinstance(sx, dict) and sx.get("variant") == "xro" and _is_int(sx.get("seed")) and sx["seed"] == seed and sx.get("pre_pt_sha256") == expected_source["pre.pt"] and sx.get("run_json_sha256") == expected_source["run.json"]): raise ValueError("source_xro mismatch")
    if "output_keys" in info:
        ok_m, wd, wg = info["output_keys"], (DEV_KEYS_FULL if mode == "full" else DEV_KEYS_OTHER), (GODAS_KEYS_FULL if mode == "full" else GODAS_KEYS_OTHER)
        if not (isinstance(ok_m, dict) and set(ok_m) == set(REQ_OUTPUTS) and all(isinstance(ok_m[fn], list) and all(isinstance(x, str) for x in ok_m[fn]) and len(ok_m[fn]) == len(wk) and set(ok_m[fn]) == set(wk) for fn, wk in (("dev.npz", wd), ("godas.npz", wg)))): raise ValueError("output_keys mismatch")
    if "sha256" in info and not isinstance(info["sha256"], dict): raise ValueError("sha256 must be a dict")
    sha = info.get("sha256") if isinstance(info.get("sha256"), dict) else {}
    w_ver = _verify_sha_map(rdir, sha["weights"] if "weights" in sha else info.get("weight_sha256"), "sha256.weights", REQ_WEIGHTS)
    _verify_sha_map(rdir, sha["outputs"] if "outputs" in sha else info.get("output_sha256"), "sha256.outputs", REQ_OUTPUTS)
    rc = sha.get("code")
    if not isinstance(rc, dict) or not rc or not all(_is_clean_name(k) and _is_hex64(v) for k, v in rc.items()): raise ValueError("sha256.code missing or invalid")
    src = next((v for v in (sha.get("source"), sha.get("source_pre"), sha.get("pre"), info.get("source_pre_sha256"), info.get("source_sha256")) if v is not None), None)
    if isinstance(src, str):
        if not _is_hex64(src) or src != expected_source["pre.pt"]: raise ValueError("source pre.pt sha256 mismatch")
    elif isinstance(src, dict):
        if (not _is_hex64(src.get("pre.pt")) or src["pre.pt"] != expected_source["pre.pt"] or ("run.json" in src and (not _is_hex64(src["run.json"]) or src["run.json"] != expected_source["run.json"])) or not all(_is_clean_name(k) and _is_hex64(v) for k, v in src.items())): raise ValueError("sha256.source mismatch")
    else: raise ValueError("Missing source pre.pt sha256 digest")
    proof = info["save_before_eval_proof"] if "save_before_eval_proof" in info else info.get("freeze_proof")
    t0, t1, t2 = (proof.get("weights_saved_at_monotonic"), proof.get("dev_eval_started_at_monotonic"), proof.get("godas_opened_at_monotonic")) if isinstance(proof, dict) else (None, None, None)
    if (not isinstance(proof, dict) or proof.get("weights_saved_before_eval") is not True or proof.get("weights_unchanged_after_eval") is not True or proof.get("godas_opened") is not True or not (_is_num(t0) and _is_num(t1) and _is_num(t2) and float(t0) <= float(t1) <= float(t2))):
        raise ValueError("save_before_eval_proof invalid or timestamps out of order")
    if not (_verify_sha_map(rdir, proof.get("pre_eval_weight_sha256"), "pre_eval_weight", REQ_WEIGHTS) == _verify_sha_map(rdir, proof.get("post_eval_weight_sha256"), "post_eval_weight", REQ_WEIGHTS) == w_ver): raise ValueError("pre/post eval weight sha256 mismatch")
    losses = next((info[k] for k in ("epoch_losses", "losses", "train_curves") if k in info), None)
    if not isinstance(losses, dict) or not {"dev", "post"}.issubset(losses): raise ValueError("training curves missing or invalid")
    for st in ("dev", "post"):
        if not isinstance(losses[st], list) or len(losses[st]) != FT_EPOCHS or any(
            not ((bool([k for k in ("loss", "obs_mse") if k in it]) and all(_is_num(it[k]) and float(it[k]) >= 0.0 for k in ("loss", "obs_mse") if k in it)
                  and ("distill_mse" not in it or (it["distill_mse"] is None if mode == "labels" else (_is_num(it["distill_mse"]) and float(it["distill_mse"]) >= 0.0))))
                 if isinstance(it, dict) else (_is_num(it) and float(it) >= 0.0)) for it in losses[st]): raise ValueError(f"Invalid training curves for {st}")
    elap = info["elapsed_seconds"] if "elapsed_seconds" in info else info.get("elapsed")
    if not isinstance(elap, dict) or not elap or not all(_is_num(v) and float(v) >= 0.0 for v in elap.values()): raise ValueError("elapsed_seconds missing or invalid")
    return sv, dict(rc), params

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
def _check_truths(s_t: Any, g_t: Any, ref_s: Any, ref_g: Any) -> Tuple[Any, float, float]:
    np = _np()
    if bool(np.any(s_t.std(axis=-1) <= TINY)) or bool(np.any(g_t.std(axis=-1) <= TINY)): raise ValueError("zero-variance truth")
    ref_s = s_t.copy() if ref_s is None else ref_s; ds, dg = float(np.abs(s_t - ref_s).max()), float(np.abs(g_t - ref_g).max())
    if ds > TRUTH_TOL or dg > TRUTH_TOL: raise ValueError(f"truth mismatch ({ds:.3e},{dg:.3e})")
    return ref_s, ds, dg
def _load_horizon_baselines(hroot: Path, grid_truth: Any) -> Tuple[Dict[str, Any], Dict[int, Dict[str, str]], Dict[str, Optional[str]], float, float]:
    np, out = _np(), {k: [] for k in ("xro_s_pre", "xro_s_dev", "xro_g_pre", "xro_g_post", "both_s_pre", "both_g_pre")}
    xro_src, sv_map, ref_soda, max_s, max_g = {}, {}, None, 0.0, 0.0
    for hv in ("xro", "both"):
        svs = set()
        for seed in SEEDS:
            tag, rdir = f"horizon/{hv}/S{seed}", Path(hroot) / hv / f"S{seed}"; rj = rdir / "run.json"
            if (rdir / "failed.json").exists() or not rj.is_file(): raise ValueError(f"{tag}: failed.json or missing run.json")
            try:
                info = _load_json_strict(rj); svs.add(_check_common_meta(info, hv, seed, allow_mode=False)); sha = info.get("sha256")
                if not isinstance(sha, dict): raise ValueError("horizon sha256 must be a dict")
                _verify_sha_map(rdir, sha.get("outputs"), "horizon.outputs", REQ_OUTPUTS)
                if hv == "xro": xro_src[seed] = {"pre.pt": _verify_sha_map(rdir, sha.get("weights"), "horizon.weights", ("pre.pt",))["pre.pt"], "run.json": _sha256_file(rj)}
                dev_a, god_a = load_npz_strict(rdir / "dev.npz", {k: (N_LEADS, N_SEASONS, N_SODA_YEARS) for k in ("truth", "pre", "dev")}), load_npz_strict(rdir / "godas.npz", {k: (N_LEADS, N_SEASONS, N_GODAS_YEARS) for k in ("truth", "pre", "post")})
                ref_soda, ds, dg = _check_truths(dev_a["truth"], god_a["truth"], ref_soda, grid_truth); max_s, max_g = max(max_s, ds), max(max_g, dg)
            except (ValueError, OSError) as exc: raise ValueError(f"{tag}: {exc}") from exc
            if hv == "xro": out["xro_s_pre"].append(dev_a["pre"]); out["xro_s_dev"].append(dev_a["dev"]); out["xro_g_pre"].append(god_a["pre"]); out["xro_g_post"].append(god_a["post"])
            else: out["both_s_pre"].append(dev_a["pre"]); out["both_g_pre"].append(god_a["pre"])
        if len(svs) != 1: raise ValueError(f"horizon/{hv}: inconsistent schema_version")
        sv_map[f"horizon_{hv}"] = next(iter(svs))
    return {**{k: np.stack(v) for k, v in out.items()}, "ref_soda": ref_soda}, xro_src, sv_map, max_s, max_g
def load_all(runs_root: Path, horizon_root: Path, grid_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate anchored runs, horizon xro/both baselines, and grid.npz."""
    np, runs_root, grid_path = _np(), Path(runs_root), Path(grid_path); check_runs_listing(runs_root)
    grid = load_npz_strict(grid_path, {k: (23, N_SEASONS, N_GODAS_YEARS) for k in ("truth", "post", "ham")}, exact_keys=False); grid_truth = grid["truth"][1:]
    if bool(np.any(grid_truth.std(axis=-1) <= TINY)): raise ValueError("grid.npz truth has zero-variance cell")
    hb, xro_src, sv_map, max_s, max_g = _load_horizon_baselines(horizon_root, grid_truth); ref_soda = hb["ref_soda"]
    s_seeds, gs_seeds, gf_seeds = ({"pre": hb["xro_s_pre"], "both_pre": hb["both_s_pre"]}, {"pre": hb["xro_g_pre"], "both_pre": hb["both_g_pre"]}, {"pre": hb["xro_g_pre"], "both_pre": hb["both_g_pre"]})
    code_hashes, params_by_mode, fp_items = {}, {}, []
    for mode in MODES:
        d_sh = {k: (N_LEADS, N_SEASONS, N_SODA_YEARS) for k in (DEV_KEYS_FULL if mode == "full" else DEV_KEYS_OTHER)}
        g_sh = {k: (N_LEADS, N_SEASONS, N_GODAS_YEARS) for k in (GODAS_KEYS_FULL if mode == "full" else GODAS_KEYS_OTHER)}
        buf: Dict[str, List[Any]] = {k: [] for k in ("se", "sf", "gse", "gsf", "gfe", "gff", *(("sm", "gsm", "gfm") if mode == "full" else ()))}
        for seed in SEEDS:
            tag, rdir = f"{mode}/S{seed}", runs_root / mode / f"S{seed}"
            if (rdir / "failed.json").exists() or not (rdir / "run.json").is_file(): raise ValueError(f"{tag}: failed.json or missing run.json")
            try:
                _, cmap, p_info = validate_anchored_run_json(_load_json_strict(rdir / "run.json"), mode, seed, rdir, xro_src[seed])
                dev_a, god_a = load_npz_strict(rdir / "dev.npz", d_sh), load_npz_strict(rdir / "godas.npz", g_sh)
                _, ds, dg = _check_truths(dev_a["truth"], god_a["truth"], ref_soda, grid_truth); max_s, max_g = max(max_s, ds), max(max_g, dg)
            except (ValueError, OSError) as exc: raise ValueError(f"{tag}: {exc}") from exc
            if params_by_mode.setdefault(mode, p_info) != p_info: raise ValueError(f"{tag}: parameter count mismatch")
            code_hashes[json.dumps(cmap, sort_keys=True)] = cmap
            for bk, src_d, sk in (("se", dev_a, "dev_early"), ("sf", dev_a, "dev_final"), ("gse", god_a, "dev_early"), ("gsf", god_a, "dev_final"), ("gfe", god_a, "post_early"), ("gff", god_a, "post_final")): buf[bk].append(src_d[sk])
            if mode == "full": buf["sm"].append(dev_a["dev_mid"]); buf["gsm"].append(god_a["dev_mid"]); buf["gfm"].append(god_a["post_mid"])
            fp_items.append((mode, f"S{seed}", _sha256_file(rdir / "run.json"), _sha256_file(rdir / "dev.npz"), _sha256_file(rdir / "godas.npz")))
        for dst, ek, fk in ((s_seeds, "se", "sf"), (gs_seeds, "gse", "gsf"), (gf_seeds, "gfe", "gff")): dst[f"{mode}_early"], dst[f"{mode}_final"] = np.stack(buf[ek]), np.stack(buf[fk])
        if mode == "full": s_seeds["full_mid"], gs_seeds["full_mid"], gf_seeds["full_mid"] = np.stack(buf["sm"]), np.stack(buf["gsm"]), np.stack(buf["gfm"])
    if len(code_hashes) != 1: raise ValueError("inconsistent sha256.code across anchored runs")
    sv_map["anchored"] = SCHEMA_VERSION
    for sd_map in (s_seeds, gs_seeds, gf_seeds): sd_map["out_mid"] = 0.5 * sd_map["pre"] + 0.5 * sd_map["full_final"]
    parity: Dict[str, Any] = {"tol": FULL_PARITY_TOL, "all_within_tol": True, "soda": {}, "godas": {}}
    for ds, f_arr, x_arr in (("soda", s_seeds["full_final"], hb["xro_s_dev"]), ("godas", gf_seeds["full_final"], hb["xro_g_post"])):
        for lbl, ax, bx in (*((f"S{sd}", f_arr[i], x_arr[i]) for i, sd in enumerate(SEEDS)), ("ensemble", f_arr.mean(axis=0), x_arr.mean(axis=0))):
            d = ax - bx; mx = float(np.abs(d).max()); ok = bool(mx <= FULL_PARITY_TOL)
            parity[ds][lbl] = {"max_abs_diff": mx, "mean_abs_diff": float(np.abs(d).mean()), "rmse_diff": float(np.sqrt((d * d).mean())), "within_tol": ok}
            if not ok:
                parity["all_within_tol"] = False
                if lbl != "ensemble": raise ValueError(f"full parity exceeded {FULL_PARITY_TOL:.0e} on {ds} {lbl} (max_abs_diff={mx:.3e})")
    s_ens, gs_ens, gf_ens = ({m: sd[m].mean(axis=0) for m in MULTI_SEED_METHODS} for sd in (s_seeds, gs_seeds, gf_seeds))
    for ens in (gs_ens, gf_ens): ens["old"], ens["ham"] = grid["post"][1:].copy(), grid["ham"][1:].copy()
    fp = hashlib.sha256()
    for item in sorted(fp_items): fp.update(("\0".join(item) + "\n").encode("utf-8"))
    datasets = {"soda": {"truth": ref_soda.copy(), "ens": s_ens, "seeds": s_seeds, "n_years": N_SODA_YEARS, "methods": SODA_METHODS},
                "godas_short": {"truth": grid_truth.copy(), "ens": gs_ens, "seeds": gs_seeds, "n_years": N_GODAS_YEARS, "methods": GODAS_METHODS},
                "godas_full": {"truth": grid_truth.copy(), "ens": gf_ens, "seeds": gf_seeds, "n_years": N_GODAS_YEARS, "methods": GODAS_METHODS}}
    meta = {"n_modes": len(MODES), "n_seeds": len(SEEDS), "n_runs": len(MODES) * len(SEEDS), "modes": list(MODES), "seeds": list(SEEDS), "schema_versions": sv_map,
            "parameters_by_mode": params_by_mode, "code_sha256": next(iter(code_hashes.values())), "input_fingerprint": fp.hexdigest(), "grid_sha256": _sha256_file(grid_path),
            "full_parity": parity, "tolerances": {"truth": TRUTH_TOL, "full_parity": FULL_PARITY_TOL}, "max_deviations": {"soda_truth_vs_ref": max_s, "godas_truth_vs_grid": max_g}}
    return datasets, meta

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
    out_rmse, out_r = ({k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in f_sl} for k in preds}, {k: {bn: np.empty(draws, dtype=np.float64) for bn, _ in f_sl} for k in preds} if need_r else {})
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
def _pair_cis(met_a: Mapping[str, Any], met_b: Mapping[str, Any], br_a: Any, br_b: Any, bm_a: Any, bm_b: Any, sl: slice) -> Tuple[float, float, float, float, float, float]:
    np, nan_f = _np(), float("nan")
    dr, b_dr = float(met_a["r"][sl, :].mean() - met_b["r"][sl, :].mean()), br_a - br_b
    rl, rh = (nan_f, nan_f) if (math.isnan(dr) or bool(np.isnan(b_dr).any())) else tuple(float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
    dm, (ml, mh) = float(met_a["rmse"][sl, :].mean() - met_b["rmse"][sl, :].mean()), tuple(float(x) for x in np.percentile(bm_a - bm_b, [2.5, 97.5]))
    return dr, rl, rh, dm, ml, mh
def _build_all_tables(datasets: Mapping[str, Any], emet: Mapping[str, Dict[str, Any]], smet: Mapping[str, Dict[str, Any]], draws: int, seed: int, chunk: int) -> Dict[str, List[List[Any]]]:
    np, main_sl, nan_f = _np(), dict(BANDS)[MAIN_BAND], float("nan")
    bands_r, leads_r, mbands_r, mleads_r, primary_r, paired_r = [], [], [], [], [], []
    for ds in ("soda", "godas_short", "godas_full"):
        n_yr, methods, met, sm = datasets[ds]["n_years"], datasets[ds]["methods"], emet[ds], smet[ds]
        bands_r.extend([ds, bn, season, m, (sl.stop - sl.start) * (N_SEASONS if season == "ALL" else 1), n_yr] + _mvals(met[m], (sl, slice(None) if season == "ALL" else SEASONS_3.index(season)), f"{ds} {bn} {m}") for bn, sl in BANDS for season in SEASON_LABELS for m in methods)
        leads_r.extend([ds, ld, "ALL", m, N_SEASONS, n_yr] + _mvals(met[m], (li, slice(None)), f"{ds} L{ld} {m}") for li, ld in enumerate(LEADS) for m in methods)
        mbands_r.extend([ds, bn, "ALL", m, sd, (sl.stop - sl.start) * N_SEASONS, n_yr] + _mvals(sm[m], (si, sl, slice(None)), f"{ds} {bn} {m} S{sd}") for m in MULTI_SEED_METHODS for si, sd in enumerate(SEEDS) for bn, sl in BANDS)
        mleads_r.extend([ds, ld, "ALL", m, sd, N_SEASONS, n_yr] + _mvals(sm[m], (si, li, slice(None)), f"{ds} L{ld} {m} S{sd}") for m in MULTI_SEED_METHODS for si, sd in enumerate(SEEDS) for li, ld in enumerate(LEADS))
    s_br, s_bm = boot_band_stats(datasets["soda"]["ens"], datasets["soda"]["truth"], block_indices(N_SODA_YEARS, BLOCK_YEARS, draws, seed), BANDS, chunk, True)
    g_br, g_bm = boot_band_stats({(gds, m): datasets[gds]["ens"][m] for gds in ("godas_short", "godas_full") for m in GODAS_METHODS}, datasets["godas_full"]["truth"], block_indices(N_GODAS_YEARS, BLOCK_YEARS, draws, seed), BANDS, chunk, True)
    pt4 = np.array([float(emet["godas_full"][a]["rmse"][main_sl, :].mean() - emet["godas_full"][b]["rmse"][main_sl, :].mean()) for a, b in PRIMARY_PAIRS], dtype=np.float64)
    bt4 = np.column_stack([g_bm[("godas_full", a)][MAIN_BAND] - g_bm[("godas_full", b)][MAIN_BAND] for a, b in PRIMARY_PAIRS])
    hw = float(np.percentile(np.max(np.abs(bt4 - pt4[None, :]), axis=1), 95.0))
    sim_lookup = {pair: (len(PRIMARY_PAIRS), hw, float(pt4[j]) - hw, float(pt4[j]) + hw) for j, pair in enumerate(PRIMARY_PAIRS)}
    for j, (a, b) in enumerate(PRIMARY_PAIRS):
        lo, hi = (float(x) for x in np.percentile(bt4[:, j], [2.5, 97.5]))
        ra = [float(smet["godas_full"][a]["rmse"][si, main_sl, :].mean()) for si in range(len(SEEDS))]
        rb = [float(smet["godas_full"][b]["rmse"][si, main_sl, :].mean()) for si in range(len(SEEDS))] if b in smet["godas_full"] else [float(emet["godas_full"][b]["rmse"][main_sl, :].mean())] * len(SEEDS)
        primary_r.append(["godas_full", MAIN_BAND, "ALL", "rmse", a, b, BLOCK_YEARS, draws, N_GODAS_YEARS, (main_sl.stop - main_sl.start) * N_SEASONS, float(pt4[j]), lo, hi, len(PRIMARY_PAIRS), hw, float(pt4[j]) - hw, float(pt4[j]) + hw, ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]])
    for ds, n_yr, pairs in (("soda", N_SODA_YEARS, SODA_PAIRS), ("godas_short", N_GODAS_YEARS, GODAS_PAIRS), ("godas_full", N_GODAS_YEARS, GODAS_PAIRS)):
        for bn, sl in BANDS:
            for a, b in pairs:
                ka, kb, br, bm = (a, b, s_br, s_bm) if ds == "soda" else ((ds, a), (ds, b), g_br, g_bm)
                sim: List[Any] = list(sim_lookup[(a, b)]) if (ds == "godas_full" and bn == MAIN_BAND and (a, b) in sim_lookup) else ["", nan_f, nan_f, nan_f]
                paired_r.append([ds, bn, "ALL", a, b, BLOCK_YEARS, draws, n_yr, (sl.stop - sl.start) * N_SEASONS, *_pair_cis(emet[ds][a], emet[ds][b], br[ka][bn], br[kb][bn], bm[ka][bn], bm[kb][bn], sl), *sim])
    pvd_r = [["godas", bn, "ALL", mode, "post", "dev", EXP_STEPS["post_final"], EXP_STEPS["dev_final"], BLOCK_YEARS, draws, N_GODAS_YEARS, (sl.stop - sl.start) * N_SEASONS,
              *_pair_cis(emet["godas_full"][f"{mode}_final"], emet["godas_short"][f"{mode}_final"], g_br[("godas_full", f"{mode}_final")][bn], g_br[("godas_short", f"{mode}_final")][bn], g_bm[("godas_full", f"{mode}_final")][bn], g_bm[("godas_short", f"{mode}_final")][bn], sl)] for mode in MODES for bn, sl in BANDS]
    return {"bands.csv": bands_r, "leads.csv": leads_r, "member_bands.csv": mbands_r, "member_leads.csv": mleads_r, "primary.csv": primary_r, "paired.csv": paired_r, "post_vs_dev.csv": pvd_r}

def _serialize_csv(header: Sequence[str], rows: Sequence[Sequence[Any]], nan_cols: Sequence[str] = ()) -> str:
    allowed, buf = set(nan_cols), io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(list(header))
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
def run_scoring(runs_root: Path = Path("runs/anchored-v1"), horizon_root: Path = Path("runs/horizon-v1"), grid_path: Path = Path("runs/lead-scores-v1/grid.npz"),
                out: Path = Path("runs/anchored-scores-v1"), draws: int = DEFAULT_DRAWS, seed: int = BOOTSTRAP_SEED, chunk: int = DEFAULT_CHUNK, repo_root: Path = REPO_ROOT) -> Path:
    """Validate, score, bootstrap, and atomically publish into a brand-new directory."""
    np = _np()
    if not (_is_int(draws) and draws >= 1 and _is_int(seed) and 0 <= seed < 2 ** 32 and _is_int(chunk) and chunk >= 1): raise ValueError("Invalid params")
    out_p, partial = _ensure_safe_out(out, repo_root); datasets, meta = load_all(runs_root, horizon_root, grid_path)
    emet = {ds: {m: compute_metrics(d["ens"][m], d["truth"]) for m in d["methods"]} for ds, d in datasets.items()}
    smet = {ds: {m: compute_metrics(a, np.broadcast_to(d["truth"][None, ...], a.shape)) for m, a in d["seeds"].items()} for ds, d in datasets.items()}
    tables = _build_all_tables(datasets, emet, smet, draws, seed, chunk)
    specs = (("bands.csv", BANDS_HEADER, ("r",)), ("leads.csv", LEADS_HEADER, ("r",)), ("member_bands.csv", MEMBER_BANDS_HEADER, ("r",)), ("member_leads.csv", MEMBER_LEADS_HEADER, ("r",)),
             ("primary.csv", PRIMARY_HEADER, ()), ("paired.csv", PAIRED_HEADER, ("delta_r", "r_low", "r_high", "sim_half_width", "sim_low", "sim_high")), ("post_vs_dev.csv", POST_VS_DEV_HEADER, ("delta_r", "r_low", "r_high")))
    out_p.parent.mkdir(parents=True, exist_ok=True); partial.mkdir(parents=False, exist_ok=False)
    try:
        csv_meta: Dict[str, Dict[str, Any]] = {}
        for fn, hdr, n_cols in specs:
            raw = _serialize_csv(hdr, tables[fn], n_cols).encode("utf-8")
            with (partial / fn).open("xb") as fh: fh.write(raw)
            csv_meta[fn] = {"rows": len(tables[fn]), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        audit = dict(meta, script_version=SCRIPT_VERSION, schema_version=SCHEMA_VERSION, script_sha256=_sha256_file(Path(__file__)), n_godas_years=N_GODAS_YEARS, godas_year_range=[GODAS_FIRST_YEAR, GODAS_FIRST_YEAR + N_GODAS_YEARS - 1],
                     n_soda_years=N_SODA_YEARS, soda_year_range=[SODA_FIRST_YEAR, SODA_FIRST_YEAR + N_SODA_YEARS - 1], csv_files=csv_meta,
                     undefined_r_cells={ds: {m: int(np.isnan(emet[ds][m]["r"]).sum()) for m in datasets[ds]["methods"]} for ds in ("soda", "godas_short", "godas_full")},
                     undefined_r_seed_cells={ds: {m: int(np.isnan(smet[ds][m]["r"]).sum()) for m in MULTI_SEED_METHODS} for ds in ("soda", "godas_short", "godas_full")},
                     bootstrap={"generator": "numpy.random.RandomState([seed, block_years])", "seed": seed, "draws": draws, "chunk": chunk, "block_years": BLOCK_YEARS, "ci": "percentile 2.5 and 97.5 (linear)",
                                "simultaneous_dataset": "godas_full", "simultaneous_band": MAIN_BAND, "simultaneous_family_size": len(PRIMARY_PAIRS), "simultaneous": "percentile 95 of max_j |boot_j - point_j| across 4 godas_full L=13-23 RMSE pairs", "synchronized_godas": True},
                     post_vs_dev_note=POST_VS_DEV_NOTE, early_step_note=EARLY_STEP_NOTE, godas_short_baseline_note=GODAS_SHORT_BASELINE_NOTE)
        check_json_clean(audit, max_list=22)
        with (partial / "audit.json").open("xb") as fh: fh.write((json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        if out_p.exists() or out_p.is_symlink(): raise FileExistsError("Output directory appeared during scoring")
        os.rename(str(partial), str(out_p))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True); raise
    return out_p
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score the 4-mode x 3-seed anchored Nino3.4 runs.")
    for f, t, d in (("--runs-root", Path, Path("runs/anchored-v1")), ("--horizon", Path, Path("runs/horizon-v1")), ("--grid", Path, Path("runs/lead-scores-v1/grid.npz")),
                    ("--out", Path, Path("runs/anchored-scores-v1")), ("--draws", int, DEFAULT_DRAWS), ("--seed", int, BOOTSTRAP_SEED), ("--chunk", int, DEFAULT_CHUNK)): p.add_argument(f, type=t, default=d)
    return p
def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    out = run_scoring(a.runs_root, a.horizon, a.grid, a.out, a.draws, a.seed, a.chunk)
    print(f"wrote {len(os.listdir(str(out)))} files to {out.name}"); return 0
if __name__ == "__main__": sys.exit(main())
