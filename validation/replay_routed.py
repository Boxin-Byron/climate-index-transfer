"""Independent read-only replay audit for routed/gated Nino3.4 runs (L=2..23).

Verifies horizon source checkpoints, 21 routed runs (7 variants x 3 seeds),
manifests/hashes/freeze proofs, frozen XRO full/cut reference alignment, CPU
replay for dev/post branches, and 10-fold blocked cross-fit verification.
Stdlib-only top level; Python 3.9 compatible; never imports training/scoring.
"""
import argparse, inspect, json, math, os, re, shutil, sys
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

AUDIT_SCHEMA_VERSION, REPO_ROOT = "routed_audit_v1", Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = ("static", "calendar", "dual", "full_only", "cut_only", "shrink", "plain")
SEEDS: Tuple[int, ...] = (42, 43, 44)
TASKS: Tuple[Tuple[str, int], ...] = tuple((v, s) for v in VARIANTS for s in SEEDS)
N_LEADS, N_SEASONS, N_STATES, N_CHANNELS, OVERLAP_MONTHS = 22, 12, 10, 4, 24
SODA_DEV_TRAIN, SODA_DEV_VAL, SODA_POST_TRAIN, GODAS_EVAL = (0, 74), (77, 100), (0, 100), (2, 36)
DEFAULT_ATOL, EVAL_BATCH, DEFAULT_FOLDS, TRUTH_REF_TOL = 2e-5, 64, 10, 1e-6
ZERO_CHANNELS: Dict[str, Tuple[int, ...]] = {"plain": (1, 2, 3), "shrink": (1, 2), "full_only": (2,), "cut_only": (1,), "static": (), "calendar": (), "dual": ()}
NPZ_KEYS, IGNORED_ROOT_DIRS = frozenset(("truth", "pred", "ocean", "full", "cut", "weights")), frozenset(("smoke", "logs"))
_HEX64, _PATHLIKE = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"[A-Za-z]:[\\/]|[\\/]|^~")
_PRE_KEYS, _RUN_KEYS = frozenset(("pre.pt", "pre_pt", "pre_pt_sha256", "pre_sha256", "horizon_pre_pt", "sha256")), frozenset(("run.json", "run_json", "run_json_sha256", "horizon_run_json", "horizon_run_json_sha256"))
FORMAL_SPEC: Dict[str, Any] = {"epochs": 10, "batch_size": 20, "ocean_lr": 0.0005, "gate_lr": 0.005, "weight_decay": 1e-4, "grad_clip": 1.0, "threads": 1, "folds": DEFAULT_FOLDS, "splits": {"soda_dev_train": list(SODA_DEV_TRAIN), "soda_dev_val": list(SODA_DEV_VAL), "soda_post_train": list(SODA_POST_TRAIN), "godas_eval": list(GODAS_EVAL)}, "samples": {"dev_val_issues": 297, "dev_val_valid_targets": 6072, "godas_issues": 429, "godas_valid_targets": 8976, "soda_dev_phys_months": 912, "soda_post_phys_months": 1224}}

def _req(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _is_num(v: Any) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
def _is_hex64(v: Any) -> bool: return isinstance(v, str) and bool(_HEX64.match(v))
def _file_sha256(path: Path) -> str: return sha256(Path(path).read_bytes()).hexdigest()
def _ensure_repo() -> None:
    if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))
def _load_json_strict(path: Path) -> Any:
    def _reject(tok: str) -> Any: raise ValueError(f"Non-standard JSON {tok!r} in {path.name}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)
def _pick(m: Mapping[str, Any], keys: Sequence[str]) -> Tuple[bool, Any]:
    for k in keys:
        if k in m: return True, m[k]
    return False, None
def _count_params(mod: Any) -> int: return sum(int(p.numel()) * (2 if p.is_complex() else 1) for p in mod.parameters())
def _cut_operator(coeff: Any) -> Any:
    c = coeff.copy(); c[:, :2, 2:N_STATES] = 0.0; c[:, 2:N_STATES, :2] = 0.0; return c
def _configure_torch() -> None:
    import torch; torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    if hasattr(torch, "get_num_interop_threads") and torch.get_num_interop_threads() != 1:
        with suppress(RuntimeError): torch.set_num_interop_threads(1)

def check_output_paths(out_dir: Path) -> Tuple[Path, Path]:
    """Reject results/ archive paths, existing --out, or stale <out>.partial."""
    out, res_root = Path(out_dir).expanduser().resolve(), (REPO_ROOT / "results").resolve()
    _req(out != res_root and res_root not in out.parents, "Refusing to write inside results/ archive")
    partial = out.with_name(out.name + ".partial")
    if out.exists() or partial.exists(): raise FileExistsError(f"Output or stale partial exists: {out.name}")
    return out, partial

def sanitize_json_payload(obj: Any, *, max_list_len: int = 25) -> None:
    """Reject path-like strings, non-finite numbers, and trajectory-sized lists."""
    if isinstance(obj, Mapping):
        for k, v in obj.items(): _req(isinstance(k, str) and not _PATHLIKE.search(k), f"Path-like key: {k!r}"); sanitize_json_payload(v, max_list_len=max_list_len)
    elif isinstance(obj, (list, tuple)):
        _req(len(obj) <= max_list_len and not (len(obj) > 4 and all(_is_num(x) for x in obj)), f"Disallowed list len {len(obj)}")
        for item in obj: sanitize_json_payload(item, max_list_len=max_list_len)
    elif isinstance(obj, str): _req(not _PATHLIKE.search(obj), "Path-like string rejected in audit JSON")
    elif isinstance(obj, float): _req(math.isfinite(obj), f"Non-finite float {obj!r}")
    elif obj is not None and not isinstance(obj, (bool, int)): raise ValueError(f"Unsupported JSON type {type(obj).__name__}")

def write_audit_atomic(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write sanitized audit.json via <out>.partial -> rename."""
    out, partial = check_output_paths(out_dir); sanitize_json_payload(payload); text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    partial.parent.mkdir(parents=True, exist_ok=True); partial.mkdir(parents=False, exist_ok=False)
    try:
        with (partial / "audit.json").open("x", encoding="utf-8", newline="\n") as fh: fh.write(text); fh.flush(); os.fsync(fh.fileno())
        if out.exists(): raise FileExistsError(f"Output appeared concurrently: {out.name}")
        os.rename(str(partial), str(out))
    except BaseException: shutil.rmtree(str(partial), ignore_errors=True); raise
    return out / "audit.json"

def verify_horizon_sources(horizon_dir: Path, seeds: Sequence[int] = SEEDS, *, model_cls: Optional[Any] = None, load_weights: bool = True) -> Dict[int, Dict[str, Any]]:
    """Verify --horizon/both/S{seed} run.json, pre.pt SHA256, and strict CPU load of pre.pt."""
    torch_mod, cls = None, model_cls
    if load_weights:
        import torch as torch_mod; _configure_torch()
        if cls is None: _ensure_repo(); from models.horizon import HorizonNet as cls
    out: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        hdir = Path(horizon_dir) / "both" / f"S{seed}"; run_p, pre_p = hdir / "run.json", hdir / "pre.pt"
        _req(hdir.is_dir() and not (hdir / "failed.json").exists() and run_p.is_file() and run_p.stat().st_size > 0 and pre_p.is_file() and pre_p.stat().st_size > 0, f"Horizon both/S{seed}: missing files or failed.json")
        info = _load_json_strict(run_p); mf = info.get("model_flags") if isinstance(info, dict) else None; sha = info.get("sha256") if isinstance(info, dict) else None
        rec_pre = sha["weights"].get("pre.pt") if isinstance(sha, Mapping) and isinstance(sha.get("weights"), Mapping) else None; act_pre = _file_sha256(pre_p)
        _req(isinstance(info, dict) and info.get("status") == "completed" and info.get("smoke") is False and info.get("variant") == "both" and _is_int(info.get("seed")) and info["seed"] == seed and info.get("distill_mode") is None and isinstance(mf, dict) and set(mf) == {"local", "state", "season"} and all(mf[k] is True for k in mf) and _is_hex64(rec_pre) and rec_pre == act_pre, f"Horizon both/S{seed}: manifest or pre.pt SHA256 mismatch")
        rec: Dict[str, Any] = {"pre_pt_sha256": act_pre, "horizon_run_json_sha256": _file_sha256(run_p)}
        if load_weights:
            sd = torch_mod.load(str(pre_p), map_location="cpu", weights_only=True); _req(isinstance(sd, Mapping), f"Horizon both/S{seed}/pre.pt must be state_dict")
            net = cls(True, True, True); net.load_state_dict(sd, strict=True); rec["parameters"] = _count_params(net)
        out[seed] = rec
    return out

def verify_routed_dirs(runs_root: Path, variants: Sequence[str] = VARIANTS, seeds: Sequence[int] = SEEDS) -> None:
    """Enforce exact variant x seed directory tree under --runs-root."""
    root, exp_s = Path(runs_root), {f"S{s}" for s in seeds}; _req(root.is_dir(), f"Runs root missing: {root.name}")
    kept = [p for p in root.iterdir() if not (p.is_dir() and p.name in IGNORED_ROOT_DIRS)]
    _req(all(p.is_dir() for p in kept) and {p.name for p in kept} == set(variants), f"Unexpected variant dirs: {sorted(p.name for p in kept)}")
    for v in variants: subs = list((root / v).iterdir()); _req(all(p.is_dir() for p in subs) and {p.name for p in subs} == exp_s, f"Unexpected seed dirs under {v}")

def _extract_source_hashes(info: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    sha = info.get("sha256") if isinstance(info.get("sha256"), Mapping) else {}
    pre_s, run_s = None, None
    for val in (sha.get("source"), info.get("source_sha256"), info.get("source"), sha):
        if isinstance(val, str) and pre_s is None: pre_s = val
        elif isinstance(val, Mapping):
            for k, v in val.items():
                if isinstance(v, str):
                    kl = str(k).lower()
                    if pre_s is None and (kl in _PRE_KEYS or kl.endswith(("/pre.pt", "\\pre.pt"))): pre_s = v
                    if run_s is None and (kl in _RUN_KEYS or kl.endswith(("/run.json", "\\run.json"))): run_s = v
    return pre_s or next((info[k] for k in ("pre_sha256", "pre_pt_sha256") if isinstance(info.get(k), str)), None), run_s

def check_routed_manifest(run_dir: Path, variant: str, seed: int, horizon_src: Mapping[str, Any], *, spec: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Verify routed task artifacts, run.json settings, hashes, losses, timing, and freeze proof."""
    _req(variant in ZERO_CHANNELS, f"Unknown variant {variant!r}")
    cfg, rdir, tag = (FORMAL_SPEC if spec is None else spec), Path(run_dir), f"{variant}/S{seed}"
    _req(rdir.is_dir() and not (rdir / "failed.json").exists() and all((rdir / f).is_file() and (rdir / f).stat().st_size > 0 for f in ("run.json", "dev.pt", "post.pt", "dev.npz", "godas.npz")), f"{tag}: missing artifact or failed.json")
    info = _load_json_strict(rdir / "run.json"); pre_s, run_s = _extract_source_hashes(info if isinstance(info, Mapping) else {})
    actual_w, actual_o = {f: _file_sha256(rdir / f) for f in ("dev.pt", "post.pt")}, {f: _file_sha256(rdir / f) for f in ("dev.npz", "godas.npz")}
    sha_blk = info.get("sha256") if isinstance(info, Mapping) and isinstance(info.get("sha256"), Mapping) else {}
    rec_w, rec_o, code_sha = (sha_blk.get("weights") if isinstance(sha_blk.get("weights"), Mapping) else (info.get("weights_sha256") if isinstance(info, Mapping) else None)), (sha_blk.get("outputs") if isinstance(sha_blk.get("outputs"), Mapping) else (info.get("outputs_sha256") if isinstance(info, Mapping) else None)), sha_blk.get("code")
    _req(isinstance(info, dict) and info.get("status") == "completed" and ("smoke" not in info or info["smoke"] is False) and info.get("variant") == variant and _is_int(info.get("seed")) and info["seed"] == seed and _is_hex64(pre_s) and pre_s == horizon_src["pre_pt_sha256"] and (run_s is None or (_is_hex64(run_s) and run_s == horizon_src["horizon_run_json_sha256"])) and isinstance(rec_w, Mapping) and dict(rec_w) == actual_w and isinstance(rec_o, Mapping) and dict(rec_o) == actual_o and (code_sha is None or (isinstance(code_sha, Mapping) and len(code_sha) > 0 and all(isinstance(k, str) and _is_hex64(v) for k, v in code_sha.items()))), f"{tag}: identity or SHA256 mismatch")
    _, hp = _pick(info, ("hyperparams", "config", "settings"))
    _req(isinstance(hp, Mapping) and ("deterministic" not in hp or hp["deterministic"] is True), f"{tag}: bad hyperparams")
    for keys, exp, is_i in ((("epochs", "ft_epochs"), cfg["epochs"], True), (("batch_size", "ft_batch_size"), cfg["batch_size"], True), (("threads",), cfg["threads"], True), (("ocean_lr", "ft_lr", "lr_ocean"), cfg["ocean_lr"], False), (("weight_decay",), cfg["weight_decay"], False), (("grad_clip",), cfg["grad_clip"], False)):
        ok, val = _pick(hp, keys); _req(ok and (_is_int(val) and val == int(exp) if is_i else _is_num(val) and math.isclose(float(val), float(exp), rel_tol=0.0, abs_tol=1e-12)), f"{tag}: invalid {keys[0]}")
    glr_ok, glr = _pick(hp, ("gate_lr", "lr_gate"))
    if variant != "plain": _req(glr_ok and _is_num(glr) and math.isclose(float(glr), float(cfg["gate_lr"]), rel_tol=0.0, abs_tol=1e-12), f"{tag}: invalid gate_lr")
    elif glr_ok and glr is not None: _req(_is_num(glr) and (math.isclose(float(glr), float(cfg["gate_lr"]), rel_tol=0.0, abs_tol=1e-12) or float(glr) == 0.0), f"{tag}: unexpected gate_lr")
    for keys, exp, p_null in ((("gate_seed", "gate_init_seed"), seed + 10, True), (("order_seed", "branch_seed", "train_seed"), seed + 1, False), (("folds", "crossfit_folds"), int(cfg["folds"]), True)):
        ok, val = _pick(hp, keys)
        if ok and not (p_null and variant == "plain" and val is None): _req(_is_int(val) and val == exp, f"{tag}: invalid {keys[0]}")
    splits, samples = (hp.get("splits") if isinstance(hp.get("splits"), Mapping) else info.get("splits")), (info.get("samples") if isinstance(info.get("samples"), Mapping) else {})
    _req(isinstance(splits, Mapping) and all(k in splits and isinstance(splits[k], list) and len(splits[k]) == 2 and all(_is_int(x) for x in splits[k]) and splits[k] == list(v) for k, v in cfg["splits"].items()) and splits["soda_dev_train"][1] + 3 <= splits["soda_dev_val"][0], f"{tag}: invalid splits/gap")
    for pk, sk in (("soda_dev_phys_months", "soda_dev_train"), ("soda_post_phys_months", "soda_post_train")):
        if pk in samples or pk in hp:
            pv = samples[pk] if pk in samples else hp[pk]
            if not (variant == "plain" and pv is None): _req(_is_int(pv) and pv == int(cfg["samples"][pk]) and pv == OVERLAP_MONTHS + 12 * splits[sk][1], f"{tag}: {pk} mismatch")
    _, losses = _pick(info, ("epoch_losses", "losses")); _, timing = _pick(info, ("elapsed_seconds", "timing")); _, prf = _pick(info, ("save_before_eval_proof", "freeze_proof"))
    _req(isinstance(losses, Mapping) and all(s in losses and isinstance(losses[s], list) and len(losses[s]) == int(cfg["epochs"]) for s in ("dev", "post")), f"{tag}: bad losses")
    for stg in ("dev", "post"):
        for idx, row in enumerate(losses[stg], start=1):
            if isinstance(row, Mapping): lv_ok, lv = _pick(row, ("loss", "obs_mse")); _req(("epoch" not in row or (_is_int(row["epoch"]) and row["epoch"] == idx)) and lv_ok and _is_num(lv) and float(lv) >= 0.0 and ("obs_mse" not in row or (_is_num(row["obs_mse"]) and float(row["obs_mse"]) >= 0.0)), f"{tag}: bad {stg} loss row")
            else: _req(_is_num(row) and float(row) >= 0.0, f"{tag}: bad {stg} numeric loss")
    t_s, t_d, t_g = (prf.get(k) if isinstance(prf, Mapping) else None for k in ("weights_saved_at_monotonic", "dev_eval_started_at_monotonic", "godas_opened_at_monotonic"))
    _req(isinstance(timing, Mapping) and len(timing) > 0 and all(_is_num(v) and float(v) >= 0.0 for v in timing.values()) and isinstance(prf, Mapping) and prf.get("weights_saved_before_eval") is True and prf.get("weights_unchanged_after_eval") is True and prf.get("godas_opened") is True and _is_num(t_s) and _is_num(t_g) and float(t_s) <= float(t_g) and (t_d is None or (_is_num(t_d) and float(t_s) <= float(t_d) <= float(t_g))) and isinstance(prf.get("pre_eval_weight_sha256"), Mapping) and isinstance(prf.get("post_eval_weight_sha256"), Mapping) and dict(prf["pre_eval_weight_sha256"]) == actual_w and dict(prf["post_eval_weight_sha256"]) == actual_w, f"{tag}: bad timing or freeze proof")
    return {"info": info, "code_sha": dict(code_sha) if isinstance(code_sha, Mapping) else None}

def _scatter_grid(vals: Any, row: Any, month: Any, valid: Any, first: int, n_years: int) -> Any:
    import numpy as np
    arr, (i_idx, l_idx) = np.asarray(vals, dtype=np.float32), np.nonzero(valid)
    t_row, t_mon, counts = row[i_idx, l_idx] - first, month[i_idx, l_idx], np.zeros((N_LEADS, N_SEASONS, n_years), dtype=np.int64)
    _req(bool(np.all((t_row >= 0) & (t_row < n_years) & (t_mon >= 0) & (t_mon < N_SEASONS))), "Scatter indices out of bounds")
    np.add.at(counts, (l_idx, t_mon, t_row), 1); _req(bool(np.all(counts == 1)), "Evaluation issue-to-grid mapping is not a bijection")
    grid = np.empty((N_LEADS, N_SEASONS, n_years) + arr.shape[2:], dtype=np.float32); grid[l_idx, t_mon, t_row] = arr[i_idx, l_idx]
    _req(bool(np.all(np.isfinite(grid))), "Non-finite values in scattered grid"); return np.ascontiguousarray(grid, dtype=np.float32)

def compute_frozen_grids(train_states: Any, eval_states: Any, eval_labels: Any, origins: Any, row: Any, month: Any, valid: Any, first: int, stop: int) -> Dict[str, Any]:
    """Fit frozen XRO full/cut operators on train_states and scatter onto evaluation grid."""
    import numpy as np; _ensure_repo(); from models.recharge import fit_operator, forecast, seasonal
    full_op, init_s, n_y = fit_operator(train_states, variant="xro"), eval_states[origins], stop - first
    full_iss, cut_iss = seasonal(forecast(full_op, init_s, origins)), seasonal(forecast(_cut_operator(full_op), init_s, origins))
    truth = np.ascontiguousarray(np.broadcast_to(eval_labels[first:stop].T[None, :, :], (N_LEADS, N_SEASONS, n_y)), dtype=np.float32)
    return {"truth": truth, "issue_full": full_iss, "issue_cut": cut_iss, "full": _scatter_grid(full_iss, row, month, valid, first, n_y), "cut": _scatter_grid(cut_iss, row, month, valid, first, n_y)}

def verify_reference_npz(ref_dir: Path, split: str, frozen: Mapping[str, Any], atol: float) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Verify --reference/{split}.npz against loaded truth and independently computed full/cut."""
    import numpy as np
    rpath = Path(ref_dir) / f"{split}.npz"; _req(rpath.is_file(), f"Missing reference file: {split}.npz")
    with np.load(str(rpath), allow_pickle=False) as z: ref = {k: np.array(z[k], copy=True) for k in ("truth", "xro", "decoupled") if k in z.files}
    _req(set(ref) == {"truth", "xro", "decoupled"}, f"Reference {split}.npz missing required keys"); errs: Dict[str, float] = {}
    for ck, rk, tol in (("truth", "truth", TRUTH_REF_TOL), ("full", "xro", atol), ("cut", "decoupled", atol)):
        arr = ref[rk]; _req(arr.shape == frozen["truth"].shape and bool(np.all(np.isfinite(arr))), f"Invalid ref {split}[{rk!r}]")
        err = float(np.max(np.abs(arr.astype(np.float64) - frozen[ck].astype(np.float64)))); _req(math.isfinite(err) and err <= tol, f"Ref {split}[{rk!r}] err={err:.3e}"); errs[f"{split}_{ck}_max_err"] = err
    return ref, errs

def _check_weights(w: Any, variant: str, tag: str) -> None:
    import numpy as np
    _req(w.ndim >= 2 and w.shape[-1] == N_CHANNELS and bool(np.all(np.isfinite(w))) and float(np.min(w)) >= -1e-6 and float(np.max(np.abs(np.sum(w, axis=-1, dtype=np.float64) - 1.0))) <= 1e-5, f"{tag}: simplex violation")
    for ch in ZERO_CHANNELS[variant]: _req(float(np.max(np.abs(w[..., ch]))) <= 1e-7, f"{tag}: forbidden channel {ch} non-zero")
    if variant == "plain": _req(float(np.max(np.abs(w[..., 0] - 1.0))) <= 1e-7, f"{tag}: plain channel 0 must be 1.0")

def _call_gate(gate: Any, o_t: Any, s_t: Any, ocean_t: Any, full_t: Any, cut_t: Any, variant: str, atol: float) -> Tuple[Any, Any]:
    import numpy as np, torch
    pnames = tuple(p.name for p in inspect.signature(gate.forward).parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
    dispatch = {("ocean", "physical", "origin", "states"): lambda: gate(ocean_t, torch.stack((full_t, cut_t), dim=-1), o_t, s_t), ("origin", "states"): lambda: gate(o_t, s_t), ("states", "origin"): lambda: gate(s_t, o_t), ("ocean", "full", "cut", "origin", "states"): lambda: gate(ocean_t, full_t, cut_t, o_t, s_t)}
    _req(pnames in dispatch, f"Unsupported Gate.forward signature: {pnames!r}"); res = dispatch[pnames]()
    pred_t, w_t = res if (isinstance(res, tuple) and len(res) == 2) else (None, res)
    bsz, w_np = int(ocean_t.shape[0]), w_t.detach().cpu().numpy().astype(np.float32, copy=False)
    _req(w_np.shape == (bsz, N_LEADS, N_CHANNELS), f"Unexpected gate weights shape {w_np.shape}"); _check_weights(w_np, variant, f"{variant}:gate_replay")
    w64 = w_np.astype(np.float64); blend = (w64[..., 0] * ocean_t.detach().cpu().numpy().astype(np.float64) + w64[..., 1] * full_t.detach().cpu().numpy().astype(np.float64) + w64[..., 2] * cut_t.detach().cpu().numpy().astype(np.float64)).astype(np.float32)
    if pred_t is not None:
        pred_np = pred_t.detach().cpu().numpy().astype(np.float32, copy=False)
        _req(pred_np.shape == (bsz, N_LEADS) and bool(np.all(np.isfinite(pred_np))) and float(np.max(np.abs(pred_np.astype(np.float64) - blend.astype(np.float64)))) <= atol, f"{variant}: gate pred vs blend mismatch")
    return blend, w_np

def replay_checkpoint(ckpt_path: Path, variant: str, fields: Any, states: Any, origins: Any, row: Any, month: Any, valid: Any, first: int, stop: int, issue_full: Any, issue_cut: Any, *, atol: float, model_cls: Any, gate_cls: Any) -> Tuple[Dict[str, Any], int, int]:
    """Load checkpoint with weights_only=True and replay ocean, weights, and pred on CPU."""
    import numpy as np, torch; _configure_torch()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    _req(isinstance(ckpt, Mapping) and set(ckpt.keys()) == {"ocean", "gate"} and isinstance(ckpt["ocean"], Mapping), f"{ckpt_path.name}: bad ckpt structure")
    ocean_net = model_cls(True, True, True); ocean_net.load_state_dict(ckpt["ocean"], strict=True); ocean_net.eval(); ocean_p = _count_params(ocean_net)
    if variant == "plain": _req(ckpt["gate"] is None, f"{ckpt_path.name}: plain must have gate=None"); gate, gate_p = None, 0
    else: _req(isinstance(ckpt["gate"], Mapping), f"{ckpt_path.name}: bad gate dict"); gate = gate_cls(variant); gate.load_state_dict(ckpt["gate"], strict=True); gate.eval(); gate_p = _count_params(gate)
    n_o = int(origins.size); _req(n_o > 0 and int(origins.min()) >= 2 and int(origins.max()) < len(fields), "Origin out of bounds")
    oc_iss, pr_iss, wt_iss = np.empty((n_o, N_LEADS), dtype=np.float32), np.empty((n_o, N_LEADS), dtype=np.float32), np.empty((n_o, N_LEADS, N_CHANNELS), dtype=np.float32)
    with torch.inference_mode():
        for a in range(0, n_o, EVAL_BATCH):
            b = min(a + EVAL_BATCH, n_o); o_b = origins[a:b]
            x_t, s_t, o_t = torch.from_numpy(np.ascontiguousarray(np.stack([fields[int(o) - 2 : int(o) + 1] for o in o_b]), dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(np.stack([states[int(o) - 2 : int(o) + 1] for o in o_b]), dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(o_b, dtype=np.int64))
            oc_t = ocean_net(x_t, o_t, s_t); oc_np = oc_t.detach().cpu().numpy().astype(np.float32, copy=False); _req(oc_np.shape == (b - a, N_LEADS) and bool(np.all(np.isfinite(oc_np))), "Invalid ocean replay"); oc_iss[a:b] = oc_np
            if gate is None: wt_iss[a:b], pr_iss[a:b] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), oc_np
            else: pr_iss[a:b], wt_iss[a:b] = _call_gate(gate, o_t, s_t, oc_t, torch.from_numpy(np.ascontiguousarray(issue_full[a:b], dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(issue_cut[a:b], dtype=np.float32)), variant, atol)
    return {k: _scatter_grid(v, row, month, valid, first, stop - first) for k, v in (("ocean", oc_iss), ("weights", wt_iss), ("pred", pr_iss))}, ocean_p, gate_p

def verify_routed_npz(npz_path: Path, variant: str, frozen: Mapping[str, Any], ref: Mapping[str, Any], replayed: Mapping[str, Any], atol: float) -> Dict[str, float]:
    """Verify saved NPZ keys, dtypes, shapes, truth, physics/reference match, weights, and replay."""
    import numpy as np
    with np.load(str(npz_path), allow_pickle=False) as z: _req(set(z.files) == NPZ_KEYS, f"{npz_path.name}: bad keys"); saved = {k: np.array(z[k], copy=True) for k in NPZ_KEYS}
    g_shape = tuple(frozen["truth"].shape)
    for k, arr in saved.items(): _req(arr.dtype == np.float32 and arr.shape == (g_shape + (N_CHANNELS,) if k == "weights" else g_shape) and bool(np.all(np.isfinite(arr))), f"{npz_path.name}[{k!r}]: bad array")
    _req(bool(np.array_equal(saved["truth"], frozen["truth"])), f"{npz_path.name}: truth mismatch"); _check_weights(saved["weights"], variant, f"{variant}:{npz_path.name}")
    w64 = saved["weights"].astype(np.float64); blend = w64[..., 0] * saved["ocean"].astype(np.float64) + w64[..., 1] * saved["full"].astype(np.float64) + w64[..., 2] * saved["cut"].astype(np.float64)
    _req(float(np.max(np.abs(saved["pred"].astype(np.float64) - blend))) <= atol, f"{npz_path.name}: saved pred vs blend mismatch"); errs: Dict[str, float] = {}
    for tag, target in (("full", frozen["full"]), ("full_ref", ref["xro"]), ("cut", frozen["cut"]), ("cut_ref", ref["decoupled"]), ("ocean", replayed["ocean"]), ("weights", replayed["weights"]), ("pred", replayed["pred"])):
        key = tag.replace("_ref", ""); err = float(np.max(np.abs(saved[key].astype(np.float64) - target.astype(np.float64)))); _req(math.isfinite(err) and err <= atol, f"{npz_path.name}[{tag}]: err={err:.3e}"); errs[key] = max(errs.get(key, 0.0), err)
    return errs

def independent_crossfit_xro(series: Any, origins: Any, folds: int = DEFAULT_FOLDS) -> Tuple[Any, Any, List[Dict[str, int]]]:
    """Independently compute 10-fold blocked cross-fit XRO full and cut seasonal forecasts."""
    import numpy as np; _ensure_repo(); from models.recharge import forecast, seasonal
    def _harm(th: Any) -> Any: return np.column_stack((np.ones_like(th), np.cos(th), np.sin(th), np.cos(2.0 * th), np.sin(2.0 * th)))
    s_raw, o_raw = np.asarray(series), np.asarray(origins)
    _req(s_raw.ndim == 2 and s_raw.shape[1] == N_STATES and s_raw.shape[0] >= 4 and s_raw.dtype != np.bool_ and (np.issubdtype(s_raw.dtype, np.integer) or np.issubdtype(s_raw.dtype, np.floating)) and o_raw.ndim == 1 and o_raw.size >= 1 and o_raw.dtype != np.bool_ and np.issubdtype(o_raw.dtype, np.integer), "Invalid cross-fit series/origins")
    s64, orig = s_raw.astype(np.float64, copy=False), o_raw.astype(np.int64, copy=False); n_time = int(s64.shape[0])
    _req(bool(np.all(np.isfinite(s64))) and int(orig[0]) >= 2 and int(orig[-1]) <= n_time - 2 and (orig.size == 1 or bool(np.all(np.diff(orig) > 0))) and _is_int(folds) and folds >= 2 and orig.size >= folds, f"Invalid series/origins/folds for T={n_time}")
    all_t, basis_ev = np.arange(n_time - 1, dtype=np.int64), _harm(2.0 * np.pi * np.arange(N_SEASONS, dtype=np.float64) / float(N_SEASONS))
    lin = tuple(range(N_STATES)); eq_cols = {eq: (lin + (10, 11) if eq == 0 else (lin + (12,) if eq == 5 else lin)) for eq in range(N_STATES)}
    ref_full, ref_cut, stats, pos = np.empty((int(orig.size), N_LEADS), dtype=np.float32), np.empty((int(orig.size), N_LEADS), dtype=np.float32), [], 0
    for fi, fold_o in enumerate(np.array_split(orig, folds)):
        lo, hi = int(fold_o[0]) - 2, int(fold_o[-1]) + OVERLAP_MONTHS; t_keep = all_t[(all_t + 1 < lo) | (all_t > hi)]
        x_c, x_n, n_k = s64[t_keep], s64[t_keep + 1], int(t_keep.size); basis_tr, full_c = _harm(2.0 * np.pi * ((t_keep % N_SEASONS).astype(np.float64) + 0.5) / float(N_SEASONS)), np.zeros((N_SEASONS, N_STATES, 13), dtype=np.float64)
        for eq, cols in eq_cols.items():
            n_a, n_p = len(cols), 5 * len(cols); _req(n_k >= n_p, f"Fold {fi} eq {eq}: {n_k} < {n_p}")
            with np.errstate(over="ignore", invalid="ignore"):
                feats = np.column_stack([x_c[:, c] if c < N_STATES else (x_c[:, 0] ** 2 if c == 10 else (x_c[:, 0] * x_c[:, 1] if c == 11 else x_c[:, 5] ** 2)) for c in cols])
                design, y_eq = (feats[:, :, None] * basis_tr[:, None, :]).reshape(n_k, n_p), 12.0 * (x_n[:, eq] - x_c[:, eq])
            _req(bool(np.all(np.isfinite(design))) and bool(np.all(np.isfinite(y_eq))), f"Fold {fi} eq {eq}: non-finite OLS")
            beta, _, rank, _ = np.linalg.lstsq(design, y_eq, rcond=None); _req(int(rank) == n_p and bool(np.all(np.isfinite(beta))), f"Fold {fi} eq {eq}: rank={rank}/{n_p}")
            monthly = basis_ev @ beta.reshape(n_a, 5).T; _req(bool(np.all(np.isfinite(monthly))), f"Fold {fi} eq {eq}: non-finite coeff")
            for ci, col_idx in enumerate(cols): full_c[:, eq, col_idx] = monthly[:, ci]
        end = pos + int(fold_o.size); ref_full[pos:end], ref_cut[pos:end] = seasonal(forecast(full_c, s64[fold_o], fold_o)), seasonal(forecast(_cut_operator(full_c), s64[fold_o], fold_o))
        stats.append({"fold": fi, "n_origins": int(fold_o.size), "o_min": int(fold_o[0]), "o_max": int(fold_o[-1]), "forbidden_lo": lo, "forbidden_hi": hi, "n_transitions": n_k}); pos = end
    return ref_full, ref_cut, stats

def verify_crossfit(series: Any, origins: Any, crossfit_fn: Callable[..., Any], *, folds: int = DEFAULT_FOLDS, atol: float = DEFAULT_ATOL) -> Dict[str, Any]:
    """Cross-check crossfit_states against independent_crossfit_xro with detailed diagnostics."""
    import numpy as np
    ref_full, ref_cut, stats = independent_crossfit_xro(series, origins, folds=folds); got = crossfit_fn(series, origins, folds=folds)
    if isinstance(got, Mapping) and "full" in got and "cut" in got: got_full, got_cut = np.asarray(got["full"]), np.asarray(got["cut"])
    elif isinstance(got, (tuple, list)) and len(got) == 2: got_full, got_cut = np.asarray(got[0]), np.asarray(got[1])
    else: arr = np.asarray(got); _req(arr.ndim == 3 and arr.shape == (len(origins), N_LEADS, 2), f"Unexpected crossfit shape {arr.shape}"); got_full, got_cut = arr[:, :, 0], arr[:, :, 1]
    _req(got_full.shape == ref_full.shape and got_cut.shape == ref_cut.shape and bool(np.all(np.isfinite(got_full))) and bool(np.all(np.isfinite(got_cut))), "Cross-fit shape/finiteness error")
    f_diff, c_diff = np.abs(got_full.astype(np.float64) - ref_full.astype(np.float64)), np.abs(got_cut.astype(np.float64) - ref_cut.astype(np.float64))
    f_err, c_err = float(np.max(f_diff)), float(np.max(c_diff))
    if f_err > atol or c_err > atol:
        wi, wl = np.unravel_index(int(np.argmax(np.maximum(f_diff, c_diff))), f_diff.shape); wo = int(np.asarray(origins)[wi])
        wf = next((s["fold"] for s in stats if s["o_min"] <= wo <= s["o_max"]), -1)
        raise ValueError(f"Cross-fit discrepancy (T={len(series)}, folds={folds}): full_max_err={f_err:.3e}, cut_max_err={c_err:.3e} > atol={atol:.3e}; worst_fold={wf}, worst_origin={wo}, worst_lead={wl + 2}")
    return {"n_months": int(len(series)), "n_origins": int(len(origins)), "folds": int(folds), "min_fold_transitions": min(s["n_transitions"] for s in stats), "full_max_err": f_err, "cut_max_err": c_err}

def audit_routed(runs_root: Path, data_dir: Path, horizon_dir: Path, reference_dir: Path, *, atol: float = DEFAULT_ATOL, spec: Optional[Mapping[str, Any]] = None, tasks: Optional[Sequence[Tuple[str, int]]] = None, load_source_fn: Optional[Callable[[Path, str], Tuple[Any, Any, Any]]] = None, issue_index_fn: Optional[Callable[[int, int, int, int], Tuple[Any, ...]]] = None, model_cls: Optional[Any] = None, gate_cls: Optional[Any] = None, crossfit_fn: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
    """Run full independent read-only replay audit for routed/gated Nino3.4 runs."""
    _req(_is_num(atol) and float(atol) >= 0.0, f"atol must be finite >= 0, got {atol!r}")
    atol_f, cfg, task_list = float(atol), (FORMAL_SPEC if spec is None else spec), (TASKS if tasks is None else tuple(tasks))
    _req(len(task_list) > 0, "Empty task list"); used_variants, used_seeds = tuple(dict.fromkeys(v for v, _ in task_list)), tuple(dict.fromkeys(s for _, s in task_list))
    if tasks is None: verify_routed_dirs(runs_root, VARIANTS, SEEDS)
    _ensure_repo()
    if load_source_fn is None or issue_index_fn is None: from scripts.horizon_data import issue_index as _ii, load_source as _ls; load_source_fn, issue_index_fn = (load_source_fn or _ls), (issue_index_fn or _ii)
    if model_cls is None: from models.horizon import HorizonNet as _hn; model_cls = _hn
    if gate_cls is None or crossfit_fn is None: from models.routed_forecast import Gate as _gt, crossfit_states as _cf; gate_cls, crossfit_fn = (gate_cls or _gt), (crossfit_fn or _cf)
    horizon_srcs = verify_horizon_sources(horizon_dir, used_seeds, model_cls=model_cls)
    (soda_f, soda_y, soda_s), (godas_f, godas_y, godas_s) = load_source_fn(Path(data_dir), "SODA"), load_source_fn(Path(data_dir), "GODAS")
    sr, gr = int(soda_y.shape[1]), int(godas_y.shape[1]); _req(soda_f.ndim == 5 and soda_y.shape == (1, sr, N_SEASONS) and soda_s.shape == (1, 12 * sr + OVERLAP_MONTHS, N_STATES) and godas_f.ndim == 5 and godas_y.shape == (1, gr, N_SEASONS) and godas_s.shape == (1, 12 * gr + OVERLAP_MONTHS, N_STATES), "Invalid source shapes")
    (dt0, dt1), (dv0, dv1), (pt0, pt1), (gd0, gd1) = (tuple(map(int, cfg["splits"][k])) for k in ("soda_dev_train", "soda_dev_val", "soda_post_train", "godas_eval"))
    dev_pm, post_pm, folds = OVERLAP_MONTHS + 12 * dt1, OVERLAP_MONTHS + 12 * pt1, int(cfg["folds"])
    (_, dev_o, dev_r, dev_m, dev_v), (_, god_o, god_r, god_m, god_v) = issue_index_fn(1, sr, dv0, dv1), issue_index_fn(1, gr, gd0, gd1)
    _req(dt0 == 0 and pt0 == 0 and int(dev_o.size) == int(cfg["samples"]["dev_val_issues"]) and int(dev_v.sum()) == int(cfg["samples"]["dev_val_valid_targets"]) and int(god_o.size) == int(cfg["samples"]["godas_issues"]) and int(god_v.sum()) == int(cfg["samples"]["godas_valid_targets"]) and int(dev_o.min()) - 2 >= dev_pm, "Eval counts or causal boundary mismatch")
    dev_fz, god_fz = compute_frozen_grids(soda_s[0, :dev_pm], soda_s[0], soda_y[0], dev_o, dev_r, dev_m, dev_v, dv0, dv1), compute_frozen_grids(soda_s[0, :post_pm], godas_s[0], godas_y[0], god_o, god_r, god_m, god_v, gd0, gd1)
    (dev_ref, dev_re), (god_ref, god_re) = verify_reference_npz(reference_dir, "dev", dev_fz, atol_f), verify_reference_npz(reference_dir, "godas", god_fz, atol_f)
    cf_dev, cf_post = verify_crossfit(soda_s[0, :dev_pm].copy(), issue_index_fn(1, sr, dt0, dt1)[1], crossfit_fn, folds=folds, atol=atol_f), verify_crossfit(soda_s[0, :post_pm].copy(), issue_index_fn(1, sr, pt0, pt1)[1], crossfit_fn, folds=folds, atol=atol_f)
    branches = (("dev", "dev.pt", "dev.npz", soda_f[0], soda_s[0], dev_o, dev_r, dev_m, dev_v, dv0, dv1, dev_fz, dev_ref), ("godas", "post.pt", "godas.npz", godas_f[0], godas_s[0], god_o, god_r, god_m, god_v, gd0, gd1, god_fz, god_ref))
    max_err, seen_code, gate_p_var, task_records = {f"{sp}_{k}": 0.0 for sp in ("dev", "godas") for k in ("ocean", "weights", "pred", "full", "cut")}, [], {}, []
    for variant, seed in task_list:
        rdir = Path(runs_root) / variant / f"S{seed}"; seen_code.append(check_routed_manifest(rdir, variant, seed, horizon_srcs[seed], spec=cfg)["code_sha"])
        rec: Dict[str, Any] = {"variant": variant, "seed": seed}; gp_pair: List[int] = []
        for sp, pt_fn, npz_fn, f0, s0, o, r, m, v, a0, a1, fz, ref in branches:
            rep, op, gp = replay_checkpoint(rdir / pt_fn, variant, f0, s0, o, r, m, v, a0, a1, fz["issue_full"], fz["issue_cut"], atol=atol_f, model_cls=model_cls, gate_cls=gate_cls)
            _req(op == horizon_srcs[seed]["parameters"], f"{variant}/S{seed}: ocean param mismatch"); gp_pair.append(gp)
            errs = verify_routed_npz(rdir / npz_fn, variant, fz, ref, rep, atol_f)
            for k, val in errs.items(): max_err[f"{sp}_{k}"] = max(max_err[f"{sp}_{k}"], val)
            rec[f"{sp}_pred_max_err"], rec[f"{sp}_weights_max_err"] = errs["pred"], errs["weights"]
        _req(gp_pair[0] == gp_pair[1], f"{variant}/S{seed}: dev/post gate param mismatch"); gate_p_var.setdefault(variant, set()).add(gp_pair[0])
        rec["ocean_params"], rec["gate_params"] = horizon_srcs[seed]["parameters"], gp_pair[0]; task_records.append(rec)
    nn_code = [c for c in seen_code if c is not None]
    _req(len(nn_code) in (0, len(seen_code)) and all(c == nn_code[0] for c in nn_code) and all(len(ps) == 1 for ps in gate_p_var.values()), "Aggregate consistency failed")
    report = {"schema_version": AUDIT_SCHEMA_VERSION, "status": "PASS", "atol": atol_f, "totals": {"tasks_verified": len(task_records), "checkpoints_replayed": 2 * len(task_records), "dev_cells_checked": len(task_records) * int(dev_fz["truth"].size), "godas_cells_checked": len(task_records) * int(god_fz["truth"].size)}, "horizon_sources": {f"S{s}": dict(horizon_srcs[s]) for s in used_seeds}, "reference_alignment": {**dev_re, **god_re}, "crossfit_verification": {"soda_dev": cf_dev, "soda_post": cf_post}, "max_errors": {**max_err, "overall": max(max_err.values())}, "tasks": task_records, "aggregate_checks": {"directory_layout_exact": bool(tasks is None), "variants_checked": len(used_variants), "horizon_sources_verified": True, "code_sha256_consistent": True, "gate_params_consistent_per_variant": True, "dev_truth_exact": True, "godas_truth_exact": True}}
    sanitize_json_payload(report); return report

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent read-only replay audit for routed/gated Nino3.4 runs.")
    for f, d in (("--runs-root", "runs/routed-v1"), ("--data", "data"), ("--horizon", "runs/horizon-v1"), ("--reference", "runs/xro-alone-v1"), ("--out", "runs/routed-replay-v1")): p.add_argument(f, type=Path, default=Path(d))
    p.add_argument("--atol", type=float, default=DEFAULT_ATOL); return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        check_output_paths(args.out); report = audit_routed(args.runs_root, args.data, args.horizon, args.reference, atol=args.atol)
        out_file = write_audit_atomic(args.out, report); tot = report["totals"]
        print(f"PASS: verified {tot['tasks_verified']} tasks ({tot['checkpoints_replayed']} ckpts, max_err={report['max_errors']['overall']:.3e}) -> {out_file}"); return 0
    except Exception as exc: print(f"FAIL: {exc}", file=sys.stderr); return 1

if __name__ == "__main__": sys.exit(main())
