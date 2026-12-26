"""Anchored multi-horizon Niño3.4 fine-tuning pipeline (L=2..23, 4 modes x 3 seeds).

Verifies completed horizon-v1 ``xro/S<seed>`` (``run.json`` + ``pre.pt`` only), fine-tunes
independent ``dev`` (SODA [0,74)) & ``post`` (SODA [0,100)) branches with update-matched
early snapshots, saves/hashes all 4 ``.pt`` state_dicts before eval or GODAS access, and
writes ``dev.npz``, ``godas.npz``, ``run.json``. Midpoints (``dev_mid``, ``post_mid``) are
computed in memory only for ``mode == "full"`` and never saved to ``.pt``. Stdlib-only imports.
"""
import argparse, json, math, os, sys, time
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION, REPO_ROOT = "anchored_v1", Path(__file__).resolve().parents[1]
MODES: Tuple[str, ...] = ("full", "labels", "readout", "adapter")
SEEDS: Tuple[int, ...] = (42, 43, 44)
N_LEADS, N_SEASONS, N_STATES, OVERLAP_MONTHS = 22, 12, 10, 24
FT_EPOCHS, FT_LR, WEIGHT_DECAY, GRAD_CLIP, FT_BATCH, EVAL_BATCH, ADAPTER_SEED_OFFSET = 10, 0.0005, 0.0001, 1.0, 20, 64, 20
DEFAULT_EARLY_STEPS: Dict[str, int] = {"dev": 40, "post": 50}
DEFAULT_SPLITS: Dict[str, Tuple[int, int]] = {"soda_dev_train": (0, 74), "soda_dev_val": (77, 100), "soda_post_train": (0, 100), "godas_eval": (2, 36)}
WEIGHT_FILENAMES: Dict[str, str] = {"dev_early": "dev_early.pt", "dev_final": "dev_final.pt", "post_early": "post_early.pt", "post_final": "post_final.pt"}
_HEX = frozenset("0123456789abcdef")
_EARLY_NOTE = "update-matched optimizer step snapshot captured mid-epoch without altering trajectory"

def _th(repo_root: Path = REPO_ROOT) -> Any:
    root_str = str(Path(repo_root))
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from scripts import train_horizon
    return train_horizon
def _is_int(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, int)
def _eq_num(v: Any, target: float) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isclose(float(v), target, rel_tol=0.0, abs_tol=1e-12)
def resolve_run_dir(out_root: Path, mode: str, seed: int) -> Path:
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    if not _is_int(seed) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed!r}")
    return Path(out_root) / mode / f"S{seed}"
def compute_code_sha256(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    th, root = _th(repo_root), Path(repo_root)
    rels = ("scripts/train_anchored.py", "models/anchored.py", "scripts/train_horizon.py", "scripts/horizon_data.py",
            "models/horizon.py", "models/recharge.py", "models/factorial.py", "indices/climate_indices.py")
    return {Path(r).name: th.file_sha256(root / r) for r in rels if (root / r).is_file()}
def _write_failed(run_dir: Path, record: Dict[str, Any], mode: str, seed: int, exc: BaseException) -> None:
    th, minimal = _th(), {"status": "failed", "mode": mode, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
    for payload in (dict(record, **minimal), minimal):
        with suppress(Exception):
            th.atomic_write_json(run_dir / "failed.json", payload)
            return

def verify_source_xro(horizon_dir: Path, seed: int, model_cls: Any, *, repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, Any], int, Dict[str, Any]]:
    """Strictly verify xro/S<seed>/run.json and pre.pt without touching dev/post/eval files."""
    if not _is_int(seed) or seed not in SEEDS:
        raise ValueError(f"Invalid seed {seed!r}")
    th, src_dir = _th(repo_root), Path(horizon_dir) / "xro" / f"S{seed}"
    run_path, pre_path = src_dir / "run.json", src_dir / "pre.pt"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source xro/S{seed} directory")
    if (src_dir / "failed.json").exists():
        raise ValueError(f"Source xro/S{seed} contains failed.json")
    if not run_path.is_file() or not pre_path.is_file():
        raise FileNotFoundError(f"Missing source xro/S{seed}/run.json or pre.pt")
    meta = json.loads(run_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Source run.json must be a JSON object")
    flags, hp, w_map, sha_map, proof = (meta.get(k) for k in ("model_flags", "hyperparams", "weights", "sha256", "save_before_eval_proof"))
    cmip = hp.get("splits", {}).get("cmip") if isinstance(hp, dict) and isinstance(hp.get("splits"), dict) else None
    pre_lam = hp.get("lambda_schedule", {}).get("pre") if isinstance(hp, dict) and isinstance(hp.get("lambda_schedule"), dict) else None
    exp_sha = sha_map.get("weights", {}).get("pre.pt") if isinstance(sha_map, dict) and isinstance(sha_map.get("weights"), dict) else None
    if not (meta.get("schema_version") == "horizon_v1" and meta.get("status") == "completed" and meta.get("smoke") is False
            and meta.get("variant") == "xro" and meta.get("distill_mode") == "xro" and _is_int(meta.get("seed")) and meta.get("seed") == seed
            and isinstance(flags, dict) and set(flags) == {"local", "state", "season"} and all(flags[k] is True for k in flags)
            and isinstance(hp, dict) and _is_int(hp.get("pre_epochs")) and hp.get("pre_epochs") == 24 and _eq_num(hp.get("pre_lr"), 0.002)
            and _is_int(hp.get("pre_batch_size")) and hp.get("pre_batch_size") == 128 and _eq_num(hp.get("weight_decay"), 0.0001)
            and _eq_num(hp.get("grad_clip"), 1.0) and hp.get("deterministic") is True and _is_int(hp.get("threads")) and hp.get("threads") == 1
            and isinstance(cmip, list) and len(cmip) == 2 and all(_is_int(x) for x in cmip) and cmip == [0, 141]
            and isinstance(pre_lam, list) and len(pre_lam) == 24 and all(_eq_num(x, 0.5) for x in pre_lam)
            and isinstance(w_map, dict) and w_map.get("pre") == "pre.pt"
            and isinstance(exp_sha, str) and len(exp_sha) == 64 and all(c in _HEX for c in exp_sha)
            and isinstance(proof, dict) and proof.get("weights_saved_before_eval") is True and proof.get("weights_unchanged_after_eval") is True
            and isinstance(proof.get("pre_eval_weight_sha256"), dict) and proof["pre_eval_weight_sha256"].get("pre.pt") == exp_sha
            and isinstance(proof.get("post_eval_weight_sha256"), dict) and proof["post_eval_weight_sha256"].get("pre.pt") == exp_sha):
        raise ValueError(f"Source xro/S{seed}/run.json failed metadata or proof checks")
    actual_sha = th.file_sha256(pre_path)
    if actual_sha != exp_sha:
        raise ValueError(f"Source xro/S{seed}/pre.pt SHA256 mismatch")
    import torch
    from models import anchored as _anc
    pre_state = _anc._clone_cpu_state(torch.load(pre_path, map_location="cpu", weights_only=True), "source pre.pt")
    rng_state = torch.get_rng_state()
    try:
        probe = model_cls(True, True, True)
    finally:
        torch.set_rng_state(rng_state)
    exp_sd = probe.state_dict()
    if set(pre_state.keys()) != set(exp_sd.keys()) or any(pre_state[k].shape != exp_sd[k].shape or pre_state[k].dtype != exp_sd[k].dtype for k in pre_state):
        raise ValueError("Source pre.pt keys, shapes, or tensor dtypes mismatch")
    probe.load_state_dict(pre_state, strict=True)
    n_params = th.count_parameters(probe)
    if not _is_int(meta.get("parameters")) or meta["parameters"] != n_params:
        raise ValueError(f"Source parameter count mismatch: {meta.get('parameters')!r} != {n_params}")
    return pre_state, int(n_params), {"variant": "xro", "seed": int(seed), "run_json_sha256": th.file_sha256(run_path), "pre_pt_sha256": actual_sha}

def _resolve_deps(mode: str, load_source_fn: Optional[Callable[..., Any]], issue_index_fn: Optional[Callable[..., Any]],
                  model_cls: Optional[Any], recharge_mod: Optional[Any], repo_root: Path) -> Tuple[Callable[..., Any], Callable[..., Any], Any, Optional[Any], Any]:
    root_str = str(Path(repo_root))
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from models import anchored as anchored_mod
    if load_source_fn is None or issue_index_fn is None:
        from scripts import horizon_data
        load_source_fn, issue_index_fn = load_source_fn or horizon_data.load_source, issue_index_fn or horizon_data.issue_index
    if model_cls is None:
        from models.horizon import HorizonNet as model_cls
    if recharge_mod is None and mode != "labels":
        from models import recharge as recharge_mod
    return load_source_fn, issue_index_fn, model_cls, recharge_mod, anchored_mod

def _train_anchored_stage(
    model: Any, fields: Any, labels: Any, states: Any, index: Tuple[Any, Any, Any, Any, Any],
    distill_targets: Optional[Any], lambdas: Sequence[float], lr: float, batch_size: int,
    weight_decay: float, grad_clip: float, order_seed: int, early_step: int, stage: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, int]]:
    import torch
    th, (member, origin, row, month, valid) = _th(), index
    n_issues = int(len(member))
    if n_issues < 1 or not lambdas:
        raise ValueError(f"Stage {stage!r} requires >=1 issue and >=1 epoch")
    steps_per_epoch = int(math.ceil(n_issues / float(batch_size)))
    total_steps, trainable = steps_per_epoch * len(lambdas), [p for p in model.parameters() if p.requires_grad]
    if not _is_int(early_step) or not (1 <= early_step < total_steps) or not trainable:
        raise ValueError(f"Invalid early_step={early_step!r} for total_steps={total_steps} or empty trainable params")
    f_t, y_t, s_t, m_t, o_t, r_t, mo_t, v_t = (torch.from_numpy(a) for a in (fields, labels, states, member, origin, row, month, valid))
    d_t, offsets = (torch.from_numpy(distill_targets) if distill_targets is not None else None), torch.tensor([-2, -1, 0], dtype=torch.long)
    model.train()
    torch.manual_seed(order_seed)
    gen, opt = torch.Generator().manual_seed(order_seed), torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    history, step, early_state, early_epoch = [], 0, None, None
    for ep, lam in enumerate(lambdas):
        perm, loss_s, obs_s, dist_s, valid_n = torch.randperm(n_issues, generator=gen), 0.0, 0.0, 0.0, 0
        for start in range(0, n_issues, batch_size):
            b = perm[start : start + batch_size]
            xb, sb, yb = th.gather_batch(f_t, y_t, s_t, m_t[b], o_t[b], r_t[b], mo_t[b], offsets)
            o_b, v_b = o_t[b], v_t[b]
            opt.zero_grad(set_to_none=True)
            pred = model(xb, o_b, sb)
            if pred.shape != yb.shape:
                raise ValueError(f"Model output shape {tuple(pred.shape)} != {tuple(yb.shape)}")
            loss, obs_mse, dist_mse = th.compute_batch_loss(pred, yb, v_b, float(lam), d_t[b] if d_t is not None else None, False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip, error_if_nonfinite=True)
            opt.step()
            step += 1
            if step == early_step:
                early_state, early_epoch = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep + 1
            n_v = int(v_b.sum().item())
            loss_s, obs_s, valid_n = loss_s + float(loss.item()) * n_v, obs_s + float(obs_mse.item()) * n_v, valid_n + n_v
            if dist_mse is not None:
                dist_s += float(dist_mse.item()) * n_v
        ep_loss, ep_obs, ep_dist = loss_s / valid_n, obs_s / valid_n, ((dist_s / valid_n) if d_t is not None else None)
        if not (math.isfinite(ep_loss) and math.isfinite(ep_obs) and (ep_dist is None or math.isfinite(ep_dist))):
            raise ValueError(f"Non-finite training loss at [{stage}] epoch {ep + 1}")
        history.append({"epoch": ep + 1, "lambda": float(lam), "loss": ep_loss, "obs_mse": ep_obs, "distill_mse": ep_dist})
        print(f"[{stage}] epoch {ep + 1}/{len(lambdas)} loss={ep_loss:.6f} obs_mse={ep_obs:.6f}", flush=True)
    if early_state is None or early_epoch is None or step != total_steps:
        raise RuntimeError(f"Failed to capture early snapshot at step {early_step} (ran {step}/{total_steps})")
    return history, early_state, {"early_step": int(early_step), "early_epoch": int(early_epoch), "steps_per_epoch": int(steps_per_epoch), "total_steps": int(total_steps)}

def _eval_model(anchored_mod: Any, th: Any, mode: str, pre_state: Mapping[str, Any], state_dict: Mapping[str, Any], seed: int, net_cls: Any) -> Any:
    net = anchored_mod.build_model("adapter" if mode == "adapter" else "full", pre_state if mode == "adapter" else state_dict, seed, model_cls=net_cls)
    if mode == "adapter":
        net.load_state_dict({k: v.detach().cpu().clone() for k, v in state_dict.items()}, strict=True)
    th._freeze_model(net)
    return net

def run_anchored(
    mode: str, seed: int, horizon: Path = Path("runs/horizon-v1"), out_root: Path = Path("runs/anchored-v1"),
    data: Path = Path("data"), *, load_source_fn: Optional[Callable[[Path, str], Tuple[Any, Any, Any]]] = None,
    issue_index_fn: Optional[Callable[[int, int, int, int], Tuple[Any, Any, Any, Any, Any]]] = None,
    model_cls: Optional[Any] = None, recharge_mod: Optional[Any] = None, splits: Optional[Mapping[str, Tuple[int, int]]] = None,
    ft_epochs: int = FT_EPOCHS, early_steps: Optional[Mapping[str, int]] = None, repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Run anchored SODA fine-tuning (dev/post) -> freeze/save -> eval. Never overwrites existing dir."""
    run_dir = resolve_run_dir(Path(out_root), mode, seed)
    if not _is_int(ft_epochs) or ft_epochs < 1:
        raise ValueError(f"ft_epochs must be a positive int, got {ft_epochs!r}")
    eff_splits, eff_early = dict(DEFAULT_SPLITS), dict(DEFAULT_EARLY_STEPS)
    for k, v in (splits or {}).items():
        if k not in DEFAULT_SPLITS or not isinstance(v, (tuple, list)) or len(v) != 2 or not (_is_int(v[0]) and _is_int(v[1])):
            raise ValueError(f"Invalid split {k}={v!r}")
        eff_splits[k] = (v[0], v[1])
    if eff_splits["soda_dev_val"][0] < eff_splits["soda_dev_train"][1] + 3:
        raise ValueError(f"SODA dev splits require vf >= ds + 3 (12*vf > 12*ds+25), got {eff_splits['soda_dev_train']} vs {eff_splits['soda_dev_val']}")
    for k, v in (early_steps or {}).items():
        if k not in DEFAULT_EARLY_STEPS or not _is_int(v) or v < 1:
            raise ValueError(f"Invalid early_step {k}={v!r}")
        eff_early[k] = int(v)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=False, exist_ok=False)
    th = _th(repo_root)
    lams = {s: ([0.0] * ft_epochs if mode == "labels" else th.lambda_schedule("xro", s, ft_epochs)) for s in ("dev", "post")}
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "status": "running", "mode": mode, "seed": int(seed), "source_xro": None, "parameters": None,
        "samples": {}, "steps": {}, "epoch_losses": {"dev": [], "post": []},
        "hyperparams": {"ft_epochs": int(ft_epochs), "ft_lr": FT_LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
                        "ft_batch_size": FT_BATCH, "early_steps": dict(eff_early), "early_snapshot_note": _EARLY_NOTE, "order_seed": int(seed) + 1,
                        "adapter_init_seed": int(seed) + ADAPTER_SEED_OFFSET if mode == "adapter" else None, "lambda_schedule": lams,
                        "splits": {k: list(v) for k, v in eff_splits.items()}, "threads": 1, "deterministic": True},
        "elapsed_seconds": {k: 0.0 for k in ("dev", "post", "dev_eval", "godas_eval", "total")}, "weights": dict(WEIGHT_FILENAMES),
        "outputs": {}, "output_keys": {}, "sha256": {"code": {}, "source": {}, "weights": {}, "outputs": {}}, "versions": None,
        "save_before_eval_proof": {"weights_saved_before_eval": False, "godas_opened": False},
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None, "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
    }
    t_total = time.perf_counter()
    try:
        load_src, idx_fn, net_cls, rch_mod, anchored_mod = _resolve_deps(mode, load_source_fn, issue_index_fn, model_cls, recharge_mod, Path(repo_root))
        th._configure_runtime(seed)
        record["versions"], record["sha256"]["code"] = th._collect_versions(), compute_code_sha256(Path(repo_root))
        pre_state, _, src_info = verify_source_xro(Path(horizon), seed, net_cls, repo_root=Path(repo_root))
        record["source_xro"], record["sha256"]["source"] = src_info, {"run.json": src_info["run_json_sha256"], "pre.pt": src_info["pre_pt_sha256"]}
        soda_f, soda_y, soda_s = th._validate_source("SODA", *load_src(Path(data), "SODA"))
        if soda_y.shape[0] != 1:
            raise ValueError(f"SODA must be single-member, got {soda_y.shape[0]}")
        soda_rows = int(soda_y.shape[1])
        (dev_f, dev_stop), (val_f, val_stop), (post_f, post_stop) = eff_splits["soda_dev_train"], eff_splits["soda_dev_val"], eff_splits["soda_post_train"]
        dev_cut, post_cut = OVERLAP_MONTHS + 12 * dev_stop, OVERLAP_MONTHS + 12 * post_stop
        if dev_f != 0 or not (0 < dev_stop <= soda_rows) or post_f != 0 or not (0 < post_stop <= soda_rows) or not (0 <= val_f < val_stop <= soda_rows) or val_f < dev_stop + 3:
            raise ValueError(f"Invalid/overlapping SODA splits: dev={(dev_f, dev_stop)}, val={(val_f, val_stop)}, post={(post_f, post_stop)}")
        def fit_branch(stage: str, stop: int, cutoff: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            t0, idx = time.perf_counter(), idx_fn(1, soda_rows, 0, stop)
            model = anchored_mod.build_model(mode, pre_state, seed, model_cls=net_cls)
            if record["parameters"] is None:
                n_tot, n_tr = anchored_mod.count_parameters(model), anchored_mod.count_parameters(model, trainable_only=True)
                record["parameters"] = {"total": int(n_tot), "trainable": int(n_tr), "frozen": int(n_tot - n_tr)}
            dist = None if mode == "labels" else th.build_distill_targets(soda_s, idx[0], idx[1], cutoff, "xro", rch_mod)
            hist, early_sd, step_info = _train_anchored_stage(model, soda_f, soda_y, soda_s, idx, dist, lams[stage], FT_LR, FT_BATCH, WEIGHT_DECAY, GRAD_CLIP, seed + 1, eff_early[stage], stage)
            record["epoch_losses"][stage], record["steps"][stage], record["elapsed_seconds"][stage] = hist, step_info, time.perf_counter() - t0
            record["samples"].update({f"{stage}_issues": int(len(idx[0])), f"{stage}_valid_targets": int(idx[4].sum()), f"soda_{stage}_phys_months": None if mode == "labels" else int(cutoff)})
            th._freeze_model(model)
            final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            th.atomic_save_state_dict(run_dir / WEIGHT_FILENAMES[f"{stage}_early"], early_sd)
            th.atomic_save_state_dict(run_dir / WEIGHT_FILENAMES[f"{stage}_final"], final_sd)
            return early_sd, final_sd
        dev_early_sd, dev_final_sd = fit_branch("dev", dev_stop, dev_cut)
        post_early_sd, post_final_sd = fit_branch("post", post_stop, post_cut)
        pre_hashes = {fn: th.file_sha256(run_dir / fn) for fn in WEIGHT_FILENAMES.values() if (run_dir / fn).is_file() and (run_dir / fn).stat().st_size > 0}
        if len(pre_hashes) != len(WEIGHT_FILENAMES):
            raise IOError("Weight snapshot missing or empty before evaluation")
        record["sha256"]["weights"] = dict(pre_hashes)
        proof: Dict[str, Any] = {"weights_saved_before_eval": True, "weights_saved_at_monotonic": time.monotonic(), "weights_saved_at_utc": datetime.now(timezone.utc).isoformat(),
                                 "dev_eval_started_at_monotonic": None, "godas_opened": False, "godas_opened_at_monotonic": None,
                                 "pre_eval_weight_sha256": dict(pre_hashes), "post_eval_weight_sha256": None, "weights_unchanged_after_eval": None}
        record["save_before_eval_proof"] = proof
        mk = lambda m, sd: _eval_model(anchored_mod, th, m, pre_state, sd, seed, net_cls)
        dev_models: Dict[str, Any] = {"dev_early": mk(mode, dev_early_sd), "dev_final": mk(mode, dev_final_sd)}
        godas_models: Dict[str, Any] = {"dev_early": dev_models["dev_early"], "dev_final": dev_models["dev_final"], "post_early": mk(mode, post_early_sd), "post_final": mk(mode, post_final_sd)}
        if mode == "full":
            dev_models["dev_mid"] = mk("full", anchored_mod.midpoint(pre_state, dev_final_sd))
            godas_models["dev_mid"], godas_models["post_mid"] = dev_models["dev_mid"], mk("full", anchored_mod.midpoint(pre_state, post_final_sd))
        del pre_state, dev_early_sd, dev_final_sd, post_early_sd, post_final_sd
        record["output_keys"] = {"dev.npz": ["truth"] + list(dev_models), "godas.npz": ["truth"] + list(godas_models)}
        def eval_split(models_map: Mapping[str, Any], f: Any, y: Any, s: Any, lo: int, hi: int, out_key: str, fname: str, pref: str, ekey: str) -> None:
            sec, n_iss, n_val, dig = th._run_eval(models_map, f, y, s, idx_fn, lo, hi, run_dir / fname)
            record["elapsed_seconds"][ekey], record["outputs"][out_key], record["sha256"]["outputs"][fname] = sec, fname, dig
            record["samples"].update({f"{pref}_issues": n_iss, f"{pref}_valid_targets": n_val})
        proof["dev_eval_started_at_monotonic"] = time.monotonic()
        eval_split(dev_models, soda_f, soda_y, soda_s, val_f, val_stop, "dev", "dev.npz", "dev_val", "dev_eval")
        del soda_f, soda_y, soda_s
        g_first, g_stop = eff_splits["godas_eval"]
        proof["godas_opened"], proof["godas_opened_at_monotonic"] = True, time.monotonic()
        g_f, g_y, g_s = th._validate_source("GODAS", *load_src(Path(data), "GODAS"))
        if g_y.shape[0] != 1 or not (0 <= g_first < g_stop <= int(g_y.shape[1])):
            raise ValueError(f"Invalid GODAS member/split: members={g_y.shape[0]}, split={(g_first, g_stop)}")
        eval_split(godas_models, g_f, g_y, g_s, g_first, g_stop, "godas", "godas.npz", "godas", "godas_eval")
        del g_f, g_y, g_s
        post_hashes = {fn: th.file_sha256(run_dir / fn) for fn in WEIGHT_FILENAMES.values()}
        proof["post_eval_weight_sha256"], proof["weights_unchanged_after_eval"] = post_hashes, (post_hashes == pre_hashes)
        if not proof["weights_unchanged_after_eval"]:
            raise RuntimeError("Saved weight SHA256 changed during evaluation")
        record["elapsed_seconds"]["total"], record["status"] = time.perf_counter() - t_total, "completed"
        th.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        record["elapsed_seconds"]["total"] = time.perf_counter() - t_total
        _write_failed(run_dir, record, mode, seed, exc)
        raise

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Anchored multi-horizon (L=2..23) Niño3.4 fine-tuning.")
    p.add_argument("--horizon", type=Path, default=Path("runs/horizon-v1"))
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--out-root", type=Path, default=Path("runs/anchored-v1"))
    p.add_argument("--data", type=Path, default=Path("data"))
    return p
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_anchored(args.mode, args.seed, args.horizon, args.out_root, args.data)
    return 0
if __name__ == "__main__":
    sys.exit(main())
