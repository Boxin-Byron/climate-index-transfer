"""Exploratory matched-steps Niño3.4 fine-tuning control (L=2..23, 9 variants x 3 seeds).

Verifies horizon-v1 ``<variant>/S<seed>`` (``run.json`` + ``pre.pt`` only), runs 10-epoch
label-only SODA fine-tuning (lambdas=0.0) on independent dev/post branches with early
snapshots (40, 50), hashes all 4 ``.pt`` weights before eval/GODAS, and writes ``dev.npz``,
``godas.npz``, ``run.json`` (schema ``matched_v1``). Top-level imports are stdlib only.
"""
import argparse, os, sys, time
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

SCHEMA_VERSION, REPO_ROOT = "matched_v1", Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = ("blind", "shared", "local", "state", "both", "ro", "xro", "shrink", "linear")
SEEDS: Tuple[int, ...] = (42, 43, 44)
OVERLAP_MONTHS, FT_EPOCHS, FT_LR, WEIGHT_DECAY, GRAD_CLIP, FT_BATCH, EVAL_BATCH = 24, 10, 0.0005, 0.0001, 1.0, 20, 64
DEFAULT_EARLY_STEPS: Dict[str, int] = {"dev": 40, "post": 50}
DEFAULT_SPLITS: Dict[str, Tuple[int, int]] = {"soda_dev_train": (0, 74), "soda_dev_val": (77, 100), "soda_post_train": (0, 100), "godas_eval": (2, 36)}
WEIGHT_FILENAMES: Dict[str, str] = {"dev_early": "dev_early.pt", "dev_final": "dev_final.pt", "post_early": "post_early.pt", "post_final": "post_final.pt"}
_EARLY_NOTE = "update-matched optimizer step snapshot captured mid-epoch without altering trajectory"

def _is_int(v: Any) -> bool: return not isinstance(v, bool) and isinstance(v, int)
def _proj_mods(repo_root: Path = REPO_ROOT) -> Tuple[Any, Any, Any]:
    root_str = str(Path(repo_root))
    if root_str not in sys.path: sys.path.insert(0, root_str)
    from scripts import score_horizon, train_anchored, train_horizon
    return train_horizon, train_anchored, score_horizon

def resolve_run_dir(out_root: Path, variant: str, seed: int) -> Path:
    if not isinstance(variant, str) or variant not in VARIANTS: raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    if not _is_int(seed) or seed not in SEEDS: raise ValueError(f"seed must be one of {SEEDS}, got {seed!r}")
    return Path(out_root) / variant / f"S{seed}"
def compute_code_sha256(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    th, root = _proj_mods(repo_root)[0], Path(repo_root)
    rels = ("scripts/train_matched_steps.py", "scripts/train_anchored.py", "scripts/train_horizon.py", "scripts/score_horizon.py",
            "scripts/horizon_data.py", "models/horizon.py", "models/anchored.py", "models/factorial.py", "indices/climate_indices.py")
    return {Path(r).name: th.file_sha256(root / r) for r in rels if (root / r).is_file()}
def _write_failed(run_dir: Path, record: Dict[str, Any], variant: str, seed: int, exc: BaseException, repo_root: Path = REPO_ROOT) -> None:
    th, minimal = _proj_mods(repo_root)[0], {"status": "failed", "variant": variant, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
    for payload in (dict(record, **minimal), minimal):
        with suppress(Exception):
            th.atomic_write_json(run_dir / "failed.json", payload)
            return

def verify_source_horizon(horizon_dir: Path, variant: str, seed: int, model_cls: Any, *, repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, Any], int, Dict[str, str]]:
    """Strictly verify <variant>/S<seed>/run.json and pre.pt without touching dev/post/eval files."""
    if not isinstance(variant, str) or variant not in VARIANTS or not _is_int(seed) or seed not in SEEDS:
        raise ValueError(f"Invalid variant={variant!r} or seed={seed!r}")
    th, _, sh = _proj_mods(repo_root)
    src_dir = Path(horizon_dir) / variant / f"S{seed}"
    run_path, pre_path = src_dir / "run.json", src_dir / "pre.pt"
    if not src_dir.is_dir(): raise FileNotFoundError(f"Missing source {variant}/S{seed} directory")
    if (src_dir / "failed.json").exists(): raise ValueError(f"Source {variant}/S{seed} contains failed.json")
    if not run_path.is_file() or not pre_path.is_file(): raise FileNotFoundError(f"Missing source {variant}/S{seed}/run.json or pre.pt")
    if run_path.stat().st_size <= 0 or pre_path.stat().st_size <= 0: raise ValueError(f"Empty source {variant}/S{seed}/run.json or pre.pt")
    meta = sh._load_json_strict(run_path)
    sh.validate_run_json(meta, variant, seed)
    flags = th.variant_flags(variant)
    if meta["model_flags"] != dict(zip(("local", "state", "season"), flags)): raise ValueError(f"Source {variant}/S{seed} model_flags mismatch")
    run_sha, pre_sha, proof = th.file_sha256(run_path), th.file_sha256(pre_path), meta["save_before_eval_proof"]
    if not (pre_sha == meta["sha256"]["weights"]["pre.pt"] == proof["pre_eval_weight_sha256"]["pre.pt"] == proof["post_eval_weight_sha256"]["pre.pt"]):
        raise ValueError(f"Source {variant}/S{seed}/pre.pt SHA256 mismatch")
    import torch
    from models import anchored as _anc
    pre_state, rng_state = _anc._clone_cpu_state(torch.load(pre_path, map_location="cpu", weights_only=True), "source pre.pt"), torch.get_rng_state()
    try: probe = model_cls(*flags)
    finally: torch.set_rng_state(rng_state)
    exp_sd = probe.state_dict()
    if set(pre_state.keys()) != set(exp_sd.keys()) or any(pre_state[k].shape != exp_sd[k].shape or pre_state[k].dtype != exp_sd[k].dtype for k in pre_state):
        raise ValueError("Source pre.pt keys, shapes, or tensor dtypes mismatch")
    probe.load_state_dict(pre_state, strict=True)
    n_params = th.count_parameters(probe)
    if not _is_int(meta["parameters"]) or meta["parameters"] != n_params: raise ValueError(f"Source parameter count mismatch: {meta['parameters']!r} != {n_params}")
    return pre_state, int(n_params), {"run.json": run_sha, "pre.pt": pre_sha}

def _validate_config(ft_epochs: int, splits: Optional[Mapping[str, Tuple[int, int]]], early_steps: Optional[Mapping[str, int]]) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, int]]:
    if not _is_int(ft_epochs) or ft_epochs < 1 or (splits is not None and not isinstance(splits, Mapping)) or (early_steps is not None and not isinstance(early_steps, Mapping)):
        raise ValueError(f"Invalid ft_epochs={ft_epochs!r}, splits, or early_steps")
    eff_splits, eff_early = dict(DEFAULT_SPLITS), dict(DEFAULT_EARLY_STEPS)
    for k, v in (splits or {}).items():
        if k not in DEFAULT_SPLITS or not isinstance(v, (tuple, list)) or len(v) != 2 or not (_is_int(v[0]) and _is_int(v[1])):
            raise ValueError(f"Invalid split {k}={v!r}")
        eff_splits[k] = (int(v[0]), int(v[1]))
    (df, ds), (vf, vs), (pf, ps), (gf, gs) = (eff_splits[k] for k in ("soda_dev_train", "soda_dev_val", "soda_post_train", "godas_eval"))
    if df != 0 or ds <= 0 or pf != 0 or ps <= 0 or not (0 <= vf < vs) or OVERLAP_MONTHS + 12 * ds > 12 * vf or not (0 <= gf < gs):
        raise ValueError(f"Invalid or overlapping splits: {eff_splits}")
    for k, v in (early_steps or {}).items():
        if k not in DEFAULT_EARLY_STEPS or not _is_int(v) or v < 1: raise ValueError(f"Invalid early_step {k}={v!r}")
        eff_early[k] = int(v)
    return eff_splits, eff_early

def run_matched_steps(
    variant: str, seed: int, horizon: Path = Path("runs/horizon-v1"), data: Path = Path("data"),
    out_root: Path = Path("runs/matched-v1"), *, load_source_fn: Optional[Callable[[Path, str], Tuple[Any, Any, Any]]] = None,
    issue_index_fn: Optional[Callable[[int, int, int, int], Tuple[Any, Any, Any, Any, Any]]] = None,
    model_cls: Optional[Any] = None, splits: Optional[Mapping[str, Tuple[int, int]]] = None,
    ft_epochs: int = FT_EPOCHS, early_steps: Optional[Mapping[str, int]] = None, repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Run label-only matched-steps SODA fine-tuning (dev/post) -> save -> eval. No overwrite."""
    run_dir = resolve_run_dir(Path(out_root), variant, seed)
    eff_splits, eff_early = _validate_config(ft_epochs, splits, early_steps)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=False, exist_ok=False)
    th, ta, _ = _proj_mods(repo_root)
    flags, lams = th.variant_flags(variant), {"dev": [0.0] * ft_epochs, "post": [0.0] * ft_epochs}
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "status": "running", "variant": variant, "seed": int(seed),
        "model_flags": dict(zip(("local", "state", "season"), flags)), "parameters": None, "steps": {}, "step_details": {},
        "source": {}, "samples": {}, "epoch_losses": {"dev": [], "post": []},
        "hyperparams": {"ft_epochs": int(ft_epochs), "ft_lr": FT_LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
                        "ft_batch_size": FT_BATCH, "eval_batch_size": EVAL_BATCH, "early_steps": dict(eff_early),
                        "early_snapshot_note": _EARLY_NOTE, "order_seed": int(seed) + 1, "lambda_schedule": lams,
                        "splits": {k: list(v) for k, v in eff_splits.items()}, "threads": 1, "deterministic": True},
        "elapsed_seconds": {k: 0.0 for k in ("dev", "post", "dev_eval", "godas_eval", "total")},
        "weights": dict(WEIGHT_FILENAMES), "outputs": {},
        "output_keys": {"dev.npz": ["truth", "early", "final"], "godas.npz": ["truth", "early", "final"]},
        "sha256": {"weights": {}, "outputs": {}, "code": {}}, "weights_saved_before_eval": False,
        "save_before_eval_proof": {"weights_saved_before_eval": False, "godas_opened": False}, "versions": None,
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None, "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
    }
    t_total = time.perf_counter()
    try:
        load_src, idx_fn, net_cls, _ = th._resolve_deps("blind", load_source_fn, issue_index_fn, model_cls, None, Path(repo_root))
        th._configure_runtime(seed)
        record["versions"], record["sha256"]["code"] = th._collect_versions(), compute_code_sha256(Path(repo_root))
        pre_state, n_params, src_hashes = verify_source_horizon(Path(horizon), variant, seed, net_cls, repo_root=Path(repo_root))
        record["parameters"], record["source"] = int(n_params), src_hashes
        soda_f, soda_y, soda_s = th._validate_source("SODA", *load_src(Path(data), "SODA"))
        soda_rows = int(soda_y.shape[1])
        (_, dev_stop), (val_f, val_stop), (_, post_stop) = (eff_splits["soda_dev_train"], eff_splits["soda_dev_val"], eff_splits["soda_post_train"])
        if soda_y.shape[0] != 1 or max(dev_stop, post_stop, val_stop) > soda_rows:
            raise ValueError(f"Invalid SODA members={soda_y.shape[0]} or splits exceeding rows={soda_rows}")
        def fit_branch(stage: str, stop: int) -> Tuple[Any, Any]:
            t0, idx = time.perf_counter(), idx_fn(1, soda_rows, 0, stop)
            model = th._clone_from_state_dict(net_cls, variant, pre_state)
            hist, early_sd, info = ta._train_anchored_stage(model, soda_f, soda_y, soda_s, idx, None, lams[stage], FT_LR, FT_BATCH, WEIGHT_DECAY, GRAD_CLIP, seed + 1, eff_early[stage], stage)
            record["epoch_losses"][stage], record["step_details"][stage] = hist, info
            record["steps"][stage], record["elapsed_seconds"][stage] = [info["early_step"], info["total_steps"]], time.perf_counter() - t0
            record["samples"].update({f"{stage}_issues": int(len(idx[0])), f"{stage}_valid_targets": int(idx[4].sum())})
            th._freeze_model(model)
            th.atomic_save_state_dict(run_dir / WEIGHT_FILENAMES[f"{stage}_early"], early_sd)
            th.atomic_save_state_dict(run_dir / WEIGHT_FILENAMES[f"{stage}_final"], model.state_dict())
            early_net = th._clone_from_state_dict(net_cls, variant, early_sd)
            th._freeze_model(early_net)
            return early_net, model
        dev_early_net, dev_final_net = fit_branch("dev", dev_stop)
        post_early_net, post_final_net = fit_branch("post", post_stop)
        del pre_state
        pre_hashes = {fn: th.file_sha256(run_dir / fn) for fn in WEIGHT_FILENAMES.values() if (run_dir / fn).is_file() and (run_dir / fn).stat().st_size > 0}
        if len(pre_hashes) != len(WEIGHT_FILENAMES): raise IOError("Weight snapshot missing or empty before evaluation")
        record["sha256"]["weights"], record["weights_saved_before_eval"] = dict(pre_hashes), True
        proof: Dict[str, Any] = {
            "weights_saved_before_eval": True, "weights_saved_at_monotonic": time.monotonic(), "weights_saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "dev_eval_started_at_monotonic": None, "godas_opened": False, "godas_opened_at_monotonic": None,
            "pre_eval_weight_sha256": dict(pre_hashes), "post_eval_weight_sha256": None, "weights_unchanged_after_eval": None}
        record["save_before_eval_proof"] = proof
        def eval_split(models_map: Mapping[str, Any], f: Any, y: Any, s: Any, lo: int, hi: int, out_key: str, fname: str, pref: str, ekey: str) -> None:
            sec, n_iss, n_val, dig = th._run_eval(models_map, f, y, s, idx_fn, lo, hi, run_dir / fname)
            record["elapsed_seconds"][ekey], record["outputs"][out_key], record["sha256"]["outputs"][fname] = sec, fname, dig
            record["samples"].update({f"{pref}_issues": n_iss, f"{pref}_valid_targets": n_val})
        proof["dev_eval_started_at_monotonic"] = time.monotonic()
        eval_split({"early": dev_early_net, "final": dev_final_net}, soda_f, soda_y, soda_s, val_f, val_stop, "dev", "dev.npz", "dev_val", "dev_eval")
        del soda_f, soda_y, soda_s, dev_early_net, dev_final_net
        g_first, g_stop = eff_splits["godas_eval"]
        proof["godas_opened"], proof["godas_opened_at_monotonic"] = True, time.monotonic()
        g_f, g_y, g_s = th._validate_source("GODAS", *load_src(Path(data), "GODAS"))
        if g_y.shape[0] != 1 or g_stop > int(g_y.shape[1]): raise ValueError(f"Invalid GODAS member/split: {g_y.shape[0]}, {(g_first, g_stop)}")
        eval_split({"early": post_early_net, "final": post_final_net}, g_f, g_y, g_s, g_first, g_stop, "godas", "godas.npz", "godas", "godas_eval")
        del g_f, g_y, g_s, post_early_net, post_final_net
        post_hashes = {fn: th.file_sha256(run_dir / fn) for fn in WEIGHT_FILENAMES.values()}
        proof["post_eval_weight_sha256"], proof["weights_unchanged_after_eval"] = post_hashes, (post_hashes == pre_hashes)
        if not proof["weights_unchanged_after_eval"]: raise RuntimeError("Saved weight SHA256 changed during evaluation")
        record["elapsed_seconds"]["total"], record["status"] = time.perf_counter() - t_total, "completed"
        th.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        record["elapsed_seconds"]["total"] = time.perf_counter() - t_total
        _write_failed(run_dir, record, variant, seed, exc, Path(repo_root))
        raise

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exploratory matched-steps (L=2..23) Niño3.4 fine-tuning control.")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    for flag, dflt in (("--horizon", "runs/horizon-v1"), ("--data", "data"), ("--out-root", "runs/matched-v1")): p.add_argument(flag, type=Path, default=Path(dflt))
    return p
def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    run_matched_steps(a.variant, a.seed, horizon=a.horizon, data=a.data, out_root=a.out_root)
    return 0
if __name__ == "__main__": sys.exit(main())
