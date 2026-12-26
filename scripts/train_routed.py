"""Routed multi-horizon Niño3.4 fine-tuning pipeline (L=2..23, 7 variants x 3 seeds).

Verifies completed horizon-v1 ``both/S<seed>`` (``run.json`` + ``pre.pt`` only), fine-tunes
independent ``dev`` (SODA [0,74)) & ``post`` (SODA [0,100)) branches, saves/hashes ``dev.pt``
& ``post.pt`` before eval or GODAS access, and writes ``dev.npz``, ``godas.npz``, ``run.json``.
External contract (``models.routed_forecast``, lazy-imported in ``_resolve_deps``):
- ``crossfit_states(series[T,10], origins[n], folds=10) -> float32[n,22,2]`` (912/1224 Jan start; ``[2..T-2]``; finite ``[full,cut]``).
- ``frozen_states(series[T,10], initial[n,10], origins[n]) -> float32[n,22,2]`` (single fit on ``series``; separate ``initial``; no file I/O).
- ``Gate(variant)`` (``nn.Module``, ``variant`` in ``GATE_VARIANTS``): ``forward(ocean[B,22], physical[B,22,2], origin[B], states[B,3,10]) ->
  (yhat[B,22], weights[B,22,4])`` over ``("neural","full","cut","zero")``; simplex weights, no dropout, no RNG mutation.
Top-level imports are stdlib only (Python 3.9 compatible).
"""
import argparse, json, math, os, sys, time
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION, REPO_ROOT = "routed_v1", Path(__file__).resolve().parents[1]
GATE_VARIANTS: Tuple[str, ...] = ("static", "calendar", "dual", "full_only", "cut_only", "shrink")
VARIANTS: Tuple[str, ...] = GATE_VARIANTS + ("plain",)
SEEDS: Tuple[int, ...] = (42, 43, 44)
EXPERTS: Tuple[str, ...] = ("neural", "full", "cut", "zero")
N_LEADS, N_SEASONS, N_STATES, N_EXPERTS, OVERLAP_MONTHS = 22, 12, 10, 4, 24
FT_EPOCHS, FT_BATCH, EVAL_BATCH, CROSSFIT_FOLDS = 10, 20, 64, 10
OCEAN_LR, GATE_LR, WEIGHT_DECAY, GRAD_CLIP = 0.0005, 0.005, 0.0001, 1.0
DEFAULT_SPLITS: Dict[str, Tuple[int, int]] = {"soda_dev_train": (0, 74), "soda_dev_val": (77, 100), "soda_post_train": (0, 100), "godas_eval": (2, 36)}
WEIGHT_FILENAMES: Dict[str, str] = {"dev": "dev.pt", "post": "post.pt"}
_HEX = frozenset("0123456789abcdef")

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
def resolve_run_dir(out_root: Path, variant: str, seed: int) -> Path:
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    if not _is_int(seed) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed!r}")
    return Path(out_root) / variant / f"S{seed}"
def compute_code_sha256(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    th, root = _th(repo_root), Path(repo_root)
    rels = ("scripts/train_routed.py", "scripts/train_horizon.py", "scripts/horizon_data.py", "models/horizon.py",
            "models/routed_forecast.py", "models/recharge.py", "models/factorial.py", "indices/climate_indices.py")
    return {Path(r).name: th.file_sha256(root / r) for r in rels if (root / r).is_file()}
def _write_failed(run_dir: Path, record: Dict[str, Any], variant: str, seed: int, exc: BaseException) -> None:
    th, minimal = _th(), {"status": "failed", "variant": variant, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
    for payload in (dict(record, **minimal), minimal):
        with suppress(Exception):
            th.atomic_write_json(run_dir / "failed.json", payload)
            return

def verify_source_both(horizon_dir: Path, seed: int, model_cls: Any) -> Tuple[Dict[str, Any], int, Dict[str, Any]]:
    """Strictly verify both/S<seed>/run.json and pre.pt without touching dev/post/eval files."""
    import torch
    if not _is_int(seed) or seed not in SEEDS:
        raise ValueError(f"Invalid seed {seed!r}")
    th, src_dir = _th(), Path(horizon_dir) / "both" / f"S{seed}"
    run_path, pre_path = src_dir / "run.json", src_dir / "pre.pt"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source both/S{seed} directory")
    if (src_dir / "failed.json").exists():
        raise ValueError(f"Source both/S{seed} contains failed.json")
    if not run_path.is_file() or not pre_path.is_file():
        raise FileNotFoundError(f"Missing source both/S{seed}/run.json or pre.pt")
    meta = json.loads(run_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Source run.json must be a JSON object")
    flags, hp, w_map, sha_map, proof = (meta.get(k) for k in ("model_flags", "hyperparams", "weights", "sha256", "save_before_eval_proof"))
    cmip = hp.get("splits", {}).get("cmip") if isinstance(hp, dict) and isinstance(hp.get("splits"), dict) else None
    exp_sha = sha_map.get("weights", {}).get("pre.pt") if isinstance(sha_map, dict) and isinstance(sha_map.get("weights"), dict) else None
    if not (meta.get("schema_version") == "horizon_v1" and meta.get("status") == "completed" and meta.get("smoke") is False
            and meta.get("variant") == "both" and _is_int(meta.get("seed")) and meta.get("seed") == seed and meta.get("distill_mode") is None
            and isinstance(flags, dict) and set(flags) == {"local", "state", "season"} and all(flags[k] is True for k in flags)
            and isinstance(hp, dict) and _is_int(hp.get("pre_epochs")) and hp.get("pre_epochs") == 24 and _eq_num(hp.get("pre_lr"), 0.002)
            and _is_int(hp.get("pre_batch_size")) and hp.get("pre_batch_size") == 128 and _eq_num(hp.get("weight_decay"), 0.0001)
            and _eq_num(hp.get("grad_clip"), 1.0) and hp.get("deterministic") is True and isinstance(cmip, list) and len(cmip) == 2
            and all(_is_int(x) for x in cmip) and cmip == [0, 141] and isinstance(w_map, dict) and w_map.get("pre") == "pre.pt"
            and isinstance(exp_sha, str) and len(exp_sha) == 64 and all(c in _HEX for c in exp_sha) and isinstance(proof, dict)
            and proof.get("weights_saved_before_eval") is True and proof.get("weights_unchanged_after_eval") is True
            and isinstance(proof.get("pre_eval_weight_sha256"), dict) and proof["pre_eval_weight_sha256"].get("pre.pt") == exp_sha
            and isinstance(proof.get("post_eval_weight_sha256"), dict) and proof["post_eval_weight_sha256"].get("pre.pt") == exp_sha):
        raise ValueError(f"Source both/S{seed}/run.json failed metadata or proof checks")
    actual_sha = th.file_sha256(pre_path)
    if actual_sha != exp_sha:
        raise ValueError(f"Source both/S{seed}/pre.pt SHA256 mismatch")
    raw = torch.load(pre_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Source pre.pt must be a non-empty state_dict mapping")
    pre_state: Dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor) or not ((bool(torch.isfinite(v.real).all()) and bool(torch.isfinite(v.imag).all())) if v.is_complex() else bool(torch.isfinite(v).all())):
            raise ValueError(f"Invalid or non-finite tensor in source pre.pt: {k!r}")
        pre_state[k] = v.detach().cpu().clone()
    probe = model_cls(True, True, True)
    exp_sd = probe.state_dict()
    if any(k in exp_sd and v.dtype != exp_sd[k].dtype for k, v in pre_state.items()):
        raise ValueError("Source pre.pt tensor dtype mismatch")
    probe.load_state_dict(pre_state, strict=True)
    n_params = th.count_parameters(probe)
    if not _is_int(meta.get("parameters")) or meta["parameters"] != n_params:
        raise ValueError(f"Source parameter count mismatch: {meta.get('parameters')!r} != {n_params}")
    return pre_state, int(n_params), {"variant": "both", "seed": int(seed), "run_json_sha256": th.file_sha256(run_path), "pre_pt_sha256": actual_sha}
def _validate_phys(arr: Any, n_issues: int, label: str) -> Any:
    import numpy as np
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.shape != (n_issues, N_LEADS, 2) or not bool(np.isfinite(out).all()):
        raise ValueError(f"Invalid {label} output: shape={out.shape}, expected={(n_issues, N_LEADS, 2)}")
    return out
def _check_gate_out(out: Any, bsz: int) -> Tuple[Any, Any]:
    import torch
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise ValueError("Gate.forward must return (yhat, weights)")
    pred, wt = out
    if tuple(pred.shape) != (bsz, N_LEADS) or tuple(wt.shape) != (bsz, N_LEADS, N_EXPERTS):
        raise ValueError(f"Unexpected gate shapes: pred={tuple(pred.shape)}, weights={tuple(wt.shape)}")
    with torch.no_grad():
        if not (bool(torch.isfinite(pred).all()) and bool(torch.isfinite(wt).all())) or float(wt.min().item()) < -1e-6 or float((wt.sum(dim=-1) - 1.0).abs().max().item()) > 1e-4:
            raise ValueError("Gate output non-finite or weights violate probability simplex")
    return pred, wt
def _resolve_deps(variant: str, load_source_fn: Optional[Callable[..., Any]], issue_index_fn: Optional[Callable[..., Any]],
                  model_cls: Optional[Any], routed_mod: Optional[Any], gate_cls: Optional[Any], repo_root: Path) -> Tuple[Callable[..., Any], Callable[..., Any], Any, Any, Optional[Any]]:
    root_str = str(Path(repo_root))
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    if load_source_fn is None or issue_index_fn is None:
        from scripts import horizon_data
        load_source_fn, issue_index_fn = load_source_fn or horizon_data.load_source, issue_index_fn or horizon_data.issue_index
    if model_cls is None:
        from models.horizon import HorizonNet as model_cls
    if routed_mod is None:
        from models import routed_forecast as routed_mod
    return load_source_fn, issue_index_fn, model_cls, routed_mod, (None if variant == "plain" else (gate_cls or routed_mod.Gate))

def _train_branch(
    ocean: Any, gate: Optional[Any], fields: Any, labels: Any, states: Any,
    index: Tuple[Any, Any, Any, Any, Any], phys_train: Optional[Any], epochs: int, order_seed: int, stage: str,
) -> List[Dict[str, Any]]:
    import torch
    th, (member, origin, row, month, valid) = _th(), index
    n_issues, offsets = int(len(member)), torch.tensor([-2, -1, 0], dtype=torch.long)
    f_t, y_t, s_t, m_t, o_t, r_t, mo_t, v_t = (torch.from_numpy(a) for a in (fields, labels, states, member, origin, row, month, valid))
    p_t = torch.from_numpy(phys_train) if phys_train is not None else None
    for m in (ocean, gate):
        if m is not None:
            m.train()
    torch.manual_seed(order_seed)
    gen, oc_p, g_p = torch.Generator().manual_seed(order_seed), list(ocean.parameters()), ([] if gate is None else list(gate.parameters()))
    all_params = oc_p + g_p
    opt = (torch.optim.AdamW(oc_p, lr=OCEAN_LR, weight_decay=WEIGHT_DECAY) if gate is None else
           torch.optim.AdamW([{"params": oc_p, "lr": OCEAN_LR, "weight_decay": WEIGHT_DECAY}] + ([{"params": g_p, "lr": GATE_LR, "weight_decay": WEIGHT_DECAY}] if g_p else [])))
    history: List[Dict[str, Any]] = []
    for ep in range(epochs):
        perm, loss_s, valid_n = torch.randperm(n_issues, generator=gen), 0.0, 0
        for start in range(0, n_issues, FT_BATCH):
            b = perm[start : start + FT_BATCH]
            xb, sb, yb = th.gather_batch(f_t, y_t, s_t, m_t[b], o_t[b], r_t[b], mo_t[b], offsets)
            v_b, o_b = v_t[b], o_t[b]
            opt.zero_grad(set_to_none=True)
            oc = ocean(xb, o_b, sb)
            if oc.shape != yb.shape:
                raise ValueError(f"Ocean output shape {tuple(oc.shape)} != {tuple(yb.shape)}")
            pred = oc if gate is None else _check_gate_out(gate(oc, p_t[b], o_b, sb), len(b))[0]
            loss, _, _ = th.compute_batch_loss(pred, yb, v_b, lam=0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP, error_if_nonfinite=True)
            opt.step()
            n_v = int(v_b.sum().item())
            loss_s, valid_n = loss_s + float(loss.item()) * n_v, valid_n + n_v
        ep_loss = loss_s / valid_n
        if not math.isfinite(ep_loss):
            raise ValueError(f"Non-finite training loss at [{stage}] epoch {ep + 1}")
        history.append({"epoch": ep + 1, "loss": ep_loss, "obs_mse": ep_loss})
        print(f"[{stage}] epoch {ep + 1}/{epochs} loss={ep_loss:.6f} obs_mse={ep_loss:.6f}", flush=True)
    return history

def _run_routed_eval(
    ocean: Any, gate: Optional[Any], fields: Any, labels: Any, states: Any, series: Any,
    frozen_fn: Callable[..., Any], idx_fn: Callable[..., Any], first_row: int, stop_row: int, out_path: Path, label: str,
) -> Tuple[float, int, int, str]:
    import numpy as np, torch
    th, t0 = _th(), time.perf_counter()
    member, origin, row, month, valid = idx_fn(1, int(labels.shape[1]), first_row, stop_row)
    n_issues, offsets = int(len(member)), torch.tensor([-2, -1, 0], dtype=torch.long)
    phys = _validate_phys(frozen_fn(series.copy(), np.ascontiguousarray(states[0, origin], dtype=np.float32), origin.copy()), n_issues, f"{label} frozen_states")
    f_t, s_t, m_t, o_t, p_t = (torch.from_numpy(a) for a in (fields, states, member, origin, phys))
    for m in (ocean, gate):
        if m is not None:
            m.eval()
    oc_arr, pr_arr, w_arr = np.empty((n_issues, N_LEADS), dtype=np.float32), np.empty((n_issues, N_LEADS), dtype=np.float32), np.zeros((n_issues, N_LEADS, N_EXPERTS), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_issues, EVAL_BATCH):
            stop = min(start + EVAL_BATCH, n_issues)
            m_b, o_b = m_t[start:stop], o_t[start:stop]
            t_idx = o_b[:, None] + offsets[None, :]
            oc = ocean(f_t[m_b[:, None], t_idx], o_b, s_t[m_b[:, None], t_idx])
            if tuple(oc.shape) != (stop - start, N_LEADS) or not bool(torch.isfinite(oc).all()):
                raise ValueError(f"Invalid ocean eval output in {label}: {tuple(oc.shape)}")
            oc_np = oc.detach().cpu().numpy().astype(np.float32, copy=False)
            oc_arr[start:stop] = oc_np
            if gate is None:
                pr_arr[start:stop], w_arr[start:stop, :, 0] = oc_np, 1.0
            else:
                pr, wt = _check_gate_out(gate(oc, p_t[start:stop], o_b, s_t[m_b[:, None], t_idx]), stop - start)
                pr_arr[start:stop], w_arr[start:stop] = pr.detach().cpu().numpy().astype(np.float32, copy=False), wt.detach().cpu().numpy().astype(np.float32, copy=False)
    grids: Dict[str, Any] = {}
    for key, arr in (("pred", pr_arr), ("ocean", oc_arr), ("full", phys[:, :, 0]), ("cut", phys[:, :, 1])):
        grids["truth"], grids[key] = th.assemble_grid(arr, labels, member, row, month, valid, first_row, stop_row)
    w_grid = np.ascontiguousarray(np.stack([th.assemble_grid(w_arr[:, :, k], labels, member, row, month, valid, first_row, stop_row)[1] for k in range(N_EXPERTS)], axis=-1), dtype=np.float32)
    if float(w_grid.min()) < -1e-6 or float(np.max(np.abs(w_grid.sum(axis=-1) - 1.0))) > 1e-4:
        raise ValueError(f"Assembled weights violate simplex in {label}")
    grids["weights"] = w_grid
    th.atomic_save_npz(out_path, grids)
    return time.perf_counter() - t0, n_issues, int(valid.sum()), th.file_sha256(out_path)

def run_routed(
    variant: str, seed: int, horizon: Path = Path("runs/horizon-v1"), out_root: Path = Path("runs/routed-v1"),
    data: Path = Path("data"), *, load_source_fn: Optional[Callable[[Path, str], Tuple[Any, Any, Any]]] = None,
    issue_index_fn: Optional[Callable[[int, int, int, int], Tuple[Any, Any, Any, Any, Any]]] = None,
    model_cls: Optional[Any] = None, routed_mod: Optional[Any] = None, gate_cls: Optional[Any] = None,
    splits: Optional[Mapping[str, Tuple[int, int]]] = None, ft_epochs: int = FT_EPOCHS, repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Run routed SODA fine-tuning (dev/post) -> freeze/save -> eval. Never overwrites existing dir."""
    run_dir, is_plain = resolve_run_dir(Path(out_root), variant, seed), (variant == "plain")
    if not _is_int(ft_epochs) or ft_epochs < 1:
        raise ValueError(f"ft_epochs must be a positive int, got {ft_epochs!r}")
    eff_splits = dict(DEFAULT_SPLITS)
    for k, v in (splits or {}).items():
        if k not in DEFAULT_SPLITS or not isinstance(v, (tuple, list)) or len(v) != 2 or not (_is_int(v[0]) and _is_int(v[1])):
            raise ValueError(f"Invalid split {k}={v!r}")
        eff_splits[k] = (v[0], v[1])
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=False, exist_ok=False)
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "status": "running", "variant": variant, "seed": int(seed), "experts": list(EXPERTS),
        "source_both": None, "parameters": None, "samples": {}, "epoch_losses": {"dev": [], "post": []},
        "hyperparams": {"ft_epochs": ft_epochs, "ocean_lr": OCEAN_LR, "gate_lr": None if is_plain else GATE_LR, "weight_decay": WEIGHT_DECAY,
                        "grad_clip": GRAD_CLIP, "ft_batch_size": FT_BATCH, "crossfit_folds": None if is_plain else CROSSFIT_FOLDS,
                        "gate_init_seed": None if is_plain else int(seed) + 10, "order_seed": int(seed) + 1,
                        "splits": {k: list(v) for k, v in eff_splits.items()}, "threads": 1, "deterministic": True},
        "elapsed_seconds": {k: 0.0 for k in ("dev", "post", "dev_eval", "godas_eval", "total")}, "weights": dict(WEIGHT_FILENAMES),
        "outputs": {}, "sha256": {"code": {}, "source": {}, "weights": {}, "outputs": {}}, "versions": None,
        "save_before_eval_proof": {"weights_saved_before_eval": False, "godas_opened": False},
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None, "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
    }
    t_total = time.perf_counter()
    try:
        import numpy as np, torch
        th, data_dir = _th(repo_root), Path(data)
        load_src, idx_fn, net_cls, rf_mod, g_cls = _resolve_deps(variant, load_source_fn, issue_index_fn, model_cls, routed_mod, gate_cls, Path(repo_root))
        th._configure_runtime(seed)
        record["versions"], record["sha256"]["code"] = th._collect_versions(), compute_code_sha256(Path(repo_root))
        pre_state, n_ocean, src_info = verify_source_both(Path(horizon), seed, net_cls)
        record["source_both"], record["sha256"]["source"] = src_info, {"run.json": src_info["run_json_sha256"], "pre.pt": src_info["pre_pt_sha256"]}
        soda_f, soda_y, soda_s = th._validate_source("SODA", *load_src(data_dir, "SODA"))
        if soda_y.shape[0] != 1:
            raise ValueError(f"SODA must be single-member, got {soda_y.shape[0]}")
        soda_rows = int(soda_y.shape[1])
        (dev_f, dev_stop), (val_f, val_stop), (post_f, post_stop) = eff_splits["soda_dev_train"], eff_splits["soda_dev_val"], eff_splits["soda_post_train"]
        dev_cut, post_cut = OVERLAP_MONTHS + 12 * dev_stop, OVERLAP_MONTHS + 12 * post_stop
        if dev_f != 0 or not (0 < dev_stop <= soda_rows) or post_f != 0 or not (0 < post_stop <= soda_rows) or not (0 <= val_f < val_stop <= soda_rows) or val_f < dev_stop + 3:
            raise ValueError(f"Invalid/overlapping SODA splits: dev={(dev_f, dev_stop)}, val={(val_f, val_stop)}, post={(post_f, post_stop)}")
        series_dev, series_post = np.array(soda_s[0, :dev_cut], dtype=np.float32, copy=True), np.array(soda_s[0, :post_cut], dtype=np.float32, copy=True)

        def fit_branch(stage: str, stop: int, cutoff: int, series_b: Any) -> Tuple[Any, Optional[Any]]:
            t0, idx = time.perf_counter(), idx_fn(1, soda_rows, 0, stop)
            if not np.array_equal(idx[1], np.arange(2, cutoff - 1, dtype=np.int64)):
                raise ValueError(f"{stage} origins mismatch expected [2..{cutoff - 2}]")
            ocean = net_cls(True, True, True)
            ocean.load_state_dict({k: v.detach().cpu().clone() for k, v in pre_state.items()}, strict=True)
            th._set_grad(ocean.train(), True)
            if is_plain:
                gate, phys_tr = None, None
            else:
                torch.manual_seed(seed + 10)
                gate = th._set_grad(g_cls(variant).train(), True)
                phys_tr = _validate_phys(rf_mod.crossfit_states(series_b.copy(), idx[1].copy(), folds=CROSSFIT_FOLDS), len(idx[1]), f"{stage} crossfit_states")
            record["epoch_losses"][stage] = _train_branch(ocean, gate, soda_f, soda_y, soda_s, idx, phys_tr, ft_epochs, seed + 1, stage)
            record["elapsed_seconds"][stage] = time.perf_counter() - t0
            record["samples"].update({f"{stage}_issues": int(len(idx[0])), f"{stage}_valid_targets": int(idx[4].sum()), f"soda_{stage}_phys_months": int(cutoff)})
            th._freeze_model(ocean)
            if gate is not None:
                th._freeze_model(gate)
            ckpt = {"ocean": {k: v.detach().cpu().clone() for k, v in ocean.state_dict().items()},
                    "gate": None if gate is None else {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}}
            th._atomic_write(run_dir / WEIGHT_FILENAMES[stage], lambda h: torch.save(ckpt, h))
            return ocean, gate

        dev_ocean, dev_gate = fit_branch("dev", dev_stop, dev_cut, series_dev)
        post_ocean, post_gate = fit_branch("post", post_stop, post_cut, series_post)
        del pre_state
        n_gate = 0 if dev_gate is None else th.count_parameters(dev_gate)
        record["parameters"] = {"ocean": int(n_ocean), "gate": int(n_gate), "total": int(n_ocean + n_gate)}
        pre_hashes = {fn: th.file_sha256(run_dir / fn) for fn in WEIGHT_FILENAMES.values() if (run_dir / fn).is_file() and (run_dir / fn).stat().st_size > 0}
        if len(pre_hashes) != len(WEIGHT_FILENAMES):
            raise IOError("Weight snapshot missing or empty before evaluation")
        record["sha256"]["weights"] = dict(pre_hashes)
        proof: Dict[str, Any] = {"weights_saved_before_eval": True, "weights_saved_at_monotonic": time.monotonic(),
                                 "weights_saved_at_utc": datetime.now(timezone.utc).isoformat(), "dev_eval_started_at_monotonic": None,
                                 "godas_opened": False, "godas_opened_at_monotonic": None, "pre_eval_weight_sha256": dict(pre_hashes),
                                 "post_eval_weight_sha256": None, "weights_unchanged_after_eval": None}
        record["save_before_eval_proof"] = proof
        def eval_branch(oc: Any, gt: Optional[Any], f: Any, y: Any, s: Any, ser: Any, lo: int, hi: int, key: str, fname: str, pref: str, ekey: str) -> None:
            sec, n_iss, n_val, dig = _run_routed_eval(oc, gt, f, y, s, ser, rf_mod.frozen_states, idx_fn, lo, hi, run_dir / fname, key)
            record["elapsed_seconds"][ekey], record["outputs"][key], record["sha256"]["outputs"][fname] = sec, fname, dig
            record["samples"].update({f"{pref}_issues": n_iss, f"{pref}_valid_targets": n_val})
        proof["dev_eval_started_at_monotonic"] = time.monotonic()
        eval_branch(dev_ocean, dev_gate, soda_f, soda_y, soda_s, series_dev, val_f, val_stop, "dev", "dev.npz", "dev_val", "dev_eval")
        del soda_f, soda_y, soda_s, series_dev
        g_first, g_stop = eff_splits["godas_eval"]
        proof["godas_opened"], proof["godas_opened_at_monotonic"] = True, time.monotonic()
        g_f, g_y, g_s = th._validate_source("GODAS", *load_src(data_dir, "GODAS"))
        if g_y.shape[0] != 1 or not (0 <= g_first < g_stop <= int(g_y.shape[1])):
            raise ValueError(f"Invalid GODAS member/split: members={g_y.shape[0]}, split={(g_first, g_stop)}")
        eval_branch(post_ocean, post_gate, g_f, g_y, g_s, series_post, g_first, g_stop, "godas", "godas.npz", "godas", "godas_eval")
        del g_f, g_y, g_s, series_post
        post_hashes = {fn: th.file_sha256(run_dir / fn) for fn in WEIGHT_FILENAMES.values()}
        proof["post_eval_weight_sha256"], proof["weights_unchanged_after_eval"] = post_hashes, (post_hashes == pre_hashes)
        if not proof["weights_unchanged_after_eval"]:
            raise RuntimeError("Saved weight SHA256 changed during evaluation")
        record["elapsed_seconds"]["total"], record["status"] = time.perf_counter() - t_total, "completed"
        th.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        record["elapsed_seconds"]["total"] = time.perf_counter() - t_total
        _write_failed(run_dir, record, variant, seed, exc)
        raise

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune one routed multi-horizon (L=2..23) Niño3.4 variant.")
    p.add_argument("--horizon", type=Path, default=Path("runs/horizon-v1"))
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--out-root", type=Path, default=Path("runs/routed-v1"))
    p.add_argument("--data", type=Path, default=Path("data"))
    return p
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_routed(args.variant, args.seed, args.horizon, args.out_root, args.data)
    return 0
if __name__ == "__main__":
    sys.exit(main())
