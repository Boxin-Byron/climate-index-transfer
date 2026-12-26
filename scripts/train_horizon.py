"""Multi-horizon Niño3.4 training pipeline (L=2..23, 9 variants x 3 seeds).

Stages: pre (CMIP5 [0, 141)) -> dev (SODA [0, 74)) & post (SODA [0, 100)), both
fine-tuned independently from exact pre.pt weights. All 3 models are frozen, saved
atomically (pure state_dict), and hashed before any eval or opening GODAS.
dev.npz evaluates pre/dev on SODA [77, 100); godas.npz evaluates pre/post on
GODAS [2, 36). Smoke runs write under <out-root>/smoke/ and never open GODAS.
Top-level imports are stdlib only (Python 3.9 compatible).
"""

import argparse
from contextlib import nullcontext, suppress
from datetime import datetime, timezone
from hashlib import sha256
import json, math, os, platform, sys, time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "horizon_v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = (
    "blind", "shared", "local", "state", "both", "ro", "xro", "shrink", "linear",
)
SEEDS: Tuple[int, ...] = (42, 43, 44)
DISTILL_VARIANTS: Tuple[str, ...] = ("ro", "xro", "linear", "shrink")
PHYSICS_VARIANTS: Tuple[str, ...] = ("ro", "xro", "linear")
VARIANT_FLAGS: Dict[str, Tuple[bool, bool, bool]] = {
    "blind": (False, False, False), "shared": (False, False, True),
    "local": (True, False, True), "state": (False, True, True),
    "both": (True, True, True), "ro": (True, True, True),
    "xro": (True, True, True), "shrink": (True, True, True), "linear": (True, True, True),
}
N_LEADS, N_SEASONS, N_STATES, OVERLAP_MONTHS = 22, 12, 10, 24
PRE_EPOCHS, FT_EPOCHS, SMOKE_EPOCHS = 24, 10, 1
PRE_LR, FT_LR, WEIGHT_DECAY, GRAD_CLIP = 0.002, 0.0005, 0.0001, 1.0
PRE_BATCH, FT_BATCH, EVAL_BATCH = 128, 20, 64
SMOKE_CMIP_MEMBERS, SMOKE_CMIP_ROWS = 2, 20
SMOKE_SODA_DEV_ROWS, SMOKE_SODA_POST_ROWS = 74, 100  # 20/24y SODA destabilizes nonlinear XRO IOD^2 fit; 74/100 keeps 1-epoch smoke finite
DEFAULT_SPLITS: Dict[str, Tuple[int, int]] = {
    "cmip": (0, 141), "soda_dev_train": (0, 74), "soda_dev_val": (77, 100),
    "soda_post_train": (0, 100), "godas_eval": (2, 36),
}
WEIGHT_FILENAMES: Dict[str, str] = {"pre": "pre.pt", "dev": "dev.pt", "post": "post.pt"}


def variant_flags(variant: str) -> Tuple[bool, bool, bool]:
    if not isinstance(variant, str) or variant not in VARIANT_FLAGS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    return VARIANT_FLAGS[variant]

def distill_mode(variant: str) -> Optional[str]:
    variant_flags(variant)
    return variant if variant in DISTILL_VARIANTS else None

def lambda_schedule(variant: str, stage: str, epochs: int) -> List[float]:
    variant_flags(variant)
    if stage not in ("pre", "dev", "post"):
        raise ValueError(f"Unknown stage {stage!r}")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be a positive int, got {epochs!r}")
    if variant not in DISTILL_VARIANTS:
        return [0.0] * epochs
    return [0.5] * epochs if stage == "pre" else [max(0.0, 0.5 - 0.125 * i) for i in range(epochs)]

def resolve_run_dir(out_root: Path, variant: str, seed: int, smoke: bool) -> Path:
    variant_flags(variant)
    if isinstance(seed, bool) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed!r}")
    return (Path(out_root) / "smoke" if smoke else Path(out_root)) / variant / f"S{seed}"

def _resolve_splits(splits: Optional[Mapping[str, Tuple[int, int]]]) -> Dict[str, Tuple[int, int]]:
    eff = dict(DEFAULT_SPLITS)
    if splits is not None:
        if not isinstance(splits, Mapping):
            raise ValueError(f"splits must be a mapping, got {type(splits).__name__}")
        for k, v in splits.items():
            if k not in DEFAULT_SPLITS:
                raise ValueError(f"Unknown split key {k!r}; expected subset of {tuple(DEFAULT_SPLITS)}")
            if (not isinstance(v, tuple) or len(v) != 2
                    or any(isinstance(x, bool) or not isinstance(x, int) for x in v) or not (0 <= v[0] < v[1])):
                raise ValueError(f"Split {k!r} must be a 2-tuple of plain ints with 0 <= first < stop, got {v!r}")
            eff[k] = v
    ds, vf = eff["soda_dev_train"][1], eff["soda_dev_val"][0]
    if vf < ds + 3:
        raise ValueError(f"Temporal leakage: soda_dev_train stop={ds} (12*ds+25={12 * ds + 25}) "
                         f"vs soda_dev_val first={vf} (12*vf={12 * vf}); require vf >= ds + 3")
    return eff


def _atomic_write(path: Path, writer: Callable[[Any], None]) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            if tmp.exists():
                tmp.unlink()
        raise
    if not path.is_file() or path.stat().st_size <= 0:
        raise IOError(f"Saved file is missing or empty: {path}")

def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write(path, lambda h: h.write((json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")))

def atomic_save_state_dict(path: Path, state_dict: Mapping[str, Any]) -> None:
    import torch
    _atomic_write(path, lambda h: torch.save({k: v.detach().cpu().clone() for k, v in state_dict.items()}, h))

def atomic_save_npz(path: Path, arrays: Mapping[str, Any]) -> None:
    import numpy as np
    _atomic_write(path, lambda h: np.savez(h, **arrays))

def file_sha256(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()

def compute_code_sha256(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    root = Path(repo_root)
    rels = (
        "scripts/train_horizon.py", "scripts/horizon_data.py", "models/horizon.py",
        "models/recharge.py", "models/factorial.py", "indices/climate_indices.py",
    )
    return {Path(r).name: file_sha256(root / r) for r in rels if (root / r).is_file()}

def _collect_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "torch"):
        try:
            out[name] = str(getattr(__import__(name), "__version__", "unknown"))
        except Exception:
            out[name] = None
    return out


def _configure_runtime(seed: int) -> None:
    import torch
    torch.set_num_threads(1)
    if hasattr(torch, "get_num_interop_threads") and torch.get_num_interop_threads() != 1:
        with suppress(RuntimeError):
            torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)

def count_parameters(model: Any) -> int:
    return sum(int(p.numel()) * (2 if p.is_complex() else 1) for p in model.parameters())

def build_model(model_cls: Any, variant: str, seed: int) -> Tuple[Any, int]:
    import torch
    flags = variant_flags(variant)
    torch.manual_seed(seed)
    model = model_cls(*flags)
    return model, count_parameters(model)

def _clone_from_state_dict(model_cls: Any, variant: str, state_dict: Mapping[str, Any]) -> Any:
    model = model_cls(*variant_flags(variant))
    model.load_state_dict({k: v.detach().cpu().clone() for k, v in state_dict.items()}, strict=True)
    return _set_grad(model.train(), True)

def _set_grad(model: Any, flag: bool) -> Any:
    for p in model.parameters():
        p.requires_grad_(flag)
    return model

def _freeze_model(model: Any) -> None:
    _set_grad(model.eval(), False)

def _validate_source(source: str, fields: Any, labels: Any, states: Any) -> Tuple[Any, Any, Any]:
    import numpy as np
    f, y, s = (np.ascontiguousarray(a, dtype=np.float32) for a in (fields, labels, states))
    exp_m = 12 * y.shape[1] + OVERLAP_MONTHS if y.ndim == 3 else -1
    if (f.ndim != 5 or f.shape[2:] != (2, 24, 72) or y.ndim != 3 or y.shape[2] != N_SEASONS
            or s.ndim != 3 or s.shape[2] != N_STATES or not (f.shape[0] == y.shape[0] == s.shape[0])
            or f.shape[1] != exp_m or s.shape[1] != exp_m):
        raise ValueError(f"Invalid {source} shapes: {f.shape}, {y.shape}, {s.shape}")
    return f, y, s


def gather_batch(
    fields_t: Any, labels_t: Any, states_t: Any, m_b: Any, o_b: Any, r_b: Any, mo_b: Any,
    offsets: Optional[Any] = None,
) -> Tuple[Any, Any, Any]:
    """Vectorized zero-duplication CPU gather of 3-frame inputs, raw states, and targets."""
    import torch
    if offsets is None:
        offsets = torch.tensor([-2, -1, 0], dtype=torch.long)
    t_idx = o_b[:, None] + offsets[None, :]
    m_col = m_b[:, None]
    return fields_t[m_col, t_idx], states_t[m_col, t_idx], labels_t[m_col, r_b, mo_b]


def compute_batch_loss(
    pred: Any, y_obs: Any, valid: Any, lam: float = 0.0,
    y_distill: Optional[Any] = None, shrink: bool = False,
) -> Tuple[Any, Any, Optional[Any]]:
    """Equal-weighted masked MSE plus optional physics/shrinkage distillation loss."""
    import torch
    if not bool(valid.any()):
        raise ValueError("Batch contains no valid targets")
    pred_v = pred[valid]
    obs_mse = torch.mean((pred_v - y_obs[valid]) ** 2)
    if not (shrink or y_distill is not None):
        if lam != 0.0:
            raise ValueError(f"Non-zero lambda={lam} without distillation target or shrink=True")
        return obs_mse, obs_mse, None
    ctx = nullcontext() if lam > 0.0 else torch.no_grad()
    with ctx:
        dist_mse = torch.mean(pred_v ** 2) if shrink else torch.mean((pred_v - y_distill[valid]) ** 2)
    loss = ((1.0 - lam) * obs_mse + lam * dist_mse) if lam > 0.0 else obs_mse
    return loss, obs_mse, dist_mse


def build_distill_targets(
    states: Any, member: Any, origin: Any, fit_cutoff: int, physics_variant: str, recharge_mod: Any,
) -> Any:
    """Fit per-member causal physics operators on states[:fit_cutoff] -> [n_issues, 22] float32."""
    import numpy as np
    if physics_variant not in PHYSICS_VARIANTS:
        raise ValueError(f"Invalid physics_variant {physics_variant!r}")
    if states.ndim != 3 or states.shape[2] != N_STATES or not (12 <= fit_cutoff <= states.shape[1]):
        raise ValueError(f"Invalid states {states.shape} or fit_cutoff={fit_cutoff}")
    n_issues = int(len(member))
    if n_issues > 0 and (int(np.min(member)) < 0 or int(np.max(member)) >= states.shape[0]):
        raise ValueError("Member index out of bounds for states")

    targets = np.empty((n_issues, N_LEADS), dtype=np.float32)
    for m in range(int(states.shape[0])):
        idx = np.flatnonzero(member == m)
        if idx.size == 0:
            continue
        origins_m = np.asarray(origin[idx], dtype=np.int64)
        if int(origins_m.min()) < 2 or int(origins_m.max()) >= fit_cutoff:
            raise ValueError(f"Causal violation for member {m}: origin >= fit_cutoff {fit_cutoff}")
        coeff = recharge_mod.fit_operator(np.array(states[m, :fit_cutoff], copy=True), variant=physics_variant)
        traj = recharge_mod.forecast(coeff, np.array(states[m, origins_m], copy=True), origins_m)
        seas = np.asarray(recharge_mod.seasonal(traj), dtype=np.float32)
        if seas.shape != (len(origins_m), N_LEADS) or not np.isfinite(seas).all():
            raise ValueError(f"Invalid seasonal distillation output for member {m}: {seas.shape}")
        targets[idx] = seas
    return np.ascontiguousarray(targets, dtype=np.float32)


def _train_stage(
    model: Any, fields: Any, labels: Any, states: Any, index: Tuple[Any, Any, Any, Any, Any],
    distill_targets: Optional[Any], shrink: bool, lambdas: Sequence[float], lr: float,
    batch_size: int, weight_decay: float, grad_clip: float, order_seed: int, stage: str = "",
) -> List[Dict[str, Any]]:
    import torch
    member, origin, row, month, valid = index
    n_issues = int(len(member))
    if n_issues < 1:
        raise ValueError("Training stage has zero issues")
    f_t, y_t, s_t = (torch.from_numpy(a) for a in (fields, labels, states))
    m_t, o_t, r_t, mo_t, v_t = (torch.from_numpy(a) for a in (member, origin, row, month, valid))
    d_t = torch.from_numpy(distill_targets) if distill_targets is not None else None
    offsets = torch.tensor([-2, -1, 0], dtype=torch.long)

    model.train()
    torch.manual_seed(order_seed)
    gen = torch.Generator().manual_seed(order_seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: List[Dict[str, Any]] = []
    for ep, lam in enumerate(lambdas):
        perm = torch.randperm(n_issues, generator=gen)
        loss_s, obs_s, dist_s, valid_n = 0.0, 0.0, 0.0, 0
        for start in range(0, n_issues, batch_size):
            b = perm[start : start + batch_size]
            m_b, o_b, r_b, mo_b, v_b = m_t[b], o_t[b], r_t[b], mo_t[b], v_t[b]
            xb, sb, yb = gather_batch(f_t, y_t, s_t, m_b, o_b, r_b, mo_b, offsets)
            opt.zero_grad(set_to_none=True)
            pred = model(xb, o_b, sb)
            if pred.shape != yb.shape:
                raise ValueError(f"Model output shape {tuple(pred.shape)} != {tuple(yb.shape)}")
            loss, obs_mse, dist_mse = compute_batch_loss(pred, yb, v_b, float(lam), d_t[b] if d_t is not None else None, shrink)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            opt.step()
            n_v = int(v_b.sum().item())
            loss_s, obs_s, valid_n = loss_s + float(loss.item()) * n_v, obs_s + float(obs_mse.item()) * n_v, valid_n + n_v
            if dist_mse is not None:
                dist_s += float(dist_mse.item()) * n_v
        ep_loss, ep_obs = loss_s / valid_n, obs_s / valid_n
        ep_dist = (dist_s / valid_n) if (d_t is not None or shrink) else None
        if not (math.isfinite(ep_loss) and math.isfinite(ep_obs) and (ep_dist is None or math.isfinite(ep_dist))):
            raise ValueError(f"Non-finite training loss at epoch {ep + 1}")
        history.append({"epoch": ep + 1, "lambda": float(lam), "loss": ep_loss, "obs_mse": ep_obs, "distill_mse": ep_dist})
        print(f"[{stage or 'train'}] epoch {ep + 1}/{len(lambdas)} loss={ep_loss:.6f} obs_mse={ep_obs:.6f}", flush=True)
    return history


def predict_issues(
    model: Any, fields: Any, states: Any, member: Any, origin: Any, batch_size: int = EVAL_BATCH,
) -> Any:
    """Deterministic CPU inference over deduplicated (member, origin) issues."""
    import numpy as np, torch
    n_issues = int(len(member))
    f_t, s_t, m_t, o_t = (torch.from_numpy(a) for a in (fields, states, member, origin))
    offsets = torch.tensor([-2, -1, 0], dtype=torch.long)
    model.eval()
    preds = np.empty((n_issues, N_LEADS), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_issues, batch_size):
            stop = min(start + batch_size, n_issues)
            m_b, o_b = m_t[start:stop], o_t[start:stop]
            t_idx = o_b[:, None] + offsets[None, :]
            out = model(f_t[m_b[:, None], t_idx], o_b, s_t[m_b[:, None], t_idx])
            if tuple(out.shape) != (stop - start, N_LEADS):
                raise ValueError(f"Unexpected eval output shape {tuple(out.shape)}")
            preds[start:stop] = out.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(preds).all():
        raise ValueError("Non-finite predictions produced during evaluation")
    return preds


def assemble_grid(
    preds: Any, labels: Any, member: Any, row: Any, month: Any, valid: Any,
    first_row: int, stop_row: int,
) -> Tuple[Any, Any]:
    """Assemble (22, 12, n_years) float32 truth and prediction grids, enforcing exact-once fill."""
    import numpy as np
    n_years = stop_row - first_row
    if (labels.ndim != 3 or labels.shape[0] != 1 or labels.shape[2] != N_SEASONS
            or not bool(np.all(member == 0)) or n_years < 1 or first_row < 0
            or stop_row > labels.shape[1]):
        raise ValueError(f"Invalid single-member eval range [{first_row}, {stop_row})")
    preds_arr = np.asarray(preds, dtype=np.float32)
    if preds_arr.shape != valid.shape or valid.ndim != 2 or valid.shape[1] != N_LEADS:
        raise ValueError(f"Shape mismatch: preds {preds_arr.shape} vs valid {valid.shape}")

    ii, jj = np.nonzero(valid)
    yy, mm = row[ii, jj] - first_row, month[ii, jj]
    if np.any((yy < 0) | (yy >= n_years)) or np.any((mm < 0) | (mm >= N_SEASONS)):
        raise ValueError("Valid index coordinates fall outside target grid bounds")
    filled = np.zeros((N_LEADS, N_SEASONS, n_years), dtype=np.int64)
    np.add.at(filled, (jj, mm, yy), 1)
    if not bool(np.all(filled == 1)):
        raise ValueError(f"Cells must be filled exactly once (min={int(filled.min())}, max={int(filled.max())})")

    grid = np.empty((N_LEADS, N_SEASONS, n_years), dtype=np.float32)
    truth = np.empty_like(grid)
    grid[jj, mm, yy], truth[jj, mm, yy] = preds_arr[ii, jj], labels[0, row[ii, jj], mm]
    expected = np.broadcast_to(labels[0, first_row:stop_row].T[None, :, :], grid.shape)
    if not np.array_equal(truth, expected) or not (np.isfinite(grid).all() and np.isfinite(truth).all()):
        raise ValueError("Truth mismatch or non-finite values in assembled grid")
    return np.ascontiguousarray(truth, dtype=np.float32), np.ascontiguousarray(grid, dtype=np.float32)


def _write_failed(
    run_dir: Path, record: Dict[str, Any], variant: str, seed: int, smoke: bool, exc: BaseException
) -> None:
    minimal = {"status": "failed", "variant": variant, "seed": seed, "smoke": smoke,
               "error": f"{type(exc).__name__}: {exc}"}
    for payload in (dict(record, **minimal), minimal):
        with suppress(Exception):
            atomic_write_json(run_dir / "failed.json", payload)
            return

def _resolve_deps(
    variant: str, load_source_fn: Optional[Callable[..., Any]],
    issue_index_fn: Optional[Callable[..., Any]], model_cls: Optional[Any],
    recharge_mod: Optional[Any], repo_root: Path,
) -> Tuple[Callable[..., Any], Callable[..., Any], Any, Optional[Any]]:
    root_str = str(Path(repo_root))
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    if load_source_fn is None or issue_index_fn is None:
        from scripts import horizon_data
        load_source_fn, issue_index_fn = load_source_fn or horizon_data.load_source, issue_index_fn or horizon_data.issue_index
    if model_cls is None:
        from models.horizon import HorizonNet as model_cls
    if recharge_mod is None and variant in PHYSICS_VARIANTS:
        from models import recharge as recharge_mod
    return load_source_fn, issue_index_fn, model_cls, recharge_mod

def _run_eval(
    models: Mapping[str, Any], fields: Any, labels: Any, states: Any,
    idx_fn: Callable[..., Any], first_row: int, stop_row: int, out_path: Path,
) -> Tuple[float, int, int, str]:
    import numpy as np
    t0 = time.perf_counter()
    member, origin, row, month, valid = idx_fn(int(labels.shape[0]), int(labels.shape[1]), first_row, stop_row)
    arrays: Dict[str, Any] = {}
    for name, net in models.items():
        truth, grid = assemble_grid(
            predict_issues(net, fields, states, member, origin),
            labels, member, row, month, valid, first_row, stop_row,
        )
        if "truth" not in arrays:
            arrays["truth"] = truth
        elif not np.array_equal(arrays["truth"], truth):
            raise ValueError(f"Truth mismatch while evaluating {name}")
        arrays[name] = grid
    atomic_save_npz(out_path, arrays)
    return time.perf_counter() - t0, int(len(member)), int(valid.sum()), file_sha256(out_path)


def run_horizon(
    variant: str, seed: int, data: Path = Path("data"), out_root: Path = Path("runs/horizon-v1"),
    smoke: bool = False, *,
    load_source_fn: Optional[Callable[[Path, str], Tuple[Any, Any, Any]]] = None,
    issue_index_fn: Optional[Callable[[int, int, int, int], Tuple[Any, Any, Any, Any, Any]]] = None,
    model_cls: Optional[Any] = None, recharge_mod: Optional[Any] = None,
    splits: Optional[Mapping[str, Tuple[int, int]]] = None,
    pre_epochs: Optional[int] = None, ft_epochs: Optional[int] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Run pre -> dev/post -> freeze/save -> eval pipeline. Never overwrites an existing dir."""
    smoke = bool(smoke)
    flags, d_mode = variant_flags(variant), distill_mode(variant)
    eff_splits = _resolve_splits(splits)
    run_dir = resolve_run_dir(Path(out_root), variant, seed, smoke)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=False, exist_ok=False)  # Strict no-overwrite; existing dir untouched.

    eff_pre_ep = (SMOKE_EPOCHS if smoke else PRE_EPOCHS) if pre_epochs is None else int(pre_epochs)
    eff_ft_ep = (SMOKE_EPOCHS if smoke else FT_EPOCHS) if ft_epochs is None else int(ft_epochs)
    lams = {s: lambda_schedule(variant, s, eff_pre_ep if s == "pre" else eff_ft_ep)
            for s in ("pre", "dev", "post")}

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "status": "running", "variant": variant,
        "seed": int(seed), "smoke": smoke, "distill_mode": d_mode, "parameters": None,
        "model_flags": {"local": flags[0], "state": flags[1], "season": flags[2]},
        "hyperparams": {
            "pre_epochs": eff_pre_ep, "ft_epochs": eff_ft_ep, "pre_lr": PRE_LR, "ft_lr": FT_LR,
            "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "pre_batch_size": PRE_BATCH,
            "ft_batch_size": FT_BATCH, "lambda_schedule": lams, "splits": {}, "threads": 1, "deterministic": True,
        },
        "samples": {}, "epoch_losses": {s: [] for s in ("pre", "dev", "post")},
        "elapsed_seconds": {k: 0.0 for k in ("pre", "dev", "post", "dev_eval", "godas_eval", "total")},
        "weights": dict(WEIGHT_FILENAMES), "outputs": {},
        "sha256": {"code": {}, "weights": {}, "outputs": {}}, "versions": None,
        "save_before_eval_proof": {"weights_saved_before_eval": False, "godas_opened": False},
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None,
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
    }
    t_total = time.perf_counter()
    try:
        data_dir = Path(data)
        load_src, idx_fn, net_cls, rch_mod = _resolve_deps(
            variant, load_source_fn, issue_index_fn, model_cls, recharge_mod, Path(repo_root)
        )
        _configure_runtime(seed)
        record["versions"], record["sha256"]["code"] = _collect_versions(), compute_code_sha256(Path(repo_root))
        pre_model, n_params = build_model(net_cls, variant, seed)
        record["parameters"] = int(n_params)
        is_shrink, phys_var = (d_mode == "shrink"), (d_mode if d_mode in PHYSICS_VARIANTS else None)

        def fit_stage(stage: str, net: Any, f: Any, y: Any, s: Any, first: int, stop: int,
                      lr: float, batch: int, order_seed: int, phys_key: str) -> None:
            t0 = time.perf_counter()
            idx = idx_fn(int(y.shape[0]), int(y.shape[1]), first, stop)
            cutoff = OVERLAP_MONTHS + 12 * stop
            dist = build_distill_targets(s, idx[0], idx[1], cutoff, phys_var, rch_mod) if phys_var is not None else None
            record["epoch_losses"][stage] = _train_stage(
                net, f, y, s, idx, dist, is_shrink, lams[stage], lr, batch, WEIGHT_DECAY, GRAD_CLIP, order_seed, stage
            )
            record["elapsed_seconds"][stage] = time.perf_counter() - t0
            record["samples"].update({
                f"{stage}_issues": int(len(idx[0])), f"{stage}_valid_targets": int(idx[4].sum()),
                phys_key: int(cutoff) if phys_var is not None else None,
            })
            _freeze_model(net)
            atomic_save_state_dict(run_dir / WEIGHT_FILENAMES[stage], net.state_dict())

        # Stage 1: CMIP5 pretraining
        cmip_f, cmip_y, cmip_s = _validate_source("CMIP5", *load_src(data_dir, "CMIP5"))
        cmip_first, cmip_stop = eff_splits["cmip"]
        if smoke:
            cmip_m = min(SMOKE_CMIP_MEMBERS, cmip_f.shape[0])
            cmip_stop = min(cmip_first + SMOKE_CMIP_ROWS, cmip_stop, cmip_y.shape[1])
            cmip_f, cmip_y, cmip_s = cmip_f[:cmip_m], cmip_y[:cmip_m], cmip_s[:cmip_m]
        record["samples"].update(cmip_members=int(cmip_f.shape[0]))
        record["hyperparams"]["splits"]["cmip"] = [cmip_first, cmip_stop]
        fit_stage("pre", pre_model, cmip_f, cmip_y, cmip_s, cmip_first, cmip_stop, PRE_LR, PRE_BATCH, seed, "cmip_phys_months")
        pre_state = {k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()}
        del cmip_f, cmip_y, cmip_s

        # Stage 2: SODA dev and post fine-tuning (independent from exact same pre.pt)
        soda_f, soda_y, soda_s = _validate_source("SODA", *load_src(data_dir, "SODA"))
        soda_rows = int(soda_y.shape[1])
        dev_first, dev_stop = eff_splits["soda_dev_train"]
        post_first, post_stop = eff_splits["soda_post_train"]
        val_first, val_stop = eff_splits["soda_dev_val"]
        if smoke:
            dev_stop = min(dev_first + SMOKE_SODA_DEV_ROWS, dev_stop, soda_rows)
            post_stop = min(post_first + SMOKE_SODA_POST_ROWS, post_stop, soda_rows)
        dev_model = _clone_from_state_dict(net_cls, variant, pre_state)
        fit_stage("dev", dev_model, soda_f, soda_y, soda_s, dev_first, dev_stop, FT_LR, FT_BATCH, seed + 1, "soda_dev_phys_months")
        post_model = _clone_from_state_dict(net_cls, variant, pre_state)
        fit_stage("post", post_model, soda_f, soda_y, soda_s, post_first, post_stop, FT_LR, FT_BATCH, seed + 1, "soda_post_phys_months")
        del pre_state
        record["hyperparams"]["splits"].update(
            soda_dev_train=[dev_first, dev_stop], soda_dev_val=[val_first, val_stop],
            soda_post_train=[post_first, post_stop], godas_eval=None if smoke else list(eff_splits["godas_eval"]),
        )

        # Strict Save-Before-Eval Barrier
        for net in (pre_model, dev_model, post_model):
            _freeze_model(net)
        pre_hashes: Dict[str, str] = {}
        for fname in WEIGHT_FILENAMES.values():
            wpath = run_dir / fname
            if not wpath.is_file() or wpath.stat().st_size <= 0:
                raise IOError(f"Weight snapshot missing or empty before evaluation: {wpath}")
            pre_hashes[fname] = file_sha256(wpath)
        record["sha256"]["weights"] = dict(pre_hashes)
        proof: Dict[str, Any] = {
            "weights_saved_before_eval": True, "weights_saved_at_monotonic": time.monotonic(),
            "weights_saved_at_utc": datetime.now(timezone.utc).isoformat(), "dev_eval_started_at_monotonic": None,
            "godas_opened": False, "godas_opened_at_monotonic": None, "pre_eval_weight_sha256": dict(pre_hashes),
            "post_eval_weight_sha256": None, "weights_unchanged_after_eval": None,
        }
        record["save_before_eval_proof"] = proof

        # Evaluation 1 & 2 (SODA dev val: pre/dev; GODAS formal only: pre/post)
        def eval_split(models_map: Mapping[str, Any], f: Any, y: Any, s: Any, first: int, stop: int,
                       out_key: str, fname: str, prefix: str, elapsed_key: str) -> None:
            sec, n_iss, n_val, digest = _run_eval(models_map, f, y, s, idx_fn, first, stop, run_dir / fname)
            record["elapsed_seconds"][elapsed_key] = sec
            record["samples"].update({f"{prefix}_issues": n_iss, f"{prefix}_valid_targets": n_val})
            record["outputs"][out_key], record["sha256"]["outputs"][fname] = fname, digest

        proof["dev_eval_started_at_monotonic"] = time.monotonic()
        record["samples"].update(godas_issues=None, godas_valid_targets=None)
        eval_split({"pre": pre_model, "dev": dev_model}, soda_f, soda_y, soda_s, val_first, val_stop, "dev", "dev.npz", "dev_val", "dev_eval")
        del soda_f, soda_y, soda_s
        if not smoke:
            g_first, g_stop = eff_splits["godas_eval"]
            proof["godas_opened"], proof["godas_opened_at_monotonic"] = True, time.monotonic()
            g_f, g_y, g_s = _validate_source("GODAS", *load_src(data_dir, "GODAS"))
            eval_split({"pre": pre_model, "post": post_model}, g_f, g_y, g_s, g_first, g_stop, "godas", "godas.npz", "godas", "godas_eval")
            del g_f, g_y, g_s

        post_hashes = {fname: file_sha256(run_dir / fname) for fname in WEIGHT_FILENAMES.values()}
        proof["post_eval_weight_sha256"], proof["weights_unchanged_after_eval"] = post_hashes, (post_hashes == pre_hashes)
        if not proof["weights_unchanged_after_eval"]:
            raise RuntimeError("Saved weight SHA256 changed during evaluation")
        record["elapsed_seconds"]["total"], record["status"] = time.perf_counter() - t_total, "completed"
        atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        record["elapsed_seconds"]["total"] = time.perf_counter() - t_total
        _write_failed(run_dir, record, variant, seed, smoke, exc)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train one multi-horizon (L=2..23) Niño3.4 HorizonNet variant.")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out-root", type=Path, default=Path("runs/horizon-v1"))
    p.add_argument("--smoke", action="store_true", help="1-epoch subset run; never opens GODAS")
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_horizon(args.variant, args.seed, args.data, args.out_root, args.smoke)
    return 0

if __name__ == "__main__":
    sys.exit(main())
