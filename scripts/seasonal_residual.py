"""Seasonal-reference residual transfer trainer for frozen pooled ocean backbones.

Objective: pred = P + (f(Adapter(z)) - f(z)), where P is the same-seed frozen
seasonal L=7 post-trained reference forecast and f is the frozen decoder.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import multimodal_train as mmt  # noqa: E402

SCHEMA_VERSION = "seasonal-residual-run-v1"
ADAPTERS_SCHEMA_VERSION = "seasonal-residual-adapters-v1"
VARIANTS = ("ocean", "joint", "both", "shift", "both_shift")
PHYSICAL_VARIANTS = frozenset(("both", "both_shift"))
EXTRA_CODE_BASENAMES = ("seasonal_residual.py", "score_grid.py")
TRUTH_TOL = 1e-6


def _resolve_code_sha256(code_files: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Hash the 7 upstream files plus seasonal_residual.py and score_grid.py."""
    base_names = mmt.EXPECTED_CODE_BASENAMES + mmt.PHYSICAL_CODE_BASENAMES
    if code_files is None:
        digests = mmt._resolve_code_sha256(None, include_physical=True)
        for name in EXTRA_CODE_BASENAMES:
            digests[name] = mmt._sha256_file(REPO_ROOT / "scripts" / name)
        return digests
    if not isinstance(code_files, Mapping):
        raise ValueError("code_files must be a mapping of basename to path")
    for name in base_names + EXTRA_CODE_BASENAMES:
        if name not in code_files:
            raise ValueError(f"code_files missing required entry: {name}")
    digests = mmt._resolve_code_sha256(
        {k: code_files[k] for k in base_names}, include_physical=True
    )
    for name in EXTRA_CODE_BASENAMES:
        digests[name] = mmt._sha256_file(Path(code_files[name]))
    return digests


def _validate_score_grid_mod(mod: Any) -> None:
    if any(not callable(getattr(mod, a, None)) for a in ("run_name", "task_id", "_check_one_run")):
        raise ValueError("score_grid module missing required callable")
    wf = getattr(mod, "WEIGHT_FILES", None)
    if not isinstance(wf, (tuple, list)) or not wf:
        raise ValueError("score_grid module missing non-empty WEIGHT_FILES")


def _check_json_strict(path: Path) -> None:
    def _bad(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant {token} in {path.name}")

    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{path.name} must contain a JSON object")


def _load_reference_forecasts(
    np_mod: Any,
    score_grid_mod: Any,
    ref_root: Path,
    ocean_seed: int,
    truth_np: Any,
    year_arr: Any,
    month_arr: Any,
) -> Tuple[Any, Dict[str, str], float]:
    """Load the 12 same-seed L=7 seasonal reference post predictions into [408]."""
    ref_root = Path(ref_root)
    if ref_root.is_symlink() or not ref_root.is_dir():
        raise (
            ValueError("reference_dir must not be a symlink")
            if ref_root.is_symlink()
            else FileNotFoundError("reference_dir is not a directory")
        )
    p_ref64, reference_sha256, ref_code_sha, max_truth_diff = (
        np_mod.full(mmt.NUM_ROWS, np_mod.nan, dtype=np_mod.float64),
        {},
        None,
        0.0,
    )
    exp_years, weight_files = (
        np_mod.arange(mmt.START_YEAR, mmt.END_YEAR + 1, dtype=np_mod.int64),
        tuple(score_grid_mod.WEIGHT_FILES),
    )
    # Explicitly access ONLY the 12 same-seed L=7 dirs; never iterate ref_root.
    for month in range(1, 13):
        rname, rtid = (
            score_grid_mod.run_name(mmt.LEAD_MONTHS, month, ocean_seed),
            score_grid_mod.task_id(mmt.LEAD_MONTHS, month, ocean_seed),
        )
        rdir = ref_root / rname
        if rdir.is_symlink():
            raise ValueError(f"{rname}: reference directory must not be a symlink")
        if not rdir.is_dir():
            raise FileNotFoundError(f"{rname}: missing reference directory")
        if (rdir / "failed.json").exists() or (rdir / "failed.json").is_symlink():
            raise ValueError(f"{rname}: reference run contains failed.json")
        for fname in ("run.json", "predictions.csv") + weight_files:
            if (rdir / fname).is_symlink():
                raise ValueError(f"{rname}: {fname} must not be a symlink")
        if (rdir / "run.json").is_file():
            _check_json_strict(rdir / "run.json")
        info, pred, digests = score_grid_mod._check_one_run(
            rdir, mmt.LEAD_MONTHS, month, ocean_seed, rtid
        )
        if not isinstance(info, Mapping) or not isinstance(info.get("code_sha256"), Mapping):
            raise ValueError(f"{rname}: reference run.json missing code_sha256 mapping")
        cur_code = dict(info["code_sha256"])
        if ref_code_sha is None:
            ref_code_sha = cur_code
        elif cur_code != ref_code_sha:
            raise ValueError(
                f"{rname}: reference code_sha256 differs across months for S{ocean_seed}"
            )
        if (
            not isinstance(digests, (tuple, list))
            or len(digests) < 2
            or not mmt._is_sha256_hex(digests[1])
        ):
            raise ValueError(f"{rname}: malformed predictions.csv SHA-256")
        reference_sha256[rname] = digests[1]
        row_idx = np_mod.arange(mmt.NUM_YEARS, dtype=np_mod.int64) * 12 + (month - 1)
        if not bool(np_mod.array_equal(year_arr[row_idx], exp_years)) or not bool(
            np_mod.all(month_arr[row_idx] == month)
        ):
            raise ValueError(f"{rname}: year-major calendar alignment check failed")
        if not isinstance(pred, Mapping) or "truth" not in pred or "post" not in pred:
            raise ValueError(f"{rname}: missing truth/post arrays in predictions")
        for key in ("truth", "post"):
            arr = pred[key]
            if (
                not isinstance(arr, np_mod.ndarray)
                or arr.ndim != 1
                or arr.shape != (mmt.NUM_YEARS,)
                or not np_mod.issubdtype(arr.dtype, np_mod.floating)
                or not bool(np_mod.isfinite(arr).all())
            ):
                raise ValueError(f"{rname}: invalid reference {key!r} array")
        dev = float(
            np_mod.abs(
                pred["truth"].astype(np_mod.float64, copy=False)
                - truth_np[row_idx].astype(np_mod.float64)
            ).max()
        )
        if not (dev <= TRUTH_TOL):
            raise ValueError(f"{rname}: truth differs from fields by {dev:.3g}")
        max_truth_diff = max(max_truth_diff, dev)
        p_ref64[row_idx] = pred["post"].astype(np_mod.float64, copy=False)
    p_ref = np_mod.ascontiguousarray(p_ref64, dtype=np_mod.float32)
    if (
        len(reference_sha256) != 12
        or not bool(np_mod.isfinite(p_ref64).all())
        or not bool(np_mod.isfinite(p_ref).all())
    ):
        raise RuntimeError("Incomplete or non-finite seasonal reference forecast array")
    return p_ref, reference_sha256, max_truth_diff


def _forward_residual_validate(
    torch_mod: Any,
    ocean_model: Any,
    adapter: Any,
    z_in: Any,
    f_base: Any,
    p_base: Any,
    slp: Any,
    olr: Any,
    olr5: Any,
    soi: Any,
    scale: Any,
    batch_size: int,
    label: str,
    phys_inputs: Optional[Tuple[Any, Any, Any]] = None,
) -> Tuple[Any, Any, Any]:
    """Compute P + (f(Adapter(z)) - f(z)) with parentheses-first precision."""
    z_out = mmt._call_adapter(adapter, z_in, slp, olr, olr5, soi, scale, phys_inputs)
    mmt._validate_tensor(torch_mod, z_out, f"z_{label}", (batch_size, 3, 32))
    f_adapted = ocean_model.decode(z_out)
    mmt._validate_tensor(torch_mod, f_adapted, f"f_{label}", (batch_size,))
    delta = f_adapted - f_base
    pred = p_base + delta
    mmt._validate_tensor(torch_mod, pred, f"pred_{label}", (batch_size,))
    return z_out, delta, pred


def _validate_loaded_payload(
    torch_mod: Any,
    payload: Any,
    task_id: int,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    smoke: bool,
    steps: Tuple[int, ...],
    primary_step: int,
    expected_scale: Any,
) -> None:
    if not isinstance(payload, Mapping) or payload.get("schema_version") != ADAPTERS_SCHEMA_VERSION:
        raise ValueError("Reloaded adapters.pt schema mismatch")
    for k, want in (
        ("task_id", task_id),
        ("year", year),
        ("ocean_seed", ocean_seed),
        ("adapter_seed", adapter_seed),
        ("lead", mmt.LEAD_MONTHS),
        ("primary_step", int(primary_step)),
    ):
        if not mmt._is_exact_int(payload.get(k)) or payload.get(k) != want:
            raise ValueError(f"Reloaded adapters.pt mismatch: {k}")
    if not isinstance(payload.get("variants"), (list, tuple)) or list(payload["variants"]) != list(
        VARIANTS
    ):
        raise ValueError("Reloaded adapters.pt mismatch: variants")
    if (
        payload.get("smoke") is not bool(smoke)
        or not isinstance(payload.get("steps"), (list, tuple))
        or [s for s in payload["steps"] if mmt._is_exact_int(s)] != [int(s) for s in steps]
        or len(payload["steps"]) != len(steps)
    ):
        raise ValueError("Reloaded adapters.pt mismatch: smoke/steps")
    sc = payload.get("scale")
    if not isinstance(sc, torch_mod.Tensor) or not bool(torch_mod.equal(sc, expected_scale)):
        raise ValueError("Reloaded adapters.pt scale mismatch")
    adapters, expected_steps = payload.get("adapters"), {int(s) for s in steps}
    if not isinstance(adapters, Mapping):
        raise ValueError("Reloaded adapters.pt missing adapters mapping")
    for v in VARIANTS:
        if v not in adapters or not isinstance(adapters[v], Mapping):
            raise ValueError(f"Reloaded adapters.pt missing variant {v!r}")
        rk = adapters[v].keys()
        if not all(mmt._is_exact_int(k) for k in rk) or {int(k) for k in rk} != expected_steps:
            raise ValueError(f"Reloaded adapters.pt step keys mismatch for {v!r}")


def _route_train_inputs(
    torch_mod: Any,
    variant: str,
    slp: Any,
    olr: Any,
    olr5: Any,
    soi: Any,
    wind: Any,
    days: Any,
    salt: Any,
) -> Tuple[Any, Any, Any, Any, Optional[Tuple[Any, Any, Any]]]:
    if variant == "shift":
        return (
            torch_mod.roll(slp, 12, 0),
            torch_mod.roll(olr, 12, 0),
            torch_mod.roll(olr5, 12, 0),
            torch_mod.roll(soi, 12, 0),
            None,
        )
    if variant == "both_shift":
        return (
            slp,
            olr,
            olr5,
            soi,
            (torch_mod.roll(wind, 12, 0), torch_mod.roll(days, 12, 0), torch_mod.roll(salt, 12, 0)),
        )
    return slp, olr, olr5, soi, ((wind, days, salt) if variant == "both" else None)


def _slice_split(
    np_mod: Any,
    torch_mod: Any,
    ocean_model: Any,
    ocean_np: Any,
    month_arr: Any,
    p_ref_np: Any,
    aux_np: Mapping[str, Any],
    wind_np: Any,
    days_np: Any,
    salt_np: Any,
    indices: Any,
    tag: str,
) -> Tuple[Any, Any, Any, Tuple[Any, Any, Any, Any], Tuple[Any, Any, Any]]:
    n = int(indices.shape[0])
    z = mmt._cache_tokens(
        np_mod,
        torch_mod,
        ocean_model,
        np_mod.ascontiguousarray(ocean_np[indices], dtype=np_mod.float32),
        np_mod.ascontiguousarray(month_arr[indices], dtype=np_mod.int64),
    )
    with torch_mod.no_grad():
        f_base = ocean_model.decode(z).detach().cpu().clone()
    mmt._validate_tensor(torch_mod, f_base, f"f_{tag}", (n,))
    p_base = mmt._to_float32_tensor(np_mod, torch_mod, p_ref_np, indices)
    mmt._validate_tensor(torch_mod, p_base, f"p_{tag}", (n,), require_float32=True)
    if f_base.requires_grad or p_base.requires_grad:
        raise RuntimeError(f"f_{tag} and p_{tag} must not require gradients")
    atm = tuple(
        mmt._to_float32_tensor(np_mod, torch_mod, aux_np[k], indices)
        for k in ("slp", "olr", "olr5", "soi")
    )
    phys = (
        mmt._to_float32_tensor(np_mod, torch_mod, wind_np, indices),
        mmt._to_int64_tensor(np_mod, torch_mod, days_np, indices),
        mmt._to_float32_tensor(np_mod, torch_mod, salt_np, indices),
    )
    return z, f_base, p_base, atm, phys


def _train_one_variant(
    np_mod: Any,
    torch_mod: Any,
    ocean_model: Any,
    multimodal_mod: Any,
    physical_mod: Any,
    variant: str,
    adapter_seed: int,
    z_train: Any,
    f_train: Any,
    p_train: Any,
    y_train: Any,
    atm_train: Tuple[Any, Any, Any, Any],
    phys_train: Tuple[Any, Any, Any],
    scale: Any,
    steps: Tuple[int, ...],
    micro_batch_size: int,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, float], Dict[str, int], Dict[str, float], float]:
    """Train one adapter variant on frozen train tensors and return checkpoints/stats."""
    t0 = time.perf_counter()
    mmt._seed_all(np_mod, torch_mod, adapter_seed)
    n_train = int(z_train.shape[0])
    slp_in, olr_in, olr5_in, soi_in, phys_in = _route_train_inputs(
        torch_mod, variant, *atm_train, *phys_train
    )
    adapter = mmt._build_adapter(variant, adapter_seed, multimodal_mod, physical_mod)
    mmt._verify_no_param_sharing(ocean_model, adapter, variant)
    pcount = mmt._count_parameters(adapter)

    adapter.eval()
    with torch_mod.no_grad():
        z_init, d_init, p_init = _forward_residual_validate(
            torch_mod,
            ocean_model,
            adapter,
            z_train,
            f_train,
            p_train,
            slp_in,
            olr_in,
            olr5_in,
            soi_in,
            scale,
            n_train,
            f"init[{variant}]",
            phys_in,
        )
        dz, dd, dp = (
            float((z_init - z_train).abs().max().item()),
            float(d_init.abs().max().item()),
            float((p_init - p_train).abs().max().item()),
        )
        if dz != 0.0 or not (dd <= mmt.ZERO_INIT_PRED_TOL) or not (dp <= mmt.ZERO_INIT_PRED_TOL):
            raise RuntimeError(
                f"Zero-init mismatch for {variant}: z={dz:.3e} delta={dd:.3e} pred={dp:.3e}"
            )
    zero_check = {"max_z_abs_diff": dz, "max_delta_abs_diff": dd, "max_pred_abs_diff": dp}

    params = [p for p in adapter.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError(f"Adapter {variant!r} has no trainable parameters")
    opt = torch_mod.optim.AdamW(params, lr=mmt.LR, weight_decay=mmt.WEIGHT_DECAY)
    step_set, max_step = {int(s) for s in steps}, max(steps)
    states: Dict[int, Dict[str, Any]] = {}
    losses: Dict[str, float] = {}
    for step in range(1, max_step + 1):
        adapter.train()
        if ocean_model.training:
            raise RuntimeError(f"Backbone entered train mode at {variant} step {step}")
        opt.zero_grad(set_to_none=True)
        if micro_batch_size == 0 or micro_batch_size >= n_train:
            _, _, pred = _forward_residual_validate(
                torch_mod,
                ocean_model,
                adapter,
                z_train,
                f_train,
                p_train,
                slp_in,
                olr_in,
                olr5_in,
                soi_in,
                scale,
                n_train,
                variant,
                phys_in,
            )
            loss = torch_mod.nn.functional.mse_loss(pred, y_train, reduction="mean")
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss for {variant} at step {step}")
            loss.backward()
        else:
            loss_val = 0.0
            for s in range(0, n_train, micro_batch_size):
                e = min(s + micro_batch_size, n_train)
                pc = None if phys_in is None else tuple(t[s:e] for t in phys_in)
                _, _, pred = _forward_residual_validate(
                    torch_mod,
                    ocean_model,
                    adapter,
                    z_train[s:e],
                    f_train[s:e],
                    p_train[s:e],
                    slp_in[s:e],
                    olr_in[s:e],
                    olr5_in[s:e],
                    soi_in[s:e],
                    scale,
                    e - s,
                    variant,
                    pc,
                )
                cl = torch_mod.nn.functional.mse_loss(pred, y_train[s:e], reduction="sum") / float(
                    n_train
                )
                cv = float(cl.detach().item())
                if not math.isfinite(cv):
                    raise RuntimeError(f"Non-finite chunk loss for {variant} step {step}")
                loss_val += cv
                cl.backward()
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss for {variant} at step {step}")
        for pn, pv in adapter.named_parameters():
            if pv.grad is not None and not bool(torch_mod.isfinite(pv.grad).all().item()):
                raise RuntimeError(f"Non-finite grad for {variant}.{pn} step {step}")
        for b_name, b_val in ocean_model.named_parameters():
            if b_val.grad is not None:
                raise RuntimeError(f"Backbone {b_name!r} received grad")
        gn = torch_mod.nn.utils.clip_grad_norm_(params, mmt.GRAD_CLIP_NORM)
        if not math.isfinite(float(gn.item()) if hasattr(gn, "item") else float(gn)):
            raise RuntimeError(f"Non-finite grad norm for {variant} at step {step}")
        opt.step()
        for pn, pv in adapter.named_parameters():
            if not bool(torch_mod.isfinite(pv).all().item()):
                raise RuntimeError(f"Non-finite weight for {variant}.{pn} step {step}")
        if step in step_set:
            states[int(step)] = {
                k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()
            }
            losses[str(step)] = loss_val
    return states, losses, pcount, zero_check, time.perf_counter() - t0


def run_task(
    task_id: int,
    fields_path: Path,
    physical_fields_path: Path,
    pooled_dir: Path,
    reference_dir: Path,
    out_root: Path,
    threads: int = 1,
    smoke: bool = False,
    micro_batch_size: int = 0,
    fields_mod: Optional[Any] = None,
    pooled_mod: Optional[Any] = None,
    multimodal_mod: Optional[Any] = None,
    physical_fields_mod: Optional[Any] = None,
    physical_mod: Optional[Any] = None,
    score_grid_mod: Optional[Any] = None,
    code_files: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one seasonal-reference residual transfer task."""
    start_time = time.perf_counter()
    if not mmt._is_exact_int(threads) or threads < 1:
        raise ValueError(f"threads must be an int >= 1, got {threads!r}")
    if not mmt._is_exact_int(micro_batch_size) or micro_batch_size < 0:
        raise ValueError(f"micro_batch_size must be an int >= 0, got {micro_batch_size!r}")
    if not isinstance(smoke, bool):
        raise ValueError(f"smoke must be a bool, got {smoke!r}")
    year, ocean_seed, adapter_seed = mmt.decode_task_id(task_id)
    fields_path, phys_path = Path(fields_path), Path(physical_fields_path)
    pooled_dir, reference_dir = Path(pooled_dir), Path(reference_dir)
    out_root_resolved = mmt._validate_out_root(Path(out_root))
    task_name = mmt.format_task_name(year, ocean_seed, adapter_seed)
    task_dir = mmt._create_task_dir(out_root_resolved, task_name, smoke)
    stage = "init"

    try:
        stage = "import"
        np_mod, torch_mod = mmt._import_numpy(), mmt._import_torch()
        fields_mod, pooled_mod, multimodal_mod = mmt._load_sibling_modules(
            fields_mod, pooled_mod, multimodal_mod
        )
        physical_fields_mod, physical_mod = mmt._load_physical_modules(
            physical_fields_mod, physical_mod
        )
        score_grid_mod = (
            importlib.import_module("scripts.score_grid")
            if score_grid_mod is None
            else score_grid_mod
        )
        torch_mod.set_num_threads(threads)
        try:
            torch_mod.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch_mod.use_deterministic_algorithms(True)

        stage = "validate_code_and_inputs"
        code_sha256 = _resolve_code_sha256(code_files)
        fields_sha256, physical_fields_sha256 = (
            mmt._sha256_file(fields_path),
            mmt._sha256_file(phys_path),
        )
        mmt._validate_multimodal_mod(multimodal_mod)
        mmt._validate_physical_modules(physical_fields_mod, physical_mod)
        _validate_score_grid_mod(score_grid_mod)
        stage = "validate_pooled"
        seed_dir, post_sha256 = mmt._validate_pooled_dir(pooled_dir, ocean_seed)
        stage = "load_fields"
        fields = fields_mod.load_fields(fields_path)
        ocean_np, truth_np, year_arr, month_arr = mmt._validate_fields(np_mod, fields)
        stage = "validate_fold"
        train_idx, test_idx, aux_np = mmt._validate_fold(
            np_mod, fields_mod.make_fold(fields, year), year_arr, month_arr, year
        )
        stage = "load_physical"
        phys_fields = physical_fields_mod.load_physical(phys_path)
        stage = "validate_physical_fold"
        wind_np, days_np, salt_np = mmt._validate_physical_fold(
            np_mod, physical_fields_mod.make_physical_fold(phys_fields, year), train_idx, test_idx
        )
        stage = "load_reference"
        p_ref_np, reference_sha256, max_ref_truth_diff = _load_reference_forecasts(
            np_mod, score_grid_mod, reference_dir, ocean_seed, truth_np, year_arr, month_arr
        )
        stage = "load_backbone"
        ocean_model = pooled_mod.load_frozen(seed_dir, expected_seed=ocean_seed)
        if any(not callable(getattr(ocean_model, a, None)) for a in ("tokens", "decode")):
            raise ValueError("Backbone ocean_model missing callable tokens()/decode()")
        if ocean_model.training or any(
            bp.requires_grad or bp.grad is not None for bp in ocean_model.parameters()
        ):
            raise RuntimeError("load_frozen() returned non-frozen or training backbone")
        backbone_snapshot = {
            k: v.detach().cpu().clone() for k, v in ocean_model.state_dict().items()
        }
        mmt._verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "loaded")
        mmt._seed_all(np_mod, torch_mod, adapter_seed)

        # Phase 1: Train-only tokens, scale, and base outputs (do not slice test_idx).
        stage = "train_tokens"
        n_train = int(train_idx.shape[0])
        z_train, f_train, p_train, atm_train, phys_train = _slice_split(
            np_mod,
            torch_mod,
            ocean_model,
            ocean_np,
            month_arr,
            p_ref_np,
            aux_np,
            wind_np,
            days_np,
            salt_np,
            train_idx,
            "train",
        )
        stage = "train_scale"
        scale_raw = multimodal_mod.train_scale(z_train)
        mmt._validate_tensor(torch_mod, scale_raw, "scale", (32,))
        scale = scale_raw.detach().cpu().clone()
        y_train = mmt._to_float32_tensor(np_mod, torch_mod, truth_np, train_idx)

        # Phase 2: Train all 5 variants (test rows untouched).
        stage = "train_variants"
        steps, primary_step = (
            (mmt.SMOKE_STEPS, mmt.SMOKE_PRIMARY_STEP)
            if smoke
            else (mmt.FULL_STEPS, mmt.PRIMARY_STEP)
        )
        max_step, train_elapsed = max(steps), 0.0
        adapter_states, train_losses, param_counts, zero_init_checks = {}, {}, {}, {}
        for variant in VARIANTS:
            st, ls, pc, zc, dt = _train_one_variant(
                np_mod,
                torch_mod,
                ocean_model,
                multimodal_mod,
                physical_mod,
                variant,
                adapter_seed,
                z_train,
                f_train,
                p_train,
                y_train,
                atm_train,
                phys_train,
                scale,
                steps,
                micro_batch_size,
            )
            (
                adapter_states[variant],
                train_losses[variant],
                param_counts[variant],
                zero_init_checks[variant],
            ) = st, ls, pc, zc
            train_elapsed += dt

        stage = "verify_pre_save"
        mmt._verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "pre_save")
        stage = "save_adapters"
        adapters_path = task_dir / "adapters.pt"
        mmt._save_torch_private(
            torch_mod,
            adapters_path,
            {
                "schema_version": ADAPTERS_SCHEMA_VERSION,
                "task_id": int(task_id),
                "year": int(year),
                "ocean_seed": int(ocean_seed),
                "adapter_seed": int(adapter_seed),
                "lead": mmt.LEAD_MONTHS,
                "smoke": bool(smoke),
                "variants": list(VARIANTS),
                "steps": [int(s) for s in steps],
                "primary_step": int(primary_step),
                "scale": scale.detach().cpu().clone(),
                "adapters": adapter_states,
            },
        )
        adapters_sha256 = mmt._sha256_file(adapters_path)
        stage = "verify_post_save"
        mmt._verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "post_save")

        # Phase 3: Test tokens & replay inference ONLY AFTER adapters.pt is saved.
        stage = "test_tokens"
        month_test = np_mod.ascontiguousarray(month_arr[test_idx], dtype=np_mod.int64)
        truth_test = np_mod.ascontiguousarray(truth_np[test_idx], dtype=np_mod.float32)
        year_test, n_test = year_arr[test_idx], int(test_idx.shape[0])
        z_test, f_test, p_test, atm_test, phys_test = _slice_split(
            np_mod,
            torch_mod,
            ocean_model,
            ocean_np,
            month_arr,
            p_ref_np,
            aux_np,
            wind_np,
            days_np,
            salt_np,
            test_idx,
            "test",
        )

        stage = "replay_inference"
        loaded = torch_mod.load(str(adapters_path), map_location="cpu", weights_only=True)
        _validate_loaded_payload(
            torch_mod,
            loaded,
            task_id,
            year,
            ocean_seed,
            adapter_seed,
            smoke,
            steps,
            primary_step,
            scale,
        )
        loaded_scale = loaded["scale"]
        pred_rows: List[Tuple[Any, ...]] = []
        with torch_mod.no_grad():
            for i in range(n_test):
                pred_rows.append(
                    (
                        int(year_test[i]),
                        int(month_test[i]),
                        int(ocean_seed),
                        int(adapter_seed),
                        "raw",
                        0,
                        float(truth_test[i]),
                        float(p_test[i].item()),
                    )
                )
            for variant in VARIANTS:
                phys_eval = phys_test if variant in PHYSICAL_VARIANTS else None
                for step in steps:
                    mmt._seed_all(np_mod, torch_mod, adapter_seed)
                    ev = mmt._build_adapter(variant, adapter_seed, multimodal_mod, physical_mod)
                    ev.load_state_dict(loaded["adapters"][variant][int(step)], strict=True)
                    ev.eval()
                    _, _, pred_ev = _forward_residual_validate(
                        torch_mod,
                        ocean_model,
                        ev,
                        z_test,
                        f_test,
                        p_test,
                        *atm_test,
                        loaded_scale,
                        n_test,
                        f"eval[{variant}:{step}]",
                        phys_eval,
                    )
                    for i in range(n_test):
                        pred_rows.append(
                            (
                                int(year_test[i]),
                                int(month_test[i]),
                                int(ocean_seed),
                                int(adapter_seed),
                                variant,
                                int(step),
                                float(truth_test[i]),
                                float(pred_ev[i].item()),
                            )
                        )
        expected_rows = 12 * (1 + len(VARIANTS) * len(steps))
        if len(pred_rows) != expected_rows:
            raise RuntimeError(f"Expected {expected_rows} prediction rows, got {len(pred_rows)}")
        mmt._verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "post_replay")

        stage = "write_predictions"
        predictions_path = task_dir / "predictions.csv"
        mmt._write_predictions_csv(predictions_path, pred_rows)
        predictions_sha256 = mmt._sha256_file(predictions_path)
        stage = "write_run_json"
        elapsed_sec = time.perf_counter() - start_time
        est_120 = max(0.0, elapsed_sec - train_elapsed) + train_elapsed * (120.0 / float(max_step))
        run_meta: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "adapters_schema": ADAPTERS_SCHEMA_VERSION,
            "status": "completed",
            "smoke": bool(smoke),
            "task_id": int(task_id),
            "task_name": task_name,
            "year": int(year),
            "ocean_seed": int(ocean_seed),
            "adapter_seed": int(adapter_seed),
            "lead": mmt.LEAD_MONTHS,
            "variants": list(VARIANTS),
            "steps": [int(s) for s in steps],
            "primary_step": int(primary_step),
            "n_train": n_train,
            "n_test": n_test,
            "train_end_year": int(year - 2),
            "param_counts": param_counts,
            "optimizer": {
                "name": "AdamW",
                "lr": mmt.LR,
                "weight_decay": mmt.WEIGHT_DECAY,
                "grad_clip_norm": mmt.GRAD_CLIP_NORM,
                "micro_batch_size": int(micro_batch_size),
                "full_batch_equivalent": True,
            },
            "seeds": {
                "ocean_seed": int(ocean_seed),
                "adapter_seed": int(adapter_seed),
                "threads": int(threads),
                "deterministic_algorithms": True,
            },
            "train_losses": train_losses,
            "zero_init_checks": zero_init_checks,
            "backbone_frozen_checks": {
                "loaded": True,
                "pre_save": True,
                "post_save": True,
                "post_replay": True,
            },
            "reference_truth_max_abs_diff": max_ref_truth_diff,
            "prediction_rows": len(pred_rows),
            "code_sha256": code_sha256,
            "fields_sha256": fields_sha256,
            "physical_fields_sha256": physical_fields_sha256,
            "post_sha256": post_sha256,
            "reference_sha256": reference_sha256,
            "adapters_sha256": adapters_sha256,
            "predictions_sha256": predictions_sha256,
            "elapsed_sec": round(elapsed_sec, 6),
            "estimated_120steps_sec": round(est_120, 3),
            "rss_mb": mmt._estimate_rss_mb(),
        }
        mmt._write_text_private(
            task_dir / "run.json",
            json.dumps(run_meta, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n",
        )
    except Exception as exc:
        try:
            mmt._write_failed_json(
                task_dir, smoke, task_id, year, ocean_seed, adapter_seed, stage, exc, start_time
            )
        except OSError:
            pass
        raise
    try:
        print(
            f"completed task={task_name} smoke={int(smoke)} rows={len(pred_rows)} elapsed_s={elapsed_sec:.3f}"
        )
    except OSError:
        pass
    return run_meta


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train seasonal-reference residual transfer adapters.")
    p.add_argument("--task-id", type=int, required=True, help="Task ID in [0, 161].")
    p.add_argument("--fields", type=Path, required=True, help="Path to fields file.")
    p.add_argument(
        "--physical-fields", type=Path, required=True, help="Path to physical fields file."
    )
    p.add_argument("--pooled", type=Path, required=True, help="Pooled ocean run root.")
    p.add_argument("--reference", type=Path, required=True, help="Seasonal L=7 reference run root.")
    p.add_argument("--out-root", type=Path, required=True, help="Output root directory.")
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (>= 1).")
    p.add_argument("--smoke", action="store_true", help="Run 2-step smoke mode.")
    p.add_argument("--micro-batch-size", type=int, default=0, help="0=full-batch; >0=grad accum.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        a = _build_parser().parse_args(argv)
        run_task(
            a.task_id,
            a.fields,
            a.physical_fields,
            a.pooled,
            a.reference,
            a.out_root,
            a.threads,
            bool(a.smoke),
            a.micro_batch_size,
        )
        return 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    except Exception as exc:
        sys.stderr.write(
            mmt._sanitize_text(f"{type(exc).__name__}: {exc}", single_line=True, max_len=500) + "\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
