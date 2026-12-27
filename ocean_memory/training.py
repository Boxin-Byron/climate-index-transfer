"""CPU training, transfer, and refit runner for Phase 1.2 ocean memory experiments."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ocean import train as ot

CONTROL_MODELS: Tuple[str, ...] = ("B", "C", "B0", "BU", "C2")
MEMORY_MODELS: Tuple[str, ...] = ("D0", "D1", "D2", "D3")
VALID_MODELS: Tuple[str, ...] = CONTROL_MODELS + MEMORY_MODELS
REUSED_PRETRAIN_MODELS: Tuple[str, ...] = ("B", "C")
SINGLE_CKPT_TRAIN_MODELS: Tuple[str, ...] = ("B0", "BU", "C2")

VALID_MODES: Tuple[str, ...] = ("full", "head")
FULL_ONLY_MODES: Tuple[str, ...] = ("full",)
FULL_AND_HEAD_MODES: Tuple[str, ...] = ("full", "head")
VALID_SEEDS: Tuple[int, ...] = ot.VALID_SEEDS

CONTROL_LABELS: Tuple[str, ...] = ("B0", "BU", "C2", "BR", "CR", "BH", "CH")
MEMORY_LABELS: Tuple[str, ...] = ("D0", "D1", "D2", "D3", "Dalt")
VALID_LABELS: Tuple[str, ...] = MEMORY_LABELS + CONTROL_LABELS

DEFAULT_MONTHS: int = ot.DEFAULT_MONTHS
DEFAULT_THREADS: int = ot.DEFAULT_THREADS
DEFAULT_BATCH_SIZE: int = ot.DEFAULT_BATCH_SIZE
DEFAULT_PRE_LR: float = ot.DEFAULT_PRE_LR
DEFAULT_FT_LR: float = ot.DEFAULT_FT_LR
DEFAULT_WEIGHT_DECAY: float = ot.DEFAULT_WEIGHT_DECAY
DEFAULT_GRAD_CLIP: float = ot.DEFAULT_GRAD_CLIP
DEFAULT_LOG_INTERVAL: int = ot.DEFAULT_LOG_INTERVAL
DEFAULT_FT_STEPS: Tuple[int, ...] = ot.DEFAULT_FT_STEPS

MEMORY_PRE_EPOCHS: int = 12
MEMORY_CHECKPOINTS: Tuple[int, ...] = (2, 4, 8, 12)
CONTROL_PRE_EPOCHS: int = 4
CONTROL_CHECKPOINTS: Tuple[int, ...] = (4,)

CMIP5_TRAIN_RANGE: Tuple[int, int] = ot.CMIP5_TRAIN_RANGE
SODA_DEV_TRAIN_RANGE: Tuple[int, int] = ot.SODA_DEV_TRAIN_RANGE
SODA_DEV_VAL_RANGE: Tuple[int, int] = ot.SODA_DEV_VAL_RANGE
SODA_REFIT_RANGE: Tuple[int, int] = ot.SODA_REFIT_RANGE

_FIXED_CONTROL_SPECS: Dict[str, Tuple[str, int, str, int]] = {
    "B0": ("B0", 4, "full", 72),
    "BU": ("BU", 4, "full", 72),
    "C2": ("C2", 4, "full", 72),
    "BR": ("B", 4, "full", 72),
    "CR": ("C", 4, "full", 72),
    "BH": ("B", 4, "head", 72),
    "CH": ("C", 4, "head", 72),
}
_REQUIRED_MEMORY_CODE_RELPATHS: Tuple[str, ...] = (
    "ocean_memory/__init__.py",
    "ocean_memory/training.py",
)
_RESUME_CKPT_RE = re.compile(r"^resume_ep(\d+)\.pt$")
_UNPADDED_POS_INT_RE = re.compile(r"^[1-9][0-9]*$")
_VALID_SEED_STRS = frozenset(str(s) for s in VALID_SEEDS)
_ALLOWED_COMMANDS: Tuple[str, ...] = ("develop", "refit")


def _is_path_within(child: Path, parent: Path) -> bool:
    child_norm = Path(os.path.normcase(str(child.resolve())))
    parent_norm = Path(os.path.normcase(str(parent.resolve())))
    try:
        child_norm.relative_to(parent_norm)
        return True
    except ValueError:
        return False


def _assert_distinct_from_previous(root_path: Path, out_dir: Path, previous_path: Path) -> None:
    if (
        _is_path_within(root_path, previous_path)
        or _is_path_within(out_dir, previous_path)
        or _is_path_within(previous_path, out_dir)
    ):
        raise ValueError(
            "Run output directory must not equal, lie inside, or contain the previous run directory"
        )


def _require_numpy() -> Any:
    return ot._require_numpy()


def _require_torch() -> Any:
    return ot._require_torch()


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_nonneg_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _validate_model_name(model_name: str) -> None:
    if model_name not in VALID_MODELS:
        raise ValueError(f"Unsupported model {model_name!r}; expected one of {VALID_MODELS}")


def _validate_seed(seed: int) -> None:
    if not _is_plain_int(seed) or seed not in VALID_SEEDS:
        raise ValueError(f"seed must be in {VALID_SEEDS[0]}..{VALID_SEEDS[-1]}, got {seed!r}")


def _validate_mode(mode: str) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported transfer mode {mode!r}; expected one of {VALID_MODES}")


def _validate_label(label: str) -> None:
    if not isinstance(label, str) or label not in VALID_LABELS:
        raise ValueError(f"Unsupported deployment label {label!r}; expected one of {VALID_LABELS}")


def model_family(model_name: str) -> str:
    """Return 'controls' or 'models' for a valid architecture name."""
    if model_name in CONTROL_MODELS:
        return "controls"
    if model_name in MEMORY_MODELS:
        return "models"
    raise ValueError(f"Unsupported model {model_name!r}; expected one of {VALID_MODELS}")


def model_family_relpath(model_name: str) -> str:
    """Return repository-relative POSIX path for a model's defining family module."""
    return f"ocean_memory/{model_family(model_name)}.py"


def expected_pre_epochs_for(model_name: str) -> int:
    """Return required CMIP5 pretraining epoch count for model_name."""
    _validate_model_name(model_name)
    if model_name in MEMORY_MODELS:
        return MEMORY_PRE_EPOCHS
    return CONTROL_PRE_EPOCHS


def expected_checkpoints_for(model_name: str) -> Tuple[int, ...]:
    """Return required CMIP5 checkpoint epochs for model_name."""
    _validate_model_name(model_name)
    if model_name in MEMORY_MODELS:
        return MEMORY_CHECKPOINTS
    return CONTROL_CHECKPOINTS


def expected_modes_for(model_name: str) -> Tuple[str, ...]:
    """Return ordered transfer modes evaluated during development for model_name."""
    _validate_model_name(model_name)
    if model_name in SINGLE_CKPT_TRAIN_MODELS:
        return FULL_ONLY_MODES
    return FULL_AND_HEAD_MODES


def default_config_for(model_name: str, months: int = DEFAULT_MONTHS) -> ot.TrainConfig:
    """Build the locked Phase 1.2 TrainConfig for model_name."""
    _validate_model_name(model_name)
    cfg = ot.TrainConfig(
        months=int(months),
        pre_epochs=expected_pre_epochs_for(model_name),
        pre_checkpoints=expected_checkpoints_for(model_name),
        ft_steps=DEFAULT_FT_STEPS,
        batch_size=DEFAULT_BATCH_SIZE,
        pre_lr=DEFAULT_PRE_LR,
        ft_lr=DEFAULT_FT_LR,
        weight_decay=DEFAULT_WEIGHT_DECAY,
        grad_clip=DEFAULT_GRAD_CLIP,
        cmip5_train_range=CMIP5_TRAIN_RANGE,
        soda_dev_train_range=SODA_DEV_TRAIN_RANGE,
        soda_dev_val_range=SODA_DEV_VAL_RANGE,
        soda_refit_range=SODA_REFIT_RANGE,
        log_interval=DEFAULT_LOG_INTERVAL,
    )
    cfg.validate()
    return cfg


def load_model_adapter(
    model_name: str,
    adapter: Optional[Any] = None,
) -> Tuple[Callable[..., Any], Callable[[Any, str], Any]]:
    """Lazily import (build, set_transfer) only from model_name's family module."""
    family = model_family(model_name)
    if adapter is not None:
        if not hasattr(adapter, "build") or not hasattr(adapter, "set_transfer"):
            raise TypeError(
                "Model adapter must provide build(name, months=3) and set_transfer(model, mode)"
            )
        return adapter.build, adapter.set_transfer
    module_name = f"ocean_memory.{family}"
    module = importlib.import_module(module_name)
    if not hasattr(module, "build") or not hasattr(module, "set_transfer"):
        raise AttributeError(
            f"Module {module_name} must implement build(name, months=3) and set_transfer(model, mode)"
        )
    return module.build, module.set_transfer


def _resolve_repo_root(repo_root: Optional[Path] = None) -> Path:
    if repo_root is None:
        return Path(__file__).resolve().parents[1]
    return Path(repo_root).resolve()


def _hash_required_relpaths(
    relpaths: Sequence[str],
    repo_root: Optional[Path] = None,
) -> Tuple[Dict[str, str], str]:
    root = _resolve_repo_root(repo_root)
    digests: Dict[str, str] = {}
    for rel_posix in relpaths:
        candidate = root.joinpath(*rel_posix.split("/"))
        if not candidate.is_file():
            raise FileNotFoundError(f"Required Python source file is missing: {rel_posix}")
        digests[rel_posix] = ot.sha256_file(candidate)
    combined = hashlib.sha256()
    for rel_posix in sorted(digests):
        combined.update(f"{rel_posix}:{digests[rel_posix]}\n".encode("utf-8"))
    return digests, combined.hexdigest()


def legacy_code_digests(repo_root: Optional[Path] = None) -> Tuple[Dict[str, str], str]:
    """Hash all four legacy ocean/*.py source files, refusing any missing file."""
    return _hash_required_relpaths(ot._CORE_CODE_RELPATHS, repo_root=repo_root)


def training_code_digests(
    model_name: str,
    repo_root: Optional[Path] = None,
) -> Tuple[Dict[str, str], str]:
    """Hash all Python source files used to fit model_name (omitting unused family)."""
    relpaths = (
        ot._CORE_CODE_RELPATHS
        + _REQUIRED_MEMORY_CODE_RELPATHS
        + (model_family_relpath(model_name),)
    )
    return _hash_required_relpaths(relpaths, repo_root=repo_root)


def _assert_tree_finite(obj: Any, label: str) -> None:
    th = _require_torch()
    if isinstance(obj, th.Tensor):
        if obj.is_complex():
            raise ValueError(f"Unsupported complex tensor in {label}")
        if obj.is_floating_point() and not bool(th.isfinite(obj).all().item()):
            raise ValueError(f"Non-finite values detected in {label}")
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            _assert_tree_finite(value, f"{label}[{key!r}]")
        return
    if isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            _assert_tree_finite(value, f"{label}[{idx}]")
        return
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float detected in {label}")


def _assert_model_finite(model: Any, label: str) -> None:
    th = _require_torch()
    for name, param in model.named_parameters():
        if param.is_complex():
            raise ValueError(f"Unsupported complex parameter {name!r} in {label}")
        if param.is_floating_point() and not bool(th.isfinite(param).all().item()):
            raise ValueError(f"Non-finite parameter {name!r} in {label}")
    for name, buf in model.named_buffers():
        if buf.is_complex():
            raise ValueError(f"Unsupported complex buffer {name!r} in {label}")
        if buf.is_floating_point() and not bool(th.isfinite(buf).all().item()):
            raise ValueError(f"Non-finite buffer {name!r} in {label}")


def _assert_state_dict_valid(state: Any, label: str) -> Dict[str, Any]:
    th = _require_torch()
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{label} must be a non-empty state_dict mapping")
    for key, val in state.items():
        if not isinstance(key, str) or not isinstance(val, th.Tensor):
            raise ValueError(f"{label} must map string keys to torch tensors")
        if val.is_complex():
            raise ValueError(f"Unsupported complex tensor {key!r} in {label}")
        if val.is_floating_point() and not bool(th.isfinite(val).all().item()):
            raise ValueError(f"Non-finite tensor {key!r} in {label}")
    return state


def _load_verified_state_dict(path: Path, label: str, model: Optional[Any] = None) -> Dict[str, Any]:
    th = _require_torch()
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing checkpoint file for {label}")
    state = th.load(Path(path), map_location="cpu", weights_only=True)
    clean = _assert_state_dict_valid(state, label)
    if model is not None:
        model.load_state_dict(clean, strict=True)
        _assert_model_finite(model, label)
    return clean


def _snapshot_training_flags(model: Any) -> Dict[str, bool]:
    return {name: bool(mod.training) for name, mod in model.named_modules()}


def _assert_all_modules_training(model: Any, context: str) -> Dict[str, bool]:
    flags = _snapshot_training_flags(model)
    eval_modules = sorted(name or "<root>" for name, is_train in flags.items() if not is_train)
    if eval_modules:
        raise ValueError(
            f"All modules must remain in training mode during {context}; "
            f"found eval modules: {eval_modules}"
        )
    return flags


def _snapshot_buffers(model: Any) -> Dict[str, Any]:
    buffers: Dict[str, Any] = {}
    for name, buf in model.named_buffers():
        buffers[name] = buf.detach().clone().to(device="cpu")
    return buffers


def _assert_buffers_unchanged(model: Any, buffers: Mapping[str, Any], context: str) -> None:
    th = _require_torch()
    current_buffers = dict(model.named_buffers())
    if set(current_buffers.keys()) != set(buffers.keys()):
        raise ValueError(f"Model buffer set changed during {context}")
    for name, expected in buffers.items():
        cur = current_buffers[name]
        if cur.shape != expected.shape or cur.dtype != expected.dtype:
            raise ValueError(f"Buffer {name!r} changed shape/dtype during {context}")
        if not th.equal(cur.detach().to(device="cpu"), expected):
            raise ValueError(f"Buffer {name!r} updated during {context}")


def _snapshot_frozen_and_buffers(model: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    frozen_params: Dict[str, Any] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            frozen_params[name] = param.detach().clone().to(device="cpu")
    return frozen_params, _snapshot_buffers(model)


def _assert_frozen_and_buffers_unchanged(
    model: Any,
    frozen_params: Mapping[str, Any],
    buffers: Mapping[str, Any],
    context: str,
) -> None:
    th = _require_torch()
    current_params = dict(model.named_parameters())
    for name, expected in frozen_params.items():
        if name not in current_params:
            raise ValueError(f"Frozen parameter {name!r} disappeared during {context}")
        cur = current_params[name]
        if cur.requires_grad:
            raise ValueError(f"Frozen parameter {name!r} became trainable during {context}")
        if cur.grad is not None:
            raise ValueError(f"Frozen parameter {name!r} unexpectedly received gradients during {context}")
        if cur.shape != expected.shape or cur.dtype != expected.dtype:
            raise ValueError(f"Frozen parameter {name!r} changed shape/dtype during {context}")
        if not th.equal(cur.detach().to(device="cpu"), expected):
            raise ValueError(f"Frozen parameter {name!r} changed value during {context}")

    _assert_buffers_unchanged(model, buffers, context)


def _assert_default_fully_trainable(model: Any, model_name: str) -> Tuple[int, int]:
    total, trainable = ot.count_parameters(model)
    if total <= 0:
        raise ValueError(f"Model {model_name!r} has no parameters")
    if trainable != total:
        raise ValueError(
            f"Model {model_name!r} must be fully trainable in default state, "
            f"got trainable={trainable} of total={total}"
        )
    return total, trainable


def _configure_transfer(
    model: Any,
    model_name: str,
    mode: str,
    set_transfer_fn: Callable[[Any, str], Any],
) -> Tuple[int, int, Dict[str, bool], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    _validate_mode(mode)
    total_before, _ = _assert_default_fully_trainable(model, model_name)
    model.train()
    training_before = _assert_all_modules_training(
        model, f"model {model_name!r} before set_transfer({mode!r})"
    )

    set_transfer_fn(model, mode)

    training_after = _snapshot_training_flags(model)
    if training_after != training_before:
        raise ValueError(
            f"set_transfer({model_name!r}, {mode!r}) altered module training/dropout state"
        )
    total_after, trainable_after = ot.count_parameters(model)
    if total_after != total_before:
        raise ValueError(
            f"set_transfer({model_name!r}, {mode!r}) changed total parameter count "
            f"from {total_before} to {total_after}"
        )
    if mode == "full":
        if trainable_after != total_after:
            raise ValueError(
                f"full transfer for {model_name!r} must train all parameters, "
                f"got trainable={trainable_after} of total={total_after}"
            )
        return total_after, trainable_after, training_before, None, None

    if not (0 < trainable_after < total_after):
        raise ValueError(
            f"head transfer for {model_name!r} must train a strict non-empty subset of parameters, "
            f"got trainable={trainable_after} of total={total_after}"
        )
    frozen_snapshot, buffer_snapshot = _snapshot_frozen_and_buffers(model)
    return total_after, trainable_after, training_before, frozen_snapshot, buffer_snapshot


def _checked_train_step(
    model: Any,
    optimizer: Any,
    x: Any,
    month: Any,
    wet: Any,
    y: Any,
    valid: Any,
    grad_clip: float,
    frozen_snapshot: Optional[Mapping[str, Any]] = None,
    buffer_snapshot: Optional[Mapping[str, Any]] = None,
    expected_training_flags: Optional[Mapping[str, bool]] = None,
    context: str = "train",
) -> float:
    th = _require_torch()
    if expected_training_flags is not None:
        cur_flags_before = _snapshot_training_flags(model)
        if cur_flags_before != dict(expected_training_flags):
            raise ValueError(f"Model training/dropout flags drifted before {context}")
    masked_x = ot.apply_wet_mask(x, wet)
    optimizer.zero_grad(set_to_none=True)
    pred = model(masked_x, month, wet)
    if expected_training_flags is not None:
        cur_flags_after = _snapshot_training_flags(model)
        if cur_flags_after != dict(expected_training_flags):
            raise ValueError(f"Model training/dropout flags changed during forward in {context}")
    if pred.ndim != 2 or pred.shape[0] != masked_x.shape[0] or pred.shape[1] != ot.N_LEADS:
        raise ValueError(
            f"Expected model output shape ({masked_x.shape[0]}, {ot.N_LEADS}), "
            f"got {tuple(pred.shape)}"
        )
    if pred.is_complex() or not pred.is_floating_point():
        raise ValueError(f"Expected real floating-point predictions during {context}, got {pred.dtype}")
    loss = ot.masked_mse_loss(pred, y, valid)
    loss_val = float(loss.detach().item())
    if not math.isfinite(loss_val):
        raise ValueError(f"Non-finite training loss during {context}: {loss_val}")

    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if param.grad.is_complex():
            raise ValueError(f"Unsupported complex gradient for parameter {name!r} during {context}")
        if not bool(th.isfinite(param.grad).all().item()):
            raise ValueError(f"Non-finite gradient for parameter {name!r} during {context}")

    total_norm = th.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    if not bool(th.isfinite(total_norm).item()):
        raise ValueError(
            f"Non-finite gradient norm during {context}: {float(total_norm.item())}"
        )

    optimizer.step()
    _assert_model_finite(model, context)
    if frozen_snapshot is not None and buffer_snapshot is not None:
        _assert_frozen_and_buffers_unchanged(model, frozen_snapshot, buffer_snapshot, context)
    if expected_training_flags is not None:
        cur_flags_end = _snapshot_training_flags(model)
        if cur_flags_end != dict(expected_training_flags):
            raise ValueError(f"Model training/dropout flags drifted after step in {context}")
    return loss_val


def _evaluate_fit_and_val(
    model: Any,
    dmod: Any,
    soda: Any,
    soda_train_issues: Any,
    soda_val_issues: Any,
    fit_truth: Any,
    val_truth: Any,
    batch_size: int,
    expected_training_flags: Mapping[str, bool],
) -> Tuple[Any, float, float]:
    th = _require_torch()
    was_training = bool(model.training)
    rng_state = th.get_rng_state()
    eval_buffers = _snapshot_buffers(model)
    try:
        model.eval()
        fit_cube = ot.evaluate_cube(model, dmod, soda, soda_train_issues, batch_size)
        val_cube = ot.evaluate_cube(model, dmod, soda, soda_val_issues, batch_size)
        _assert_buffers_unchanged(model, eval_buffers, "eval")
    finally:
        th.set_rng_state(rng_state)
        model.train(was_training)

    restored_flags = _snapshot_training_flags(model)
    if restored_flags != dict(expected_training_flags):
        raise ValueError("Model training/dropout flags changed after evaluation restore")

    fit_rmse = ot.equal_weight_cell_rmse(fit_cube, fit_truth)
    val_rmse = ot.equal_weight_cell_rmse(val_cube, val_truth)
    if not math.isfinite(fit_rmse) or not math.isfinite(val_rmse):
        raise ValueError("Computed non-finite fit/val RMSE")
    return val_cube, float(fit_rmse), float(val_rmse)


def _check_old_config_compatible(old_config: Any, cfg: ot.TrainConfig) -> None:
    if not isinstance(old_config, dict):
        raise ValueError("Previous done.json is missing config object")
    expected_scalars = {
        "months": int(cfg.months),
        "batch_size": int(cfg.batch_size),
        "pre_lr": float(cfg.pre_lr),
        "ft_lr": float(cfg.ft_lr),
        "weight_decay": float(cfg.weight_decay),
        "grad_clip": float(cfg.grad_clip),
    }
    for key, expected_val in expected_scalars.items():
        actual = old_config.get(key)
        if key in ("months", "batch_size"):
            if not _is_plain_int(actual) or actual != expected_val:
                raise ValueError(
                    f"Previous done.json config[{key!r}] mismatch: "
                    f"expected {expected_val!r}, got {actual!r}"
                )
        else:
            if (
                not isinstance(actual, (int, float))
                or isinstance(actual, bool)
                or not math.isfinite(float(actual))
                or float(actual) != float(expected_val)
            ):
                raise ValueError(
                    f"Previous done.json config[{key!r}] mismatch: "
                    f"expected {expected_val!r}, got {actual!r}"
                )

    for key, expected_bounds in (
        ("cmip5_train_range", cfg.cmip5_train_range),
        ("soda_dev_train_range", cfg.soda_dev_train_range),
        ("soda_dev_val_range", cfg.soda_dev_val_range),
    ):
        actual = old_config.get(key)
        if (
            not isinstance(actual, list)
            or len(actual) != 2
            or not all(_is_plain_int(v) for v in actual)
            or tuple(actual) != tuple(int(v) for v in expected_bounds)
        ):
            raise ValueError(
                f"Previous done.json config[{key!r}] mismatch: "
                f"expected {list(expected_bounds)!r}, got {actual!r}"
            )

    old_pre_epochs = old_config.get("pre_epochs")
    if not _is_plain_int(old_pre_epochs) or old_pre_epochs < 4:
        raise ValueError(
            f"Previous done.json config['pre_epochs'] must be an int >= 4, got {old_pre_epochs!r}"
        )
    old_ckpts = old_config.get("pre_checkpoints")
    if (
        not isinstance(old_ckpts, list)
        or not all(_is_plain_int(v) for v in old_ckpts)
        or 4 not in old_ckpts
    ):
        raise ValueError("Previous done.json config['pre_checkpoints'] must contain epoch 4")


def _verify_and_copy_previous_pre04(
    previous_root: Path,
    model_name: str,
    seed: int,
    out_dir: Path,
    cfg: ot.TrainConfig,
    legacy_code_sha: Mapping[str, str],
    legacy_code_digest: str,
    data_digest: Mapping[str, Any],
    data_sha256: Mapping[str, str],
    build_fn: Callable[..., Any],
) -> Tuple[str, str, int, int]:
    """Read-only verify OLD/dev/{model}/{seed}/{done.json,pre04.pt} and copy pre04.pt."""
    th = _require_torch()
    if not previous_root.is_dir():
        raise FileNotFoundError("Previous run directory does not exist or is not a directory")

    old_dir = previous_root / "dev" / model_name / str(int(seed))
    _assert_distinct_from_previous(out_dir.parents[2], out_dir, previous_root)

    # Never access old_dir/dev.npz or any historical forecast file.
    old_done_path = old_dir / "done.json"
    if not old_done_path.is_file():
        raise FileNotFoundError(
            f"Missing previous development manifest dev/{model_name}/{seed}/done.json"
        )
    raw_done = old_done_path.read_bytes()
    old_done_sha256 = hashlib.sha256(raw_done).hexdigest()
    old_done = json.loads(
        raw_done.decode("utf-8"),
        parse_constant=ot._reject_json_constant,
    )
    if not isinstance(old_done, dict):
        raise ValueError("Previous done.json must contain a JSON object")
    if old_done.get("stage") != "develop":
        raise ValueError(f"Previous done.json stage mismatch: {old_done.get('stage')!r}")
    if old_done.get("model") != model_name:
        raise ValueError(
            f"Previous done.json model mismatch: expected {model_name!r}, got {old_done.get('model')!r}"
        )
    if not _is_plain_int(old_done.get("seed")) or old_done.get("seed") != int(seed):
        raise ValueError(
            f"Previous done.json seed mismatch: expected {seed}, got {old_done.get('seed')!r}"
        )

    _check_old_config_compatible(old_done.get("config"), cfg)

    old_code_sha = old_done.get("code_sha256")
    if not isinstance(old_code_sha, dict) or set(old_code_sha.keys()) != set(legacy_code_sha.keys()):
        raise ValueError(
            "Previous done.json code_sha256 must match the four legacy ocean source files"
        )
    for rel_posix, expected_digest in legacy_code_sha.items():
        ot._verify_digest_equal(
            expected_digest,
            old_code_sha.get(rel_posix),
            f"previous.code_sha256[{rel_posix}]",
        )
    if "code_digest" in old_done:
        ot._verify_digest_equal(
            legacy_code_digest,
            old_done.get("code_digest"),
            "previous.code_digest",
        )

    old_data_digest = old_done.get("data_digest")
    if not isinstance(old_data_digest, dict):
        raise ValueError("Previous done.json is missing data_digest mapping")
    old_archives = old_data_digest.get("archives")
    if not isinstance(old_archives, dict) or set(old_archives.keys()) != {"CMIP5", "SODA"}:
        raise ValueError("Previous done.json data_digest.archives must contain exactly CMIP5 and SODA")
    for arch_name in ("CMIP5", "SODA"):
        old_arch = old_archives.get(arch_name)
        if not isinstance(old_arch, dict):
            raise ValueError(f"Previous done.json data_digest.archives[{arch_name}] must be a mapping")
        ot._verify_digest_equal(
            data_sha256[arch_name],
            old_arch.get("sha256"),
            f"previous.data_digest.archives[{arch_name}].sha256",
        )
    if old_data_digest != dict(data_digest):
        raise ValueError("Previous done.json data_digest does not match current CMIP5/SODA archives")
    old_counts = old_data_digest.get("issue_counts")
    if not isinstance(old_counts, dict) or not all(_is_plain_int(v) for v in old_counts.values()):
        raise ValueError("Previous done.json data_digest.issue_counts must map keys to integers")

    old_pre_map = old_done.get("pre_sha256")
    if not isinstance(old_pre_map, dict) or "4" not in old_pre_map:
        raise ValueError("Previous done.json pre_sha256 must contain unpadded key '4'")
    expected_pre04_sha = old_pre_map["4"]
    if not ot._is_sha256_hex(expected_pre04_sha):
        raise ValueError("Previous done.json pre_sha256['4'] is not a valid SHA-256 hex digest")

    old_pre_path = old_dir / "pre04.pt"
    if not old_pre_path.is_file():
        raise FileNotFoundError(
            f"Missing previous checkpoint dev/{model_name}/{seed}/pre04.pt"
        )
    raw_bytes = old_pre_path.read_bytes()
    actual_pre04_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_pre04_sha != expected_pre04_sha.lower():
        raise ValueError("Previous pre04.pt SHA-256 mismatch against previous done.json")

    th.manual_seed(int(seed))
    probe_model = build_fn(model_name, months=cfg.months)
    probe_model.to(th.device("cpu"))
    params_total, params_trainable = _assert_default_fully_trainable(probe_model, model_name)
    if "params_total" in old_done:
        old_params = old_done.get("params_total")
        if not _is_plain_int(old_params) or old_params != params_total:
            raise ValueError(
                f"Previous done.json params_total mismatch: expected {params_total}, got {old_params!r}"
            )

    state = th.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    clean_state = _assert_state_dict_valid(state, f"previous dev/{model_name}/{seed}/pre04.pt")
    probe_model.load_state_dict(clean_state, strict=True)
    _assert_model_finite(probe_model, f"previous dev/{model_name}/{seed}/pre04.pt")

    out_dir.mkdir(parents=True, exist_ok=True)
    dest_pre_path = out_dir / "pre04.pt"
    ot._atomic_write_bytes(dest_pre_path, raw_bytes)
    copied_sha = ot.sha256_file(dest_pre_path)
    if copied_sha != actual_pre04_sha:
        raise ValueError("Copied pre04.pt SHA-256 mismatch after atomic write")

    return copied_sha, old_done_sha256, params_total, params_trainable


def _cleanup_resume_artifacts(out_dir: Path, keep_epoch: Optional[int] = None) -> None:
    if keep_epoch is None:
        meta_path = out_dir / "resume_meta.json"
        if meta_path.exists():
            try:
                meta_path.unlink()
            except OSError:
                pass
    if not out_dir.is_dir():
        return
    for entry in out_dir.iterdir():
        match = _RESUME_CKPT_RE.match(entry.name)
        if match is None:
            continue
        ep_num = int(match.group(1))
        if keep_epoch is not None and ep_num == keep_epoch:
            continue
        if entry.is_file():
            try:
                entry.unlink()
            except OSError:
                pass


def _preflight_resume(
    out_dir: Path,
    model_name: str,
    seed: int,
    cfg: ot.TrainConfig,
    modes: Tuple[str, ...],
    code_sha256: Mapping[str, str],
    code_digest: str,
) -> Dict[str, Any]:
    done_path = out_dir / "done.json"
    if done_path.exists() or done_path.is_symlink():
        raise FileExistsError(
            f"Refusing to resume already completed develop directory ({out_dir.name})"
        )
    if out_dir.exists() and (out_dir.is_symlink() or not out_dir.is_dir()):
        raise FileExistsError(f"Output path exists and is not a directory: {out_dir.name}")
    meta_path = out_dir / "resume_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            "Cannot resume develop job: resume_meta.json is missing"
        )
    meta = ot._load_json_strict(meta_path)
    if not isinstance(meta, dict):
        raise ValueError("resume_meta.json must contain a JSON object")
    if meta.get("stage") != "develop":
        raise ValueError(f"Resume stage mismatch: {meta.get('stage')!r}")
    if meta.get("model") != model_name:
        raise ValueError(f"Resume model mismatch: expected {model_name!r}, got {meta.get('model')!r}")
    if not _is_plain_int(meta.get("seed")) or meta.get("seed") != int(seed):
        raise ValueError(f"Resume seed mismatch: expected {seed}, got {meta.get('seed')!r}")
    resumed_epoch = meta.get("epoch")
    if not _is_plain_int(resumed_epoch) or not (1 <= resumed_epoch <= cfg.pre_epochs):
        raise ValueError(f"Invalid resumed epoch in resume_meta.json: {resumed_epoch!r}")
    if meta.get("epochs") != [int(ep) for ep in cfg.pre_checkpoints]:
        raise ValueError("Resume checkpoint epoch list does not match current configuration")
    if meta.get("modes") != list(modes):
        raise ValueError("Resume mode list does not match current configuration")
    if meta.get("steps") != [int(st) for st in cfg.ft_steps]:
        raise ValueError("Resume step list does not match current configuration")
    if meta.get("config") != cfg.to_dict():
        raise ValueError("Resume training config does not match current config")
    if meta.get("code_sha256") != dict(code_sha256) or meta.get("code_digest") != code_digest:
        raise ValueError("Resume code digests do not match current source code")
    return meta


def _validate_and_load_resume(
    out_dir: Path,
    model_name: str,
    seed: int,
    cfg: ot.TrainConfig,
    modes: Tuple[str, ...],
    code_sha256: Mapping[str, str],
    code_digest: str,
    data_sha256: Mapping[str, str],
    data_digest: Mapping[str, Any],
    preflight_meta: Mapping[str, Any],
) -> Tuple[int, Dict[str, str], float, Dict[str, Any]]:
    th = _require_torch()
    resumed_epoch = int(preflight_meta["epoch"])
    if preflight_meta.get("data_sha256") != dict(data_sha256):
        raise ValueError("Resume data_sha256 does not match current dataset")
    if preflight_meta.get("data_digest") != dict(data_digest):
        raise ValueError("Resume data_digest does not match current dataset")

    expected_ckpt_name = f"resume_ep{resumed_epoch:02d}.pt"
    if preflight_meta.get("resume_ckpt") != expected_ckpt_name:
        raise ValueError(
            f"Resume checkpoint filename mismatch: expected {expected_ckpt_name!r}, "
            f"got {preflight_meta.get('resume_ckpt')!r}"
        )
    ckpt_path = out_dir / expected_ckpt_name
    expected_ckpt_sha = preflight_meta.get("resume_ckpt_sha256")
    if not ot._is_sha256_hex(expected_ckpt_sha):
        raise ValueError("Invalid resume_ckpt_sha256 in resume_meta.json")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing resume checkpoint {expected_ckpt_name}")
    actual_ckpt_sha = ot.sha256_file(ckpt_path)
    if actual_ckpt_sha != expected_ckpt_sha.lower():
        raise ValueError(f"{expected_ckpt_name} SHA-256 mismatch")

    pre_sha = preflight_meta.get("pre_sha256")
    if not isinstance(pre_sha, dict):
        raise ValueError("resume_meta.json pre_sha256 must be a mapping")
    required_eps = [ep for ep in cfg.pre_checkpoints if ep <= resumed_epoch]
    required_keys = {str(ep) for ep in required_eps}
    if set(pre_sha.keys()) != required_keys:
        raise ValueError(
            f"resume_meta.json pre_sha256 keys mismatch: expected {sorted(required_keys)}, "
            f"got {sorted(pre_sha.keys())}"
        )
    verified_pre: Dict[str, str] = {}
    for ep in required_eps:
        key = str(ep)
        expected = pre_sha[key]
        if not ot._is_sha256_hex(expected):
            raise ValueError(f"Invalid SHA-256 for pre{ep:02d}.pt in resume_meta.json")
        pre_path = out_dir / f"pre{ep:02d}.pt"
        if not pre_path.is_file():
            raise FileNotFoundError(f"Missing pre-training checkpoint pre{ep:02d}.pt for resume")
        actual = ot.sha256_file(pre_path)
        if actual != expected.lower():
            raise ValueError(f"pre{ep:02d}.pt SHA-256 mismatch during resume")
        verified_pre[key] = actual

    prior_cmip5_sec = preflight_meta.get("cmip5_sec")
    if not _is_finite_nonneg_number(prior_cmip5_sec):
        raise ValueError(f"Invalid cmip5_sec in resume_meta.json: {prior_cmip5_sec!r}")

    ckpt_obj = th.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt_obj, dict) or set(ckpt_obj.keys()) != {"model", "optimizer"}:
        raise ValueError(f"{expected_ckpt_name} must contain exactly 'model' and 'optimizer'")
    _assert_state_dict_valid(ckpt_obj["model"], f"{expected_ckpt_name}.model")
    if not isinstance(ckpt_obj["optimizer"], dict):
        raise ValueError(f"{expected_ckpt_name}.optimizer must be a dict")
    _assert_tree_finite(ckpt_obj["optimizer"], f"{expected_ckpt_name}.optimizer")

    return resumed_epoch, verified_pre, float(prior_cmip5_sec), ckpt_obj


def _validate_schedule_entry(
    entry: Any,
    entry_label: str,
    cfg_for_model: Callable[[str], ot.TrainConfig],
) -> Tuple[str, int, str, int]:
    if not isinstance(entry, dict):
        raise ValueError(f"selection.json runs[{entry_label!r}] must be an object")
    model_name = entry.get("model")
    epoch = entry.get("epoch")
    mode = entry.get("mode")
    step = entry.get("step")

    _validate_model_name(model_name)
    if not _is_plain_int(epoch):
        raise ValueError(f"selection.json runs[{entry_label!r}].epoch must be int, got {epoch!r}")
    _validate_mode(mode)
    if not _is_plain_int(step):
        raise ValueError(f"selection.json runs[{entry_label!r}].step must be int, got {step!r}")

    model_cfg = cfg_for_model(model_name)
    if epoch not in model_cfg.pre_checkpoints:
        raise ValueError(
            f"selection.json runs[{entry_label!r}].epoch={epoch} not in {model_cfg.pre_checkpoints}"
        )
    if mode not in expected_modes_for(model_name):
        raise ValueError(
            f"selection.json runs[{entry_label!r}].mode={mode!r} not allowed for model {model_name!r}"
        )
    if step not in model_cfg.ft_steps:
        raise ValueError(
            f"selection.json runs[{entry_label!r}].step={step} not in {model_cfg.ft_steps}"
        )
    return str(model_name), int(epoch), str(mode), int(step)


def _validate_selection_run_entry(
    label: str,
    entry: Any,
    primary: str,
    primary_schedule: Tuple[str, int, str, int],
    cfg_for_model: Callable[[str], ot.TrainConfig],
) -> Tuple[str, int, str, int]:
    model_name, epoch, mode, step = _validate_schedule_entry(entry, label, cfg_for_model)
    p_model, p_epoch, p_mode, p_step = primary_schedule
    if p_model != primary:
        raise ValueError(
            f"selection.json runs[{primary!r}].model must equal primary {primary!r}, got {p_model!r}"
        )

    if label in _FIXED_CONTROL_SPECS:
        expected_tuple = _FIXED_CONTROL_SPECS[label]
        if (model_name, epoch, mode, step) != expected_tuple:
            raise ValueError(
                f"selection.json runs[{label!r}] must equal {expected_tuple}, "
                f"got {(model_name, epoch, mode, step)}"
            )
    elif label in MEMORY_MODELS:
        if model_name != label:
            raise ValueError(
                f"selection.json runs[{label!r}].model must equal {label!r}, got {model_name!r}"
            )
        if (epoch, mode, step) != (p_epoch, p_mode, p_step):
            raise ValueError(
                f"selection.json runs[{label!r}] must match primary {primary!r} schedule"
            )
    elif label == "Dalt":
        if model_name != primary:
            raise ValueError(
                f"selection.json runs['Dalt'].model must equal primary {primary!r}, "
                f"got {model_name!r}"
            )
        expected_alt_mode = "head" if p_mode == "full" else "full"
        if epoch != p_epoch or step != p_step or mode != expected_alt_mode:
            raise ValueError(
                "selection.json runs['Dalt'] must match primary epoch/step with opposite transfer mode"
            )

    return model_name, epoch, mode, step


def _verify_phase12_pre_map(
    pre_val: Any,
    selected_pre_sha256: str,
    verified_pre_map: Mapping[str, str],
    label_ctx: str,
) -> None:
    if isinstance(pre_val, str):
        ot._verify_digest_equal(selected_pre_sha256, pre_val, label_ctx)
        return
    if not isinstance(pre_val, dict) or not pre_val:
        raise ValueError(f"Invalid pre_sha256 mapping in {label_ctx}")
    for ep_key, ep_digest in pre_val.items():
        if not isinstance(ep_key, str) or not _UNPADDED_POS_INT_RE.match(ep_key):
            raise ValueError(
                f"pre_sha256 keys in {label_ctx} must be unpadded positive ints, got {ep_key!r}"
            )
        if ep_key not in verified_pre_map:
            raise ValueError(
                f"Unexpected epoch key {ep_key!r} in {label_ctx}"
            )
        ot._verify_digest_equal(verified_pre_map[ep_key], ep_digest, f"{label_ctx}[{ep_key}]")


def _verify_phase12_seed_mapping(
    mapping: Mapping[str, Any],
    dev_npz_sha256: str,
    dev_done_sha256: str,
    selected_pre_sha256: str,
    verified_pre_map: Mapping[str, str],
    label_ctx: str,
) -> None:
    if mapping and any(isinstance(k, str) and _UNPADDED_POS_INT_RE.match(k) for k in mapping.keys()):
        _verify_phase12_pre_map(mapping, selected_pre_sha256, verified_pre_map, label_ctx)
        return
    for key, val in mapping.items():
        key_str = str(key)
        if key_str == "dev_sha256":
            ot._verify_digest_equal(dev_npz_sha256, val, f"{label_ctx}[dev_sha256]")
        elif key_str in ("dev_done_sha256", "done_sha256"):
            ot._verify_digest_equal(dev_done_sha256, val, f"{label_ctx}[{key_str}]")
        elif key_str == "pre_sha256":
            _verify_phase12_pre_map(
                val, selected_pre_sha256, verified_pre_map, f"{label_ctx}[pre_sha256]"
            )
        elif key_str.isdigit() and not _UNPADDED_POS_INT_RE.match(key_str):
            raise ValueError(
                f"Padded or invalid epoch key {key_str!r} in {label_ctx}"
            )


def _verify_phase12_digest_container(
    container: Any,
    model_name: str,
    seed: int,
    dev_npz_sha256: str,
    dev_done_sha256: str,
    selected_pre_sha256: str,
    verified_pre_map: Mapping[str, str],
    bare_seed_target: str,
    label_ctx: str,
) -> None:
    if not isinstance(container, dict):
        return
    seed_str = str(int(seed))
    bare_expected = {
        "dev_npz": dev_npz_sha256,
        "dev_done": dev_done_sha256,
        "selected_pre": selected_pre_sha256,
    }[bare_seed_target]

    if "dev" in container and isinstance(container["dev"], dict):
        _verify_phase12_digest_container(
            container["dev"],
            model_name,
            seed,
            dev_npz_sha256,
            dev_done_sha256,
            selected_pre_sha256,
            verified_pre_map,
            bare_seed_target,
            f"{label_ctx}.dev",
        )

    if model_name in container:
        model_sub = container[model_name]
        if not isinstance(model_sub, dict):
            raise ValueError(f"Invalid digest mapping at {label_ctx}[{model_name!r}]")
        if seed_str in model_sub:
            seed_val = model_sub[seed_str]
            ctx = f"{label_ctx}[{model_name!r}][{seed_str}]"
            if isinstance(seed_val, str):
                ot._verify_digest_equal(bare_expected, seed_val, ctx)
            elif isinstance(seed_val, dict):
                _verify_phase12_seed_mapping(
                    seed_val,
                    dev_npz_sha256,
                    dev_done_sha256,
                    selected_pre_sha256,
                    verified_pre_map,
                    ctx,
                )
            else:
                raise ValueError(f"Unsupported digest entry at {ctx}")


def _verify_selection_dev_sha_entry(
    val: Any,
    model_name: str,
    seed_str: str,
    dev_npz_sha256: str,
    dev_done_sha256: str,
    selected_pre_sha256: str,
    verified_pre_map: Mapping[str, str],
    label_ctx: str,
) -> None:
    if isinstance(val, str):
        ot._verify_digest_equal(dev_npz_sha256, val, label_ctx)
        return
    if not isinstance(val, dict) or not val:
        raise ValueError(f"Invalid dev_sha256 entry at {label_ctx}")
    allowed_meta = {"dev_sha256", "dev_done_sha256", "done_sha256", "pre_sha256"}
    if seed_str in val:
        item = val[seed_str]
        ctx = f"{label_ctx}[{seed_str}]"
        if isinstance(item, str):
            ot._verify_digest_equal(dev_npz_sha256, item, ctx)
        elif isinstance(item, dict) and item and set(item.keys()).issubset(allowed_meta):
            _verify_phase12_seed_mapping(
                item,
                dev_npz_sha256,
                dev_done_sha256,
                selected_pre_sha256,
                verified_pre_map,
                ctx,
            )
        else:
            raise ValueError(f"Invalid dev_sha256 entry at {ctx}")
        return
    if model_name in val:
        _verify_selection_dev_sha_entry(
            val[model_name],
            model_name,
            seed_str,
            dev_npz_sha256,
            dev_done_sha256,
            selected_pre_sha256,
            verified_pre_map,
            f"{label_ctx}[{model_name!r}]",
        )
        return
    if all(str(k) in _VALID_SEED_STRS for k in val.keys()):
        return
    if set(val.keys()).issubset(allowed_meta):
        _verify_phase12_seed_mapping(
            val,
            dev_npz_sha256,
            dev_done_sha256,
            selected_pre_sha256,
            verified_pre_map,
            label_ctx,
        )
        return
    raise ValueError(f"Invalid dev_sha256 structure at {label_ctx}")


def _validate_refit_prerequisites(
    root: Path,
    label: str,
    seed: int,
    config: Optional[ot.TrainConfig],
    soda_info: Mapping[str, Any],
) -> Dict[str, Any]:
    selection_path = root / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError("RUN/selection.json is missing")
    selection_sha256 = ot.sha256_file(selection_path)
    selection = ot._load_json_strict(selection_path)
    if not isinstance(selection, dict):
        raise ValueError("selection.json must contain a JSON object")

    primary = selection.get("primary")
    if primary not in MEMORY_MODELS:
        raise ValueError(f"selection.json primary must be in {MEMORY_MODELS}, got {primary!r}")

    seeds = selection.get("seeds")
    if (
        not isinstance(seeds, list)
        or not all(_is_plain_int(s) for s in seeds)
        or tuple(seeds) != VALID_SEEDS
    ):
        raise ValueError(
            f"selection.json seeds must equal {list(VALID_SEEDS)}, got {seeds!r}"
        )

    dev_summary_sha256 = selection.get("dev_summary_sha256")
    dev_summary_path = root / "dev_summary.csv"
    ot._verify_file_digest(dev_summary_path, dev_summary_sha256, "RUN/dev_summary.csv")

    runs = selection.get("runs")
    if not isinstance(runs, dict) or not runs:
        raise ValueError("selection.json runs must be a non-empty mapping")
    if primary not in runs:
        raise ValueError(f"selection.json runs is missing primary label {primary!r}")
    if label not in runs:
        raise ValueError(f"selection.json runs is missing label {label!r}")

    def _cfg_for(name: str) -> ot.TrainConfig:
        return default_config_for(name) if config is None else config

    primary_schedule = _validate_schedule_entry(runs[primary], str(primary), _cfg_for)
    if primary_schedule[0] != primary:
        raise ValueError(
            f"selection.json runs[{primary!r}].model must equal primary {primary!r}, "
            f"got {primary_schedule[0]!r}"
        )

    model_name, epoch, mode, step = _validate_selection_run_entry(
        label=label,
        entry=runs[label],
        primary=str(primary),
        primary_schedule=primary_schedule,
        cfg_for_model=_cfg_for,
    )
    active_cfg = _cfg_for(model_name)

    dev_dir = root / "dev" / model_name / str(int(seed))
    dev_done_path = dev_dir / "done.json"
    dev_npz_path = dev_dir / "dev.npz"
    if not dev_done_path.is_file():
        raise FileNotFoundError(f"Missing development manifest dev/{model_name}/{seed}/done.json")
    if not dev_npz_path.is_file():
        raise FileNotFoundError(f"Missing development predictions dev/{model_name}/{seed}/dev.npz")

    dev_done_sha256 = ot.sha256_file(dev_done_path)
    dev_done = ot._load_json_strict(dev_done_path)
    if not isinstance(dev_done, dict):
        raise ValueError("Development done.json must contain a JSON object")
    if dev_done.get("stage") != "develop":
        raise ValueError(f"Unexpected development stage in done.json: {dev_done.get('stage')!r}")
    if dev_done.get("model") != model_name:
        raise ValueError(
            f"Development done.json model mismatch: expected {model_name!r}, "
            f"got {dev_done.get('model')!r}"
        )
    if not _is_plain_int(dev_done.get("seed")) or dev_done.get("seed") != int(seed):
        raise ValueError(
            f"Development done.json seed mismatch: expected {seed}, got {dev_done.get('seed')!r}"
        )
    dev_epochs = dev_done.get("epochs")
    expected_epochs = [int(ep) for ep in active_cfg.pre_checkpoints]
    if (
        not isinstance(dev_epochs, list)
        or not dev_epochs
        or not all(_is_plain_int(ep) for ep in dev_epochs)
        or dev_epochs != expected_epochs
        or epoch not in dev_epochs
    ):
        raise ValueError(
            f"Development done.json epochs mismatch: expected {expected_epochs}, got {dev_epochs!r}"
        )
    dev_modes = dev_done.get("modes")
    expected_modes = list(expected_modes_for(model_name))
    if not isinstance(dev_modes, list) or dev_modes != expected_modes or mode not in dev_modes:
        raise ValueError(
            f"Development done.json modes mismatch: expected {expected_modes}, got {dev_modes!r}"
        )
    dev_steps = dev_done.get("steps")
    expected_steps = [int(st) for st in active_cfg.ft_steps]
    if (
        not isinstance(dev_steps, list)
        or not dev_steps
        or not all(_is_plain_int(st) for st in dev_steps)
        or dev_steps != expected_steps
        or step not in dev_steps
    ):
        raise ValueError(
            f"Development done.json steps mismatch: expected {expected_steps}, got {dev_steps!r}"
        )

    dev_data_sha = dev_done.get("data_sha256")
    if not isinstance(dev_data_sha, dict) or "SODA" not in dev_data_sha:
        raise ValueError("Development done.json data_sha256 must contain SODA digest")
    ot._verify_digest_equal(
        str(soda_info["sha256"]),
        dev_data_sha.get("SODA"),
        "dev/done.json[data_sha256][SODA]",
    )
    if "data_digest" in dev_done:
        dev_archives = (
            dev_done["data_digest"].get("archives")
            if isinstance(dev_done["data_digest"], dict)
            else None
        )
        if not isinstance(dev_archives, dict) or dev_archives.get("SODA") != dict(soda_info):
            raise ValueError("Development done.json data_digest.archives.SODA mismatch")

    if isinstance(dev_done.get("config"), dict) and "months" in dev_done["config"]:
        if dev_done["config"]["months"] != active_cfg.months:
            raise ValueError(
                f"Development months mismatch: expected {active_cfg.months}, "
                f"got {dev_done['config']['months']!r}"
            )

    dev_npz_sha256 = ot.sha256_file(dev_npz_path)
    ot._verify_digest_equal(dev_npz_sha256, dev_done.get("dev_sha256"), "dev/done.json[dev_sha256]")

    pre_sha_raw = dev_done.get("pre_sha256")
    if not isinstance(pre_sha_raw, dict) or not pre_sha_raw:
        raise ValueError("Development done.json is missing valid pre_sha256 mapping")
    verified_pre_map: Dict[str, str] = {}
    for ep_key, expected_digest in pre_sha_raw.items():
        if not isinstance(ep_key, str) or not _UNPADDED_POS_INT_RE.match(ep_key):
            raise ValueError(
                f"Development done.json pre_sha256 keys must be unpadded positive ints, got {ep_key!r}"
            )
        ep_int = int(ep_key)
        ckpt_path = dev_dir / f"pre{ep_int:02d}.pt"
        ot._verify_file_digest(
            ckpt_path,
            expected_digest,
            f"dev/{model_name}/{seed}/pre{ep_int:02d}.pt",
        )
        verified_pre_map[ep_key] = str(expected_digest).lower()

    required_pre_keys = {str(ep) for ep in dev_epochs}
    if set(verified_pre_map.keys()) != required_pre_keys:
        raise ValueError(
            f"Development done.json pre_sha256 keys mismatch: "
            f"expected {sorted(required_pre_keys)}, got {sorted(verified_pre_map.keys())}"
        )
    if str(epoch) not in verified_pre_map:
        raise ValueError(f"Selected epoch {epoch} is absent from development pre_sha256")
    selected_pre_path = dev_dir / f"pre{epoch:02d}.pt"
    selected_pre_sha256 = verified_pre_map[str(epoch)]

    for container_key, bare_target in (
        ("digests", "dev_npz"),
        ("dev_digests", "dev_npz"),
        ("dev_sha256", "dev_npz"),
        ("files", "dev_npz"),
        ("sha256", "dev_npz"),
        ("artifacts", "dev_npz"),
        ("dev_done_sha256", "dev_done"),
        ("done_digests", "dev_done"),
        ("pre_sha256", "selected_pre"),
        ("pre_digests", "selected_pre"),
    ):
        if container_key not in selection:
            continue
        ot._inspect_digest_container(
            selection[container_key],
            root,
            dev_dir,
            model_name,
            seed,
            dev_npz_sha256,
            dev_done_sha256,
            selected_pre_sha256,
            verified_pre_map,
            bare_seed_target=bare_target,
        )
        _verify_phase12_digest_container(
            selection[container_key],
            model_name,
            seed,
            dev_npz_sha256,
            dev_done_sha256,
            selected_pre_sha256,
            verified_pre_map,
            bare_target,
            f"selection.{container_key}",
        )

    run_entry = runs[label]
    seed_str = str(int(seed))
    dev_prefix = f"dev/{model_name}/{seed_str}/"
    for sub_key in (
        "digests",
        "dev_digests",
        "dev_sha256",
        "dev_done_sha256",
        "done_sha256",
        "files",
        "seed_digests",
        "seeds",
        "pre_sha256",
    ):
        if sub_key not in run_entry:
            continue
        sub_val = run_entry[sub_key]
        ctx = f"selection.runs[{label}].{sub_key}"
        if sub_key == "dev_sha256":
            _verify_selection_dev_sha_entry(
                sub_val,
                model_name,
                seed_str,
                dev_npz_sha256,
                dev_done_sha256,
                selected_pre_sha256,
                verified_pre_map,
                ctx,
            )
            continue
        if sub_key in ("dev_done_sha256", "done_sha256"):
            if isinstance(sub_val, str):
                ot._verify_digest_equal(dev_done_sha256, sub_val, ctx)
            elif isinstance(sub_val, dict) and seed_str in sub_val:
                ot._verify_digest_equal(dev_done_sha256, sub_val[seed_str], f"{ctx}[{seed_str}]")
            elif not isinstance(sub_val, dict):
                raise ValueError(f"Invalid {sub_key} entry at {ctx}")
            continue
        if sub_key == "pre_sha256":
            if isinstance(sub_val, str):
                ot._verify_digest_equal(selected_pre_sha256, sub_val, ctx)
            elif isinstance(sub_val, dict):
                if not sub_val:
                    raise ValueError(f"Empty pre_sha256 mapping at {ctx}")
                if seed_str in sub_val:
                    item = sub_val[seed_str]
                    item_ctx = f"{ctx}[{seed_str}]"
                    if isinstance(item, str):
                        ot._verify_digest_equal(selected_pre_sha256, item, item_ctx)
                    elif isinstance(item, dict):
                        _verify_phase12_seed_mapping(
                            item,
                            dev_npz_sha256,
                            dev_done_sha256,
                            selected_pre_sha256,
                            verified_pre_map,
                            item_ctx,
                        )
                        ot._verify_seed_digest_mapping(
                            item,
                            root,
                            dev_dir,
                            dev_prefix,
                            dev_npz_sha256,
                            dev_done_sha256,
                            selected_pre_sha256,
                            verified_pre_map,
                        )
                    else:
                        raise ValueError(f"Invalid pre_sha256 entry at {item_ctx}")
                elif not all(str(k) in _VALID_SEED_STRS for k in sub_val.keys()):
                    _verify_phase12_pre_map(
                        sub_val, selected_pre_sha256, verified_pre_map, ctx
                    )
            else:
                raise ValueError(f"Invalid pre_sha256 entry at {ctx}")
            continue
        if isinstance(sub_val, dict) and seed_str in sub_val:
            item = sub_val[seed_str]
            item_ctx = f"{ctx}[{seed_str}]"
            if isinstance(item, str):
                ot._verify_digest_equal(dev_npz_sha256, item, item_ctx)
            elif isinstance(item, dict):
                _verify_phase12_seed_mapping(
                    item,
                    dev_npz_sha256,
                    dev_done_sha256,
                    selected_pre_sha256,
                    verified_pre_map,
                    item_ctx,
                )
                ot._verify_seed_digest_mapping(
                    item,
                    root,
                    dev_dir,
                    dev_prefix,
                    dev_npz_sha256,
                    dev_done_sha256,
                    selected_pre_sha256,
                    verified_pre_map,
                )
            else:
                raise ValueError(f"Invalid digest entry at {item_ctx}")
        else:
            ot._inspect_digest_container(
                sub_val,
                root,
                dev_dir,
                model_name,
                seed,
                dev_npz_sha256,
                dev_done_sha256,
                selected_pre_sha256,
                verified_pre_map,
            )
            _verify_phase12_digest_container(
                sub_val,
                model_name,
                seed,
                dev_npz_sha256,
                dev_done_sha256,
                selected_pre_sha256,
                verified_pre_map,
                "dev_npz",
                ctx,
            )

    return {
        "model": model_name,
        "epoch": int(epoch),
        "mode": mode,
        "step": int(step),
        "config": active_cfg,
        "selection_sha256": selection_sha256,
        "dev_summary_sha256": str(dev_summary_sha256).lower(),
        "dev_done_sha256": dev_done_sha256,
        "dev_npz_sha256": dev_npz_sha256,
        "selected_pre_path": selected_pre_path,
        "selected_pre_sha256": selected_pre_sha256,
    }


def run_develop(
    model_name: str,
    seed: int,
    data: Path,
    root: Path,
    threads: int = DEFAULT_THREADS,
    previous: Optional[Path] = None,
    resume: bool = False,
    config: Optional[ot.TrainConfig] = None,
    data_module: Optional[Any] = None,
    adapter: Optional[Any] = None,
    stop_after_epoch: Optional[int] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run CMIP5 pretraining (or verified B/C reuse) and SODA transfer development."""
    numpy = _require_numpy()
    th = _require_torch()
    _validate_model_name(model_name)
    _validate_seed(seed)
    ot.configure_cpu(threads)

    is_reused = model_name in REUSED_PRETRAIN_MODELS
    if is_reused:
        if previous is None:
            raise ValueError(f"--previous OLD is required for reused model {model_name!r}")
        if resume:
            raise ValueError(f"--resume is not supported for reused model {model_name!r}")
    else:
        if previous is not None:
            raise ValueError(f"--previous is only allowed for reused models B and C, got {model_name!r}")

    cfg = default_config_for(model_name) if config is None else config
    cfg.validate()
    if is_reused and (cfg.pre_epochs != 4 or cfg.pre_checkpoints != (4,)):
        raise ValueError(
            f"Reused model {model_name!r} requires pre_epochs=4 and pre_checkpoints=(4,)"
        )
    if stop_after_epoch is not None:
        if is_reused:
            raise ValueError("stop_after_epoch is not valid when reusing pre04.pt")
        if not _is_plain_int(stop_after_epoch) or not (1 <= stop_after_epoch <= cfg.pre_epochs):
            raise ValueError(
                f"stop_after_epoch must be in 1..{cfg.pre_epochs}, got {stop_after_epoch!r}"
            )

    modes = expected_modes_for(model_name)
    data_path = Path(data)
    root_path = Path(root)
    previous_path = Path(previous) if previous is not None else None
    out_dir = root_path / "dev" / model_name / str(int(seed))

    if previous_path is not None:
        _assert_distinct_from_previous(root_path, out_dir, previous_path)

    if resume:
        if (out_dir / "done.json").exists() or (out_dir / "done.json").is_symlink():
            raise FileExistsError(
                f"Refusing to resume already completed develop directory ({out_dir.name})"
            )
        if out_dir.exists() and (out_dir.is_symlink() or not out_dir.is_dir()):
            raise FileExistsError(f"Output path exists and is not a directory: {out_dir.name}")
    else:
        ot._ensure_empty_or_missing_dir(out_dir)

    wall_t0 = time.perf_counter()
    prior_cmip5_sec = 0.0
    try:
        code_sha256, code_digest = training_code_digests(model_name, repo_root=repo_root)
        preflight_meta: Optional[Dict[str, Any]] = None
        if resume:
            preflight_meta = _preflight_resume(
                out_dir=out_dir,
                model_name=model_name,
                seed=seed,
                cfg=cfg,
                modes=modes,
                code_sha256=code_sha256,
                code_digest=code_digest,
            )

        dmod = ot._load_data_module(data_module)
        build_fn, set_transfer_fn = load_model_adapter(model_name, adapter=adapter)

        cmip5 = dmod.load_archive(data_path, "CMIP5")
        soda = dmod.load_archive(data_path, "SODA")

        cmip5_issues = dmod.make_issues(
            cmip5, cfg.cmip5_train_range[0], cfg.cmip5_train_range[1], months=cfg.months
        )
        soda_train_issues = dmod.make_issues(
            soda, cfg.soda_dev_train_range[0], cfg.soda_dev_train_range[1], months=cfg.months
        )
        soda_val_issues = dmod.make_issues(
            soda, cfg.soda_dev_val_range[0], cfg.soda_dev_val_range[1], months=cfg.months
        )

        n_cmip5 = int(len(cmip5_issues.origin))
        n_soda_train = int(len(soda_train_issues.origin))
        n_soda_val = int(len(soda_val_issues.origin))
        if n_cmip5 <= 0 or n_soda_train <= 0 or n_soda_val <= 0:
            raise ValueError(
                f"Empty issue split encountered: cmip5={n_cmip5}, "
                f"soda_train={n_soda_train}, soda_val={n_soda_val}"
            )

        cmip5_info = ot.archive_digest(cmip5)
        soda_info = ot.archive_digest(soda)
        data_sha256: Dict[str, str] = {
            "CMIP5": str(cmip5_info["sha256"]),
            "SODA": str(soda_info["sha256"]),
        }
        data_digest = ot.build_data_digest(
            (cmip5, soda),
            issue_counts={
                "cmip5_train": n_cmip5,
                "soda_dev_train": n_soda_train,
                "soda_dev_val": n_soda_val,
            },
        )

        expected_fit_years = cfg.soda_dev_train_range[1] - cfg.soda_dev_train_range[0]
        expected_val_years = cfg.soda_dev_val_range[1] - cfg.soda_dev_val_range[0]
        fit_truth = numpy.ascontiguousarray(
            dmod.cube(soda_train_issues, soda_train_issues.y), dtype=numpy.float32
        )
        val_truth = numpy.ascontiguousarray(
            dmod.cube(soda_val_issues, soda_val_issues.y), dtype=numpy.float32
        )
        if fit_truth.shape != (expected_fit_years, ot.N_SEASONS, ot.N_LEADS):
            raise ValueError(
                f"Expected SODA fit truth shape ({expected_fit_years}, {ot.N_SEASONS}, {ot.N_LEADS}), "
                f"got {fit_truth.shape}"
            )
        if val_truth.shape != (expected_val_years, ot.N_SEASONS, ot.N_LEADS):
            raise ValueError(
                f"Expected SODA val truth shape ({expected_val_years}, {ot.N_SEASONS}, {ot.N_LEADS}), "
                f"got {val_truth.shape}"
            )
        if not bool(numpy.isfinite(fit_truth).all()):
            raise ValueError("SODA fit truth cube contains non-finite values")
        if not bool(numpy.isfinite(val_truth).all()):
            raise ValueError("SODA validation truth cube contains non-finite values")

        cpu = th.device("cpu")
        pre_sha256: Dict[str, str] = {}
        previous_done_sha256: Optional[str] = None
        cmip5_sec = 0.0

        if is_reused:
            assert previous_path is not None
            legacy_code_sha, legacy_code_digest = legacy_code_digests(repo_root=repo_root)
            copied_sha, previous_done_sha256, params_total, params_trainable = (
                _verify_and_copy_previous_pre04(
                    previous_root=previous_path,
                    model_name=model_name,
                    seed=seed,
                    out_dir=out_dir,
                    cfg=cfg,
                    legacy_code_sha=legacy_code_sha,
                    legacy_code_digest=legacy_code_digest,
                    data_digest=data_digest,
                    data_sha256=data_sha256,
                    build_fn=build_fn,
                )
            )
            pre_sha256["4"] = copied_sha
            ot._log_progress(
                f"stage=develop phase=reuse model={model_name} seed={seed} "
                f"pre_epoch=4 params={params_total} wall_s={time.perf_counter() - wall_t0:.2f}"
            )
        else:
            th.manual_seed(int(seed))
            model = build_fn(model_name, months=cfg.months)
            model.to(cpu)
            params_total, params_trainable = _assert_default_fully_trainable(model, model_name)
            _assert_model_finite(model, f"init {model_name}")
            optimizer = th.optim.AdamW(
                model.parameters(),
                lr=float(cfg.pre_lr),
                weight_decay=float(cfg.weight_decay),
            )

            if resume:
                assert preflight_meta is not None
                resumed_epoch, pre_sha256, prior_cmip5_sec, resume_ckpt = (
                    _validate_and_load_resume(
                        out_dir=out_dir,
                        model_name=model_name,
                        seed=seed,
                        cfg=cfg,
                        modes=modes,
                        code_sha256=code_sha256,
                        code_digest=code_digest,
                        data_sha256=data_sha256,
                        data_digest=data_digest,
                        preflight_meta=preflight_meta,
                    )
                )
                model.load_state_dict(resume_ckpt["model"], strict=True)
                _assert_model_finite(model, f"resume {model_name} epoch={resumed_epoch}")
                optimizer.load_state_dict(resume_ckpt["optimizer"])
                start_epoch = resumed_epoch + 1
            else:
                start_epoch = 1

            out_dir.mkdir(parents=True, exist_ok=True)
            cmip5_t0 = time.perf_counter()
            batches_per_epoch = (n_cmip5 + cfg.batch_size - 1) // cfg.batch_size
            remaining_epochs = max(0, cfg.pre_epochs - start_epoch + 1)
            session_total_updates = remaining_epochs * batches_per_epoch
            total_updates = (start_epoch - 1) * batches_per_epoch
            session_updates = 0
            total_examples = (start_epoch - 1) * n_cmip5
            session_examples = 0

            model.train()
            cmip5_train_flags = _assert_all_modules_training(
                model, f"cmip5 {model_name} seed={seed} init"
            )
            for epoch in range(start_epoch, cfg.pre_epochs + 1):
                shuffle_rng = numpy.random.default_rng(
                    ot.derive_seed(seed, "cmip5_shuffle", epoch)
                )
                th.manual_seed(ot.derive_torch_seed(seed, "cmip5_torch", epoch))

                epoch_loss_sum = 0.0
                epoch_batches = 0
                for batch_idx, idx in enumerate(
                    ot.iter_epoch_batches(n_cmip5, cfg.batch_size, shuffle_rng), start=1
                ):
                    x, month, wet, y, valid = ot._batch_to_cpu_tensors(
                        dmod, cmip5, cmip5_issues, idx
                    )
                    loss_val = _checked_train_step(
                        model,
                        optimizer,
                        x,
                        month,
                        wet,
                        y,
                        valid,
                        cfg.grad_clip,
                        expected_training_flags=cmip5_train_flags,
                        context=f"cmip5 {model_name} seed={seed} epoch={epoch} batch={batch_idx}",
                    )
                    epoch_loss_sum += loss_val
                    epoch_batches += 1
                    total_updates += 1
                    session_updates += 1
                    batch_examples = int(len(idx))
                    total_examples += batch_examples
                    session_examples += batch_examples

                    if batch_idx % cfg.log_interval == 0 or batch_idx == batches_per_epoch:
                        cmip5_session_elapsed = max(time.perf_counter() - cmip5_t0, 1e-9)
                        wall_s = time.perf_counter() - wall_t0
                        mean_loss = epoch_loss_sum / float(epoch_batches)
                        ex_per_s = float(session_examples) / cmip5_session_elapsed
                        eta_s = ot._format_eta(
                            cmip5_session_elapsed, session_updates, session_total_updates
                        )
                        ot._log_progress(
                            f"stage=develop phase=cmip5 model={model_name} seed={seed} "
                            f"epoch={epoch}/{cfg.pre_epochs} batch={batch_idx}/{batches_per_epoch} "
                            f"updates={total_updates} examples={total_examples} "
                            f"loss={mean_loss:.6f} examples_s={ex_per_s:.2f} "
                            f"wall_s={wall_s:.2f} eta_s={eta_s:.2f}"
                        )

                _assert_model_finite(model, f"cmip5_epoch_end {model_name} epoch={epoch}")
                opt_state = ot._cpu_optimizer_state_dict(optimizer)
                _assert_tree_finite(opt_state, f"cmip5_optimizer epoch={epoch}")

                ckpt_saved_tag = ""
                if epoch in cfg.pre_checkpoints:
                    pre_path = out_dir / f"pre{epoch:02d}.pt"
                    ot._atomic_save_torch(pre_path, ot._cpu_state_dict(model))
                    pre_sha256[str(epoch)] = ot.sha256_file(pre_path)
                    ckpt_saved_tag = f" ckpt=pre{epoch:02d}.pt"

                cmip5_sec_now = prior_cmip5_sec + (time.perf_counter() - cmip5_t0)
                resume_ckpt_name = f"resume_ep{epoch:02d}.pt"
                resume_ckpt_path = out_dir / resume_ckpt_name
                ot._atomic_save_torch(
                    resume_ckpt_path,
                    {
                        "model": ot._cpu_state_dict(model),
                        "optimizer": opt_state,
                    },
                )
                resume_meta: Dict[str, Any] = {
                    "stage": "develop",
                    "model": model_name,
                    "seed": int(seed),
                    "epoch": int(epoch),
                    "epochs": [int(ep) for ep in cfg.pre_checkpoints],
                    "modes": list(modes),
                    "steps": [int(st) for st in cfg.ft_steps],
                    "config": cfg.to_dict(),
                    "code_sha256": dict(code_sha256),
                    "code_digest": code_digest,
                    "data_sha256": dict(data_sha256),
                    "data_digest": data_digest,
                    "pre_sha256": dict(pre_sha256),
                    "resume_ckpt": resume_ckpt_name,
                    "resume_ckpt_sha256": ot.sha256_file(resume_ckpt_path),
                    "cmip5_sec": float(cmip5_sec_now),
                }
                ot._atomic_write_json(out_dir / "resume_meta.json", resume_meta)
                _cleanup_resume_artifacts(out_dir, keep_epoch=epoch)

                if ckpt_saved_tag:
                    ot._log_progress(
                        f"stage=develop phase=cmip5_ckpt model={model_name} seed={seed} "
                        f"epoch={epoch}/{cfg.pre_epochs}{ckpt_saved_tag} "
                        f"wall_s={time.perf_counter() - wall_t0:.2f}"
                    )

                if stop_after_epoch is not None and epoch == stop_after_epoch:
                    raise ot.ResumeStop(f"Stopped after CMIP5 epoch {epoch}")

            cmip5_sec = prior_cmip5_sec + (time.perf_counter() - cmip5_t0)

        # Free CMIP5 issues/references no longer needed? Keep small local scope clean.
        soda_t0 = time.perf_counter()
        n_ckpts = len(cfg.pre_checkpoints)
        n_modes = len(modes)
        n_steps = len(cfg.ft_steps)
        pred = numpy.empty(
            (n_ckpts, n_modes, n_steps, expected_val_years, ot.N_SEASONS, ot.N_LEADS),
            dtype=numpy.float32,
        )
        fit_rmse = numpy.empty((n_ckpts, n_modes, n_steps), dtype=numpy.float64)
        val_rmse = numpy.empty((n_ckpts, n_modes, n_steps), dtype=numpy.float64)
        step_to_idx = {int(st): idx for idx, st in enumerate(cfg.ft_steps)}
        max_ft_step = int(cfg.ft_steps[-1])
        mode_trainable: Dict[str, int] = {}

        for ckpt_idx, ckpt_epoch in enumerate(cfg.pre_checkpoints):
            pre_path = out_dir / f"pre{ckpt_epoch:02d}.pt"
            for mode_idx, mode in enumerate(modes):
                th.manual_seed(int(seed))
                ft_model = build_fn(model_name, months=cfg.months)
                ft_model.to(cpu)
                _load_verified_state_dict(
                    pre_path,
                    f"dev/{model_name}/{seed}/pre{ckpt_epoch:02d}.pt",
                    model=ft_model,
                )
                ft_total, ft_trainable, train_flags, frozen_snap, buffer_snap = _configure_transfer(
                    ft_model, model_name, mode, set_transfer_fn
                )
                if ft_total != params_total:
                    raise ValueError(
                        f"Parameter count mismatch for {model_name!r} mode={mode!r}: "
                        f"expected {params_total}, got {ft_total}"
                    )
                mode_trainable[mode] = int(ft_trainable)
                trainable_params = [p for p in ft_model.parameters() if p.requires_grad]
                ft_optimizer = th.optim.AdamW(
                    trainable_params,
                    lr=float(cfg.ft_lr),
                    weight_decay=float(cfg.weight_decay),
                )

                if 0 in step_to_idx:
                    val_cube0, fit_rmse0, val_rmse0 = _evaluate_fit_and_val(
                        ft_model,
                        dmod,
                        soda,
                        soda_train_issues,
                        soda_val_issues,
                        fit_truth,
                        val_truth,
                        cfg.batch_size,
                        train_flags,
                    )
                    s0 = step_to_idx[0]
                    pred[ckpt_idx, mode_idx, s0] = val_cube0
                    fit_rmse[ckpt_idx, mode_idx, s0] = fit_rmse0
                    val_rmse[ckpt_idx, mode_idx, s0] = val_rmse0
                    ot._log_progress(
                        f"stage=develop phase=soda model={model_name} seed={seed} "
                        f"pre_epoch={ckpt_epoch} mode={mode} soda_epoch=0 "
                        f"updates=0/{max_ft_step} examples=0 loss=0.000000 "
                        f"fit_rmse={fit_rmse0:.6f} val_rmse={val_rmse0:.6f} "
                        f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s=0.00"
                    )

                if max_ft_step > 0:
                    th.manual_seed(ot.derive_torch_seed(seed, "soda_torch"))
                    cum_steps = 0
                    soda_epoch = 0
                    ft_examples = 0
                    ft_loss_sum = 0.0
                    ft_loss_count = 0
                    ckpt_t0 = time.perf_counter()
                    soda_batches_per_epoch = (n_soda_train + cfg.batch_size - 1) // cfg.batch_size

                    while cum_steps < max_ft_step:
                        soda_epoch += 1
                        soda_rng = numpy.random.default_rng(
                            ot.derive_seed(seed, "soda_shuffle", soda_epoch)
                        )
                        for batch_pos, idx in enumerate(
                            ot.iter_epoch_batches(n_soda_train, cfg.batch_size, soda_rng),
                            start=1,
                        ):
                            x, month, wet, y, valid = ot._batch_to_cpu_tensors(
                                dmod, soda, soda_train_issues, idx
                            )
                            loss_val = _checked_train_step(
                                ft_model,
                                ft_optimizer,
                                x,
                                month,
                                wet,
                                y,
                                valid,
                                cfg.grad_clip,
                                frozen_snapshot=frozen_snap,
                                buffer_snapshot=buffer_snap,
                                expected_training_flags=train_flags,
                                context=(
                                    f"soda {model_name} seed={seed} pre={ckpt_epoch} "
                                    f"mode={mode} step={cum_steps + 1}"
                                ),
                            )
                            cum_steps += 1
                            ft_examples += int(len(idx))
                            ft_loss_sum += loss_val
                            ft_loss_count += 1

                            is_ckpt_step = cum_steps in step_to_idx
                            is_epoch_end = batch_pos == soda_batches_per_epoch
                            if is_ckpt_step:
                                val_cube, cur_fit_rmse, cur_val_rmse = _evaluate_fit_and_val(
                                    ft_model,
                                    dmod,
                                    soda,
                                    soda_train_issues,
                                    soda_val_issues,
                                    fit_truth,
                                    val_truth,
                                    cfg.batch_size,
                                    train_flags,
                                )
                                s_idx = step_to_idx[cum_steps]
                                pred[ckpt_idx, mode_idx, s_idx] = val_cube
                                fit_rmse[ckpt_idx, mode_idx, s_idx] = cur_fit_rmse
                                val_rmse[ckpt_idx, mode_idx, s_idx] = cur_val_rmse
                                ckpt_elapsed = max(time.perf_counter() - ckpt_t0, 1e-9)
                                eta_s = ot._format_eta(ckpt_elapsed, cum_steps, max_ft_step)
                                ot._log_progress(
                                    f"stage=develop phase=soda model={model_name} seed={seed} "
                                    f"pre_epoch={ckpt_epoch} mode={mode} soda_epoch={soda_epoch} "
                                    f"updates={cum_steps}/{max_ft_step} examples={ft_examples} "
                                    f"loss={ft_loss_sum / ft_loss_count:.6f} "
                                    f"fit_rmse={cur_fit_rmse:.6f} val_rmse={cur_val_rmse:.6f} "
                                    f"examples_s={ft_examples / ckpt_elapsed:.2f} "
                                    f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s={eta_s:.2f}"
                                )
                            elif cum_steps % cfg.log_interval == 0 or is_epoch_end:
                                ckpt_elapsed = max(time.perf_counter() - ckpt_t0, 1e-9)
                                eta_s = ot._format_eta(ckpt_elapsed, cum_steps, max_ft_step)
                                ot._log_progress(
                                    f"stage=develop phase=soda model={model_name} seed={seed} "
                                    f"pre_epoch={ckpt_epoch} mode={mode} soda_epoch={soda_epoch} "
                                    f"updates={cum_steps}/{max_ft_step} examples={ft_examples} "
                                    f"loss={ft_loss_sum / ft_loss_count:.6f} "
                                    f"examples_s={ft_examples / ckpt_elapsed:.2f} "
                                    f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s={eta_s:.2f}"
                                )

                            if cum_steps >= max_ft_step:
                                break

        soda_sec = time.perf_counter() - soda_t0

        dev_npz_path = out_dir / "dev.npz"
        ot._atomic_save_npz(
            dev_npz_path,
            {
                "pred": pred,
                "truth": val_truth,
                "fit_rmse": fit_rmse,
                "val_rmse": val_rmse,
            },
        )
        dev_sha256 = ot.sha256_file(dev_npz_path)

        elapsed_sec = prior_cmip5_sec + (time.perf_counter() - wall_t0)
        done_payload: Dict[str, Any] = {
            "stage": "develop",
            "model": model_name,
            "seed": int(seed),
            "epochs": [int(ep) for ep in cfg.pre_checkpoints],
            "modes": list(modes),
            "steps": [int(st) for st in cfg.ft_steps],
            "pre_sha256": {str(ep): pre_sha256[str(ep)] for ep in cfg.pre_checkpoints},
            "dev_sha256": dev_sha256,
            "code_sha256": dict(code_sha256),
            "code_digest": code_digest,
            "data_sha256": dict(data_sha256),
            "data_digest": data_digest,
            "params": int(params_total),
            "trainable": int(params_trainable),
            "mode_trainable": mode_trainable,
            "elapsed_sec": float(elapsed_sec),
            "cmip5_sec": float(cmip5_sec),
            "soda_sec": float(soda_sec),
            "threads": int(threads),
            "resumed": bool(resume),
            "reused_previous": bool(is_reused),
            "config": cfg.to_dict(),
            "pred_shape": [int(d) for d in pred.shape],
            "truth_shape": [int(d) for d in val_truth.shape],
        }
        if previous_done_sha256 is not None:
            done_payload["previous_done_sha256"] = previous_done_sha256

        ot._atomic_write_json(out_dir / "done.json", done_payload)
        _cleanup_resume_artifacts(out_dir, keep_epoch=None)
        return done_payload
    except Exception as exc:
        ot._record_failure(
            out_dir=out_dir,
            stage="develop",
            model=model_name,
            seed=seed,
            exc=exc,
            elapsed_sec=time.perf_counter() - wall_t0,
            resumed=resume,
            sensitive_paths=(data_path, root_path, previous_path, repo_root),
        )
        raise


def run_refit(
    label: str,
    seed: int,
    data: Path,
    root: Path,
    threads: int = DEFAULT_THREADS,
    config: Optional[ot.TrainConfig] = None,
    data_module: Optional[Any] = None,
    adapter: Optional[Any] = None,
    repo_root: Optional[Path] = None,
    previous: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load locked selection schedule and refit on full SODA [2, 100) from pretraining ckpt."""
    numpy = _require_numpy()
    th = _require_torch()
    _validate_label(label)
    _validate_seed(seed)
    ot.configure_cpu(threads)
    if config is not None:
        config.validate()

    data_path = Path(data)
    root_path = Path(root)
    # Production refits must verify the entire selection, including the other
    # architectures. Tiny test doubles have deliberately incomplete archives.
    synthetic = config is not None and data_module is not None and adapter is not None
    if previous is None and not synthetic:
        raise ValueError("Refit requires --previous to verify the locked development archive")
    lock_digest = None
    if previous is not None:
        from ocean_memory.select import verify_selection

        _assert_distinct_from_previous(root_path, root_path / "refit" / label / str(seed),
                                       Path(previous))
        lock_digest = ot.sha256_file(root_path / "selection.json")
        verified = verify_selection(root_path, Path(previous), _resolve_repo_root(repo_root))
        if set(verified["runs"]) != set(VALID_LABELS):
            raise ValueError("Incomplete locked deployment set")
    out_dir = root_path / "refit" / label / str(int(seed))
    ot._ensure_empty_or_missing_dir(out_dir)

    wall_t0 = time.perf_counter()
    try:
        dmod = ot._load_data_module(data_module)
        soda = dmod.load_archive(data_path, "SODA")
        soda_info = ot.archive_digest(soda)

        prereq = _validate_refit_prerequisites(
            root=root_path,
            label=label,
            seed=seed,
            config=config,
            soda_info=soda_info,
        )
        if lock_digest is not None and prereq["selection_sha256"] != lock_digest:
            raise ValueError("Selection changed during the refit preflight")
        model_name = str(prereq["model"])
        selected_epoch = int(prereq["epoch"])
        selected_mode = str(prereq["mode"])
        target_step = int(prereq["step"])
        cfg: ot.TrainConfig = prereq["config"]
        selected_pre_path = Path(prereq["selected_pre_path"])

        code_sha256, code_digest = training_code_digests(model_name, repo_root=repo_root)
        build_fn, set_transfer_fn = load_model_adapter(model_name, adapter=adapter)

        soda_issues = dmod.make_issues(
            soda, cfg.soda_refit_range[0], cfg.soda_refit_range[1], months=cfg.months
        )
        n_soda = int(len(soda_issues.origin))
        if n_soda <= 0:
            raise ValueError(f"Empty SODA refit issues: {n_soda}")

        data_sha256 = {"SODA": str(soda_info["sha256"])}
        data_digest = ot.build_data_digest((soda,), issue_counts={"soda_refit": n_soda})

        cpu = th.device("cpu")
        th.manual_seed(int(seed))
        model = build_fn(model_name, months=cfg.months)
        model.to(cpu)
        _load_verified_state_dict(
            selected_pre_path,
            f"dev/{model_name}/{seed}/pre{selected_epoch:02d}.pt",
            model=model,
        )
        params_total, params_trainable, train_flags, frozen_snap, buffer_snap = _configure_transfer(
            model, model_name, selected_mode, set_transfer_fn
        )
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = th.optim.AdamW(
            trainable_params,
            lr=float(cfg.ft_lr),
            weight_decay=float(cfg.weight_decay),
        )

        out_dir.mkdir(parents=True, exist_ok=True)

        if target_step == 0:
            ot._log_progress(
                f"stage=refit label={label} model={model_name} seed={seed} "
                f"pre_epoch={selected_epoch} mode={selected_mode} soda_epoch=0 "
                f"updates=0/0 examples=0 loss=0.000000 "
                f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s=0.00"
            )
        else:
            th.manual_seed(ot.derive_torch_seed(seed, "soda_torch"))
            cum_steps = 0
            soda_epoch = 0
            total_examples = 0
            loss_sum = 0.0
            loss_count = 0
            refit_t0 = time.perf_counter()
            soda_batches_per_epoch = (n_soda + cfg.batch_size - 1) // cfg.batch_size

            while cum_steps < target_step:
                soda_epoch += 1
                soda_rng = numpy.random.default_rng(
                    ot.derive_seed(seed, "soda_shuffle", soda_epoch)
                )
                for batch_pos, idx in enumerate(
                    ot.iter_epoch_batches(n_soda, cfg.batch_size, soda_rng),
                    start=1,
                ):
                    x, month, wet, y, valid = ot._batch_to_cpu_tensors(
                        dmod, soda, soda_issues, idx
                    )
                    loss_val = _checked_train_step(
                        model,
                        optimizer,
                        x,
                        month,
                        wet,
                        y,
                        valid,
                        cfg.grad_clip,
                        frozen_snapshot=frozen_snap,
                        buffer_snapshot=buffer_snap,
                        expected_training_flags=train_flags,
                        context=(
                            f"refit {label}({model_name}) seed={seed} "
                            f"pre={selected_epoch} mode={selected_mode} step={cum_steps + 1}"
                        ),
                    )
                    cum_steps += 1
                    total_examples += int(len(idx))
                    loss_sum += loss_val
                    loss_count += 1

                    is_epoch_end = batch_pos == soda_batches_per_epoch
                    if (
                        cum_steps % cfg.log_interval == 0
                        or cum_steps == target_step
                        or is_epoch_end
                    ):
                        elapsed_fit = max(time.perf_counter() - refit_t0, 1e-9)
                        eta_s = ot._format_eta(elapsed_fit, cum_steps, target_step)
                        ot._log_progress(
                            f"stage=refit label={label} model={model_name} seed={seed} "
                            f"pre_epoch={selected_epoch} mode={selected_mode} "
                            f"soda_epoch={soda_epoch} updates={cum_steps}/{target_step} "
                            f"examples={total_examples} loss={loss_sum / loss_count:.6f} "
                            f"examples_s={total_examples / elapsed_fit:.2f} "
                            f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s={eta_s:.2f}"
                        )

                    if cum_steps >= target_step:
                        break

        _assert_model_finite(model, f"refit_end {label} seed={seed}")
        model_path = out_dir / "model.pt"
        ot._atomic_save_torch(model_path, ot._cpu_state_dict(model))
        model_sha256 = ot.sha256_file(model_path)

        elapsed_sec = time.perf_counter() - wall_t0
        done_payload: Dict[str, Any] = {
            "stage": "refit",
            "label": label,
            "model": model_name,
            "seed": int(seed),
            "epoch": selected_epoch,
            "mode": selected_mode,
            "step": target_step,
            "selection_sha256": str(prereq["selection_sha256"]),
            "dev_summary_sha256": str(prereq["dev_summary_sha256"]),
            "dev_done_sha256": str(prereq["dev_done_sha256"]),
            "dev_npz_sha256": str(prereq["dev_npz_sha256"]),
            "pre_sha256": str(prereq["selected_pre_sha256"]),
            "model_sha256": model_sha256,
            "code_sha256": dict(code_sha256),
            "code_digest": code_digest,
            "data_sha256": data_sha256,
            "data_digest": data_digest,
            "params": int(params_total),
            "trainable": int(params_trainable),
            "elapsed_sec": float(elapsed_sec),
            "threads": int(threads),
            "config": cfg.to_dict(),
        }
        ot._atomic_write_json(out_dir / "done.json", done_payload)
        return done_payload
    except Exception as exc:
        ot._record_failure(
            out_dir=out_dir,
            stage="refit",
            model=label,
            seed=seed,
            exc=exc,
            elapsed_sec=time.perf_counter() - wall_t0,
            resumed=False,
            sensitive_paths=(data_path, root_path, repo_root),
        )
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean_memory.training",
        description="Phase 1.2 ocean memory Niño3.4 CPU training and refit entrypoint.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    dev_parser = subparsers.add_parser(
        "develop",
        help="Run CMIP5 pretraining (or verified B/C reuse) and SODA development.",
    )
    dev_parser.add_argument("--root", type=Path, required=True)
    dev_parser.add_argument("--data", type=Path, required=True)
    dev_parser.add_argument("--model", required=True, choices=VALID_MODELS)
    dev_parser.add_argument("--seed", type=int, required=True)
    dev_parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    dev_parser.add_argument("--previous", type=Path, default=None)
    dev_parser.add_argument("--resume", action="store_true")

    refit_parser = subparsers.add_parser(
        "refit",
        help="Refit one locked deployment label on full SODA [2, 100).",
    )
    refit_parser.add_argument("--root", type=Path, required=True)
    refit_parser.add_argument("--previous", type=Path, required=True)
    refit_parser.add_argument("--data", type=Path, required=True)
    refit_parser.add_argument("--label", required=True, choices=VALID_LABELS)
    refit_parser.add_argument("--seed", type=int, required=True)
    refit_parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)

    return parser


def validate_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.command not in _ALLOWED_COMMANDS:
        raise ValueError(f"Unsupported command: {args.command!r}")
    if not _is_plain_int(args.threads) or args.threads < 1:
        raise ValueError(f"--threads must be >= 1, got {args.threads!r}")
    _validate_seed(args.seed)

    if args.command == "develop":
        _validate_model_name(args.model)
        if args.model in REUSED_PRETRAIN_MODELS:
            if args.previous is None:
                raise ValueError(f"--previous is required for reused model {args.model!r}")
            if args.resume:
                raise ValueError(f"--resume is not supported for reused model {args.model!r}")
        else:
            if args.previous is not None:
                raise ValueError(
                    f"--previous is only allowed for reused models B and C, got {args.model!r}"
                )
    elif args.command == "refit":
        _validate_label(args.label)

    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    return validate_args(args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "develop":
        run_develop(
            model_name=args.model,
            seed=args.seed,
            data=args.data,
            root=args.root,
            threads=args.threads,
            previous=args.previous,
            resume=args.resume,
        )
    elif args.command == "refit":
        run_refit(
            label=args.label,
            seed=args.seed,
            data=args.data,
            root=args.root,
            threads=args.threads,
            previous=args.previous,
        )
    else:  # pragma: no cover
        raise ValueError(f"Unsupported command: {args.command!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
