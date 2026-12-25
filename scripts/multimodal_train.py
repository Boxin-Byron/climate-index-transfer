"""CPU multimodal fusion adapter trainer for frozen pooled ocean backbones."""

from __future__ import annotations

import argparse
import calendar
import csv
import getpass
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LEAD_MONTHS = 7
START_YEAR = 1984
END_YEAR = 2017
NUM_YEARS = 34
NUM_ROWS = 408

TEST_YEARS = tuple(range(2000, 2018))
OCEAN_SEEDS = (42, 43, 44)
ADAPTER_SEEDS = (101, 102, 103)
NUM_TASKS = 162

FULL_STEPS = (20, 60, 120)
PRIMARY_STEP = 60
SMOKE_STEPS = (2,)
SMOKE_PRIMARY_STEP = 2

TOKEN_BATCH_SIZE = 32
ZERO_INIT_PRED_TOL = 1e-5
LR = 0.005
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0

VARIANTS = (
    "ocean", "joint", "no_slp", "no_olr", "no_soi", "slp_only", "olr_only",
    "soi_only", "shift", "joint5", "shared5", "separate5", "swapped5", "uniform",
)
EXPECTED_CODE_BASENAMES = (
    "multimodal_train.py", "multimodal_fields.py", "pooled_ocean.py",
    "multimodal.py", "factorial.py",
)
PRED_COLUMNS = (
    "year", "month", "ocean_seed", "adapter_seed", "variant", "step", "truth", "pred",
)
PROTECTED_CODE_DIRS = ("scripts", "models", "tests", ".git")
POOLED_POST_FILENAME = "post.pt"
AUX_SHAPES = {
    "slp": (NUM_ROWS, 3, 9, 39),
    "olr": (NUM_ROWS, 3, 17, 77),
    "olr5": (NUM_ROWS, 3, 9, 39),
    "soi": (NUM_ROWS, 3, 1),
}

PHYSICAL_VARIANTS = (
    "wind_month",
    "wind_daily",
    "wind_shuffled",
    "wind_shift",
    "salt_surface",
    "salt_depth",
    "salt_shift",
    "both",
    "both_mean",
    "both_surface",
    "both_shift",
)
PHYSICAL_VARIANT_SET = frozenset(PHYSICAL_VARIANTS)
PHYSICAL_CODE_BASENAMES = ("physical.py", "physical_fields.py")
WIND_SHUFFLE_SEED_BASE = 20261225
PHYSICAL_WIND_SHAPE = (NUM_ROWS, 3, 31, 8)
PHYSICAL_DAYS_SHAPE = (NUM_ROWS, 3)
PHYSICAL_SALT_SHAPE = (NUM_ROWS, 3, 2, 11, 31)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_QUOTED_WIN_BSLASH_D_RE = re.compile(r'"[A-Za-z]:\\[^"]+"')
_QUOTED_WIN_BSLASH_S_RE = re.compile(r"'[A-Za-z]:\\[^']+'")
_QUOTED_WIN_SLASH_D_RE = re.compile(r'"[A-Za-z]:/[^"]+"')
_QUOTED_WIN_SLASH_S_RE = re.compile(r"'[A-Za-z]:/[^']+'")
_QUOTED_UNC_D_RE = re.compile(r'"\\\\[^"]+"')
_QUOTED_UNC_S_RE = re.compile(r"'\\\\[^']+'")
_UNC_PATH_RE = re.compile(r"\\\\[^\s'\"<>|]+(?:\\[^\s'\"<>|]+)+")
_WIN_BSLASH_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"<>|]+")
_WIN_SLASH_PATH_RE = re.compile(r"[A-Za-z]:/[^\s'\"<>|]+")
_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9._-])/(?:[^\s'\"<>|]+)")


def _import_numpy() -> Any:
    import numpy as np

    return np


def _import_torch() -> Any:
    import torch

    return torch


def _load_sibling_modules(
    fields_mod: Optional[Any],
    pooled_mod: Optional[Any],
    multimodal_mod: Optional[Any],
) -> Tuple[Any, Any, Any]:
    if fields_mod is None:
        fields_mod = importlib.import_module("scripts.multimodal_fields")
    if pooled_mod is None:
        pooled_mod = importlib.import_module("scripts.pooled_ocean")
    if multimodal_mod is None:
        multimodal_mod = importlib.import_module("models.multimodal")
    return fields_mod, pooled_mod, multimodal_mod


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def decode_task_id(task_id: int) -> Tuple[int, int, int]:
    """Decode task_id in [0, 161] to (year, ocean_seed, adapter_seed)."""
    if not _is_exact_int(task_id) or task_id < 0 or task_id >= NUM_TASKS:
        raise ValueError(f"task_id must be an int in [0, {NUM_TASKS - 1}], got {task_id!r}")
    year_idx, rem = divmod(task_id, 9)
    ocean_idx, adapter_idx = divmod(rem, 3)
    return (2000 + year_idx, 42 + ocean_idx, 101 + adapter_idx)


def encode_task_id(year: int, ocean_seed: int, adapter_seed: int) -> int:
    """Encode (year, ocean_seed, adapter_seed) to task_id in [0, 161]."""
    if not _is_exact_int(year) or year not in TEST_YEARS:
        raise ValueError(f"year must be in {TEST_YEARS[0]}..{TEST_YEARS[-1]}, got {year!r}")
    if not _is_exact_int(ocean_seed) or ocean_seed not in OCEAN_SEEDS:
        raise ValueError(f"ocean_seed must be one of {OCEAN_SEEDS}, got {ocean_seed!r}")
    if not _is_exact_int(adapter_seed) or adapter_seed not in ADAPTER_SEEDS:
        raise ValueError(f"adapter_seed must be one of {ADAPTER_SEEDS}, got {adapter_seed!r}")
    return (year - 2000) * 9 + (ocean_seed - 42) * 3 + (adapter_seed - 101)


def format_task_name(year: int, ocean_seed: int, adapter_seed: int) -> str:
    """Format canonical task name Y{year}-S{ocean_seed}-A{adapter_seed}."""
    encode_task_id(year, ocean_seed, adapter_seed)
    return f"Y{year}-S{ocean_seed}-A{adapter_seed}"


def _sanitize_text(text: Any, single_line: bool = False, max_len: int = 1000) -> str:
    """Redact home directories, usernames, UNC paths, and absolute paths."""
    cleaned = str(text)
    home_dir = os.path.expanduser("~")
    if home_dir and home_dir != "~" and len(home_dir) >= 2:
        variants = {home_dir, home_dir.replace("\\", "/"), home_dir.replace("/", "\\")}
        for item in sorted(variants, key=len, reverse=True):
            cleaned = cleaned.replace(item, "<HOME>")

    cleaned = _QUOTED_WIN_BSLASH_D_RE.sub('"<PATH>"', cleaned)
    cleaned = _QUOTED_WIN_BSLASH_S_RE.sub("'<PATH>'", cleaned)
    cleaned = _QUOTED_WIN_SLASH_D_RE.sub('"<PATH>"', cleaned)
    cleaned = _QUOTED_WIN_SLASH_S_RE.sub("'<PATH>'", cleaned)
    cleaned = _QUOTED_UNC_D_RE.sub('"<PATH>"', cleaned)
    cleaned = _QUOTED_UNC_S_RE.sub("'<PATH>'", cleaned)
    cleaned = _UNC_PATH_RE.sub("<PATH>", cleaned)
    cleaned = _WIN_BSLASH_PATH_RE.sub("<PATH>", cleaned)
    cleaned = _WIN_SLASH_PATH_RE.sub("<PATH>", cleaned)
    cleaned = _POSIX_PATH_RE.sub("<PATH>", cleaned)

    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    if user and len(user) >= 2:
        user_pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(user) + r"(?![A-Za-z0-9])")
        cleaned = user_pat.sub("<USER>", cleaned)

    if single_line:
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len] if len(cleaned) > max_len else cleaned


def _validate_out_root(out_root: Path) -> Path:
    """Reject out_root pointing to repository root or protected code dirs."""
    resolved = Path(out_root).resolve()
    repo_resolved = REPO_ROOT.resolve()
    if resolved == repo_resolved:
        raise ValueError("out_root must not be the repository root")
    for name in PROTECTED_CODE_DIRS:
        target = repo_resolved / name
        if resolved == target or target in resolved.parents:
            raise ValueError(f"out_root must not be inside protected directory {name!r}")
    return resolved


def _mkdir_parents_private(path: Path) -> None:
    missing: List[Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    for directory in reversed(missing):
        try:
            directory.mkdir(mode=0o700, parents=False, exist_ok=False)
            os.chmod(str(directory), 0o700)
        except FileExistsError:
            if not directory.is_dir():
                raise


def _create_task_dir(out_root: Path, task_name: str, smoke: bool) -> Path:
    """Atomically create a new task directory without overwriting."""
    base_dir = out_root / "smoke" if smoke else out_root
    task_dir = base_dir / task_name
    if task_dir.exists() or task_dir.is_symlink():
        raise FileExistsError(f"Task directory already exists for {task_name}")
    _mkdir_parents_private(base_dir)
    task_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    os.chmod(str(task_dir), 0o700)
    return task_dir


def _atomic_write_private(path: Path, write_fn: Any) -> None:
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            write_fn(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
        os.chmod(str(path), 0o600)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _write_bytes_private(path: Path, data: bytes) -> None:
    _atomic_write_private(path, lambda h: h.write(data))


def _write_text_private(path: Path, text: str) -> None:
    _write_bytes_private(path, text.encode("utf-8"))


def _save_torch_private(torch_mod: Any, path: Path, payload: Any) -> None:
    _atomic_write_private(path, lambda h: torch_mod.save(payload, h))


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _load_physical_modules(
    physical_fields_mod: Optional[Any],
    physical_mod: Optional[Any],
) -> Tuple[Any, Any]:
    if physical_fields_mod is None:
        physical_fields_mod = importlib.import_module("scripts.physical_fields")
    if physical_mod is None:
        physical_mod = importlib.import_module("models.physical")
    return physical_fields_mod, physical_mod


def _validate_physical_modules(physical_fields_mod: Any, physical_mod: Any) -> None:
    if not callable(getattr(physical_fields_mod, "load_physical", None)):
        raise ValueError("physical_fields module missing callable load_physical")
    if not callable(getattr(physical_fields_mod, "make_physical_fold", None)):
        raise ValueError("physical_fields module missing callable make_physical_fold")
    if (
        not hasattr(physical_mod, "PHYSICAL_VARIANTS")
        or tuple(physical_mod.PHYSICAL_VARIANTS) != PHYSICAL_VARIANTS
    ):
        raise ValueError("physical.PHYSICAL_VARIANTS does not match expected variant order")
    if not callable(getattr(physical_mod, "PhysicalAdapter", None)):
        raise ValueError("physical module missing callable PhysicalAdapter")


def _resolve_code_sha256(
    code_files: Optional[Mapping[str, Any]],
    include_physical: bool = False,
) -> Dict[str, str]:
    basenames = (
        EXPECTED_CODE_BASENAMES + PHYSICAL_CODE_BASENAMES
        if include_physical
        else EXPECTED_CODE_BASENAMES
    )
    if code_files is None:
        resolved_map = {
            "multimodal_train.py": REPO_ROOT / "scripts" / "multimodal_train.py",
            "multimodal_fields.py": REPO_ROOT / "scripts" / "multimodal_fields.py",
            "pooled_ocean.py": REPO_ROOT / "scripts" / "pooled_ocean.py",
            "multimodal.py": REPO_ROOT / "models" / "multimodal.py",
            "factorial.py": REPO_ROOT / "models" / "factorial.py",
        }
        if include_physical:
            resolved_map["physical.py"] = REPO_ROOT / "models" / "physical.py"
            resolved_map["physical_fields.py"] = REPO_ROOT / "scripts" / "physical_fields.py"
    else:
        if not isinstance(code_files, Mapping):
            raise ValueError("code_files must be a mapping of basename to path")
        resolved_map = {}
        for basename in basenames:
            if basename not in code_files:
                raise ValueError(f"code_files missing required entry: {basename}")
            resolved_map[basename] = Path(code_files[basename])
    return {name: _sha256_file(resolved_map[name]) for name in basenames}


def _estimate_rss_mb() -> Optional[float]:
    if resource is not None:
        try:
            raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss_mb = raw_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_rss / 1024.0
            if rss_mb > 0.0 and math.isfinite(rss_mb):
                return round(rss_mb, 3)
        except Exception:
            pass
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_mb = float(parts[1]) / 1024.0
                        if rss_mb > 0.0 and math.isfinite(rss_mb):
                            return round(rss_mb, 3)
        except Exception:
            pass
    return None


def _count_parameters(module: Any) -> Dict[str, int]:
    total = 0
    trainable = 0
    for param in module.parameters():
        count = int(param.numel()) * (2 if param.is_complex() else 1)
        total += count
        if param.requires_grad:
            trainable += count
    return {"total": total, "trainable": trainable}


def _state_dict_bytes(state_dict: Mapping[str, Any]) -> int:
    return sum(
        int(v.numel()) * int(v.element_size())
        for v in state_dict.values()
        if hasattr(v, "numel") and hasattr(v, "element_size")
    )


def _validate_tensor(
    torch_mod: Any,
    tensor: Any,
    name: str,
    expected_shape: Tuple[int, ...],
    require_float32: bool = False,
) -> None:
    if not isinstance(tensor, torch_mod.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if require_float32:
        if tensor.dtype != torch_mod.float32:
            raise ValueError(f"{name} must be float32, got {tensor.dtype}")
    elif not tensor.is_floating_point():
        raise ValueError(f"{name} must be floating-point, got {tensor.dtype}")
    if tuple(tensor.shape) != tuple(expected_shape):
        raise ValueError(f"{name} expected shape {tuple(expected_shape)}, got {tuple(tensor.shape)}")
    if tensor.is_inference():
        raise RuntimeError(f"{name} must not be an inference tensor")
    if not bool(torch_mod.isfinite(tensor).all().item()):
        raise RuntimeError(f"{name} contains non-finite values")


def _build_adapter(
    variant: str,
    adapter_seed: int,
    multimodal_mod: Any,
    physical_mod: Optional[Any],
) -> Any:
    if variant in PHYSICAL_VARIANT_SET:
        if physical_mod is None:
            raise RuntimeError(f"physical module required for variant {variant!r}")
        return physical_mod.PhysicalAdapter(variant, init_seed=adapter_seed)
    return multimodal_mod.FusionAdapter(variant, init_seed=adapter_seed)


def _call_adapter(
    adapter: Any,
    z_in: Any,
    slp: Any,
    olr: Any,
    olr5: Any,
    soi: Any,
    scale: Any,
    phys_inputs: Optional[Tuple[Any, Any, Any]] = None,
) -> Any:
    if phys_inputs is not None:
        wind, days, salt = phys_inputs
        return adapter(z_in, slp, olr, olr5, soi, scale, wind, days, salt)
    return adapter(z_in, slp, olr, olr5, soi, scale)


def _forward_decode_validate(
    torch_mod: Any,
    ocean_model: Any,
    adapter: Any,
    z_in: Any,
    slp: Any,
    olr: Any,
    olr5: Any,
    soi: Any,
    scale: Any,
    batch_size: int,
    label: str,
    phys_inputs: Optional[Tuple[Any, Any, Any]] = None,
) -> Tuple[Any, Any]:
    z_out = _call_adapter(adapter, z_in, slp, olr, olr5, soi, scale, phys_inputs)
    _validate_tensor(torch_mod, z_out, f"z_{label}", (batch_size, 3, 32))
    pred = ocean_model.decode(z_out)
    _validate_tensor(torch_mod, pred, f"pred_{label}", (batch_size,))
    return z_out, pred


def _validate_fields(np_mod: Any, fields: Any) -> Tuple[Any, Any, Any, Any]:
    if not isinstance(fields, Mapping):
        raise ValueError(f"load_fields must return a mapping, got {type(fields).__name__}")
    for key in ("ocean", "truth", "year", "month"):
        if key not in fields:
            raise ValueError(f"fields missing required key: {key}")

    ocean, truth, year_arr, month_arr = (
        fields["ocean"], fields["truth"], fields["year"], fields["month"]
    )
    if not isinstance(ocean, np_mod.ndarray) or ocean.dtype != np_mod.float32:
        raise ValueError("fields['ocean'] must be a float32 numpy ndarray")
    if ocean.shape != (NUM_ROWS, 3, 2, 24, 72) or not bool(np_mod.isfinite(ocean).all()):
        raise ValueError("fields['ocean'] must have shape (408, 3, 2, 24, 72) and finite values")

    if not isinstance(truth, np_mod.ndarray) or truth.dtype != np_mod.float32:
        raise ValueError("fields['truth'] must be a float32 numpy ndarray")
    if truth.shape != (NUM_ROWS,) or not bool(np_mod.isfinite(truth).all()):
        raise ValueError("fields['truth'] must have shape (408,) and finite values")

    exp_year = np_mod.repeat(np_mod.arange(START_YEAR, END_YEAR + 1, dtype=np_mod.int64), 12)
    exp_month = np_mod.tile(np_mod.arange(1, 13, dtype=np_mod.int64), NUM_YEARS)
    if not isinstance(year_arr, np_mod.ndarray) or year_arr.dtype != np_mod.int64:
        raise ValueError("fields['year'] must be an int64 numpy ndarray")
    if year_arr.shape != (NUM_ROWS,) or not bool(np_mod.array_equal(year_arr, exp_year)):
        raise ValueError("fields['year'] must match 1984..2017 repeated 12x")

    if not isinstance(month_arr, np_mod.ndarray) or month_arr.dtype != np_mod.int64:
        raise ValueError("fields['month'] must be an int64 numpy ndarray")
    if month_arr.shape != (NUM_ROWS,) or not bool(np_mod.array_equal(month_arr, exp_month)):
        raise ValueError("fields['month'] must match 1..12 tiled 34x")
    return ocean, truth, year_arr, month_arr


def _validate_fold(
    np_mod: Any, fold: Any, year_arr: Any, month_arr: Any, test_year: int
) -> Tuple[Any, Any, Dict[str, Any]]:
    if not isinstance(fold, Mapping):
        raise ValueError(f"make_fold must return a mapping, got {type(fold).__name__}")
    for key in ("train", "test", "slp", "olr", "olr5", "soi"):
        if key not in fold:
            raise ValueError(f"fold missing required key: {key}")

    train_idx, test_idx = fold["train"], fold["test"]
    for name, idx in (("train", train_idx), ("test", test_idx)):
        if not isinstance(idx, np_mod.ndarray) or idx.ndim != 1 or idx.dtype != np_mod.int64:
            raise ValueError(f"fold[{name!r}] must be a 1D int64 numpy ndarray")

    exp_train = np_mod.arange(0, (test_year - 1985) * 12, dtype=np_mod.int64)
    exp_test = np_mod.arange((test_year - 1984) * 12, (test_year - 1983) * 12, dtype=np_mod.int64)
    if not bool(np_mod.array_equal(train_idx, exp_train)):
        raise ValueError(f"fold['train'] mismatch for test year {test_year}")
    if not bool(np_mod.array_equal(test_idx, exp_test)):
        raise ValueError(f"fold['test'] mismatch for test year {test_year}")

    tr_y, tr_m = year_arr[train_idx], month_arr[train_idx]
    te_y, te_m = year_arr[test_idx], month_arr[test_idx]
    exp_tr_y = np_mod.repeat(np_mod.arange(START_YEAR, test_year - 1, dtype=np_mod.int64), 12)
    exp_tr_m = np_mod.tile(np_mod.arange(1, 13, dtype=np_mod.int64), test_year - 1985)
    if not bool(np_mod.array_equal(tr_y, exp_tr_y)) or not bool(np_mod.array_equal(tr_m, exp_tr_m)):
        raise ValueError(f"fold['train'] calendar must cover 1984..{test_year - 2}")
    if not bool(np_mod.array_equal(te_y, np_mod.full(12, test_year, dtype=np_mod.int64))) or not bool(
        np_mod.array_equal(te_m, np_mod.arange(1, 13, dtype=np_mod.int64))
    ):
        raise ValueError(f"fold['test'] calendar must cover all 12 months of {test_year}")
    if int(np_mod.intersect1d(train_idx, test_idx).size) != 0:
        raise ValueError("fold['train'] and fold['test'] must not overlap")
    gap_year = test_year - 1
    if bool(np_mod.any(tr_y == gap_year)) or bool(np_mod.any(te_y == gap_year)):
        raise ValueError(f"Gap year {gap_year} must be excluded from train and test")

    aux_arrays: Dict[str, Any] = {}
    for key, shape in AUX_SHAPES.items():
        arr = fold[key]
        if not isinstance(arr, np_mod.ndarray) or arr.dtype != np_mod.float32:
            raise ValueError(f"fold[{key!r}] must be a float32 numpy ndarray")
        if arr.shape != shape or not bool(np_mod.isfinite(arr).all()):
            raise ValueError(f"fold[{key!r}] must have shape {shape} and finite values")
        aux_arrays[key] = arr
    return train_idx, test_idx, aux_arrays


def _expected_physical_days(np_mod: Any) -> Any:
    days = np_mod.empty(PHYSICAL_DAYS_SHAPE, dtype=np_mod.int64)
    base_stamp = 1983 * 12 + 3  # 1983-04
    for row_i in range(NUM_ROWS):
        for slot_j in range(3):
            cal_y, cal_m0 = divmod(base_stamp + row_i + slot_j, 12)
            days[row_i, slot_j] = calendar.monthrange(cal_y, cal_m0 + 1)[1]
    return days


def _validate_physical_fold(
    np_mod: Any, phys_fold: Any, train_idx: Any, test_idx: Any
) -> Tuple[Any, Any, Any]:
    if not isinstance(phys_fold, Mapping):
        raise ValueError(
            f"make_physical_fold must return a mapping, got {type(phys_fold).__name__}"
        )
    for key in ("train", "test", "wind", "days", "salt"):
        if key not in phys_fold:
            raise ValueError(f"physical fold missing required key: {key}")

    for name, expected in (("train", train_idx), ("test", test_idx)):
        idx = phys_fold[name]
        if not isinstance(idx, np_mod.ndarray) or idx.ndim != 1 or idx.dtype != np_mod.int64:
            raise ValueError(f"physical fold[{name!r}] must be a 1D int64 numpy ndarray")
        if not bool(np_mod.array_equal(idx, expected)):
            raise ValueError(f"physical fold[{name!r}] does not match base fold[{name!r}]")

    wind, days, salt = phys_fold["wind"], phys_fold["days"], phys_fold["salt"]
    if not isinstance(wind, np_mod.ndarray) or wind.dtype != np_mod.float32:
        raise ValueError("physical fold['wind'] must be a float32 numpy ndarray")
    if wind.shape != PHYSICAL_WIND_SHAPE or not bool(np_mod.isfinite(wind).all()):
        raise ValueError(f"physical fold['wind'] must have shape {PHYSICAL_WIND_SHAPE} and be finite")

    if not isinstance(days, np_mod.ndarray) or days.dtype != np_mod.int64:
        raise ValueError("physical fold['days'] must be an int64 numpy ndarray")
    if days.shape != PHYSICAL_DAYS_SHAPE or not bool(
        np_mod.array_equal(days, _expected_physical_days(np_mod))
    ):
        raise ValueError("physical fold['days'] does not match exact Gregorian calendar days")

    pad_mask = np_mod.arange(31, dtype=np_mod.int64)[None, None, :] >= days[:, :, None]
    if not bool(np_mod.all(wind[pad_mask] == 0.0)):
        raise ValueError("physical fold['wind'] contains non-zero tail padding past days")

    if not isinstance(salt, np_mod.ndarray) or salt.dtype != np_mod.float32:
        raise ValueError("physical fold['salt'] must be a float32 numpy ndarray")
    if salt.shape != PHYSICAL_SALT_SHAPE or not bool(np_mod.isfinite(salt).all()):
        raise ValueError(f"physical fold['salt'] must have shape {PHYSICAL_SALT_SHAPE} and be finite")
    return wind, days, salt


def _shuffle_wind_rows(
    np_mod: Any, wind_slice: Any, days_slice: Any, global_indices: Any
) -> Any:
    out = np_mod.array(wind_slice, dtype=np_mod.float32, copy=True, order="C")
    perm_cache: Dict[int, Any] = {}
    n_rows = int(out.shape[0])
    for local_i in range(n_rows):
        global_i = int(global_indices[local_i])
        for slot_j in range(3):
            n_valid = int(days_slice[local_i, slot_j])
            cal_key = global_i + slot_j
            perm = perm_cache.get(cal_key)
            if perm is None:
                rng = np_mod.random.RandomState(WIND_SHUFFLE_SEED_BASE + cal_key)
                perm = rng.permutation(n_valid)
                perm_cache[cal_key] = perm
            out[local_i, slot_j, :n_valid, :] = wind_slice[local_i, slot_j, perm, :]
            if n_valid < 31:
                out[local_i, slot_j, n_valid:, :] = 0.0
    return np_mod.ascontiguousarray(out, dtype=np_mod.float32)


def _seed_all(np_mod: Any, torch_mod: Any, seed: int) -> None:
    random.seed(seed)
    np_mod.random.seed(seed)
    torch_mod.manual_seed(seed)


def _validate_pooled_dir(pooled_dir: Path, ocean_seed: int) -> Tuple[Path, str]:
    seed_dir = pooled_dir / f"S{ocean_seed}"
    if seed_dir.is_symlink():
        raise ValueError(f"Pooled ocean directory must not be a symlink: S{ocean_seed}")
    if not seed_dir.is_dir():
        raise FileNotFoundError(f"Pooled ocean directory missing for S{ocean_seed}")

    failed_path = seed_dir / "failed.json"
    if failed_path.exists() or failed_path.is_symlink():
        raise ValueError(f"Pooled ocean run contains failed.json for S{ocean_seed}")

    run_json_path = seed_dir / "run.json"
    if run_json_path.is_symlink():
        raise ValueError(f"Pooled ocean run.json must not be a symlink for S{ocean_seed}")
    if not run_json_path.is_file():
        raise FileNotFoundError(f"Pooled ocean run.json missing for S{ocean_seed}")

    run_meta = json.loads(run_json_path.read_text(encoding="utf-8"))
    if not isinstance(run_meta, dict):
        raise ValueError("Pooled ocean run.json must be a JSON object")
    if run_meta.get("status") != "completed":
        raise ValueError(f"Pooled status must be 'completed', got {run_meta.get('status')!r}")
    if run_meta.get("smoke") is not False:
        raise ValueError("Pooled ocean run.json must have smoke=False")
    seed_val = run_meta.get("seed")
    if not _is_exact_int(seed_val) or seed_val != ocean_seed:
        raise ValueError(f"Pooled seed mismatch: expected {ocean_seed}, got {seed_val!r}")

    weights_sha = run_meta.get("weights_sha256")
    if not isinstance(weights_sha, dict):
        raise ValueError("Pooled run.json weights_sha256 must be a dict")
    if "post" not in weights_sha or not _is_sha256_hex(weights_sha["post"]):
        raise ValueError("Pooled run.json weights_sha256 missing valid 'post' SHA-256")
    if "pre" in weights_sha and not _is_sha256_hex(weights_sha["pre"]):
        raise ValueError("Pooled run.json weights_sha256 has malformed 'pre' SHA-256")

    post_path = seed_dir / POOLED_POST_FILENAME
    if post_path.is_symlink():
        raise ValueError(f"Pooled {POOLED_POST_FILENAME} must not be a symlink for S{ocean_seed}")
    if not post_path.is_file():
        raise FileNotFoundError(f"Pooled {POOLED_POST_FILENAME} missing for S{ocean_seed}")
    if post_path.stat().st_size <= 0:
        raise ValueError(f"Pooled {POOLED_POST_FILENAME} is empty for S{ocean_seed}")

    actual_post_sha = _sha256_file(post_path)
    if actual_post_sha != weights_sha["post"]:
        raise ValueError("Pooled post.pt SHA-256 mismatch")
    return seed_dir, actual_post_sha


def _validate_multimodal_mod(multimodal_mod: Any) -> None:
    if not hasattr(multimodal_mod, "VARIANTS") or tuple(multimodal_mod.VARIANTS) != VARIANTS:
        raise ValueError("multimodal.VARIANTS does not match expected variant order")
    if not callable(getattr(multimodal_mod, "FusionAdapter", None)):
        raise ValueError("multimodal module missing callable FusionAdapter")
    if not callable(getattr(multimodal_mod, "train_scale", None)):
        raise ValueError("multimodal module missing callable train_scale")


def _verify_backbone_unchanged(
    torch_mod: Any, ocean_model: Any, snapshot: Mapping[str, Any], stage: str
) -> None:
    if ocean_model.training:
        raise RuntimeError(f"Backbone entered training mode at stage={stage}")
    for name, param in ocean_model.named_parameters():
        if param.requires_grad:
            raise RuntimeError(f"Backbone parameter {name!r} is trainable at stage={stage}")
        if param.grad is not None:
            raise RuntimeError(f"Backbone parameter {name!r} has gradient at stage={stage}")
    current = ocean_model.state_dict()
    if len(current) != len(snapshot) or set(current.keys()) != set(snapshot.keys()):
        raise RuntimeError(f"Backbone state_dict keys changed at stage={stage}")
    for key, ref in snapshot.items():
        cur = current[key].detach().cpu()
        if cur.dtype != ref.dtype or tuple(cur.shape) != tuple(ref.shape):
            raise RuntimeError(f"Backbone metadata changed for {key!r} at stage={stage}")
        if not bool(torch_mod.equal(cur, ref)):
            raise RuntimeError(f"Backbone mutated for {key!r} at stage={stage}")


def _verify_no_param_sharing(ocean_model: Any, adapter: Any, variant: str) -> None:
    ocean_ids = {id(p) for p in ocean_model.parameters()}
    ocean_ptrs = {int(p.data_ptr()) for p in ocean_model.parameters() if p.numel() > 0}
    for name, param in adapter.named_parameters():
        if id(param) in ocean_ids:
            raise RuntimeError(f"Adapter {variant}.{name} shares parameter object with backbone")
        if param.numel() > 0 and int(param.data_ptr()) in ocean_ptrs:
            raise RuntimeError(f"Adapter {variant}.{name} shares storage with backbone")


def _cache_tokens(
    np_mod: Any,
    torch_mod: Any,
    ocean_model: Any,
    ocean_np: Any,
    month_np: Any,
    batch_size: int = TOKEN_BATCH_SIZE,
) -> Any:
    n_rows = int(ocean_np.shape[0])
    chunks: List[Any] = []
    with torch_mod.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            x_b = torch_mod.from_numpy(np_mod.ascontiguousarray(ocean_np[start:end], np_mod.float32))
            m_b = torch_mod.from_numpy(np_mod.ascontiguousarray(month_np[start:end], np_mod.int64))
            z_b = ocean_model.tokens(x_b, m_b)
            _validate_tensor(torch_mod, z_b, "tokens", (end - start, 3, 32), require_float32=True)
            chunks.append(z_b.detach().cpu().clone())
    z_all = torch_mod.cat(chunks, dim=0).detach().cpu().clone()
    _validate_tensor(torch_mod, z_all, "cached_tokens", (n_rows, 3, 32), require_float32=True)
    if z_all.requires_grad:
        raise RuntimeError("cached_tokens must not require gradients")
    return z_all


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
    expected_variants: Tuple[str, ...] = VARIANTS,
) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError("Reloaded adapters.pt payload must be a mapping")
    checks = (
        (payload.get("schema_version") == "mm-adapters-v1", "schema_version"),
        (payload.get("task_id") == task_id and payload.get("year") == year, "task metadata"),
        (payload.get("ocean_seed") == ocean_seed, "ocean_seed"),
        (payload.get("adapter_seed") == adapter_seed, "adapter_seed"),
        (payload.get("lead") == LEAD_MONTHS and payload.get("smoke") is bool(smoke), "lead/smoke"),
        (list(payload.get("variants", ())) == list(expected_variants), "variants"),
        (list(payload.get("steps", ())) == [int(s) for s in steps], "steps"),
        (payload.get("primary_step") == int(primary_step), "primary_step"),
    )
    for ok, field in checks:
        if not ok:
            raise ValueError(f"Reloaded adapters.pt mismatch: {field}")
    loaded_scale = payload.get("scale")
    if not isinstance(loaded_scale, torch_mod.Tensor) or not bool(
        torch_mod.equal(loaded_scale, expected_scale)
    ):
        raise ValueError("Reloaded adapters.pt scale mismatch")
    adapters = payload.get("adapters")
    if not isinstance(adapters, Mapping):
        raise ValueError("Reloaded adapters.pt missing adapters mapping")
    expected_step_set = {int(s) for s in steps}
    for variant in expected_variants:
        if variant not in adapters or not isinstance(adapters[variant], Mapping):
            raise ValueError(f"Reloaded adapters.pt missing variant {variant!r}")
        raw_keys = adapters[variant].keys()
        if not all(_is_exact_int(k) for k in raw_keys):
            raise ValueError(f"Reloaded adapters.pt non-int step key for {variant!r}")
        if {int(k) for k in raw_keys} != expected_step_set:
            raise ValueError(f"Reloaded adapters.pt step keys mismatch for {variant!r}")


def _write_predictions_csv(path: Path, rows: Sequence[Tuple[Any, ...]]) -> None:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(PRED_COLUMNS)
    for y_v, m_v, o_v, a_v, var_v, st_v, truth_v, pred_v in rows:
        writer.writerow((
            int(y_v), int(m_v), int(o_v), int(a_v), str(var_v), int(st_v),
            f"{float(truth_v):.10g}", f"{float(pred_v):.10g}",
        ))
    _write_text_private(path, buf.getvalue())


def _write_failed_json(
    task_dir: Path,
    smoke: bool,
    task_id: int,
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    stage: str,
    exc: BaseException,
    start_time: float,
) -> None:
    payload = {
        "status": "failed",
        "smoke": bool(smoke),
        "task_id": int(task_id),
        "year": int(year),
        "ocean_seed": int(ocean_seed),
        "adapter_seed": int(adapter_seed),
        "stage": stage,
        "error_type": type(exc).__name__,
        "error_message": _sanitize_text(str(exc), single_line=True, max_len=1000),
        "elapsed_sec": round(time.perf_counter() - start_time, 6),
    }
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    _write_text_private(task_dir / "failed.json", text)


def _to_float32_tensor(np_mod: Any, torch_mod: Any, arr: Any, indices: Any) -> Any:
    return torch_mod.from_numpy(np_mod.ascontiguousarray(arr[indices], dtype=np_mod.float32)).clone()


def _to_int64_tensor(np_mod: Any, torch_mod: Any, arr: Any, indices: Any) -> Any:
    return torch_mod.from_numpy(np_mod.ascontiguousarray(arr[indices], dtype=np_mod.int64)).clone()


def run_task(
    task_id: int,
    fields_path: Path,
    pooled_dir: Path,
    out_root: Path,
    threads: int = 1,
    smoke: bool = False,
    micro_batch_size: int = 0,
    fields_mod: Optional[Any] = None,
    pooled_mod: Optional[Any] = None,
    multimodal_mod: Optional[Any] = None,
    code_files: Optional[Mapping[str, Any]] = None,
    physical_fields_path: Optional[Path] = None,
    physical_fields_mod: Optional[Any] = None,
    physical_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute one multimodal adapter training and replay task."""
    start_time = time.perf_counter()
    if not _is_exact_int(threads) or threads < 1:
        raise ValueError(f"threads must be an int >= 1, got {threads!r}")
    if not _is_exact_int(micro_batch_size) or micro_batch_size < 0:
        raise ValueError(f"micro_batch_size must be an int >= 0, got {micro_batch_size!r}")
    if not isinstance(smoke, bool):
        raise ValueError(f"smoke must be a bool, got {smoke!r}")

    year, ocean_seed, adapter_seed = decode_task_id(task_id)
    fields_path, pooled_dir = Path(fields_path), Path(pooled_dir)
    physical_enabled = physical_fields_path is not None
    phys_path = Path(physical_fields_path) if physical_enabled else None
    active_variants = VARIANTS + PHYSICAL_VARIANTS if physical_enabled else VARIANTS
    out_root_resolved = _validate_out_root(Path(out_root))
    task_name = format_task_name(year, ocean_seed, adapter_seed)

    # Refuse overwrite immediately without touching existing directory.
    task_dir = _create_task_dir(out_root_resolved, task_name, smoke)
    stage = "init"

    try:
        stage = "import"
        np_mod, torch_mod = _import_numpy(), _import_torch()
        fields_mod, pooled_mod, multimodal_mod = _load_sibling_modules(
            fields_mod, pooled_mod, multimodal_mod
        )
        torch_mod.set_num_threads(threads)
        try:
            torch_mod.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch_mod.use_deterministic_algorithms(True)

        stage = "validate_code_and_inputs"
        code_sha256 = _resolve_code_sha256(code_files, include_physical=physical_enabled)
        fields_sha256 = _sha256_file(fields_path)
        _validate_multimodal_mod(multimodal_mod)

        physical_fields_sha256: Optional[str] = None
        if physical_enabled:
            stage = "validate_physical"
            assert phys_path is not None
            physical_fields_mod, physical_mod = _load_physical_modules(
                physical_fields_mod, physical_mod
            )
            _validate_physical_modules(physical_fields_mod, physical_mod)
            physical_fields_sha256 = _sha256_file(phys_path)

        stage = "validate_pooled"
        seed_dir, post_sha256 = _validate_pooled_dir(pooled_dir, ocean_seed)

        stage = "load_fields"
        fields = fields_mod.load_fields(fields_path)
        ocean_np, truth_np, year_arr, month_arr = _validate_fields(np_mod, fields)

        stage = "validate_fold"
        fold = fields_mod.make_fold(fields, year)
        train_idx, test_idx, aux_np = _validate_fold(np_mod, fold, year_arr, month_arr, year)

        wind_np: Any = None
        days_np: Any = None
        salt_np: Any = None
        if physical_enabled:
            stage = "load_physical"
            phys_fields = physical_fields_mod.load_physical(phys_path)
            stage = "validate_physical_fold"
            phys_fold = physical_fields_mod.make_physical_fold(phys_fields, year)
            wind_np, days_np, salt_np = _validate_physical_fold(
                np_mod, phys_fold, train_idx, test_idx
            )

        stage = "load_backbone"
        ocean_model = pooled_mod.load_frozen(seed_dir, expected_seed=ocean_seed)
        if not callable(getattr(ocean_model, "tokens", None)):
            raise ValueError("Backbone ocean_model missing callable tokens()")
        if not callable(getattr(ocean_model, "decode", None)):
            raise ValueError("Backbone ocean_model missing callable decode()")
        if ocean_model.training:
            raise RuntimeError("load_frozen() returned model in training mode")
        for b_name, b_param in ocean_model.named_parameters():
            if b_param.requires_grad:
                raise RuntimeError(f"load_frozen() returned trainable parameter {b_name!r}")
            if b_param.grad is not None:
                raise RuntimeError(f"load_frozen() returned parameter {b_name!r} with grad")
        backbone_snapshot = {
            k: v.detach().cpu().clone() for k, v in ocean_model.state_dict().items()
        }
        _verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "loaded")
        # Isolate adapter RNG from any initialization inside load_frozen().
        _seed_all(np_mod, torch_mod, adapter_seed)

        # Phase 1: Train tokens only (do not slice test rows yet).
        stage = "train_tokens"
        ocean_train = np_mod.ascontiguousarray(ocean_np[train_idx], dtype=np_mod.float32)
        month_train = np_mod.ascontiguousarray(month_arr[train_idx], dtype=np_mod.int64)
        n_train = int(train_idx.shape[0])
        z_train = _cache_tokens(np_mod, torch_mod, ocean_model, ocean_train, month_train)

        stage = "train_scale"
        scale_raw = multimodal_mod.train_scale(z_train)
        _validate_tensor(torch_mod, scale_raw, "scale", (32,))
        scale = scale_raw.detach().cpu().clone()

        y_train = _to_float32_tensor(np_mod, torch_mod, truth_np, train_idx)
        slp_train = _to_float32_tensor(np_mod, torch_mod, aux_np["slp"], train_idx)
        olr_train = _to_float32_tensor(np_mod, torch_mod, aux_np["olr"], train_idx)
        olr5_train = _to_float32_tensor(np_mod, torch_mod, aux_np["olr5"], train_idx)
        soi_train = _to_float32_tensor(np_mod, torch_mod, aux_np["soi"], train_idx)

        wind_train: Any = None
        days_train: Any = None
        salt_train: Any = None
        wind_train_shuffled_t: Any = None
        if physical_enabled:
            wind_train = _to_float32_tensor(np_mod, torch_mod, wind_np, train_idx)
            days_train = _to_int64_tensor(np_mod, torch_mod, days_np, train_idx)
            salt_train = _to_float32_tensor(np_mod, torch_mod, salt_np, train_idx)
            wind_train_shuffled_t = torch_mod.from_numpy(
                _shuffle_wind_rows(np_mod, wind_np[train_idx], days_np[train_idx], train_idx)
            ).clone()

        with torch_mod.no_grad():
            raw_train_pred = ocean_model.decode(z_train)
        _validate_tensor(torch_mod, raw_train_pred, "raw_train_pred", (n_train,))

        # Phase 2: Train all active variants (test rows untouched).
        stage = "train_variants"
        steps = SMOKE_STEPS if smoke else FULL_STEPS
        primary_step = SMOKE_PRIMARY_STEP if smoke else PRIMARY_STEP
        step_set, max_step = {int(s) for s in steps}, max(steps)
        adapter_states: Dict[str, Dict[int, Dict[str, Any]]] = {}
        train_losses: Dict[str, Dict[str, float]] = {}
        param_counts: Dict[str, Dict[str, int]] = {}
        zero_init_checks: Dict[str, Dict[str, float]] = {}
        train_elapsed = 0.0

        for variant in active_variants:
            var_t0 = time.perf_counter()
            _seed_all(np_mod, torch_mod, adapter_seed)

            phys_in: Optional[Tuple[Any, Any, Any]] = None
            if variant == "shift":
                slp_in = torch_mod.roll(slp_train, shifts=12, dims=0)
                olr_in = torch_mod.roll(olr_train, shifts=12, dims=0)
                olr5_in = torch_mod.roll(olr5_train, shifts=12, dims=0)
                soi_in = torch_mod.roll(soi_train, shifts=12, dims=0)
            elif variant in PHYSICAL_VARIANT_SET:
                slp_in, olr_in, olr5_in, soi_in = slp_train, olr_train, olr5_train, soi_train
                if variant == "wind_shift":
                    phys_in = (
                        torch_mod.roll(wind_train, shifts=12, dims=0),
                        torch_mod.roll(days_train, shifts=12, dims=0),
                        salt_train,
                    )
                elif variant == "salt_shift":
                    phys_in = (wind_train, days_train, torch_mod.roll(salt_train, shifts=12, dims=0))
                elif variant == "both_shift":
                    phys_in = (
                        torch_mod.roll(wind_train, shifts=12, dims=0),
                        torch_mod.roll(days_train, shifts=12, dims=0),
                        torch_mod.roll(salt_train, shifts=12, dims=0),
                    )
                elif variant == "wind_shuffled":
                    phys_in = (wind_train_shuffled_t, days_train, salt_train)
                else:
                    phys_in = (wind_train, days_train, salt_train)
            else:
                slp_in, olr_in, olr5_in, soi_in = slp_train, olr_train, olr5_train, soi_train

            adapter = _build_adapter(variant, adapter_seed, multimodal_mod, physical_mod)
            _verify_no_param_sharing(ocean_model, adapter, variant)
            param_counts[variant] = _count_parameters(adapter)

            # Zero-init equivalence check before step 1.
            adapter.eval()
            with torch_mod.no_grad():
                z_init = _call_adapter(
                    adapter, z_train, slp_in, olr_in, olr5_in, soi_in, scale, phys_in
                )
                _validate_tensor(torch_mod, z_init, f"z_init[{variant}]", (n_train, 3, 32))
                max_z_diff = float((z_init - z_train).abs().max().item())
                if max_z_diff != 0.0:
                    raise RuntimeError(f"Zero-init z mismatch for {variant}: {max_z_diff:.3e}")
                pred_init = ocean_model.decode(z_init)
                _validate_tensor(torch_mod, pred_init, f"pred_init[{variant}]", (n_train,))
                max_pred_diff = float((pred_init - raw_train_pred).abs().max().item())
                if max_pred_diff > ZERO_INIT_PRED_TOL:
                    raise RuntimeError(
                        f"Zero-init pred mismatch for {variant}: {max_pred_diff:.3e}"
                    )
            zero_init_checks[variant] = {
                "max_z_abs_diff": max_z_diff,
                "max_pred_abs_diff": max_pred_diff,
            }

            adapter_params = [p for p in adapter.parameters() if p.requires_grad]
            optimizer = (
                torch_mod.optim.AdamW(adapter_params, lr=LR, weight_decay=WEIGHT_DECAY)
                if adapter_params
                else None
            )
            adapter_states[variant], train_losses[variant], loss_val = {}, {}, 0.0

            for step in range(1, max_step + 1):
                adapter.train()
                if ocean_model.training:
                    raise RuntimeError(f"Backbone entered train mode at {variant} step {step}")
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)

                if micro_batch_size == 0 or micro_batch_size >= n_train:
                    _, pred = _forward_decode_validate(
                        torch_mod, ocean_model, adapter, z_train,
                        slp_in, olr_in, olr5_in, soi_in, scale, n_train, variant, phys_in,
                    )
                    loss = torch_mod.nn.functional.mse_loss(pred, y_train, reduction="mean")
                    loss_val = float(loss.detach().item())
                    if not math.isfinite(loss_val):
                        raise RuntimeError(f"Non-finite loss for {variant} at step {step}")
                    if adapter_params:
                        loss.backward()
                else:
                    loss_val = 0.0
                    for start in range(0, n_train, micro_batch_size):
                        end = min(start + micro_batch_size, n_train)
                        phys_chunk = (
                            None
                            if phys_in is None
                            else (phys_in[0][start:end], phys_in[1][start:end], phys_in[2][start:end])
                        )
                        _, pred = _forward_decode_validate(
                            torch_mod, ocean_model, adapter, z_train[start:end],
                            slp_in[start:end], olr_in[start:end], olr5_in[start:end],
                            soi_in[start:end], scale, end - start, variant, phys_chunk,
                        )
                        chunk_loss = (
                            torch_mod.nn.functional.mse_loss(
                                pred, y_train[start:end], reduction="sum"
                            )
                            / float(n_train)
                        )
                        chunk_val = float(chunk_loss.detach().item())
                        if not math.isfinite(chunk_val):
                            raise RuntimeError(f"Non-finite chunk loss for {variant} step {step}")
                        loss_val += chunk_val
                        if adapter_params:
                            chunk_loss.backward()

                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite loss for {variant} at step {step}")
                if adapter_params:
                    for p_name, p_val in adapter.named_parameters():
                        if p_val.grad is not None and not bool(
                            torch_mod.isfinite(p_val.grad).all().item()
                        ):
                            raise RuntimeError(
                                f"Non-finite gradient for {variant}.{p_name} at step {step}"
                            )
                    for b_name, b_val in ocean_model.named_parameters():
                        if b_val.grad is not None:
                            raise RuntimeError(
                                f"Backbone {b_name!r} received grad at {variant} step {step}"
                            )
                    gn = torch_mod.nn.utils.clip_grad_norm_(adapter_params, GRAD_CLIP_NORM)
                    grad_norm = float(gn.item()) if hasattr(gn, "item") else float(gn)
                    if not math.isfinite(grad_norm):
                        raise RuntimeError(f"Non-finite grad norm for {variant} at step {step}")
                    optimizer.step()
                    for p_name, p_val in adapter.named_parameters():
                        if not bool(torch_mod.isfinite(p_val).all().item()):
                            raise RuntimeError(
                                f"Non-finite weight for {variant}.{p_name} at step {step}"
                            )

                if step in step_set:
                    adapter_states[variant][int(step)] = {
                        k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()
                    }
                    train_losses[variant][str(step)] = loss_val

            var_elapsed = time.perf_counter() - var_t0
            train_elapsed += var_elapsed
            state_bytes = sum(_state_dict_bytes(sd) for sd in adapter_states[variant].values())
            if smoke:
                rss_mb = _estimate_rss_mb()
                rss_str = f"{rss_mb:.1f}" if rss_mb is not None else "na"
                est_120 = var_elapsed * (120.0 / float(max_step))
                est_3ckpt_kb = state_bytes * len(FULL_STEPS) / 1024.0
                print(
                    f"variant={variant} step={max_step} train_mse={loss_val:.6g} "
                    f"elapsed_s={var_elapsed:.3f} est_120steps_s={est_120:.3f} "
                    f"state_kb_1ckpt={state_bytes / 1024.0:.1f} "
                    f"est_state_kb_3ckpt={est_3ckpt_kb:.1f} rss_mb={rss_str}"
                )
            else:
                print(
                    f"variant={variant} step={max_step} train_mse={loss_val:.6g} "
                    f"elapsed_s={var_elapsed:.3f} state_kb={state_bytes / 1024.0:.1f}"
                )

        stage = "verify_pre_save"
        _verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "pre_save")

        stage = "save_adapters"
        adapters_payload = {
            "schema_version": "mm-adapters-v1",
            "task_id": int(task_id),
            "year": int(year),
            "ocean_seed": int(ocean_seed),
            "adapter_seed": int(adapter_seed),
            "lead": LEAD_MONTHS,
            "smoke": bool(smoke),
            "variants": list(active_variants),
            "steps": [int(s) for s in steps],
            "primary_step": int(primary_step),
            "scale": scale.detach().cpu().clone(),
            "adapters": adapter_states,
        }
        adapters_path = task_dir / "adapters.pt"
        _save_torch_private(torch_mod, adapters_path, adapters_payload)
        adapters_sha256 = _sha256_file(adapters_path)

        stage = "verify_post_save"
        _verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "post_save")

        # Phase 3: Test tokens & replay inference ONLY AFTER adapters.pt is saved.
        stage = "test_tokens"
        ocean_test = np_mod.ascontiguousarray(ocean_np[test_idx], dtype=np_mod.float32)
        month_test = np_mod.ascontiguousarray(month_arr[test_idx], dtype=np_mod.int64)
        truth_test = np_mod.ascontiguousarray(truth_np[test_idx], dtype=np_mod.float32)
        year_test, n_test = year_arr[test_idx], int(test_idx.shape[0])
        z_test = _cache_tokens(np_mod, torch_mod, ocean_model, ocean_test, month_test)

        slp_test_t = _to_float32_tensor(np_mod, torch_mod, aux_np["slp"], test_idx)
        olr_test_t = _to_float32_tensor(np_mod, torch_mod, aux_np["olr"], test_idx)
        olr5_test_t = _to_float32_tensor(np_mod, torch_mod, aux_np["olr5"], test_idx)
        soi_test_t = _to_float32_tensor(np_mod, torch_mod, aux_np["soi"], test_idx)

        wind_test_t: Any = None
        days_test_t: Any = None
        salt_test_t: Any = None
        wind_test_shuffled_t: Any = None
        if physical_enabled:
            wind_test_np = np_mod.ascontiguousarray(wind_np[test_idx], dtype=np_mod.float32)
            days_test_np = np_mod.ascontiguousarray(days_np[test_idx], dtype=np_mod.int64)
            wind_test_t = torch_mod.from_numpy(wind_test_np).clone()
            days_test_t = torch_mod.from_numpy(days_test_np).clone()
            salt_test_t = _to_float32_tensor(np_mod, torch_mod, salt_np, test_idx)
            wind_test_shuffled_t = torch_mod.from_numpy(
                _shuffle_wind_rows(np_mod, wind_test_np, days_test_np, test_idx)
            ).clone()

        stage = "replay_inference"
        loaded_payload = torch_mod.load(str(adapters_path), map_location="cpu", weights_only=True)
        _validate_loaded_payload(
            torch_mod, loaded_payload, task_id, year, ocean_seed, adapter_seed,
            smoke, steps, primary_step, scale, expected_variants=active_variants,
        )
        loaded_scale = loaded_payload["scale"]

        pred_rows: List[Tuple[Any, ...]] = []
        with torch_mod.no_grad():
            raw_pred = ocean_model.decode(z_test)
            _validate_tensor(torch_mod, raw_pred, "raw_pred", (n_test,))
            for idx in range(n_test):
                pred_rows.append((
                    int(year_test[idx]), int(month_test[idx]), int(ocean_seed),
                    int(adapter_seed), "raw", 0, float(truth_test[idx]), float(raw_pred[idx].item()),
                ))
            for variant in active_variants:
                if variant == "wind_shuffled":
                    phys_eval: Optional[Tuple[Any, Any, Any]] = (
                        wind_test_shuffled_t, days_test_t, salt_test_t
                    )
                elif variant in PHYSICAL_VARIANT_SET:
                    phys_eval = (wind_test_t, days_test_t, salt_test_t)
                else:
                    phys_eval = None
                for step in steps:
                    _seed_all(np_mod, torch_mod, adapter_seed)
                    eval_adapter = _build_adapter(variant, adapter_seed, multimodal_mod, physical_mod)
                    eval_adapter.load_state_dict(
                        loaded_payload["adapters"][variant][int(step)], strict=True
                    )
                    eval_adapter.eval()
                    _, pred_eval = _forward_decode_validate(
                        torch_mod, ocean_model, eval_adapter, z_test,
                        slp_test_t, olr_test_t, olr5_test_t, soi_test_t,
                        loaded_scale, n_test, f"eval[{variant}:{step}]", phys_eval,
                    )
                    for idx in range(n_test):
                        pred_rows.append((
                            int(year_test[idx]), int(month_test[idx]), int(ocean_seed),
                            int(adapter_seed), variant, int(step),
                            float(truth_test[idx]), float(pred_eval[idx].item()),
                        ))

        expected_rows = 12 * (1 + len(active_variants) * len(steps))
        if len(pred_rows) != expected_rows:
            raise RuntimeError(f"Expected {expected_rows} prediction rows, got {len(pred_rows)}")
        _verify_backbone_unchanged(torch_mod, ocean_model, backbone_snapshot, "post_replay")

        stage = "write_predictions"
        predictions_path = task_dir / "predictions.csv"
        _write_predictions_csv(predictions_path, pred_rows)
        predictions_sha256 = _sha256_file(predictions_path)

        stage = "write_run_json"
        elapsed_sec = time.perf_counter() - start_time
        fixed_elapsed = max(0.0, elapsed_sec - train_elapsed)
        est_120_total = fixed_elapsed + train_elapsed * (120.0 / float(max_step))
        run_meta: Dict[str, Any] = {
            "schema_version": "mm-run-v1",
            "status": "completed",
            "smoke": bool(smoke),
            "task_id": int(task_id),
            "task_name": task_name,
            "year": int(year),
            "ocean_seed": int(ocean_seed),
            "adapter_seed": int(adapter_seed),
            "lead": LEAD_MONTHS,
            "variants": list(active_variants),
            "steps": [int(s) for s in steps],
            "primary_step": int(primary_step),
            "n_train": n_train,
            "n_test": n_test,
            "train_end_year": int(year - 2),
            "param_counts": param_counts,
            "optimizer": {
                "name": "AdamW",
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "grad_clip_norm": GRAD_CLIP_NORM,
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
            "adapters_schema": "mm-adapters-v1",
            "prediction_rows": len(pred_rows),
            "code_sha256": code_sha256,
            "fields_sha256": fields_sha256,
            "post_sha256": post_sha256,
            "adapters_sha256": adapters_sha256,
            "predictions_sha256": predictions_sha256,
            "elapsed_sec": round(elapsed_sec, 6),
            "estimated_120steps_sec": round(est_120_total, 3),
            "rss_mb": _estimate_rss_mb(),
        }
        if physical_enabled:
            assert physical_fields_sha256 is not None
            run_meta["physical_fields_sha256"] = physical_fields_sha256
        run_text = (
            json.dumps(run_meta, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
        _write_text_private(task_dir / "run.json", run_text)
    except Exception as exc:
        try:
            _write_failed_json(
                task_dir, smoke, task_id, year, ocean_seed, adapter_seed, stage, exc, start_time
            )
        except OSError:
            pass
        raise

    # Log completion outside try/except so stdout errors cannot create failed.json.
    try:
        print(
            f"completed task={task_name} smoke={int(smoke)} "
            f"rows={len(pred_rows)} elapsed_s={elapsed_sec:.3f}"
        )
    except OSError:
        pass
    return run_meta


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train frozen-backbone multimodal fusion adapters for one task."
    )
    parser.add_argument("--task-id", type=int, required=True, help="Task ID in [0, 161].")
    parser.add_argument("--fields", type=Path, required=True, help="Path to fields file.")
    parser.add_argument("--pooled", type=Path, required=True, help="Pooled ocean run root.")
    parser.add_argument("--out-root", type=Path, required=True, help="Output root directory.")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (>= 1).")
    parser.add_argument("--smoke", action="store_true", help="Run 2-step smoke mode.")
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=0,
        help="0 for full-batch; >0 for sample-weighted gradient accumulation.",
    )
    parser.add_argument(
        "--physical-fields",
        type=Path,
        default=None,
        help="Optional path to physical_fields.npz enabling the 11 physical variants.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
        run_task(
            task_id=args.task_id,
            fields_path=args.fields,
            pooled_dir=args.pooled,
            out_root=args.out_root,
            threads=args.threads,
            smoke=bool(args.smoke),
            micro_batch_size=args.micro_batch_size,
            physical_fields_path=args.physical_fields,
        )
        return 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    except Exception as exc:
        msg = _sanitize_text(f"{type(exc).__name__}: {exc}", single_line=True, max_len=500)
        sys.stderr.write(msg + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
