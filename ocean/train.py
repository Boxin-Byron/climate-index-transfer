"""CPU training, fine-tuning, refit, and benchmark runner for ocean-only Niño3.4 models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - bare Python environment
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - bare Python environment
    torch = None  # type: ignore[assignment]

VALID_STAGES: Tuple[str, ...] = ("develop", "refit", "bench")
VALID_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu", "S")
PRIMARY_CANDIDATES: Tuple[str, ...] = ("A", "B", "C")
VALID_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)

DEFAULT_MONTHS: int = 3
DEFAULT_THREADS: int = 4
DEFAULT_BENCH_STEPS: int = 8
DEFAULT_PRE_EPOCHS: int = 12
DEFAULT_PRE_CHECKPOINTS: Tuple[int, ...] = (4, 8, 12)
DEFAULT_FT_STEPS: Tuple[int, ...] = (0, 24, 72, 144, 240)
DEFAULT_BATCH_SIZE: int = 32
DEFAULT_PRE_LR: float = 0.0004
DEFAULT_FT_LR: float = 0.0001
DEFAULT_WEIGHT_DECAY: float = 0.001
DEFAULT_GRAD_CLIP: float = 1.0
DEFAULT_LOG_INTERVAL: int = 200

CMIP5_TRAIN_RANGE: Tuple[int, int] = (2, 141)
SODA_DEV_TRAIN_RANGE: Tuple[int, int] = (2, 72)
SODA_DEV_VAL_RANGE: Tuple[int, int] = (77, 100)
SODA_REFIT_RANGE: Tuple[int, int] = (2, 100)

N_SEASONS: int = 12
N_LEADS: int = 22
GRID_CHANNELS: int = 2
GRID_LAT: int = 24
GRID_LON: int = 72

_CORE_CODE_RELPATHS: Tuple[str, ...] = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PRE_KEY_RE = re.compile(r"^pre(\d{2})$")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)\]]+")
_UNIX_PATH_RE = re.compile(
    r"/(?:home|Users|tmp|var|private|opt|mnt|srv|root|data|runs)/[^\s'\",;)\]]+"
)
_HASH_CHUNK_BYTES: int = 4 * 1024 * 1024


class ResumeStop(RuntimeError):
    """Signal raised when a test hook intentionally stops after a CMIP5 epoch."""


@dataclass(frozen=True)
class TrainConfig:
    """Immutable hyperparameter and split configuration for develop/refit/bench."""

    months: int = DEFAULT_MONTHS
    pre_epochs: int = DEFAULT_PRE_EPOCHS
    pre_checkpoints: Tuple[int, ...] = DEFAULT_PRE_CHECKPOINTS
    ft_steps: Tuple[int, ...] = DEFAULT_FT_STEPS
    batch_size: int = DEFAULT_BATCH_SIZE
    pre_lr: float = DEFAULT_PRE_LR
    ft_lr: float = DEFAULT_FT_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    grad_clip: float = DEFAULT_GRAD_CLIP
    cmip5_train_range: Tuple[int, int] = CMIP5_TRAIN_RANGE
    soda_dev_train_range: Tuple[int, int] = SODA_DEV_TRAIN_RANGE
    soda_dev_val_range: Tuple[int, int] = SODA_DEV_VAL_RANGE
    soda_refit_range: Tuple[int, int] = SODA_REFIT_RANGE
    log_interval: int = DEFAULT_LOG_INTERVAL

    def validate(self) -> None:
        if not isinstance(self.months, int) or isinstance(self.months, bool) or self.months < 1:
            raise ValueError(f"months must be an integer >= 1, got {self.months!r}")
        if (
            not isinstance(self.pre_epochs, int)
            or isinstance(self.pre_epochs, bool)
            or self.pre_epochs < 1
        ):
            raise ValueError(f"pre_epochs must be an integer >= 1, got {self.pre_epochs!r}")
        if not self.pre_checkpoints:
            raise ValueError("pre_checkpoints must be non-empty")
        prev_ep = 0
        for ep in self.pre_checkpoints:
            if not isinstance(ep, int) or isinstance(ep, bool):
                raise ValueError(f"pre_checkpoints entries must be int, got {ep!r}")
            if ep <= prev_ep or ep > self.pre_epochs:
                raise ValueError(
                    f"pre_checkpoints must be strictly increasing within 1..{self.pre_epochs}, "
                    f"got {self.pre_checkpoints!r}"
                )
            prev_ep = ep
        if not self.ft_steps:
            raise ValueError("ft_steps must be non-empty")
        prev_step = -1
        for st in self.ft_steps:
            if not isinstance(st, int) or isinstance(st, bool):
                raise ValueError(f"ft_steps entries must be int, got {st!r}")
            if st <= prev_step:
                raise ValueError(
                    f"ft_steps must be strictly increasing integers >= 0, got {self.ft_steps!r}"
                )
            prev_step = st
        if (
            not isinstance(self.batch_size, int)
            or isinstance(self.batch_size, bool)
            or self.batch_size < 1
        ):
            raise ValueError(f"batch_size must be an integer >= 1, got {self.batch_size!r}")
        if not math.isfinite(self.pre_lr) or self.pre_lr <= 0.0:
            raise ValueError(f"pre_lr must be finite and > 0, got {self.pre_lr!r}")
        if not math.isfinite(self.ft_lr) or self.ft_lr <= 0.0:
            raise ValueError(f"ft_lr must be finite and > 0, got {self.ft_lr!r}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay!r}")
        if not math.isfinite(self.grad_clip) or self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be finite and > 0, got {self.grad_clip!r}")
        if (
            not isinstance(self.log_interval, int)
            or isinstance(self.log_interval, bool)
            or self.log_interval < 1
        ):
            raise ValueError(f"log_interval must be an integer >= 1, got {self.log_interval!r}")
        for name, bounds in (
            ("cmip5_train_range", self.cmip5_train_range),
            ("soda_dev_train_range", self.soda_dev_train_range),
            ("soda_dev_val_range", self.soda_dev_val_range),
            ("soda_refit_range", self.soda_refit_range),
        ):
            if len(bounds) != 2:
                raise ValueError(f"{name} must be a 2-tuple, got {bounds!r}")
            lo, hi = bounds
            if (
                not isinstance(lo, int)
                or isinstance(lo, bool)
                or not isinstance(hi, int)
                or isinstance(hi, bool)
                or lo < 0
                or hi <= lo
            ):
                raise ValueError(f"{name} must satisfy 0 <= first < stop, got {bounds!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "months": int(self.months),
            "pre_epochs": int(self.pre_epochs),
            "pre_checkpoints": [int(x) for x in self.pre_checkpoints],
            "ft_steps": [int(x) for x in self.ft_steps],
            "batch_size": int(self.batch_size),
            "pre_lr": float(self.pre_lr),
            "ft_lr": float(self.ft_lr),
            "weight_decay": float(self.weight_decay),
            "grad_clip": float(self.grad_clip),
            "cmip5_train_range": [int(self.cmip5_train_range[0]), int(self.cmip5_train_range[1])],
            "soda_dev_train_range": [
                int(self.soda_dev_train_range[0]),
                int(self.soda_dev_train_range[1]),
            ],
            "soda_dev_val_range": [
                int(self.soda_dev_val_range[0]),
                int(self.soda_dev_val_range[1]),
            ],
            "soda_refit_range": [int(self.soda_refit_range[0]), int(self.soda_refit_range[1])],
        }


def _require_numpy() -> Any:
    if np is None:
        raise RuntimeError("NumPy is required for this operation")
    return np


def _require_torch() -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for this operation")
    return torch


def _load_data_module(data_module: Optional[Any] = None) -> Any:
    if data_module is not None:
        return data_module
    from ocean import data as ocean_data

    return ocean_data


def _load_model_builder(
    model_builder: Optional[Callable[..., Any]] = None,
) -> Callable[..., Any]:
    if model_builder is not None:
        return model_builder
    from ocean import models as ocean_models

    return ocean_models.build


def derive_seed(seed: int, *tags: object) -> int:
    """Derive a stable unsigned 64-bit integer seed via SHA-256."""
    parts = [str(int(seed))] + [str(t) for t in tags]
    payload = "::".join(parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def derive_torch_seed(seed: int, *tags: object) -> int:
    """Derive a stable non-negative 63-bit integer seed for torch.manual_seed."""
    return derive_seed(seed, *tags) & ((1 << 63) - 1)


def configure_cpu(threads: int) -> None:
    """Configure PyTorch for deterministic single-process CPU execution."""
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}")
    th = _require_torch()
    th.set_num_threads(int(threads))
    try:
        if hasattr(th, "get_num_interop_threads") and th.get_num_interop_threads() != 1:
            th.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op thread pool may already be initialized in the same process.
        pass


def get_peak_rss_mb() -> Optional[float]:
    """Return peak process resident set size in MiB across Linux, macOS, and Windows."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            handle = kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            if not ok:
                return None
            val = float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
            return val if math.isfinite(val) and val >= 0.0 else None

        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            val = float(usage) / (1024.0 * 1024.0)
        else:
            val = float(usage) / 1024.0
        return val if math.isfinite(val) and val >= 0.0 else None
    except Exception:
        return None


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using chunked streaming reads."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def code_source_digests(repo_root: Optional[Path] = None) -> Tuple[Dict[str, str], str]:
    """Hash core ocean package source files using relative POSIX paths only."""
    root = Path(__file__).resolve().parents[1] if repo_root is None else Path(repo_root).resolve()
    digests: Dict[str, str] = {}
    for rel_posix in _CORE_CODE_RELPATHS:
        candidate = root.joinpath(*rel_posix.split("/"))
        if candidate.is_file():
            digests[rel_posix] = sha256_file(candidate)
    combined = hashlib.sha256()
    for rel_posix in sorted(digests):
        combined.update(f"{rel_posix}:{digests[rel_posix]}\n".encode("utf-8"))
    return digests, combined.hexdigest()


def _hash_ndarray_zero_copy(arr: Any) -> str:
    """Compute SHA-256 over an ndarray's metadata and raw byte stream without full copies."""
    numpy = _require_numpy()
    array = numpy.asarray(arr)
    hasher = hashlib.sha256()
    hasher.update(f"shape={array.shape};dtype={array.dtype.str};".encode("utf-8"))
    if array.size == 0:
        return hasher.hexdigest()
    if array.flags.c_contiguous:
        view = memoryview(array).cast("B")
        nbytes = len(view)
        for start in range(0, nbytes, _HASH_CHUNK_BYTES):
            hasher.update(view[start : start + _HASH_CHUNK_BYTES])
    elif array.ndim > 0:
        for idx in range(array.shape[0]):
            sub = numpy.ascontiguousarray(array[idx])
            if sub.size == 0:
                continue
            view = memoryview(sub).cast("B")
            nbytes = len(view)
            for start in range(0, nbytes, _HASH_CHUNK_BYTES):
                hasher.update(view[start : start + _HASH_CHUNK_BYTES])
    else:
        sub = numpy.ascontiguousarray(array)
        hasher.update(memoryview(sub).cast("B"))
    return hasher.hexdigest()


def archive_digest(archive: Any) -> Dict[str, Any]:
    """Build a path-free content fingerprint for an Archive instance."""
    name = str(getattr(archive, "name", "unknown"))
    array_info: Dict[str, Dict[str, Any]] = {}
    overall = hashlib.sha256()
    overall.update(f"archive={name}\n".encode("utf-8"))
    for attr in ("fields", "labels", "wet", "lat", "lon"):
        if not hasattr(archive, attr):
            continue
        arr = getattr(archive, attr)
        digest = _hash_ndarray_zero_copy(arr)
        np_arr = _require_numpy().asarray(arr)
        entry = {
            "shape": [int(d) for d in np_arr.shape],
            "dtype": str(np_arr.dtype),
            "sha256": digest,
        }
        array_info[attr] = entry
        overall.update(
            f"{attr}:{entry['shape']}:{entry['dtype']}:{digest}\n".encode("utf-8")
        )
    return {
        "name": name,
        "arrays": array_info,
        "sha256": overall.hexdigest(),
    }


def build_data_digest(
    archives: Sequence[Any],
    issue_counts: Mapping[str, int],
) -> Dict[str, Any]:
    """Build a combined path-free digest for loaded archives and issue sample counts."""
    archive_map: Dict[str, Dict[str, Any]] = {}
    for arch in archives:
        info = archive_digest(arch)
        archive_map[info["name"]] = info
    counts_clean = {str(k): int(v) for k, v in sorted(issue_counts.items())}
    combined = hashlib.sha256()
    for name in sorted(archive_map):
        combined.update(f"archive:{name}:{archive_map[name]['sha256']}\n".encode("utf-8"))
    for key, count in counts_clean.items():
        combined.update(f"issues:{key}:{count}\n".encode("utf-8"))
    return {
        "archives": archive_map,
        "issue_counts": counts_clean,
        "sha256": combined.hexdigest(),
    }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    _atomic_write_bytes(path, encoded)


def _atomic_save_torch(path: Path, obj: Any) -> None:
    th = _require_torch()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            th.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_save_npz(path: Path, arrays: Mapping[str, Any]) -> None:
    numpy = _require_numpy()
    clean: Dict[str, Any] = {}
    for key, value in arrays.items():
        arr = numpy.ascontiguousarray(value)
        if arr.dtype == object or arr.dtype.kind not in ("b", "i", "u", "f"):
            raise ValueError(f"Array {key!r} must have a numeric dtype, got {arr.dtype}")
        if arr.dtype.kind == "f" and not bool(numpy.isfinite(arr).all()):
            raise ValueError(f"Array {key!r} contains non-finite values")
        clean[key] = arr

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            numpy.savez(fh, **clean)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token!r}")


def _load_json_strict(path: Path) -> Any:
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )


def _ensure_empty_or_missing_dir(out_dir: Path) -> None:
    if out_dir.exists() or out_dir.is_symlink():
        if out_dir.is_symlink() or not out_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_dir.name}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory ({out_dir.name})"
            )


def _add_sensitive_path_variants(roots: List[str], path_obj: Path) -> None:
    try:
        resolved = path_obj.resolve()
        res_str = str(resolved)
        roots.append(res_str)
        roots.append(resolved.as_posix())
        roots.append(repr(res_str)[1:-1])
        roots.append(json.dumps(res_str)[1:-1])
    except OSError:
        pass
    raw = str(path_obj)
    if raw not in ("", ".", "..") and ("/" in raw or "\\" in raw):
        roots.append(raw)
        roots.append(raw.replace("\\", "/"))
        roots.append(repr(raw)[1:-1])
        roots.append(json.dumps(raw)[1:-1])


def _sanitize_error_message(message: str, sensitive_paths: Sequence[Optional[Path]] = ()) -> str:
    sanitized = str(message)
    roots: List[str] = []
    for item in sensitive_paths:
        if item is None:
            continue
        _add_sensitive_path_variants(roots, Path(item))
    for probe in (Path.home, Path.cwd, lambda: Path(tempfile.gettempdir())):
        try:
            _add_sensitive_path_variants(roots, probe())
        except Exception:
            pass
    for root_str in sorted({r for r in roots if len(r) > 1}, key=len, reverse=True):
        sanitized = sanitized.replace(root_str, "<path>")
    sanitized = _WIN_PATH_RE.sub("<path>", sanitized)
    sanitized = _UNIX_PATH_RE.sub("<path>", sanitized)
    if len(sanitized) > 1000:
        sanitized = sanitized[:997] + "..."
    return sanitized


def _record_failure(
    out_dir: Path,
    stage: str,
    model: str,
    seed: int,
    exc: BaseException,
    elapsed_sec: float,
    resumed: bool = False,
    sensitive_paths: Sequence[Optional[Path]] = (),
) -> None:
    failed_path = out_dir / "failed.json"
    attempts: List[Dict[str, Any]] = []
    if failed_path.is_file():
        try:
            existing = _load_json_strict(failed_path)
            if isinstance(existing, dict) and isinstance(existing.get("attempts"), list):
                attempts = list(existing["attempts"])
        except Exception:
            attempts = []
    attempts.append(
        {
            "attempt": len(attempts) + 1,
            "stage": str(stage),
            "model": str(model),
            "seed": int(seed),
            "resumed": bool(resumed),
            "error_type": type(exc).__name__,
            "message": _sanitize_error_message(str(exc), sensitive_paths=sensitive_paths),
            "elapsed_sec": float(elapsed_sec) if math.isfinite(elapsed_sec) else 0.0,
        }
    )
    payload = {
        "stage": str(stage),
        "model": str(model),
        "seed": int(seed),
        "attempts": attempts,
    }
    _atomic_write_json(failed_path, payload)


def _cpu_detach_tree(obj: Any) -> Any:
    th = _require_torch()
    if isinstance(obj, th.Tensor):
        return obj.detach().to(device="cpu").contiguous()
    if isinstance(obj, dict):
        return {k: _cpu_detach_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_detach_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_detach_tree(v) for v in obj)
    return obj


def _cpu_state_dict(model: Any) -> Dict[str, Any]:
    return {
        str(k): _cpu_detach_tree(v)
        for k, v in model.state_dict().items()
    }


def _cpu_optimizer_state_dict(optimizer: Any) -> Dict[str, Any]:
    return _cpu_detach_tree(optimizer.state_dict())


def count_parameters(model: Any) -> Tuple[int, int]:
    """Return (total_parameters, trainable_parameters)."""
    total = 0
    trainable = 0
    for param in model.parameters():
        n = int(param.numel())
        total += n
        if param.requires_grad:
            trainable += n
    return total, trainable


def apply_wet_mask(x: Any, wet: Any) -> Any:
    """Validate finiteness of x and apply channel-independent wet mask."""
    th = _require_torch()
    if x.ndim != 5:
        raise ValueError(f"Expected 5D input x [b,T,2,24,72], got shape {tuple(x.shape)}")
    if wet.ndim != 4:
        raise ValueError(f"Expected 4D wet mask [b,2,24,72], got shape {tuple(wet.shape)}")
    expected_wet = (x.shape[0], x.shape[2], x.shape[3], x.shape[4])
    if tuple(wet.shape) != expected_wet:
        raise ValueError(f"wet shape {tuple(wet.shape)} does not match x shape {tuple(x.shape)}")
    if not bool(th.isfinite(x).all().item()):
        raise ValueError("Input tensor x contains non-finite values")
    wet_bool = wet.to(dtype=th.bool)
    return x * wet_bool.unsqueeze(1).to(dtype=x.dtype)


def masked_mse_loss(pred: Any, target: Any, valid: Any) -> Any:
    """Compute MSE strictly over valid==True entries, rejecting empty or non-finite losses."""
    th = _require_torch()
    if pred.shape != target.shape or pred.shape != valid.shape:
        raise ValueError(
            f"Shape mismatch in masked_mse_loss: pred={tuple(pred.shape)}, "
            f"target={tuple(target.shape)}, valid={tuple(valid.shape)}"
        )
    if not bool(th.isfinite(pred).all().item()):
        raise ValueError("Model predictions contain non-finite values")
    valid_bool = valid.to(dtype=th.bool)
    count = int(valid_bool.sum().item())
    if count <= 0:
        raise ValueError("Batch contains no valid targets")
    target_valid = target[valid_bool]
    if not bool(th.isfinite(target_valid).all().item()):
        raise ValueError("Valid target entries contain non-finite values")
    diff = pred[valid_bool] - target_valid
    loss = (diff * diff).mean()
    if not bool(th.isfinite(loss).item()):
        raise ValueError(f"Non-finite masked MSE loss: {float(loss.item())}")
    return loss


def iter_epoch_batches(n_samples: int, batch_size: int, rng: Any) -> Iterator[Any]:
    """Yield shuffled 1D int64 index batches without replacement, retaining the final partial batch."""
    numpy = _require_numpy()
    if n_samples <= 0:
        raise ValueError(f"n_samples must be > 0, got {n_samples}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    perm = numpy.asarray(rng.permutation(n_samples), dtype=numpy.int64)
    for start in range(0, n_samples, batch_size):
        yield numpy.ascontiguousarray(perm[start : start + batch_size], dtype=numpy.int64)


def _batch_to_cpu_tensors(
    data_module: Any,
    archive: Any,
    issues: Any,
    indices: Any,
) -> Tuple[Any, Any, Any, Any, Any]:
    numpy = _require_numpy()
    th = _require_torch()
    cpu = th.device("cpu")
    idx = numpy.ascontiguousarray(indices, dtype=numpy.int64)
    if idx.ndim != 1:
        raise ValueError(f"Batch indices must be 1D int64, got shape {idx.shape}")
    x_np, month_np, wet_np, y_np, valid_np = data_module.batch(archive, issues, idx)
    x = th.as_tensor(numpy.ascontiguousarray(x_np, dtype=numpy.float32), dtype=th.float32, device=cpu)
    month = th.as_tensor(
        numpy.ascontiguousarray(month_np, dtype=numpy.int64), dtype=th.int64, device=cpu
    )
    wet = th.as_tensor(numpy.ascontiguousarray(wet_np, dtype=numpy.bool_), dtype=th.bool, device=cpu)
    y = th.as_tensor(numpy.ascontiguousarray(y_np, dtype=numpy.float32), dtype=th.float32, device=cpu)
    valid = th.as_tensor(
        numpy.ascontiguousarray(valid_np, dtype=numpy.bool_), dtype=th.bool, device=cpu
    )
    return x, month, wet, y, valid


def _train_step(
    model: Any,
    optimizer: Any,
    x: Any,
    month: Any,
    wet: Any,
    y: Any,
    valid: Any,
    grad_clip: float,
) -> float:
    th = _require_torch()
    masked_x = apply_wet_mask(x, wet)
    optimizer.zero_grad(set_to_none=True)
    pred = model(masked_x, month, wet)
    if pred.ndim != 2 or pred.shape[0] != masked_x.shape[0] or pred.shape[1] != N_LEADS:
        raise ValueError(
            f"Expected model output shape ({masked_x.shape[0]}, {N_LEADS}), "
            f"got {tuple(pred.shape)}"
        )
    loss = masked_mse_loss(pred, y, valid)
    loss.backward()
    th.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    optimizer.step()
    return float(loss.detach().item())


def evaluate_cube(
    model: Any,
    data_module: Any,
    archive: Any,
    issues: Any,
    batch_size: int,
) -> Any:
    """Run inference on validation issues and scatter predictions into [year, season, lead]."""
    numpy = _require_numpy()
    th = _require_torch()
    n_val = int(len(issues.origin))
    if n_val <= 0:
        raise ValueError("Validation issues cannot be empty")
    preds = numpy.empty((n_val, N_LEADS), dtype=numpy.float32)

    was_training = bool(model.training)
    rng_state = th.get_rng_state()
    try:
        model.eval()
        with th.inference_mode():
            for start in range(0, n_val, batch_size):
                end = min(start + batch_size, n_val)
                idx = numpy.arange(start, end, dtype=numpy.int64)
                x, month, wet, _, _ = _batch_to_cpu_tensors(data_module, archive, issues, idx)
                masked_x = apply_wet_mask(x, wet)
                out = model(masked_x, month, wet)
                if out.ndim != 2 or out.shape[0] != (end - start) or out.shape[1] != N_LEADS:
                    raise ValueError(
                        f"Expected eval output shape ({end - start}, {N_LEADS}), "
                        f"got {tuple(out.shape)}"
                    )
                if not bool(th.isfinite(out).all().item()):
                    raise ValueError("Non-finite validation predictions")
                preds[start:end] = out.detach().cpu().numpy().astype(numpy.float32, copy=False)
    finally:
        th.set_rng_state(rng_state)
        model.train(was_training)

    cube = numpy.ascontiguousarray(data_module.cube(issues, preds), dtype=numpy.float32)
    expected_years = int(issues.stop) - int(issues.first)
    if cube.shape != (expected_years, N_SEASONS, N_LEADS):
        raise ValueError(
            f"Expected validation cube shape ({expected_years}, {N_SEASONS}, {N_LEADS}), "
            f"got {cube.shape}"
        )
    if not bool(numpy.isfinite(cube).all()):
        raise ValueError("Validation prediction cube contains non-finite values")
    return cube


def equal_weight_cell_rmse(pred_cube: Any, truth_cube: Any) -> float:
    """Compute equal-weight mean of per-(season, lead) RMSE across all 264 cells."""
    numpy = _require_numpy()
    diff = numpy.asarray(pred_cube, dtype=numpy.float64) - numpy.asarray(
        truth_cube, dtype=numpy.float64
    )
    if diff.ndim != 3 or diff.shape[1:] != (N_SEASONS, N_LEADS):
        raise ValueError(f"Expected cube shape [year, 12, 22], got {diff.shape}")
    cell_rmse = numpy.sqrt(numpy.mean(diff * diff, axis=0))
    val = float(numpy.mean(cell_rmse))
    if not math.isfinite(val):
        raise ValueError("Computed non-finite dev RMSE")
    return val


def _log_progress(message: str) -> None:
    print(message, flush=True)


def _format_eta(elapsed_sec: float, done_units: int, total_units: int) -> float:
    if done_units <= 0 or total_units <= done_units:
        return 0.0
    rate = elapsed_sec / float(done_units)
    eta = rate * float(total_units - done_units)
    return eta if math.isfinite(eta) and eta >= 0.0 else 0.0


def _preflight_resume(
    out_dir: Path,
    model_name: str,
    seed: int,
    config: TrainConfig,
    code_digest: str,
) -> Dict[str, Any]:
    done_path = out_dir / "done.json"
    if done_path.exists() or done_path.is_symlink():
        raise FileExistsError(
            f"Refusing to resume already completed develop directory ({out_dir.name})"
        )
    meta_path = out_dir / "resume_meta.json"
    ckpt_path = out_dir / "resume_cmip5.pt"
    if not meta_path.is_file() or not ckpt_path.is_file():
        raise FileNotFoundError(
            "Cannot resume develop job: resume_meta.json or resume_cmip5.pt is missing"
        )
    meta = _load_json_strict(meta_path)
    if not isinstance(meta, dict):
        raise ValueError("resume_meta.json must contain a JSON object")
    if meta.get("stage") != "develop":
        raise ValueError(f"Resume stage mismatch: {meta.get('stage')!r}")
    if meta.get("model") != model_name:
        raise ValueError(f"Resume model mismatch: expected {model_name!r}, got {meta.get('model')!r}")
    if meta.get("seed") != int(seed) or isinstance(meta.get("seed"), bool):
        raise ValueError(f"Resume seed mismatch: expected {seed}, got {meta.get('seed')!r}")
    resumed_epoch = meta.get("epoch")
    if (
        not isinstance(resumed_epoch, int)
        or isinstance(resumed_epoch, bool)
        or not (1 <= resumed_epoch <= config.pre_epochs)
    ):
        raise ValueError(f"Invalid resumed epoch in resume_meta.json: {resumed_epoch!r}")
    if meta.get("config") != config.to_dict():
        raise ValueError("Resume training config does not match current config")
    if meta.get("code_digest") != code_digest:
        raise ValueError("Resume code_digest does not match current source code")
    return meta


def _validate_and_load_resume(
    out_dir: Path,
    model_name: str,
    seed: int,
    config: TrainConfig,
    code_digest: str,
    data_digest: Mapping[str, Any],
    preflight_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, Dict[str, str], float, Dict[str, Any]]:
    th = _require_torch()
    meta: Mapping[str, Any]
    if preflight_meta is None:
        meta = _preflight_resume(out_dir, model_name, seed, config, code_digest)
    else:
        meta = preflight_meta
    ckpt_path = out_dir / "resume_cmip5.pt"
    resumed_epoch = int(meta["epoch"])
    if meta.get("data_digest") != data_digest:
        raise ValueError("Resume data_digest does not match current dataset")

    expected_ckpt_sha = meta.get("resume_ckpt_sha256")
    if not _is_sha256_hex(expected_ckpt_sha):
        raise ValueError("Invalid resume_ckpt_sha256 in resume_meta.json")
    actual_ckpt_sha = sha256_file(ckpt_path)
    if actual_ckpt_sha != expected_ckpt_sha.lower():
        raise ValueError("resume_cmip5.pt SHA-256 mismatch")

    pre_sha = meta.get("pre_sha256")
    if not isinstance(pre_sha, dict):
        raise ValueError("resume_meta.json pre_sha256 must be a mapping")
    required_eps = [ep for ep in config.pre_checkpoints if ep <= resumed_epoch]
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
        if not _is_sha256_hex(expected):
            raise ValueError(f"Invalid SHA-256 for pre{ep:02d}.pt in resume_meta.json")
        pre_path = out_dir / f"pre{ep:02d}.pt"
        if not pre_path.is_file():
            raise FileNotFoundError(f"Missing pre-training checkpoint pre{ep:02d}.pt for resume")
        actual = sha256_file(pre_path)
        if actual != expected.lower():
            raise ValueError(f"pre{ep:02d}.pt SHA-256 mismatch during resume")
        verified_pre[key] = actual

    prior_cmip5_sec = meta.get("cmip5_sec")
    if (
        not isinstance(prior_cmip5_sec, (int, float))
        or isinstance(prior_cmip5_sec, bool)
        or not math.isfinite(float(prior_cmip5_sec))
        or float(prior_cmip5_sec) < 0.0
    ):
        raise ValueError(f"Invalid cmip5_sec in resume_meta.json: {prior_cmip5_sec!r}")

    ckpt_obj = th.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt_obj, dict) or "model" not in ckpt_obj or "optimizer" not in ckpt_obj:
        raise ValueError("resume_cmip5.pt must contain 'model' and 'optimizer' state dicts")

    return resumed_epoch, verified_pre, float(prior_cmip5_sec), ckpt_obj


def _normalize_rel_posix(raw_path: str) -> Optional[str]:
    cleaned = raw_path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.startswith("/"):
        return None
    posix = PurePosixPath(cleaned)
    if ".." in posix.parts:
        return None
    return posix.as_posix()


def _verify_file_digest(target: Path, expected: Any, label: str) -> None:
    if not _is_sha256_hex(expected):
        raise ValueError(f"Invalid SHA-256 value in selection.json for {label}")
    if not target.is_file():
        raise FileNotFoundError(f"Referenced artifact missing for {label}")
    actual = sha256_file(target)
    if actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {label}")


def _verify_digest_equal(actual: str, expected: Any, label: str) -> None:
    if not _is_sha256_hex(expected):
        raise ValueError(f"Invalid SHA-256 value in selection.json for {label}")
    if actual.lower() != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {label}")


def _verify_seed_digest_mapping(
    mapping: Mapping[str, Any],
    root: Path,
    dev_dir: Path,
    dev_prefix: str,
    dev_npz_sha256: str,
    dev_done_sha256: str,
    selected_pre_sha256: str,
    pre_sha_map: Mapping[str, str],
) -> None:
    for key, val in mapping.items():
        key_str = str(key)
        pre_match = _PRE_KEY_RE.match(key_str)
        if key_str in ("dev.npz", "dev_npz", "npz", "dev_npz_sha256", "npz_sha256", "sha256"):
            _verify_digest_equal(dev_npz_sha256, val, f"selection[{key_str}]")
        elif key_str in (
            "done.json",
            "done_json",
            "dev_done_json",
            "done",
            "dev_done",
            "done_sha256",
            "dev_done_sha256",
        ):
            _verify_digest_equal(dev_done_sha256, val, f"selection[{key_str}]")
        elif key_str in (
            "pre",
            "selected_pre",
            "pre_pt",
            "checkpoint_sha256",
            "selected_pre_sha256",
        ):
            _verify_digest_equal(selected_pre_sha256, val, f"selection[{key_str}]")
        elif pre_match is not None:
            ep_int = int(pre_match.group(1))
            _verify_file_digest(
                dev_dir / f"pre{ep_int:02d}.pt",
                val,
                f"selection[{key_str}]",
            )
        elif key_str == "pre_sha256":
            if isinstance(val, str):
                _verify_digest_equal(selected_pre_sha256, val, "selection[pre_sha256]")
            elif isinstance(val, dict):
                for ep_key, ep_digest in val.items():
                    ep_str = str(ep_key)
                    if ep_str in pre_sha_map:
                        _verify_digest_equal(
                            pre_sha_map[ep_str],
                            ep_digest,
                            f"selection[pre_sha256][{ep_str}]",
                        )
                    else:
                        ep_int = int(ep_str)
                        _verify_file_digest(
                            dev_dir / f"pre{ep_int:02d}.pt",
                            ep_digest,
                            f"selection[pre_sha256][{ep_str}]",
                        )
            else:
                raise ValueError("Invalid pre_sha256 entry in selection.json")
        else:
            norm = _normalize_rel_posix(key_str)
            if norm is not None and norm.startswith(dev_prefix):
                digest = val["sha256"] if isinstance(val, dict) and "sha256" in val else val
                _verify_file_digest(root.joinpath(*norm.split("/")), digest, f"selection[{norm}]")
            elif (
                norm is not None
                and "/" not in norm
                and (norm.endswith(".pt") or norm.endswith(".npz") or norm.endswith(".json"))
            ):
                digest = val["sha256"] if isinstance(val, dict) and "sha256" in val else val
                _verify_file_digest(dev_dir / norm, digest, f"selection[{norm}]")


def _inspect_digest_container(
    container: Any,
    root: Path,
    dev_dir: Path,
    model_name: str,
    seed: int,
    dev_npz_sha256: str,
    dev_done_sha256: str,
    selected_pre_sha256: str,
    pre_sha_map: Mapping[str, str],
    bare_seed_target: str = "dev_npz",
) -> None:
    seed_str = str(int(seed))
    dev_prefix = f"dev/{model_name}/{seed_str}/"
    bare_expected = {
        "dev_npz": dev_npz_sha256,
        "dev_done": dev_done_sha256,
        "selected_pre": selected_pre_sha256,
    }[bare_seed_target]

    if isinstance(container, list):
        for item in container:
            if not isinstance(item, dict):
                continue
            raw_path = item.get("path") or item.get("file") or item.get("relpath")
            if not isinstance(raw_path, str):
                continue
            norm = _normalize_rel_posix(raw_path)
            if norm is not None and norm.startswith(dev_prefix):
                _verify_file_digest(
                    root.joinpath(*norm.split("/")),
                    item.get("sha256"),
                    f"selection.files[{norm}]",
                )
        return

    if not isinstance(container, dict):
        return

    if "dev" in container and isinstance(container["dev"], dict):
        _inspect_digest_container(
            container["dev"],
            root,
            dev_dir,
            model_name,
            seed,
            dev_npz_sha256,
            dev_done_sha256,
            selected_pre_sha256,
            pre_sha_map,
            bare_seed_target=bare_seed_target,
        )

    for key, val in container.items():
        key_str = str(key)
        norm = _normalize_rel_posix(key_str)
        if norm is not None and norm.startswith(dev_prefix):
            digest = val["sha256"] if isinstance(val, dict) and "sha256" in val else val
            _verify_file_digest(root.joinpath(*norm.split("/")), digest, f"selection[{norm}]")

    if model_name in container and isinstance(container[model_name], dict):
        model_sub = container[model_name]
        for key, val in model_sub.items():
            key_str = str(key)
            norm = _normalize_rel_posix(key_str)
            if norm is not None and norm.startswith(dev_prefix):
                digest = val["sha256"] if isinstance(val, dict) and "sha256" in val else val
                _verify_file_digest(root.joinpath(*norm.split("/")), digest, f"selection[{norm}]")
        if seed_str in model_sub:
            seed_val = model_sub[seed_str]
            if isinstance(seed_val, str):
                _verify_digest_equal(
                    bare_expected, seed_val, f"selection[{model_name}][{seed_str}]"
                )
            elif isinstance(seed_val, dict):
                _verify_seed_digest_mapping(
                    seed_val,
                    root,
                    dev_dir,
                    dev_prefix,
                    dev_npz_sha256,
                    dev_done_sha256,
                    selected_pre_sha256,
                    pre_sha_map,
                )
            else:
                raise ValueError(f"Unsupported digest entry for {model_name}/{seed_str}")


def _validate_refit_prerequisites(
    root: Path,
    model_name: str,
    seed: int,
    config: TrainConfig,
) -> Dict[str, Any]:
    selection_path = root / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError("RUN/selection.json is missing")
    selection_sha256 = sha256_file(selection_path)
    selection = _load_json_strict(selection_path)
    if not isinstance(selection, dict):
        raise ValueError("selection.json must contain a JSON object")

    primary = selection.get("primary")
    if primary not in PRIMARY_CANDIDATES:
        raise ValueError(f"selection.json primary must be in {PRIMARY_CANDIDATES}, got {primary!r}")
    static_required = selection.get("static_required")
    if not isinstance(static_required, bool):
        raise ValueError(f"selection.json static_required must be bool, got {static_required!r}")
    if model_name == "S" and not static_required:
        raise ValueError("Model S cannot be refit when static_required is False")

    chosen = selection.get("chosen")
    if not isinstance(chosen, dict) or model_name not in chosen:
        raise ValueError(f"selection.json chosen is missing entry for model {model_name!r}")
    model_choice = chosen[model_name]
    if not isinstance(model_choice, dict):
        raise ValueError(f"selection.json chosen[{model_name!r}] must be an object")

    epoch = model_choice.get("epoch")
    step = model_choice.get("step")
    rmse = model_choice.get("rmse")
    if (
        not isinstance(epoch, int)
        or isinstance(epoch, bool)
        or epoch not in config.pre_checkpoints
    ):
        raise ValueError(
            f"Invalid chosen epoch for {model_name!r}: {epoch!r}, "
            f"expected one of {config.pre_checkpoints}"
        )
    if not isinstance(step, int) or isinstance(step, bool) or step not in config.ft_steps:
        raise ValueError(
            f"Invalid chosen step for {model_name!r}: {step!r}, "
            f"expected one of {config.ft_steps}"
        )
    if (
        not isinstance(rmse, (int, float))
        or isinstance(rmse, bool)
        or not math.isfinite(float(rmse))
        or float(rmse) < 0.0
    ):
        raise ValueError(f"Invalid chosen rmse for {model_name!r}: {rmse!r}")

    dev_dir = root / "dev" / model_name / str(int(seed))
    dev_done_path = dev_dir / "done.json"
    dev_npz_path = dev_dir / "dev.npz"
    if not dev_done_path.is_file():
        raise FileNotFoundError(f"Missing development manifest dev/{model_name}/{seed}/done.json")
    if not dev_npz_path.is_file():
        raise FileNotFoundError(f"Missing development predictions dev/{model_name}/{seed}/dev.npz")

    dev_done_sha256 = sha256_file(dev_done_path)
    dev_done = _load_json_strict(dev_done_path)
    if not isinstance(dev_done, dict):
        raise ValueError("Development done.json must contain a JSON object")
    if "stage" in dev_done and dev_done["stage"] != "develop":
        raise ValueError(f"Unexpected development stage in done.json: {dev_done.get('stage')!r}")
    if dev_done.get("model") != model_name:
        raise ValueError(
            f"Development done.json model mismatch: expected {model_name!r}, "
            f"got {dev_done.get('model')!r}"
        )
    if dev_done.get("seed") != int(seed) or isinstance(dev_done.get("seed"), bool):
        raise ValueError(
            f"Development done.json seed mismatch: expected {seed}, got {dev_done.get('seed')!r}"
        )
    if isinstance(dev_done.get("config"), dict) and "months" in dev_done["config"]:
        if dev_done["config"]["months"] != config.months:
            raise ValueError(
                f"Development months mismatch: expected {config.months}, "
                f"got {dev_done['config']['months']!r}"
            )

    dev_npz_sha256 = sha256_file(dev_npz_path)
    _verify_digest_equal(dev_npz_sha256, dev_done.get("sha256"), "dev/done.json[sha256]")

    pre_sha_raw = dev_done.get("pre_sha256")
    if not isinstance(pre_sha_raw, dict) or not pre_sha_raw:
        raise ValueError("Development done.json is missing valid pre_sha256 mapping")
    verified_pre_map: Dict[str, str] = {}
    for ep_key, expected_digest in pre_sha_raw.items():
        try:
            ep_int = int(ep_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid epoch key in dev done.json pre_sha256: {ep_key!r}") from exc
        if ep_int < 1:
            raise ValueError(f"Invalid epoch key in dev done.json pre_sha256: {ep_key!r}")
        ckpt_path = dev_dir / f"pre{ep_int:02d}.pt"
        _verify_file_digest(ckpt_path, expected_digest, f"dev/{model_name}/{seed}/pre{ep_int:02d}.pt")
        verified_pre_map[str(ep_int)] = str(expected_digest).lower()

    if str(epoch) not in verified_pre_map:
        raise ValueError(f"Selected epoch {epoch} is absent from development pre_sha256")
    selected_pre_path = dev_dir / f"pre{epoch:02d}.pt"
    selected_pre_sha256 = verified_pre_map[str(epoch)]

    seed_str = str(int(seed))
    dev_prefix = f"dev/{model_name}/{seed_str}/"

    for container_key, bare_target in (
        ("digests", "dev_npz"),
        ("dev_digests", "dev_npz"),
        ("files", "dev_npz"),
        ("sha256", "dev_npz"),
        ("artifacts", "dev_npz"),
        ("dev_done_sha256", "dev_done"),
        ("done_digests", "dev_done"),
        ("pre_sha256", "selected_pre"),
        ("pre_digests", "selected_pre"),
    ):
        if container_key in selection:
            _inspect_digest_container(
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

    for sub_key in ("digests", "dev_digests", "files", "seed_digests", "seeds", "pre_sha256"):
        if sub_key not in model_choice:
            continue
        sub_val = model_choice[sub_key]
        if sub_key == "pre_sha256" and isinstance(sub_val, dict):
            if seed_str in sub_val:
                entry = sub_val[seed_str]
                if isinstance(entry, str):
                    _verify_digest_equal(
                        selected_pre_sha256, entry, f"selection.chosen[{model_name}].pre_sha256[{seed_str}]"
                    )
                elif isinstance(entry, dict):
                    _verify_seed_digest_mapping(
                        entry,
                        root,
                        dev_dir,
                        dev_prefix,
                        dev_npz_sha256,
                        dev_done_sha256,
                        selected_pre_sha256,
                        verified_pre_map,
                    )
            continue
        if isinstance(sub_val, dict) and seed_str in sub_val:
            entry = sub_val[seed_str]
            if isinstance(entry, str):
                _verify_digest_equal(
                    dev_npz_sha256, entry, f"selection.chosen[{model_name}].{sub_key}[{seed_str}]"
                )
            elif isinstance(entry, dict):
                _verify_seed_digest_mapping(
                    entry,
                    root,
                    dev_dir,
                    dev_prefix,
                    dev_npz_sha256,
                    dev_done_sha256,
                    selected_pre_sha256,
                    verified_pre_map,
                )
        else:
            _inspect_digest_container(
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

    return {
        "epoch": int(epoch),
        "step": int(step),
        "selection_sha256": selection_sha256,
        "dev_done_sha256": dev_done_sha256,
        "dev_npz_sha256": dev_npz_sha256,
        "selected_pre_path": selected_pre_path,
        "selected_pre_sha256": selected_pre_sha256,
    }


def _validate_model_and_seed(model_name: str, seed: int, require_official_seed: bool = True) -> None:
    if model_name not in VALID_MODELS:
        raise ValueError(f"Unsupported model {model_name!r}; expected one of {VALID_MODELS}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an int, got {seed!r}")
    if require_official_seed and seed not in VALID_SEEDS:
        raise ValueError(f"seed must be in {VALID_SEEDS[0]}..{VALID_SEEDS[-1]}, got {seed}")


def run_develop(
    model_name: str,
    seed: int,
    data: Path,
    root: Path,
    threads: int = DEFAULT_THREADS,
    months: int = DEFAULT_MONTHS,
    resume: bool = False,
    config: Optional[TrainConfig] = None,
    data_module: Optional[Any] = None,
    model_builder: Optional[Callable[..., Any]] = None,
    stop_after_epoch: Optional[int] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run CMIP5 pre-training and SODA development fine-tuning/validation."""
    numpy = _require_numpy()
    th = _require_torch()
    _validate_model_and_seed(model_name, seed, require_official_seed=True)
    cfg = TrainConfig(months=months) if config is None else config
    cfg.validate()
    if stop_after_epoch is not None:
        if (
            not isinstance(stop_after_epoch, int)
            or isinstance(stop_after_epoch, bool)
            or not (1 <= stop_after_epoch <= cfg.pre_epochs)
        ):
            raise ValueError(
                f"stop_after_epoch must be in 1..{cfg.pre_epochs}, got {stop_after_epoch!r}"
            )
    configure_cpu(threads)

    data_path = Path(data)
    root_path = Path(root)
    out_dir = root_path / "dev" / model_name / str(int(seed))

    code_sha256, code_digest = code_source_digests(repo_root=repo_root)

    preflight_meta: Optional[Dict[str, Any]] = None
    if resume:
        preflight_meta = _preflight_resume(
            out_dir=out_dir,
            model_name=model_name,
            seed=seed,
            config=cfg,
            code_digest=code_digest,
        )
    else:
        _ensure_empty_or_missing_dir(out_dir)

    dmod = _load_data_module(data_module)
    builder = _load_model_builder(model_builder)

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

    data_digest = build_data_digest(
        (cmip5, soda),
        issue_counts={
            "cmip5_train": n_cmip5,
            "soda_dev_train": n_soda_train,
            "soda_dev_val": n_soda_val,
        },
    )

    truth = numpy.ascontiguousarray(dmod.cube(soda_val_issues, soda_val_issues.y), dtype=numpy.float32)
    expected_val_years = cfg.soda_dev_val_range[1] - cfg.soda_dev_val_range[0]
    if truth.shape != (expected_val_years, N_SEASONS, N_LEADS):
        raise ValueError(
            f"Expected SODA validation truth shape ({expected_val_years}, {N_SEASONS}, {N_LEADS}), "
            f"got {truth.shape}"
        )
    if not bool(numpy.isfinite(truth).all()):
        raise ValueError("SODA validation truth cube contains non-finite values")

    cpu = th.device("cpu")
    th.manual_seed(int(seed))
    model = builder(model_name, months=cfg.months)
    model.to(cpu)
    params_total, params_trainable = count_parameters(model)
    optimizer = th.optim.AdamW(
        model.parameters(),
        lr=float(cfg.pre_lr),
        weight_decay=float(cfg.weight_decay),
    )

    if resume:
        resumed_epoch, pre_sha256, prior_cmip5_sec, resume_ckpt = _validate_and_load_resume(
            out_dir=out_dir,
            model_name=model_name,
            seed=seed,
            config=cfg,
            code_digest=code_digest,
            data_digest=data_digest,
            preflight_meta=preflight_meta,
        )
        model.load_state_dict(resume_ckpt["model"], strict=True)
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        start_epoch = resumed_epoch + 1
    else:
        pre_sha256 = {}
        prior_cmip5_sec = 0.0
        start_epoch = 1

    wall_t0 = time.perf_counter()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)

        cmip5_t0 = time.perf_counter()
        batches_per_epoch = (n_cmip5 + cfg.batch_size - 1) // cfg.batch_size
        remaining_epochs = max(0, cfg.pre_epochs - start_epoch + 1)
        session_total_updates = remaining_epochs * batches_per_epoch
        total_updates = (start_epoch - 1) * batches_per_epoch
        session_updates = 0
        total_examples = (start_epoch - 1) * n_cmip5
        session_examples = 0

        for epoch in range(start_epoch, cfg.pre_epochs + 1):
            model.train()
            shuffle_rng = numpy.random.default_rng(derive_seed(seed, "cmip5_shuffle", epoch))
            th.manual_seed(derive_torch_seed(seed, "cmip5_torch", epoch))

            epoch_loss_sum = 0.0
            epoch_batches = 0
            for batch_idx, idx in enumerate(
                iter_epoch_batches(n_cmip5, cfg.batch_size, shuffle_rng), start=1
            ):
                x, month, wet, y, valid = _batch_to_cpu_tensors(dmod, cmip5, cmip5_issues, idx)
                loss_val = _train_step(model, optimizer, x, month, wet, y, valid, cfg.grad_clip)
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
                    eta_s = _format_eta(cmip5_session_elapsed, session_updates, session_total_updates)
                    _log_progress(
                        f"stage=develop phase=cmip5 model={model_name} seed={seed} "
                        f"epoch={epoch}/{cfg.pre_epochs} batch={batch_idx}/{batches_per_epoch} "
                        f"updates={total_updates} examples={total_examples} "
                        f"loss={mean_loss:.6f} examples_s={ex_per_s:.2f} "
                        f"wall_s={wall_s:.2f} eta_s={eta_s:.2f}"
                    )

            if epoch in cfg.pre_checkpoints:
                pre_path = out_dir / f"pre{epoch:02d}.pt"
                _atomic_save_torch(pre_path, _cpu_state_dict(model))
                pre_sha256[str(epoch)] = sha256_file(pre_path)

            cmip5_sec_now = prior_cmip5_sec + (time.perf_counter() - cmip5_t0)
            resume_ckpt_path = out_dir / "resume_cmip5.pt"
            _atomic_save_torch(
                resume_ckpt_path,
                {
                    "model": _cpu_state_dict(model),
                    "optimizer": _cpu_optimizer_state_dict(optimizer),
                },
            )
            resume_meta = {
                "stage": "develop",
                "model": model_name,
                "seed": int(seed),
                "epoch": int(epoch),
                "config": cfg.to_dict(),
                "code_digest": code_digest,
                "data_digest": data_digest,
                "pre_sha256": dict(pre_sha256),
                "resume_ckpt_sha256": sha256_file(resume_ckpt_path),
                "cmip5_sec": float(cmip5_sec_now),
            }
            _atomic_write_json(out_dir / "resume_meta.json", resume_meta)

            if stop_after_epoch is not None and epoch == stop_after_epoch:
                raise ResumeStop(f"Stopped after CMIP5 epoch {epoch}")

        cmip5_sec = prior_cmip5_sec + (time.perf_counter() - cmip5_t0)

        soda_t0 = time.perf_counter()
        pred = numpy.empty(
            (len(cfg.pre_checkpoints), len(cfg.ft_steps), expected_val_years, N_SEASONS, N_LEADS),
            dtype=numpy.float32,
        )
        step_to_idx = {int(st): i for i, st in enumerate(cfg.ft_steps)}
        max_ft_step = int(cfg.ft_steps[-1])
        dev_rmse: Dict[str, Dict[str, float]] = {}

        for ckpt_idx, ckpt_epoch in enumerate(cfg.pre_checkpoints):
            pre_path = out_dir / f"pre{ckpt_epoch:02d}.pt"
            th.manual_seed(int(seed))
            ft_model = builder(model_name, months=cfg.months)
            ft_model.to(cpu)
            ckpt_state = th.load(pre_path, map_location="cpu", weights_only=True)
            ft_model.load_state_dict(ckpt_state, strict=True)
            ft_optimizer = th.optim.AdamW(
                ft_model.parameters(),
                lr=float(cfg.ft_lr),
                weight_decay=float(cfg.weight_decay),
            )

            ep_key = str(ckpt_epoch)
            dev_rmse[ep_key] = {}

            if 0 in step_to_idx:
                val_cube0 = evaluate_cube(ft_model, dmod, soda, soda_val_issues, cfg.batch_size)
                pred[ckpt_idx, step_to_idx[0]] = val_cube0
                rmse0 = equal_weight_cell_rmse(val_cube0, truth)
                dev_rmse[ep_key]["0"] = rmse0
                _log_progress(
                    f"stage=develop phase=soda model={model_name} seed={seed} "
                    f"pre_epoch={ckpt_epoch} updates=0/{max_ft_step} examples=0 "
                    f"loss=0.000000 val_rmse={rmse0:.6f} examples_s=0.00 "
                    f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s=0.00"
                )

            if max_ft_step > 0:
                ft_model.train()
                th.manual_seed(derive_torch_seed(seed, "soda_torch"))
                cum_steps = 0
                soda_epoch = 0
                ft_examples = 0
                ft_loss_sum = 0.0
                ft_loss_count = 0
                ckpt_t0 = time.perf_counter()

                while cum_steps < max_ft_step:
                    soda_epoch += 1
                    soda_rng = numpy.random.default_rng(
                        derive_seed(seed, "soda_shuffle", soda_epoch)
                    )
                    for idx in iter_epoch_batches(n_soda_train, cfg.batch_size, soda_rng):
                        ft_model.train()
                        x, month, wet, y, valid = _batch_to_cpu_tensors(
                            dmod, soda, soda_train_issues, idx
                        )
                        loss_val = _train_step(
                            ft_model, ft_optimizer, x, month, wet, y, valid, cfg.grad_clip
                        )
                        cum_steps += 1
                        ft_examples += int(len(idx))
                        ft_loss_sum += loss_val
                        ft_loss_count += 1

                        is_ckpt_step = cum_steps in step_to_idx
                        if is_ckpt_step:
                            val_cube = evaluate_cube(
                                ft_model, dmod, soda, soda_val_issues, cfg.batch_size
                            )
                            pred[ckpt_idx, step_to_idx[cum_steps]] = val_cube
                            val_rmse = equal_weight_cell_rmse(val_cube, truth)
                            dev_rmse[ep_key][str(cum_steps)] = val_rmse
                            ft_model.train()
                            ckpt_elapsed = max(time.perf_counter() - ckpt_t0, 1e-9)
                            eta_s = _format_eta(ckpt_elapsed, cum_steps, max_ft_step)
                            _log_progress(
                                f"stage=develop phase=soda model={model_name} seed={seed} "
                                f"pre_epoch={ckpt_epoch} updates={cum_steps}/{max_ft_step} "
                                f"examples={ft_examples} loss={ft_loss_sum / ft_loss_count:.6f} "
                                f"val_rmse={val_rmse:.6f} "
                                f"examples_s={ft_examples / ckpt_elapsed:.2f} "
                                f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s={eta_s:.2f}"
                            )
                        elif cum_steps % cfg.log_interval == 0:
                            ckpt_elapsed = max(time.perf_counter() - ckpt_t0, 1e-9)
                            eta_s = _format_eta(ckpt_elapsed, cum_steps, max_ft_step)
                            _log_progress(
                                f"stage=develop phase=soda model={model_name} seed={seed} "
                                f"pre_epoch={ckpt_epoch} updates={cum_steps}/{max_ft_step} "
                                f"examples={ft_examples} loss={ft_loss_sum / ft_loss_count:.6f} "
                                f"examples_s={ft_examples / ckpt_elapsed:.2f} "
                                f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s={eta_s:.2f}"
                            )

                        if cum_steps >= max_ft_step:
                            break

        soda_sec = time.perf_counter() - soda_t0

        dev_npz_path = out_dir / "dev.npz"
        _atomic_save_npz(dev_npz_path, {"pred": pred, "truth": truth})
        dev_npz_sha256 = sha256_file(dev_npz_path)

        elapsed_sec = prior_cmip5_sec + (time.perf_counter() - wall_t0)
        done_payload: Dict[str, Any] = {
            "stage": "develop",
            "model": model_name,
            "seed": int(seed),
            "sha256": dev_npz_sha256,
            "pre_sha256": {str(ep): pre_sha256[str(ep)] for ep in cfg.pre_checkpoints},
            "config": cfg.to_dict(),
            "threads": int(threads),
            "resumed": bool(resume),
            "code_sha256": code_sha256,
            "code_digest": code_digest,
            "data_digest": data_digest,
            "params_total": int(params_total),
            "params_trainable": int(params_trainable),
            "elapsed_sec": float(elapsed_sec),
            "cmip5_sec": float(cmip5_sec),
            "soda_sec": float(soda_sec),
            "pred_shape": [int(d) for d in pred.shape],
            "truth_shape": [int(d) for d in truth.shape],
            "dev_rmse": dev_rmse,
        }
        _atomic_write_json(out_dir / "done.json", done_payload)

        for cleanup_name in ("resume_cmip5.pt", "resume_meta.json"):
            cleanup_path = out_dir / cleanup_name
            if cleanup_path.exists():
                try:
                    cleanup_path.unlink()
                except OSError:
                    pass

        return done_payload
    except Exception as exc:
        _record_failure(
            out_dir=out_dir,
            stage="develop",
            model=model_name,
            seed=seed,
            exc=exc,
            elapsed_sec=time.perf_counter() - wall_t0,
            resumed=resume,
            sensitive_paths=(data_path, root_path, repo_root),
        )
        raise


def run_refit(
    model_name: str,
    seed: int,
    data: Path,
    root: Path,
    threads: int = DEFAULT_THREADS,
    months: int = DEFAULT_MONTHS,
    config: Optional[TrainConfig] = None,
    data_module: Optional[Any] = None,
    model_builder: Optional[Callable[..., Any]] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load selected CMIP5 checkpoint and refit on full SODA [2, 100) for locked update count."""
    numpy = _require_numpy()
    th = _require_torch()
    _validate_model_and_seed(model_name, seed, require_official_seed=True)
    cfg = TrainConfig(months=months) if config is None else config
    cfg.validate()
    configure_cpu(threads)

    data_path = Path(data)
    root_path = Path(root)
    out_dir = root_path / "refit" / model_name / str(int(seed))
    _ensure_empty_or_missing_dir(out_dir)

    dmod = _load_data_module(data_module)
    builder = _load_model_builder(model_builder)
    code_sha256, code_digest = code_source_digests(repo_root=repo_root)

    prereq = _validate_refit_prerequisites(
        root=root_path,
        model_name=model_name,
        seed=seed,
        config=cfg,
    )
    selected_epoch = int(prereq["epoch"])
    target_step = int(prereq["step"])
    selected_pre_path = Path(prereq["selected_pre_path"])

    wall_t0 = time.perf_counter()
    try:
        soda = dmod.load_archive(data_path, "SODA")
        soda_issues = dmod.make_issues(
            soda, cfg.soda_refit_range[0], cfg.soda_refit_range[1], months=cfg.months
        )
        n_soda = int(len(soda_issues.origin))
        if n_soda <= 0:
            raise ValueError(f"Empty SODA refit issues: {n_soda}")

        data_digest = build_data_digest(
            (soda,),
            issue_counts={"soda_refit": n_soda},
        )

        cpu = th.device("cpu")
        th.manual_seed(int(seed))
        model = builder(model_name, months=cfg.months)
        model.to(cpu)
        params_total, params_trainable = count_parameters(model)

        ckpt_state = th.load(selected_pre_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt_state, strict=True)

        optimizer = th.optim.AdamW(
            model.parameters(),
            lr=float(cfg.ft_lr),
            weight_decay=float(cfg.weight_decay),
        )

        out_dir.mkdir(parents=True, exist_ok=True)

        if target_step == 0:
            _log_progress(
                f"stage=refit model={model_name} seed={seed} pre_epoch={selected_epoch} "
                f"updates=0/0 examples=0 loss=0.000000 examples_s=0.00 "
                f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s=0.00"
            )
        else:
            model.train()
            th.manual_seed(derive_torch_seed(seed, "soda_torch"))
            cum_steps = 0
            soda_epoch = 0
            total_examples = 0
            loss_sum = 0.0
            loss_count = 0
            refit_t0 = time.perf_counter()

            while cum_steps < target_step:
                soda_epoch += 1
                soda_rng = numpy.random.default_rng(derive_seed(seed, "soda_shuffle", soda_epoch))
                for idx in iter_epoch_batches(n_soda, cfg.batch_size, soda_rng):
                    x, month, wet, y, valid = _batch_to_cpu_tensors(dmod, soda, soda_issues, idx)
                    loss_val = _train_step(
                        model, optimizer, x, month, wet, y, valid, cfg.grad_clip
                    )
                    cum_steps += 1
                    total_examples += int(len(idx))
                    loss_sum += loss_val
                    loss_count += 1

                    if cum_steps % cfg.log_interval == 0 or cum_steps == target_step:
                        elapsed_fit = max(time.perf_counter() - refit_t0, 1e-9)
                        eta_s = _format_eta(elapsed_fit, cum_steps, target_step)
                        _log_progress(
                            f"stage=refit model={model_name} seed={seed} "
                            f"pre_epoch={selected_epoch} updates={cum_steps}/{target_step} "
                            f"examples={total_examples} loss={loss_sum / loss_count:.6f} "
                            f"examples_s={total_examples / elapsed_fit:.2f} "
                            f"wall_s={time.perf_counter() - wall_t0:.2f} eta_s={eta_s:.2f}"
                        )

                    if cum_steps >= target_step:
                        break

        model_path = out_dir / "model.pt"
        _atomic_save_torch(model_path, _cpu_state_dict(model))
        model_sha256 = sha256_file(model_path)

        elapsed_sec = time.perf_counter() - wall_t0
        done_payload: Dict[str, Any] = {
            "stage": "refit",
            "model": model_name,
            "seed": int(seed),
            "epoch": selected_epoch,
            "step": target_step,
            "sha256": model_sha256,
            "pre_sha256": str(prereq["selected_pre_sha256"]),
            "selection_sha256": str(prereq["selection_sha256"]),
            "dev_done_sha256": str(prereq["dev_done_sha256"]),
            "dev_npz_sha256": str(prereq["dev_npz_sha256"]),
            "config": cfg.to_dict(),
            "threads": int(threads),
            "code_sha256": code_sha256,
            "code_digest": code_digest,
            "data_digest": data_digest,
            "params_total": int(params_total),
            "params_trainable": int(params_trainable),
            "elapsed_sec": float(elapsed_sec),
        }
        _atomic_write_json(out_dir / "done.json", done_payload)
        return done_payload
    except Exception as exc:
        _record_failure(
            out_dir=out_dir,
            stage="refit",
            model=model_name,
            seed=seed,
            exc=exc,
            elapsed_sec=time.perf_counter() - wall_t0,
            resumed=False,
            sensitive_paths=(data_path, root_path, repo_root),
        )
        raise


def run_bench(
    model_name: str,
    seed: int = 42,
    threads: int = DEFAULT_THREADS,
    months: int = DEFAULT_MONTHS,
    bench_steps: int = DEFAULT_BENCH_STEPS,
    config: Optional[TrainConfig] = None,
    model_builder: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Benchmark CPU throughput and memory on synthetic data without reading any archive."""
    th = _require_torch()
    _validate_model_and_seed(model_name, seed, require_official_seed=False)
    if not isinstance(bench_steps, int) or isinstance(bench_steps, bool) or bench_steps < 1:
        raise ValueError(f"bench_steps must be an integer >= 1, got {bench_steps!r}")
    cfg = TrainConfig(months=months) if config is None else config
    cfg.validate()
    configure_cpu(threads)

    builder = _load_model_builder(model_builder)
    cpu = th.device("cpu")
    th.manual_seed(int(seed))
    model = builder(model_name, months=cfg.months)
    model.to(cpu)
    model.train()
    params_total, params_trainable = count_parameters(model)

    optimizer = th.optim.AdamW(
        model.parameters(),
        lr=float(cfg.pre_lr),
        weight_decay=float(cfg.weight_decay),
    )

    gen = th.Generator(device="cpu")
    gen.manual_seed(derive_torch_seed(seed, "bench_data"))
    batch_size = int(cfg.batch_size)
    raw_x = th.randn(
        (batch_size, cfg.months, GRID_CHANNELS, GRID_LAT, GRID_LON),
        dtype=th.float32,
        generator=gen,
        device=cpu,
    )
    month = th.randint(0, N_SEASONS, (batch_size,), dtype=th.int64, generator=gen, device=cpu)
    wet = th.ones((batch_size, GRID_CHANNELS, GRID_LAT, GRID_LON), dtype=th.bool, device=cpu)
    wet[:, 0, 0, :8] = False
    wet[:, 1, -1, -8:] = False
    y = th.randn((batch_size, N_LEADS), dtype=th.float32, generator=gen, device=cpu)
    valid = th.ones((batch_size, N_LEADS), dtype=th.bool, device=cpu)

    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(bench_steps):
        last_loss = _train_step(model, optimizer, raw_x, month, wet, y, valid, cfg.grad_clip)
    wall_sec = max(time.perf_counter() - t0, 1e-9)

    examples = int(batch_size * bench_steps)
    result: Dict[str, Any] = {
        "stage": "bench",
        "model": model_name,
        "seed": int(seed),
        "months": int(cfg.months),
        "threads": int(threads),
        "batch_size": batch_size,
        "bench_steps": int(bench_steps),
        "params_total": int(params_total),
        "params_trainable": int(params_trainable),
        "examples": examples,
        "wall_sec": float(wall_sec),
        "sec_per_step": float(wall_sec / float(bench_steps)),
        "steps_per_sec": float(bench_steps / wall_sec),
        "examples_per_sec": float(examples / wall_sec),
        "peak_rss_mb": get_peak_rss_mb(),
        "last_loss": float(last_loss),
    }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean.train",
        description="Ocean-only Niño3.4 CPU training, refit, and benchmark entrypoint.",
    )
    parser.add_argument("--stage", required=True, choices=VALID_STAGES)
    parser.add_argument("--model", required=True, choices=VALID_MODELS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--bench-steps", type=int, default=DEFAULT_BENCH_STEPS)
    parser.add_argument("--months", type=int, default=DEFAULT_MONTHS)
    parser.add_argument("--resume", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage: {args.stage!r}")
    if args.model not in VALID_MODELS:
        raise ValueError(f"Unsupported model: {args.model!r}")
    if args.threads < 1:
        raise ValueError(f"--threads must be >= 1, got {args.threads}")
    if args.bench_steps < 1:
        raise ValueError(f"--bench-steps must be >= 1, got {args.bench_steps}")
    if args.months < 1:
        raise ValueError(f"--months must be >= 1, got {args.months}")

    if args.stage == "bench":
        if args.resume:
            raise ValueError("--resume is only allowed for --stage develop")
        if args.seed is None:
            args.seed = 42
        return args

    if args.stage == "refit" and args.resume:
        raise ValueError("--resume is only allowed for --stage develop")

    if args.seed is None or args.seed not in VALID_SEEDS:
        raise ValueError(
            f"--seed is required and must be in {VALID_SEEDS[0]}..{VALID_SEEDS[-1]} "
            f"for --stage {args.stage}, got {args.seed!r}"
        )
    if args.data is None:
        raise ValueError(f"--data is required for --stage {args.stage}")
    if args.root is None:
        raise ValueError(f"--root is required for --stage {args.stage}")
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    return validate_args(args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.stage == "develop":
        run_develop(
            model_name=args.model,
            seed=args.seed,
            data=args.data,
            root=args.root,
            threads=args.threads,
            months=args.months,
            resume=args.resume,
        )
    elif args.stage == "refit":
        run_refit(
            model_name=args.model,
            seed=args.seed,
            data=args.data,
            root=args.root,
            threads=args.threads,
            months=args.months,
        )
    elif args.stage == "bench":
        run_bench(
            model_name=args.model,
            seed=args.seed,
            threads=args.threads,
            months=args.months,
            bench_steps=args.bench_steps,
        )
    else:  # pragma: no cover
        raise ValueError(f"Unsupported stage: {args.stage!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
