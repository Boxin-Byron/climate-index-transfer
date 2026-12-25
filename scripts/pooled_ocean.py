"""Pooled ocean FNO + Transformer transfer backbone (lead=7, months=1..12).

Trains a single shared ``SeasonalForecaster("fno", "transformer", months=3)``
backbone with a bias-free circular calendar embedding across all 12 start
months at fixed lead 7:
- Stage 1 (``pre``): pooled CMIP5 pretraining (24 epochs, batch 128, lr 0.002).
- Stage 2 (``post``): pooled SODA fine-tuning (10 epochs, batch 20, lr 0.0005).

Design invariants:
- Python 3.9 compatible, PyTorch 2.6 CPU, deterministic algorithms enabled.
- Strictly CMIP5 + SODA only: never traverses ``data_dir`` and never opens,
  stats, or hashes GODAS or atmosphere files.
- Releases CMIP5 tensors before loading SODA so peak memory stays well under
  6 GB on the full dataset.
- Output directories must be new or empty; smoke runs isolate under
  ``<out>/smoke/`` and are always rejected by ``load_frozen``.
- ``run.json`` and ``failed.json`` never record absolute paths or usernames.
"""

import argparse
import getpass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.factorial import (  # noqa: E402
    EXPECTED_FRAME_SHAPE,
    FEATURE_DIM,
    SeasonalForecaster,
    count_parameters,
)
from scripts import train_grid as grid  # noqa: E402

djf = grid.djf

SCHEMA_VERSION = "pooled_ocean_v1"
SPATIAL = "fno"
TEMPORAL = "transformer"
MONTHS = 3
LEAD = 7
SEEDS: Tuple[int, ...] = (42, 43, 44)
START_MONTHS: Tuple[int, ...] = tuple(range(1, 13))
STAGES: Tuple[str, ...] = ("pre", "post")
WEIGHT_FILENAMES: Dict[str, str] = {"pre": "pre.pt", "post": "post.pt"}

DEFAULT_PRE_EPOCHS = 24
DEFAULT_FT_EPOCHS = 10
DEFAULT_PRE_BATCH_SIZE = 128
DEFAULT_FT_BATCH_SIZE = 20
DEFAULT_PRE_LR = 0.002
DEFAULT_FT_LR = 0.0005
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_GRAD_CLIP = 1.0
SMOKE_ROWS = djf.SMOKE_ROWS
SMOKE_EPOCHS = djf.SMOKE_EPOCHS

TRAINING_SOURCES: Tuple[str, ...] = ("CMIP5", "SODA")
CODE_HASH_FILES: Dict[str, str] = {
    "pooled_ocean.py": "scripts/pooled_ocean.py",
    "factorial.py": "models/factorial.py",
    "train_grid.py": "scripts/train_grid.py",
    "train_djf.py": "scripts/train_djf.py",
    "climate_indices.py": "indices/climate_indices.py",
}

_HASH_CHUNK_BYTES = 1024 * 1024
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_WIN_DRIVE_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\"`,;()\[\]{}]*")
_UNC_PATH_RE = re.compile(r"\\\\[^\s'\"`,;()\[\]{}]+")
_POSIX_PATH_RE = re.compile(
    r"(?:^|(?<=[\s'\"(=:\[,{;]))/{1,2}(?:[^\s'\"`,;()\[\]{}]+/)*[^\s'\"`,;()\[\]{}]+"
)


def _is_plain_int(value: Any) -> bool:
    """Return True for integers excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_plain_number(value: Any) -> bool:
    """Return True for int/float excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _to_finite_float(value: Any, label: str) -> float:
    """Convert a non-bool int/float to a finite float or raise ValueError."""
    if not _is_plain_number(value):
        raise ValueError(f"Invalid numeric value for {label}: {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"Overflow converting {label} to float") from exc
    if not math.isfinite(out):
        raise ValueError(f"Non-finite value for {label}: {value!r}")
    return out


def _validate_seed(seed: Any) -> int:
    if not _is_plain_int(seed) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed!r}")
    return int(seed)


def _validate_source(source: Any) -> str:
    if not isinstance(source, str) or source not in TRAINING_SOURCES:
        raise ValueError(
            f"source must be one of {TRAINING_SOURCES}, got {source!r}"
        )
    return source


def _validate_month_tensor(
    month: Any,
    expected_batch: Optional[int] = None,
    expected_device: Optional[torch.device] = None,
) -> None:
    if not isinstance(month, torch.Tensor):
        raise ValueError(
            f"Expected torch.Tensor for month, got {type(month).__name__}"
        )
    if month.dtype != torch.long:
        raise ValueError(f"Expected month dtype torch.long, got {month.dtype}")
    if month.ndim != 1 or month.shape[0] < 1:
        raise ValueError(
            f"Expected 1D non-empty month tensor [N], got {tuple(month.shape)}"
        )
    if expected_batch is not None and month.shape[0] != expected_batch:
        raise ValueError(
            f"month batch size {month.shape[0]} != expected {expected_batch}"
        )
    if expected_device is not None and month.device != expected_device:
        raise ValueError(
            f"month device {month.device} != expected {expected_device}"
        )
    if not bool(((month >= 1) & (month <= 12)).all().item()):
        raise ValueError("month values must all be integers in 1..12")


def _assert_tensor_finite(
    tensor: torch.Tensor,
    label: str,
    chunk_rows: int = 256,
) -> None:
    if not (tensor.is_floating_point() or tensor.is_complex()):
        return
    if (
        tensor.ndim >= 1
        and tensor.shape[0] > chunk_rows
        and not tensor.is_complex()
    ):
        for start in range(0, tensor.shape[0], chunk_rows):
            slab = tensor[start : start + chunk_rows]
            if not bool(torch.isfinite(slab).all().item()):
                raise FloatingPointError(f"Non-finite values detected in {label}")
        return
    view = torch.view_as_real(tensor) if tensor.is_complex() else tensor
    if not bool(torch.isfinite(view).all().item()):
        raise FloatingPointError(f"Non-finite values detected in {label}")


def _assert_model_finite(model: nn.Module, label: str) -> None:
    for name, param in model.named_parameters():
        _assert_tensor_finite(param, f"{label} parameter {name}")
    for name, buf in model.named_buffers():
        _assert_tensor_finite(buf, f"{label} buffer {name}")


def _assert_state_dict_finite(state_dict: Mapping[str, Any], label: str) -> None:
    for name, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Expected tensor for state_dict key {name!r} in {label}"
            )
        _assert_tensor_finite(value, f"{label} state {name}")


def calendar_features(
    month: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute circular ``(sin, cos)`` calendar features for start months 1..12.

    Args:
        month: 1D ``torch.long`` tensor of shape ``[N]`` with values in ``1..12``.
        dtype: Floating-point dtype for the returned tensor.
        device: Optional target device (defaults to ``month.device``).

    Returns:
        Tensor of shape ``[N, 2]`` containing ``(sin(theta), cos(theta))`` where
        ``theta = (month - 1) * 2 * pi / 12``.
    """
    _validate_month_tensor(month)
    if not dtype.is_floating_point:
        raise ValueError(f"Expected floating-point dtype, got {dtype}")
    target_device = month.device if device is None else device
    angles = (month.to(device=target_device, dtype=dtype) - 1.0) * (
        2.0 * math.pi / 12.0
    )
    return torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1)


class PooledOcean(nn.Module):
    """Shared FNO + Transformer forecaster conditioned on circular start month.

    Adds an identical bias-free linear projection of ``(sin, cos)`` start-month
    coordinates to all three monthly spatial tokens before temporal encoding.
    """

    def __init__(self) -> None:
        super().__init__()
        self.core = SeasonalForecaster(SPATIAL, TEMPORAL, months=MONTHS)
        self.calendar = nn.Linear(2, FEATURE_DIM, bias=False)

    def tokens(self, x: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
        """Encode ocean frames and add shared calendar offset: ``[N, 3, 32]``."""
        if not isinstance(x, torch.Tensor):
            raise ValueError(
                f"Expected torch.Tensor input, got {type(x).__name__}"
            )
        if not x.is_floating_point():
            raise ValueError(
                f"Expected floating-point tensor input, got dtype {x.dtype}"
            )
        if x.ndim != 5 or x.shape[0] < 1:
            raise ValueError(
                f"Expected 5D input [N, {MONTHS}, 2, 24, 72] with N >= 1, "
                f"got {tuple(x.shape)}"
            )
        if x.shape[1] != MONTHS:
            raise ValueError(
                f"Expected {MONTHS} months along dim=1, got {x.shape[1]}"
            )
        if tuple(x.shape[2:]) != EXPECTED_FRAME_SHAPE:
            raise ValueError(
                f"Expected frame shape {EXPECTED_FRAME_SHAPE}, "
                f"got {tuple(x.shape[2:])}"
            )
        batch_size = x.shape[0]
        _validate_month_tensor(
            month, expected_batch=batch_size, expected_device=x.device
        )

        frames = x.reshape(batch_size * MONTHS, *EXPECTED_FRAME_SHAPE)
        spatial = self.core.encoder(frames).reshape(
            batch_size, MONTHS, FEATURE_DIM
        )
        cal_feat = calendar_features(month, dtype=x.dtype, device=x.device)
        cal_offset = self.calendar(cal_feat)
        return spatial + cal_offset.unsqueeze(1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode temporal token sequence ``[N, 3, 32]`` -> predictions ``[N]``.

        Does not disable autograd so downstream adapters can backpropagate
        through frozen model weights into ``z``.
        """
        if not isinstance(z, torch.Tensor):
            raise ValueError(
                f"Expected torch.Tensor input, got {type(z).__name__}"
            )
        if not z.is_floating_point():
            raise ValueError(
                f"Expected floating-point tensor input, got dtype {z.dtype}"
            )
        if z.ndim != 3 or z.shape[0] < 1:
            raise ValueError(
                f"Expected 3D tokens [N, {MONTHS}, {FEATURE_DIM}] with N >= 1, "
                f"got {tuple(z.shape)}"
            )
        if tuple(z.shape[1:]) != (MONTHS, FEATURE_DIM):
            raise ValueError(
                f"Expected token shape ({MONTHS}, {FEATURE_DIM}), "
                f"got {tuple(z.shape[1:])}"
            )
        return self.core.head(self.core.temporal_module(z)).squeeze(-1)

    def forward(self, x: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
        """Predict scalar Niño3.4 anomalies ``[N]`` from frames and start months."""
        return self.decode(self.tokens(x, month))


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path.name}")
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _expected_data_filenames() -> Tuple[str, ...]:
    names: List[str] = []
    for source in TRAINING_SOURCES:
        lay = grid.SOURCES[source]
        for kind in ("input", "label"):
            fname = lay[kind]
            if not isinstance(fname, str) or Path(fname).name != fname:
                raise ValueError(
                    f"Expected basename for {source} {kind}, got {fname!r}"
                )
            names.append(fname)
    return tuple(names)


def compute_data_sha256(data_dir: Path) -> Dict[str, str]:
    """Stream-hash strictly the 4 CMIP5/SODA NetCDF files keyed by basename.

    Never traverses ``data_dir`` and never opens, stats, or hashes GODAS or
    atmosphere files.
    """
    data_path = Path(data_dir)
    digests: Dict[str, str] = {}
    for fname in _expected_data_filenames():
        digests[fname] = _sha256_file(data_path / fname)
    return digests


def compute_code_sha256(repo_root: Path) -> Dict[str, str]:
    """Compute SHA-256 digests for the exact 5 tracked source files."""
    root = Path(repo_root)
    return {
        name: _sha256_file(root / rel)
        for name, rel in CODE_HASH_FILES.items()
    }


def _verified_lead_window_rows(
    source: str,
    smoke: bool,
) -> int:
    """Validate lead-7 window causality for all 12 months and return row count."""
    lay = grid.SOURCES[source]
    limit = SMOKE_ROWS if smoke else None
    expected_per_month: Optional[int] = None
    for month in START_MONTHS:
        spec = grid.window_spec(LEAD, month)
        if spec["cross_year"]:
            raise ValueError(
                f"Unexpected cross_year=True at lead={LEAD}, month={month}"
            )
        if spec["target_first_index"] <= spec["last_input_index"]:
            raise ValueError(
                f"Causal ordering violated at lead={LEAD}, month={month}"
            )
        if (spec["target_first_index"] + 1) - spec["last_input_index"] != LEAD:
            raise ValueError(
                f"Lead mismatch at lead={LEAD}, month={month}"
            )
        rows = grid.select_rows(
            lay["rows"], lay["segment"], spec["cross_year"], limit
        )
        n_rows = len(rows)
        if n_rows < 1:
            raise ValueError(
                f"No rows selected for {source}, lead={LEAD}, month={month}"
            )
        if expected_per_month is None:
            expected_per_month = n_rows
        elif n_rows != expected_per_month:
            raise ValueError(
                f"Inconsistent row count for {source} month={month}: "
                f"{n_rows} != {expected_per_month}"
            )
    assert expected_per_month is not None
    return expected_per_month


def load_pooled_source(
    data_dir: Path,
    source: str,
    seed: int,
    smoke: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Load and concatenate all 12 start months at lead 7 for CMIP5 or SODA.

    Pre-allocates contiguous output buffers once and releases each month's
    temporary tensors immediately after copying to stay well below 6 GB RAM.
    """
    source = _validate_source(source)
    seed = _validate_seed(seed)
    smoke = bool(smoke)
    data_path = Path(data_dir)

    expected_per_month = _verified_lead_window_rows(source, smoke)
    total_n = len(START_MONTHS) * expected_per_month

    x_all = torch.empty(
        (total_n, MONTHS, *EXPECTED_FRAME_SHAPE), dtype=torch.float32
    )
    y_all = torch.empty((total_n,), dtype=torch.float32)
    month_all = torch.empty((total_n,), dtype=torch.long)

    offset = 0
    for month in START_MONTHS:
        task_id = grid.encode_task(LEAD, month, seed)
        task = grid.decode_task(task_id)
        if not isinstance(task, grid.GridTask):
            raise RuntimeError(
                f"decode_task({task_id}) did not return GridTask"
            )
        if (task.lead, task.month, task.seed) != (LEAD, month, seed):
            raise RuntimeError(
                f"Task roundtrip mismatch: got {(task.lead, task.month, task.seed)}, "
                f"expected {(LEAD, month, seed)}"
            )

        xm, ym, nm = grid.load_training_source(data_path, source, task, smoke)
        if int(nm) != expected_per_month:
            raise ValueError(
                f"{source} month={month}: got {nm} rows, "
                f"expected {expected_per_month}"
            )
        if not isinstance(xm, torch.Tensor) or not isinstance(ym, torch.Tensor):
            raise ValueError(
                f"{source} month={month}: loader must return torch tensors"
            )
        if xm.dtype != torch.float32 or ym.dtype != torch.float32:
            raise ValueError(
                f"{source} month={month}: expected float32 tensors, "
                f"got x={xm.dtype}, y={ym.dtype}"
            )
        if tuple(xm.shape) != (expected_per_month, MONTHS, *EXPECTED_FRAME_SHAPE):
            raise ValueError(
                f"{source} month={month}: unexpected x shape {tuple(xm.shape)}"
            )
        if tuple(ym.shape) != (expected_per_month,):
            raise ValueError(
                f"{source} month={month}: unexpected y shape {tuple(ym.shape)}"
            )
        _assert_tensor_finite(xm, f"{source} month={month} inputs")
        _assert_tensor_finite(ym, f"{source} month={month} labels")

        end = offset + expected_per_month
        x_all[offset:end].copy_(xm)
        y_all[offset:end].copy_(ym)
        month_all[offset:end].fill_(month)
        offset = end
        del xm, ym

    if offset != total_n:
        raise RuntimeError(f"Copied {offset} rows, expected {total_n}")
    counts = torch.bincount(month_all, minlength=13)
    if int(counts[0].item()) != 0:
        raise RuntimeError("Invalid month value 0 found in pooled month tensor")
    for month in START_MONTHS:
        if int(counts[month].item()) != expected_per_month:
            raise RuntimeError(
                f"Month {month} count {int(counts[month].item())} != "
                f"{expected_per_month}"
            )
    return x_all, y_all, month_all, total_n, expected_per_month


def configure_runtime(threads: int, seed: int) -> None:
    """Configure deterministic CPU execution and thread limits."""
    if not _is_plain_int(threads) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    if not _is_plain_int(seed):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    torch.set_num_threads(int(threads))
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(seed))


def fit_stage(
    model: PooledOcean,
    x: torch.Tensor,
    y: torch.Tensor,
    month: torch.Tensor,
    stage_name: str,
    epochs: int,
    lr: float,
    batch_size: int,
    order_seed: int,
) -> List[float]:
    """Train ``model`` for one pooled stage with deterministic global shuffling."""
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise ValueError("x and y must be torch.Tensor instances")
    if x.ndim != 5 or x.shape[0] < 1:
        raise ValueError(
            f"Invalid x shape for stage {stage_name}: {tuple(x.shape)}"
        )
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(
            f"Invalid y shape for stage {stage_name}: {tuple(y.shape)}"
        )
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError(f"Stage {stage_name} requires float32 x and y")
    n_rows = int(x.shape[0])
    _validate_month_tensor(month, expected_batch=n_rows, expected_device=x.device)
    _assert_tensor_finite(x, f"{stage_name} inputs")
    _assert_tensor_finite(y, f"{stage_name} labels")

    if not _is_plain_int(epochs) or epochs < 1:
        raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
    if not _is_plain_int(batch_size) or batch_size < 1:
        raise ValueError(
            f"batch_size must be a positive integer, got {batch_size!r}"
        )
    if not _is_plain_number(lr) or not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be finite and positive, got {lr!r}")
    if not _is_plain_int(order_seed):
        raise ValueError(f"order_seed must be an integer, got {order_seed!r}")

    torch.manual_seed(int(order_seed))
    generator = torch.Generator().manual_seed(int(order_seed))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    model.train()
    losses: List[float] = []

    for epoch in range(int(epochs)):
        t0 = time.perf_counter()
        order = torch.randperm(n_rows, generator=generator)
        total_sq_err = 0.0
        seen = 0
        for batch_idx in order.split(int(batch_size)):
            xb = x[batch_idx]
            yb = y[batch_idx]
            mb = month[batch_idx]
            bs = int(len(batch_idx))
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, mb)
            if pred.ndim != 1 or tuple(pred.shape) != (bs,):
                raise ValueError(
                    f"Model output shape mismatch in {stage_name}: "
                    f"expected ({bs},), got {tuple(pred.shape)}"
                )
            if not bool(torch.isfinite(pred).all().item()):
                raise FloatingPointError(
                    f"Non-finite model output in {stage_name} epoch {epoch + 1}"
                )
            loss = F.mse_loss(pred, yb)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(
                    f"Non-finite loss in {stage_name} epoch {epoch + 1}"
                )
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(),
                DEFAULT_GRAD_CLIP,
                error_if_nonfinite=True,
            )
            optimizer.step()
            total_sq_err += float(loss.item()) * bs
            seen += bs

        _assert_model_finite(model, f"{stage_name} epoch {epoch + 1}")
        epoch_mse = total_sq_err / float(seen)
        if not math.isfinite(epoch_mse):
            raise FloatingPointError(
                f"Non-finite epoch MSE in {stage_name} epoch {epoch + 1}"
            )
        losses.append(epoch_mse)
        elapsed = time.perf_counter() - t0
        print(
            f"{stage_name} {epoch + 1}/{epochs} n={n_rows} "
            f"mse={epoch_mse:.6f} seconds={elapsed:.2f}",
            flush=True,
        )

    return losses


def _atomic_save_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    target_path: Path,
) -> str:
    """Atomically persist a CPU state_dict and return its SHA-256 hex digest."""
    _assert_state_dict_finite(state_dict, target_path.name)
    tmp_path = target_path.parent / f".{target_path.name}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            torch.save(dict(state_dict), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(target_path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    if not target_path.is_file() or target_path.stat().st_size <= 0:
        raise IOError(f"Saved checkpoint missing or empty: {target_path.name}")
    return _sha256_file(target_path)


def _cleanup_dot_tmp(run_dir: Path) -> None:
    if not run_dir.is_dir():
        return
    for entry in run_dir.iterdir():
        if (
            entry.is_file()
            and entry.name.startswith(".")
            and entry.name.endswith(".tmp")
        ):
            try:
                entry.unlink()
            except OSError:
                pass


def _collect_usernames() -> List[str]:
    names = set()
    try:
        current = getpass.getuser()
        if current:
            names.add(current)
    except Exception:
        pass
    for env_key in ("USERNAME", "USER"):
        value = os.environ.get(env_key)
        if value:
            names.add(value)
    return sorted((n for n in names if len(n) >= 2), key=len, reverse=True)


def _sanitize_error_message(
    exc: BaseException,
    forbidden_paths: Sequence[Path],
) -> str:
    """Remove absolute paths and usernames before writing ``failed.json``."""
    msg = f"{type(exc).__name__}: {exc}"
    variants = set()
    for base in list(forbidden_paths) + [Path.home()]:
        candidates: List[Path] = []
        raw_base = str(base)
        if base.is_absolute() or "/" in raw_base or "\\" in raw_base:
            candidates.append(base)
        try:
            candidates.append(base.resolve())
        except Exception:
            pass
        for path in candidates:
            raw = str(path)
            if len(raw) >= 2:
                variants.add(raw)
                variants.add(path.as_posix())
                variants.add(raw.replace("/", "\\"))
    for variant in sorted(variants, key=len, reverse=True):
        msg = re.sub(re.escape(variant), "<path>", msg, flags=re.IGNORECASE)

    msg = _UNC_PATH_RE.sub("<path>", msg)
    msg = _WIN_DRIVE_PATH_RE.sub("<path>", msg)
    msg = _POSIX_PATH_RE.sub("<path>", msg)

    for username in _collect_usernames():
        if len(username) >= 3:
            msg = re.sub(re.escape(username), "<user>", msg, flags=re.IGNORECASE)
        else:
            msg = re.sub(
                r"\b" + re.escape(username) + r"\b",
                "<user>",
                msg,
                flags=re.IGNORECASE,
            )
    return msg


def prepare_run_dir(out_dir: Path, smoke: bool) -> Path:
    """Validate and prepare a fresh output directory (never overwrites).

    Accepts either a non-existent path (created with mode ``0o700``) or an
    existing empty directory. Rejects symlinks. Smoke runs isolate outputs
    in ``<out>/smoke/``.
    """
    out_path = Path(out_dir)
    if out_path.is_symlink():
        raise FileExistsError(
            f"Output path must not be a symlink: {out_path.name}"
        )
    if out_path.exists():
        if not out_path.is_dir():
            raise FileExistsError(
                f"Output path exists and is not a directory: {out_path.name}"
            )
        if any(out_path.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {out_path.name}"
            )
    else:
        out_path.mkdir(parents=True, exist_ok=False, mode=0o700)

    if smoke:
        run_dir = out_path / "smoke"
        run_dir.mkdir(parents=False, exist_ok=False, mode=0o700)
        return run_dir
    return out_path


def _is_valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX_SHA256_RE.match(value))


def train_pooled(
    seed: int,
    data_dir: Path,
    out_dir: Path,
    threads: int = 1,
    smoke: bool = False,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Run two-stage pooled CMIP5 -> SODA training and write manifest/weights."""
    seed = _validate_seed(seed)
    if not _is_plain_int(threads) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    smoke = bool(smoke)
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    root_path = Path(repo_root)

    run_dir = prepare_run_dir(out_path, smoke)
    pre_epochs = SMOKE_EPOCHS if smoke else DEFAULT_PRE_EPOCHS
    ft_epochs = SMOKE_EPOCHS if smoke else DEFAULT_FT_EPOCHS
    t_total = time.perf_counter()

    try:
        import numpy as np
        import scipy

        code_sha256 = compute_code_sha256(root_path)
        data_sha256 = compute_data_sha256(data_path)
        versions = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "scipy": str(scipy.__version__),
        }

        configure_runtime(threads, seed)
        torch.manual_seed(seed)
        model = PooledOcean()
        n_params = int(count_parameters(model, real_equivalent=True))
        if n_params <= 0:
            raise ValueError(f"Invalid model parameter count: {n_params}")

        # Stage 1: CMIP5 pretraining. Release CMIP5 tensors before loading SODA.
        cmip_x, cmip_y, cmip_m, cmip_n, cmip_per_month = load_pooled_source(
            data_path, "CMIP5", seed, smoke
        )
        t_pre = time.perf_counter()
        pre_mse = fit_stage(
            model=model,
            x=cmip_x,
            y=cmip_y,
            month=cmip_m,
            stage_name="pre",
            epochs=pre_epochs,
            lr=DEFAULT_PRE_LR,
            batch_size=DEFAULT_PRE_BATCH_SIZE,
            order_seed=seed,
        )
        pre_seconds = float(max(0.0, time.perf_counter() - t_pre))
        pre_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        _assert_state_dict_finite(pre_state, "pre_state")
        del cmip_x, cmip_y, cmip_m

        # Stage 2: SODA fine-tuning with independent batch-order seed.
        soda_x, soda_y, soda_m, soda_n, soda_per_month = load_pooled_source(
            data_path, "SODA", seed, smoke
        )
        t_post = time.perf_counter()
        post_mse = fit_stage(
            model=model,
            x=soda_x,
            y=soda_y,
            month=soda_m,
            stage_name="post",
            epochs=ft_epochs,
            lr=DEFAULT_FT_LR,
            batch_size=DEFAULT_FT_BATCH_SIZE,
            order_seed=seed + 1,
        )
        post_seconds = float(max(0.0, time.perf_counter() - t_post))
        post_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        _assert_state_dict_finite(post_state, "post_state")
        del soda_x, soda_y, soda_m

        pre_sha = _atomic_save_state_dict(
            pre_state, run_dir / WEIGHT_FILENAMES["pre"]
        )
        post_sha = _atomic_save_state_dict(
            post_state, run_dir / WEIGHT_FILENAMES["post"]
        )
        del pre_state, post_state

        total_seconds = float(max(0.0, time.perf_counter() - t_total))
        record: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "smoke_completed" if smoke else "completed",
            "smoke": smoke,
            "lead": LEAD,
            "seed": seed,
            "spatial": SPATIAL,
            "temporal": TEMPORAL,
            "months": MONTHS,
            "start_months": list(START_MONTHS),
            "parameters": n_params,
            "n_train": {"CMIP5": cmip_n, "SODA": soda_n},
            "n_train_per_month": {
                "CMIP5": cmip_per_month,
                "SODA": soda_per_month,
            },
            "pre_epochs": pre_epochs,
            "ft_epochs": ft_epochs,
            "pre_batch_size": DEFAULT_PRE_BATCH_SIZE,
            "ft_batch_size": DEFAULT_FT_BATCH_SIZE,
            "pre_lr": DEFAULT_PRE_LR,
            "ft_lr": DEFAULT_FT_LR,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "grad_clip": DEFAULT_GRAD_CLIP,
            "threads": int(threads),
            "train_mse": {"pre": pre_mse, "post": post_mse},
            "final_train_mse": {"pre": pre_mse[-1], "post": post_mse[-1]},
            "elapsed_seconds": {
                "pre": pre_seconds,
                "post": post_seconds,
                "total": total_seconds,
            },
            "weights": dict(WEIGHT_FILENAMES),
            "weights_sha256": {"pre": pre_sha, "post": post_sha},
            "code_sha256": code_sha256,
            "data_sha256": data_sha256,
            "versions": versions,
            "error": None,
        }
        djf.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        _cleanup_dot_tmp(run_dir)
        sanitized = _sanitize_error_message(
            exc, forbidden_paths=(data_path, out_path, run_dir, root_path)
        )
        failed_payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "failed",
            "lead": LEAD,
            "seed": seed,
            "smoke": smoke,
            "error": sanitized,
        }
        try:
            djf.atomic_write_json(run_dir / "failed.json", failed_payload)
        except Exception:
            pass
        raise


def load_frozen(
    run_dir: Path,
    *,
    expected_seed: Optional[int] = None,
    repo_root: Path = REPO_ROOT,
) -> PooledOcean:
    """Strictly verify a completed formal run and return its frozen ``post`` model.

    Rejects smoke runs, failed runs, tampered manifests, mismatched code or
    checkpoint digests, missing files, and non-finite or shape-mismatched
    weights. Returned model parameters are frozen (``requires_grad=False``) in
    eval mode, while ``decode(z)`` remains differentiable with respect to ``z``.
    """
    if expected_seed is not None:
        expected_seed = _validate_seed(expected_seed)

    rdir = Path(run_dir)
    if not rdir.is_dir():
        raise ValueError(f"Run directory does not exist: {rdir.name}")
    failed_path = rdir / "failed.json"
    if failed_path.exists() or failed_path.is_symlink():
        raise ValueError("Refusing to load run directory containing failed.json")

    run_json = rdir / "run.json"
    if run_json.is_symlink() or not run_json.is_file():
        raise ValueError("Run manifest run.json is missing or a symlink")
    try:
        info = json.loads(run_json.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse run.json: {exc}") from exc
    if not isinstance(info, dict):
        raise ValueError("run.json top-level value must be a JSON object")

    if info.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version mismatch: got {info.get('schema_version')!r}, "
            f"expected {SCHEMA_VERSION!r}"
        )
    if info.get("status") != "completed":
        raise ValueError(
            f"Run status must be 'completed', got {info.get('status')!r}"
        )
    if info.get("smoke") is not False:
        raise ValueError(
            f"Refusing to load non-formal run with smoke={info.get('smoke')!r}"
        )
    if "error" not in info or info.get("error") is not None:
        raise ValueError(f"Run recorded non-null error: {info.get('error')!r}")

    seed = _validate_seed(info.get("seed"))
    if expected_seed is not None and seed != expected_seed:
        raise ValueError(
            f"Seed mismatch: recorded {seed}, expected {expected_seed}"
        )

    if not _is_plain_int(info.get("lead")) or info["lead"] != LEAD:
        raise ValueError(f"lead must be {LEAD}, got {info.get('lead')!r}")
    if not _is_plain_int(info.get("months")) or info["months"] != MONTHS:
        raise ValueError(f"months must be {MONTHS}, got {info.get('months')!r}")
    if info.get("spatial") != SPATIAL:
        raise ValueError(
            f"spatial must be {SPATIAL!r}, got {info.get('spatial')!r}"
        )
    if info.get("temporal") != TEMPORAL:
        raise ValueError(
            f"temporal must be {TEMPORAL!r}, got {info.get('temporal')!r}"
        )

    start_months = info.get("start_months")
    if (
        not isinstance(start_months, list)
        or not all(_is_plain_int(m) for m in start_months)
        or start_months != list(START_MONTHS)
    ):
        raise ValueError(
            f"start_months must equal {list(START_MONTHS)}, got {start_months!r}"
        )

    pre_epochs = info.get("pre_epochs")
    ft_epochs = info.get("ft_epochs")
    if not _is_plain_int(pre_epochs) or pre_epochs != DEFAULT_PRE_EPOCHS:
        raise ValueError(
            f"pre_epochs must be {DEFAULT_PRE_EPOCHS}, got {pre_epochs!r}"
        )
    if not _is_plain_int(ft_epochs) or ft_epochs != DEFAULT_FT_EPOCHS:
        raise ValueError(
            f"ft_epochs must be {DEFAULT_FT_EPOCHS}, got {ft_epochs!r}"
        )

    pre_batch = info.get("pre_batch_size")
    ft_batch = info.get("ft_batch_size")
    if not _is_plain_int(pre_batch) or pre_batch != DEFAULT_PRE_BATCH_SIZE:
        raise ValueError(
            f"pre_batch_size must be {DEFAULT_PRE_BATCH_SIZE}, got {pre_batch!r}"
        )
    if not _is_plain_int(ft_batch) or ft_batch != DEFAULT_FT_BATCH_SIZE:
        raise ValueError(
            f"ft_batch_size must be {DEFAULT_FT_BATCH_SIZE}, got {ft_batch!r}"
        )

    for key, expected in (
        ("pre_lr", DEFAULT_PRE_LR),
        ("ft_lr", DEFAULT_FT_LR),
        ("weight_decay", DEFAULT_WEIGHT_DECAY),
        ("grad_clip", DEFAULT_GRAD_CLIP),
    ):
        actual = _to_finite_float(info.get(key), key)
        if not math.isclose(actual, float(expected), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{key} mismatch: got {actual!r}, expected {expected!r}")

    versions = info.get("versions")
    expected_version_keys = {"python", "torch", "numpy", "scipy"}
    if (
        not isinstance(versions, dict)
        or set(versions.keys()) != expected_version_keys
        or not all(
            isinstance(versions[k], str) and bool(versions[k].strip())
            for k in expected_version_keys
        )
    ):
        raise ValueError(
            "versions must be a dict with non-empty strings for "
            "python, torch, numpy, scipy"
        )

    train_mse = info.get("train_mse")
    if not isinstance(train_mse, dict) or set(train_mse.keys()) != set(STAGES):
        raise ValueError("train_mse must be a dict with exact keys 'pre', 'post'")
    expected_lengths = {"pre": DEFAULT_PRE_EPOCHS, "post": DEFAULT_FT_EPOCHS}
    parsed_train_mse: Dict[str, List[float]] = {}
    for stage in STAGES:
        vals = train_mse[stage]
        if not isinstance(vals, list) or len(vals) != expected_lengths[stage]:
            raise ValueError(
                f"train_mse[{stage!r}] length mismatch: "
                f"expected {expected_lengths[stage]}"
            )
        parsed_stage: List[float] = []
        for idx, raw_v in enumerate(vals):
            num = _to_finite_float(raw_v, f"train_mse[{stage!r}][{idx}]")
            if num < 0.0:
                raise ValueError(
                    f"Negative entry in train_mse[{stage!r}][{idx}]: {num!r}"
                )
            parsed_stage.append(num)
        parsed_train_mse[stage] = parsed_stage

    final_train_mse = info.get("final_train_mse")
    if (
        not isinstance(final_train_mse, dict)
        or set(final_train_mse.keys()) != set(STAGES)
    ):
        raise ValueError(
            "final_train_mse must be a dict with exact keys 'pre', 'post'"
        )
    for stage in STAGES:
        fval = _to_finite_float(
            final_train_mse[stage], f"final_train_mse[{stage!r}]"
        )
        if fval < 0.0:
            raise ValueError(
                f"Negative entry in final_train_mse[{stage!r}]: {fval!r}"
            )
        last_val = parsed_train_mse[stage][-1]
        if not math.isclose(fval, last_val, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"final_train_mse[{stage!r}] mismatch: "
                f"got {fval!r}, expected {last_val!r}"
            )

    expected_per_month = {
        s: int(grid.SOURCES[s]["rows"]) for s in TRAINING_SOURCES
    }
    expected_n_train = {
        s: len(START_MONTHS) * expected_per_month[s] for s in TRAINING_SOURCES
    }
    n_train = info.get("n_train")
    if (
        not isinstance(n_train, dict)
        or set(n_train.keys()) != set(TRAINING_SOURCES)
        or not all(
            _is_plain_int(n_train[s]) and n_train[s] == expected_n_train[s]
            for s in TRAINING_SOURCES
        )
    ):
        raise ValueError(
            f"n_train mismatch: got {n_train!r}, expected {expected_n_train!r}"
        )
    n_train_pm = info.get("n_train_per_month")
    if (
        not isinstance(n_train_pm, dict)
        or set(n_train_pm.keys()) != set(TRAINING_SOURCES)
        or not all(
            _is_plain_int(n_train_pm[s])
            and n_train_pm[s] == expected_per_month[s]
            for s in TRAINING_SOURCES
        )
    ):
        raise ValueError(
            f"n_train_per_month mismatch: got {n_train_pm!r}, "
            f"expected {expected_per_month!r}"
        )

    expected_code = compute_code_sha256(Path(repo_root))
    recorded_code = info.get("code_sha256")
    if (
        not isinstance(recorded_code, dict)
        or set(recorded_code.keys()) != set(expected_code.keys())
        or recorded_code != expected_code
    ):
        raise ValueError("code_sha256 does not match current source files")

    expected_data_keys = set(_expected_data_filenames())
    recorded_data = info.get("data_sha256")
    if (
        not isinstance(recorded_data, dict)
        or set(recorded_data.keys()) != expected_data_keys
        or not all(_is_valid_sha256_hex(v) for v in recorded_data.values())
    ):
        raise ValueError(
            "data_sha256 must contain exact valid SHA-256 digests for the "
            "4 CMIP5/SODA files only"
        )

    if info.get("weights") != WEIGHT_FILENAMES:
        raise ValueError(
            f"weights manifest mismatch: got {info.get('weights')!r}, "
            f"expected {WEIGHT_FILENAMES!r}"
        )
    weights_sha = info.get("weights_sha256")
    if (
        not isinstance(weights_sha, dict)
        or set(weights_sha.keys()) != set(STAGES)
        or not all(_is_valid_sha256_hex(weights_sha[s]) for s in STAGES)
    ):
        raise ValueError(
            "weights_sha256 must contain exact valid SHA-256 digests for "
            "'pre' and 'post'"
        )

    for stage in STAGES:
        wpath = rdir / WEIGHT_FILENAMES[stage]
        if wpath.is_symlink() or not wpath.is_file() or wpath.stat().st_size <= 0:
            raise ValueError(f"Weight file missing, symlinked, or empty: {wpath.name}")
        actual_sha = _sha256_file(wpath)
        if actual_sha != weights_sha[stage]:
            raise ValueError(f"SHA-256 mismatch for weight file {wpath.name}")

    post_path = rdir / WEIGHT_FILENAMES["post"]
    state_dict = torch.load(str(post_path), map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError("post.pt did not contain a state_dict dictionary")

    model = PooledOcean()
    expected_state = model.state_dict()
    if set(state_dict.keys()) != set(expected_state.keys()):
        raise ValueError("post.pt state_dict keys do not match PooledOcean")
    for key, ref_tensor in expected_state.items():
        loaded = state_dict[key]
        if not isinstance(loaded, torch.Tensor):
            raise ValueError(f"post.pt key {key!r} is not a tensor")
        if loaded.shape != ref_tensor.shape or loaded.dtype != ref_tensor.dtype:
            raise ValueError(
                f"post.pt key {key!r} shape/dtype mismatch: "
                f"got {tuple(loaded.shape)}/{loaded.dtype}, "
                f"expected {tuple(ref_tensor.shape)}/{ref_tensor.dtype}"
            )
        try:
            _assert_tensor_finite(loaded, f"post.pt {key}")
        except FloatingPointError as exc:
            raise ValueError(str(exc)) from exc

    model.load_state_dict(state_dict, strict=True)
    recorded_params = info.get("parameters")
    actual_params = count_parameters(model, real_equivalent=True)
    if not _is_plain_int(recorded_params) or recorded_params != actual_params:
        raise ValueError(
            f"Parameter count mismatch: recorded {recorded_params!r}, "
            f"actual {actual_params}"
        )

    model.eval()
    model.requires_grad_(False)
    return model


def _seed_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid seed {text!r}") from exc
    if value not in SEEDS:
        raise argparse.ArgumentTypeError(
            f"seed must be one of {SEEDS}, got {value}"
        )
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for pooled ocean backbone training."""
    parser = argparse.ArgumentParser(
        description=(
            "Train pooled CMIP5 -> SODA FNO + Transformer backbone "
            "(lead=7, start months 1..12)."
        )
    )
    parser.add_argument(
        "--seed",
        type=_seed_arg,
        required=True,
        help="Random seed (42, 43, or 44).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Directory containing archived CMIP5 and SODA NetCDF files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New or empty output directory for checkpoints and manifest.",
    )
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=1,
        help="Number of CPU intra-op threads (default: 1).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="First 8 rows per month, 1 epoch per stage, isolated under <out>/smoke/.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for pooled ocean backbone training."""
    args = build_arg_parser().parse_args(argv)
    train_pooled(
        seed=args.seed,
        data_dir=args.data,
        out_dir=args.out,
        threads=args.threads,
        smoke=args.smoke,
    )
    return 0


__all__ = [
    "CODE_HASH_FILES",
    "DEFAULT_FT_BATCH_SIZE",
    "DEFAULT_FT_EPOCHS",
    "DEFAULT_FT_LR",
    "DEFAULT_GRAD_CLIP",
    "DEFAULT_PRE_BATCH_SIZE",
    "DEFAULT_PRE_EPOCHS",
    "DEFAULT_PRE_LR",
    "DEFAULT_WEIGHT_DECAY",
    "LEAD",
    "MONTHS",
    "PooledOcean",
    "SCHEMA_VERSION",
    "SEEDS",
    "SMOKE_EPOCHS",
    "SMOKE_ROWS",
    "SPATIAL",
    "STAGES",
    "START_MONTHS",
    "TEMPORAL",
    "TRAINING_SOURCES",
    "WEIGHT_FILENAMES",
    "build_arg_parser",
    "calendar_features",
    "compute_code_sha256",
    "compute_data_sha256",
    "configure_runtime",
    "djf",
    "fit_stage",
    "grid",
    "load_frozen",
    "load_pooled_source",
    "main",
    "prepare_run_dir",
    "train_pooled",
]


if __name__ == "__main__":
    sys.exit(main())
