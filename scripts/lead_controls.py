"""Lead-dependent architectural and regularization control training (L=2..23, months=3).

Trains one of five 3-month Niño3.4 control variants (ham30, cnn_tf, drop_tf,
fno_tf, early_fno) on CMIP5 (pre) followed by SODA fine-tuning (post), with
fixed-epoch monitoring of SODA and a fixed CMIP5 subset during CMIP5 pretraining
under strict RNG/mode isolation, weight freezing before GODAS evaluation, and
no-overwrite run directories.

Design invariants:
- Python 3.9 compatible; top-level imports use only the standard library plus
  ``scripts.train_grid`` (itself stdlib-only at import). Third-party libraries
  (torch, numpy, scipy, models.lead_controls) are imported lazily.
- Task IDs follow ``scripts/train_grid.py`` for leads 2..23 only: 36..827
  (L=2..23, M=1..12, S=42/43/44). Lead 1 (task_id 0..35) is rejected.
- No ``scratch`` branch: only ``pre`` and ``post`` weights/predictions are saved.
- Monitoring on SODA and the fixed CMIP5 subset during CMIP5 pretraining is
  strictly read-only (eval + inference_mode, with torch/Python RNG state and
  training mode saved and restored around every checkpoint) and never influences
  training, model selection, or stopping.
- Existing run directories are never overwritten or deleted. Failures clean up
  uncommitted ``*.tmp`` files, write ``failed.json`` (never ``run.json``), and
  re-raise. Smoke runs live under ``<out-root>/smoke/<variant>/`` and never open
  GODAS or write ``predictions.csv``.
"""

import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts import train_grid  # noqa: E402  (top level is stdlib only)

djf = train_grid.djf

SCHEMA_VERSION = "lead_controls_v1"
VARIANTS: Tuple[str, ...] = ("ham30", "cnn_tf", "drop_tf", "fno_tf", "early_fno")
STAGES: Tuple[str, ...] = ("pre", "post")
WEIGHT_FILENAMES: Dict[str, str] = {"pre": "pre.pt", "post": "post.pt"}
PREDICTIONS_HEADER: Tuple[str, ...] = ("year", "truth", "pre", "post")

MIN_TASK_ID = 36
MAX_TASK_ID = 827
CHECKPOINT_EPOCHS: Tuple[int, ...] = (4, 8, 12, 16, 20, 24)
CMIP5_MONITOR_PER_MEMBER = 20
CURVES_FILENAME = "pretrain_curves.npz"
TINY = 1e-12

CODE_FILES: Dict[str, str] = {
    "models/lead_controls.py": "models/lead_controls.py",
    "scripts/lead_controls.py": "scripts/lead_controls.py",
    "models/factorial.py": "models/factorial.py",
    "scripts/train_djf.py": "scripts/train_djf.py",
    "scripts/train_grid.py": "scripts/train_grid.py",
}


# --------------------------------------------------------------------------- validation & helpers
def _validate_variant(variant: str) -> str:
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"Invalid variant {variant!r}; expected one of {VARIANTS}")
    return variant


def decode_control_task(task_id: int) -> train_grid.GridTask:
    """Decode a lead-control task_id in 36..827 (leads 2..23 only; rejects L=1)."""
    if isinstance(task_id, bool) or not isinstance(task_id, int):
        raise ValueError(f"task_id must be an integer in {MIN_TASK_ID}..{MAX_TASK_ID}, got {task_id!r}")
    if not (MIN_TASK_ID <= task_id <= MAX_TASK_ID):
        raise ValueError(
            f"task_id must be in {MIN_TASK_ID}..{MAX_TASK_ID} (L=2..23), got {task_id}"
        )
    task = train_grid.decode_task(task_id)
    if not (2 <= task.lead <= train_grid.N_LEADS):
        raise ValueError(f"Control tasks require lead in 2..{train_grid.N_LEADS}, got {task.lead}")
    return task


def cmip5_monitor_rows(
    n_rows: int,
    segment: int,
    per_member: int = CMIP5_MONITOR_PER_MEMBER,
    smoke: bool = False,
) -> List[int]:
    """Deterministic fixed subset of CMIP5 rows taking up to ``per_member`` per member."""
    for name, val in (("n_rows", n_rows), ("segment", segment), ("per_member", per_member)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{name} must be a positive integer, got {val!r}")

    if smoke:
        rows = list(range(min(per_member, n_rows)))
    else:
        if n_rows % segment != 0:
            raise ValueError(
                f"n_rows={n_rows} must be a multiple of segment={segment} for full CMIP5 monitoring"
            )
        n_members = n_rows // segment
        take = min(per_member, segment)
        rows = [m * segment + r for m in range(n_members) for r in range(take)]

    if not rows or any(r < 0 or r >= n_rows for r in rows):
        raise ValueError(f"Invalid CMIP5 monitor indices derived for n_rows={n_rows}, segment={segment}")
    return rows


def _resolve_checkpoint_epochs(
    pre_epochs: int,
    smoke: bool,
    checkpoint_epochs: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
    if checkpoint_epochs is None:
        if smoke:
            return (pre_epochs,)
        return tuple(ep for ep in CHECKPOINT_EPOCHS if 1 <= ep <= pre_epochs)

    parsed: List[int] = []
    for raw in checkpoint_epochs:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"checkpoint epoch must be an integer, got {raw!r}")
        if not (1 <= raw <= pre_epochs):
            raise ValueError(f"checkpoint epoch {raw} outside 1..{pre_epochs}")
        parsed.append(raw)
    if len(set(parsed)) != len(parsed) or parsed != sorted(parsed):
        raise ValueError(f"checkpoint_epochs must be strictly increasing, got {list(checkpoint_epochs)!r}")
    return tuple(parsed)


def _curve_metrics(pred: Sequence[float], truth: Sequence[float]) -> Dict[str, Optional[float]]:
    """Compute (mse, rmse, r) in float64; r is None when either std <= 1e-12."""
    n = len(pred)
    if n == 0 or len(truth) != n:
        raise ValueError(f"Prediction/truth length mismatch: {len(pred)} vs {len(truth)}")

    p_vals = [float(v) for v in pred]
    t_vals = [float(v) for v in truth]
    if not all(math.isfinite(v) for v in p_vals) or not all(math.isfinite(v) for v in t_vals):
        raise FloatingPointError("Non-finite value encountered while computing curve metrics")

    nf = float(n)
    mse = sum((p - t) ** 2 for p, t in zip(p_vals, t_vals)) / nf
    rmse = math.sqrt(mse)
    mp = sum(p_vals) / nf
    mt = sum(t_vals) / nf
    vp = sum((p - mp) ** 2 for p in p_vals) / nf
    vt = sum((t - mt) ** 2 for t in t_vals) / nf
    sp = math.sqrt(vp)
    st = math.sqrt(vt)
    if sp > TINY and st > TINY:
        cov = sum((p - mp) * (t - mt) for p, t in zip(p_vals, t_vals)) / nf
        r: Optional[float] = cov / (sp * st)
    else:
        r = None

    if not math.isfinite(mse) or not math.isfinite(rmse) or (r is not None and not math.isfinite(r)):
        raise FloatingPointError("Non-finite summary metric computed for pretrain curves")
    return {"mse": mse, "rmse": rmse, "r": r}


def compute_code_sha256(repo_root: Path) -> Dict[str, str]:
    """Compute SHA-256 digests of the five source files governing control runs."""
    root = Path(repo_root)
    return {
        name: sha256((root / rel).read_bytes()).hexdigest()
        for name, rel in CODE_FILES.items()
    }


def run_dir_for(out_root: Path, variant: str, task: train_grid.GridTask, smoke: bool) -> Path:
    """Resolve canonical run directory path without creating it."""
    _validate_variant(variant)
    base = Path(out_root) / "smoke" / variant if smoke else Path(out_root) / variant
    return base / train_grid.run_dir_name(task)


# --------------------------------------------------------------------------- atomic I/O
def atomic_write_predictions_csv(
    path: Path,
    years: Sequence[int],
    truth: Sequence[float],
    preds: Mapping[str, Sequence[float]],
) -> None:
    """Validate and atomically write predictions.csv with header year,truth,pre,post (34 rows)."""
    year_list = [int(y) for y in years]
    if tuple(year_list) != djf.GODAS_YEARS:
        raise ValueError(
            f"predictions.csv years must be strictly ascending 1984..2017 (34 rows); "
            f"got {len(year_list)} rows"
        )
    if len(truth) != djf.GODAS_EVAL_ROWS:
        raise ValueError(f"Expected {djf.GODAS_EVAL_ROWS} truth values, got {len(truth)}")
    for stage in STAGES:
        if stage not in preds:
            raise ValueError(f"Missing predictions for stage {stage!r}")
        if len(preds[stage]) != djf.GODAS_EVAL_ROWS:
            raise ValueError(
                f"Expected {djf.GODAS_EVAL_ROWS} predictions for stage {stage!r}, "
                f"got {len(preds[stage])}"
            )

    rows: List[List[Any]] = []
    for idx, year in enumerate(year_list):
        values = [
            float(truth[idx]),
            float(preds["pre"][idx]),
            float(preds["post"][idx]),
        ]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Non-finite value in predictions.csv at year {year}")
        rows.append([year] + [repr(v) for v in values])

    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(list(PREDICTIONS_HEADER))
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def atomic_write_pretrain_curves_npz(
    path: Path,
    *,
    epochs: Sequence[int],
    soda_rows: Sequence[int],
    soda_truth: Sequence[float],
    soda_pred: Sequence[Sequence[float]],
    cmip5_rows: Sequence[int],
    cmip5_truth: Sequence[float],
    cmip5_pred: Sequence[Sequence[float]],
) -> None:
    """Atomically persist pretraining checkpoint curves to an uncompressed .npz archive."""
    import numpy as np

    k = len(epochs)
    n_soda = len(soda_rows)
    n_cmip = len(cmip5_rows)

    epochs_arr = np.asarray(epochs, dtype=np.int32)
    soda_rows_arr = np.asarray(soda_rows, dtype=np.int32)
    soda_truth_arr = np.asarray(soda_truth, dtype=np.float32)
    cmip5_rows_arr = np.asarray(cmip5_rows, dtype=np.int32)
    cmip5_truth_arr = np.asarray(cmip5_truth, dtype=np.float32)

    if k == 0:
        soda_pred_arr = np.empty((0, n_soda), dtype=np.float32)
        cmip5_pred_arr = np.empty((0, n_cmip), dtype=np.float32)
    else:
        soda_pred_arr = np.asarray(soda_pred, dtype=np.float32)
        cmip5_pred_arr = np.asarray(cmip5_pred, dtype=np.float32)

    if epochs_arr.shape != (k,):
        raise ValueError(f"Unexpected epochs shape: {epochs_arr.shape}")
    if soda_rows_arr.shape != (n_soda,) or soda_truth_arr.shape != (n_soda,):
        raise ValueError("SODA curve rows/truth shape mismatch")
    if soda_pred_arr.shape != (k, n_soda):
        raise ValueError(f"Expected soda_pred shape ({k}, {n_soda}), got {soda_pred_arr.shape}")
    if cmip5_rows_arr.shape != (n_cmip,) or cmip5_truth_arr.shape != (n_cmip,):
        raise ValueError("CMIP5 subset curve rows/truth shape mismatch")
    if cmip5_pred_arr.shape != (k, n_cmip):
        raise ValueError(f"Expected cmip5_pred shape ({k}, {n_cmip}), got {cmip5_pred_arr.shape}")

    for name, arr in (
        ("soda_truth", soda_truth_arr),
        ("soda_pred", soda_pred_arr),
        ("cmip5_truth", cmip5_truth_arr),
        ("cmip5_pred", cmip5_pred_arr),
    ):
        if arr.size > 0 and not bool(np.isfinite(arr).all()):
            raise FloatingPointError(f"Non-finite values in pretrain_curves array {name}")

    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            np.savez(
                handle,
                epochs=epochs_arr,
                soda_rows=soda_rows_arr,
                soda_truth=soda_truth_arr,
                soda_pred=soda_pred_arr,
                cmip5_rows=cmip5_rows_arr,
                cmip5_truth=cmip5_truth_arr,
                cmip5_pred=cmip5_pred_arr,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


# --------------------------------------------------------------------------- backend
class LeadControlsBackend:
    """Real PyTorch/NumPy/SciPy backend for lead control runs (all 3rd-party imports lazy)."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self.repo_root = Path(repo_root)

    def get_versions(self) -> Dict[str, Optional[str]]:
        import numpy as np
        import scipy
        import torch

        return {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "scipy": str(scipy.__version__),
        }

    def configure_runtime(self, threads: int, seed: int) -> None:
        import torch

        torch.set_num_threads(int(threads))
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(int(seed))

    def build_model(self, variant: str, seed: int) -> Tuple[Any, int]:
        import torch

        root_str = str(self.repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from models.lead_controls import count_parameters, make_model

        torch.manual_seed(int(seed))
        model = make_model(variant)
        param_count = count_parameters(model, real_equivalent=True)
        if param_count <= 0:
            raise ValueError(f"Model {variant!r} has non-positive parameter count: {param_count}")
        return model, param_count

    def clone_model(self, model: Any) -> Any:
        return deepcopy(model)

    def load_training_source(
        self,
        data_dir: Path,
        source: str,
        task: train_grid.GridTask,
        smoke: bool,
    ) -> Tuple[Any, Any, int]:
        return train_grid.load_training_source(data_dir, source, task, smoke)

    def load_godas(self, data_dir: Path, task: train_grid.GridTask) -> Tuple[Any, Any, int]:
        return train_grid.load_godas(data_dir, task)

    def subset_dataset(
        self,
        dataset: Tuple[Any, Any, int],
        rows: Sequence[int],
    ) -> Tuple[Any, Any, int]:
        import torch

        x, y, n_rows = dataset
        row_list = [int(r) for r in rows]
        if not row_list:
            raise ValueError("Monitor subset rows must be non-empty")
        idx = torch.tensor(row_list, dtype=torch.long)
        if int(idx.min().item()) < 0 or int(idx.max().item()) >= int(n_rows):
            raise ValueError(f"Monitor subset indices out of bounds for n_rows={n_rows}")
        return x[idx], y[idx], int(len(row_list))

    def fit_stage(
        self,
        model: Any,
        dataset: Tuple[Any, Any, int],
        stage_name: str,
        epochs: int,
        lr: float,
        batch_size: int,
        weight_decay: float,
        grad_clip: float,
        order_seed: int,
        checkpoint_epochs: Sequence[int] = (),
        on_checkpoint: Optional[Callable[[int, Any], None]] = None,
    ) -> List[float]:
        import torch
        from torch import nn
        import torch.nn.functional as F

        x, y, n_rows = dataset
        if int(len(x)) != n_rows or int(len(y)) != n_rows or n_rows <= 0:
            raise ValueError(f"Invalid dataset sizes for stage {stage_name}: {n_rows}")

        ckpt_set = set(int(e) for e in checkpoint_epochs)

        torch.manual_seed(int(order_seed))
        generator = torch.Generator().manual_seed(int(order_seed))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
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
                bs = int(len(batch_idx))
                optimizer.zero_grad(set_to_none=True)
                pred = model(xb)
                if pred.ndim != 1 or tuple(pred.shape) != (bs,):
                    raise ValueError(
                        f"Model output shape mismatch in {stage_name}: "
                        f"expected ({bs},), got {tuple(pred.shape)}"
                    )
                if not bool(torch.isfinite(pred).all().item()):
                    raise FloatingPointError(
                        f"Non-finite model output in {stage_name} at epoch {epoch + 1}"
                    )
                loss = F.mse_loss(pred, yb)
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError(
                        f"Non-finite training loss in {stage_name} at epoch {epoch + 1}"
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), float(grad_clip), error_if_nonfinite=True
                )
                optimizer.step()
                total_sq_err += float(loss.item()) * bs
                seen += bs

            epoch_mse = total_sq_err / float(seen)
            if not math.isfinite(epoch_mse):
                raise FloatingPointError(
                    f"Non-finite epoch MSE in {stage_name} at epoch {epoch + 1}"
                )
            losses.append(epoch_mse)
            print(
                f"{stage_name} {epoch + 1}/{epochs} n={n_rows} "
                f"train_mse={epoch_mse:.6f} seconds={time.perf_counter() - t0:.2f}",
                flush=True,
            )

            epoch_num = epoch + 1
            if on_checkpoint is not None and epoch_num in ckpt_set:
                # Strictly isolate RNG state and train/eval mode around monitoring.
                was_training = model.training
                torch_rng_state = torch.get_rng_state()
                py_rng_state = random.getstate()
                try:
                    model.eval()
                    on_checkpoint(epoch_num, model)
                finally:
                    random.setstate(py_rng_state)
                    torch.set_rng_state(torch_rng_state)
                    model.train(was_training)

        return losses

    def freeze_and_save_weights(
        self,
        models: Mapping[str, Any],
        run_dir: Path,
    ) -> Dict[str, str]:
        import torch

        saved: Dict[str, str] = {}
        for stage in STAGES:
            net = models[stage]
            net.eval()
            net.requires_grad_(False)
            fname = WEIGHT_FILENAMES[stage]
            target_path = run_dir / fname
            tmp_path = run_dir / f".{fname}.tmp"
            try:
                with tmp_path.open("wb") as handle:
                    torch.save(net.state_dict(), handle)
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
                raise IOError(f"Saved weight snapshot is empty or missing: {target_path}")
            saved[stage] = fname
        return saved

    def save_pretrain_curves(self, path: Path, curves_data: Mapping[str, Any]) -> None:
        atomic_write_pretrain_curves_npz(
            path,
            epochs=curves_data["epochs"],
            soda_rows=curves_data["soda_rows"],
            soda_truth=curves_data["soda_truth"],
            soda_pred=curves_data["soda_pred"],
            cmip5_rows=curves_data["cmip5_rows"],
            cmip5_truth=curves_data["cmip5_truth"],
            cmip5_pred=curves_data["cmip5_pred"],
        )

    def extract_truth(self, dataset: Tuple[Any, Any, int]) -> List[float]:
        _, y, n_rows = dataset
        values = [float(v) for v in y.detach().cpu().tolist()]
        if len(values) != n_rows or not all(math.isfinite(v) for v in values):
            raise ValueError("Invalid or non-finite truth labels")
        return values

    def predict(
        self,
        model: Any,
        dataset: Tuple[Any, Any, int],
        batch_size: int,
    ) -> List[float]:
        import torch

        x, _, n_rows = dataset
        model.eval()
        outputs: List[float] = []
        with torch.inference_mode():
            for batch_idx in torch.arange(n_rows).split(int(batch_size)):
                xb = x[batch_idx]
                bs = int(len(batch_idx))
                pred = model(xb)
                if pred.ndim != 1 or tuple(pred.shape) != (bs,):
                    raise ValueError(
                        f"Eval output shape mismatch: expected ({bs},), got {tuple(pred.shape)}"
                    )
                if not bool(torch.isfinite(pred).all().item()):
                    raise FloatingPointError("Non-finite prediction during inference")
                outputs.extend(float(v) for v in pred.detach().cpu().tolist())

        if len(outputs) != n_rows or not all(math.isfinite(v) for v in outputs):
            raise FloatingPointError("Invalid or non-finite prediction vector")
        return outputs


# --------------------------------------------------------------------------- run orchestration
def _initial_record(
    variant: str,
    task: train_grid.GridTask,
    spec: Dict[str, Any],
    smoke: bool,
    threads: int,
    pre_epochs: int,
    ft_epochs: int,
) -> Dict[str, Any]:
    sources = train_grid.SOURCES
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "variant": variant,
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "seed": task.seed,
        "months": train_grid.MONTHS,
        "target_months": list(spec["target_months"]),
        "input_slice": list(spec["input_slice"]),
        "label_kind": spec["label_kind"],
        "train_label_source": "archive_3mv",
        "godas_label_file": sources["GODAS"]["label"],
        "input_files": {s: sources[s]["input"] for s in ("CMIP5", "SODA", "GODAS")},
        "label_files": {s: sources[s]["label"] for s in ("CMIP5", "SODA", "GODAS")},
        "n_train": {"CMIP5": None, "SODA": None},
        "n_eval": None if smoke else djf.GODAS_EVAL_ROWS,
        "parameters": None,
        "pre_epochs": int(pre_epochs),
        "ft_epochs": int(ft_epochs),
        "pre_lr": djf.DEFAULT_PRE_LR,
        "ft_lr": djf.DEFAULT_FT_LR,
        "pre_batch_size": djf.DEFAULT_PRE_BATCH_SIZE,
        "ft_batch_size": djf.DEFAULT_FT_BATCH_SIZE,
        "weight_decay": djf.DEFAULT_WEIGHT_DECAY,
        "grad_clip": djf.DEFAULT_GRAD_CLIP,
        "train_mse": {s: [] for s in STAGES},
        "final_train_mse": {},
        "pretrain_curves": None,
        "weights": {},
        "weights_saved_before_eval": False,
        "predictions_file": None if smoke else "predictions.csv",
        "smoke": bool(smoke),
        "threads": int(threads),
        "versions": None,
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None,
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
        "elapsed_seconds": {"pre": 0.0, "post": 0.0, "eval": 0.0, "total": 0.0},
        "code_sha256": None,
    }


def _write_failed(
    run_dir: Path,
    record: Dict[str, Any],
    variant: str,
    task: train_grid.GridTask,
    exc: BaseException,
) -> None:
    error = f"{type(exc).__name__}: {exc}"
    full = dict(record, status="failed", variant=variant, task_id=task.task_id, error=error)
    minimal = {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "variant": variant,
        "task_id": task.task_id,
        "error": error,
    }
    for payload in (full, minimal):
        try:
            djf.atomic_write_json(run_dir / "failed.json", payload)
            return
        except Exception:
            continue


def load_completed(run_dir: Path, smoke: bool) -> Dict[str, Any]:
    """Read and validate a completed lead_controls_v1 run.json."""
    rd = Path(run_dir)
    if (rd / "failed.json").exists():
        raise ValueError(f"{rd} contains failed.json")

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant {token!r} in {rd / 'run.json'}")

    info = json.loads((rd / "run.json").read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(info, dict):
        raise ValueError(f"{rd / 'run.json'} top-level payload is not an object")
    if info.get("schema_version") != SCHEMA_VERSION or info.get("status") != "completed":
        raise ValueError(f"{rd} is not a completed {SCHEMA_VERSION} run")
    if info.get("smoke") is not bool(smoke):
        raise ValueError(f"{rd} has smoke={info.get('smoke')!r}, expected {bool(smoke)}")
    if info.get("variant") not in VARIANTS:
        raise ValueError(f"{rd} has invalid variant {info.get('variant')!r}")
    if info.get("weights") != WEIGHT_FILENAMES or info.get("weights_saved_before_eval") is not True:
        raise ValueError(f"{rd} has incomplete weight metadata")
    for fname in list(WEIGHT_FILENAMES.values()) + [CURVES_FILENAME]:
        fpath = rd / fname
        if not fpath.is_file() or fpath.stat().st_size <= 0:
            raise ValueError(f"{rd} missing or empty artifact: {fname}")

    pred_path = rd / "predictions.csv"
    if smoke:
        if pred_path.exists():
            raise ValueError(f"{rd} smoke run unexpectedly contains predictions.csv")
    else:
        if not pred_path.is_file() or pred_path.stat().st_size <= 0:
            raise ValueError(f"{rd} formal run missing or empty predictions.csv")
    return info


def run_task(
    variant: str,
    task_id: int,
    out_root: Any,
    data_dir: Any,
    threads: int = 1,
    smoke: bool = False,
    backend: Optional[Any] = None,
    repo_root: Path = REPO_ROOT,
    checkpoint_epochs: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Train and (formally) evaluate one lead-control task. Never overwrites existing runs."""
    _validate_variant(variant)
    task = decode_control_task(task_id)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")

    smoke = bool(smoke)
    spec = train_grid.window_spec(task.lead, task.month)
    pre_ep, ft_ep = (
        (djf.SMOKE_EPOCHS, djf.SMOKE_EPOCHS)
        if smoke
        else (djf.DEFAULT_PRE_EPOCHS, djf.DEFAULT_FT_EPOCHS)
    )
    ckpt_epochs = _resolve_checkpoint_epochs(pre_ep, smoke, checkpoint_epochs)

    run_dir = run_dir_for(Path(out_root), variant, task, smoke)
    run_dir.mkdir(parents=True, exist_ok=False)  # FileExistsError if present; never overwrites

    record = _initial_record(variant, task, spec, smoke, threads, pre_ep, ft_ep)
    t_total = time.perf_counter()

    try:
        record["code_sha256"] = compute_code_sha256(Path(repo_root))
        be = backend if backend is not None else LeadControlsBackend(repo_root=Path(repo_root))
        record["versions"] = dict(be.get_versions())
        be.configure_runtime(int(threads), task.seed)

        model, n_params = be.build_model(variant, task.seed)
        record["parameters"] = int(n_params)

        def load(source: str) -> Tuple[Any, Any, int]:
            data = be.load_training_source(Path(data_dir), source, task, smoke)
            expected = len(train_grid._rows_for(source, task, smoke))
            if int(data[2]) != expected:
                raise ValueError(f"{source}: n_train {data[2]} != expected {expected}")
            record["n_train"][source] = int(data[2])
            return data

        cmip = load("CMIP5")
        # SODA is loaded read-only before CMIP5 pretraining purely for checkpoint monitoring;
        # it is never used for gradients, selection, or early stopping during stage "pre".
        soda = load("SODA")

        cmip_segment = int(train_grid.SOURCES["CMIP5"]["segment"])
        cmip_mon_rows = cmip5_monitor_rows(
            int(cmip[2]),
            cmip_segment,
            per_member=CMIP5_MONITOR_PER_MEMBER,
            smoke=smoke,
        )
        soda_row_ids = list(range(int(soda[2])))
        cmip_monitor = be.subset_dataset(cmip, cmip_mon_rows)

        soda_truth = be.extract_truth(soda)
        cmip_mon_truth = be.extract_truth(cmip_monitor)

        recorded_epochs: List[int] = []
        soda_preds_by_ckpt: List[List[float]] = []
        cmip_preds_by_ckpt: List[List[float]] = []
        soda_mse_curve: List[float] = []
        soda_rmse_curve: List[float] = []
        soda_r_curve: List[Optional[float]] = []
        cmip_mse_curve: List[float] = []
        cmip_rmse_curve: List[float] = []
        cmip_r_curve: List[Optional[float]] = []

        def on_pretrain_checkpoint(epoch_num: int, current_model: Any) -> None:
            soda_pred = be.predict(current_model, soda, djf.DEFAULT_FT_BATCH_SIZE)
            cmip_pred = be.predict(current_model, cmip_monitor, djf.DEFAULT_FT_BATCH_SIZE)
            soda_m = _curve_metrics(soda_pred, soda_truth)
            cmip_m = _curve_metrics(cmip_pred, cmip_mon_truth)

            recorded_epochs.append(int(epoch_num))
            soda_preds_by_ckpt.append(soda_pred)
            cmip_preds_by_ckpt.append(cmip_pred)
            soda_mse_curve.append(float(soda_m["mse"]))
            soda_rmse_curve.append(float(soda_m["rmse"]))
            soda_r_curve.append(soda_m["r"])
            cmip_mse_curve.append(float(cmip_m["mse"]))
            cmip_rmse_curve.append(float(cmip_m["rmse"]))
            cmip_r_curve.append(cmip_m["r"])

        # Stage 1: CMIP5 pretraining (order_seed = task.seed).
        t_pre = time.perf_counter()
        pre_losses = be.fit_stage(
            model=model,
            dataset=cmip,
            stage_name="pre",
            epochs=pre_ep,
            lr=djf.DEFAULT_PRE_LR,
            batch_size=djf.DEFAULT_PRE_BATCH_SIZE,
            weight_decay=djf.DEFAULT_WEIGHT_DECAY,
            grad_clip=djf.DEFAULT_GRAD_CLIP,
            order_seed=task.seed,
            checkpoint_epochs=ckpt_epochs,
            on_checkpoint=on_pretrain_checkpoint if ckpt_epochs else None,
        )
        record["train_mse"]["pre"] = djf._validate_stage_mse("pre", pre_losses, pre_ep)
        record["elapsed_seconds"]["pre"] = float(max(0.0, time.perf_counter() - t_pre))

        if tuple(recorded_epochs) != ckpt_epochs:
            raise RuntimeError(
                f"Recorded checkpoint epochs {tuple(recorded_epochs)} != expected {ckpt_epochs}"
            )

        curves_path = run_dir / CURVES_FILENAME
        be.save_pretrain_curves(
            curves_path,
            {
                "epochs": recorded_epochs,
                "soda_rows": soda_row_ids,
                "soda_truth": soda_truth,
                "soda_pred": soda_preds_by_ckpt,
                "cmip5_rows": cmip_mon_rows,
                "cmip5_truth": cmip_mon_truth,
                "cmip5_pred": cmip_preds_by_ckpt,
            },
        )
        record["pretrain_curves"] = {
            "file": CURVES_FILENAME,
            "epochs": list(recorded_epochs),
            "soda_n": int(len(soda_row_ids)),
            "cmip5_subset_n": int(len(cmip_mon_rows)),
            "cmip5_monitor_per_member": int(CMIP5_MONITOR_PER_MEMBER),
            "soda_mse": soda_mse_curve,
            "soda_rmse": soda_rmse_curve,
            "soda_r": soda_r_curve,
            "cmip5_subset_mse": cmip_mse_curve,
            "cmip5_subset_rmse": cmip_rmse_curve,
            "cmip5_subset_r": cmip_r_curve,
        }

        pre_model = be.clone_model(model)
        del cmip
        del cmip_monitor

        # Stage 2: SODA fine-tuning (order_seed = task.seed + 1).
        t_post = time.perf_counter()
        post_losses = be.fit_stage(
            model=model,
            dataset=soda,
            stage_name="post",
            epochs=ft_ep,
            lr=djf.DEFAULT_FT_LR,
            batch_size=djf.DEFAULT_FT_BATCH_SIZE,
            weight_decay=djf.DEFAULT_WEIGHT_DECAY,
            grad_clip=djf.DEFAULT_GRAD_CLIP,
            order_seed=task.seed + 1,
        )
        record["train_mse"]["post"] = djf._validate_stage_mse("post", post_losses, ft_ep)
        record["elapsed_seconds"]["post"] = float(max(0.0, time.perf_counter() - t_post))
        del soda

        # Freeze and persist pre.pt and post.pt BEFORE GODAS may be opened.
        models = {"pre": pre_model, "post": model}
        saved = be.freeze_and_save_weights(models, run_dir)
        for stage, fname in WEIGHT_FILENAMES.items():
            wpath = run_dir / fname
            if saved.get(stage) != fname or not wpath.is_file() or wpath.stat().st_size <= 0:
                raise IOError(f"Weight snapshot missing or empty before evaluation: {wpath}")
        if not curves_path.is_file() or curves_path.stat().st_size <= 0:
            raise IOError(f"Pretrain curves file missing or empty before evaluation: {curves_path}")

        record["weights"] = {s: saved[s] for s in STAGES}
        record["weights_saved_before_eval"] = True
        record["final_train_mse"] = {s: record["train_mse"][s][-1] for s in STAGES}

        # Formal GODAS evaluation (strictly forbidden in --smoke).
        if not smoke:
            t_eval = time.perf_counter()
            godas = be.load_godas(Path(data_dir), task)
            if int(godas[2]) != djf.GODAS_EVAL_ROWS:
                raise ValueError(f"Expected {djf.GODAS_EVAL_ROWS} GODAS rows, got {godas[2]}")
            truth = be.extract_truth(godas)
            preds = {
                s: be.predict(models[s], godas, djf.DEFAULT_FT_BATCH_SIZE)
                for s in STAGES
            }
            atomic_write_predictions_csv(
                run_dir / "predictions.csv",
                djf.GODAS_YEARS,
                truth,
                preds,
            )
            record["elapsed_seconds"]["eval"] = float(max(0.0, time.perf_counter() - t_eval))

        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        record["status"] = "completed"
        djf.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        djf._cleanup_tmp_files(run_dir)
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        _write_failed(run_dir, record, variant, task, exc)
        raise


# --------------------------------------------------------------------------- CLI
def _task_id_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid task id {text!r}")
    if not (MIN_TASK_ID <= value <= MAX_TASK_ID):
        raise argparse.ArgumentTypeError(
            f"task id must be in {MIN_TASK_ID}..{MAX_TASK_ID} (L=2..23), got {value}"
        )
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train one lead-dependent Niño3.4 control task (L=2..23, months=3)."
    )
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument(
        "--task-id",
        type=_task_id_arg,
        required=True,
        help=f"task id in {MIN_TASK_ID}..{MAX_TASK_ID} (L=2..23, M=1..12, S=42/43/44)",
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out-root", type=Path, default=Path("runs/controls-new"))
    parser.add_argument("--threads", type=_positive_int, default=1)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="first 8 CMIP5/SODA rows, 1 epoch each, no GODAS; output under <out-root>/smoke/<variant>/",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_task(
        variant=args.variant,
        task_id=args.task_id,
        out_root=args.out_root,
        data_dir=args.data,
        threads=args.threads,
        smoke=args.smoke,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
