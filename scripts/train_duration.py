"""Long-lead pretraining-duration x dropout training grid (L=13..23, M=1..12, S=42..44).

Completes the 396-task long-lead factorial grid (task_id 432..827) comparing
short (8-epoch) vs long (24-epoch) CMIP5 pretraining with and without Dropout
(``fno_tf`` vs ``drop_tf``, both 75,155 parameters), followed by SODA fine-tuning
(10 epochs) and post-freeze GODAS evaluation (1984..2017, 34 rows):

- Old 4 leads ``(15, 18, 21, 23)`` already have ``drop24`` in ``controls-v1``;
  each task trains 4 active trajectories:
  ``plain08_pre``, ``plain08_ft``, ``drop08_pre``, ``drop08_ft``.
- Extra 7 leads ``(13, 14, 16, 17, 19, 20, 22)`` train 6 active trajectories:
  ``plain08_pre``, ``plain08_ft``, ``drop08_pre``, ``drop08_ft``,
  ``drop24_pre``, ``drop24_ft`` (single 24-epoch ``drop_tf`` pretraining with
  an RNG/mode-isolated epoch-8 snapshot).

Design invariants:
- Python 3.9 compatible; top-level imports use only the standard library plus
  ``scripts.train_grid`` and ``scripts.lead_controls``. Third-party libraries
  (torch, numpy, scipy) are imported lazily.
- Never loads prior runs, weights, or predictions; only reads CMIP5, SODA, and
  (strictly after freezing and saving all active weights) GODAS.
- Existing run directories are never overwritten. Failures clean up ``*.tmp``
  files, write ``failed.json`` (never ``run.json``), and re-raise.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts import lead_controls as lc  # noqa: E402
from scripts import train_grid  # noqa: E402

djf = train_grid.djf

SCHEMA_VERSION = "duration_v1"
MIN_TASK_ID = 432
MAX_TASK_ID = 827
N_TASKS = MAX_TASK_ID - MIN_TASK_ID + 1  # 396 (11 leads x 12 months x 3 seeds)

OLD_DROP24_LEADS: Tuple[int, ...] = (15, 18, 21, 23)
EXTRA_DROP24_LEADS: Tuple[int, ...] = (13, 14, 16, 17, 19, 20, 22)
LONG_LEADS: Tuple[int, ...] = tuple(range(13, 24))

PLAIN_VARIANT = "fno_tf"
DROP_VARIANT = "drop_tf"
VARIANTS: Dict[str, str] = {"plain": PLAIN_VARIANT, "drop": DROP_VARIANT}
EXPECTED_PARAMETERS = 75155

PRE_SHORT_EPOCHS = 8
PRE_LONG_EPOCHS = 24
FT_EPOCHS = djf.DEFAULT_FT_EPOCHS  # 10

OLD_KEYS: Tuple[str, ...] = (
    "plain08_pre",
    "plain08_ft",
    "drop08_pre",
    "drop08_ft",
)
EXTRA_KEYS: Tuple[str, ...] = (
    "plain08_pre",
    "plain08_ft",
    "drop08_pre",
    "drop08_ft",
    "drop24_pre",
    "drop24_ft",
)

CODE_FILES: Tuple[str, ...] = (
    "scripts/train_duration.py",
    "scripts/train_djf.py",
    "scripts/train_grid.py",
    "scripts/lead_controls.py",
    "models/lead_controls.py",
    "models/factorial.py",
)


# --------------------------------------------------------------------------- validation & helpers
def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check(cond: bool, msg: str, exc_cls: type = ValueError) -> None:
    if not cond:
        raise exc_cls(msg)


def _check_pos_int(name: str, value: Any) -> int:
    _check(_is_int(value) and value >= 1, f"{name} must be a positive integer, got {value!r}")
    return int(value)


def decode_duration_task(task_id: int) -> train_grid.GridTask:
    """Decode a duration-grid task_id in 432..827 (L=13..23, M=1..12, S=42..44)."""
    _check(
        _is_int(task_id) and MIN_TASK_ID <= task_id <= MAX_TASK_ID,
        f"task_id must be an integer in {MIN_TASK_ID}..{MAX_TASK_ID} (L=13..23), got {task_id!r}",
    )
    task = train_grid.decode_task(task_id)
    _check(
        task.lead in LONG_LEADS,
        f"Duration tasks require lead in 13..23, got {task.lead}",
    )
    return task


def needs_drop24(lead: int) -> bool:
    """Return True iff lead is in EXTRA_DROP24_LEADS (needs 24-epoch drop_tf trajectory)."""
    _check(
        _is_int(lead) and (lead in OLD_DROP24_LEADS or lead in EXTRA_DROP24_LEADS),
        f"lead must be an integer in 13..23, got {lead!r}",
    )
    return lead in EXTRA_DROP24_LEADS


def active_keys_for_lead(lead: int) -> Tuple[str, ...]:
    """Return active weight/prediction keys for a long lead (4 for old leads, 6 for extra)."""
    return EXTRA_KEYS if needs_drop24(lead) else OLD_KEYS


def _prepare_for_finetune(model: Any) -> Any:
    """Ensure a freshly cloned pretraining snapshot has gradients enabled and train mode set."""
    req_grad = getattr(model, "requires_grad_", None)
    if callable(req_grad):
        req_grad(True)
    train_fn = getattr(model, "train", None)
    if callable(train_fn):
        train_fn(True)
    return model


def _sha256_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def compute_code_sha256(repo_root: Path) -> Dict[str, str]:
    """Compute SHA-256 digests of the six source files governing duration runs."""
    root = Path(repo_root)
    return {rel: _sha256_file(root / rel) for rel in CODE_FILES}


def _atomic_write_bin(path: Path, writer: Callable[[Any], None]) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    try:
        with tmp.open("wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _write_failed(
    run_dir: Path,
    record: Dict[str, Any],
    task: train_grid.GridTask,
    exc: BaseException,
) -> None:
    err = f"{type(exc).__name__}: {exc}"
    full = dict(record, status="failed", task_id=task.task_id, error=err)
    minimal = {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "task_id": task.task_id,
        "error": err,
    }
    for payload in (full, minimal):
        try:
            djf.atomic_write_json(run_dir / "failed.json", payload)
            return
        except Exception:
            continue


# --------------------------------------------------------------------------- backend
class DurationBackend(lc.LeadControlsBackend):
    """Extends LeadControlsBackend with multi-key weight freezing and npz export."""

    def get_versions(self) -> Dict[str, Optional[str]]:
        import numpy as np
        import torch

        try:
            import scipy

            scipy_version: Optional[str] = str(scipy.__version__)
        except ImportError:
            scipy_version = None
        return {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "scipy": scipy_version,
        }

    def freeze_and_save_weights(
        self,
        models: Mapping[str, Any],
        run_dir: Path,
        keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, str]:
        import torch

        key_list = tuple(keys) if keys is not None else tuple(models.keys())
        _check(len(key_list) > 0, "freeze_and_save_weights requires at least one key")
        target_dir = Path(run_dir)
        saved: Dict[str, str] = {}
        for key in key_list:
            _check(key in models, f"Missing model for key {key!r}")
            net = models[key]
            net.eval()
            net.requires_grad_(False)
            fname = f"{key}.pt"
            target = target_dir / fname
            _atomic_write_bin(target, lambda fh, sd=net.state_dict(): torch.save(sd, fh))
            _check(
                target.is_file() and target.stat().st_size > 0,
                f"Saved weight missing or empty: {target}",
                IOError,
            )
            saved[key] = fname
        return saved

    def save_predictions_npz(
        self,
        path: Path,
        years: Sequence[int],
        truth: Sequence[float],
        preds: Mapping[str, Sequence[float]],
        keys: Sequence[str],
    ) -> None:
        import numpy as np

        yr_tuple = tuple(int(y) for y in years)
        _check(
            yr_tuple == djf.GODAS_YEARS,
            f"years must be 1984..2017 ({djf.GODAS_EVAL_ROWS} rows), got {len(yr_tuple)}",
        )
        key_list = tuple(keys)
        _check(len(key_list) > 0, "save_predictions_npz requires at least one prediction key")
        _check(len(set(key_list)) == len(key_list), f"Duplicate prediction keys: {key_list!r}")
        _check(
            "years" not in key_list and "truth" not in key_list,
            f"Reserved key in prediction keys: {key_list!r}",
        )

        arrays: Dict[str, Any] = {"years": np.asarray(yr_tuple, dtype=np.int32)}
        for k in key_list:
            _check(k in preds, f"Missing predictions for key {k!r}")
        for name, vals in [("truth", truth)] + [(k, preds[k]) for k in key_list]:
            arr = np.asarray(vals, dtype=np.float64)
            _check(
                arr.shape == (djf.GODAS_EVAL_ROWS,) and bool(np.isfinite(arr).all()),
                f"Invalid or non-finite array for {name!r}: shape={arr.shape}",
            )
            arrays[name] = arr
        _atomic_write_bin(Path(path), lambda fh: np.savez(fh, **arrays))


# --------------------------------------------------------------------------- training
def run_task(
    task_id: int,
    out_root: Any,
    data_dir: Any,
    threads: int = 1,
    pre_short_epochs: int = PRE_SHORT_EPOCHS,
    pre_long_epochs: int = PRE_LONG_EPOCHS,
    ft_epochs: int = FT_EPOCHS,
    backend: Optional[Any] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Train one long-lead duration x dropout task; freeze all weights before GODAS."""
    task = decode_duration_task(task_id)
    threads = _check_pos_int("threads", threads)
    pre_short_epochs = _check_pos_int("pre_short_epochs", pre_short_epochs)
    pre_long_epochs = _check_pos_int("pre_long_epochs", pre_long_epochs)
    ft_epochs = _check_pos_int("ft_epochs", ft_epochs)
    _check(
        pre_short_epochs < pre_long_epochs,
        f"pre_short_epochs={pre_short_epochs} must be < pre_long_epochs={pre_long_epochs}",
    )

    has_drop24 = needs_drop24(task.lead)
    active_keys = active_keys_for_lead(task.lead)
    drop_pre_epochs = pre_long_epochs if has_drop24 else pre_short_epochs

    run_dir = Path(out_root) / train_grid.run_dir_name(task)
    run_dir.mkdir(parents=True, exist_ok=False)  # FileExistsError if present; never overwrites

    train_mse_init: Dict[str, List[float]] = {
        "plain_pre": [],
        "drop_pre": [],
        "plain08_ft": [],
        "drop08_ft": [],
    }
    elapsed_init: Dict[str, float] = {
        "plain_pre": 0.0,
        "drop_pre": 0.0,
        "plain08_ft": 0.0,
        "drop08_ft": 0.0,
    }
    if has_drop24:
        train_mse_init["drop24_ft"] = []
        elapsed_init["drop24_ft"] = 0.0
    elapsed_init["eval"] = 0.0
    elapsed_init["total"] = 0.0

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "season": djf.SEASONS[task.month - 1],
        "seed": task.seed,
        "parameters": None,
        "months": train_grid.MONTHS,
        "n_eval": djf.GODAS_EVAL_ROWS,
        "n_train": {"CMIP5": None, "SODA": None},
        "pre_epochs": {"plain": pre_short_epochs, "drop": drop_pre_epochs},
        "ft_epochs": ft_epochs,
        "pre_lr": djf.DEFAULT_PRE_LR,
        "ft_lr": djf.DEFAULT_FT_LR,
        "pre_batch_size": djf.DEFAULT_PRE_BATCH_SIZE,
        "ft_batch_size": djf.DEFAULT_FT_BATCH_SIZE,
        "weight_decay": djf.DEFAULT_WEIGHT_DECAY,
        "grad_clip": djf.DEFAULT_GRAD_CLIP,
        "threads": threads,
        "train_mse": train_mse_init,
        "weights_saved_before_eval": False,
        "weights": {},
        "weight_sha256": {},
        "output_sha256": {},
        "code_sha256": None,
        "predictions_file": "predictions.npz",
        "include_drop24": bool(has_drop24),
        "variants": dict(VARIANTS),
        "elapsed_seconds": elapsed_init,
        "versions": None,
        "slurm_job_id": os.getenv("SLURM_JOB_ID") or None,
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID") or None,
    }

    t_total = time.perf_counter()
    try:
        be = backend if backend is not None else DurationBackend(repo_root=Path(repo_root))
        record["code_sha256"] = compute_code_sha256(Path(repo_root))
        record["versions"] = dict(be.get_versions())
        be.configure_runtime(threads, task.seed)

        reg = {
            "weight_decay": djf.DEFAULT_WEIGHT_DECAY,
            "grad_clip": djf.DEFAULT_GRAD_CLIP,
        }

        def load_src(source: str) -> Tuple[Any, Any, int]:
            ds = be.load_training_source(Path(data_dir), source, task, False)
            expected = len(train_grid._rows_for(source, task, False))
            _check(int(ds[2]) == expected, f"{source}: n_train {ds[2]} != expected {expected}")
            record["n_train"][source] = int(ds[2])
            return ds

        # 1. Load CMIP5 and pretrain plain (fno_tf) for pre_short_epochs.
        cmip = load_src("CMIP5")
        plain_model, n_plain = be.build_model(PLAIN_VARIANT, task.seed)
        _check(
            _is_int(n_plain) and n_plain == EXPECTED_PARAMETERS,
            f"{PLAIN_VARIANT} parameter count {n_plain!r} != expected {EXPECTED_PARAMETERS}",
        )
        t0 = time.perf_counter()
        plain_pre_losses = be.fit_stage(
            model=plain_model,
            dataset=cmip,
            stage_name="plain_pre",
            epochs=pre_short_epochs,
            lr=djf.DEFAULT_PRE_LR,
            batch_size=djf.DEFAULT_PRE_BATCH_SIZE,
            order_seed=task.seed,
            checkpoint_epochs=(),
            on_checkpoint=None,
            **reg,
        )
        record["elapsed_seconds"]["plain_pre"] = float(max(0.0, time.perf_counter() - t0))
        record["train_mse"]["plain_pre"] = djf._validate_stage_mse(
            "plain_pre", plain_pre_losses, pre_short_epochs
        )
        plain08_pre = be.clone_model(plain_model)
        del plain_model

        # 2. Pretrain drop (drop_tf) on CMIP5 (8 epochs for old leads, 24 with ep-8 ckpt for extra).
        drop_model, n_drop = be.build_model(DROP_VARIANT, task.seed)
        _check(
            _is_int(n_drop) and n_drop == EXPECTED_PARAMETERS and n_drop == n_plain,
            f"{DROP_VARIANT} parameter count {n_drop!r} != expected {EXPECTED_PARAMETERS}",
        )
        record["parameters"] = int(n_plain)

        drop24_pre: Any = None
        if has_drop24:
            captured: List[Any] = []
            t0 = time.perf_counter()
            drop_pre_losses = be.fit_stage(
                model=drop_model,
                dataset=cmip,
                stage_name="drop_pre",
                epochs=pre_long_epochs,
                lr=djf.DEFAULT_PRE_LR,
                batch_size=djf.DEFAULT_PRE_BATCH_SIZE,
                order_seed=task.seed,
                checkpoint_epochs=(pre_short_epochs,),
                on_checkpoint=(
                    lambda ep, m: captured.append(be.clone_model(m))
                    if ep == pre_short_epochs
                    else None
                ),
                **reg,
            )
            record["elapsed_seconds"]["drop_pre"] = float(max(0.0, time.perf_counter() - t0))
            record["train_mse"]["drop_pre"] = djf._validate_stage_mse(
                "drop_pre", drop_pre_losses, pre_long_epochs
            )
            _check(
                len(captured) == 1,
                f"Expected 1 epoch-{pre_short_epochs} snapshot, got {len(captured)}",
                RuntimeError,
            )
            drop08_pre = captured[0]
            drop24_pre = be.clone_model(drop_model)
        else:
            t0 = time.perf_counter()
            drop_pre_losses = be.fit_stage(
                model=drop_model,
                dataset=cmip,
                stage_name="drop_pre",
                epochs=pre_short_epochs,
                lr=djf.DEFAULT_PRE_LR,
                batch_size=djf.DEFAULT_PRE_BATCH_SIZE,
                order_seed=task.seed,
                checkpoint_epochs=(),
                on_checkpoint=None,
                **reg,
            )
            record["elapsed_seconds"]["drop_pre"] = float(max(0.0, time.perf_counter() - t0))
            record["train_mse"]["drop_pre"] = djf._validate_stage_mse(
                "drop_pre", drop_pre_losses, pre_short_epochs
            )
            drop08_pre = be.clone_model(drop_model)
        del drop_model, cmip

        # 3. Load SODA and fine-tune independent clones of each *_pre snapshot.
        soda = load_src("SODA")
        models: Dict[str, Any] = {
            "plain08_pre": plain08_pre,
            "drop08_pre": drop08_pre,
        }
        ft_specs: List[Tuple[str, Any]] = [
            ("plain08_ft", plain08_pre),
            ("drop08_ft", drop08_pre),
        ]
        if has_drop24:
            models["drop24_pre"] = drop24_pre
            ft_specs.append(("drop24_ft", drop24_pre))

        for stage_name, pre_snapshot in ft_specs:
            ft_model = _prepare_for_finetune(be.clone_model(pre_snapshot))
            t1 = time.perf_counter()
            ft_losses = be.fit_stage(
                model=ft_model,
                dataset=soda,
                stage_name=stage_name,
                epochs=ft_epochs,
                lr=djf.DEFAULT_FT_LR,
                batch_size=djf.DEFAULT_FT_BATCH_SIZE,
                order_seed=task.seed + 1,
                checkpoint_epochs=(),
                on_checkpoint=None,
                **reg,
            )
            record["elapsed_seconds"][stage_name] = float(max(0.0, time.perf_counter() - t1))
            record["train_mse"][stage_name] = djf._validate_stage_mse(
                stage_name, ft_losses, ft_epochs
            )
            models[stage_name] = ft_model
        del soda

        # 4. Freeze and atomically save all active weights BEFORE opening GODAS.
        ordered_models = {k: models[k] for k in active_keys}
        saved = be.freeze_and_save_weights(ordered_models, run_dir, active_keys)
        weights_manifest: Dict[str, str] = {}
        weight_sha: Dict[str, str] = {}
        for key in active_keys:
            fname = f"{key}.pt"
            wp = run_dir / fname
            _check(
                saved.get(key) == fname and wp.is_file() and wp.stat().st_size > 0,
                f"Saved weight missing or empty before evaluation: {wp}",
                IOError,
            )
            weights_manifest[key] = fname
            weight_sha[key] = _sha256_file(wp)
        record["weights"] = weights_manifest
        record["weight_sha256"] = weight_sha
        record["weights_saved_before_eval"] = True

        # 5. Open GODAS strictly after weights are persisted, predict, and save predictions.npz.
        t_ev = time.perf_counter()
        godas = be.load_godas(Path(data_dir), task)
        _check(
            int(godas[2]) == djf.GODAS_EVAL_ROWS,
            f"Expected {djf.GODAS_EVAL_ROWS} GODAS rows, got {godas[2]}",
        )
        truth = be.extract_truth(godas)
        preds = {
            k: be.predict(ordered_models[k], godas, djf.DEFAULT_FT_BATCH_SIZE)
            for k in active_keys
        }
        pred_path = run_dir / "predictions.npz"
        be.save_predictions_npz(pred_path, djf.GODAS_YEARS, truth, preds, active_keys)
        _check(
            pred_path.is_file() and pred_path.stat().st_size > 0,
            f"Missing or empty predictions archive: {pred_path}",
            IOError,
        )
        record["output_sha256"] = {"predictions.npz": _sha256_file(pred_path)}
        record["elapsed_seconds"]["eval"] = float(max(0.0, time.perf_counter() - t_ev))
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        record["status"] = "completed"
        djf.atomic_write_json(run_dir / "run.json", record)
        return record
    except Exception as exc:
        djf._cleanup_tmp_files(run_dir)
        record["elapsed_seconds"]["total"] = float(max(0.0, time.perf_counter() - t_total))
        _write_failed(run_dir, record, task, exc)
        raise


# --------------------------------------------------------------------------- CLI
def _int_arg(lo: int, hi: Optional[int] = None) -> Callable[[str], int]:
    def _parse(text: str) -> int:
        try:
            val = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid integer {text!r}")
        if val < lo or (hi is not None and val > hi):
            if hi is not None:
                raise argparse.ArgumentTypeError(f"value must be in {lo}..{hi}, got {val}")
            raise argparse.ArgumentTypeError(f"value must be >= {lo}, got {val}")
        return val

    return _parse


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train one long-lead pretraining-duration x dropout task (L=13..23, months=3)."
    )
    parser.add_argument(
        "--task-id",
        type=_int_arg(MIN_TASK_ID, MAX_TASK_ID),
        required=True,
        help=f"task id in {MIN_TASK_ID}..{MAX_TASK_ID} (L=13..23, M=1..12, S=42/43/44)",
    )
    parser.add_argument("--out-root", type=Path, default=Path("runs/duration-v1"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--threads", type=_int_arg(1), default=1)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_task(
        task_id=args.task_id,
        out_root=args.out_root,
        data_dir=args.data,
        threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
