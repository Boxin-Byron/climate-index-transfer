"""Read-only SODA fit/generalization gap replay and summary diagnostics.

Usage:
    python -B -m ocean.learning replay --model Hu --seed 42 --data data --root RUN --threads 4
    python -B -m ocean.learning summarize --root RUN --out RUN/learning_summary.csv

Supplementary diagnostic only: never alters pre-registered steps, models,
hyperparameters, selection, or thresholds, never accesses CMIP5 or
observation-domain hindcast archives, and never writes model weights.
Summary CSV uses population SD (ddof=0) across seeds 42..46 (matching
ocean/data.py and ocean/DIAGNOSTICS.md); fit_down_val_up_seeds counts seeds
with (fit_curr < fit_prev and val_curr > val_prev), empty "" at step 0.
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit("Run as module: python -B -m ocean.learning <replay|summarize> ...")

import argparse
import csv
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ocean import train as train_mod

SCHEMA_VERSION: int = 1
REPLAY_STAGE: str = "soda_learning_replay"
MAX_REPLAY_ABS_ERR: float = 1e-4
_DEV_RMSE_TOL: float = 1e-9
_VERIFY_METRIC_TOL: float = 1e-12

BASE_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
ABC_MODELS: Tuple[str, ...] = ("A", "B", "C")
STATIC_MODEL: str = "S"
VALID_MODELS: Tuple[str, ...] = train_mod.VALID_MODELS
VALID_SEEDS: Tuple[int, ...] = train_mod.VALID_SEEDS
DEFAULT_THREADS: int = train_mod.DEFAULT_THREADS
N_SEASONS: int = train_mod.N_SEASONS
N_LEADS: int = train_mod.N_LEADS
CORE_CODE_RELPATHS: Tuple[str, ...] = train_mod._CORE_CODE_RELPATHS
DEV_ARCHIVE_NAMES: Tuple[str, ...] = ("CMIP5", "SODA")
DEV_ISSUE_COUNT_KEYS: Tuple[str, ...] = ("cmip5_train", "soda_dev_train", "soda_dev_val")
DEV_SUMMARY_COLUMNS: Tuple[str, ...] = (
    "model", "epoch", "step", "mean_seed_rmse", "ensemble_r",
    "ensemble_rmse", "long_r", "long_rmse", "selected",
)
SUMMARY_COLUMNS: Tuple[str, ...] = (
    "model", "pre_epoch", "step", "fit_rmse_mean", "fit_rmse_std_ddof0",
    "val_rmse_mean", "val_rmse_std_ddof0", "val_minus_fit_mean",
    "max_abs_err", "pre_max_abs_err", "fit_down_val_up_seeds",
)

_HEX64_LOWER_RE = re.compile(r"^[0-9a-f]{64}$")
_ASCII_UINT_RE = re.compile(r"^[0-9]+$")
_SELECTION_KEYS = frozenset(
    "primary static_required models seeds epochs steps chosen static_gate truth_sha256 digests".split()
)
_DIGEST_KEYS = frozenset("dev dev_summary_csv code code_digest data".split())
_REPLAY_KEYS = frozenset(
    "schema_version stage model seed threads config pre_checkpoints ft_steps code_sha256 code_digest "
    "learning_script_sha256 data_digest_sha256 soda_digest issue_counts truth_sha256 windows "
    "artifacts params_total params_trainable max_abs_err max_abs_err_tol metrics".split()
)
_METRIC_ENTRY_KEYS = frozenset("fit_rmse val_rmse val_minus_fit max_abs_err".split())
_WINDOW_KEYS = frozenset(
    "isolated months soda_dev_train_range soda_dev_val_range soda_dev_train_issues soda_dev_val_issues "
    "soda_dev_train_years soda_dev_val_years soda_dev_train_origin_min soda_dev_train_origin_max "
    "soda_dev_val_origin_min soda_dev_val_origin_max soda_dev_train_target_start_min "
    "soda_dev_train_target_end_max soda_dev_val_target_start_min soda_dev_val_target_end_max sha256".split()
)


def _get_select_mod() -> Any:
    from ocean import select as select_mod
    return select_mod


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _check_nonneg_finite(value: Any, label: str) -> float:
    if not _is_finite_number(value) or float(value) < 0.0:
        raise ValueError(f"Invalid non-negative finite number for {label}: {value!r}")
    return float(value)


def _require_sha256_lower(value: Any, label: str) -> str:
    if not (isinstance(value, str) and _HEX64_LOWER_RE.match(value)):
        raise ValueError(f"Invalid lowercase SHA-256 digest for {label}")
    return value


def _check_exact_keys(obj: Any, expected: Any, label: str) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"Expected mapping for {label}")
    exp_set, act_set = set(expected), set(obj.keys())
    if act_set != exp_set:
        raise ValueError(f"Keys mismatch in {label} (missing={sorted(exp_set - act_set)}, extra={sorted(act_set - exp_set)})")
    return obj


def _require_int_list(value: Any, expected: Sequence[int], label: str) -> List[int]:
    exp = [int(x) for x in expected]
    if not (isinstance(value, list) and all(_is_strict_int(x) for x in value) and [int(x) for x in value] == exp):
        raise ValueError(f"Integer list mismatch for {label}: expected {exp!r}, got {value!r}")
    return exp


def _require_params(obj: Mapping[str, Any], label: str) -> Tuple[int, int]:
    total, trainable = obj.get("params_total"), obj.get("params_trainable")
    if not (_is_strict_int(total) and _is_strict_int(trainable) and 1 <= trainable <= total):
        raise ValueError(f"Invalid parameter counts in {label}")
    return int(total), int(trainable)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_regular_bytes(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Expected regular file: {label}")
    return path.read_bytes()


def _require_regular_dir(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_dir():
        raise FileNotFoundError(f"Expected regular directory: {label}")


def _require_root_dir(path: Path) -> None:
    # Allow top-level --root to be a symlinked cluster mount directory.
    if not path.is_dir():
        raise FileNotFoundError("Expected existing run root directory: root")


def _ensure_absent_or_regular_dir(path: Path, label: str) -> None:
    if (path.exists() or path.is_symlink()) and (path.is_symlink() or not path.is_dir()):
        raise ValueError(f"Expected regular directory or absent path: {label}")


def _ensure_target_absent(target: Path, label: str) -> None:
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output: {label}")


def _exclusive_write_bytes(target: Path, data: bytes, label: str) -> None:
    """Atomically and exclusively create target without overwriting existing paths."""
    _ensure_target_absent(target, label)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=str(target.parent), prefix=f".{target.name}.tmp.", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(str(tmp_path), str(target))
        except FileExistsError as exc:
            raise FileExistsError(f"Refusing to overwrite existing output: {label}") from exc
        except OSError as exc:
            unsupported = {c for n in ("EOPNOTSUPP", "ENOSYS") for c in (getattr(errno, n, None),) if c is not None}
            win_link_denied = os.name == "nt" and (
                isinstance(exc, PermissionError)
                or getattr(exc, "winerror", None) in (1, 5, 50)
                or exc.errno in (errno.EACCES, errno.EPERM)
            )
            if exc.errno not in unsupported and not win_link_denied:
                raise
            fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
            try:
                out_fh = os.fdopen(fd, "wb")
                fd = -1
                with out_fh:
                    out_fh.write(data)
                    out_fh.flush()
                    os.fsync(out_fh.fileno())
            except Exception:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                try:
                    target.unlink()
                except OSError:
                    pass
                raise
    finally:
        if tmp_path is not None and (tmp_path.exists() or tmp_path.is_symlink()):
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _load_json_strict_bytes(raw: bytes, label: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw.decode("utf-8"), parse_constant=train_mod._reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid finite JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {label}")
    return parsed


def _expected_core_code_digests(repo_root: Optional[Path] = None) -> Tuple[Dict[str, str], str]:
    digests, combined = train_mod.code_source_digests(repo_root=repo_root)
    if set(digests.keys()) != set(CORE_CODE_RELPATHS):
        raise ValueError(f"Missing core source file(s): {sorted(set(CORE_CODE_RELPATHS) - set(digests.keys()))}")
    clean = {k: _require_sha256_lower(digests[k], f"code_sha256[{k}]") for k in CORE_CODE_RELPATHS}
    return clean, _require_sha256_lower(combined, "code_digest")


def _learning_script_sha256(repo_root: Optional[Path] = None) -> str:
    if repo_root is not None:
        candidate = Path(repo_root).resolve() / "ocean" / "learning.py"
        if candidate.is_file() and not candidate.is_symlink():
            return _require_sha256_lower(train_mod.sha256_file(candidate), "ocean/learning.py")
    return _sha256_bytes(_read_regular_bytes(Path(__file__).resolve(), "ocean/learning.py"))


def _check_code_fields(
    select_mod: Any, code_sha: Any, code_digest: Any,
    code_map: Mapping[str, str], exp_digest: str, label: str,
) -> None:
    select_mod.validate_code_sha256_and_digest(
        code_sha, code_digest, Path(__file__).resolve().parent,
        label, expected_code_sha256=code_map, expected_code_digest=exp_digest,
    )


def _validate_done_digests(
    done: Mapping[str, Any], exp_npz_sha: str, exp_pre_shas: Mapping[str, str], label: str
) -> None:
    if _require_sha256_lower(done.get("sha256"), f"{label}.sha256") != exp_npz_sha:
        raise ValueError(f"SHA-256 mismatch for dev.npz in {label}")
    pre_raw = _check_exact_keys(done.get("pre_sha256"), exp_pre_shas.keys(), f"{label}.pre_sha256")
    for ep_key, exp_pt_sha in exp_pre_shas.items():
        if _require_sha256_lower(pre_raw[ep_key], f"{label}.pre_sha256[{ep_key}]") != exp_pt_sha:
            raise ValueError(f"SHA-256 mismatch for pre{int(ep_key):02d}.pt in {label}")


def _validate_done_common(
    done: Mapping[str, Any], model: str, seed: int, cfg: train_mod.TrainConfig,
    code_map: Mapping[str, str], code_digest: str, select_mod: Any, label: str,
    *, expected_threads: Optional[int] = None,
) -> Tuple[int, Tuple[int, int]]:
    if done.get("stage") != "develop" or done.get("model") != model:
        raise ValueError(f"Stage/model mismatch in {label}")
    if not _is_strict_int(done.get("seed")) or done["seed"] != int(seed):
        raise ValueError(f"Seed mismatch in {label}: expected {seed}, got {done.get('seed')!r}")
    threads = done.get("threads")
    if not _is_strict_int(threads) or threads < 1 or (expected_threads is not None and threads != expected_threads):
        raise ValueError(f"Threads mismatch in {label}: got {threads!r}")
    if "resumed" in done and not isinstance(done["resumed"], bool):
        raise ValueError(f"Invalid resumed flag in {label}")
    select_mod.validate_config_dict(done.get("config"), label, expected=cfg.to_dict())
    _check_code_fields(select_mod, done.get("code_sha256"), done.get("code_digest"), code_map, code_digest, label)
    return int(threads), _require_params(done, label)


def _expected_window_ints(cfg: train_mod.TrainConfig) -> Dict[str, int]:
    tr_f, tr_s = int(cfg.soda_dev_train_range[0]), int(cfg.soda_dev_train_range[1])
    va_f, va_s = int(cfg.soda_dev_val_range[0]), int(cfg.soda_dev_val_range[1])
    return {
        "soda_dev_train_years": tr_s - tr_f, "soda_dev_val_years": va_s - va_f,
        "soda_dev_train_origin_min": 12 * tr_f + 2, "soda_dev_train_origin_max": 12 * tr_s + 22,
        "soda_dev_val_origin_min": 12 * va_f + 2, "soda_dev_val_origin_max": 12 * va_s + 22,
        "soda_dev_train_target_start_min": 24 + 12 * tr_f,
        "soda_dev_train_target_end_max": 24 + 12 * (tr_s - 1) + 13,
        "soda_dev_val_target_start_min": 24 + 12 * va_f,
        "soda_dev_val_target_end_max": 24 + 12 * (va_s - 1) + 13,
    }


def _build_windows_metadata(cfg: train_mod.TrainConfig, train_issues: Any, val_issues: Any) -> Dict[str, Any]:
    numpy = train_mod._require_numpy()
    tr_f, tr_s = int(cfg.soda_dev_train_range[0]), int(cfg.soda_dev_train_range[1])
    va_f, va_s = int(cfg.soda_dev_val_range[0]), int(cfg.soda_dev_val_range[1])
    months = int(cfg.months)
    if (int(train_issues.first), int(train_issues.stop), int(train_issues.months)) != (tr_f, tr_s, months):
        raise ValueError("SODA train issues window metadata mismatch")
    if (int(val_issues.first), int(val_issues.stop), int(val_issues.months)) != (va_f, va_s, months):
        raise ValueError("SODA val issues window metadata mismatch")

    exp = _expected_window_ints(cfg)
    va_in_min = 12 * va_f + 3 - months
    if not (
        va_in_min > exp["soda_dev_train_target_end_max"]
        and va_in_min > exp["soda_dev_train_origin_max"]
        and exp["soda_dev_val_target_start_min"] > exp["soda_dev_train_target_end_max"]
    ):
        raise ValueError("SODA dev train/val split windows are not strictly isolated")

    meta: Dict[str, Any] = {
        "isolated": True, "months": months,
        "soda_dev_train_range": [tr_f, tr_s], "soda_dev_val_range": [va_f, va_s],
        "soda_dev_train_issues": int(len(train_issues.origin)),
        "soda_dev_val_issues": int(len(val_issues.origin)),
        **exp,
    }
    meta["soda_dev_train_origin_min"] = int(numpy.min(train_issues.origin))
    meta["soda_dev_train_origin_max"] = int(numpy.max(train_issues.origin))
    meta["soda_dev_val_origin_min"] = int(numpy.min(val_issues.origin))
    meta["soda_dev_val_origin_max"] = int(numpy.max(val_issues.origin))
    hasher = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for tag, issues in (("train", train_issues), ("val", val_issues)):
        for attr in ("member", "origin", "row", "season", "valid", "y"):
            arr = numpy.ascontiguousarray(getattr(issues, attr))
            hasher.update(f"\n{tag}.{attr}:{arr.shape}:{arr.dtype.str}:".encode("utf-8"))
            hasher.update(memoryview(arr).cast("B"))
    meta["sha256"] = hasher.hexdigest()
    return meta


def _validate_windows_metadata(
    windows: Any, cfg: train_mod.TrainConfig, issue_counts: Mapping[str, int], label: str
) -> Dict[str, Any]:
    obj = _check_exact_keys(windows, _WINDOW_KEYS, f"{label}.windows")
    if obj["isolated"] is not True or not _is_strict_int(obj["months"]) or obj["months"] != int(cfg.months):
        raise ValueError(f"Invalid windows isolation/months in {label}")
    _require_int_list(obj["soda_dev_train_range"], cfg.soda_dev_train_range, f"{label}.windows.train_range")
    _require_int_list(obj["soda_dev_val_range"], cfg.soda_dev_val_range, f"{label}.windows.val_range")
    for k in ("soda_dev_train", "soda_dev_val"):
        if not _is_strict_int(obj[f"{k}_issues"]) or obj[f"{k}_issues"] != int(issue_counts[k]):
            raise ValueError(f"windows.{k}_issues mismatch in {label}")
    for key, exp_val in _expected_window_ints(cfg).items():
        if not _is_strict_int(obj[key]) or obj[key] != exp_val:
            raise ValueError(f"windows.{key} mismatch in {label}")
    _require_sha256_lower(obj["sha256"], f"{label}.windows.sha256")
    return dict(obj)


def _read_dev_seed_files(
    root_path: Path, model: str, seed: int, cfg: train_mod.TrainConfig
) -> Tuple[str, bytes, bytes, Dict[str, bytes], Dict[str, str]]:
    prefix = f"dev/{model}/{seed}"
    _require_regular_dir(root_path / "dev", "dev")
    _require_regular_dir(root_path / "dev" / model, f"dev/{model}")
    dev_dir = root_path / "dev" / model / str(int(seed))
    _require_regular_dir(dev_dir, prefix)
    done_bytes = _read_regular_bytes(dev_dir / "done.json", f"{prefix}/done.json")
    npz_bytes = _read_regular_bytes(dev_dir / "dev.npz", f"{prefix}/dev.npz")
    pre_bytes: Dict[str, bytes] = {}
    pre_shas: Dict[str, str] = {}
    for ep in cfg.pre_checkpoints:
        pt_rel = f"{prefix}/pre{ep:02d}.pt"
        raw_pt = _read_regular_bytes(dev_dir / f"pre{ep:02d}.pt", pt_rel)
        if not raw_pt:
            raise ValueError(f"Empty checkpoint file: {pt_rel}")
        pre_bytes[str(ep)], pre_shas[str(ep)] = raw_pt, _sha256_bytes(raw_pt)
    return prefix, done_bytes, npz_bytes, pre_bytes, pre_shas


def _validate_dev_rmse_against_pred(
    raw_dev_rmse: Any, dev_pred: Any, dev_truth: Any, cfg: train_mod.TrainConfig, label: str
) -> Dict[str, Dict[str, float]]:
    ep_keys, st_keys = {str(ep) for ep in cfg.pre_checkpoints}, {str(st) for st in cfg.ft_steps}
    top = _check_exact_keys(raw_dev_rmse, ep_keys, f"{label}.dev_rmse")
    verified: Dict[str, Dict[str, float]] = {}
    for e_idx, ep in enumerate(cfg.pre_checkpoints):
        ep_key = str(ep)
        step_map = _check_exact_keys(top[ep_key], st_keys, f"{label}.dev_rmse[{ep_key}]")
        verified[ep_key] = {}
        for s_idx, st in enumerate(cfg.ft_steps):
            st_key = str(st)
            recorded = _check_nonneg_finite(step_map[st_key], f"{label}.dev_rmse[{ep_key}][{st_key}]")
            recomputed = train_mod.equal_weight_cell_rmse(dev_pred[e_idx, s_idx], dev_truth)
            if not math.isclose(recorded, recomputed, rel_tol=0.0, abs_tol=_DEV_RMSE_TOL):
                raise ValueError(f"dev_rmse mismatch at epoch={ep}, step={st} in {label}")
            verified[ep_key][st_key] = recorded
    return verified


def _score_fit_and_val(
    model: Any, data_module: Any, soda: Any, train_issues: Any, train_truth: Any,
    val_issues: Any, val_truth: Any, batch_size: int,
) -> Tuple[float, Any, float]:
    """Score full SODA fit and val splits in eval mode without perturbing RNG or mode."""
    numpy, th = train_mod._require_numpy(), train_mod._require_torch()
    was_training = bool(model.training)
    py_rng, np_rng, th_rng = random.getstate(), numpy.random.get_state(), th.get_rng_state().clone()
    try:
        model.eval()
        fit_cube = train_mod.evaluate_cube(model, data_module, soda, train_issues, batch_size)
        fit_rmse = train_mod.equal_weight_cell_rmse(fit_cube, train_truth)
        val_cube = train_mod.evaluate_cube(model, data_module, soda, val_issues, batch_size)
        val_rmse = train_mod.equal_weight_cell_rmse(val_cube, val_truth)
    finally:
        th.set_rng_state(th_rng)
        numpy.random.set_state(np_rng)
        random.setstate(py_rng)
        model.train(was_training)
    return _check_nonneg_finite(fit_rmse, "fit_rmse"), val_cube, _check_nonneg_finite(val_rmse, "val_rmse")


def _check_replay_step(val_cube: Any, dev_cube: Any, val_rmse: float, done_rmse: float, label: str) -> float:
    numpy = train_mod._require_numpy()
    if val_cube.shape != dev_cube.shape:
        raise ValueError(f"Replay cube shape mismatch at {label}")
    vc, dc = numpy.asarray(val_cube, dtype=numpy.float64), numpy.asarray(dev_cube, dtype=numpy.float64)
    if not (bool(numpy.isfinite(vc).all()) and bool(numpy.isfinite(dc).all())):
        raise ValueError(f"Non-finite prediction encountered at {label}")
    diff = numpy.abs(vc - dc)
    if not bool(numpy.isfinite(diff).all()):
        raise ValueError(f"Non-finite replay difference at {label}")
    max_err = float(numpy.max(diff))
    if not math.isfinite(max_err) or max_err > MAX_REPLAY_ABS_ERR:
        raise ValueError(f"Replay mismatch at {label}: max_abs_err={max_err:.12g} > {MAX_REPLAY_ABS_ERR}")
    if abs(float(val_rmse) - float(done_rmse)) > max_err + _DEV_RMSE_TOL:
        raise ValueError(f"Validation RMSE mismatch vs done.json at {label}")
    return max_err


def _verify_and_load_dev_artifacts(
    root_path: Path, model_name: str, seed: int, threads: int,
    cfg: train_mod.TrainConfig, code_map: Mapping[str, str], code_digest: str, select_mod: Any,
) -> Tuple[Tuple[int, int], Dict[str, Any], Any, Any, Dict[str, bytes], Dict[str, Any]]:
    numpy = train_mod._require_numpy()
    prefix, done_bytes, npz_bytes, pre_bytes, pre_shas = _read_dev_seed_files(root_path, model_name, seed, cfg)
    done_label = f"{prefix}/done.json"
    done = _load_json_strict_bytes(done_bytes, done_label)
    _, params_pair = _validate_done_common(
        done, model_name, seed, cfg, code_map, code_digest, select_mod, done_label, expected_threads=threads
    )
    data_digest = select_mod.validate_data_digest(
        done.get("data_digest"), done_label,
        expected_archives=DEV_ARCHIVE_NAMES, expected_issue_keys=DEV_ISSUE_COUNT_KEYS,
    )
    val_years = int(cfg.soda_dev_val_range[1] - cfg.soda_dev_val_range[0])
    exp_pred_shape = [len(cfg.pre_checkpoints), len(cfg.ft_steps), val_years, N_SEASONS, N_LEADS]
    exp_truth_shape = [val_years, N_SEASONS, N_LEADS]
    _require_int_list(done.get("pred_shape"), exp_pred_shape, f"{done_label}.pred_shape")
    _require_int_list(done.get("truth_shape"), exp_truth_shape, f"{done_label}.truth_shape")

    actual_npz_sha = _sha256_bytes(npz_bytes)
    _validate_done_digests(done, actual_npz_sha, pre_shas, done_label)

    try:
        loaded = numpy.load(io.BytesIO(npz_bytes), allow_pickle=False)
        if not isinstance(loaded, numpy.lib.npyio.NpzFile):
            raise ValueError(f"Archive {prefix}/dev.npz must be a .npz file")
        with loaded as archive:
            if set(archive.files) != {"pred", "truth"}:
                raise ValueError(f"Archive {prefix}/dev.npz must contain exact keys ('pred', 'truth')")
            dev_pred, dev_truth = numpy.ascontiguousarray(archive["pred"]), numpy.ascontiguousarray(archive["truth"])
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to load numeric archive {prefix}/dev.npz: {exc}") from exc

    if dev_pred.dtype != numpy.float32 or dev_truth.dtype != numpy.float32:
        raise ValueError(f"Expected float32 arrays in {prefix}/dev.npz")
    if list(dev_pred.shape) != exp_pred_shape or list(dev_truth.shape) != exp_truth_shape:
        raise ValueError(f"Unexpected array shapes in {prefix}/dev.npz")
    if not (bool(numpy.isfinite(dev_pred).all()) and bool(numpy.isfinite(dev_truth).all())):
        raise ValueError(f"Non-finite values in {prefix}/dev.npz")

    done_dev_rmse = _validate_dev_rmse_against_pred(done.get("dev_rmse"), dev_pred, dev_truth, cfg, done_label)
    artifacts = {"dev_done_json": _sha256_bytes(done_bytes), "dev_npz": actual_npz_sha, "pre_sha256": pre_shas}
    return params_pair, data_digest, dev_pred, dev_truth, pre_bytes, {"artifacts": artifacts, "done_dev_rmse": done_dev_rmse}


def replay_soda_learning(
    model_name: str, seed: int, data: Path, root: Path, threads: int = DEFAULT_THREADS, *,
    config: Optional[train_mod.TrainConfig] = None, data_module: Optional[Any] = None,
    model_builder: Optional[Callable[..., Any]] = None, repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Replay development SODA fine-tuning read-only and save compact fit/val stats."""
    numpy, th = train_mod._require_numpy(), train_mod._require_torch()
    select_mod = _get_select_mod()
    train_mod._validate_model_and_seed(model_name, seed, require_official_seed=True)
    cfg = train_mod.TrainConfig() if config is None else config
    cfg.validate()
    train_mod.configure_cpu(threads)

    root_path = Path(root)
    _require_root_dir(root_path)
    _ensure_absent_or_regular_dir(root_path / "learning", "learning")
    _ensure_absent_or_regular_dir(root_path / "learning" / model_name, f"learning/{model_name}")
    out_rel = f"learning/{model_name}/{int(seed)}.json"
    out_path = root_path / "learning" / model_name / f"{int(seed)}.json"
    _ensure_target_absent(out_path, out_rel)

    code_map, code_digest = _expected_core_code_digests(repo_root=repo_root)
    script_sha = _learning_script_sha256(repo_root=repo_root)
    params_pair, data_digest, dev_pred, dev_truth, pre_bytes, meta = _verify_and_load_dev_artifacts(
        root_path, model_name, seed, threads, cfg, code_map, code_digest, select_mod
    )
    done_dev_rmse: Dict[str, Dict[str, float]] = meta["done_dev_rmse"]
    dmod, builder = train_mod._load_data_module(data_module), train_mod._load_model_builder(model_builder)

    # Read-only SODA access only: never load CMIP5 or observation-domain archives.
    soda = dmod.load_archive(Path(data), "SODA")
    if str(getattr(soda, "name", "")) != "SODA":
        raise ValueError(f"Expected SODA archive, got {getattr(soda, 'name', None)!r}")
    actual_soda_digest = train_mod.archive_digest(soda)
    if actual_soda_digest != data_digest["archives"]["SODA"]:
        raise ValueError("SODA archive digest does not match done.json")

    soda_train_issues = dmod.make_issues(soda, cfg.soda_dev_train_range[0], cfg.soda_dev_train_range[1], months=cfg.months)
    soda_val_issues = dmod.make_issues(soda, cfg.soda_dev_val_range[0], cfg.soda_dev_val_range[1], months=cfg.months)
    n_tr, n_va = int(len(soda_train_issues.origin)), int(len(soda_val_issues.origin))
    if n_tr != int(data_digest["issue_counts"]["soda_dev_train"]) or n_va != int(data_digest["issue_counts"]["soda_dev_val"]):
        raise ValueError("SODA dev issue counts do not match done.json")

    windows = _build_windows_metadata(cfg, soda_train_issues, soda_val_issues)
    soda_train_truth = numpy.ascontiguousarray(dmod.cube(soda_train_issues, soda_train_issues.y), dtype=numpy.float32)
    soda_val_truth = numpy.ascontiguousarray(dmod.cube(soda_val_issues, soda_val_issues.y), dtype=numpy.float32)
    exp_tr_shape = (int(cfg.soda_dev_train_range[1] - cfg.soda_dev_train_range[0]), N_SEASONS, N_LEADS)
    exp_va_shape = (int(cfg.soda_dev_val_range[1] - cfg.soda_dev_val_range[0]), N_SEASONS, N_LEADS)
    if soda_train_truth.shape != exp_tr_shape or not bool(numpy.isfinite(soda_train_truth).all()):
        raise ValueError("Invalid SODA train truth cube")
    if soda_val_truth.shape != exp_va_shape or not bool(numpy.isfinite(soda_val_truth).all()):
        raise ValueError("Invalid SODA validation truth cube")
    if not bool(numpy.array_equal(soda_val_truth, dev_truth)):
        raise ValueError("Reconstructed SODA validation truth does not match dev.npz")

    truth_sha256 = _sha256_bytes(numpy.ascontiguousarray(dev_truth, dtype="<f4").tobytes())
    cpu, step_to_idx, max_ft_step = th.device("cpu"), {int(st): i for i, st in enumerate(cfg.ft_steps)}, int(cfg.ft_steps[-1])
    metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    overall_max_err = 0.0

    def _record_step(ep_idx: int, ep: int, st: int, model_obj: Any) -> None:
        nonlocal overall_max_err
        ep_key, st_key = str(ep), str(st)
        fit_rmse, val_cube, val_rmse = _score_fit_and_val(
            model_obj, dmod, soda, soda_train_issues, soda_train_truth, soda_val_issues, soda_val_truth, cfg.batch_size
        )
        step_err = _check_replay_step(
            val_cube, dev_pred[ep_idx, step_to_idx[st]], val_rmse, done_dev_rmse[ep_key][st_key],
            f"{model_name}/{seed}/pre{ep:02d}/step={st}",
        )
        overall_max_err = max(overall_max_err, step_err)
        metrics[ep_key][st_key] = {
            "fit_rmse": fit_rmse, "val_rmse": val_rmse,
            "val_minus_fit": float(val_rmse - fit_rmse), "max_abs_err": step_err,
        }

    for ckpt_idx, ckpt_epoch in enumerate(cfg.pre_checkpoints):
        ep_key = str(ckpt_epoch)
        metrics[ep_key] = {}
        th.manual_seed(int(seed))
        ft_model = builder(model_name, months=cfg.months)
        ft_model.to(cpu)
        if train_mod.count_parameters(ft_model) != params_pair:
            raise ValueError(f"Model parameter count mismatch for {model_name}/{seed} at pre{ckpt_epoch:02d}")
        ckpt_state = th.load(io.BytesIO(pre_bytes[ep_key]), map_location="cpu", weights_only=True)
        if not isinstance(ckpt_state, dict):
            raise ValueError(f"Checkpoint pre{ckpt_epoch:02d}.pt must contain a state dict")
        ft_model.load_state_dict(ckpt_state, strict=True)
        ft_optimizer = th.optim.AdamW(ft_model.parameters(), lr=float(cfg.ft_lr), weight_decay=float(cfg.weight_decay))
        if 0 in step_to_idx:
            _record_step(ckpt_idx, ckpt_epoch, 0, ft_model)
        if max_ft_step > 0:
            ft_model.train()
            th.manual_seed(train_mod.derive_torch_seed(seed, "soda_torch"))
            cum_steps, soda_epoch = 0, 0
            while cum_steps < max_ft_step:
                soda_epoch += 1
                soda_rng = numpy.random.default_rng(train_mod.derive_seed(seed, "soda_shuffle", soda_epoch))
                for idx in train_mod.iter_epoch_batches(n_tr, cfg.batch_size, soda_rng):
                    ft_model.train()
                    x, month, wet, y, valid = train_mod._batch_to_cpu_tensors(dmod, soda, soda_train_issues, idx)
                    train_mod._train_step(ft_model, ft_optimizer, x, month, wet, y, valid, cfg.grad_clip)
                    cum_steps += 1
                    if cum_steps in step_to_idx:
                        _record_step(ckpt_idx, ckpt_epoch, cum_steps, ft_model)
                        ft_model.train()
                    if cum_steps >= max_ft_step:
                        break

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "stage": REPLAY_STAGE, "model": model_name,
        "seed": int(seed), "threads": int(threads), "config": cfg.to_dict(),
        "pre_checkpoints": [int(ep) for ep in cfg.pre_checkpoints],
        "ft_steps": [int(st) for st in cfg.ft_steps],
        "code_sha256": dict(code_map), "code_digest": code_digest,
        "learning_script_sha256": script_sha, "data_digest_sha256": data_digest["sha256"],
        "soda_digest": actual_soda_digest,
        "issue_counts": {"soda_dev_train": n_tr, "soda_dev_val": n_va},
        "truth_sha256": truth_sha256, "windows": windows, "artifacts": meta["artifacts"],
        "params_total": int(params_pair[0]), "params_trainable": int(params_pair[1]),
        "max_abs_err": float(overall_max_err), "max_abs_err_tol": float(MAX_REPLAY_ABS_ERR),
        "metrics": metrics,
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _exclusive_write_bytes(out_path, encoded, out_rel)
    return payload


def _parse_strict_uint(raw: str, label: str) -> int:
    if not _ASCII_UINT_RE.match(raw):
        raise ValueError(f"Invalid non-negative integer for {label}: {raw!r}")
    return int(raw)


def _parse_strict_float(raw: str, label: str) -> float:
    if not raw or raw != raw.strip() or not math.isfinite(float(raw)):
        raise ValueError(f"Invalid finite float for {label}: {raw!r}")
    return float(raw)


def _mean_std_pop(values: Sequence[float]) -> Tuple[float, float]:
    vals = [float(v) for v in values]
    if not vals or not all(math.isfinite(v) for v in vals):
        raise ValueError("Invalid values in mean/std computation")
    n = float(len(vals))
    mean = math.fsum(vals) / n
    std = math.sqrt(max(0.0, math.fsum((v - mean) * (v - mean) for v in vals) / n))
    if not (math.isfinite(mean) and math.isfinite(std)):
        raise ValueError("Non-finite mean/std result")
    return mean, std


def _parse_and_validate_dev_summary(
    raw_bytes: bytes, active_models: Tuple[str, ...],
    chosen: Mapping[str, Mapping[str, Any]], cfg: train_mod.TrainConfig,
) -> Dict[Tuple[str, int, int], float]:
    try:
        rows = list(csv.reader(io.StringIO(raw_bytes.decode("utf-8"), newline="")))
    except UnicodeDecodeError as exc:
        raise ValueError(f"dev_summary.csv is not valid UTF-8: {exc}") from exc
    if not rows or tuple(rows[0]) != DEV_SUMMARY_COLUMNS:
        raise ValueError("dev_summary.csv is empty or header mismatch")

    expected_keys = {(m, int(ep), int(st)) for m in active_models for ep in cfg.pre_checkpoints for st in cfg.ft_steps}
    parsed: Dict[Tuple[str, int, int], float] = {}
    selected_by_model: Dict[str, List[Tuple[int, int, float]]] = {m: [] for m in active_models}
    for row_idx, row in enumerate(rows[1:], start=2):
        if len(row) != len(DEV_SUMMARY_COLUMNS):
            raise ValueError(f"Malformed row {row_idx} in dev_summary.csv")
        model = row[0]
        key = (model, _parse_strict_uint(row[1], f"csv[{row_idx}].epoch"), _parse_strict_uint(row[2], f"csv[{row_idx}].step"))
        if model not in active_models or key not in expected_keys or key in parsed:
            raise ValueError(f"Unexpected or duplicate key {key!r} in dev_summary.csv row {row_idx}")
        mean_seed_rmse = _check_nonneg_finite(_parse_strict_float(row[3], f"csv[{row_idx}].mean_seed_rmse"), "mean_seed_rmse")
        for col_idx, name in ((5, "ensemble_rmse"), (7, "long_rmse")):
            _check_nonneg_finite(_parse_strict_float(row[col_idx], f"csv[{row_idx}].{name}"), name)
        if row[8] not in ("true", "false"):
            raise ValueError(f"Invalid selected flag {row[8]!r} in dev_summary.csv")
        selected = row[8] == "true"
        for col_idx, name in ((4, "ensemble_r"), (6, "long_r")):
            if row[col_idx] == "":
                if selected:
                    raise ValueError(f"Selected row {key!r} has empty {name} in dev_summary.csv")
            elif not (-1.0 <= _parse_strict_float(row[col_idx], f"csv[{row_idx}].{name}") <= 1.0):
                raise ValueError(f"Out-of-range {name} in dev_summary.csv row {row_idx}")
        if selected:
            selected_by_model[model].append((key[1], key[2], mean_seed_rmse))
        parsed[key] = mean_seed_rmse

    if set(parsed.keys()) != expected_keys:
        raise ValueError(f"Incomplete dev_summary.csv rows; missing {sorted(expected_keys - set(parsed.keys()))[:5]}")
    for model in active_models:
        if len(selected_by_model[model]) != 1:
            raise ValueError(f"Expected exactly 1 selected row for {model!r} in dev_summary.csv")
        sel_ep, sel_st, sel_rmse = selected_by_model[model][0]
        exp = chosen[model]
        if (sel_ep, sel_st) != (int(exp["epoch"]), int(exp["step"])) or not math.isclose(
            sel_rmse, float(exp["rmse"]), rel_tol=0.0, abs_tol=_VERIFY_METRIC_TOL
        ):
            raise ValueError(f"Selected checkpoint mismatch for {model!r} vs selection.json")
    return parsed


def _validate_selection_for_summary(
    root_path: Path, cfg: train_mod.TrainConfig, code_map: Mapping[str, str], code_digest: str, select_mod: Any
) -> Tuple[Tuple[str, ...], Dict[str, Any], Dict[Tuple[str, int, int], float]]:
    sel = _check_exact_keys(
        _load_json_strict_bytes(_read_regular_bytes(root_path / "selection.json", "selection.json"), "selection.json"),
        _SELECTION_KEYS, "selection.json",
    )
    if sel["primary"] not in ABC_MODELS or not isinstance(sel["static_required"], bool):
        raise ValueError("Invalid primary or static_required in selection.json")
    static_required: bool = sel["static_required"]
    gate = _check_exact_keys(sel["static_gate"], ("A", "B", "C", "triggered"), "selection.json.static_gate")
    if not isinstance(gate["triggered"], bool) or gate["triggered"] != static_required:
        raise ValueError("selection.json static_required contradicts static_gate.triggered")

    active_models: Tuple[str, ...] = BASE_MODELS + (STATIC_MODEL,) if static_required else BASE_MODELS
    if not (isinstance(sel["models"], list) and all(isinstance(m, str) for m in sel["models"]) and tuple(sel["models"]) == active_models):
        raise ValueError(f"selection.json models mismatch: expected {list(active_models)}, got {sel['models']!r}")
    for key, exp in (("seeds", VALID_SEEDS), ("epochs", cfg.pre_checkpoints), ("steps", cfg.ft_steps)):
        _require_int_list(sel[key], exp, f"selection.json.{key}")

    truth_sha = _require_sha256_lower(sel["truth_sha256"], "selection.json.truth_sha256")
    chosen = _check_exact_keys(sel["chosen"], active_models, "selection.json.chosen")
    for model in active_models:
        entry = chosen[model]
        if not (isinstance(entry, dict) and _is_strict_int(entry.get("epoch")) and entry["epoch"] in cfg.pre_checkpoints):
            raise ValueError(f"Invalid chosen epoch for {model}")
        if not (_is_strict_int(entry.get("step")) and entry["step"] in cfg.ft_steps):
            raise ValueError(f"Invalid chosen step for {model}")
        _check_nonneg_finite(entry.get("rmse"), f"selection.json.chosen[{model}].rmse")

    digests = _check_exact_keys(sel["digests"], _DIGEST_KEYS, "selection.json.digests")
    sel_code = digests["code"]
    if not (isinstance(sel_code, dict) and set(CORE_CODE_RELPATHS).issubset(sel_code.keys())):
        raise ValueError("selection.json digests.code missing core source files")
    for rel_key, raw_sha in sel_code.items():
        if not (isinstance(rel_key, str) and rel_key):
            raise ValueError("Invalid key in selection.json digests.code")
        _require_sha256_lower(raw_sha, f"selection.json.digests.code[{rel_key}]")
    _check_code_fields(
        select_mod, {k: sel_code[k] for k in CORE_CODE_RELPATHS},
        digests["code_digest"], code_map, code_digest, "selection.json.digests",
    )
    data_digest = select_mod.validate_data_digest(
        digests["data"], "selection.json.digests",
        expected_archives=DEV_ARCHIVE_NAMES, expected_issue_keys=DEV_ISSUE_COUNT_KEYS,
    )
    exp_dev_keys = {
        f"dev/{m}/{s}/{name}"
        for m in active_models for s in VALID_SEEDS
        for name in ("done.json", "dev.npz", *(f"pre{ep:02d}.pt" for ep in cfg.pre_checkpoints))
    }
    dev_digests = _check_exact_keys(digests["dev"], exp_dev_keys, "selection.json.digests.dev")
    for rel_key, raw_sha in dev_digests.items():
        _require_sha256_lower(raw_sha, f"selection.json.digests.dev[{rel_key}]")

    csv_bytes = _read_regular_bytes(root_path / "dev_summary.csv", "dev_summary.csv")
    if _sha256_bytes(csv_bytes) != _require_sha256_lower(digests["dev_summary_csv"], "selection.json.digests.dev_summary_csv"):
        raise ValueError("dev_summary.csv SHA-256 does not match selection.json")
    return active_models, {"truth_sha256": truth_sha, "data_digest": data_digest, "dev_digests": dev_digests}, _parse_and_validate_dev_summary(csv_bytes, active_models, chosen, cfg)


def _validate_learning_record(
    rec: Mapping[str, Any], model: str, seed: int, cfg: train_mod.TrainConfig,
    code_map: Mapping[str, str], code_digest: str, ctx: Mapping[str, Any],
    root_path: Path, select_mod: Any, script_sha_ref: Optional[str],
    windows_ref: Optional[Mapping[str, Any]], model_params_ref: Optional[Tuple[int, int]],
) -> Tuple[str, Dict[str, Any], Tuple[int, int], Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, float]]]:
    label = f"learning/{model}/{seed}.json"
    _check_exact_keys(rec, _REPLAY_KEYS, label)
    if not _is_strict_int(rec["schema_version"]) or rec["schema_version"] != SCHEMA_VERSION or rec["stage"] != REPLAY_STAGE:
        raise ValueError(f"Unsupported schema_version or stage in {label}")
    if rec["model"] != model or not _is_strict_int(rec["seed"]) or rec["seed"] != int(seed):
        raise ValueError(f"Model/seed mismatch in {label}")
    if not _is_strict_int(rec["threads"]) or rec["threads"] < 1:
        raise ValueError(f"Invalid threads in {label}: {rec['threads']!r}")
    select_mod.validate_config_dict(rec["config"], label, expected=cfg.to_dict())
    _require_int_list(rec["pre_checkpoints"], cfg.pre_checkpoints, f"{label}.pre_checkpoints")
    _require_int_list(rec["ft_steps"], cfg.ft_steps, f"{label}.ft_steps")
    _check_code_fields(select_mod, rec["code_sha256"], rec["code_digest"], code_map, code_digest, label)
    script_sha = _require_sha256_lower(rec["learning_script_sha256"], f"{label}.learning_script_sha256")
    if script_sha_ref is not None and script_sha != script_sha_ref:
        raise ValueError(f"Inconsistent learning_script_sha256 across replays at {label}")

    data_digest, dev_digests = ctx["data_digest"], ctx["dev_digests"]
    if rec["data_digest_sha256"] != data_digest["sha256"] or rec["soda_digest"] != data_digest["archives"]["SODA"]:
        raise ValueError(f"data_digest/soda_digest mismatch in {label}")
    exp_counts = {k: int(data_digest["issue_counts"][k]) for k in ("soda_dev_train", "soda_dev_val")}
    raw_counts = _check_exact_keys(rec["issue_counts"], exp_counts.keys(), f"{label}.issue_counts")
    if not all(_is_strict_int(raw_counts[k]) and raw_counts[k] == v for k, v in exp_counts.items()) or rec["truth_sha256"] != ctx["truth_sha256"]:
        raise ValueError(f"issue_counts/truth_sha256 mismatch in {label}")

    windows = _validate_windows_metadata(rec["windows"], cfg, data_digest["issue_counts"], label)
    if windows_ref is not None and windows != windows_ref:
        raise ValueError(f"Inconsistent windows metadata across replays at {label}")
    params_pair = _require_params(rec, label)
    if model_params_ref is not None and params_pair != model_params_ref:
        raise ValueError(f"Inconsistent parameter counts across seeds for {model} at {label}")

    ep_keys, st_keys = {str(ep) for ep in cfg.pre_checkpoints}, {str(st) for st in cfg.ft_steps}
    prefix, done_bytes, npz_bytes, _, disk_pre_shas = _read_dev_seed_files(root_path, model, seed, cfg)
    exp_done_sha, exp_npz_sha = dev_digests[f"{prefix}/done.json"], dev_digests[f"{prefix}/dev.npz"]
    exp_pre_shas = {str(ep): dev_digests[f"{prefix}/pre{ep:02d}.pt"] for ep in cfg.pre_checkpoints}
    artifacts = _check_exact_keys(rec["artifacts"], ("dev_done_json", "dev_npz", "pre_sha256"), f"{label}.artifacts")
    if (
        artifacts["dev_done_json"] != exp_done_sha or artifacts["dev_npz"] != exp_npz_sha
        or _check_exact_keys(artifacts["pre_sha256"], ep_keys, f"{label}.artifacts.pre_sha256") != exp_pre_shas
        or _sha256_bytes(done_bytes) != exp_done_sha or _sha256_bytes(npz_bytes) != exp_npz_sha
        or disk_pre_shas != exp_pre_shas
    ):
        raise ValueError(f"Dev artifact SHA-256 mismatch for {prefix}")

    done = _load_json_strict_bytes(done_bytes, f"{prefix}/done.json")
    _, done_params = _validate_done_common(
        done, model, seed, cfg, code_map, code_digest, select_mod, f"{prefix}/done.json", expected_threads=rec["threads"]
    )
    if done_params != params_pair or done.get("data_digest") != data_digest:
        raise ValueError(f"params/data_digest mismatch between {label} and {prefix}/done.json")
    _validate_done_digests(done, exp_npz_sha, exp_pre_shas, f"{prefix}/done.json")

    if not _is_finite_number(rec["max_abs_err_tol"]) or float(rec["max_abs_err_tol"]) != MAX_REPLAY_ABS_ERR:
        raise ValueError(f"Invalid max_abs_err_tol in {label}: {rec['max_abs_err_tol']!r}")
    overall_err = _check_nonneg_finite(rec["max_abs_err"], f"{label}.max_abs_err")
    if overall_err > MAX_REPLAY_ABS_ERR:
        raise ValueError(f"Replay max_abs_err exceeds tolerance in {label}")

    raw_metrics = _check_exact_keys(rec["metrics"], ep_keys, f"{label}.metrics")
    done_rmse_raw = _check_exact_keys(done.get("dev_rmse"), ep_keys, f"{prefix}/done.json.dev_rmse")
    metrics_clean: Dict[str, Dict[str, Dict[str, float]]] = {}
    done_clean: Dict[str, Dict[str, float]] = {}
    max_step_err = 0.0
    for ep in cfg.pre_checkpoints:
        ep_key = str(ep)
        ep_m = _check_exact_keys(raw_metrics[ep_key], st_keys, f"{label}.metrics[{ep_key}]")
        ep_d = _check_exact_keys(done_rmse_raw[ep_key], st_keys, f"{prefix}/done.json.dev_rmse[{ep_key}]")
        metrics_clean[ep_key], done_clean[ep_key] = {}, {}
        for st in cfg.ft_steps:
            st_key = str(st)
            entry = _check_exact_keys(ep_m[st_key], _METRIC_ENTRY_KEYS, f"{label}.metrics[{ep_key}][{st_key}]")
            fit_f = _check_nonneg_finite(entry["fit_rmse"], f"{label}.fit_rmse")
            val_f = _check_nonneg_finite(entry["val_rmse"], f"{label}.val_rmse")
            err_f = _check_nonneg_finite(entry["max_abs_err"], f"{label}.max_abs_err")
            if not _is_finite_number(entry["val_minus_fit"]):
                raise ValueError(f"Non-finite val_minus_fit at ({ep}, {st}) in {label}")
            gap_f, done_f = float(entry["val_minus_fit"]), _check_nonneg_finite(ep_d[st_key], f"{prefix}/done.json.dev_rmse")
            if err_f > MAX_REPLAY_ABS_ERR or not math.isclose(gap_f, val_f - fit_f, rel_tol=0.0, abs_tol=_VERIFY_METRIC_TOL):
                raise ValueError(f"Metric consistency failure at ({ep}, {st}) in {label}")
            if abs(val_f - done_f) > err_f + _DEV_RMSE_TOL:
                raise ValueError(f"val_rmse mismatch vs done.json at ({ep}, {st}) in {label}")
            max_step_err = max(max_step_err, err_f)
            metrics_clean[ep_key][st_key] = {"fit_rmse": fit_f, "val_rmse": val_f, "val_minus_fit": gap_f, "max_abs_err": err_f}
            done_clean[ep_key][st_key] = done_f
    if not math.isclose(overall_err, max_step_err, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(f"Overall max_abs_err mismatch in {label}")
    return script_sha, windows, params_pair, metrics_clean, done_clean


def summarize_learning(
    root: Path, out: Path, *, config: Optional[train_mod.TrainConfig] = None, repo_root: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Validate all locked-model 5-seed replay JSONs and write one aggregate CSV exclusively."""
    select_mod = _get_select_mod()
    cfg = train_mod.TrainConfig() if config is None else config
    cfg.validate()
    root_path, out_path = Path(root), Path(out)
    _require_root_dir(root_path)
    _ensure_target_absent(out_path, out_path.name)

    code_map, code_digest = _expected_core_code_digests(repo_root=repo_root)
    active_models, ctx, dev_summary_map = _validate_selection_for_summary(root_path, cfg, code_map, code_digest, select_mod)
    _require_regular_dir(root_path / "learning", "learning")

    script_sha_ref: Optional[str] = None
    windows_ref: Optional[Dict[str, Any]] = None
    all_metrics: Dict[str, Dict[int, Dict[str, Dict[str, Dict[str, float]]]]] = {}
    all_done_rmse: Dict[str, Dict[int, Dict[str, Dict[str, float]]]] = {}
    for model in active_models:
        _require_regular_dir(root_path / "learning" / model, f"learning/{model}")
        all_metrics[model], all_done_rmse[model] = {}, {}
        model_params_ref: Optional[Tuple[int, int]] = None
        for seed in VALID_SEEDS:
            rec_rel = f"learning/{model}/{seed}.json"
            rec = _load_json_strict_bytes(_read_regular_bytes(root_path / "learning" / model / f"{seed}.json", rec_rel), rec_rel)
            script_sha_ref, windows_ref, model_params_ref, m_s, d_s = _validate_learning_record(
                rec, model, seed, cfg, code_map, code_digest, ctx, root_path, select_mod, script_sha_ref, windows_ref, model_params_ref
            )
            all_metrics[model][seed], all_done_rmse[model][seed] = m_s, d_s

    summary_rows: List[Dict[str, Any]] = []
    n_seeds = float(len(VALID_SEEDS))
    for model in active_models:
        for ep in cfg.pre_checkpoints:
            ep_key = str(ep)
            pre_max_err = max(all_metrics[model][s][ep_key][str(st)]["max_abs_err"] for s in VALID_SEEDS for st in cfg.ft_steps)
            for s_idx, st in enumerate(cfg.ft_steps):
                st_key = str(st)
                fit_vals = [all_metrics[model][s][ep_key][st_key]["fit_rmse"] for s in VALID_SEEDS]
                val_vals = [all_metrics[model][s][ep_key][st_key]["val_rmse"] for s in VALID_SEEDS]
                gap_vals = [all_metrics[model][s][ep_key][st_key]["val_minus_fit"] for s in VALID_SEEDS]
                err_vals = [all_metrics[model][s][ep_key][st_key]["max_abs_err"] for s in VALID_SEEDS]
                done_vals = [all_done_rmse[model][s][ep_key][st_key] for s in VALID_SEEDS]
                fit_mean, fit_std = _mean_std_pop(fit_vals)
                val_mean, val_std = _mean_std_pop(val_vals)
                gap_mean, done_mean, err_mean = math.fsum(gap_vals) / n_seeds, math.fsum(done_vals) / n_seeds, math.fsum(err_vals) / n_seeds
                csv_mean = float(dev_summary_map[(model, int(ep), int(st))])
                if not math.isclose(done_mean, csv_mean, rel_tol=0.0, abs_tol=_DEV_RMSE_TOL):
                    raise ValueError(f"done.json mean RMSE mismatch vs dev_summary.csv for {model}/pre{ep:02d}/step={st}")
                if abs(val_mean - done_mean) > err_mean + _DEV_RMSE_TOL or abs(val_mean - csv_mean) > err_mean + _DEV_RMSE_TOL:
                    raise ValueError(f"Replay val_rmse_mean mismatch for {model}/pre{ep:02d}/step={st}")
                count_val: Optional[int] = None
                if s_idx > 0:
                    prev_key = str(cfg.ft_steps[s_idx - 1])
                    count_val = sum(
                        1 for s in VALID_SEEDS
                        if all_metrics[model][s][ep_key][st_key]["fit_rmse"] < all_metrics[model][s][ep_key][prev_key]["fit_rmse"]
                        and all_metrics[model][s][ep_key][st_key]["val_rmse"] > all_metrics[model][s][ep_key][prev_key]["val_rmse"]
                    )
                summary_rows.append({
                    "model": model, "pre_epoch": int(ep), "step": int(st),
                    "fit_rmse_mean": fit_mean, "fit_rmse_std_ddof0": fit_std,
                    "val_rmse_mean": val_mean, "val_rmse_std_ddof0": val_std,
                    "val_minus_fit_mean": gap_mean, "max_abs_err": max(err_vals),
                    "pre_max_abs_err": pre_max_err, "fit_down_val_up_seeds": count_val,
                })

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(SUMMARY_COLUMNS)
    for row in summary_rows:
        cnt = row["fit_down_val_up_seeds"]
        writer.writerow([row["model"], row["pre_epoch"], row["step"], *(repr(float(row[k])) for k in SUMMARY_COLUMNS[3:10]), "" if cnt is None else int(cnt)])
    _exclusive_write_bytes(out_path, buf.getvalue().encode("utf-8"), out_path.name)
    return summary_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -B -m ocean.learning", description="Read-only SODA fit/generalization gap replay and summary diagnostics.")
    sub = parser.add_subparsers(dest="command", required=True)
    rp = sub.add_parser("replay", help="Replay SODA fine-tuning for one locked (model, seed) read-only.")
    rp.add_argument("--model", required=True, choices=VALID_MODELS)
    rp.add_argument("--seed", required=True, type=int, choices=VALID_SEEDS)
    rp.add_argument("--data", required=True, type=Path)
    rp.add_argument("--root", required=True, type=Path)
    rp.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    sp = sub.add_parser("summarize", help="Validate all replay JSONs for locked models and write one summary CSV.")
    sp.add_argument("--root", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.command == "replay" and (not _is_strict_int(args.threads) or args.threads < 1):
        raise ValueError(f"--threads must be >= 1, got {args.threads!r}")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    except ValueError as exc:
        print(f"ocean.learning error: {exc}", file=sys.stderr)
        return 1
    sensitive = (args.data, args.root) if args.command == "replay" else (args.root, args.out)
    try:
        if args.command == "replay":
            replay_soda_learning(args.model, args.seed, args.data, args.root, args.threads)
        else:
            summarize_learning(args.root, args.out)
    except Exception as exc:
        print(f"ocean.learning error: {train_mod._sanitize_error_message(str(exc), sensitive_paths=sensitive)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
