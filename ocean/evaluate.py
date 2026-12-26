"""Freeze verified refit artifacts and run locked GODAS evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np

BASE_MODELS: Tuple[str, ...] = ("A", "B", "C", "Hu")
ABC_MODELS: Tuple[str, ...] = ("A", "B", "C")
STATIC_MODEL: str = "S"
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
EPOCHS: Tuple[int, ...] = (4, 8, 12)
STEPS: Tuple[int, ...] = (0, 24, 72, 144, 240)

EVAL_YEARS: int = 34
SEASONS: int = 12
LEADS: int = 22
LONG_LEAD_SLICE: slice = slice(11, 22)

HAM_TOTAL_YEARS: int = 36
HAM_SLICE_START: int = 2
HAM_FILE_BYTES: int = HAM_TOTAL_YEARS * 4
DEFAULT_HAM_TOL: float = 2e-6
FREEZE_VERSION: int = 1

DEFAULT_HAM_REF: Path = Path(__file__).resolve().parents[1] / "results" / "Ham_scores.json"
DEFAULT_HAM_CELLS_REF: Path = (
    Path(__file__).resolve().parents[1] / "results" / "nino34" / "grid" / "cells.csv"
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ASCII_INT_RE = re.compile(r"^[0-9]+$")
_FREEZE_KEYS = frozenset(
    {
        "version",
        "primary",
        "static_required",
        "models",
        "seeds",
        "chosen",
        "selection",
        "dev_summary",
        "refit",
        "code",
    }
)
_FREEZE_CHOSEN_ENTRY_KEYS = frozenset({"epoch", "step", "rmse"})
_FREEZE_FILE_REF_KEYS = frozenset({"path", "sha256"})
_FREEZE_REFIT_ENTRY_KEYS = frozenset(
    {
        "epoch",
        "step",
        "model_path",
        "model_sha256",
        "done_path",
        "done_sha256",
        "selection_sha256",
        "dev_done_sha256",
        "dev_npz_sha256",
        "pre_sha256",
    }
)


class FreezeError(ValueError):
    """Raised when a run freeze manifest or locked artifact fails verification."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise FreezeError(f"Invalid SHA-256 digest for {label}")
    return value


def _sha256_file(path: Path, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise FreezeError(f"Missing required regular file: {label}")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise FreezeError(f"Failed to read file for hashing: {label}") from exc
    return digest.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _read_json(
    path: Path,
    *,
    label: str,
    error_cls: type[Exception] = FreezeError,
    reject_symlink: bool = False,
) -> Any:
    if (reject_symlink and path.is_symlink()) or not path.is_file():
        raise error_cls(f"Missing required JSON file: {label}")
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise error_cls(f"Failed to parse finite JSON file {label}: {exc}") from exc


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    encoded = serialized.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _write_npz_atomic(path: Path, arrays: Mapping[str, Any]) -> None:
    import numpy as np

    clean: Dict[str, Any] = {}
    for key, value in arrays.items():
        arr = np.ascontiguousarray(value)
        if arr.dtype == object or arr.dtype.kind not in ("b", "i", "u", "f"):
            raise ValueError(f"Array {key!r} must have a numeric dtype, got {arr.dtype}")
        if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Array {key!r} contains non-finite values")
        clean[key] = arr

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            np.savez(handle, **clean)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _safe_relative_path(base_dir: Path, rel_str: Any, label: str) -> Path:
    if not isinstance(rel_str, str) or not rel_str or "\\" in rel_str:
        raise FreezeError(f"Invalid relative path for {label}")
    parts = rel_str.split("/")
    if any(part in ("", ".", "..") or ":" in part for part in parts):
        raise FreezeError(f"Unsafe relative path for {label}: {rel_str}")
    base_resolved = base_dir.resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise FreezeError(f"Path traversal rejected for {label}: {rel_str}") from exc
    return candidate


def _resolve_package_dir(package_dir: Optional[Path]) -> Path:
    pkg_dir = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    if not pkg_dir.is_dir():
        raise FreezeError("Package directory does not exist")
    return pkg_dir


def _collect_code_digests(package_dir: Path) -> Dict[str, str]:
    py_files = sorted(
        (p for p in package_dir.iterdir() if p.is_file() and not p.is_symlink() and p.suffix == ".py"),
        key=lambda p: p.name,
    )
    if not py_files:
        raise FreezeError("No Python source files found in package directory")
    return {f"ocean/{p.name}": _sha256_file(p, f"ocean/{p.name}") for p in py_files}


def _verify_code_mapping(
    code_map: Any,
    *,
    package_dir: Path,
    current_code: Mapping[str, str],
    label: str,
) -> None:
    if not isinstance(code_map, dict) or not code_map:
        raise FreezeError(f"Expected non-empty dict for {label}")
    for rel_key, raw_digest in code_map.items():
        if not isinstance(rel_key, str) or not rel_key:
            raise FreezeError(f"Invalid code path key in {label}")
        expected = _validate_sha256(raw_digest, f"{label}[{rel_key}]")
        if rel_key.startswith("ocean/"):
            sub_rel = rel_key[len("ocean/") :]
            if "/" not in sub_rel:
                actual = current_code.get(rel_key)
                if actual is None:
                    raise FreezeError(f"Listed source file missing on disk: {rel_key} ({label})")
            else:
                target = _safe_relative_path(package_dir, sub_rel, f"{label}[{rel_key}]")
                actual = _sha256_file(target, rel_key)
        else:
            target = _safe_relative_path(package_dir.parent, rel_key, f"{label}[{rel_key}]")
            actual = _sha256_file(target, rel_key)
        if actual != expected:
            raise FreezeError(f"Source digest mismatch for {rel_key} ({label})")


def _active_models_for(static_required: bool) -> Tuple[str, ...]:
    return BASE_MODELS + (STATIC_MODEL,) if static_required else BASE_MODELS


def _ensure_eval_absent(run_root: Path, *, allow_empty_dir: bool) -> None:
    """Refuse to proceed when evaluation artifacts already exist under RUN/eval."""
    eval_dir = run_root / "eval"
    if eval_dir.is_symlink() or (eval_dir.exists() and not eval_dir.is_dir()):
        raise FreezeError("RUN/eval exists and is not a regular directory; refusing to overwrite")
    if eval_dir.is_dir():
        for name in ("predictions.npz", "summary.json"):
            artifact = eval_dir / name
            if artifact.exists() or artifact.is_symlink():
                raise FreezeError(
                    f"Completed evaluation artifact RUN/eval/{name} already exists; "
                    "refusing to overwrite"
                )
        if not allow_empty_dir:
            try:
                has_entries = any(eval_dir.iterdir())
            except OSError as exc:
                raise FreezeError(f"Failed to inspect RUN/eval directory: {exc}") from exc
            if has_entries:
                raise FreezeError("RUN/eval is not empty; refusing to proceed")


def _import_select_module() -> Any:
    try:
        return importlib.import_module("ocean.select")
    except ImportError as exc:
        raise FreezeError(
            "ocean.select (requires NumPy) is unavailable for independent selection "
            f"verification: {exc}"
        ) from exc


def _verify_selection_independent(
    run_root: Path,
    package_dir: Path,
) -> Tuple[Any, Dict[str, Any]]:
    ocean_select = _import_select_module()
    try:
        verified = ocean_select.verify_selection(run_root, package_dir=package_dir)
    except ocean_select.ValidationError as exc:
        raise FreezeError(f"Independent selection verification failed: {exc}") from exc
    return ocean_select, verified


def _validate_chosen_map(
    chosen: Any,
    active_models: Tuple[str, ...],
    label: str,
    *,
    exact_keys: bool = False,
) -> Dict[str, Dict[str, Any]]:
    if not isinstance(chosen, dict):
        raise FreezeError(f"{label} must be a mapping")
    expected_keys = set(active_models)
    actual_keys = set(chosen.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise FreezeError(
            f"{label} model keys mismatch (missing={missing}, extra={extra})"
        )
    normalized: Dict[str, Dict[str, Any]] = {}
    for model_name in active_models:
        entry = chosen[model_name]
        if not isinstance(entry, dict):
            raise FreezeError(f"{label}[{model_name}] must be a mapping")
        if exact_keys and set(entry.keys()) != _FREEZE_CHOSEN_ENTRY_KEYS:
            missing = sorted(_FREEZE_CHOSEN_ENTRY_KEYS - set(entry.keys()))
            extra = sorted(set(entry.keys()) - _FREEZE_CHOSEN_ENTRY_KEYS)
            raise FreezeError(
                f"{label}[{model_name}] keys mismatch (missing={missing}, extra={extra})"
            )
        epoch = entry.get("epoch")
        step = entry.get("step")
        rmse = entry.get("rmse")
        if not _is_strict_int(epoch) or epoch not in EPOCHS:
            raise FreezeError(f"Invalid epoch in {label}[{model_name}]: {epoch!r}")
        if not _is_strict_int(step) or step not in STEPS:
            raise FreezeError(f"Invalid step in {label}[{model_name}]: {step!r}")
        if not _is_finite_number(rmse) or float(rmse) < 0.0:
            raise FreezeError(f"Invalid rmse in {label}[{model_name}]: {rmse!r}")
        normalized[model_name] = {
            "epoch": int(epoch),
            "step": int(step),
            "rmse": float(rmse),
        }
    return normalized


def _validate_refit_tree(
    root: Path,
    active_models: Tuple[str, ...],
    chosen: Mapping[str, Mapping[str, Any]],
    *,
    ocean_select: Any,
    verified_sel: Mapping[str, Any],
    package_dir: Path,
    current_code: Mapping[str, str],
    selection_sha: str,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    refit_dir = root / "refit"
    if refit_dir.is_symlink() or not refit_dir.is_dir():
        raise FreezeError("Missing regular refit directory")

    found_model_entries = list(refit_dir.iterdir())
    for entry in found_model_entries:
        if entry.is_symlink() or not entry.is_dir():
            raise FreezeError(f"Unexpected non-directory or symlink entry in refit/: {entry.name}")
    found_model_names = {entry.name for entry in found_model_entries}
    expected_model_names = set(active_models)
    if found_model_names != expected_model_names:
        missing = sorted(expected_model_names - found_model_names)
        extra = sorted(found_model_names - expected_model_names)
        raise FreezeError(
            f"refit/ model directories mismatch (missing={missing}, extra={extra})"
        )

    expected_seed_names = {str(s) for s in SEEDS}
    dev_artifacts: Mapping[str, Mapping[str, Mapping[str, Any]]] = verified_sel["dev_artifacts"]
    dev_data_digest: Mapping[str, Any] = verified_sel["data_digest"]
    dev_soda_archive: Mapping[str, Any] = dev_data_digest["archives"]["SODA"]
    expected_config: Mapping[str, Any] = verified_sel["config"]
    expected_code_sha256: Mapping[str, str] = verified_sel["code_sha256"]
    expected_code_digest: str = str(verified_sel["code_digest"])
    dev_model_params: Mapping[str, Mapping[str, int]] = verified_sel["model_params"]

    refit_soda_issue_count: Optional[int] = None
    refit_records: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for model_name in active_models:
        model_dir = refit_dir / model_name
        found_seed_entries = list(model_dir.iterdir())
        for entry in found_seed_entries:
            if entry.is_symlink() or not entry.is_dir():
                raise FreezeError(
                    f"Unexpected non-directory or symlink entry in refit/{model_name}/: {entry.name}"
                )
        found_seed_names = {entry.name for entry in found_seed_entries}
        if found_seed_names != expected_seed_names:
            missing = sorted(expected_seed_names - found_seed_names)
            extra = sorted(found_seed_names - expected_seed_names)
            raise FreezeError(
                f"refit/{model_name}/ seed directories mismatch "
                f"(missing={missing}, extra={extra})"
            )

        expected_epoch = int(chosen[model_name]["epoch"])
        expected_step = int(chosen[model_name]["step"])
        expected_params = dev_model_params[model_name]
        model_records: Dict[str, Dict[str, Any]] = {}

        for seed in SEEDS:
            seed_str = str(seed)
            seed_dir = model_dir / seed_str
            rel_model_path = f"refit/{model_name}/{seed_str}/model.pt"
            rel_done_path = f"refit/{model_name}/{seed_str}/done.json"
            model_path = seed_dir / "model.pt"
            done_path = seed_dir / "done.json"

            if model_path.is_symlink() or not model_path.is_file():
                raise FreezeError(f"Missing regular refit weight file: {rel_model_path}")
            if model_path.stat().st_size <= 0:
                raise FreezeError(f"Empty refit weight file: {rel_model_path}")
            if done_path.is_symlink() or not done_path.is_file():
                raise FreezeError(f"Missing regular refit completion manifest: {rel_done_path}")

            model_sha = _sha256_file(model_path, rel_model_path)
            done_sha = _sha256_file(done_path, rel_done_path)
            done = _read_json(
                done_path,
                label=rel_done_path,
                error_cls=FreezeError,
                reject_symlink=True,
            )
            if not isinstance(done, dict):
                raise FreezeError(f"Refit manifest must be a JSON object: {rel_done_path}")

            done_stage = done.get("stage")
            if not isinstance(done_stage, str) or done_stage != "refit":
                raise FreezeError(
                    f"Stage mismatch in {rel_done_path}: expected 'refit', got {done_stage!r}"
                )

            done_model = done.get("model")
            if not isinstance(done_model, str) or done_model != model_name:
                raise FreezeError(
                    f"Model mismatch in {rel_done_path}: expected {model_name!r}, got {done_model!r}"
                )

            done_seed = done.get("seed")
            if not _is_strict_int(done_seed) or done_seed != seed:
                raise FreezeError(
                    f"Seed mismatch in {rel_done_path}: expected {seed}, got {done_seed!r}"
                )

            done_epoch = done.get("epoch")
            if not _is_strict_int(done_epoch) or done_epoch != expected_epoch:
                raise FreezeError(
                    f"Epoch mismatch in {rel_done_path}: expected {expected_epoch}, got {done_epoch!r}"
                )

            done_step = done.get("step")
            if not _is_strict_int(done_step) or done_step != expected_step:
                raise FreezeError(
                    f"Step mismatch in {rel_done_path}: expected {expected_step}, got {done_step!r}"
                )

            done_model_sha = _validate_sha256(done.get("sha256"), f"{rel_done_path}.sha256")
            if done_model_sha != model_sha:
                raise FreezeError(
                    f"Weight SHA-256 mismatch between {rel_done_path} and {rel_model_path}"
                )

            dev_meta = dev_artifacts[model_name][seed_str]
            expected_dev_done_sha = _validate_sha256(
                dev_meta["dev_done_sha256"],
                f"dev/{model_name}/{seed_str}/done.json",
            )
            expected_dev_npz_sha = _validate_sha256(
                dev_meta["dev_npz_sha256"],
                f"dev/{model_name}/{seed_str}/dev.npz",
            )
            expected_pre_sha = _validate_sha256(
                dev_meta["pre_sha256"][str(expected_epoch)],
                f"dev/{model_name}/{seed_str}/pre{expected_epoch:02d}.pt",
            )

            done_sel_sha = _validate_sha256(
                done.get("selection_sha256"),
                f"{rel_done_path}.selection_sha256",
            )
            if done_sel_sha != selection_sha:
                raise FreezeError(
                    f"Selection SHA-256 mismatch between {rel_done_path} and selection.json"
                )

            done_dev_done_sha = _validate_sha256(
                done.get("dev_done_sha256"),
                f"{rel_done_path}.dev_done_sha256",
            )
            if done_dev_done_sha != expected_dev_done_sha:
                raise FreezeError(
                    f"dev_done_sha256 mismatch between {rel_done_path} and "
                    f"dev/{model_name}/{seed_str}/done.json"
                )

            done_dev_npz_sha = _validate_sha256(
                done.get("dev_npz_sha256"),
                f"{rel_done_path}.dev_npz_sha256",
            )
            if done_dev_npz_sha != expected_dev_npz_sha:
                raise FreezeError(
                    f"dev_npz_sha256 mismatch between {rel_done_path} and "
                    f"dev/{model_name}/{seed_str}/dev.npz"
                )

            done_pre_sha = _validate_sha256(
                done.get("pre_sha256"),
                f"{rel_done_path}.pre_sha256",
            )
            if done_pre_sha != expected_pre_sha:
                raise FreezeError(
                    f"Pretrain digest mismatch between {rel_done_path} and "
                    f"dev/{model_name}/{seed_str}/pre{expected_epoch:02d}.pt"
                )

            try:
                ocean_select.validate_config_dict(
                    done.get("config"),
                    rel_done_path,
                    expected=expected_config,
                )
                ocean_select.validate_code_sha256_and_digest(
                    done.get("code_sha256"),
                    done.get("code_digest"),
                    package_dir,
                    rel_done_path,
                    expected_code_sha256=expected_code_sha256,
                    expected_code_digest=expected_code_digest,
                )
                refit_data_digest = ocean_select.validate_data_digest(
                    done.get("data_digest"),
                    rel_done_path,
                    expected_archives=ocean_select.REFIT_ARCHIVE_NAMES,
                    expected_issue_keys=ocean_select.REFIT_ISSUE_COUNT_KEYS,
                )
            except ocean_select.ValidationError as exc:
                raise FreezeError(f"Refit provenance validation failed: {exc}") from exc

            if refit_data_digest["archives"]["SODA"] != dev_soda_archive:
                raise FreezeError(
                    f"SODA archive digest mismatch between {rel_done_path} and development runs"
                )
            soda_refit_count = int(refit_data_digest["issue_counts"]["soda_refit"])
            if refit_soda_issue_count is None:
                refit_soda_issue_count = soda_refit_count
            elif soda_refit_count != refit_soda_issue_count:
                raise FreezeError(
                    f"Inconsistent soda_refit issue count across refit jobs at {rel_done_path}"
                )

            params_total = done.get("params_total")
            params_trainable = done.get("params_trainable")
            if (
                not _is_strict_int(params_total)
                or not _is_strict_int(params_trainable)
                or params_total != expected_params["params_total"]
                or params_trainable != expected_params["params_trainable"]
            ):
                raise FreezeError(
                    f"Parameter count mismatch between {rel_done_path} and development runs"
                )

            if "threads" in done:
                threads = done["threads"]
                if not _is_strict_int(threads) or threads < 1:
                    raise FreezeError(f"Invalid threads in {rel_done_path}: {threads!r}")
            if "elapsed_sec" in done:
                elapsed_sec = done["elapsed_sec"]
                if not _is_finite_number(elapsed_sec) or float(elapsed_sec) < 0.0:
                    raise FreezeError(f"Invalid elapsed_sec in {rel_done_path}: {elapsed_sec!r}")

            if "code" in done and done["code"] is not None:
                _verify_code_mapping(
                    done["code"],
                    package_dir=package_dir,
                    current_code=current_code,
                    label=f"{rel_done_path}.code",
                )

            model_records[seed_str] = {
                "epoch": expected_epoch,
                "step": expected_step,
                "model_path": rel_model_path,
                "model_sha256": model_sha,
                "done_path": rel_done_path,
                "done_sha256": done_sha,
                "selection_sha256": selection_sha,
                "dev_done_sha256": expected_dev_done_sha,
                "dev_npz_sha256": expected_dev_npz_sha,
                "pre_sha256": expected_pre_sha,
            }

        refit_records[model_name] = model_records

    return refit_records


def freeze_run(root: Path, *, package_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Validate selection and all refit artifacts, then write RUN/freeze.json."""
    run_root = Path(root)
    if not run_root.is_dir():
        raise FreezeError("Run root directory does not exist")

    freeze_path = run_root / "freeze.json"
    if freeze_path.exists() or freeze_path.is_symlink():
        raise FreezeError("Freeze manifest already exists; refusing to overwrite")

    _ensure_eval_absent(run_root, allow_empty_dir=False)

    pkg_dir = _resolve_package_dir(package_dir)
    current_code = _collect_code_digests(pkg_dir)

    ocean_select, verified_sel = _verify_selection_independent(run_root, pkg_dir)
    selection = verified_sel["selection"]
    selection_sha = str(verified_sel["selection_sha256"])
    dev_summary_sha = str(verified_sel["dev_summary_sha256"])

    primary = str(selection["primary"])
    static_required = bool(selection["static_required"])
    active_models = _active_models_for(static_required)
    chosen = _validate_chosen_map(selection.get("chosen"), active_models, "selection.chosen")

    _verify_code_mapping(
        selection["digests"]["code"],
        package_dir=pkg_dir,
        current_code=current_code,
        label="selection.digests.code",
    )

    refit_records = _validate_refit_tree(
        run_root,
        active_models,
        chosen,
        ocean_select=ocean_select,
        verified_sel=verified_sel,
        package_dir=pkg_dir,
        current_code=current_code,
        selection_sha=selection_sha,
    )

    manifest: Dict[str, Any] = {
        "version": FREEZE_VERSION,
        "primary": primary,
        "static_required": static_required,
        "models": list(active_models),
        "seeds": list(SEEDS),
        "chosen": chosen,
        "selection": {
            "path": "selection.json",
            "sha256": selection_sha,
        },
        "dev_summary": {
            "path": "dev_summary.csv",
            "sha256": dev_summary_sha,
        },
        "refit": refit_records,
        "code": current_code,
    }

    _write_json_atomic(freeze_path, manifest)
    return manifest


def verify_freeze(root: Path, *, package_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Verify RUN/freeze.json against recomputed selection, refit weights, and source code."""
    run_root = Path(root)
    if not run_root.is_dir():
        raise FreezeError("Run root directory does not exist")

    pkg_dir = _resolve_package_dir(package_dir)
    current_code = _collect_code_digests(pkg_dir)

    freeze_path = run_root / "freeze.json"
    freeze = _read_json(
        freeze_path,
        label="freeze.json",
        error_cls=FreezeError,
        reject_symlink=True,
    )
    if not isinstance(freeze, dict):
        raise FreezeError("freeze.json must be a JSON object")
    if set(freeze.keys()) != _FREEZE_KEYS:
        missing = sorted(_FREEZE_KEYS - set(freeze.keys()))
        extra = sorted(set(freeze.keys()) - _FREEZE_KEYS)
        raise FreezeError(f"freeze.json keys mismatch (missing={missing}, extra={extra})")

    version = freeze.get("version")
    if not _is_strict_int(version) or version != FREEZE_VERSION:
        raise FreezeError(f"Unsupported freeze.json version: {version!r}")

    primary = freeze.get("primary")
    if not isinstance(primary, str) or primary not in ABC_MODELS:
        raise FreezeError(f"Invalid primary model in freeze.json: {primary!r}")

    static_required = freeze.get("static_required")
    if not _is_strict_bool(static_required):
        raise FreezeError("freeze.json static_required must be a strict boolean")

    active_models = _active_models_for(static_required)

    models_field = freeze.get("models")
    if (
        not isinstance(models_field, list)
        or not all(isinstance(m, str) for m in models_field)
        or tuple(models_field) != active_models
    ):
        raise FreezeError(
            f"freeze.json models mismatch: expected {list(active_models)}, got {models_field!r}"
        )

    seeds_field = freeze.get("seeds")
    if (
        not isinstance(seeds_field, list)
        or not all(_is_strict_int(s) for s in seeds_field)
        or tuple(seeds_field) != SEEDS
    ):
        raise FreezeError(
            f"freeze.json seeds mismatch: expected {list(SEEDS)}, got {seeds_field!r}"
        )

    freeze_chosen = _validate_chosen_map(
        freeze.get("chosen"),
        active_models,
        "freeze.chosen",
        exact_keys=True,
    )

    selection_block = freeze.get("selection")
    if (
        not isinstance(selection_block, dict)
        or set(selection_block.keys()) != _FREEZE_FILE_REF_KEYS
        or selection_block.get("path") != "selection.json"
    ):
        raise FreezeError("freeze.json selection block is malformed")
    expected_selection_sha = _validate_sha256(
        selection_block.get("sha256"), "freeze.selection.sha256"
    )

    code_block = freeze.get("code")
    if not isinstance(code_block, dict) or not code_block:
        raise FreezeError("freeze.json code block must be a non-empty mapping")
    freeze_code: Dict[str, str] = {}
    for code_key, code_sha in code_block.items():
        if not isinstance(code_key, str) or not code_key.startswith("ocean/"):
            raise FreezeError(f"Invalid code key in freeze.json: {code_key!r}")
        freeze_code[code_key] = _validate_sha256(code_sha, f"freeze.code[{code_key}]")

    if set(current_code.keys()) != set(freeze_code.keys()):
        added = sorted(set(current_code.keys()) - set(freeze_code.keys()))
        removed = sorted(set(freeze_code.keys()) - set(current_code.keys()))
        raise FreezeError(
            f"Package Python file set changed since freeze (added={added}, removed={removed})"
        )
    for code_key, expected_sha in freeze_code.items():
        if current_code[code_key] != expected_sha:
            raise FreezeError(f"Source file modified since freeze: {code_key}")

    actual_selection_sha = _sha256_file(run_root / "selection.json", "selection.json")
    if actual_selection_sha != expected_selection_sha:
        raise FreezeError("selection.json SHA-256 does not match freeze.json")

    ocean_select, verified_sel = _verify_selection_independent(run_root, pkg_dir)
    selection = verified_sel["selection"]
    if str(verified_sel["selection_sha256"]) != actual_selection_sha:
        raise FreezeError("selection.json changed during verification")

    sel_primary = str(selection["primary"])
    sel_static = bool(selection["static_required"])
    sel_models = tuple(selection["models"])
    sel_chosen = _validate_chosen_map(selection["chosen"], active_models, "selection.chosen")
    sel_dev_summary_sha = str(verified_sel["dev_summary_sha256"])

    _verify_code_mapping(
        selection["digests"]["code"],
        package_dir=pkg_dir,
        current_code=current_code,
        label="selection.digests.code",
    )

    if sel_primary != primary or sel_static != static_required or sel_models != active_models:
        raise FreezeError("selection.json metadata does not match freeze.json")
    for model_name in active_models:
        if (
            sel_chosen[model_name]["epoch"] != freeze_chosen[model_name]["epoch"]
            or sel_chosen[model_name]["step"] != freeze_chosen[model_name]["step"]
            or sel_chosen[model_name]["rmse"] != freeze_chosen[model_name]["rmse"]
        ):
            raise FreezeError(
                f"selection.json chosen entry for {model_name} does not match freeze.json"
            )

    dev_summary_block = freeze.get("dev_summary")
    if (
        not isinstance(dev_summary_block, dict)
        or set(dev_summary_block.keys()) != _FREEZE_FILE_REF_KEYS
        or dev_summary_block.get("path") != "dev_summary.csv"
    ):
        raise FreezeError("freeze.json dev_summary block is malformed")
    expected_csv_sha = _validate_sha256(
        dev_summary_block.get("sha256"), "freeze.dev_summary.sha256"
    )
    actual_csv_sha = _sha256_file(run_root / "dev_summary.csv", "dev_summary.csv")
    if actual_csv_sha != expected_csv_sha:
        raise FreezeError("dev_summary.csv SHA-256 does not match freeze.json")
    if sel_dev_summary_sha != expected_csv_sha:
        raise FreezeError("dev_summary.csv digest mismatch between selection.json and freeze.json")

    freeze_refit = freeze.get("refit")
    if not isinstance(freeze_refit, dict) or set(freeze_refit.keys()) != set(active_models):
        raise FreezeError("freeze.json refit model keys do not match active models")

    actual_refit = _validate_refit_tree(
        run_root,
        active_models,
        freeze_chosen,
        ocean_select=ocean_select,
        verified_sel=verified_sel,
        package_dir=pkg_dir,
        current_code=current_code,
        selection_sha=actual_selection_sha,
    )

    expected_seed_keys = {str(s) for s in SEEDS}
    for model_name in active_models:
        model_block = freeze_refit[model_name]
        if not isinstance(model_block, dict) or set(model_block.keys()) != expected_seed_keys:
            raise FreezeError(f"freeze.json refit seeds malformed for model {model_name}")
        for seed in SEEDS:
            seed_str = str(seed)
            recorded = model_block[seed_str]
            actual = actual_refit[model_name][seed_str]
            if not isinstance(recorded, dict):
                raise FreezeError(f"freeze.json refit record malformed for {model_name}/{seed_str}")
            if set(recorded.keys()) != _FREEZE_REFIT_ENTRY_KEYS:
                missing = sorted(_FREEZE_REFIT_ENTRY_KEYS - set(recorded.keys()))
                extra = sorted(set(recorded.keys()) - _FREEZE_REFIT_ENTRY_KEYS)
                raise FreezeError(
                    f"freeze.json refit keys mismatch for {model_name}/{seed_str} "
                    f"(missing={missing}, extra={extra})"
                )
            rec_epoch = recorded.get("epoch")
            rec_step = recorded.get("step")
            if not _is_strict_int(rec_epoch) or rec_epoch != actual["epoch"]:
                raise FreezeError(f"freeze.json epoch mismatch for {model_name}/{seed_str}")
            if not _is_strict_int(rec_step) or rec_step != actual["step"]:
                raise FreezeError(f"freeze.json step mismatch for {model_name}/{seed_str}")
            if recorded.get("model_path") != actual["model_path"]:
                raise FreezeError(f"freeze.json model_path mismatch for {model_name}/{seed_str}")
            if recorded.get("done_path") != actual["done_path"]:
                raise FreezeError(f"freeze.json done_path mismatch for {model_name}/{seed_str}")
            for digest_key in (
                "model_sha256",
                "done_sha256",
                "selection_sha256",
                "dev_done_sha256",
                "dev_npz_sha256",
                "pre_sha256",
            ):
                rec_digest = _validate_sha256(
                    recorded.get(digest_key),
                    f"freeze.refit.{model_name}.{seed_str}.{digest_key}",
                )
                if rec_digest != actual[digest_key]:
                    raise FreezeError(
                        f"Refit {digest_key} modified since freeze for {model_name}/{seed_str}"
                    )

    return freeze


def load_ham_forecasts(ham_dir: Path) -> np.ndarray:
    """Read Ham et al. 40-member combination forecasts for L=2..23, M=1..12."""
    import numpy as np

    base = Path(ham_dir)
    cube = np.empty((EVAL_YEARS, SEASONS, LEADS), dtype=np.float32)
    for lead in range(2, 2 + LEADS):
        lead_idx = lead - 2
        for season in range(1, 1 + SEASONS):
            season_idx = season - 1
            rel = f"CNN/output/nino34_{lead}month_{season}/combination.gdat"
            gdat_path = base / "CNN" / "output" / f"nino34_{lead}month_{season}" / "combination.gdat"
            if not gdat_path.is_file():
                raise FileNotFoundError(f"Missing Ham forecast file: {rel}")
            raw = gdat_path.read_bytes()
            if len(raw) != HAM_FILE_BYTES:
                raise ValueError(
                    f"Invalid Ham forecast file size for {rel}: "
                    f"expected {HAM_FILE_BYTES} bytes, got {len(raw)}"
                )
            values = np.frombuffer(raw, dtype="<f4")
            sliced = values[HAM_SLICE_START:]
            if sliced.shape != (EVAL_YEARS,):
                raise ValueError(f"Unexpected Ham slice shape for {rel}: {sliced.shape}")
            if not np.all(np.isfinite(sliced)):
                raise ValueError(f"Non-finite values in Ham forecast file: {rel}")
            cube[:, season_idx, lead_idx] = sliced.astype(np.float32, copy=False)
    return np.ascontiguousarray(cube, dtype=np.float32)


def _resolve_ham_cells_ref(
    ref_path: Path,
    cells_ref_path: Optional[Path],
) -> Path:
    if cells_ref_path is not None:
        return Path(cells_ref_path)
    if ref_path.resolve() == DEFAULT_HAM_REF.resolve():
        return DEFAULT_HAM_CELLS_REF
    sibling_cells = ref_path.with_name("cells.csv")
    if sibling_cells.is_file():
        return sibling_cells
    raise ValueError(
        "Custom Ham_scores.json requires a matching synthetic cells.csv "
        "(pass cells_ref_path / --ham-cells-ref or place cells.csv beside Ham_scores.json)"
    )


def _load_ham_rmse_ref(cells_path: Path) -> Dict[Tuple[int, int], float]:
    if not cells_path.is_file():
        raise ValueError(f"Missing Ham RMSE reference CSV: {cells_path.name}")

    rmse_map: Dict[Tuple[int, int], float] = {}
    try:
        with cells_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            if not fieldnames:
                raise ValueError("Ham cells CSV is missing header row")
            if len(set(fieldnames)) != len(fieldnames):
                raise ValueError("Ham cells CSV contains duplicate column names")
            required_cols = {"lead", "month", "method", "rmse"}
            missing_cols = sorted(required_cols - set(fieldnames))
            if missing_cols:
                raise ValueError(f"Ham cells CSV missing required columns: {missing_cols}")

            has_target_months = "target_months" in fieldnames
            has_n = "n" in fieldnames

            for row_num, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(f"Malformed row {row_num} in Ham cells CSV (extra columns)")
                if row.get("method") != "ham":
                    continue

                raw_lead = row.get("lead")
                raw_month = row.get("month")
                raw_rmse = row.get("rmse")
                if not isinstance(raw_lead, str) or _ASCII_INT_RE.fullmatch(raw_lead) is None:
                    raise ValueError(f"Invalid lead at row {row_num} in Ham cells CSV: {raw_lead!r}")
                lead = int(raw_lead)
                if lead == 1:
                    continue
                if not (2 <= lead < 2 + LEADS):
                    raise ValueError(f"Unexpected Ham lead {lead} at row {row_num} in cells CSV")

                if not isinstance(raw_month, str) or _ASCII_INT_RE.fullmatch(raw_month) is None:
                    raise ValueError(
                        f"Invalid month at row {row_num} in Ham cells CSV: {raw_month!r}"
                    )
                month = int(raw_month)
                if not (1 <= month <= SEASONS):
                    raise ValueError(f"Unexpected Ham month {month} at row {row_num} in cells CSV")

                if has_target_months and row.get("target_months") != "3":
                    raise ValueError(
                        f"Unexpected target_months={row.get('target_months')!r} for Ham "
                        f"at L={lead}, M={month}"
                    )
                if has_n and row.get("n") != str(EVAL_YEARS):
                    raise ValueError(
                        f"Unexpected n={row.get('n')!r} for Ham at L={lead}, M={month}"
                    )

                if not isinstance(raw_rmse, str) or not raw_rmse:
                    raise ValueError(
                        f"Missing Ham rmse at L={lead}, M={month} in cells CSV"
                    )
                try:
                    rmse_val = float(raw_rmse)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid Ham rmse at L={lead}, M={month} in cells CSV: {raw_rmse!r}"
                    ) from exc
                if not math.isfinite(rmse_val) or rmse_val < 0.0:
                    raise ValueError(
                        f"Non-finite or negative Ham rmse at L={lead}, M={month} in cells CSV"
                    )

                cell_key = (lead, month)
                if cell_key in rmse_map:
                    raise ValueError(
                        f"Duplicate Ham cell entry at L={lead}, M={month} in cells CSV"
                    )
                rmse_map[cell_key] = rmse_val
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f"Failed to read Ham cells CSV: {exc}") from exc

    expected_cells = {
        (lead, month)
        for lead in range(2, 2 + LEADS)
        for month in range(1, 1 + SEASONS)
    }
    if set(rmse_map.keys()) != expected_cells:
        missing = sorted(expected_cells - set(rmse_map.keys()))
        raise ValueError(
            f"Ham cells CSV does not cover all {len(expected_cells)} cells "
            f"(got {len(rmse_map)}, missing_sample={missing[:5]})"
        )
    return rmse_map


def verify_ham_scores(
    ham: np.ndarray,
    truth: np.ndarray,
    ref_path: Path,
    tol: float = DEFAULT_HAM_TOL,
    *,
    cells_ref_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify Ham 264-cell Pearson r and RMSE across L=2..23, M=1..12."""
    import numpy as np

    if not _is_finite_number(tol) or float(tol) < 0.0:
        raise ValueError(f"Tolerance must be a non-negative finite number, got {tol!r}")
    tol_f = float(tol)

    ham_arr = np.asarray(ham, dtype=np.float64)
    truth_arr = np.asarray(truth, dtype=np.float64)
    expected_shape = (EVAL_YEARS, SEASONS, LEADS)
    if ham_arr.shape != expected_shape:
        raise ValueError(f"Invalid Ham cube shape: {ham_arr.shape}, expected {expected_shape}")
    if truth_arr.shape != expected_shape:
        raise ValueError(f"Invalid truth cube shape: {truth_arr.shape}, expected {expected_shape}")
    if not np.all(np.isfinite(ham_arr)):
        raise ValueError("Ham forecast cube contains non-finite values")
    if not np.all(np.isfinite(truth_arr)):
        raise ValueError("Truth cube contains non-finite values")

    ref_p = Path(ref_path)
    rmse_ref_path = _resolve_ham_cells_ref(ref_p, cells_ref_path)

    ref_data = _read_json(ref_p, label="Ham_scores.json", error_cls=ValueError)
    if not isinstance(ref_data, dict) or "per_season" not in ref_data:
        raise ValueError("Ham_scores.json must be an object containing 'per_season'")
    per_season = ref_data["per_season"]
    if not isinstance(per_season, list) or len(per_season) != LEADS + 1:
        raise ValueError(
            f"Ham_scores.json per_season must have {LEADS + 1} lead rows, "
            f"got {len(per_season) if isinstance(per_season, list) else type(per_season).__name__}"
        )
    for row_idx, row in enumerate(per_season):
        if (
            not isinstance(row, list)
            or len(row) != SEASONS
            or not all(_is_finite_number(val) for val in row)
        ):
            raise ValueError(
                f"Ham_scores.json per_season row {row_idx} must contain {SEASONS} finite numbers"
            )

    rmse_ref_map = _load_ham_rmse_ref(rmse_ref_path)
    ref_rows = per_season[1 : 1 + LEADS]

    max_abs_diff = 0.0
    worst_lead = 2
    worst_season = 1
    worst_actual = 0.0
    worst_ref = 0.0

    rmse_max_abs_diff = 0.0
    worst_rmse_lead = 2
    worst_rmse_season = 1
    worst_rmse_actual = 0.0
    worst_rmse_ref = 0.0

    for lead_idx in range(LEADS):
        lead = lead_idx + 2
        for season_idx in range(SEASONS):
            season = season_idx + 1
            x = ham_arr[:, season_idx, lead_idx]
            y = truth_arr[:, season_idx, lead_idx]
            if bool(np.all(x == x[0])) or bool(np.all(y == y[0])):
                raise ValueError(
                    f"Undefined Pearson r during Ham verification at L={lead}, M={season}"
                )
            dx = x - float(np.mean(x))
            dy = y - float(np.mean(y))
            denom_sq = float(np.dot(dx, dx)) * float(np.dot(dy, dy))
            if not math.isfinite(denom_sq) or denom_sq <= 0.0:
                raise ValueError(
                    f"Undefined Pearson r during Ham verification at L={lead}, M={season}"
                )
            r_actual = float(np.dot(dx, dy)) / math.sqrt(denom_sq)
            r_ref = float(ref_rows[lead_idx][season_idx])
            diff = abs(r_actual - r_ref)
            if diff >= max_abs_diff:
                max_abs_diff = diff
                worst_lead = lead
                worst_season = season
                worst_actual = r_actual
                worst_ref = r_ref

            err = x - y
            rmse_actual = math.sqrt(float(np.mean(err * err)))
            if not math.isfinite(rmse_actual):
                raise ValueError(
                    f"Non-finite RMSE during Ham verification at L={lead}, M={season}"
                )
            rmse_ref = float(rmse_ref_map[(lead, season)])
            rmse_diff = abs(rmse_actual - rmse_ref)
            if rmse_diff >= rmse_max_abs_diff:
                rmse_max_abs_diff = rmse_diff
                worst_rmse_lead = lead
                worst_rmse_season = season
                worst_rmse_actual = rmse_actual
                worst_rmse_ref = rmse_ref

    if max_abs_diff > tol_f:
        raise ValueError(
            f"Ham score verification failed: max_abs_diff={max_abs_diff:.3e} > tol={tol_f:.3e} "
            f"at L={worst_lead}, M={worst_season} (actual={worst_actual:.9f}, ref={worst_ref:.9f})"
        )

    if rmse_max_abs_diff > tol_f:
        raise ValueError(
            f"Ham RMSE verification failed: rmse_max_abs_diff={rmse_max_abs_diff:.3e} > "
            f"tol={tol_f:.3e} at L={worst_rmse_lead}, M={worst_rmse_season} "
            f"(actual={worst_rmse_actual:.9f}, ref={worst_rmse_ref:.9f})"
        )

    return {
        "tolerance": tol_f,
        "max_abs_diff": float(max_abs_diff),
        "cells_checked": SEASONS * LEADS,
        "rmse_tolerance": tol_f,
        "rmse_max_abs_diff": float(rmse_max_abs_diff),
        "rmse_cells_checked": SEASONS * LEADS,
        "passed": True,
    }


def _compute_cube_metrics(pred: Any, truth: Any, label: str) -> Dict[str, float]:
    import numpy as np

    pred_f64 = np.asarray(pred, dtype=np.float64)
    truth_f64 = np.asarray(truth, dtype=np.float64)
    expected_shape = (EVAL_YEARS, SEASONS, LEADS)
    if pred_f64.shape != expected_shape or truth_f64.shape != expected_shape:
        raise ValueError(
            f"Metrics input shape mismatch for {label}: "
            f"pred={pred_f64.shape}, truth={truth_f64.shape}"
        )

    err = pred_f64 - truth_f64
    rmse_grid = np.sqrt(np.mean(err * err, axis=0))
    bias_grid = np.mean(err, axis=0)

    dp = pred_f64 - np.mean(pred_f64, axis=0, keepdims=True)
    dt = truth_f64 - np.mean(truth_f64, axis=0, keepdims=True)
    std_p = np.sqrt(np.mean(dp * dp, axis=0))
    std_t = np.sqrt(np.mean(dt * dt, axis=0))

    p_const = np.all(pred_f64 == pred_f64[0:1], axis=0)
    t_const = np.all(truth_f64 == truth_f64[0:1], axis=0)
    if np.any(std_p <= 0.0) or np.any(std_t <= 0.0) or np.any(p_const) or np.any(t_const):
        raise ValueError(f"Zero variance encountered while computing metrics for {label}")

    r_grid = np.mean(dp * dt, axis=0) / (std_p * std_t)
    amp_ratio_grid = std_p / std_t

    result = {
        "mean_r": float(np.mean(r_grid)),
        "mean_rmse": float(np.mean(rmse_grid)),
        "mean_bias": float(np.mean(bias_grid)),
        "mean_amp_ratio": float(np.mean(amp_ratio_grid)),
        "long_r": float(np.mean(r_grid[:, LONG_LEAD_SLICE])),
        "long_rmse": float(np.mean(rmse_grid[:, LONG_LEAD_SLICE])),
    }
    if not all(math.isfinite(val) for val in result.values()):
        raise ValueError(f"Non-finite summary metric computed for {label}")
    return result


def predict_run(
    root: Path,
    data_dir: Path,
    ham_dir: Path,
    *,
    threads: int = 4,
    ham_ref: Optional[Path] = None,
    ham_cells_ref: Optional[Path] = None,
    batch_size: int = 64,
    package_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify freeze lock, check Ham benchmark, and generate locked GODAS forecasts."""
    run_root = Path(root)
    freeze = verify_freeze(run_root, package_dir=package_dir)
    _ensure_eval_absent(run_root, allow_empty_dir=True)

    if not _is_strict_int(threads) or threads < 1:
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}")
    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    import numpy as np
    import torch

    ocean_data = importlib.import_module("ocean.data")
    ocean_models = importlib.import_module("ocean.models")

    torch.set_num_threads(threads)

    archive = ocean_data.load_archive(Path(data_dir), "GODAS")
    issues = ocean_data.make_issues(archive, 2, 36, months=3)
    truth = np.asarray(ocean_data.cube(issues, issues.y), dtype=np.float32)
    if truth.shape != (EVAL_YEARS, SEASONS, LEADS):
        raise ValueError(
            f"Unexpected GODAS truth cube shape: {truth.shape}, "
            f"expected {(EVAL_YEARS, SEASONS, LEADS)}"
        )
    if not np.all(np.isfinite(truth)):
        raise ValueError("GODAS truth cube contains non-finite values")

    n_issues = int(issues.y.shape[0])
    if n_issues <= 0:
        raise ValueError("GODAS issues object contains no issues")
    all_indices = np.arange(n_issues, dtype=np.int64)

    ham = load_ham_forecasts(Path(ham_dir))
    ref_path = Path(ham_ref) if ham_ref is not None else DEFAULT_HAM_REF
    ham_check = verify_ham_scores(
        ham,
        truth,
        ref_path,
        tol=DEFAULT_HAM_TOL,
        cells_ref_path=ham_cells_ref,
    )

    active_models: List[str] = list(freeze["models"])
    seeds: List[int] = list(freeze["seeds"])

    arrays: Dict[str, Any] = {
        "truth": np.ascontiguousarray(truth, dtype=np.float32),
        "Ham": np.ascontiguousarray(ham, dtype=np.float32),
    }

    for model_name in active_models:
        seed_cubes = []
        for seed in seeds:
            rel_weight_path = freeze["refit"][model_name][str(seed)]["model_path"]
            weight_path = _safe_relative_path(
                run_root, rel_weight_path, f"refit/{model_name}/{seed}/model.pt"
            )
            model = ocean_models.build(model_name, months=3)
            state = torch.load(weight_path, map_location="cpu", weights_only=True)
            if not isinstance(state, Mapping):
                raise FreezeError(f"Refit weight file is not a state_dict mapping: {rel_weight_path}")
            model.load_state_dict(state, strict=True)
            model.eval()

            pred_issues = np.empty((n_issues, LEADS), dtype=np.float32)
            with torch.no_grad():
                for start in range(0, n_issues, batch_size):
                    stop = min(start + batch_size, n_issues)
                    idx = all_indices[start:stop]
                    x, month, wet, _y, _valid = ocean_data.batch(archive, issues, idx)
                    out = model(
                        torch.from_numpy(np.ascontiguousarray(x)),
                        torch.from_numpy(np.ascontiguousarray(month)),
                        torch.from_numpy(np.ascontiguousarray(wet)),
                    )
                    out_np = out.detach().cpu().numpy()
                    if out_np.shape != (len(idx), LEADS):
                        raise ValueError(
                            f"Model {model_name} (seed {seed}) returned shape {out_np.shape}, "
                            f"expected {(len(idx), LEADS)}"
                        )
                    if not np.all(np.isfinite(out_np)):
                        raise ValueError(
                            f"Model {model_name} (seed {seed}) produced non-finite predictions"
                        )
                    pred_issues[start:stop] = out_np.astype(np.float32, copy=False)

            seed_cube = np.asarray(ocean_data.cube(issues, pred_issues), dtype=np.float32)
            if seed_cube.shape != (EVAL_YEARS, SEASONS, LEADS):
                raise ValueError(
                    f"Scattered cube for {model_name} (seed {seed}) has shape {seed_cube.shape}, "
                    f"expected {(EVAL_YEARS, SEASONS, LEADS)}"
                )
            if not np.all(np.isfinite(seed_cube)):
                raise ValueError(
                    f"Scattered cube for {model_name} (seed {seed}) contains non-finite values"
                )
            seed_cubes.append(seed_cube)

        stacked = np.ascontiguousarray(np.stack(seed_cubes, axis=0), dtype=np.float32)
        if stacked.shape != (len(seeds), EVAL_YEARS, SEASONS, LEADS):
            raise ValueError(
                f"Unexpected stacked prediction shape for {model_name}: {stacked.shape}"
            )
        arrays[model_name] = stacked

    eval_dir = run_root / "eval"
    predictions_path = eval_dir / "predictions.npz"
    _write_npz_atomic(predictions_path, arrays)
    predictions_sha = _sha256_file(predictions_path, "eval/predictions.npz")
    freeze_sha = _sha256_file(run_root / "freeze.json", "freeze.json")

    metrics: Dict[str, Dict[str, float]] = {
        "Ham": _compute_cube_metrics(arrays["Ham"], arrays["truth"], "Ham")
    }
    for model_name in active_models:
        ens_mean = np.mean(arrays[model_name].astype(np.float64), axis=0)
        metrics[model_name] = _compute_cube_metrics(ens_mean, arrays["truth"], model_name)

    summary: Dict[str, Any] = {
        "predictions_path": "eval/predictions.npz",
        "predictions_sha256": predictions_sha,
        "freeze_path": "freeze.json",
        "freeze_sha256": freeze_sha,
        "primary": freeze["primary"],
        "static_required": freeze["static_required"],
        "models": list(active_models),
        "seeds": list(seeds),
        "shapes": {key: list(arr.shape) for key, arr in arrays.items()},
        "ham_check": ham_check,
        "metrics": metrics,
    }

    _write_json_atomic(eval_dir / "summary.json", summary)
    return summary


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {value}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m ocean.evaluate",
        description="Freeze verified refit artifacts and run locked GODAS evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze_parser = subparsers.add_parser(
        "freeze",
        help="Sign SHA-256 freeze manifest for selection and refit artifacts.",
    )
    freeze_parser.add_argument("--root", type=Path, required=True, help="Run directory.")

    predict_parser = subparsers.add_parser(
        "predict",
        help="Verify freeze manifest and run locked GODAS evaluation.",
    )
    predict_parser.add_argument("--root", type=Path, required=True, help="Run directory.")
    predict_parser.add_argument("--data", type=Path, required=True, help="Data directory.")
    predict_parser.add_argument("--ham", type=Path, required=True, help="Ham benchmark directory.")
    predict_parser.add_argument(
        "--threads",
        type=_positive_int,
        default=4,
        help="CPU thread count for PyTorch inference (default: 4).",
    )
    predict_parser.add_argument(
        "--ham-ref",
        type=Path,
        default=None,
        help="Optional path to Ham_scores.json reference file.",
    )
    predict_parser.add_argument(
        "--ham-cells-ref",
        type=Path,
        default=None,
        help="Optional path to cells.csv reference file for Ham RMSE verification.",
    )
    predict_parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=64,
        help="Inference batch size (default: 64).",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "freeze":
        manifest = freeze_run(args.root)
        print(
            f"Frozen run: primary={manifest['primary']} "
            f"models={len(manifest['models'])} seeds={len(manifest['seeds'])}"
        )
        return 0

    if args.command == "predict":
        summary = predict_run(
            args.root,
            args.data,
            args.ham,
            threads=args.threads,
            ham_ref=args.ham_ref,
            ham_cells_ref=args.ham_cells_ref,
            batch_size=args.batch_size,
        )
        print(
            f"Evaluated run: primary={summary['primary']} "
            f"models={len(summary['models'])} "
            f"ham_max_abs_diff={summary['ham_check']['max_abs_diff']:.3e} "
            f"ham_rmse_max_abs_diff={summary['ham_check']['rmse_max_abs_diff']:.3e}"
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
