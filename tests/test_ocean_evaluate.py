"""Synthetic unit tests for ocean.evaluate freeze and locked evaluation."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
from unittest import mock

from ocean import evaluate

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

if np is not None:
    from ocean import select as ocean_select
else:
    ocean_select = None  # type: ignore[assignment]

_PROD_CONFIG: Dict[str, Any] = {
    "months": 3,
    "pre_epochs": 12,
    "pre_checkpoints": [4, 8, 12],
    "ft_steps": [0, 24, 72, 144, 240],
    "batch_size": 32,
    "pre_lr": 0.0004,
    "ft_lr": 0.0001,
    "weight_decay": 0.001,
    "grad_clip": 1.0,
    "cmip5_train_range": [2, 141],
    "soda_dev_train_range": [2, 72],
    "soda_dev_val_range": [77, 100],
    "soda_refit_range": [2, 100],
}
_CORE_FILES: Tuple[str, ...] = (
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/models.py",
    "ocean/train.py",
)
_MODEL_PARAMS: Dict[str, Tuple[int, int]] = {
    "A": (120000, 120000),
    "B": (125000, 125000),
    "C": (118000, 118000),
    "Hu": (210000, 210000),
    "S": (124500, 124500),
}
_SEASON_LABELS: Tuple[str, ...] = (
    "JFM",
    "FMA",
    "MAM",
    "AMJ",
    "MJJ",
    "JJA",
    "JAS",
    "ASO",
    "SON",
    "OND",
    "NDJ",
    "DJF",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _compute_code_digest(code_sha256: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for rel_posix in sorted(code_sha256):
        hasher.update(f"{rel_posix}:{code_sha256[rel_posix]}\n".encode("utf-8"))
    return hasher.hexdigest()


def _make_archive_digest(name: str, rows: int, members: int, salt: str = "std") -> Dict[str, Any]:
    specs = {
        "fields": ([members, 12 * rows + 24, 2, 24, 72], "float32"),
        "labels": ([members, rows, 12], "float32"),
        "wet": ([members, 2, 24, 72], "bool"),
        "lat": ([24], "float32"),
        "lon": ([72], "float32"),
    }
    arrays: Dict[str, Dict[str, Any]] = {}
    hasher = hashlib.sha256()
    hasher.update(f"archive={name}\n".encode("utf-8"))
    for attr in ("fields", "labels", "wet", "lat", "lon"):
        shape, dtype = specs[attr]
        digest = _sha256_bytes(f"{salt}:{name}:{attr}:{shape}:{dtype}".encode("utf-8"))
        arrays[attr] = {"shape": shape, "dtype": dtype, "sha256": digest}
        hasher.update(f"{attr}:{shape}:{dtype}:{digest}\n".encode("utf-8"))
    return {"name": name, "arrays": arrays, "sha256": hasher.hexdigest()}


def _make_data_digest(
    archives: Mapping[str, Mapping[str, Any]],
    issue_counts: Mapping[str, int],
) -> Dict[str, Any]:
    combined = hashlib.sha256()
    for name in sorted(archives):
        combined.update(f"archive:{name}:{archives[name]['sha256']}\n".encode("utf-8"))
    for key in sorted(issue_counts):
        combined.update(f"issues:{key}:{int(issue_counts[key])}\n".encode("utf-8"))
    return {
        "archives": {k: dict(v) for k, v in archives.items()},
        "issue_counts": {k: int(v) for k, v in issue_counts.items()},
        "sha256": combined.hexdigest(),
    }


def _make_package_dir(base: Path) -> Path:
    pkg_dir = base / "fake_ocean"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "__init__.py": '"""Synthetic ocean package."""\n',
        "data.py": "VERSION = 'data-1'\n",
        "models.py": "VERSION = 'models-1'\n",
        "train.py": "VERSION = 'train-1'\n",
        "select.py": "VERSION = 'select-1'\n",
        "evaluate.py": "VERSION = 'evaluate-1'\n",
    }
    for name, content in files.items():
        (pkg_dir / name).write_text(content, encoding="utf-8")
    return pkg_dir


def _make_orthonormal_basis(seed: int = 202601) -> Tuple[Any, Any]:
    assert np is not None
    rng = np.random.default_rng(seed)
    raw_t = rng.standard_normal((23, 12, 22))
    t = raw_t - np.mean(raw_t, axis=0, keepdims=True)
    t_unit = t / np.sqrt(np.mean(t * t, axis=0, keepdims=True))

    raw_o = rng.standard_normal((23, 12, 22))
    o = raw_o - np.mean(raw_o, axis=0, keepdims=True)
    o = o - np.mean(o * t_unit, axis=0, keepdims=True) * t_unit
    o_unit = o / np.sqrt(np.mean(o * o, axis=0, keepdims=True))
    return t_unit, o_unit


def _make_cube(
    t_unit: Any,
    o_unit: Any,
    short_r: float,
    long_r: float,
    scale: float = 1.0,
) -> Any:
    assert np is not None
    out = np.empty((23, 12, 22), dtype=np.float64)
    ss = math.sqrt(max(0.0, 1.0 - short_r * short_r))
    ls = math.sqrt(max(0.0, 1.0 - long_r * long_r))
    out[:, :, :11] = scale * (short_r * t_unit[:, :, :11] + ss * o_unit[:, :, :11])
    out[:, :, 11:] = scale * (long_r * t_unit[:, :, 11:] + ls * o_unit[:, :, 11:])
    return out.astype(np.float32)


def _compute_dev_rmse(pred: Any, truth: Any) -> Dict[str, Dict[str, float]]:
    assert np is not None
    t64 = np.asarray(truth, dtype=np.float64)
    p64 = np.asarray(pred, dtype=np.float64)
    out: Dict[str, Dict[str, float]] = {}
    for e_idx, epoch in enumerate(evaluate.EPOCHS):
        ep_map: Dict[str, float] = {}
        for s_idx, step in enumerate(evaluate.STEPS):
            diff = p64[e_idx, s_idx] - t64
            ep_map[str(step)] = float(np.mean(np.sqrt(np.mean(diff * diff, axis=0))))
        out[str(epoch)] = ep_map
    return out


def _build_synthetic_run(
    base: Path,
    *,
    static_required: bool = False,
    primary: str = "B",
    write_torch_weights: bool = False,
    months_override: Optional[int] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Build a complete valid synthetic RUN directory with real dev/ artifacts and refit/."""
    assert np is not None and ocean_select is not None
    pkg_dir = _make_package_dir(base)
    code_digests = {
        f"ocean/{p.name}": _sha256_file(p)
        for p in sorted(pkg_dir.glob("*.py"), key=lambda item: item.name)
    }
    core_code_sha256 = {rel: code_digests[rel] for rel in _CORE_FILES}
    core_code_digest = _compute_code_digest(core_code_sha256)

    cmip5_arch = _make_archive_digest("CMIP5", rows=141, members=21, salt="run")
    soda_arch = _make_archive_digest("SODA", rows=100, members=1, salt="run")
    dev_data_digest = _make_data_digest(
        {"CMIP5": cmip5_arch, "SODA": soda_arch},
        {"cmip5_train": 35000, "soda_dev_train": 840, "soda_dev_val": 276},
    )
    refit_data_digest = _make_data_digest(
        {"SODA": soda_arch},
        {"soda_refit": 1176},
    )

    run_dir = base / "run_01"
    run_dir.mkdir(parents=True, exist_ok=True)

    active_models = (
        evaluate.BASE_MODELS + (evaluate.STATIC_MODEL,)
        if static_required
        else evaluate.BASE_MODELS
    )

    # Exact chosen (epoch, step) slots matching existing test expectations
    slot_spec = {
        "A": (0, 0),   # epoch=4, step=0
        "B": (1, 2),   # epoch=8, step=72
        "C": (2, 3),   # epoch=12, step=144
        "Hu": (1, 1),  # epoch=8, step=24
        "S": (2, 4),   # epoch=12, step=240
    }

    t_unit, o_unit = _make_orthonormal_basis(202601)
    truth = t_unit.astype(np.float32)
    worst = _make_cube(t_unit, o_unit, 0.20, 0.20, scale=1.5)
    if static_required:
        model_cubes = {
            "A": _make_cube(t_unit, o_unit, 0.75, 0.60),
            "B": _make_cube(t_unit, o_unit, 0.88, 0.88),
            "C": _make_cube(t_unit, o_unit, 0.70, 0.65),
            "Hu": _make_cube(t_unit, o_unit, 0.90, 0.90),
            "S": _make_cube(t_unit, o_unit, 0.82, 0.82),
        }
    else:
        model_cubes = {
            "A": _make_cube(t_unit, o_unit, 0.75, 0.65),
            "B": _make_cube(t_unit, o_unit, 0.90, 0.85),
            "C": _make_cube(t_unit, o_unit, 0.70, 0.88),
            "Hu": _make_cube(t_unit, o_unit, 0.92, 0.92),
        }

    cfg = dict(_PROD_CONFIG)
    if months_override is not None:
        cfg["months"] = months_override

    dev_done_digests: Dict[Tuple[str, int], str] = {}
    dev_npz_digests: Dict[Tuple[str, int], str] = {}
    pre_digests: Dict[Tuple[str, int], str] = {}

    for model_name in active_models:
        best_e, best_s = slot_spec[model_name]
        chosen_epoch = evaluate.EPOCHS[best_e]
        pred_cube = model_cubes[model_name]
        p_total, p_train = _MODEL_PARAMS[model_name]
        for seed in evaluate.SEEDS:
            dev_dir = run_dir / "dev" / model_name / str(seed)
            dev_dir.mkdir(parents=True, exist_ok=True)
            seed_pre_map: Dict[str, str] = {}
            for ep in evaluate.EPOCHS:
                pre_path = dev_dir / f"pre{ep:02d}.pt"
                pre_bytes = f"pre:{model_name}:{seed}:{ep}".encode("utf-8")
                pre_path.write_bytes(pre_bytes)
                seed_pre_map[str(ep)] = _sha256_bytes(pre_bytes)
            pre_digests[(model_name, seed)] = seed_pre_map[str(chosen_epoch)]

            pred = np.broadcast_to(worst, (3, 5, 23, 12, 22)).copy()
            pred[best_e, best_s] = pred_cube
            npz_path = dev_dir / "dev.npz"
            np.savez(npz_path, pred=pred, truth=truth)
            npz_sha = _sha256_file(npz_path)
            dev_npz_digests[(model_name, seed)] = npz_sha

            dev_done = {
                "stage": "develop",
                "model": model_name,
                "seed": seed,
                "sha256": npz_sha,
                "pre_sha256": seed_pre_map,
                "config": dict(cfg),
                "threads": 4,
                "resumed": False,
                "code_sha256": dict(core_code_sha256),
                "code_digest": core_code_digest,
                "data_digest": dev_data_digest,
                "params_total": p_total,
                "params_trainable": p_train,
                "elapsed_sec": 10.0,
                "cmip5_sec": 7.0,
                "soda_sec": 3.0,
                "pred_shape": [3, 5, 23, 12, 22],
                "truth_shape": [23, 12, 22],
                "dev_rmse": _compute_dev_rmse(pred, truth),
            }
            dev_done_path = dev_dir / "done.json"
            _write_json(dev_done_path, dev_done)
            dev_done_digests[(model_name, seed)] = _sha256_file(dev_done_path)

    # Produce genuine selection.json and dev_summary.csv via ocean.select when config is valid
    if months_override is None:
        exit_code, selection_payload = ocean_select.select_run(run_dir, package_dir=pkg_dir)
        assert exit_code == 0
        assert selection_payload["primary"] == primary
        assert selection_payload["static_required"] == static_required
        chosen = selection_payload["chosen"]
    else:
        chosen = {
            m: {"epoch": evaluate.EPOCHS[slot_spec[m][0]], "step": evaluate.STEPS[slot_spec[m][1]], "rmse": 0.5}
            for m in active_models
        }
        selection_payload = {
            "primary": primary,
            "static_required": static_required,
            "models": list(active_models),
            "seeds": list(evaluate.SEEDS),
            "epochs": list(evaluate.EPOCHS),
            "steps": list(evaluate.STEPS),
            "chosen": chosen,
            "digests": {
                "dev_summary_csv": "0" * 64,
                "code": code_digests,
                "code_digest": core_code_digest,
                "data": dev_data_digest,
                "dev": {},
            },
        }
        _write_json(run_dir / "selection.json", selection_payload)
        (run_dir / "dev_summary.csv").write_text("model,epoch,step\n", encoding="utf-8")

    selection_sha = _sha256_file(run_dir / "selection.json")

    for model_name in active_models:
        epoch = int(chosen[model_name]["epoch"])
        step = int(chosen[model_name]["step"])
        p_total, p_train = _MODEL_PARAMS[model_name]
        for seed in evaluate.SEEDS:
            refit_dir = run_dir / "refit" / model_name / str(seed)
            refit_dir.mkdir(parents=True, exist_ok=True)
            model_path = refit_dir / "model.pt"
            if write_torch_weights:
                assert torch is not None
                model_idx = list(active_models).index(model_name)
                seed_idx = evaluate.SEEDS.index(seed)
                scale_vals = [
                    0.5 + 0.05 * model_idx + 0.02 * seed_idx + 0.003 * lead_i
                    for lead_i in range(evaluate.LEADS)
                ]
                bias_vals = [
                    -0.1 + 0.03 * model_idx + 0.01 * seed_idx - 0.002 * lead_i
                    for lead_i in range(evaluate.LEADS)
                ]
                state_dict = {
                    "scale": torch.tensor(scale_vals, dtype=torch.float32),
                    "bias": torch.tensor(bias_vals, dtype=torch.float32),
                }
                torch.save(state_dict, model_path)
            else:
                model_path.write_bytes(
                    f"weights:{model_name}:{seed}:{epoch}:{step}".encode("utf-8")
                )

            model_sha = _sha256_file(model_path)
            done_payload = {
                "stage": "refit",
                "model": model_name,
                "seed": seed,
                "epoch": epoch,
                "step": step,
                "sha256": model_sha,
                "pre_sha256": pre_digests[(model_name, seed)],
                "selection_sha256": selection_sha,
                "dev_done_sha256": dev_done_digests[(model_name, seed)],
                "dev_npz_sha256": dev_npz_digests[(model_name, seed)],
                "config": dict(cfg),
                "threads": 4,
                "code_sha256": dict(core_code_sha256),
                "code_digest": core_code_digest,
                "data_digest": refit_data_digest,
                "params_total": p_total,
                "params_trainable": p_train,
                "elapsed_sec": 4.2,
            }
            _write_json(refit_dir / "done.json", done_payload)

    return run_dir, pkg_dir, selection_payload


def _resign_refit_selection_sha(run_dir: Path, new_selection_sha: str) -> None:
    """Helper simulating an attacker re-signing selection_sha256 across refit done.json files."""
    refit_root = run_dir / "refit"
    for done_path in refit_root.rglob("done.json"):
        doc = json.loads(done_path.read_text(encoding="utf-8"))
        doc["selection_sha256"] = new_selection_sha
        _write_json(done_path, doc)


def _resign_freeze_done_shas(run_dir: Path, freeze_doc: Dict[str, Any]) -> None:
    for model_name, seed_map in freeze_doc["refit"].items():
        for seed_str, entry in seed_map.items():
            done_path = run_dir / "refit" / model_name / seed_str / "done.json"
            entry["done_sha256"] = _sha256_file(done_path)
            entry["selection_sha256"] = freeze_doc["selection"]["sha256"]


class TestEvaluateStdlibCLIAndImports(unittest.TestCase):
    """Pure-stdlib tests that always run even when numpy and torch are absent."""

    def test_top_level_evaluate_is_pure_stdlib(self) -> None:
        source_path = Path(evaluate.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        top_level_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module)
        for forbidden in ("numpy", "torch", "ocean.data", "ocean.models", "ocean.select"):
            self.assertNotIn(forbidden, top_level_imports)

    def test_freeze_fails_closed_when_select_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pkg_dir = _make_package_dir(base)
            run_dir = base / "run_missing_np"
            run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(run_dir / "selection.json", {"primary": "A"})
            blocked = {
                "numpy": None,
                "torch": None,
                "ocean.select": None,
                "ocean.data": None,
                "ocean.models": None,
            }
            with mock.patch.dict(sys.modules, blocked):
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.freeze_run(run_dir, package_dir=pkg_dir)

    def test_cli_misuse_rejected(self) -> None:
        bad_argvs = [
            ["freeze", "--root", "r", "--data", "data"],
            ["freeze", "--root", "r", "--ham", "ham"],
            ["freeze", "--root", "r", "--ham-cells-ref", "cells.csv"],
            ["unknown", "--root", "r"],
            ["predict", "--root", "r", "--data", "d", "--ham", "h", "--threads", "0"],
            ["predict", "--root", "r", "--data", "d", "--ham", "h", "--batch-size", "0"],
        ]
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with redirect_stderr(buf):
                    with self.assertRaises(SystemExit) as ctx:
                        evaluate.main(argv)
                self.assertEqual(ctx.exception.code, 2)


@unittest.skipIf(np is None, "numpy not installed")
class TestFreezeAndVerify(unittest.TestCase):
    """Tests for freeze_run, verify_freeze, independent anti-tampering, and no-torch guarantee."""

    def test_freeze_and_verify_four_models_happy_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False, primary="B")

            manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            freeze_path = run_dir / "freeze.json"
            self.assertTrue(freeze_path.is_file())
            self.assertEqual(manifest["version"], 1)
            self.assertEqual(manifest["primary"], "B")
            self.assertFalse(manifest["static_required"])
            self.assertEqual(manifest["models"], ["A", "B", "C", "Hu"])
            self.assertEqual(manifest["seeds"], [42, 43, 44, 45, 46])
            self.assertIsNotNone(manifest["dev_summary"])
            self.assertEqual(set(manifest["refit"].keys()), {"A", "B", "C", "Hu"})
            for model_name in manifest["models"]:
                self.assertEqual(
                    set(manifest["refit"][model_name].keys()),
                    {"42", "43", "44", "45", "46"},
                )
                for seed_entry in manifest["refit"][model_name].values():
                    for key in (
                        "selection_sha256",
                        "dev_done_sha256",
                        "dev_npz_sha256",
                        "pre_sha256",
                    ):
                        self.assertEqual(len(seed_entry[key]), 64)
            self.assertIn("ocean/evaluate.py", manifest["code"])
            self.assertIn("ocean/train.py", manifest["code"])

            raw_freeze_text = freeze_path.read_text(encoding="utf-8")
            self.assertNotIn(str(base), raw_freeze_text)
            self.assertNotIn(base.as_posix(), raw_freeze_text)

            verified = evaluate.verify_freeze(run_dir, package_dir=pkg_dir)
            self.assertEqual(verified, manifest)

    def test_freeze_and_verify_five_models_with_static_control(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=True, primary="B")
            _write_json(run_dir / "need_static.json", {"static_required": True})

            manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            self.assertTrue(manifest["static_required"])
            self.assertEqual(manifest["models"], ["A", "B", "C", "Hu", "S"])
            self.assertIn("S", manifest["refit"])
            self.assertEqual(evaluate.verify_freeze(run_dir, package_dir=pkg_dir), manifest)

    def test_freeze_refuses_to_overwrite_existing_manifest_or_completed_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False)
            evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            original_bytes = (run_dir / "freeze.json").read_bytes()

            with self.assertRaises(evaluate.FreezeError):
                evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            self.assertEqual((run_dir / "freeze.json").read_bytes(), original_bytes)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False)
            eval_dir = run_dir / "eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / "predictions.npz").write_bytes(b"existing-eval")
            with self.assertRaises(evaluate.FreezeError):
                evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            self.assertFalse((run_dir / "freeze.json").exists())

    def test_freeze_and_verify_never_import_torch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False)
            blocked = {
                "torch": None,
                "ocean.data": None,
                "ocean.models": None,
            }
            with mock.patch.dict(sys.modules, blocked):
                manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
                verified = evaluate.verify_freeze(run_dir, package_dir=pkg_dir)
                self.assertEqual(verified, manifest)

    def test_pre_freeze_rejects_missing_and_corrupted_refit_artifacts(self) -> None:
        cases = [
            "missing_seed_dir",
            "missing_model_pt",
            "empty_model_pt",
            "missing_done_json",
            "wrong_stage",
            "wrong_epoch",
            "wrong_step",
            "bool_step_trap",
            "wrong_model",
            "wrong_seed",
            "bool_seed_trap",
            "corrupted_model_pt",
            "selection_code_mismatch",
            "done_code_sha256_mismatch",
            "done_code_digest_mismatch",
            "empty_code_mapping",
            "done_pre_sha_mismatch",
            "missing_pre_sha",
            "done_selection_sha_mismatch",
            "missing_selection_sha",
            "done_dev_done_sha_mismatch",
            "missing_dev_done_sha",
            "done_dev_npz_sha_mismatch",
            "missing_dev_npz_sha",
            "wrong_refit_months_6",
            "wrong_refit_soda_digest",
            "dev_path_traversal_dotdot",
            "dev_path_traversal_backslash",
            "extra_model_dir_S",
            "extra_seed_dir",
            "contradictory_need_static",
            "non_finite_selection_json",
        ]
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False)
                    target_dir = run_dir / "refit" / "A" / "42"
                    done_path = target_dir / "done.json"
                    model_path = target_dir / "model.pt"

                    if case == "missing_seed_dir":
                        for child in (run_dir / "refit" / "A" / "46").iterdir():
                            child.unlink()
                        (run_dir / "refit" / "A" / "46").rmdir()
                    elif case == "missing_model_pt":
                        model_path.unlink()
                    elif case == "empty_model_pt":
                        model_path.write_bytes(b"")
                    elif case == "missing_done_json":
                        done_path.unlink()
                    elif case == "wrong_stage":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["stage"] = "develop"
                        _write_json(done_path, done)
                    elif case == "wrong_epoch":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["epoch"] = 8
                        _write_json(done_path, done)
                    elif case == "wrong_step":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["step"] = 24
                        _write_json(done_path, done)
                    elif case == "bool_step_trap":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["step"] = False
                        _write_json(done_path, done)
                    elif case == "wrong_model":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["model"] = "B"
                        _write_json(done_path, done)
                    elif case == "wrong_seed":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["seed"] = 43
                        _write_json(done_path, done)
                    elif case == "bool_seed_trap":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["seed"] = True
                        _write_json(done_path, done)
                    elif case == "corrupted_model_pt":
                        model_path.write_bytes(b"corrupted-bytes")
                    elif case == "selection_code_mismatch":
                        (pkg_dir / "train.py").write_text("VERSION = 'mutated'\n", encoding="utf-8")
                    elif case == "done_code_sha256_mismatch":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["code_sha256"]["ocean/models.py"] = "f" * 64
                        _write_json(done_path, done)
                    elif case == "done_code_digest_mismatch":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["code_digest"] = "1" * 64
                        _write_json(done_path, done)
                    elif case == "empty_code_mapping":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["code"] = {}
                        _write_json(done_path, done)
                    elif case == "done_pre_sha_mismatch":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["pre_sha256"] = "0" * 64
                        _write_json(done_path, done)
                    elif case == "missing_pre_sha":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        del done["pre_sha256"]
                        _write_json(done_path, done)
                    elif case == "done_selection_sha_mismatch":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["selection_sha256"] = "a" * 64
                        _write_json(done_path, done)
                    elif case == "missing_selection_sha":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        del done["selection_sha256"]
                        _write_json(done_path, done)
                    elif case == "done_dev_done_sha_mismatch":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["dev_done_sha256"] = "b" * 64
                        _write_json(done_path, done)
                    elif case == "missing_dev_done_sha":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        del done["dev_done_sha256"]
                        _write_json(done_path, done)
                    elif case == "done_dev_npz_sha_mismatch":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["dev_npz_sha256"] = "c" * 64
                        _write_json(done_path, done)
                    elif case == "missing_dev_npz_sha":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        del done["dev_npz_sha256"]
                        _write_json(done_path, done)
                    elif case == "wrong_refit_months_6":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["config"]["months"] = 6
                        _write_json(done_path, done)
                    elif case == "wrong_refit_soda_digest":
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        alt_soda = _make_archive_digest("SODA", rows=100, members=1, salt="other")
                        done["data_digest"] = _make_data_digest(
                            {"SODA": alt_soda}, {"soda_refit": 1176}
                        )
                        _write_json(done_path, done)
                    elif case == "dev_path_traversal_dotdot":
                        sel_path = run_dir / "selection.json"
                        sel = json.loads(sel_path.read_text(encoding="utf-8"))
                        sel["digests"]["dev"]["../escape.pt"] = "0" * 64
                        _write_json(sel_path, sel)
                    elif case == "dev_path_traversal_backslash":
                        sel_path = run_dir / "selection.json"
                        sel = json.loads(sel_path.read_text(encoding="utf-8"))
                        sel["digests"]["dev"]["dev\\A\\42\\pre04.pt"] = "0" * 64
                        _write_json(sel_path, sel)
                    elif case == "extra_model_dir_S":
                        (run_dir / "refit" / "S").mkdir(parents=True, exist_ok=True)
                    elif case == "extra_seed_dir":
                        (run_dir / "refit" / "A" / "47").mkdir(parents=True, exist_ok=True)
                    elif case == "contradictory_need_static":
                        _write_json(run_dir / "need_static.json", {"static_required": True})
                    elif case == "non_finite_selection_json":
                        sel_path = run_dir / "selection.json"
                        sel = json.loads(sel_path.read_text(encoding="utf-8"))
                        rmse_str = repr(float(sel["chosen"]["A"]["rmse"]))
                        sel_path.write_text(
                            sel_path.read_text(encoding="utf-8").replace(rmse_str, "NaN", 1),
                            encoding="utf-8",
                        )

                    with self.assertRaises(evaluate.FreezeError):
                        evaluate.freeze_run(run_dir, package_dir=pkg_dir)
                    self.assertFalse((run_dir / "freeze.json").exists())

    def test_anti_tampering_blocks_resigned_primary_swap_fake_s_and_csv_edit(self) -> None:
        # 1) Hand-edited primary swap ("B" -> "C") even when selection.json, freeze.json,
        #    and all refit done.json selection_sha256 fields are consistently re-signed!
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False, primary="B")
            sel_path = run_dir / "selection.json"
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["primary"] = "C"
            _write_json(sel_path, sel)
            new_sel_sha = _sha256_file(sel_path)
            _resign_refit_selection_sha(run_dir, new_sel_sha)
            with self.assertRaises(evaluate.FreezeError):
                evaluate.freeze_run(run_dir, package_dir=pkg_dir)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False, primary="B")
            manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            sel_path = run_dir / "selection.json"
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["primary"] = "C"
            _write_json(sel_path, sel)
            new_sel_sha = _sha256_file(sel_path)
            _resign_refit_selection_sha(run_dir, new_sel_sha)
            manifest["primary"] = "C"
            manifest["selection"]["sha256"] = new_sel_sha
            _resign_freeze_done_shas(run_dir, manifest)
            _write_json(run_dir / "freeze.json", manifest)
            with mock.patch.dict(sys.modules, {"torch": None}):
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.verify_freeze(run_dir, package_dir=pkg_dir)

        # 2) Fake/hidden static_required (True -> False) even re-signed in both files!
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=True, primary="B")
            manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            sel_path = run_dir / "selection.json"
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["static_required"] = False
            sel["models"] = ["A", "B", "C", "Hu"]
            del sel["chosen"]["S"]
            _write_json(sel_path, sel)
            new_sel_sha = _sha256_file(sel_path)
            _resign_refit_selection_sha(run_dir, new_sel_sha)
            manifest["static_required"] = False
            manifest["models"] = ["A", "B", "C", "Hu"]
            del manifest["chosen"]["S"]
            del manifest["refit"]["S"]
            manifest["selection"]["sha256"] = new_sel_sha
            _resign_freeze_done_shas(run_dir, manifest)
            _write_json(run_dir / "freeze.json", manifest)
            with mock.patch.dict(sys.modules, {"torch": None}):
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.verify_freeze(run_dir, package_dir=pkg_dir)

        # 3) Tampered dev_summary.csv even when re-signed in BOTH selection.json and freeze.json!
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False, primary="B")
            manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            csv_path = run_dir / "dev_summary.csv"
            csv_path.write_text(
                csv_path.read_text(encoding="utf-8").replace("false", "true", 1),
                encoding="utf-8",
            )
            new_csv_sha = _sha256_file(csv_path)
            sel_path = run_dir / "selection.json"
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["digests"]["dev_summary_csv"] = new_csv_sha
            _write_json(sel_path, sel)
            new_sel_sha = _sha256_file(sel_path)
            _resign_refit_selection_sha(run_dir, new_sel_sha)
            manifest["dev_summary"]["sha256"] = new_csv_sha
            manifest["selection"]["sha256"] = new_sel_sha
            _resign_freeze_done_shas(run_dir, manifest)
            _write_json(run_dir / "freeze.json", manifest)
            with mock.patch.dict(sys.modules, {"torch": None}):
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.verify_freeze(run_dir, package_dir=pkg_dir)

        # 4) Wrong 12-month window in dev/refit rejected by freeze_run even if consistent
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(
                base, static_required=False, primary="B", months_override=12
            )
            with mock.patch.dict(sys.modules, {"torch": None}):
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.freeze_run(run_dir, package_dir=pkg_dir)

    def test_post_freeze_tamper_detection(self) -> None:
        cases = [
            "missing_freeze",
            "modified_model_pt",
            "modified_done_json",
            "modified_selection_json",
            "modified_dev_summary",
            "modified_source_py",
            "added_source_py",
            "deleted_source_py",
            "added_stray_model_dir",
        ]
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False)
                    evaluate.freeze_run(run_dir, package_dir=pkg_dir)

                    if case == "missing_freeze":
                        (run_dir / "freeze.json").unlink()
                    elif case == "modified_model_pt":
                        (run_dir / "refit" / "B" / "44" / "model.pt").write_bytes(b"tampered")
                    elif case == "modified_done_json":
                        done_path = run_dir / "refit" / "B" / "44" / "done.json"
                        done = json.loads(done_path.read_text(encoding="utf-8"))
                        done["extra_note"] = "edited"
                        _write_json(done_path, done)
                    elif case == "modified_selection_json":
                        sel_path = run_dir / "selection.json"
                        sel = json.loads(sel_path.read_text(encoding="utf-8"))
                        sel["note"] = "edited"
                        _write_json(sel_path, sel)
                    elif case == "modified_dev_summary":
                        (run_dir / "dev_summary.csv").write_text("tampered\n", encoding="utf-8")
                    elif case == "modified_source_py":
                        (pkg_dir / "models.py").write_text("VERSION = 'edited'\n", encoding="utf-8")
                    elif case == "added_source_py":
                        (pkg_dir / "injected.py").write_text("X = 1\n", encoding="utf-8")
                    elif case == "deleted_source_py":
                        (pkg_dir / "select.py").unlink()
                    elif case == "added_stray_model_dir":
                        (run_dir / "refit" / "S").mkdir(parents=True, exist_ok=True)

                    with self.assertRaises(evaluate.FreezeError):
                        evaluate.verify_freeze(run_dir, package_dir=pkg_dir)

    def test_verify_freeze_rejects_extra_keys_in_all_manifest_sections(self) -> None:
        sections = ("top_level", "chosen_entry", "selection", "dev_summary", "refit_entry")
        for section in sections:
            with self.subTest(section=section), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                run_dir, pkg_dir, _ = _build_synthetic_run(base, static_required=False)
                manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
                if section == "top_level":
                    manifest["extra"] = "injected"
                elif section == "chosen_entry":
                    manifest["chosen"]["A"]["extra"] = 1
                elif section == "selection":
                    manifest["selection"]["extra"] = "injected"
                elif section == "dev_summary":
                    manifest["dev_summary"]["extra"] = "injected"
                elif section == "refit_entry":
                    manifest["refit"]["A"]["42"]["extra"] = "injected"
                _write_json(run_dir / "freeze.json", manifest)
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.verify_freeze(run_dir, package_dir=pkg_dir)


def _write_synthetic_ham_and_ref(
    base: Path,
    truth: Any,
    *,
    write_cells_csv: bool = True,
) -> Tuple[Path, Path, Any]:
    """Create synthetic Ham 36-year .gdat files, Ham_scores.json, and matching cells.csv."""
    assert np is not None
    rng = np.random.default_rng(12345)
    ham_cube = (0.75 * truth + 0.25 * rng.standard_normal(truth.shape)).astype(np.float32)

    ham_dir = base / "ham_archive"
    for lead in range(2, 2 + evaluate.LEADS):
        lead_idx = lead - 2
        for season in range(1, 1 + evaluate.SEASONS):
            season_idx = season - 1
            out_dir = ham_dir / "CNN" / "output" / f"nino34_{lead}month_{season}"
            out_dir.mkdir(parents=True, exist_ok=True)
            full_36 = np.empty(evaluate.HAM_TOTAL_YEARS, dtype="<f4")
            full_36[0] = np.float32(9999.0)
            full_36[1] = np.float32(-9999.0)
            full_36[2:] = ham_cube[:, season_idx, lead_idx].astype("<f4")
            (out_dir / "combination.gdat").write_bytes(full_36.tobytes())

    per_season = [[-0.123456789] * evaluate.SEASONS]  # Row 0 (L=1) intentionally dummy
    cell_rows = [
        # Decoy L=1 bimonthly row and non-ham method row matching real cells.csv schema
        ["1", "1", "JF", "2", "ham", "34", "0.95", "0.33", "0.27", "0.07", "0.91"],
        ["2", "1", "JFM", "3", "zero", "34", "", "0.98", "0.77", "0.04", "0.0"],
    ]
    for lead_idx in range(evaluate.LEADS):
        lead = lead_idx + 2
        row = []
        for season_idx in range(evaluate.SEASONS):
            season = season_idx + 1
            x = ham_cube[:, season_idx, lead_idx].astype(np.float64)
            y = truth[:, season_idx, lead_idx].astype(np.float64)
            dx = x - np.mean(x)
            dy = y - np.mean(y)
            r = float(np.dot(dx, dy) / np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
            err = x - y
            rmse = math.sqrt(float(np.mean(err * err)))
            mae = float(np.mean(np.abs(err)))
            bias = float(np.mean(err))
            sd_ratio = float(np.std(x) / np.std(y))
            row.append(r)
            cell_rows.append(
                [
                    str(lead),
                    str(season),
                    _SEASON_LABELS[season_idx],
                    "3",
                    "ham",
                    str(evaluate.EVAL_YEARS),
                    repr(r),
                    repr(rmse),
                    repr(mae),
                    repr(bias),
                    repr(sd_ratio),
                ]
            )
        per_season.append(row)

    ref_path = base / "Ham_scores.json"
    _write_json(ref_path, {"per_season": per_season})

    if write_cells_csv:
        cells_path = base / "cells.csv"
        with cells_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(
                [
                    "lead",
                    "month",
                    "season",
                    "target_months",
                    "method",
                    "n",
                    "r",
                    "rmse",
                    "mae",
                    "bias",
                    "sd_ratio",
                ]
            )
            writer.writerows(cell_rows)

    return ham_dir, ref_path, ham_cube


@unittest.skipIf(np is None, "numpy not installed")
class TestHamReaderAndVerification(unittest.TestCase):
    """Tests for Ham .gdat loading, Pearson r check, and 264-cell RMSE check."""

    def test_ham_load_and_verify_happy_path_and_failures(self) -> None:
        assert np is not None
        rng = np.random.default_rng(7)
        truth = rng.standard_normal((evaluate.EVAL_YEARS, evaluate.SEASONS, evaluate.LEADS)).astype(
            np.float32
        )

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ham_dir, ref_path, expected_ham = _write_synthetic_ham_and_ref(base, truth)

            loaded = evaluate.load_ham_forecasts(ham_dir)
            self.assertEqual(loaded.shape, (34, 12, 22))
            self.assertEqual(loaded.dtype, np.float32)
            np.testing.assert_array_equal(loaded, expected_ham)

            check = evaluate.verify_ham_scores(loaded, truth, ref_path, tol=2e-6)
            self.assertTrue(check["passed"])
            self.assertEqual(check["cells_checked"], 264)
            self.assertLessEqual(check["max_abs_diff"], 2e-6)
            self.assertEqual(check["rmse_tolerance"], 2e-6)
            self.assertEqual(check["rmse_cells_checked"], 264)
            self.assertLessEqual(check["rmse_max_abs_diff"], 2e-6)

            # Constant additive offset +0.01 preserves Pearson r identically yet MUST fail RMSE!
            shifted_ham = (loaded.astype(np.float64) + 0.01).astype(np.float32)
            with self.assertRaises(ValueError) as rmse_ctx:
                evaluate.verify_ham_scores(shifted_ham, truth, ref_path, tol=2e-6)
            self.assertIn("RMSE", str(rmse_ctx.exception))

            # Perturb row for L=7 (index 1 + 5 = 6), M=4 (index 3) by 5e-6 > 2e-6
            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
            ref_data["per_season"][6][3] += 5e-6
            bad_ref = base / "Ham_scores_bad.json"
            _write_json(bad_ref, ref_data)
            with self.assertRaises(ValueError) as ctx:
                evaluate.verify_ham_scores(loaded, truth, bad_ref, tol=2e-6)
            self.assertIn("L=7", str(ctx.exception))
            self.assertIn("M=4", str(ctx.exception))

            # Custom synthetic Ham_scores.json without cells.csv must fail instead of reading repo cells.csv
            iso_dir = base / "isolated_custom"
            iso_dir.mkdir()
            iso_ref = iso_dir / "Ham_scores.json"
            iso_ref.write_bytes(ref_path.read_bytes())
            with self.assertRaises(ValueError) as iso_ctx:
                evaluate.verify_ham_scores(loaded, truth, iso_ref, tol=2e-6)
            self.assertIn("cells.csv", str(iso_ctx.exception))

            # Explicit cells_ref_path pointing to synthetic cells.csv works across directories
            explicit_check = evaluate.verify_ham_scores(
                loaded, truth, iso_ref, tol=2e-6, cells_ref_path=base / "cells.csv"
            )
            self.assertTrue(explicit_check["passed"])
            self.assertEqual(explicit_check["rmse_cells_checked"], 264)

            # Duplicate cell entry in cells.csv fails
            dup_csv = base / "cells_dup.csv"
            orig_csv = (base / "cells.csv").read_text(encoding="utf-8")
            dup_csv.write_text(orig_csv + orig_csv.splitlines()[-1] + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate.verify_ham_scores(
                    loaded, truth, iso_ref, tol=2e-6, cells_ref_path=dup_csv
                )

            # Missing cell (263 cells) in cells.csv fails
            short_csv = base / "cells_short.csv"
            short_csv.write_text("\n".join(orig_csv.splitlines()[:-1]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate.verify_ham_scores(
                    loaded, truth, iso_ref, tol=2e-6, cells_ref_path=short_csv
                )

            # Non-finite value inside sliced [2:] must fail
            bad_nan_path = ham_dir / "CNN" / "output" / "nino34_5month_2" / "combination.gdat"
            orig_bytes = bad_nan_path.read_bytes()
            arr = np.frombuffer(orig_bytes, dtype="<f4").copy()
            arr[2] = np.float32("nan")
            bad_nan_path.write_bytes(arr.tobytes())
            with self.assertRaises(ValueError):
                evaluate.load_ham_forecasts(ham_dir)
            bad_nan_path.write_bytes(orig_bytes)

            # Wrong byte size must fail
            bad_size_path = ham_dir / "CNN" / "output" / "nino34_2month_1" / "combination.gdat"
            size_orig = bad_size_path.read_bytes()
            bad_size_path.write_bytes(size_orig[:-4])
            with self.assertRaises(ValueError):
                evaluate.load_ham_forecasts(ham_dir)
            bad_size_path.write_bytes(size_orig)

            # Missing .gdat file must fail
            bad_size_path.unlink()
            with self.assertRaises(FileNotFoundError):
                evaluate.load_ham_forecasts(ham_dir)


def _make_mock_ocean_modules() -> Tuple[Any, Any, Dict[str, Any]]:
    """Create mock ocean.data and ocean.models modules implementing CONTRACT.md."""
    assert np is not None and torch is not None
    state: Dict[str, Any] = {"load_calls": []}

    mock_data = types.ModuleType("ocean.data")

    def load_archive(data_dir: Path, name: str) -> Any:
        state["load_calls"].append((Path(data_dir), name))
        if name != "GODAS":
            raise ValueError(f"Unexpected archive name: {name}")
        rows = 36
        t_len = 12 * rows + 24
        t_idx = np.arange(t_len, dtype=np.float32)
        signal = (np.sin(0.31 * t_idx) + 0.4 * np.cos(0.17 * t_idx)).astype(np.float32)
        fields = np.zeros((1, t_len, 2, 24, 72), dtype=np.float32)
        fields[0, :, 0, 0, 0] = signal
        fields[0, :, 1, 0, 0] = 0.5 * signal

        rng = np.random.default_rng(2026)
        labels = rng.standard_normal((1, rows, 12)).astype(np.float32)
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        lat = np.linspace(-55.0, 60.0, 24, dtype=np.float32)
        lon = np.linspace(0.0, 355.0, 72, dtype=np.float32)
        return types.SimpleNamespace(
            name=name,
            fields=fields,
            labels=labels,
            wet=wet,
            lat=lat,
            lon=lon,
        )

    def make_issues(archive: Any, first: int, stop: int, months: int = 3) -> Any:
        if first != 2 or stop != 36 or months != 3:
            raise ValueError(f"Unexpected make_issues args: {(first, stop, months)}")
        origins_set = set()
        for r in range(first, stop):
            for k in range(12):
                t = 24 + 12 * r + k
                for lead in range(2, 24):
                    origins_set.add(t + 1 - lead)
        origins = np.array(sorted(origins_set), dtype=np.int64)
        n_issues = len(origins)
        member = np.zeros(n_issues, dtype=np.int64)
        row = np.full((n_issues, 22), -1, dtype=np.int64)
        season = np.full((n_issues, 22), -1, dtype=np.int64)
        valid = np.zeros((n_issues, 22), dtype=bool)
        y = np.zeros((n_issues, 22), dtype=np.float32)

        for idx, origin in enumerate(origins):
            for l_idx in range(22):
                lead = l_idx + 2
                t = int(origin) + lead - 1
                if t >= 24:
                    r = (t - 24) // 12
                    k = (t - 24) % 12
                    if first <= r < stop:
                        row[idx, l_idx] = r
                        season[idx, l_idx] = k
                        valid[idx, l_idx] = True
                        y[idx, l_idx] = archive.labels[0, r, k]

        return types.SimpleNamespace(
            member=member,
            origin=origins,
            row=row,
            season=season,
            valid=valid,
            y=y,
            first=first,
            stop=stop,
            months=months,
        )

    def batch(archive: Any, issues: Any, indices: Any) -> Tuple[Any, ...]:
        idx = np.asarray(indices, dtype=np.int64)
        bsz = len(idx)
        t_win = issues.months
        x = np.empty((bsz, t_win, 2, 24, 72), dtype=np.float32)
        for pos, row_i in enumerate(idx):
            mem = int(issues.member[row_i])
            orig = int(issues.origin[row_i])
            x[pos] = archive.fields[mem, orig - t_win + 1 : orig + 1]
        month = np.ascontiguousarray(issues.origin[idx] % 12, dtype=np.int64)
        wet = np.ascontiguousarray(archive.wet[issues.member[idx]], dtype=bool)
        y = np.ascontiguousarray(issues.y[idx], dtype=np.float32)
        valid = np.ascontiguousarray(issues.valid[idx], dtype=bool)
        return np.ascontiguousarray(x), month, wet, y, valid

    def cube(issues: Any, values: Any) -> Any:
        vals = np.asarray(values, dtype=np.float32)
        n_years = issues.stop - issues.first
        out = np.empty((n_years, 12, 22), dtype=np.float32)
        seen = np.zeros((n_years, 12, 22), dtype=bool)
        for i in range(len(issues.origin)):
            for l_idx in range(22):
                if issues.valid[i, l_idx]:
                    r_rel = int(issues.row[i, l_idx]) - issues.first
                    k = int(issues.season[i, l_idx])
                    if seen[r_rel, k, l_idx]:
                        raise AssertionError("Duplicate target cell")
                    seen[r_rel, k, l_idx] = True
                    out[r_rel, k, l_idx] = vals[i, l_idx]
        if not np.all(seen):
            raise AssertionError("Missing target cell")
        return out

    mock_data.load_archive = load_archive  # type: ignore[attr-defined]
    mock_data.make_issues = make_issues  # type: ignore[attr-defined]
    mock_data.batch = batch  # type: ignore[attr-defined]
    mock_data.cube = cube  # type: ignore[attr-defined]

    mock_models = types.ModuleType("ocean.models")

    class _MockModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(evaluate.LEADS, dtype=torch.float32))
            self.bias = torch.nn.Parameter(torch.zeros(evaluate.LEADS, dtype=torch.float32))

        def forward(self, x: Any, month: Any, wet: Any) -> Any:
            feat = x[:, -1, 0, 0, 0:1]
            return feat * self.scale.unsqueeze(0) + self.bias.unsqueeze(0)

    def build(name: str, months: int = 3) -> Any:
        if name not in ("A", "B", "C", "Hu", "S") or months != 3:
            raise ValueError(f"Invalid build args: {(name, months)}")
        return _MockModel()

    mock_models.build = build  # type: ignore[attr-defined]

    return mock_data, mock_models, state


@unittest.skipIf(np is None or torch is None, "numpy and torch required")
class TestPredictRunEndToEnd(unittest.TestCase):
    """End-to-end synthetic predict_run tests with mocked ocean.data/ocean.models."""

    def test_predict_refuses_unfrozen_or_tampered_without_touching_godas(self) -> None:
        assert np is not None and torch is not None
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(
                base, static_required=False, write_torch_weights=True
            )
            mock_data, mock_models, state = _make_mock_ocean_modules()
            fake_archive = mock_data.load_archive(base / "data", "GODAS")
            state["load_calls"].clear()
            fake_issues = mock_data.make_issues(fake_archive, 2, 36, months=3)
            truth = mock_data.cube(fake_issues, fake_issues.y)
            ham_dir, ref_path, _ = _write_synthetic_ham_and_ref(base, truth)

            patch_mods = {"ocean.data": mock_data, "ocean.models": mock_models}
            with mock.patch.dict(sys.modules, patch_mods):
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.predict_run(
                        run_dir,
                        base / "data",
                        ham_dir,
                        ham_ref=ref_path,
                        package_dir=pkg_dir,
                    )
                self.assertEqual(state["load_calls"], [])

                evaluate.freeze_run(run_dir, package_dir=pkg_dir)
                (run_dir / "refit" / "A" / "42" / "model.pt").write_bytes(b"corrupted")
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.predict_run(
                        run_dir,
                        base / "data",
                        ham_dir,
                        ham_ref=ref_path,
                        package_dir=pkg_dir,
                    )
                self.assertEqual(state["load_calls"], [])

        # Double-tampered selection.json + freeze.json fails BEFORE touching GODAS
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_dir, pkg_dir, _ = _build_synthetic_run(
                base, static_required=False, write_torch_weights=True
            )
            manifest = evaluate.freeze_run(run_dir, package_dir=pkg_dir)
            sel_path = run_dir / "selection.json"
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["primary"] = "A"
            _write_json(sel_path, sel)
            new_sel_sha = _sha256_file(sel_path)
            _resign_refit_selection_sha(run_dir, new_sel_sha)
            manifest["primary"] = "A"
            manifest["selection"]["sha256"] = new_sel_sha
            _resign_freeze_done_shas(run_dir, manifest)
            _write_json(run_dir / "freeze.json", manifest)

            mock_data, mock_models, state = _make_mock_ocean_modules()
            fake_archive = mock_data.load_archive(base / "data", "GODAS")
            state["load_calls"].clear()
            fake_issues = mock_data.make_issues(fake_archive, 2, 36, months=3)
            truth = mock_data.cube(fake_issues, fake_issues.y)
            ham_dir, ref_path, _ = _write_synthetic_ham_and_ref(base, truth)

            with mock.patch.dict(
                sys.modules, {"ocean.data": mock_data, "ocean.models": mock_models}
            ):
                with self.assertRaises(evaluate.FreezeError):
                    evaluate.predict_run(
                        run_dir,
                        base / "data",
                        ham_dir,
                        ham_ref=ref_path,
                        package_dir=pkg_dir,
                    )
                self.assertEqual(state["load_calls"], [])

    def test_predict_refuses_to_overwrite_existing_eval_without_touching_godas(self) -> None:
        assert np is not None and torch is not None
        for existing_name in ("predictions.npz", "summary.json"):
            with self.subTest(existing=existing_name), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                run_dir, pkg_dir, _ = _build_synthetic_run(
                    base, static_required=False, write_torch_weights=True
                )
                evaluate.freeze_run(run_dir, package_dir=pkg_dir)
                eval_dir = run_dir / "eval"
                eval_dir.mkdir(parents=True, exist_ok=True)
                existing_path = eval_dir / existing_name
                sentinel = b"completed-eval-sentinel"
                existing_path.write_bytes(sentinel)

                mock_data, mock_models, state = _make_mock_ocean_modules()
                with mock.patch.dict(
                    sys.modules, {"ocean.data": mock_data, "ocean.models": mock_models}
                ):
                    with self.assertRaises(evaluate.FreezeError):
                        evaluate.predict_run(
                            run_dir,
                            base / "data",
                            base / "ham",
                            package_dir=pkg_dir,
                        )
                self.assertEqual(state["load_calls"], [])
                self.assertEqual(existing_path.read_bytes(), sentinel)

    def test_predict_happy_path_four_and_five_models(self) -> None:
        assert np is not None and torch is not None
        for static_required in (False, True):
            with self.subTest(static_required=static_required):
                with tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    run_dir, pkg_dir, _ = _build_synthetic_run(
                        base,
                        static_required=static_required,
                        primary="B",
                        write_torch_weights=True,
                    )
                    evaluate.freeze_run(run_dir, package_dir=pkg_dir)

                    mock_data, mock_models, state = _make_mock_ocean_modules()
                    ref_archive = mock_data.load_archive(base / "data", "GODAS")
                    state["load_calls"].clear()
                    ref_issues = mock_data.make_issues(ref_archive, 2, 36, months=3)
                    expected_truth = mock_data.cube(ref_issues, ref_issues.y)
                    ham_dir, ref_path, expected_ham = _write_synthetic_ham_and_ref(
                        base, expected_truth
                    )

                    patch_mods = {"ocean.data": mock_data, "ocean.models": mock_models}
                    with mock.patch.dict(sys.modules, patch_mods):
                        summary = evaluate.predict_run(
                            run_dir,
                            base / "data",
                            ham_dir,
                            threads=2,
                            ham_ref=ref_path,
                            ham_cells_ref=base / "cells.csv",
                            batch_size=37,
                            package_dir=pkg_dir,
                        )

                    self.assertEqual(len(state["load_calls"]), 1)
                    self.assertEqual(state["load_calls"][0][1], "GODAS")

                    pred_path = run_dir / "eval" / "predictions.npz"
                    summary_path = run_dir / "eval" / "summary.json"
                    self.assertTrue(pred_path.is_file())
                    self.assertTrue(summary_path.is_file())

                    expected_models = ["A", "B", "C", "Hu", "S"] if static_required else [
                        "A",
                        "B",
                        "C",
                        "Hu",
                    ]
                    expected_keys = {"truth", "Ham"} | set(expected_models)

                    with np.load(pred_path, allow_pickle=False) as npz:
                        self.assertEqual(set(npz.files), expected_keys)
                        self.assertEqual(npz["truth"].shape, (34, 12, 22))
                        self.assertEqual(npz["truth"].dtype, np.float32)
                        np.testing.assert_array_equal(npz["truth"], expected_truth)
                        self.assertEqual(npz["Ham"].shape, (34, 12, 22))
                        self.assertEqual(npz["Ham"].dtype, np.float32)
                        np.testing.assert_array_equal(npz["Ham"], expected_ham)

                        origin_signal = ref_archive.fields[0, ref_issues.origin, 0, 0, 0]
                        signal_issues = np.repeat(origin_signal[:, None], 22, axis=1)
                        signal_cube = mock_data.cube(ref_issues, signal_issues)

                        for model_idx, model_name in enumerate(expected_models):
                            arr = npz[model_name]
                            self.assertEqual(arr.shape, (5, 34, 12, 22))
                            self.assertEqual(arr.dtype, np.float32)
                            for seed_idx in range(5):
                                scale = np.array(
                                    [
                                        0.5 + 0.05 * model_idx + 0.02 * seed_idx + 0.003 * l_i
                                        for l_i in range(22)
                                    ],
                                    dtype=np.float32,
                                )
                                bias = np.array(
                                    [
                                        -0.1 + 0.03 * model_idx + 0.01 * seed_idx - 0.002 * l_i
                                        for l_i in range(22)
                                    ],
                                    dtype=np.float32,
                                )
                                expected_seed_cube = (
                                    signal_cube * scale[None, None, :] + bias[None, None, :]
                                ).astype(np.float32)
                                np.testing.assert_allclose(
                                    arr[seed_idx], expected_seed_cube, rtol=1e-5, atol=1e-5
                                )

                        ens_b = np.mean(npz["B"].astype(np.float64), axis=0)
                        t64 = npz["truth"].astype(np.float64)
                        err_b = ens_b - t64
                        rmse_grid = np.sqrt(np.mean(err_b * err_b, axis=0))
                        bias_grid = np.mean(err_b, axis=0)
                        dp_b = ens_b - np.mean(ens_b, axis=0, keepdims=True)
                        dt_b = t64 - np.mean(t64, axis=0, keepdims=True)
                        std_p = np.sqrt(np.mean(dp_b * dp_b, axis=0))
                        std_t = np.sqrt(np.mean(dt_b * dt_b, axis=0))
                        r_grid = np.mean(dp_b * dt_b, axis=0) / (std_p * std_t)
                        amp_ratio_grid = std_p / std_t

                        b_metrics = summary["metrics"]["B"]
                        self.assertAlmostEqual(
                            b_metrics["mean_r"], float(np.mean(r_grid)), places=10
                        )
                        self.assertAlmostEqual(
                            b_metrics["mean_rmse"], float(np.mean(rmse_grid)), places=10
                        )
                        self.assertAlmostEqual(
                            b_metrics["mean_bias"], float(np.mean(bias_grid)), places=10
                        )
                        self.assertAlmostEqual(
                            b_metrics["mean_amp_ratio"], float(np.mean(amp_ratio_grid)), places=10
                        )
                        self.assertAlmostEqual(
                            b_metrics["long_r"], float(np.mean(r_grid[:, 11:22])), places=10
                        )
                        self.assertAlmostEqual(
                            b_metrics["long_rmse"], float(np.mean(rmse_grid[:, 11:22])), places=10
                        )

                    raw_summary = summary_path.read_text(encoding="utf-8")
                    self.assertNotIn(str(base), raw_summary)
                    self.assertNotIn(base.as_posix(), raw_summary)
                    disk_summary = json.loads(raw_summary)
                    self.assertEqual(disk_summary, summary)
                    self.assertEqual(summary["predictions_path"], "eval/predictions.npz")
                    self.assertEqual(summary["predictions_sha256"], _sha256_file(pred_path))
                    self.assertEqual(summary["freeze_path"], "freeze.json")
                    self.assertEqual(
                        summary["freeze_sha256"], _sha256_file(run_dir / "freeze.json")
                    )
                    self.assertTrue(summary["ham_check"]["passed"])
                    self.assertEqual(summary["ham_check"]["cells_checked"], 264)
                    self.assertEqual(summary["ham_check"]["rmse_tolerance"], 2e-6)
                    self.assertEqual(summary["ham_check"]["rmse_cells_checked"], 264)
                    self.assertLessEqual(summary["ham_check"]["rmse_max_abs_diff"], 2e-6)
                    self.assertEqual(set(summary["metrics"].keys()), {"Ham"} | set(expected_models))
                    for metric_block in summary["metrics"].values():
                        self.assertEqual(
                            set(metric_block.keys()),
                            {
                                "mean_r",
                                "mean_rmse",
                                "mean_bias",
                                "mean_amp_ratio",
                                "long_r",
                                "long_rmse",
                            },
                        )


if __name__ == "__main__":
    unittest.main()
