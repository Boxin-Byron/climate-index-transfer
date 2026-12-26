"""Unit tests for ocean.select (pure synthetic CPU inputs)."""

from __future__ import annotations

import ast
import contextlib
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import unittest

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _compute_code_digest(code_sha256: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for rel_posix in sorted(code_sha256):
        hasher.update(f"{rel_posix}:{code_sha256[rel_posix]}\n".encode("utf-8"))
    return hasher.hexdigest()


def _real_or_pkg_code_digests(package_dir: Optional[Path] = None) -> Tuple[Dict[str, str], str]:
    pkg_dir = (
        Path(package_dir)
        if package_dir is not None
        else Path(ocean_select.__file__).resolve().parent
    )
    code_sha = {rel: _sha256_file(pkg_dir / rel.split("/", 1)[1]) for rel in _CORE_FILES}
    return code_sha, _compute_code_digest(code_sha)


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


def _make_dev_data_digest(salt: str = "std") -> Dict[str, Any]:
    archives = {
        "CMIP5": _make_archive_digest("CMIP5", rows=141, members=21, salt=salt),
        "SODA": _make_archive_digest("SODA", rows=100, members=1, salt=salt),
    }
    issue_counts = {
        "cmip5_train": 35000,
        "soda_dev_train": 840,
        "soda_dev_val": 276,
    }
    combined = hashlib.sha256()
    for name in sorted(archives):
        combined.update(f"archive:{name}:{archives[name]['sha256']}\n".encode("utf-8"))
    for key in sorted(issue_counts):
        combined.update(f"issues:{key}:{issue_counts[key]}\n".encode("utf-8"))
    return {"archives": archives, "issue_counts": issue_counts, "sha256": combined.hexdigest()}


def _compute_dev_rmse_map(pred: Any, truth: Any) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    t64 = np.asarray(truth, dtype=np.float64)
    p64 = np.asarray(pred, dtype=np.float64)
    for e_idx, epoch in enumerate(ocean_select.EPOCHS):
        ep_map: Dict[str, float] = {}
        for s_idx, step in enumerate(ocean_select.STEPS):
            diff = p64[e_idx, s_idx] - t64
            ep_map[str(step)] = float(np.mean(np.sqrt(np.mean(diff * diff, axis=0))))
        out[str(epoch)] = ep_map
    return out


def _make_temp_package_dir(base: Path) -> Path:
    pkg_dir = base / "fake_ocean"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for name in ("__init__.py", "data.py", "models.py", "train.py", "select.py"):
        (pkg_dir / name).write_text(f"# synthetic {name}\n", encoding="utf-8")
    return pkg_dir


def _make_orthonormal_basis(seed: int = 2026) -> Tuple[Any, Any]:
    """Return float64 (t_unit, o_unit) cubes [23, 12, 22] with zero mean, unit RMS, orthogonal."""
    rng = np.random.default_rng(seed)
    raw_t = rng.standard_normal((23, 12, 22))
    t = raw_t - np.mean(raw_t, axis=0, keepdims=True)
    t_unit = t / np.sqrt(np.mean(t * t, axis=0, keepdims=True))

    raw_o = rng.standard_normal((23, 12, 22))
    o = raw_o - np.mean(raw_o, axis=0, keepdims=True)
    o = o - np.mean(o * t_unit, axis=0, keepdims=True) * t_unit
    o_unit = o / np.sqrt(np.mean(o * o, axis=0, keepdims=True))
    return t_unit, o_unit


def _make_cube_for_metrics(
    t_unit: Any,
    o_unit: Any,
    short_r: float,
    short_k: float,
    long_r: float,
    long_k: float,
) -> Any:
    """Build float32 [23, 12, 22] cube with exact controllable (r, scale) on short & long leads."""
    out = np.empty((23, 12, 22), dtype=np.float64)
    short_s = math.sqrt(max(0.0, 1.0 - short_r * short_r))
    long_s = math.sqrt(max(0.0, 1.0 - long_r * long_r))
    out[:, :, :11] = short_k * (short_r * t_unit[:, :, :11] + short_s * o_unit[:, :, :11])
    out[:, :, 11:] = long_k * (long_r * t_unit[:, :, 11:] + long_s * o_unit[:, :, 11:])
    return out.astype(np.float32)


def _make_uniform_model_preds(
    best_cube: Any,
    worst_cube: Any,
    best_e: int = 0,
    best_s: int = 0,
) -> Any:
    """Build float32 [5, 3, 5, 23, 12, 22] predictions where (best_e, best_s) has best_cube."""
    preds = np.broadcast_to(worst_cube, (5, 3, 5, 23, 12, 22)).copy()
    preds[:, best_e, best_s] = best_cube
    return preds


def _write_seed_artifact(
    root: Path,
    model: str,
    seed: int,
    pred: Any,
    truth: Any,
    extra_manifest: Optional[Mapping[str, Any]] = None,
    *,
    package_dir: Optional[Path] = None,
    data_digest: Optional[Mapping[str, Any]] = None,
    config_override: Optional[Mapping[str, Any]] = None,
) -> Path:
    seed_dir = root / "dev" / model / str(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)

    pre_sha: Dict[str, str] = {}
    for epoch in ocean_select.EPOCHS:
        pt_path = seed_dir / f"pre{epoch:02d}.pt"
        pt_bytes = f"synthetic-state:{model}:{seed}:{epoch}".encode("utf-8")
        pt_path.write_bytes(pt_bytes)
        pre_sha[str(epoch)] = _sha256_bytes(pt_bytes)

    npz_path = seed_dir / "dev.npz"
    np.savez(npz_path, pred=pred, truth=truth)
    npz_sha = _sha256_file(npz_path)

    code_sha256, code_digest = _real_or_pkg_code_digests(package_dir)
    cfg = dict(_PROD_CONFIG)
    if config_override:
        cfg.update(config_override)
    digest_obj = _make_dev_data_digest() if data_digest is None else dict(data_digest)
    p_total, p_train = _MODEL_PARAMS.get(model, (100000, 100000))

    if (
        pred.shape == ocean_select.PRED_SHAPE
        and truth.shape == ocean_select.CUBE_SHAPE
        and np.issubdtype(pred.dtype, np.floating)
        and np.issubdtype(truth.dtype, np.floating)
        and bool(np.isfinite(pred).all())
        and bool(np.isfinite(truth).all())
    ):
        dev_rmse = _compute_dev_rmse_map(pred, truth)
    else:
        dev_rmse = {
            str(ep): {str(st): 0.5 for st in ocean_select.STEPS}
            for ep in ocean_select.EPOCHS
        }

    manifest: Dict[str, Any] = {
        "stage": "develop",
        "model": model,
        "seed": seed,
        "sha256": npz_sha,
        "pre_sha256": pre_sha,
        "config": cfg,
        "threads": 4,
        "resumed": False,
        "code_sha256": code_sha256,
        "code_digest": code_digest,
        "data_digest": digest_obj,
        "params_total": p_total,
        "params_trainable": p_train,
        "elapsed_sec": 12.5,
        "cmip5_sec": 9.0,
        "soda_sec": 3.5,
        "pred_shape": [int(d) for d in pred.shape],
        "truth_shape": [int(d) for d in truth.shape],
        "dev_rmse": dev_rmse,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    done_path = seed_dir / "done.json"
    done_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return seed_dir


def _write_model_artifacts(
    root: Path,
    model: str,
    preds_5seeds: Any,
    truth: Any,
    seeds: Optional[Sequence[int]] = None,
    *,
    package_dir: Optional[Path] = None,
    data_digest: Optional[Mapping[str, Any]] = None,
    config_override: Optional[Mapping[str, Any]] = None,
) -> None:
    seed_list = ocean_select.SEEDS if seeds is None else seeds
    for idx, seed in enumerate(ocean_select.SEEDS):
        if seed in seed_list:
            _write_seed_artifact(
                root,
                model,
                seed,
                preds_5seeds[idx],
                truth,
                package_dir=package_dir,
                data_digest=data_digest,
                config_override=config_override,
            )


def _independent_score_candidate(
    cand_preds: Any,
    truth: Any,
) -> Dict[str, float]:
    """Independent reference implementation of all five candidate metrics in float64."""
    p = np.asarray(cand_preds, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)

    seed_rmses = []
    for i in range(p.shape[0]):
        cell_rmse = np.sqrt(np.mean((p[i] - t) ** 2, axis=0))
        seed_rmses.append(float(np.mean(cell_rmse)))
    mean_seed_rmse = float(np.mean(seed_rmses))

    ens = np.mean(p, axis=0)
    ens_rmse_cell = np.sqrt(np.mean((ens - t) ** 2, axis=0))

    ens_c = ens - np.mean(ens, axis=0, keepdims=True)
    t_c = t - np.mean(t, axis=0, keepdims=True)
    ens_r_cell = np.sum(ens_c * t_c, axis=0) / (
        np.sqrt(np.sum(ens_c ** 2, axis=0)) * np.sqrt(np.sum(t_c ** 2, axis=0))
    )

    return {
        "mean_seed_rmse": mean_seed_rmse,
        "ensemble_r": float(np.mean(ens_r_cell)),
        "ensemble_rmse": float(np.mean(ens_rmse_cell)),
        "long_r": float(np.mean(ens_r_cell[:, 11:22])),
        "long_rmse": float(np.mean(ens_rmse_cell[:, 11:22])),
    }


def _assert_no_leaked_paths(test_case: unittest.TestCase, text: str, root: Path) -> None:
    test_case.assertNotIn(str(root), text)
    test_case.assertNotIn(str(root.resolve()), text)
    test_case.assertNotIn(root.as_posix(), text)
    test_case.assertNotIn("\\", text)
    test_case.assertNotIn(":/", text)


@unittest.skipIf(np is None, "numpy not installed")
class TestOceanSelectScoringAndTies(unittest.TestCase):
    def setUp(self) -> None:
        self.t_unit, self.o_unit = _make_orthonormal_basis(101)
        self.truth = self.t_unit.astype(np.float32)

    def test_exact_scoring_and_mean_seed_rmse_vs_ensemble_rmse(self) -> None:
        """Selection must minimize mean_seed_rmse, NOT ensemble_rmse."""
        worst = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.2, 1.5, 0.2, 1.5)
        preds = np.broadcast_to(worst, (5, 3, 5, 23, 12, 22)).copy()

        offsets = (-2.0, -1.0, 0.0, 1.0, 2.0)
        for i, scale in enumerate(offsets):
            preds[i, 0, 0] = (
                self.t_unit + (0.05 + scale) * self.o_unit
            ).astype(np.float32)

        cand_b = (self.t_unit + 0.50 * self.o_unit).astype(np.float32)
        preds[:, 1, 1] = cand_b

        rows, chosen = ocean_select.score_model("A", preds.astype(np.float64), self.truth.astype(np.float64))

        row_4_0 = [r for r in rows if r["epoch"] == 4 and r["step"] == 0][0]
        row_8_24 = [r for r in rows if r["epoch"] == 8 and r["step"] == 24][0]

        ref_4_0 = _independent_score_candidate(preds[:, 0, 0], self.truth)
        ref_8_24 = _independent_score_candidate(preds[:, 1, 1], self.truth)

        for key, ref_val in ref_4_0.items():
            self.assertAlmostEqual(row_4_0[key], ref_val, places=12)
        for key, ref_val in ref_8_24.items():
            self.assertAlmostEqual(row_8_24[key], ref_val, places=12)

        self.assertLess(row_4_0["ensemble_rmse"], 0.10)
        self.assertGreater(row_4_0["mean_seed_rmse"], 1.0)
        self.assertLess(row_4_0["ensemble_rmse"], row_8_24["ensemble_rmse"])
        self.assertLess(row_8_24["mean_seed_rmse"], row_4_0["mean_seed_rmse"])

        self.assertEqual(chosen["epoch"], 8)
        self.assertEqual(chosen["step"], 24)
        self.assertAlmostEqual(chosen["rmse"], row_8_24["mean_seed_rmse"], places=12)
        self.assertTrue(row_8_24["selected"])
        self.assertFalse(row_4_0["selected"])
        self.assertEqual(sum(1 for r in rows if r["selected"]), 1)

    def test_candidate_tie_breaking_epoch_then_step(self) -> None:
        worst = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.3, 1.2, 0.3, 1.2)
        best = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.85, 1.0, 0.85, 1.0)

        preds_ep = np.broadcast_to(worst, (5, 3, 5, 23, 12, 22)).copy()
        preds_ep[:, 0, 4] = best
        preds_ep[:, 1, 0] = best
        _, chosen_ep = ocean_select.score_model("A", preds_ep.astype(np.float64), self.truth.astype(np.float64))
        self.assertEqual((chosen_ep["epoch"], chosen_ep["step"]), (4, 240))

        preds_st = np.broadcast_to(worst, (5, 3, 5, 23, 12, 22)).copy()
        preds_st[:, 1, 1] = best
        preds_st[:, 1, 3] = best
        _, chosen_st = ocean_select.score_model("A", preds_st.astype(np.float64), self.truth.astype(np.float64))
        self.assertEqual((chosen_st["epoch"], chosen_st["step"]), (8, 24))

    def test_primary_tie_breaking_abc_and_hu_exclusion(self) -> None:
        worst = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.2, 1.4, 0.2, 1.4)
        mid = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.70, 1.0, 0.70, 1.0)
        better = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.80, 1.0, 0.80, 1.0)
        hu_best = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.99, 1.0, 0.99, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for m in ("A", "B", "C"):
                _write_model_artifacts(root, m, _make_uniform_model_preds(mid, worst), self.truth)
            _write_model_artifacts(root, "Hu", _make_uniform_model_preds(hu_best, worst), self.truth)
            code, payload = ocean_select.select_run(root)
            self.assertEqual(code, 0)
            self.assertEqual(payload["primary"], "A")
            self.assertLess(payload["chosen"]["Hu"]["rmse"], payload["chosen"]["A"]["rmse"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_model_artifacts(root, "A", _make_uniform_model_preds(mid, worst), self.truth)
            _write_model_artifacts(root, "B", _make_uniform_model_preds(better, worst), self.truth)
            _write_model_artifacts(root, "C", _make_uniform_model_preds(better, worst), self.truth)
            _write_model_artifacts(root, "Hu", _make_uniform_model_preds(hu_best, worst), self.truth)
            code, payload = ocean_select.select_run(root)
            self.assertEqual(code, 0)
            self.assertEqual(payload["primary"], "B")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_model_artifacts(root, "A", _make_uniform_model_preds(mid, worst), self.truth)
            _write_model_artifacts(root, "B", _make_uniform_model_preds(mid, worst), self.truth)
            _write_model_artifacts(root, "C", _make_uniform_model_preds(better, worst), self.truth)
            _write_model_artifacts(root, "Hu", _make_uniform_model_preds(hu_best, worst), self.truth)
            code, payload = ocean_select.select_run(root)
            self.assertEqual(code, 0)
            self.assertEqual(payload["primary"], "C")


@unittest.skipIf(np is None, "numpy not installed")
class TestOceanSelectStaticGateAndOutputs(unittest.TestCase):
    def setUp(self) -> None:
        self.t_unit, self.o_unit = _make_orthonormal_basis(202)
        self.truth = self.t_unit.astype(np.float32)
        self.worst = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.15, 1.6, 0.15, 1.6)

    def _populate_base(
        self,
        root: Path,
        cubes: Mapping[str, Any],
    ) -> None:
        for idx, m in enumerate(ocean_select.BASE_MODELS):
            _write_model_artifacts(
                root,
                m,
                _make_uniform_model_preds(cubes[m], self.worst, best_e=idx % 3, best_s=idx % 5),
                self.truth,
            )

    def test_static_gate_triggered_missing_partial_then_complete_rerun(self) -> None:
        cubes = {
            "A": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.85, 1.0, 0.60, 1.0),
            "B": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.70, 1.0, 0.85, 1.0),
            "C": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.80, 1.0, 0.65, 1.0),
            "Hu": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.90, 1.0, 0.90, 1.0),
        }
        s_cube = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.98, 1.0, 0.98, 1.0)
        s_preds = _make_uniform_model_preds(s_cube, self.worst, best_e=2, best_s=4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._populate_base(root, cubes)

            code, payload = ocean_select.select_run(root)
            self.assertEqual(code, 3)
            self.assertTrue((root / "need_static.json").is_file())
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())
            self.assertTrue(payload["static_required"])
            self.assertEqual(payload["missing_seeds"], [42, 43, 44, 45, 46])
            self.assertEqual(payload["present_seeds"], [])
            self.assertIn(payload["primary_provisional"], ("A", "B", "C"))
            self.assertEqual(set(payload["chosen_base"].keys()), {"A", "B", "C", "Hu"})
            self.assertTrue(payload["static_gate"]["triggered"])
            _assert_no_leaked_paths(self, (root / "need_static.json").read_text(encoding="utf-8"), root)

            _write_model_artifacts(root, "S", s_preds, self.truth, seeds=(42, 44))
            code2 = ocean_select.main(["--root", str(root)])
            self.assertEqual(code2, 3)
            need_doc = json.loads((root / "need_static.json").read_text(encoding="utf-8"))
            self.assertEqual(need_doc["present_seeds"], [42, 44])
            self.assertEqual(need_doc["missing_seeds"], [43, 45, 46])
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

            _write_model_artifacts(root, "S", s_preds, self.truth, seeds=(43, 45, 46))
            code3, sel = ocean_select.select_run(root)
            self.assertEqual(code3, 0)
            self.assertTrue((root / "selection.json").is_file())
            self.assertTrue((root / "dev_summary.csv").is_file())

            self.assertTrue(sel["static_required"])
            self.assertEqual(sel["models"], ["A", "B", "C", "Hu", "S"])
            self.assertEqual(sel["seeds"], [42, 43, 44, 45, 46])
            self.assertEqual(sel["epochs"], [4, 8, 12])
            self.assertEqual(sel["steps"], [0, 24, 72, 144, 240])
            self.assertIn("S", sel["chosen"])
            self.assertIn(sel["primary"], ("A", "B", "C"))
            self.assertNotEqual(sel["primary"], "S")
            self.assertLess(sel["chosen"]["S"]["rmse"], sel["chosen"][sel["primary"]]["rmse"])
            self.assertEqual(sel["chosen"]["S"]["epoch"], 12)
            self.assertEqual(sel["chosen"]["S"]["step"], 240)

            expected_truth_sha = _sha256_bytes(self.truth.astype("<f4").tobytes())
            self.assertEqual(sel["truth_sha256"], expected_truth_sha)
            self.assertEqual(
                sel["digests"]["dev_summary_csv"],
                _sha256_file(root / "dev_summary.csv"),
            )
            self.assertEqual(
                sel["digests"]["code"]["ocean/select.py"],
                _sha256_file(Path(ocean_select.__file__).resolve()),
            )
            for rel_core in _CORE_FILES:
                self.assertIn(rel_core, sel["digests"]["code"])
            self.assertIn("code_digest", sel["digests"])
            self.assertIn("data", sel["digests"])
            self.assertEqual(sel["digests"]["data"], _make_dev_data_digest())

            self.assertEqual(len(sel["digests"]["dev"]), 125)
            for rel_key, hex_val in sel["digests"]["dev"].items():
                self.assertTrue(rel_key.startswith("dev/"))
                self.assertEqual(len(hex_val), 64)

            csv_text = (root / "dev_summary.csv").read_text(encoding="utf-8")
            sel_text = (root / "selection.json").read_text(encoding="utf-8")
            _assert_no_leaked_paths(self, csv_text, root)
            _assert_no_leaked_paths(self, sel_text, root)

            parsed_rows = list(csv.reader(io.StringIO(csv_text)))
            self.assertEqual(parsed_rows[0], list(ocean_select.CSV_COLUMNS))
            self.assertEqual(len(parsed_rows) - 1, 75)
            expected_keys = [
                (m, str(e), str(s))
                for m in ("A", "B", "C", "Hu", "S")
                for e in (4, 8, 12)
                for s in (0, 24, 72, 144, 240)
            ]
            actual_keys = [(r[0], r[1], r[2]) for r in parsed_rows[1:]]
            self.assertEqual(actual_keys, expected_keys)
            for row in parsed_rows[1:]:
                for col_idx in range(3, 8):
                    self.assertTrue(math.isfinite(float(row[col_idx])))
                self.assertIn(row[8], ("true", "false"))
            self.assertEqual(sum(1 for r in parsed_rows[1:] if r[8] == "true"), 5)

            verified = ocean_select.verify_selection(root)
            self.assertEqual(verified["selection"], sel)
            self.assertEqual(verified["data_digest"], _make_dev_data_digest())

    def test_static_gate_negative_boundaries(self) -> None:
        """All boundary cases where static_required must remain False (60 CSV rows)."""
        cases = {
            "b_beats_long_r_only": {
                "A": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 0.60),
                "B": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.80, 2.00),
                "C": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 0.60),
                "Hu": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 1.00),
            },
            "b_beats_long_rmse_only": {
                "A": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.80, 2.00),
                "B": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 0.60),
                "C": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.80, 2.00),
                "Hu": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 1.00),
            },
            "b_ties_c_in_long_r": {
                "A": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 1.00),
                "B": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.80, 1.00),
                "C": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.80, 2.00),
                "Hu": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 1.00),
            },
            "b_beats_a_not_c": {
                "A": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.50, 1.00),
                "B": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.70, 1.00),
                "C": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.85, 1.00),
                "Hu": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.7, 1.0, 0.60, 1.00),
            },
        }

        for name, cubes in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._populate_base(root, cubes)
                code, sel = ocean_select.select_run(root)
                self.assertEqual(code, 0)
                self.assertFalse(sel["static_required"])
                self.assertFalse(sel["static_gate"]["triggered"])
                self.assertEqual(sel["models"], ["A", "B", "C", "Hu"])
                self.assertFalse((root / "need_static.json").exists())

                rows = list(
                    csv.reader((root / "dev_summary.csv").read_text(encoding="utf-8").splitlines())
                )
                self.assertEqual(len(rows) - 1, 60)
                chosen = sel["chosen"]
                if name == "b_beats_long_r_only":
                    self.assertGreater(chosen["B"]["long_r"], chosen["A"]["long_r"])
                    self.assertGreater(chosen["B"]["long_r"], chosen["C"]["long_r"])
                    self.assertGreater(chosen["B"]["long_rmse"], chosen["A"]["long_rmse"])
                elif name == "b_beats_long_rmse_only":
                    self.assertLess(chosen["B"]["long_rmse"], chosen["A"]["long_rmse"])
                    self.assertLess(chosen["B"]["long_rmse"], chosen["C"]["long_rmse"])
                    self.assertLess(chosen["B"]["long_r"], chosen["A"]["long_r"])
                elif name == "b_ties_c_in_long_r":
                    self.assertEqual(chosen["B"]["long_r"], chosen["C"]["long_r"])
                    self.assertLess(chosen["B"]["long_rmse"], chosen["C"]["long_rmse"])
                elif name == "b_beats_a_not_c":
                    self.assertGreater(chosen["B"]["long_r"], chosen["A"]["long_r"])
                    self.assertLess(chosen["B"]["long_rmse"], chosen["A"]["long_rmse"])
                    self.assertLess(chosen["B"]["long_r"], chosen["C"]["long_r"])


@unittest.skipIf(np is None, "numpy not installed")
class TestOceanSelectIntegrityAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.t_unit, self.o_unit = _make_orthonormal_basis(303)
        self.truth = self.t_unit.astype(np.float32)
        self.worst = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.25, 1.4, 0.25, 1.4)
        self.good = _make_cube_for_metrics(self.t_unit, self.o_unit, 0.75, 1.0, 0.75, 1.0)

    def _build_valid_run(
        self,
        root: Path,
        trigger_static: bool = False,
        *,
        package_dir: Optional[Path] = None,
        data_digest: Optional[Mapping[str, Any]] = None,
        config_override: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if trigger_static:
            cubes = {
                "A": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.75, 1.0, 0.55, 1.0),
                "B": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.75, 1.0, 0.85, 1.0),
                "C": _make_cube_for_metrics(self.t_unit, self.o_unit, 0.75, 1.0, 0.60, 1.0),
                "Hu": self.good,
            }
        else:
            cubes = {m: self.good for m in ocean_select.BASE_MODELS}
        for m in ocean_select.BASE_MODELS:
            _write_model_artifacts(
                root,
                m,
                _make_uniform_model_preds(cubes[m], self.worst),
                self.truth,
                package_dir=package_dir,
                data_digest=data_digest,
                config_override=config_override,
            )

    def test_corrupted_dev_npz_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            npz_path = root / "dev" / "A" / "42" / "dev.npz"
            npz_path.write_bytes(npz_path.read_bytes() + b"corrupt")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

    def test_corrupted_pre08_sha256_and_missing_pre12(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            pt_path = root / "dev" / "B" / "43" / "pre08.pt"
            pt_path.write_bytes(b"tampered")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            (root / "dev" / "C" / "44" / "pre12.pt").unlink()
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

    def test_mismatched_truth_and_zero_variance_truth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            bad_truth = self.truth.copy()
            bad_truth[0, 0, 0] += np.float32(0.01)
            preds = _make_uniform_model_preds(self.good, self.worst)
            _write_seed_artifact(root, "B", 45, preds[3], bad_truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            ulp_truth = self.truth.copy()
            ulp_truth[0, 0, 0] = np.nextafter(ulp_truth[0, 0, 0], np.float32(np.inf))
            self.assertNotEqual(ulp_truth[0, 0, 0], self.truth[0, 0, 0])
            preds = _make_uniform_model_preds(self.good, self.worst)
            _write_seed_artifact(root, "C", 46, preds[4], ulp_truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flat_truth = self.truth.copy()
            flat_truth[:, 3, 7] = np.float32(1.25)
            preds = _make_uniform_model_preds(self.good, self.worst)
            for m in ocean_select.BASE_MODELS:
                _write_model_artifacts(root, m, preds, flat_truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

    def test_manifest_model_seed_bool_and_nonfinite_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["model"] = "B"
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["seed"] = True
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["seed"] = 43
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            raw = done.read_text(encoding="utf-8").replace("0.0004", "NaN")
            done.write_text(raw, encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["pre_sha256"]["16"] = "0" * 64
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["sha256"] = doc["sha256"].upper()
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["pre_sha256"]["4"] = doc["pre_sha256"]["4"].upper()
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        # Required stage field: "develop" passes, "refit" and missing stage are rejected
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            self.assertEqual(doc["stage"], "develop")
            code, _ = ocean_select.select_run(root)
            self.assertEqual(code, 0)

            doc["stage"] = "refit"
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

            del doc["stage"]
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            seed_dir = root / "dev" / "A" / "42"
            (seed_dir / "pre04.pt").write_bytes(b"")
            done = seed_dir / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["pre_sha256"]["4"] = _sha256_bytes(b"")
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

    def test_nonfinite_pred_wrong_shape_wrong_dtype_and_missing_base_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            bad_pred = _make_uniform_model_preds(self.good, self.worst)[0].copy()
            bad_pred[0, 0, 0, 0, 0] = np.nan
            _write_seed_artifact(root, "A", 42, bad_pred, self.truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            bad_shape = np.zeros((3, 5, 22, 12, 22), dtype=np.float32)
            _write_seed_artifact(root, "A", 42, bad_shape, self.truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            int_pred = np.ones((3, 5, 23, 12, 22), dtype=np.int32)
            _write_seed_artifact(root, "A", 42, int_pred, self.truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            (root / "dev" / "Hu" / "46" / "done.json").unlink()
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        # Constant prediction cell on the SELECTED checkpoint (0, 0) blocks sign-off
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            const_preds = _make_uniform_model_preds(self.good, self.worst)
            const_preds[:, 0, 0, :, 2, 5] = np.float32(0.5)
            _write_model_artifacts(root, "A", const_preds, self.truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            obj_pred = np.empty((3, 5, 23, 12, 22), dtype=object)
            obj_pred.fill(0.0)
            _write_seed_artifact(root, "A", 42, obj_pred, self.truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            seed_dir = root / "dev" / "A" / "42"
            npz_path = seed_dir / "dev.npz"
            valid_pred = _make_uniform_model_preds(self.good, self.worst)[0]
            np.savez(
                npz_path,
                pred=valid_pred,
                truth=self.truth,
                extra=np.zeros((1,), dtype=np.float32),
            )
            done = seed_dir / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["sha256"] = _sha256_file(npz_path)
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=False)
            (root / "need_static.json").write_text('{"static_required": true}\n', encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

    def test_immutability_refuses_rewrite_when_freeze_refit_or_eval_exists(self) -> None:
        cases = (
            "freeze_json",
            "refit_done_and_model",
            "refit_file",
            "eval_predictions",
            "eval_summary",
            "eval_file",
        )
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._build_valid_run(root)
                code, _ = ocean_select.select_run(root)
                self.assertEqual(code, 0)
                sel_orig = (root / "selection.json").read_bytes()
                csv_orig = (root / "dev_summary.csv").read_bytes()

                marker_path: Optional[Path] = None
                marker_bytes = b"sentinel-immutable"
                if case == "freeze_json":
                    marker_path = root / "freeze.json"
                    marker_path.write_bytes(marker_bytes)
                elif case == "refit_done_and_model":
                    refit_dir = root / "refit" / "A" / "42"
                    refit_dir.mkdir(parents=True, exist_ok=True)
                    (refit_dir / "model.pt").write_bytes(b"weights")
                    marker_path = refit_dir / "done.json"
                    marker_path.write_bytes(marker_bytes)
                elif case == "refit_file":
                    marker_path = root / "refit"
                    marker_path.write_bytes(marker_bytes)
                elif case == "eval_predictions":
                    eval_dir = root / "eval"
                    eval_dir.mkdir(parents=True, exist_ok=True)
                    marker_path = eval_dir / "predictions.npz"
                    marker_path.write_bytes(marker_bytes)
                elif case == "eval_summary":
                    eval_dir = root / "eval"
                    eval_dir.mkdir(parents=True, exist_ok=True)
                    marker_path = eval_dir / "summary.json"
                    marker_path.write_bytes(marker_bytes)
                elif case == "eval_file":
                    marker_path = root / "eval"
                    marker_path.write_bytes(marker_bytes)

                with self.assertRaises(ocean_select.ValidationError):
                    ocean_select.select_run(root)

                self.assertEqual((root / "selection.json").read_bytes(), sel_orig)
                self.assertEqual((root / "dev_summary.csv").read_bytes(), csv_orig)
                assert marker_path is not None
                self.assertEqual(marker_path.read_bytes(), marker_bytes)

    def test_window_config_data_code_and_metadata_mixing_rejected(self) -> None:
        # 1) Wrong input window (6, 12, 24) rejected even if consistent across all jobs
        for bad_months in (6, 12, 24):
            with self.subTest(months=bad_months), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._build_valid_run(root, config_override={"months": bad_months})
                with self.assertRaises(ocean_select.ValidationError) as ctx:
                    ocean_select.select_run(root)
                self.assertIn("months", str(ctx.exception))

        # 2) Config mismatch (batch_size / pre_lr / split range) in one seed rejected
        for key, bad_val in (
            ("batch_size", 64),
            ("pre_lr", 0.0005),
            ("ft_steps", [0, 24, 72, 144, 200]),
            ("soda_dev_val_range", [78, 100]),
            ("weight_decay", 0.0),
            ("grad_clip", 2.0),
        ):
            with self.subTest(config_key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._build_valid_run(root)
                done = root / "dev" / "B" / "43" / "done.json"
                doc = json.loads(done.read_text(encoding="utf-8"))
                doc["config"][key] = bad_val
                done.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ocean_select.ValidationError):
                    ocean_select.select_run(root)

        # 3) Data digest mismatch across models (mixing datasets) rejected
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            preds = _make_uniform_model_preds(self.good, self.worst)
            _write_seed_artifact(
                root,
                "C",
                44,
                preds[2],
                self.truth,
                data_digest=_make_dev_data_digest(salt="different-dataset"),
            )
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        # 4) Forged data_digest combined sha256 rejected
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["data_digest"]["sha256"] = "0" * 64
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        # 5) Core source code digest mismatch against package_dir rejected
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pkg_dir = _make_temp_package_dir(base)
            root = base / "run"
            self._build_valid_run(root, package_dir=pkg_dir)
            code, _ = ocean_select.select_run(root, package_dir=pkg_dir)
            self.assertEqual(code, 0)

            (pkg_dir / "train.py").write_text("# modified train.py\n", encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root, package_dir=pkg_dir)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.verify_selection(root, package_dir=pkg_dir)

        # 6) Cross-seed metadata mixing: tampered dev_rmse or params_total rejected
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["dev_rmse"]["4"]["0"] = float(doc["dev_rmse"]["4"]["0"]) + 0.01
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            done = root / "dev" / "A" / "42" / "done.json"
            doc = json.loads(done.read_text(encoding="utf-8"))
            doc["params_total"] = int(doc["params_total"]) + 1
            done.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

    def test_constant_cell_unselected_leaves_r_blank_and_selected_blocks(self) -> None:
        # Unselected (epoch=8, step=0) has constant short-lead cell -> ensemble_r="", long_r finite.
        # Unselected (epoch=12, step=24) has constant long-lead cell -> both ensemble_r="" and long_r="".
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            a_preds = _make_uniform_model_preds(self.good, self.worst, best_e=0, best_s=0)
            a_preds[:, 1, 0, :, 2, 3] = np.float32(0.25)   # short lead index 3
            a_preds[:, 2, 1, :, 4, 15] = np.float32(-0.10) # long lead index 15 (in 11:22)
            _write_model_artifacts(root, "A", a_preds, self.truth)

            code, sel = ocean_select.select_run(root)
            self.assertEqual(code, 0)
            self.assertEqual((sel["chosen"]["A"]["epoch"], sel["chosen"]["A"]["step"]), (4, 0))
            self.assertTrue(math.isfinite(sel["chosen"]["A"]["ensemble_r"]))
            self.assertTrue(math.isfinite(sel["chosen"]["A"]["long_r"]))

            csv_text = (root / "dev_summary.csv").read_text(encoding="utf-8")
            rows = list(csv.DictReader(io.StringIO(csv_text)))
            row_short = [
                r for r in rows if r["model"] == "A" and r["epoch"] == "8" and r["step"] == "0"
            ][0]
            self.assertEqual(row_short["ensemble_r"], "")
            self.assertTrue(math.isfinite(float(row_short["long_r"])))
            self.assertTrue(math.isfinite(float(row_short["mean_seed_rmse"])))
            self.assertEqual(row_short["selected"], "false")

            row_long = [
                r for r in rows if r["model"] == "A" and r["epoch"] == "12" and r["step"] == "24"
            ][0]
            self.assertEqual(row_long["ensemble_r"], "")
            self.assertEqual(row_long["long_r"], "")
            self.assertTrue(math.isfinite(float(row_long["mean_seed_rmse"])))
            self.assertEqual(row_long["selected"], "false")

            # verify_selection also accepts and matches exact CSV bytes with empty r fields
            verified = ocean_select.verify_selection(root)
            self.assertEqual(verified["selection"], sel)

            # Direct pearson_r_cells default still raises on constant cell
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.pearson_r_cells(
                    np.mean(a_preds[:, 2, 1], axis=0),
                    self.truth,
                )

        # Selected checkpoint with constant long-lead cell blocks sign-off
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            a_preds = _make_uniform_model_preds(self.good, self.worst, best_e=0, best_s=0)
            a_preds[:, 0, 0, :, 4, 15] = np.float32(0.0)
            _write_model_artifacts(root, "A", a_preds, self.truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

    def test_nondyadic_constant_cell_0_1_treated_as_undefined(self) -> None:
        # Non-dyadic 0.1 can produce 1-ULP mean rounding in float64 across 23 years.
        const_val = np.float64(0.1)
        pred_f64 = self.good.astype(np.float64).copy()
        pred_f64[:, 2, 3] = const_val
        with self.assertRaises(ocean_select.ValidationError):
            ocean_select.pearson_r_cells(pred_f64, self.truth.astype(np.float64))
        r_allow = ocean_select.pearson_r_cells(
            pred_f64, self.truth.astype(np.float64), allow_undefined=True
        )
        self.assertTrue(math.isnan(float(r_allow[2, 3])))
        self.assertTrue(bool(np.all(np.isfinite(r_allow[:, 11:22]))))

        # Truth constant 0.1 must fail even with allow_undefined=True.
        flat_truth = self.truth.astype(np.float64).copy()
        flat_truth[:, 1, 14] = const_val
        with self.assertRaises(ocean_select.ValidationError):
            ocean_select.pearson_r_cells(
                self.good.astype(np.float64), flat_truth, allow_undefined=True
            )

        # Unselected checkpoint with constant 0.1 leaves CSV r blank; selected blocks sign-off.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            a_preds = _make_uniform_model_preds(self.good, self.worst, best_e=0, best_s=0)
            a_preds[:, 1, 0, :, 2, 3] = np.float32(0.1)
            a_preds[:, 2, 1, :, 4, 15] = np.float32(0.1)
            _write_model_artifacts(root, "A", a_preds, self.truth)
            code, sel = ocean_select.select_run(root)
            self.assertEqual(code, 0)
            self.assertTrue(math.isfinite(sel["chosen"]["A"]["ensemble_r"]))
            rows = list(csv.DictReader(io.StringIO((root / "dev_summary.csv").read_text(encoding="utf-8"))))
            row_short = [
                r for r in rows if r["model"] == "A" and r["epoch"] == "8" and r["step"] == "0"
            ][0]
            row_long = [
                r for r in rows if r["model"] == "A" and r["epoch"] == "12" and r["step"] == "24"
            ][0]
            self.assertEqual(row_short["ensemble_r"], "")
            self.assertTrue(math.isfinite(float(row_short["long_r"])))
            self.assertEqual(row_long["ensemble_r"], "")
            self.assertEqual(row_long["long_r"], "")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root)
            a_preds = _make_uniform_model_preds(self.good, self.worst, best_e=0, best_s=0)
            a_preds[:, 0, 0, :, 2, 3] = np.float32(0.1)
            _write_model_artifacts(root, "A", a_preds, self.truth)
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.select_run(root)

    def test_verify_selection_readonly_catches_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=False)
            code, sel = ocean_select.select_run(root)
            self.assertEqual(code, 0)

            sel_path = root / "selection.json"
            csv_path = root / "dev_summary.csv"
            orig_sel_bytes = sel_path.read_bytes()
            orig_csv_bytes = csv_path.read_bytes()

            before_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
            verified = ocean_select.verify_selection(root)
            after_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
            self.assertEqual(before_files, after_files)
            self.assertEqual(verified["selection"], sel)

            # Tampered primary
            bad_primary = json.loads(orig_sel_bytes.decode("utf-8"))
            bad_primary["primary"] = "C"
            sel_path.write_text(json.dumps(bad_primary, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.verify_selection(root)
            self.assertEqual(csv_path.read_bytes(), orig_csv_bytes)

            # Tampered static_required
            bad_static = json.loads(orig_sel_bytes.decode("utf-8"))
            bad_static["static_required"] = True
            sel_path.write_text(json.dumps(bad_static, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.verify_selection(root)

            # Tampered chosen epoch
            bad_chosen = json.loads(orig_sel_bytes.decode("utf-8"))
            bad_chosen["chosen"]["A"]["epoch"] = 8
            sel_path.write_text(json.dumps(bad_chosen, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.verify_selection(root)

            # Restore selection.json and tamper dev_summary.csv
            sel_path.write_bytes(orig_sel_bytes)
            csv_path.write_bytes(orig_csv_bytes + b"\n")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.verify_selection(root)

            # Strict type check on selection.json["digests"]["data"] (float 276.0 != int 276)
            csv_path.write_bytes(orig_csv_bytes)
            bad_float_count = json.loads(orig_sel_bytes.decode("utf-8"))
            bad_float_count["digests"]["data"]["issue_counts"]["soda_dev_val"] = 276.0
            sel_path.write_text(json.dumps(bad_float_count, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.verify_selection(root)

            bad_float_shape = json.loads(orig_sel_bytes.decode("utf-8"))
            bad_float_shape["digests"]["data"]["archives"]["SODA"]["arrays"]["lat"]["shape"] = [24.0]
            sel_path.write_text(json.dumps(bad_float_shape, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(ocean_select.ValidationError):
                ocean_select.verify_selection(root)

    def test_corrupted_partial_s_fails_instead_of_returning_3(self) -> None:
        """Tampered, partial, or unexpected dev/S entries must exit 1 rather than 3."""
        s_preds = _make_uniform_model_preds(self.good, self.worst)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=True)
            _write_model_artifacts(root, "S", s_preds, self.truth, seeds=(43,))
            (root / "dev" / "S" / "43" / "pre08.pt").write_bytes(b"corrupted-checkpoint")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code = ocean_select.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertFalse((root / "need_static.json").exists())
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=True)
            s42 = root / "dev" / "S" / "42"
            s42.mkdir(parents=True, exist_ok=True)
            np.savez(s42 / "dev.npz", pred=s_preds[0], truth=self.truth)

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code = ocean_select.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertFalse((root / "need_static.json").exists())
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=True)
            s42 = root / "dev" / "S" / "42"
            s42.mkdir(parents=True, exist_ok=True)
            (s42 / "failed.json").write_text('{"error": "oom"}\n', encoding="utf-8")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code = ocean_select.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertFalse((root / "need_static.json").exists())
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=True)
            s_root = root / "dev" / "S"
            s_root.mkdir(parents=True, exist_ok=True)
            (s_root / "42").write_text("not a directory", encoding="utf-8")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code = ocean_select.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertFalse((root / "need_static.json").exists())
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=True)
            (root / "dev" / "S" / "99").mkdir(parents=True, exist_ok=True)

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code = ocean_select.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertFalse((root / "need_static.json").exists())
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_run(root, trigger_static=True)
            s42 = root / "dev" / "S" / "42"
            s42.mkdir(parents=True, exist_ok=True)
            (s42 / "done.json").write_text("{corrupt json", encoding="utf-8")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code = ocean_select.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertFalse((root / "need_static.json").exists())
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "dev_summary.csv").exists())

    def test_cli_misuse_and_stdlib_select_non_collision(self) -> None:
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            with self.assertRaises(SystemExit) as cm:
                ocean_select.main(["--root", "some_run", "--data", "data"])
        self.assertNotEqual(cm.exception.code, 0)

        stderr_buf2 = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf2):
            with self.assertRaises(SystemExit) as cm2:
                ocean_select.main([])
        self.assertNotEqual(cm2.exception.code, 0)

        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "nonexistent_run"
            stderr_buf3 = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf3):
                code = ocean_select.main(["--root", str(missing_dir)])
            self.assertEqual(code, 1)

        import select as stdlib_select

        self.assertTrue(callable(stdlib_select.select))
        self.assertIsNot(stdlib_select, ocean_select)

        source_path = Path(ocean_select.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                for alias in node.names:
                    imported.add(f"{node.module}.{alias.name}")
        for forbidden in ("torch", "select", "ocean.data", "ocean.models"):
            self.assertNotIn(forbidden, imported)


if __name__ == "__main__":
    unittest.main()
