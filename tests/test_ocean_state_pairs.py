"""Synthetic unit tests for scripts.ocean_state_pairs (no real data, no PyTorch)."""

from __future__ import annotations

import ast
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

from ocean import analogs
from scripts import ocean_state_pairs as osp

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from scipy.io import netcdf_file
except ImportError:
    netcdf_file = None  # type: ignore[assignment]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_csv_dicts(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    header = rows[0]
    return header, [dict(zip(header, row)) for row in rows[1:]]


def _make_shared_meta() -> Dict[str, Any]:
    return {
        "wet_mask_sha256": "a" * 64,
        "grid": [24, 72],
        "truth_sha256": "b" * 64,
        "archive_name": "GODAS",
    }


def _make_valid_audit(
    pred_sha: str,
    neural_models: Sequence[str],
    *,
    include_s: bool = False,
) -> Dict[str, Any]:
    n_states = len(neural_models) * len(analogs.SEEDS)
    return {
        "schema_version": 1,
        "reviews": {
            "selection_passed": True,
            "final_passed": True,
            "scores_pass": True,
            "physics_pass": True,
        },
        "primary": "B",
        "static_required": include_s,
        "models": list(neural_models),
        "models_scored": list(neural_models) + [analogs.HAM_MODEL],
        "seeds": list(analogs.SEEDS),
        "advance_authorized": False,
        "max_errors": {
            "replay_max_abs_err": 1e-6,
            "scores_nonfinite_error": False,
            "physics_nonfinite_error": False,
        },
        "replay": {
            "refit_states_verified": n_states,
            "model_seed_states_replayed": n_states,
            "tolerance": 1e-4,
        },
        "checks_counts": {
            "scores_total": 10,
            "scores_passed": 10,
            "scores_failed": 0,
            "physics_total": 5,
            "physics_passed": 5,
            "physics_failed": 0,
            "physical_artifacts_verified": n_states,
        },
        "artifact_digests": {
            "predictions_sha256": pred_sha,
            "truth_sha256": "f" * 64,
        },
    }


def _build_synthetic_run(
    run_root: Path,
    *,
    s0: Any,
    h: Any,
    truth: Any,
    ham: Any,
    neural_preds: Mapping[str, Any],
    include_s: bool = False,
    audit_override: Optional[Mapping[str, Any]] = None,
    raw_audit_text: Optional[str] = None,
    phys_dtype: Any = None,
    pred_dtype: Any = None,
) -> Tuple[Path, str]:
    assert np is not None
    neural_models = ("A", "B", "C", "Hu", "S") if include_s else ("A", "B", "C", "Hu")
    p_dt = np.float32 if pred_dtype is None else pred_dtype
    ph_dt = np.float32 if phys_dtype is None else phys_dtype

    eval_dir = run_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pred_arrays: Dict[str, Any] = {
        "truth": np.ascontiguousarray(truth, dtype=p_dt),
        "Ham": np.ascontiguousarray(ham, dtype=p_dt),
    }
    for m in neural_models:
        pred_arrays[m] = np.ascontiguousarray(neural_preds[m], dtype=p_dt)
    pred_path = eval_dir / "predictions.npz"
    np.savez(pred_path, **pred_arrays)
    pred_sha = _sha256_file(pred_path)

    _write_json(
        eval_dir / "summary.json",
        {
            "predictions_path": "eval/predictions.npz",
            "predictions_sha256": pred_sha,
            "static_required": include_s,
            "models": list(neural_models),
            "seeds": list(analogs.SEEDS),
        },
    )

    shared_meta = _make_shared_meta()
    phys_dir = run_root / "physical"
    for m in neural_models:
        m_dir = phys_dir / m
        m_dir.mkdir(parents=True, exist_ok=True)
        for s_idx, seed in enumerate(analogs.SEEDS):
            npz_path = m_dir / f"{seed}.npz"
            np.savez(
                npz_path,
                S0=np.ascontiguousarray(s0, dtype=ph_dt),
                H=np.ascontiguousarray(h, dtype=ph_dt),
                truth=np.ascontiguousarray(truth, dtype=ph_dt),
                base=np.ascontiguousarray(neural_preds[m][s_idx], dtype=ph_dt),
            )
            meta = dict(shared_meta)
            meta["model"] = m
            meta["seed"] = seed
            meta["sha256"] = _sha256_file(npz_path)
            _write_json(m_dir / f"{seed}.json", meta)

    audit_path = run_root / "metadata" / "audit.json"
    if raw_audit_text is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(raw_audit_text, encoding="utf-8")
    else:
        payload = (
            dict(audit_override)
            if audit_override is not None
            else _make_valid_audit(pred_sha, neural_models, include_s=include_s)
        )
        _write_json(audit_path, payload)

    return run_root, pred_sha


def _write_synthetic_soda_nc(
    data_dir: Path,
    *,
    s0_month: Any,
    h_month: Any,
    labels: Any,
) -> None:
    assert np is not None and netcdf_file is not None
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = 100
    n_months = 12 * rows + 24
    lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
    lon = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
    in_lev = np.arange(1.0, 37.0, 1.0, dtype=np.float64)
    lb_lev = np.arange(1.0, 13.0, 1.0, dtype=np.float64)

    fields = np.zeros((n_months, 2, 24, 72), dtype=np.float32)
    s0_box = (
        (lat[:, None] >= -5.0)
        & (lat[:, None] <= 5.0)
        & (lon[None, :] >= 190.0)
        & (lon[None, :] <= 240.0)
    )
    h_box = (
        (lat[:, None] >= -5.0)
        & (lat[:, None] <= 5.0)
        & (lon[None, :] >= 120.0)
        & (lon[None, :] <= 280.0)
    )
    ind_box = (
        (lat[:, None] >= -20.0)
        & (lat[:, None] <= 20.0)
        & (lon[None, :] >= 40.0)
        & (lon[None, :] <= 110.0)
    )
    atl_box = (
        (lat[:, None] >= -20.0)
        & (lat[:, None] <= 20.0)
        & (lon[None, :] >= 305.0)
        & (lon[None, :] <= 345.0)
    )
    # Ensure all four boxes have wet cells in the first 12 months.
    fields[:12, 0, ind_box] = np.float32(0.125)
    fields[:12, 1, ind_box] = np.float32(-0.125)
    fields[:12, 0, atl_box] = np.float32(0.25)
    fields[:12, 1, atl_box] = np.float32(-0.25)
    for t in range(n_months):
        fields[t, 0, s0_box] = np.float32(s0_month[t])
        fields[t, 1, h_box] = np.float32(h_month[t])

    in_path = data_dir / "SODA.input.36mon.1871_1970.nc"
    nc = netcdf_file(str(in_path), "w")
    try:
        nc.createDimension("row", rows)
        nc.createDimension("lev", 36)
        nc.createDimension("lat", 24)
        nc.createDimension("lon", 72)
        v_lev = nc.createVariable("lev", "d", ("lev",))
        v_lev[:] = in_lev
        v_lat = nc.createVariable("lat", "f", ("lat",))
        v_lat[:] = lat
        v_lon = nc.createVariable("lon", "f", ("lon",))
        v_lon[:] = lon
        v_sst = nc.createVariable("sst", "f", ("row", "lev", "lat", "lon"))
        v_t300 = nc.createVariable("t300", "f", ("row", "lev", "lat", "lon"))
        for r in range(rows):
            sl = slice(12 * r, 12 * r + 36)
            v_sst[r] = fields[sl, 0]
            v_t300[r] = fields[sl, 1]
    finally:
        nc.close()

    lb_path = data_dir / "SODA.label.12mon.1873_1972.nc"
    nc_l = netcdf_file(str(lb_path), "w")
    try:
        nc_l.createDimension("row", rows)
        nc_l.createDimension("lev", 12)
        nc_l.createDimension("lat", 1)
        nc_l.createDimension("lon", 1)
        v_llev = nc_l.createVariable("lev", "d", ("lev",))
        v_llev[:] = lb_lev
        v_pr = nc_l.createVariable("pr", "f", ("row", "lev", "lat", "lon"))
        v_pr[:, :, 0, 0] = np.ascontiguousarray(labels, dtype=np.float32)
    finally:
        nc_l.close()


def _brute_force_weighted_band_eval(
    s0: Any,
    h: Any,
    truth: Any,
    pred_b: Optional[Any],
    year_weights: Sequence[int],
    lead_start: int,
    lead_end: int,
) -> Dict[str, Any]:
    """Independent nested-loop float64 reference for arbitrary year multiplicities."""
    n_years = int(s0.shape[0])
    n_warm_cells = 0
    n_cold_cells = 0
    n_common_cells = 0
    n_warm_pairs = 0
    n_cold_pairs = 0

    cell_w_s0: List[float] = []
    cell_w_h: List[float] = []
    cell_w_t: List[float] = []
    cell_w_b: List[float] = []
    cell_c_s0: List[float] = []
    cell_c_h: List[float] = []
    cell_c_t: List[float] = []
    cell_c_b: List[float] = []

    for k in range(12):
        for lead in range(lead_start, lead_end + 1):
            l_idx = lead - 2
            ws0 = wh = wt = wb = w_den = 0.0
            cs0 = ch = ct = cb = c_den = 0.0
            raw_nw = raw_nc = 0
            for i in range(n_years):
                for j in range(i + 1, n_years):
                    s0_i = float(s0[i, k, l_idx])
                    s0_j = float(s0[j, k, l_idx])
                    h_i = float(h[i, k, l_idx])
                    h_j = float(h[j, k, l_idx])
                    if abs(s0_i - s0_j) > 0.25 or abs(h_i - h_j) < 0.2:
                        continue
                    w = float(year_weights[i] * year_weights[j])
                    hi, lo = (i, j) if h_i > h_j else (j, i)
                    ds0 = float(s0[hi, k, l_idx]) - float(s0[lo, k, l_idx])
                    dh = float(h[hi, k, l_idx]) - float(h[lo, k, l_idx])
                    dt = float(truth[hi, k, l_idx]) - float(truth[lo, k, l_idx])
                    db = (
                        0.0
                        if pred_b is None
                        else float(pred_b[hi, k, l_idx]) - float(pred_b[lo, k, l_idx])
                    )
                    if s0_i >= 0.5 and s0_j >= 0.5:
                        raw_nw += 1
                        if w > 0.0:
                            w_den += w
                            ws0 += w * ds0
                            wh += w * dh
                            wt += w * dt
                            wb += w * db
                    if s0_i <= -0.5 and s0_j <= -0.5:
                        raw_nc += 1
                        if w > 0.0:
                            c_den += w
                            cs0 += w * ds0
                            ch += w * dh
                            ct += w * dt
                            cb += w * db
            if w_den > 0.0:
                n_warm_cells += 1
            if c_den > 0.0:
                n_cold_cells += 1
            if w_den > 0.0 and c_den > 0.0:
                n_common_cells += 1
                n_warm_pairs += raw_nw
                n_cold_pairs += raw_nc
                cell_w_s0.append(ws0 / w_den)
                cell_w_h.append(wh / w_den)
                cell_w_t.append(wt / w_den)
                cell_c_s0.append(cs0 / c_den)
                cell_c_h.append(ch / c_den)
                cell_c_t.append(ct / c_den)
                if pred_b is not None:
                    cell_w_b.append(wb / w_den)
                    cell_c_b.append(cb / c_den)

    out: Dict[str, Any] = {
        "n_warm_cells": n_warm_cells,
        "n_cold_cells": n_cold_cells,
        "n_common_cells": n_common_cells,
        "n_warm_pairs": n_warm_pairs,
        "n_cold_pairs": n_cold_pairs,
    }
    if n_common_cells == 0:
        for col in (
            "warm_s0",
            "warm_h",
            "warm_truth",
            "warm_b",
            "cold_s0",
            "cold_h",
            "cold_truth",
            "cold_b",
            "cmw_s0",
            "cmw_h",
            "cmw_truth",
            "cmw_b",
            "cmw_b_minus_truth",
        ):
            out[col] = None
        return out

    inv_c = 1.0 / float(n_common_cells)
    warm_s0 = sum(cell_w_s0) * inv_c
    warm_h = sum(cell_w_h) * inv_c
    warm_t = sum(cell_w_t) * inv_c
    cold_s0 = sum(cell_c_s0) * inv_c
    cold_h = sum(cell_c_h) * inv_c
    cold_t = sum(cell_c_t) * inv_c
    out.update(
        {
            "warm_s0": warm_s0,
            "warm_h": warm_h,
            "warm_truth": warm_t,
            "cold_s0": cold_s0,
            "cold_h": cold_h,
            "cold_truth": cold_t,
            "cmw_s0": cold_s0 - warm_s0,
            "cmw_h": cold_h - warm_h,
            "cmw_truth": cold_t - warm_t,
        }
    )
    if pred_b is None:
        out["warm_b"] = None
        out["cold_b"] = None
        out["cmw_b"] = None
        out["cmw_b_minus_truth"] = None
    else:
        warm_b = sum(cell_w_b) * inv_c
        cold_b = sum(cell_c_b) * inv_c
        cmw_b = cold_b - warm_b
        out["warm_b"] = warm_b
        out["cold_b"] = cold_b
        out["cmw_b"] = cmw_b
        out["cmw_b_minus_truth"] = cmw_b - (cold_t - warm_t)
    return out


def _assert_no_leaked_paths_or_yearly_data(
    tc: unittest.TestCase,
    out_dir: Path,
    sensitive_dirs: Sequence[Path],
) -> None:
    expected = {"points.csv", "stability.csv"}
    tc.assertEqual({p.name for p in out_dir.iterdir()}, expected)
    forbidden_tokens: List[str] = ["\\", ":/", "/home/", "/Users/", "/tmp/"]
    for d in sensitive_dirs:
        forbidden_tokens.extend([str(d), str(d.resolve()), d.as_posix()])
    forbidden_cols = {
        "year",
        "year_i",
        "year_j",
        "idx_i",
        "idx_j",
        "pair_id",
        "pair_index",
        "weight",
        "weights",
        "hi",
        "lo",
        "path",
        "root",
    }
    for fname in sorted(expected):
        text = (out_dir / fname).read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            if len(tok) >= 2:
                tc.assertNotIn(tok, text, msg=f"Leaked {tok!r} in {fname}")
        header, _ = _read_csv_dicts(out_dir / fname)
        for col in header:
            tc.assertNotIn(col.lower(), forbidden_cols)
            tc.assertFalse(col.lower().startswith("year_"))


def _isolated_cube(n_years: int, dtype: Any = None) -> Any:
    assert np is not None
    dt = np.float64 if dtype is None else dtype
    col = (dt(100.0) + dt(10.0) * np.arange(n_years, dtype=dt)).reshape(
        n_years, 1, 1
    )
    return np.broadcast_to(col, (n_years, 12, 22)).copy()


class TestStatePairsStdlibOnly(unittest.TestCase):
    """Pure-Python tests that run even when NumPy/SciPy are unavailable."""

    def test_ast_python39_and_numpy121_and_lazy_imports(self) -> None:
        source_path = Path(osp.__file__).resolve()
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        has_future = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body
        )
        self.assertTrue(has_future)

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, ("numpy", "scipy", "torch"))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn(
                    node.module,
                    ("numpy", "scipy", "ocean.data", "ocean.perturb", "torch"),
                )
                if node.module == "ocean":
                    for alias in node.names:
                        self.assertIn(alias.name, ("analogs", "release"))

        for node in ast.walk(tree):
            self.assertNotEqual(type(node).__name__, "Match")
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "zip":
                    for kw in node.keywords:
                        self.assertNotEqual(kw.arg, "strict")
                if isinstance(node.func, ast.Name) and node.func.id in (
                    "isinstance",
                    "issubclass",
                ):
                    if len(node.args) >= 2:
                        self.assertFalse(
                            isinstance(node.args[1], ast.BinOp)
                            and isinstance(node.args[1].op, ast.BitOr)
                        )
                if isinstance(node.func, ast.Attribute) and node.func.attr == "percentile":
                    for kw in node.keywords:
                        self.assertNotEqual(kw.arg, "method")

    def test_importable_without_numpy_or_scipy(self) -> None:
        script_path = Path(osp.__file__).resolve()
        blocked = {
            "numpy": None,
            "scipy": None,
            "scipy.io": None,
            "ocean.data": None,
            "ocean.perturb": None,
        }
        mod_name = "_ocean_state_pairs_no_numpy_test"
        ocean_pkg = sys.modules.get("ocean")
        saved_mods = {
            name: sys.modules.pop(name, None)
            for name in ("ocean.analogs", "ocean.release")
        }
        saved_attrs: Dict[str, Tuple[bool, Any]] = {}
        if ocean_pkg is not None:
            for attr in ("analogs", "release"):
                if hasattr(ocean_pkg, attr):
                    saved_attrs[attr] = (True, getattr(ocean_pkg, attr))
                    delattr(ocean_pkg, attr)
                else:
                    saved_attrs[attr] = (False, None)
        try:
            with mock.patch.dict(sys.modules, blocked):
                spec = importlib.util.spec_from_file_location(mod_name, script_path)
                self.assertIsNotNone(spec)
                assert spec is not None and spec.loader is not None
                fresh = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = fresh
                try:
                    spec.loader.exec_module(fresh)
                finally:
                    sys.modules.pop(mod_name, None)
                self.assertEqual(fresh.OUTPUT_FILENAMES, ("points.csv", "stability.csv"))
                self.assertEqual(len(fresh.STABILITY_METRICS), 7)
                self.assertEqual(fresh.PRIMARY_MODEL, "B")
                self.assertEqual(
                    fresh._render_csv_bytes(("a", "b", "c"), [{"a": None, "b": -0.0, "c": 7}]),
                    b"a,b,c\n,0.0,7\n",
                )
        finally:
            for name, mod in saved_mods.items():
                if mod is not None:
                    sys.modules[name] = mod
                else:
                    sys.modules.pop(name, None)
            if ocean_pkg is not None:
                for attr, (had_attr, val) in saved_attrs.items():
                    if had_attr:
                        setattr(ocean_pkg, attr, val)
                    elif hasattr(ocean_pkg, attr):
                        delattr(ocean_pkg, attr)

    def test_cli_parser_and_non_overwrite_guard(self) -> None:
        for bad_argv in (
            [],
            ["--root", "r", "--data", "d"],
            ["--root", "r", "--data", "d", "--out", "o", "--n-draws", "0"],
            ["--root", "r", "--data", "d", "--out", "o", "--batch-size", "0"],
            ["--root", "r", "--data", "d", "--out", "o", "--boot-seed", "-1"],
            ["--root", "r", "--data", "d", "--out", "o", "--base-tol", "-1"],
            ["--root", "r", "--data", "d", "--out", "o", "--base-tol", "nan"],
        ):
            with self.subTest(argv=bad_argv):
                buf = io.StringIO()
                with contextlib.redirect_stderr(buf):
                    with self.assertRaises(SystemExit) as cm:
                        osp.main(bad_argv)
                self.assertEqual(cm.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            existing_dir = base / "existing_dir"
            existing_dir.mkdir()
            with self.assertRaises(analogs.AnalogError):
                osp.run_state_pairs(base, base, existing_dir)

            existing_file = base / "existing_file"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(analogs.AnalogError):
                osp.run_state_pairs(base, base, existing_file)

            fake_link = base / "symlink_out"
            orig_is_symlink = Path.is_symlink
            with mock.patch.object(
                Path,
                "is_symlink",
                lambda self: True if self == fake_link else orig_is_symlink(self),
            ):
                with self.assertRaises(analogs.AnalogError):
                    osp.run_state_pairs(base, base, fake_link)

    def test_audit_validation_strict_rejections(self) -> None:
        pred_sha = "a" * 64
        models = ("A", "B", "C", "Hu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            meta = root / "metadata"
            meta.mkdir(parents=True)

            valid = _make_valid_audit(pred_sha, models, include_s=False)
            _write_json(meta / "audit.json", valid)
            osp._validate_audit(root, models, pred_sha)

            # Mutated cases that must all be rejected
            mutations: List[Tuple[str, Any]] = []
            for field, bad_val in (
                ("primary", "A"),
                ("static_required", True),
                ("static_required", 0),
                ("models", ["A", "B", "C"]),
                ("models", ["A", "C", "Hu"]),
                ("seeds", [42, 43, 44, 45, True]),
                ("seeds", [42, 43, 44, 45, 47]),
                ("schema_version", 2),
                ("advance_authorized", True),
            ):
                m = json.loads(json.dumps(valid))
                m[field] = bad_val
                mutations.append((f"{field}={bad_val!r}", m))

            for rkey in ("selection_passed", "final_passed", "scores_pass", "physics_pass"):
                m = json.loads(json.dumps(valid))
                m["reviews"][rkey] = False
                mutations.append((f"reviews.{rkey}=False", m))
                m2 = json.loads(json.dumps(valid))
                m2["reviews"][rkey] = 1
                mutations.append((f"reviews.{rkey}=1", m2))

            for rkey, bad_val in (
                ("refit_states_verified", 19),
                ("model_seed_states_replayed", 21),
                ("refit_states_verified", True),
                ("tolerance", 0.0),
                ("tolerance", -1e-4),
            ):
                m = json.loads(json.dumps(valid))
                m["replay"][rkey] = bad_val
                mutations.append((f"replay.{rkey}={bad_val!r}", m))

            for mkey, bad_val in (
                ("replay_max_abs_err", 1.1e-4),
                ("replay_max_abs_err", -1e-6),
                ("scores_nonfinite_error", True),
                ("scores_nonfinite_error", 0),
                ("physics_nonfinite_error", True),
            ):
                m = json.loads(json.dumps(valid))
                m["max_errors"][mkey] = bad_val
                mutations.append((f"max_errors.{mkey}={bad_val!r}", m))

            bad_sha = json.loads(json.dumps(valid))
            bad_sha["artifact_digests"]["predictions_sha256"] = "b" * 64
            mutations.append(("wrong_predictions_sha256", bad_sha))

            bad_tsha = json.loads(json.dumps(valid))
            bad_tsha["artifact_digests"]["truth_sha256"] = "not-a-sha"
            mutations.append(("bad_truth_sha256", bad_tsha))

            bad_ms = json.loads(json.dumps(valid))
            bad_ms["models_scored"] = ["A", "B", "C", "Hu"]
            mutations.append(("bad_models_scored", bad_ms))

            for ckey, bad_val in (
                ("scores_failed", 1),
                ("scores_failed", False),
                ("physics_failed", 1),
                ("scores_passed", 9),
                ("scores_total", 0),
                ("physics_passed", 4),
                ("physics_total", True),
                ("physical_artifacts_verified", 19),
            ):
                m = json.loads(json.dumps(valid))
                m["checks_counts"][ckey] = bad_val
                mutations.append((f"checks_counts.{ckey}={bad_val!r}", m))

            for label, payload in mutations:
                with self.subTest(case=label):
                    _write_json(meta / "audit.json", payload)
                    with self.assertRaises(analogs.AnalogError):
                        osp._validate_audit(root, models, pred_sha)

            for raw_bad in ('{"primary": "B", "x": NaN}', '{"primary": "B", "primary": "B"}'):
                with self.subTest(raw=raw_bad):
                    (meta / "audit.json").write_text(raw_bad, encoding="utf-8")
                    with self.assertRaises(analogs.AnalogError):
                        osp._validate_audit(root, models, pred_sha)

            # Reject symlinked audit.json
            _write_json(meta / "audit.json", valid)
            audit_path = meta / "audit.json"
            orig_is_symlink = Path.is_symlink
            with mock.patch.object(
                Path,
                "is_symlink",
                lambda self: True if self == audit_path else orig_is_symlink(self),
            ):
                with self.assertRaises(analogs.AnalogError):
                    osp._validate_audit(root, models, pred_sha)

            # Reject error message leaking absolute paths
            secret_root = Path(tmp) / "secret_dir_name"
            sanitized = osp.release._sanitize_error(
                f"Failed at {secret_root / 'eval'}", sensitive_paths=(secret_root,)
            )
            self.assertNotIn("secret_dir_name", sanitized)
            self.assertIn("<path>", sanitized)


@unittest.skipIf(np is None, "numpy not installed")
class TestStatePairsNumeric(unittest.TestCase):
    """NumPy unit tests against independent brute-force float64 oracles."""

    def test_validate_cube_rejects_bool_and_non_numeric(self) -> None:
        shape = (2, 12, 22)
        for bad_dtype in (np.bool_, np.complex128, np.object_, "<U4"):
            with self.subTest(dtype=bad_dtype):
                arr = np.zeros(shape, dtype=bad_dtype)
                with self.assertRaises(analogs.AnalogError):
                    osp._validate_cube(arr, shape, "bad")
        for ok_dtype in (np.float32, np.float64, np.int64):
            out = osp._validate_cube(np.ones(shape, dtype=ok_dtype), shape, "ok")
            self.assertEqual(out.dtype, np.float64)

    def test_threshold_boundaries_orientation_and_common_cell_filtering(self) -> None:
        n_years = 8
        s0 = _isolated_cube(n_years, np.float64)
        h = np.zeros((n_years, 12, 22), dtype=np.float64)
        truth = np.zeros((n_years, 12, 22), dtype=np.float64)
        pred_b = np.zeros((n_years, 12, 22), dtype=np.float64)

        # Cell (k=0, l=0, lead=2): common cell hitting exact boundaries on both warm and cold.
        # Warm pair (0,1): |dS0|=0.25, |dH|=0.20, S0>=0.5, hi=1 (smaller S0) -> dS0 = -0.25
        s0[0, 0, 0], s0[1, 0, 0] = 0.75, 0.50
        h[0, 0, 0], h[1, 0, 0] = 0.0, 0.2
        truth[0, 0, 0], truth[1, 0, 0] = 1.0, 2.0  # dT = +1.0
        pred_b[0, 0, 0], pred_b[1, 0, 0] = 0.5, 1.25  # dB = +0.75
        # Cold pair (2,3): |dS0|=0.25, |dH|=0.20, S0<=-0.5, hi=2 (larger S0) -> dS0 = +0.25
        s0[2, 0, 0], s0[3, 0, 0] = -0.50, -0.75
        h[2, 0, 0], h[3, 0, 0] = 0.2, 0.0
        truth[2, 0, 0], truth[3, 0, 0] = 3.0, 0.5  # dT = +2.5
        pred_b[2, 0, 0], pred_b[3, 0, 0] = 4.0, 1.0  # dB = +3.0

        # Cell (k=1, l=0): warm-only -> excluded from common cells and pair counts!
        s0[0, 1, 0], s0[1, 1, 0] = 0.60, 0.60
        h[0, 1, 0], h[1, 1, 0] = 0.0, 1.0
        truth[0, 1, 0], truth[1, 1, 0] = 0.0, 99.0

        # Cell (k=2, l=0): cold-only -> excluded from common cells and pair counts!
        s0[0, 2, 0], s0[1, 2, 0] = -0.60, -0.60
        h[0, 2, 0], h[1, 2, 0] = 0.0, 1.0
        truth[0, 2, 0], truth[1, 2, 0] = 0.0, -99.0

        # Cells (k=3..6, l=0): 4 separate cells each with 1 pair (years 0,1) strictly
        # outside boundaries (nextafter), avoiding unintended cross-pairs in one cell.
        s0[0, 3, 0], s0[1, 3, 0] = 0.50, np.nextafter(0.75, 1.0)
        h[0, 3, 0], h[1, 3, 0] = 0.0, 0.5
        s0[0, 4, 0], s0[1, 4, 0] = -0.50, -0.50
        h[0, 4, 0], h[1, 4, 0] = 0.0, np.nextafter(0.2, 0.0)
        s0[0, 5, 0], s0[1, 5, 0] = np.nextafter(0.5, 0.0), 0.60
        h[0, 5, 0], h[1, 5, 0] = 0.0, 0.5
        s0[0, 6, 0], s0[1, 6, 0] = np.nextafter(-0.5, 0.0), -0.60
        h[0, 6, 0], h[1, 6, 0] = 0.0, 0.5

        godas_rows = {
            r["band"]: r
            for r in osp.compute_point_rows("GODAS", s0, h, truth, pred_b=pred_b)
        }
        r26 = godas_rows["2-6"]
        self.assertEqual(r26["n_warm_cells"], 2)
        self.assertEqual(r26["n_cold_cells"], 2)
        self.assertEqual(r26["n_common_cells"], 1)
        self.assertEqual(r26["n_warm_pairs"], 1)
        self.assertEqual(r26["n_cold_pairs"], 1)
        self.assertEqual(r26["warm_s0"], -0.25)
        self.assertEqual(r26["cold_s0"], 0.25)
        self.assertEqual(r26["cmw_s0"], 0.5)
        self.assertAlmostEqual(r26["warm_h"], 0.2, places=15)
        self.assertAlmostEqual(r26["cold_h"], 0.2, places=15)
        self.assertEqual(r26["warm_truth"], 1.0)
        self.assertEqual(r26["cold_truth"], 2.5)
        self.assertEqual(r26["cmw_truth"], 1.5)
        self.assertEqual(r26["warm_b"], 0.75)
        self.assertEqual(r26["cold_b"], 3.0)
        self.assertEqual(r26["cmw_b"], 2.25)
        self.assertEqual(r26["cmw_b_minus_truth"], 0.75)

        # Completely empty common-cell band (7-12) -> None (emitted as "") and 0 pairs
        r712 = godas_rows["7-12"]
        self.assertEqual(r712["n_common_cells"], 0)
        self.assertEqual(r712["n_warm_pairs"], 0)
        self.assertEqual(r712["n_cold_pairs"], 0)
        self.assertIsNone(r712["cmw_truth"])
        self.assertIsNone(r712["cmw_b"])

        # SODA mode leaves all B columns None
        soda_rows = {
            r["band"]: r
            for r in osp.compute_point_rows("SODA", s0, h, truth, pred_b=None)
        }
        self.assertIsNone(soda_rows["2-6"]["warm_b"])
        self.assertIsNone(soda_rows["2-6"]["cold_b"])
        self.assertIsNone(soda_rows["2-6"]["cmw_b"])
        self.assertIsNone(soda_rows["2-6"]["cmw_b_minus_truth"])

    def test_hand_calculated_multiplicity_product_weights(self) -> None:
        # Three warm years (0,1,2) with distinct H values and two cold years (3,4).
        # With multiplicities m = [2, 1, 1, 1, 1, 0]:
        # Warm pairs: (0,1) weight=2, (0,2) weight=2, (1,2) weight=1 -> denom=5
        # Cold pair:  (3,4) weight=1 -> denom=1
        n_years = 6
        s0 = _isolated_cube(n_years, np.float64)
        h = np.zeros((n_years, 12, 22), dtype=np.float64)
        truth = np.zeros((n_years, 12, 22), dtype=np.float64)
        pred_b = np.zeros((n_years, 12, 22), dtype=np.float64)

        for y, hv, tv, bv in ((0, 0.0, 0.0, 0.0), (1, 1.0, 1.0, 2.0), (2, 2.0, 5.0, 4.0)):
            s0[y, 0, 0] = 1.0
            h[y, 0, 0] = hv
            truth[y, 0, 0] = tv
            pred_b[y, 0, 0] = bv
        for y, hv, tv, bv in ((3, 0.0, 1.0, 0.5), (4, 1.0, 4.0, 2.5)):
            s0[y, 0, 0] = -1.0
            h[y, 0, 0] = hv
            truth[y, 0, 0] = tv
            pred_b[y, 0, 0] = bv

        # Warm pair diffs (hi - lo):
        # (0,1): dT=1, dB=2 (w=2)
        # (0,2): dT=5, dB=4 (w=2)
        # (1,2): dT=4, dB=2 (w=1)
        # Weighted warm mean: dT=(2*1 + 2*5 + 1*4)/5 = 16/5 = 3.2; dB=(4 + 8 + 2)/5 = 2.8
        # Cold pair (3,4): dT=3.0, dB=2.0
        # Unweighted warm mean would be (1 + 5 + 4)/3 = 10/3 != 3.2
        pair_data = osp._build_pair_matrices(s0, h, truth, pred_b)
        band_cols = osp._band_column_indices(12, 22)
        w = np.array([[2, 1, 1, 1, 1, 0], [1, 1, 1, 0, 1, 0]], dtype=np.int64)
        metrics, counts = osp._evaluate_weighted_bands(pair_data, w, band_cols)

        # Draw 0: common cell count = 1 in 2-6 (band index 0)
        self.assertEqual(int(counts[0, 0]), 1)
        self.assertAlmostEqual(float(metrics[0, 0, 0]), 3.2, places=14)  # warm_truth
        self.assertAlmostEqual(float(metrics[1, 0, 0]), 3.0, places=14)  # cold_truth
        self.assertAlmostEqual(float(metrics[2, 0, 0]), -0.2, places=14)  # cmw_truth
        self.assertAlmostEqual(float(metrics[3, 0, 0]), 2.8, places=14)  # warm_b
        self.assertAlmostEqual(float(metrics[4, 0, 0]), 2.0, places=14)  # cold_b
        self.assertAlmostEqual(float(metrics[5, 0, 0]), -0.8, places=14)  # cmw_b
        self.assertAlmostEqual(float(metrics[6, 0, 0]), -0.6, places=14)  # cmw_b_minus_truth

        # Draw 1 drops year 3 -> 0 cold pairs -> 0 common cells -> NaN (no zero-fill!)
        self.assertEqual(int(counts[0, 1]), 0)
        self.assertTrue(bool(np.all(np.isnan(metrics[:, 0, 1]))))

    def test_brute_force_oracle_point_bootstrap_l3o_and_no_wraparound(self) -> None:
        rng = np.random.default_rng(777)
        n_years = 10
        s0 = rng.choice([-0.8, -0.6, 0.0, 0.6, 0.8], size=(n_years, 12, 22)).astype(
            np.float64
        )
        h = rng.normal(0.0, 0.8, size=(n_years, 12, 22)).astype(np.float64)
        truth = rng.normal(0.0, 1.0, size=(n_years, 12, 22)).astype(np.float64)
        pred_b = (0.5 * truth + rng.normal(0.0, 0.4, size=(n_years, 12, 22))).astype(
            np.float64
        )

        point_rows = osp.compute_point_rows("GODAS", s0, h, truth, pred_b=pred_b)
        for row in point_rows:
            ref = _brute_force_weighted_band_eval(
                s0, h, truth, pred_b, [1] * n_years, row["lead_start"], row["lead_end"]
            )
            for k in (
                "n_warm_cells",
                "n_cold_cells",
                "n_common_cells",
                "n_warm_pairs",
                "n_cold_pairs",
            ):
                self.assertEqual(row[k], ref[k])
            for k in (
                "warm_s0",
                "warm_h",
                "warm_truth",
                "warm_b",
                "cold_s0",
                "cold_h",
                "cold_truth",
                "cold_b",
                "cmw_s0",
                "cmw_h",
                "cmw_truth",
                "cmw_b",
                "cmw_b_minus_truth",
            ):
                if ref[k] is None:
                    self.assertIsNone(row[k])
                else:
                    self.assertAlmostEqual(row[k], ref[k], places=12)

        n_draws = 40
        boot_seed = 12345
        stab_a = osp.compute_godas_stability(
            s0,
            h,
            truth,
            pred_b,
            point_rows,
            n_draws=n_draws,
            batch_size=7,
            block_length=3,
            boot_seed=boot_seed,
        )
        # Batch-size invariance check (allow BLAS reduction drift in floats only)
        stab_b = osp.compute_godas_stability(
            s0,
            h,
            truth,
            pred_b,
            point_rows,
            n_draws=n_draws,
            batch_size=40,
            block_length=3,
            boot_seed=boot_seed,
        )
        text_cols = {"band", "metric"}
        count_cols = {
            "boot_n_total",
            "boot_n_valid",
            "n_cells_total",
            "point_common_cells",
            "boot_cells_min",
            "boot_cells_max",
            "l3o_n_total",
            "l3o_n_valid",
            "l3o_cells_min",
            "l3o_cells_max",
        }
        float_cols = {
            "point",
            "boot_p025",
            "boot_p975",
            "boot_cells_p025",
            "boot_cells_p50",
            "boot_cells_p975",
            "l3o_min",
            "l3o_max",
        }
        expected_cols = set(osp.STABILITY_CSV_COLUMNS)
        self.assertTrue(text_cols.isdisjoint(count_cols))
        self.assertTrue(text_cols.isdisjoint(float_cols))
        self.assertTrue(count_cols.isdisjoint(float_cols))
        self.assertEqual(text_cols | count_cols | float_cols, expected_cols)
        self.assertEqual(len(stab_a), len(stab_b))
        for row_idx, (ra, rb) in enumerate(zip(stab_a, stab_b)):
            self.assertEqual(list(ra.keys()), list(rb.keys()), msg=f"row={row_idx}")
            self.assertEqual(set(ra.keys()), expected_cols, msg=f"row={row_idx}")
            for col in text_cols:
                va, vb = ra[col], rb[col]
                self.assertIs(type(va), str, msg=f"row={row_idx}, col={col}")
                self.assertIs(type(vb), str, msg=f"row={row_idx}, col={col}")
                self.assertEqual(va, vb, msg=f"row={row_idx}, col={col}")
            for col in count_cols:
                va, vb = ra[col], rb[col]
                self.assertIs(type(va), int, msg=f"row={row_idx}, col={col}")
                self.assertIs(type(vb), int, msg=f"row={row_idx}, col={col}")
                self.assertEqual(va, vb, msg=f"row={row_idx}, col={col}")
            for col in float_cols:
                va, vb = ra[col], rb[col]
                if va is None or vb is None:
                    self.assertIsNone(va, msg=f"row={row_idx}, col={col}")
                    self.assertIsNone(vb, msg=f"row={row_idx}, col={col}")
                else:
                    self.assertIsInstance(va, float, msg=f"row={row_idx}, col={col}")
                    self.assertIsInstance(vb, float, msg=f"row={row_idx}, col={col}")
                    self.assertTrue(math.isfinite(va), msg=f"row={row_idx}, col={col}")
                    self.assertTrue(math.isfinite(vb), msg=f"row={row_idx}, col={col}")
                    self.assertAlmostEqual(
                        va, vb, delta=1e-12, msg=f"row={row_idx}, col={col}"
                    )

        # Verify against independent brute-force bootstrap + non-circular L3O
        idx = osp.make_block_bootstrap_indices(
            n_years, n_draws, block_length=3, seed=boot_seed
        )
        stab_map = {(r["band"], r["metric"]): r for r in stab_a}
        for band_name, ls, le in analogs.BANDS:
            boot_series: Dict[str, List[float]] = {
                m: [] for m in osp.STABILITY_METRICS
            }
            boot_cell_counts: List[int] = []
            for d in range(n_draws):
                mult = [int(np.sum(idx[d] == y)) for y in range(n_years)]
                ref = _brute_force_weighted_band_eval(
                    s0, h, truth, pred_b, mult, ls, le
                )
                boot_cell_counts.append(ref["n_common_cells"])
                if ref["n_common_cells"] > 0:
                    for m in osp.STABILITY_METRICS:
                        boot_series[m].append(ref[m])

            l3o_series: Dict[str, List[float]] = {
                m: [] for m in osp.STABILITY_METRICS
            }
            l3o_cell_counts: List[int] = []
            # Strictly non-circular: 0 .. n_years - 3 (8 windows for n_years=10)
            for t in range(n_years - 2):
                yw = [0 if t <= y < t + 3 else 1 for y in range(n_years)]
                ref = _brute_force_weighted_band_eval(
                    s0, h, truth, pred_b, yw, ls, le
                )
                l3o_cell_counts.append(ref["n_common_cells"])
                if ref["n_common_cells"] > 0:
                    for m in osp.STABILITY_METRICS:
                        l3o_series[m].append(ref[m])

            pct_cells = np.percentile(
                np.array(boot_cell_counts, dtype=np.float64), [2.5, 50.0, 97.5]
            )
            for m in osp.STABILITY_METRICS:
                rec = stab_map[(band_name, m)]
                self.assertEqual(rec["boot_n_total"], n_draws)
                self.assertEqual(rec["boot_n_valid"], len(boot_series[m]))
                self.assertEqual(rec["boot_cells_min"], min(boot_cell_counts))
                self.assertEqual(rec["boot_cells_max"], max(boot_cell_counts))
                self.assertAlmostEqual(
                    rec["boot_cells_p025"], float(pct_cells[0]), places=12
                )
                self.assertAlmostEqual(
                    rec["boot_cells_p50"], float(pct_cells[1]), places=12
                )
                self.assertAlmostEqual(
                    rec["boot_cells_p975"], float(pct_cells[2]), places=12
                )
                if boot_series[m]:
                    p025, p975 = np.percentile(
                        np.array(boot_series[m], dtype=np.float64), [2.5, 97.5]
                    )
                    self.assertAlmostEqual(rec["boot_p025"], float(p025), places=12)
                    self.assertAlmostEqual(rec["boot_p975"], float(p975), places=12)
                else:
                    self.assertIsNone(rec["boot_p025"])
                    self.assertIsNone(rec["boot_p975"])

                self.assertEqual(rec["l3o_n_total"], n_years - 2)
                self.assertEqual(rec["l3o_n_valid"], len(l3o_series[m]))
                self.assertEqual(rec["l3o_cells_min"], min(l3o_cell_counts))
                self.assertEqual(rec["l3o_cells_max"], max(l3o_cell_counts))
                if l3o_series[m]:
                    self.assertAlmostEqual(
                        rec["l3o_min"], min(l3o_series[m]), places=12
                    )
                    self.assertAlmostEqual(
                        rec["l3o_max"], max(l3o_series[m]), places=12
                    )
                else:
                    self.assertIsNone(rec["l3o_min"])
                    self.assertIsNone(rec["l3o_max"])

    def test_leave3out_has_no_wraparound_and_all_drop_returns_none(self) -> None:
        # Non-circular L3O windows delete [0,1,2], [1,2,3], ..., [31,32,33] -> 32 windows.
        # Verify the exact (32, 34) binary weight matrix has no wrap-around ([33,0] never co-deleted).
        w_l3o = osp.make_leave_block_out_weights(34, block_length=3)
        self.assertEqual(w_l3o.shape, (32, 34))
        for t in range(32):
            expected = np.ones(34, dtype=np.int64)
            expected[t : t + 3] = 0
            self.assertTrue(bool(np.array_equal(w_l3o[t], expected)))
        # Verify NO row deletes both year 0 and year 33 (no wrap-around)
        self.assertFalse(bool(np.any((w_l3o[:, 0] == 0) & (w_l3o[:, 33] == 0))))

        # Exact RNG match check for default_rng(20261226) on 34 years
        idx = osp.make_block_bootstrap_indices(34, 15, block_length=3, seed=20261226)
        rng_ref = np.random.default_rng(20261226)
        starts_ref = rng_ref.integers(0, 34, size=(15, 12))
        idx_ref = ((starts_ref[:, :, None] + np.arange(3, dtype=np.int64)) % 34).reshape(
            15, 36
        )[:, :34]
        self.assertTrue(bool(np.array_equal(idx, idx_ref)))

        # Completely empty band -> boot_n_valid=0, l3o_n_valid=0, None intervals (no zero-fill)
        s0 = _isolated_cube(34, np.float64)
        h = np.zeros((34, 12, 22), dtype=np.float64)
        truth = np.zeros((34, 12, 22), dtype=np.float64)
        pred_b = np.zeros((34, 12, 22), dtype=np.float64)
        points = osp.compute_point_rows("GODAS", s0, h, truth, pred_b=pred_b)
        stab = osp.compute_godas_stability(
            s0, h, truth, pred_b, points, n_draws=20, batch_size=8, boot_seed=20261226
        )
        for rec in stab:
            self.assertIsNone(rec["point"])
            self.assertEqual(rec["boot_n_valid"], 0)
            self.assertIsNone(rec["boot_p025"])
            self.assertIsNone(rec["boot_p975"])
            self.assertEqual(rec["boot_cells_min"], 0)
            self.assertEqual(rec["boot_cells_max"], 0)
            self.assertEqual(rec["l3o_n_total"], 32)
            self.assertEqual(rec["l3o_n_valid"], 0)
            self.assertIsNone(rec["l3o_min"])
            self.assertIsNone(rec["l3o_max"])


@unittest.skipIf(
    np is None or netcdf_file is None, "numpy or scipy not installed"
)
class TestStatePairsEndToEnd(unittest.TestCase):
    """End-to-end synthetic run, 5-seed ensemble-before-diff, privacy, and tamper checks."""

    def test_end_to_end_cli_outputs_ensemble_before_diff_and_rejects_tamper(
        self,
    ) -> None:
        rng = np.random.default_rng(20261226)
        s0 = _isolated_cube(34, np.float64)
        h = np.zeros((34, 12, 22), dtype=np.float64)
        truth = rng.normal(0.0, 0.5, size=(34, 12, 22)).astype(np.float32).astype(
            np.float64
        )
        ham = np.zeros((34, 12, 22), dtype=np.float32)
        neural_preds = {
            m: np.zeros((5, 34, 12, 22), dtype=np.float32)
            for m in ("A", "B", "C", "Hu")
        }

        # Construct common cell at (k=0, l=11 -> lead=13, in bands 13-18, 13-23, 2-23)
        # Warm years 0,1 with divergent seed noise whose 5-seed mean is exact!
        s0[0, 0, 11], s0[1, 0, 11] = 0.75, 0.75
        h[0, 0, 11], h[1, 0, 11] = 0.0, 0.5
        truth[0, 0, 11], truth[1, 0, 11] = 0.25, 1.25  # dT = 1.0
        for s_idx in range(5):
            neural_preds["B"][s_idx, 0, 0, 11] = np.float32(0.0 + (s_idx - 2) * 3.0)
            neural_preds["B"][s_idx, 1, 0, 11] = np.float32(2.0 + (2 - s_idx) * 1.5)
        # Cold years 2,3
        s0[2, 0, 11], s0[3, 0, 11] = -0.75, -0.75
        h[2, 0, 11], h[3, 0, 11] = 0.0, 0.75
        truth[2, 0, 11], truth[3, 0, 11] = -0.5, 2.0  # dT = 2.5
        for s_idx in range(5):
            neural_preds["B"][s_idx, 2, 0, 11] = np.float32(1.0 + (s_idx - 2) * 2.0)
            neural_preds["B"][s_idx, 3, 0, 11] = np.float32(2.5 + (s_idx - 2) * 0.5)
        # Ensure A != B so picking primary B strictly matters
        neural_preds["A"][:] = 9.0

        # Synthetic SODA (100 rows, 1224 months, exact binary values in S0/H boxes)
        s0_month = np.full(1224, 0.125, dtype=np.float32)
        h_month = np.full(1224, -0.125, dtype=np.float32)
        labels = np.zeros((100, 12), dtype=np.float32)
        # For SODA target row r (first=2 -> y=r-2), season k=0, lead=13 (l_idx=11):
        # origin = 24 + 12*r + k + 1 - lead = 12*r + 12.
        for r, s0v, hv, tv in (
            (2, 0.75, 0.0, 0.5),
            (3, 0.75, 0.5, 2.0),
            (4, -0.75, 0.25, -1.0),
            (5, -0.75, 0.75, 2.0),
        ):
            o = 24 + 12 * r + 0 + 1 - 13
            s0_month[o] = np.float32(s0v)
            h_month[o] = np.float32(hv)
            labels[r, 0] = np.float32(tv)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_root, pred_sha = _build_synthetic_run(
                base / "run",
                s0=s0.astype(np.float32),
                h=h.astype(np.float32),
                truth=truth.astype(np.float32),
                ham=ham,
                neural_preds=neural_preds,
                include_s=False,
            )
            data_dir = base / "data"
            _write_synthetic_soda_nc(
                data_dir, s0_month=s0_month, h_month=h_month, labels=labels
            )
            out_dir = base / "state"

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                rc = osp.main(
                    [
                        "--root",
                        str(run_root),
                        "--data",
                        str(data_dir),
                        "--out",
                        str(out_dir),
                        "--n-draws",
                        "50",
                        "--batch-size",
                        "17",
                    ]
                )
            self.assertEqual(rc, 0, msg=stderr_buf.getvalue())
            self.assertEqual(stderr_buf.getvalue(), "")
            _assert_no_leaked_paths_or_yearly_data(
                self, out_dir, (base, run_root, data_dir, out_dir)
            )

            p_hdr, p_rows = _read_csv_dicts(out_dir / "points.csv")
            self.assertEqual(tuple(p_hdr), osp.POINTS_CSV_COLUMNS)
            self.assertEqual(len(p_rows), 12)
            p_map = {(r["source"], r["band"]): r for r in p_rows}

            gb = p_map[("GODAS", "13-23")]
            self.assertEqual(gb["n_common_cells"], "1")
            self.assertEqual(float(gb["warm_truth"]), 1.0)
            self.assertEqual(float(gb["cold_truth"]), 2.5)
            self.assertEqual(float(gb["cmw_truth"]), 1.5)
            self.assertEqual(float(gb["warm_b"]), 2.0)
            self.assertEqual(float(gb["cold_b"]), 1.5)
            self.assertEqual(float(gb["cmw_b"]), -0.5)
            self.assertEqual(float(gb["cmw_b_minus_truth"]), -2.0)

            sb = p_map[("SODA", "13-23")]
            self.assertEqual(sb["n_common_cells"], "11")
            self.assertEqual(sb["n_warm_pairs"], "11")
            self.assertEqual(sb["n_cold_pairs"], "11")
            self.assertEqual(float(sb["warm_s0"]), 0.0)
            self.assertEqual(float(sb["cold_s0"]), 0.0)
            self.assertEqual(float(sb["warm_h"]), 0.5)
            self.assertEqual(float(sb["cold_h"]), 0.5)
            self.assertAlmostEqual(float(sb["warm_truth"]), 1.5 / 11.0, places=12)
            self.assertAlmostEqual(float(sb["cold_truth"]), 3.0 / 11.0, places=12)
            self.assertAlmostEqual(float(sb["cmw_truth"]), 1.5 / 11.0, places=12)
            for col in ("warm_b", "cold_b", "cmw_b", "cmw_b_minus_truth"):
                self.assertEqual(sb[col], "")
            # Empty common-cell GODAS band emits ""
            self.assertEqual(p_map[("GODAS", "2-6")]["cmw_truth"], "")
            self.assertEqual(p_map[("GODAS", "2-6")]["n_warm_pairs"], "0")

            s_hdr, s_rows = _read_csv_dicts(out_dir / "stability.csv")
            self.assertEqual(tuple(s_hdr), osp.STABILITY_CSV_COLUMNS)
            self.assertEqual(len(s_rows), 42)
            s_map = {(r["band"], r["metric"]): r for r in s_rows}
            self.assertEqual(float(s_map[("13-23", "cmw_b_minus_truth")]["point"]), -2.0)
            self.assertEqual(s_map[("13-23", "cmw_b_minus_truth")]["l3o_n_total"], "32")
            self.assertEqual(s_map[("2-6", "cmw_truth")]["boot_p025"], "")

            # Re-running onto the same --out refuses to overwrite
            with contextlib.redirect_stderr(io.StringIO()):
                rc_dup = osp.main(
                    [
                        "--root",
                        str(run_root),
                        "--data",
                        str(data_dir),
                        "--out",
                        str(out_dir),
                        "--n-draws",
                        "50",
                    ]
                )
            self.assertEqual(rc_dup, 1)

            # Tampered audit.json must fail cleanly without creating --out
            bad_audit = _make_valid_audit("c" * 64, ("A", "B", "C", "Hu"))
            _write_json(run_root / "metadata" / "audit.json", bad_audit)
            out_bad1 = base / "state_bad_audit"
            err_buf1 = io.StringIO()
            with contextlib.redirect_stderr(err_buf1):
                rc_bad1 = osp.main(
                    [
                        "--root",
                        str(run_root),
                        "--data",
                        str(data_dir),
                        "--out",
                        str(out_bad1),
                    ]
                )
            self.assertEqual(rc_bad1, 1)
            self.assertFalse(out_bad1.exists())
            self.assertNotIn(str(base), err_buf1.getvalue())

            # Restore audit.json, then tamper physical/B/42.npz -> must reject
            _write_json(
                run_root / "metadata" / "audit.json",
                _make_valid_audit(pred_sha, ("A", "B", "C", "Hu")),
            )
            tamper_npz = run_root / "physical" / "B" / "42.npz"
            np.savez(
                tamper_npz,
                S0=s0.astype(np.float32),
                H=h.astype(np.float32),
                truth=truth.astype(np.float32),
                base=neural_preds["B"][0] + np.float32(1.0),
            )
            out_bad2 = base / "state_bad_phys"
            with contextlib.redirect_stderr(io.StringIO()):
                rc_bad2 = osp.main(
                    [
                        "--root",
                        str(run_root),
                        "--data",
                        str(data_dir),
                        "--out",
                        str(out_bad2),
                    ]
                )
            self.assertEqual(rc_bad2, 1)
            self.assertFalse(out_bad2.exists())


if __name__ == "__main__":
    unittest.main()
