"""Synthetic unit tests for ocean.analogs (no real data, no PyTorch)."""

from __future__ import annotations

import ast
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

from ocean import analogs

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _read_csv_dicts(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    text = path.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    header = rows[0]
    records = [dict(zip(header, row)) for row in rows[1:]]
    return header, records


def _assert_no_leaked_paths_or_yearly_data(
    tc: unittest.TestCase,
    out_dir: Path,
    run_root: Path,
    base_dir: Path,
) -> None:
    expected_files = {
        "band_summary.csv",
        "lead_summary.csv",
        "season_band_summary.csv",
        "cell_summary.csv",
        "summary.json",
    }
    actual_files = {p.name for p in out_dir.iterdir()}
    tc.assertEqual(actual_files, expected_files)

    forbidden_substrings = (
        str(base_dir),
        str(base_dir.resolve()),
        base_dir.as_posix(),
        str(run_root),
        run_root.as_posix(),
        str(out_dir),
        out_dir.as_posix(),
        "\\",
        ":/",
        "/home/",
        "/Users/",
    )
    forbidden_cols = {
        "year",
        "year_i",
        "year_j",
        "idx_i",
        "idx_j",
        "pair_id",
        "pair_index",
        "hi",
        "lo",
    }

    for fname in sorted(expected_files):
        text = (out_dir / fname).read_text(encoding="utf-8")
        for token in forbidden_substrings:
            tc.assertNotIn(token, text, msg=f"Leaked token {token!r} in {fname}")
        if fname.endswith(".csv"):
            header, _ = _read_csv_dicts(out_dir / fname)
            for col in header:
                tc.assertNotIn(col.lower(), forbidden_cols)
                tc.assertFalse(col.lower().startswith("year_"))
        else:
            parsed = json.loads(text, parse_constant=_reject_json_constant)
            tc.assertIsInstance(parsed, dict)
            for bad_key in ("pairs", "pair_indices", "yearly", "yearly_predictions"):
                tc.assertNotIn(bad_key, parsed)


def _isolated_cube(dtype: Any = None) -> Any:
    """Create [34, 12, 22] S0 array where every year is separated by >= 10.0."""
    assert np is not None
    dt = np.float64 if dtype is None else dtype
    years = np.arange(analogs.YEARS, dtype=dt)
    col = (dt(100.0) + dt(10.0) * years).reshape(analogs.YEARS, 1, 1)
    return np.broadcast_to(col, analogs.CUBE_SHAPE).copy()


def _make_base_shared_meta() -> Dict[str, Any]:
    return {
        "wet_mask_sha256": "a" * 64,
        "perturb_mask_sha256": "d" * 64,
        "grid": [24, 72],
        "nino34_box": [-5, 5, 190, 240],
        "indian_box": [-20, 20, 40, 110],
        "atlantic_box": [-20, 20, 305, 345],
        "input_stats": {"s0_tag": "synth-v1", "h_tag": "synth-v1"},
        "proxy_stats": {"cos_lat_weighted": True},
        "truth_sha256": "b" * 64,
        "archive_name": "GODAS",
        "godas_version": 1,
        "stats": {
            "S0": {"mean": 0.1},
            "H": {"mean": -0.2},
            "truth": {"mean": 0.0},
        },
        "checks": {"wet_cells": 1000},
        "digests": {"godas_sha256": "c" * 64},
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
    include_eval_summary: bool = False,
    shared_meta: Optional[Mapping[str, Any]] = None,
    per_run_meta_fn: Optional[Any] = None,
    extra_npz: Optional[Mapping[str, Any]] = None,
    top_physical_file: bool = False,
    pred_dtype: Any = None,
    phys_dtype: Any = None,
) -> Path:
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

    if include_eval_summary:
        eval_summary = {
            "predictions_path": "eval/predictions.npz",
            "predictions_sha256": pred_sha,
            "static_required": include_s,
            "models": list(neural_models),
            "seeds": list(analogs.SEEDS),
        }
        _write_json(eval_dir / "summary.json", eval_summary)

    physical_dir = run_root / "physical"
    physical_dir.mkdir(parents=True, exist_ok=True)
    if top_physical_file:
        (physical_dir / "notes.txt").write_text("benign top-level file\n", encoding="utf-8")

    meta_base = _make_base_shared_meta() if shared_meta is None else dict(shared_meta)
    for m_idx, m in enumerate(neural_models):
        m_dir = physical_dir / m
        m_dir.mkdir(parents=True, exist_ok=True)
        for s_idx, seed in enumerate(analogs.SEEDS):
            npz_arrays: Dict[str, Any] = {
                "S0": np.ascontiguousarray(s0, dtype=ph_dt),
                "H": np.ascontiguousarray(h, dtype=ph_dt),
                "truth": np.ascontiguousarray(truth, dtype=ph_dt),
                "base": np.ascontiguousarray(neural_preds[m][s_idx], dtype=ph_dt),
            }
            if extra_npz:
                for k, v in extra_npz.items():
                    npz_arrays[k] = v
            npz_path = m_dir / f"{seed}.npz"
            np.savez(npz_path, **npz_arrays)
            npz_sha = _sha256_file(npz_path)

            meta: Dict[str, Any] = {}
            for k, v in meta_base.items():
                meta[k] = dict(v) if isinstance(v, dict) else v
            meta["model"] = m
            meta["seed"] = seed
            meta["sha256"] = npz_sha
            if per_run_meta_fn is not None:
                for k, v in per_run_meta_fn(m, m_idx, seed, s_idx).items():
                    if k in meta and isinstance(meta[k], dict) and isinstance(v, dict):
                        merged = dict(meta[k])
                        merged.update(v)
                        meta[k] = merged
                    else:
                        meta[k] = v
            _write_json(m_dir / f"{seed}.json", meta)

    return run_root


def _brute_force_analogs(
    s0: Any,
    h: Any,
    truth: Any,
    ham: Any,
    neural_preds: Mapping[str, Any],
    models: Tuple[str, ...],
) -> Dict[str, Any]:
    """Independent nested-loop float64 reference implementation."""
    assert np is not None
    value_names = ("S0", "H", "truth") + models
    cubes: Dict[str, Any] = {
        "S0": np.asarray(s0, dtype=np.float64),
        "H": np.asarray(h, dtype=np.float64),
        "truth": np.asarray(truth, dtype=np.float64),
        "Ham": np.asarray(ham, dtype=np.float64),
    }
    for m in models:
        if m != "Ham":
            cubes[m] = np.mean(np.asarray(neural_preds[m], dtype=np.float64), axis=0)

    cell_results: Dict[Tuple[str, int, int], Tuple[int, Optional[Dict[str, float]]]] = {}
    for subset in analogs.SUBSETS:
        for k in range(analogs.SEASONS):
            for l_idx in range(analogs.LEADS):
                pair_diffs: Dict[str, List[float]] = {name: [] for name in value_names}
                for i in range(analogs.YEARS):
                    for j in range(i + 1, analogs.YEARS):
                        s0_i = float(cubes["S0"][i, k, l_idx])
                        s0_j = float(cubes["S0"][j, k, l_idx])
                        h_i = float(cubes["H"][i, k, l_idx])
                        h_j = float(cubes["H"][j, k, l_idx])
                        if abs(s0_i - s0_j) > 0.25 or abs(h_i - h_j) < 0.2:
                            continue
                        if subset == "warm" and not (s0_i >= 0.5 and s0_j >= 0.5):
                            continue
                        if subset == "cold" and not (s0_i <= -0.5 and s0_j <= -0.5):
                            continue
                        if h_i > h_j:
                            hi, lo = i, j
                        else:
                            hi, lo = j, i
                        for name in value_names:
                            pair_diffs[name].append(
                                float(cubes[name][hi, k, l_idx])
                                - float(cubes[name][lo, k, l_idx])
                            )
                n_pairs = len(pair_diffs["S0"])
                if n_pairs == 0:
                    cell_results[(subset, k, l_idx)] = (0, None)
                else:
                    means = {
                        f"diff_{name}": sum(pair_diffs[name]) / float(n_pairs)
                        for name in value_names
                    }
                    cell_results[(subset, k, l_idx)] = (n_pairs, means)

    def agg(cells: List[Tuple[str, int, int]]) -> Dict[str, Any]:
        total_pairs = 0
        nonempty_means: List[Dict[str, float]] = []
        for key in cells:
            np_c, c_means = cell_results[key]
            total_pairs += np_c
            if c_means is not None:
                nonempty_means.append(c_means)
        out: Dict[str, Any] = {
            "n_pairs": total_pairs,
            "n_cells": len(nonempty_means),
            "n_cells_total": len(cells),
            "is_empty": len(nonempty_means) == 0,
        }
        if not nonempty_means:
            for name in value_names:
                out[f"diff_{name}"] = None
        else:
            for name in value_names:
                col = f"diff_{name}"
                out[col] = sum(d[col] for d in nonempty_means) / float(len(nonempty_means))
        return out

    band_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    lead_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    season_band_map: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    cell_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

    for subset in analogs.SUBSETS:
        for band_name, ls, le in analogs.BANDS:
            band_map[(subset, band_name)] = agg(
                [(subset, k, lead - 2) for k in range(12) for lead in range(ls, le + 1)]
            )
            for k in range(12):
                season_band_map[(subset, k + 1, band_name)] = agg(
                    [(subset, k, lead - 2) for lead in range(ls, le + 1)]
                )
        for lead in range(2, 24):
            lead_map[(subset, lead)] = agg([(subset, k, lead - 2) for k in range(12)])
            for k in range(12):
                cell_map[(subset, k + 1, lead)] = agg([(subset, k, lead - 2)])

    return {
        "band": band_map,
        "lead": lead_map,
        "season_band": season_band_map,
        "cell": cell_map,
    }


def _make_dense_inputs(seed: int = 20261226) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]:
    assert np is not None
    rng = np.random.default_rng(seed)
    s0 = rng.uniform(-1.5, 1.5, size=analogs.CUBE_SHAPE).astype(np.float32)
    h = rng.uniform(-1.2, 1.2, size=analogs.CUBE_SHAPE).astype(np.float32)
    truth = rng.normal(0.0, 1.0, size=analogs.CUBE_SHAPE).astype(np.float32)
    ham = (0.7 * truth + 0.3 * rng.normal(0.0, 1.0, size=analogs.CUBE_SHAPE)).astype(
        np.float32
    )
    neural_preds: Dict[str, Any] = {}
    for m_idx, m in enumerate(("A", "B", "C", "Hu", "S")):
        seed_arr = np.empty(analogs.SEED_CUBE_SHAPE, dtype=np.float32)
        for s_idx in range(len(analogs.SEEDS)):
            bias = (m_idx - 2) * 0.1 + (s_idx - 2) * 0.35
            noise = rng.normal(bias, 0.25, size=analogs.CUBE_SHAPE)
            seed_arr[s_idx] = (0.6 * truth + 0.2 * h + noise).astype(np.float32)
        neural_preds[m] = seed_arr
    return s0, h, truth, ham, neural_preds


class TestAnalogsStdlibOnly(unittest.TestCase):
    """Pure-stdlib tests that run even when NumPy is not installed."""

    def test_ast_no_forbidden_imports_or_py310_runtime_syntax(self) -> None:
        source_path = Path(analogs.__file__).resolve()
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        has_future_annotations = False
        for node in tree.body:
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "__future__"
                and any(alias.name == "annotations" for alias in node.names)
            ):
                has_future_annotations = True
                break
        self.assertTrue(has_future_annotations)

        # numpy must NOT be imported unconditionally at module top level
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "numpy")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "numpy")

        forbidden = (
            "torch",
            "scipy",
            "matplotlib",
            "pandas",
            "xarray",
            "netCDF4",
            "ocean.data",
            "ocean.models",
            "ocean.train",
            "ocean.select",
            "ocean.evaluate",
            "train",
            "evaluate",
            "data",
            "models",
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, forbidden)
                    for prefix in ("torch.", "scipy.", "matplotlib."):
                        self.assertFalse(alias.name.startswith(prefix))
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module, forbidden)
                for prefix in ("torch.", "scipy.", "matplotlib."):
                    self.assertFalse(node.module.startswith(prefix))
            elif isinstance(node, ast.Call):
                # Python 3.9 compatibility: no zip(..., strict=...)
                if isinstance(node.func, ast.Name) and node.func.id == "zip":
                    for kw in node.keywords:
                        self.assertNotEqual(kw.arg, "strict")
                # Python 3.9 compatibility: no isinstance(x, A | B)
                if isinstance(node.func, ast.Name) and node.func.id in (
                    "isinstance",
                    "issubclass",
                ):
                    if len(node.args) >= 2:
                        self.assertFalse(
                            isinstance(node.args[1], ast.BinOp)
                            and isinstance(node.args[1].op, ast.BitOr)
                        )
            # Avoid Python 3.10+ match/case AST nodes when running on 3.10+
            self.assertNotEqual(type(node).__name__, "Match")

    def test_importable_and_helpers_without_numpy(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": None}):
            self.assertTrue(analogs._is_strict_int(42))
            self.assertFalse(analogs._is_strict_int(True))
            self.assertFalse(analogs._is_strict_int(False))
            self.assertFalse(analogs._is_strict_int(42.0))

            self.assertEqual(analogs._validate_sha256("0123456789abcdef" * 4, "ok"), "0123456789abcdef" * 4)
            for bad_sha in ("A" * 64, "a" * 63, "a" * 65, "g" * 64, 123, None):
                with self.assertRaises(analogs.AnalogError):
                    analogs._validate_sha256(bad_sha, "bad")

            self.assertTrue(analogs._json_deep_equal({"a": [1, True, 2.5, None]}, {"a": [1, True, 2.5, None]}))
            self.assertFalse(analogs._json_deep_equal(True, 1))
            self.assertFalse(analogs._json_deep_equal(False, 0))
            self.assertFalse(analogs._json_deep_equal(1, 1.0))
            self.assertFalse(analogs._json_deep_equal({"a": 1}, {"a": True}))

            self.assertFalse(analogs._is_finite_number(10 ** 400))
            with self.assertRaises(analogs.AnalogError):
                analogs._clean_float(10 ** 400, "big")  # type: ignore[arg-type]

            for per_run_key in (
                "model",
                "seed",
                "sha256",
                "epoch",
                "step",
                "uniform",
                "contrast",
                "dipole",
                "io_swap",
                "atl_swap",
                "indian_swap",
                "atlantic_swap",
                "region_weights",
                "elapsed",
                "finished_at",
                "started_at",
                "wall_seconds",
                "base_rmse",
                "response_uniform",
                "perturb_contrast",
                "swap_indian",
                "metrics",
                "scores",
                "predictions_note",
                "forecast_mean",
                "rmse_cell",
                "corr_long",
                "bias_mean",
                "amp_ratio_mean",
                "partial_corr_h",
            ):
                self.assertFalse(analogs._is_shared_metadata_key(per_run_key), per_run_key)

            for shared_key in (
                "wet_mask_sha256",
                "perturb_mask_sha256",
                "swap_mask_sha256",
                "mask_id",
                "wet_cells",
                "input_stats",
                "proxy_stats",
                "S0_stats",
                "H_stats",
                "S0",
                "H",
                "truth",
                "grid",
                "box",
                "indian_box",
                "atlantic_box",
                "truth_sha256",
                "archive_name",
                "godas_sha256",
                "freeze_sha256",
                "selection_sha256",
                "data_sha256",
                "data_digest",
                "t300_stats",
                "ssta_stats",
                "sst_mean",
                "h_mean",
            ):
                self.assertTrue(analogs._is_shared_metadata_key(shared_key), shared_key)

            extracted = analogs._extract_shared_metadata(
                {
                    "epoch": 8,
                    "step": 72,
                    "perturb_mask_sha256": "d" * 64,
                    "stats": {"S0": 0.1, "H": -0.2, "truth": 0.0, "base": 0.9},
                    "checks": {"wet_cells": 1000, "base_ok": True},
                    "digests": {"godas_sha256": "c" * 64, "model_sha256": "f" * 64},
                }
            )
            self.assertEqual(
                extracted,
                {
                    "perturb_mask_sha256": "d" * 64,
                    "stats.S0": 0.1,
                    "stats.H": -0.2,
                    "stats.truth": 0.0,
                    "checks.wet_cells": 1000,
                    "digests.godas_sha256": "c" * 64,
                },
            )

            # Verify init_month against CONTRACT.md formula: origin = 24 + 12*r + k + 1 - L
            for r in (0, 1, 15, 33):
                for k in range(12):
                    season = k + 1
                    for lead in range(2, 24):
                        origin = 24 + 12 * r + k + 1 - lead
                        contract_month = (origin % 12) + 1
                        self.assertEqual(analogs._compute_init_month(season, lead), contract_month)

    def test_strict_json_loader_rejects_bad_inputs(self) -> None:
        bad_payloads = (
            '{"sha256": NaN}',
            '{"sha256": Infinity}',
            '{"sha256": -Infinity}',
            '{"x": 1e400}',
            '{"a": 1, "a": 2}',
            "[1, 2, 3]",
            "{not-json",
        )
        with tempfile.TemporaryDirectory() as tmp:
            for idx, raw in enumerate(bad_payloads):
                with self.subTest(idx=idx, raw=raw):
                    p = Path(tmp) / f"bad_{idx}.json"
                    p.write_text(raw, encoding="utf-8")
                    with self.assertRaises(analogs.AnalogError):
                        analogs._load_json_strict(p, p.name)

    def test_cli_argument_errors_and_missing_root(self) -> None:
        bad_argvs = (
            [],
            ["--root", "r"],
            ["--out", "o"],
            ["--root", "r", "--out", "o", "--data", "d"],
            ["--root", "r", "--out", "o", "--base-tol", "-0.1"],
            ["--root", "r", "--out", "o", "--base-tol", "nan"],
            ["--root", "r", "--out", "o", "--base-tol", "inf"],
            ["--root", "r", "--out", "o", "--base-tol", "not_a_float"],
        )
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with contextlib.redirect_stderr(buf):
                    with self.assertRaises(SystemExit) as cm:
                        analogs.main(argv)
                self.assertEqual(cm.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            missing_root = base / "does_not_exist"
            out_dir = base / "out"
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                code = analogs.main(["--root", str(missing_root), "--out", str(out_dir)])
            self.assertEqual(code, 1)
            self.assertFalse(out_dir.exists())

            with self.assertRaises(analogs.AnalogError):
                analogs.run_analogs(base, out_dir, base_tol=10 ** 400)

            fake_broken_link = base / "broken_out"
            orig_is_symlink = Path.is_symlink
            with mock.patch.object(
                Path,
                "is_symlink",
                lambda self: True if self == fake_broken_link else orig_is_symlink(self),
            ):
                with self.assertRaisesRegex(analogs.AnalogError, "not a directory"):
                    analogs.run_analogs(base, fake_broken_link)


@unittest.skipIf(np is None, "numpy not installed")
class TestAnalogsComputationAndSchemas(unittest.TestCase):
    """NumPy tests covering boundaries, weighting, ensemble-first, empties, and schemas."""

    def test_hand_calculable_boundaries_and_signed_diff_s0(self) -> None:
        s0 = _isolated_cube(np.float64)
        h = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        truth = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        ham = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        neural_preds = {
            m: np.zeros(analogs.SEED_CUBE_SHAPE, dtype=np.float64)
            for m in ("A", "B", "C", "Hu")
        }

        # Cell (k=0, l=0) -> season=1 (JFM), lead=2, init_month=12:
        # Exact |dS0| == 0.25, exact |dH| == 0.20, both >= 0.5 (warm + all).
        # hi=1 (smaller S0=0.50), lo=0 (larger S0=0.75) -> signed diff_S0 = -0.25!
        s0[0, 0, 0], s0[1, 0, 0] = 0.75, 0.50
        h[0, 0, 0], h[1, 0, 0] = 0.0, 0.2
        truth[0, 0, 0], truth[1, 0, 0] = 1.0, 3.5  # diff = +2.5
        ham[0, 0, 0], ham[1, 0, 0] = 0.5, 2.0  # diff = +1.5
        for s_idx in range(5):
            # Seeds of A average to 1.0 at yr 0 and 4.0 at yr 1 -> diff = +3.0
            neural_preds["A"][s_idx, 0, 0, 0] = 1.0 + (s_idx - 2) * 1.0
            neural_preds["A"][s_idx, 1, 0, 0] = 4.0 + (2 - s_idx) * 2.0
            neural_preds["B"][s_idx, 0, 0, 0] = -1.0
            neural_preds["B"][s_idx, 1, 0, 0] = 0.25
            neural_preds["C"][s_idx, 0, 0, 0] = 2.0
            neural_preds["C"][s_idx, 1, 0, 0] = 1.0  # diff = -1.0
            neural_preds["Hu"][s_idx, 0, 0, 0] = 0.0
            neural_preds["Hu"][s_idx, 1, 0, 0] = 0.5

        # Cell (k=1, l=0): warm straddling 0.49 vs 0.51 -> in 'all', EXCLUDED from 'warm'
        s0[0, 1, 0], s0[1, 1, 0] = 0.49, 0.51
        h[0, 1, 0], h[1, 1, 0] = 0.0, 0.5
        truth[0, 1, 0], truth[1, 1, 0] = 0.0, 1.0

        # Cell (k=2, l=0): cold exact boundary -0.50 vs -0.75 (|dS0|=0.25, |dH|=0.50)
        # hi=0 (larger S0=-0.50), lo=1 (smaller S0=-0.75) -> signed diff_S0 = +0.25!
        s0[0, 2, 0], s0[1, 2, 0] = -0.50, -0.75
        h[0, 2, 0], h[1, 2, 0] = 0.75, 0.25
        truth[0, 2, 0], truth[1, 2, 0] = 2.0, -0.5  # diff = +2.5

        # Cell (k=3, l=0): cold straddling -0.49 vs -0.51 -> in 'all', EXCLUDED from 'cold'
        s0[0, 3, 0], s0[1, 3, 0] = -0.49, -0.51
        h[0, 3, 0], h[1, 3, 0] = 0.0, 0.5
        truth[0, 3, 0], truth[1, 3, 0] = 0.0, -1.0

        # Cell (k=4, l=0): exact float64 |dS0| = nextafter(0.25, 1.0) > 0.25 -> EXCLUDED
        s0[0, 4, 0], s0[1, 4, 0] = 0.50, np.nextafter(0.75, 1.0)
        h[0, 4, 0], h[1, 4, 0] = 0.0, 0.5

        # Cell (k=5, l=0): exact float64 |dH| = nextafter(0.2, 0.0) < 0.2 -> EXCLUDED
        s0[0, 5, 0], s0[1, 5, 0] = 0.50, 0.50
        h[0, 5, 0], h[1, 5, 0] = 0.0, np.nextafter(0.2, 0.0)

        # Cell (k=6, l=0): warm boundary rejected when one S0 = nextafter(0.5, 0.0)
        s0[0, 6, 0], s0[1, 6, 0] = np.nextafter(0.5, 0.0), 0.60
        h[0, 6, 0], h[1, 6, 0] = 0.0, 0.5

        # Cell (k=7, l=0): cold boundary rejected when one S0 = nextafter(-0.5, 0.0)
        s0[0, 7, 0], s0[1, 7, 0] = np.nextafter(-0.5, 0.0), -0.60
        h[0, 7, 0], h[1, 7, 0] = 0.0, 0.5

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_root = _build_synthetic_run(
                base / "run",
                s0=s0,
                h=h,
                truth=truth,
                ham=ham,
                neural_preds=neural_preds,
                pred_dtype=np.float64,
                phys_dtype=np.float64,
            )
            out_dir = base / "analogs"
            summary = analogs.run_analogs(run_root, out_dir)

            _, cell_rows = _read_csv_dicts(out_dir / "cell_summary.csv")
            cell_lookup = {
                (r["subset"], int(r["season"]), int(r["lead"])): r for r in cell_rows
            }

            # Check cell (season=1, lead=2) for 'all' and 'warm'
            for sub in ("all", "warm"):
                r = cell_lookup[(sub, 1, 2)]
                self.assertEqual(r["season_name"], "JFM")
                self.assertEqual(r["init_month"], "12")
                self.assertEqual(r["n_pairs"], "1")
                self.assertEqual(r["n_cells"], "1")
                self.assertEqual(r["n_cells_total"], "1")
                self.assertEqual(r["is_empty"], "false")
                self.assertEqual(float(r["diff_S0"]), -0.25)
                self.assertEqual(float(r["diff_H"]), 0.2)
                self.assertEqual(float(r["diff_truth"]), 2.5)
                self.assertEqual(float(r["diff_Ham"]), 1.5)
                self.assertEqual(float(r["diff_A"]), 3.0)
                self.assertEqual(float(r["diff_B"]), 1.25)
                self.assertEqual(float(r["diff_C"]), -1.0)
                self.assertEqual(float(r["diff_Hu"]), 0.5)
            self.assertEqual(cell_lookup[("cold", 1, 2)]["is_empty"], "true")

            # Warm straddling cell (season=2, lead=2)
            self.assertEqual(cell_lookup[("all", 2, 2)]["n_pairs"], "1")
            self.assertEqual(cell_lookup[("warm", 2, 2)]["is_empty"], "true")
            self.assertEqual(cell_lookup[("cold", 2, 2)]["is_empty"], "true")

            # Cold exact cell (season=3, lead=2) with positive signed diff_S0
            cold_r = cell_lookup[("cold", 3, 2)]
            self.assertEqual(cold_r["n_pairs"], "1")
            self.assertEqual(float(cold_r["diff_S0"]), 0.25)
            self.assertEqual(float(cold_r["diff_H"]), 0.5)
            self.assertEqual(float(cold_r["diff_truth"]), 2.5)
            self.assertEqual(cell_lookup[("warm", 3, 2)]["is_empty"], "true")

            # Cold straddling cell (season=4, lead=2)
            self.assertEqual(cell_lookup[("all", 4, 2)]["n_pairs"], "1")
            self.assertEqual(cell_lookup[("cold", 4, 2)]["is_empty"], "true")

            # Strictly-outside boundary cells (seasons 5, 6 excluded from all; 7 from warm; 8 from cold)
            self.assertEqual(cell_lookup[("all", 5, 2)]["is_empty"], "true")
            self.assertEqual(cell_lookup[("all", 6, 2)]["is_empty"], "true")
            self.assertEqual(cell_lookup[("all", 7, 2)]["n_pairs"], "1")
            self.assertEqual(cell_lookup[("warm", 7, 2)]["is_empty"], "true")
            self.assertEqual(cell_lookup[("all", 8, 2)]["n_pairs"], "1")
            self.assertEqual(cell_lookup[("cold", 8, 2)]["is_empty"], "true")

            # Verify band_summary JSON matches cell means for warm & cold (1 cell each)
            self.assertEqual(summary["band_summary"]["all"]["2-6"]["n_pairs"], 6)
            self.assertEqual(summary["band_summary"]["all"]["2-6"]["n_cells"], 6)
            self.assertEqual(summary["band_summary"]["warm"]["2-6"]["n_cells"], 1)
            self.assertEqual(
                summary["band_summary"]["warm"]["2-6"]["diffs"]["diff_S0"], -0.25
            )
            self.assertEqual(summary["band_summary"]["cold"]["2-6"]["n_cells"], 1)
            self.assertEqual(
                summary["band_summary"]["cold"]["2-6"]["diffs"]["diff_S0"], 0.25
            )
            _assert_no_leaked_paths_or_yearly_data(self, out_dir, run_root, base)

    def test_two_stage_equal_cell_weighting_differs_from_pair_pooling(self) -> None:
        s0 = _isolated_cube(np.float64)
        h = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        truth = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        ham = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        neural_preds = {
            m: np.zeros(analogs.SEED_CUBE_SHAPE, dtype=np.float64)
            for m in ("A", "B", "C", "Hu")
        }

        # Cell A (k=0, l=0, season=1, lead=2): exactly 1 pair with diff_truth = 10.0
        s0[0, 0, 0], s0[1, 0, 0] = 0.0, 0.0
        h[0, 0, 0], h[1, 0, 0] = 0.0, 1.0
        truth[0, 0, 0], truth[1, 0, 0] = 0.0, 10.0
        ham[0, 0, 0], ham[1, 0, 0] = 0.0, 8.0

        # Cell B (k=1, l=1, season=2, lead=3): 5 low-H and 5 high-H years at S0=0.0
        # -> 5 * 5 = 25 valid pairs, every pair has diff_truth = 1.0
        for y in range(5):
            s0[y, 1, 1] = 0.0
            h[y, 1, 1] = 0.0
            truth[y, 1, 1] = 0.0
            ham[y, 1, 1] = 0.0
        for y in range(5, 10):
            s0[y, 1, 1] = 0.0
            h[y, 1, 1] = 1.0
            truth[y, 1, 1] = 1.0
            ham[y, 1, 1] = 2.0

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_root = _build_synthetic_run(
                base / "run",
                s0=s0,
                h=h,
                truth=truth,
                ham=ham,
                neural_preds=neural_preds,
                pred_dtype=np.float64,
                phys_dtype=np.float64,
            )
            out_dir = base / "analogs"
            summary = analogs.run_analogs(run_root, out_dir)

            b_all = summary["band_summary"]["all"]["2-6"]
            self.assertEqual(b_all["n_pairs"], 26)
            self.assertEqual(b_all["n_cells"], 2)
            self.assertEqual(b_all["n_cells_total"], 60)
            # Equal cell weighting: (10.0 + 1.0) / 2 = 5.5, NOT (1*10 + 25*1)/26 = 35/26
            self.assertAlmostEqual(b_all["diffs"]["diff_truth"], 5.5, places=12)
            self.assertAlmostEqual(b_all["diffs"]["diff_Ham"], 5.0, places=12)
            pair_pooled = (1.0 * 10.0 + 25.0 * 1.0) / 26.0
            self.assertGreater(abs(b_all["diffs"]["diff_truth"] - pair_pooled), 4.0)

            ref = _brute_force_analogs(s0, h, truth, ham, neural_preds, ("Ham", "A", "B", "C", "Hu"))
            self.assertAlmostEqual(
                b_all["diffs"]["diff_truth"],
                ref["band"][("all", "2-6")]["diff_truth"],
                places=12,
            )

            _, lead_rows = _read_csv_dicts(out_dir / "lead_summary.csv")
            lead_map = {(r["subset"], int(r["lead"])): r for r in lead_rows}
            self.assertEqual(lead_map[("all", 2)]["n_pairs"], "1")
            self.assertEqual(lead_map[("all", 2)]["n_cells"], "1")
            self.assertAlmostEqual(float(lead_map[("all", 2)]["diff_truth"]), 10.0, places=12)
            self.assertEqual(lead_map[("all", 3)]["n_pairs"], "25")
            self.assertEqual(lead_map[("all", 3)]["n_cells"], "1")
            self.assertAlmostEqual(float(lead_map[("all", 3)]["diff_truth"]), 1.0, places=12)

            _, sb_rows = _read_csv_dicts(out_dir / "season_band_summary.csv")
            sb_map = {(r["subset"], int(r["season"]), r["band"]): r for r in sb_rows}
            self.assertAlmostEqual(float(sb_map[("all", 1, "2-6")]["diff_truth"]), 10.0, places=12)
            self.assertAlmostEqual(float(sb_map[("all", 2, "2-6")]["diff_truth"]), 1.0, places=12)

    def test_dense_four_and_five_models_match_brute_force_and_schemas(self) -> None:
        s0, h, truth, ham, neural_preds = _make_dense_inputs()
        for include_s, include_eval_summary in ((False, False), (True, True)):
            with self.subTest(include_s=include_s, include_eval_summary=include_eval_summary):
                neural_models = ("A", "B", "C", "Hu", "S") if include_s else ("A", "B", "C", "Hu")
                models = ("Ham",) + neural_models
                diff_cols = [f"diff_{name}" for name in ("S0", "H", "truth") + models]

                with tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    active_preds = {m: neural_preds[m] for m in neural_models}
                    run_root = _build_synthetic_run(
                        base / "run",
                        s0=s0,
                        h=h,
                        truth=truth,
                        ham=ham,
                        neural_preds=active_preds,
                        include_s=include_s,
                        include_eval_summary=include_eval_summary,
                        top_physical_file=True,
                        extra_npz={
                            "response_uniform": np.ones(analogs.CUBE_SHAPE, dtype=np.float32)
                        },
                        per_run_meta_fn=lambda m, mi, seed, si: {
                            "epoch": 4 * ((mi % 3) + 1),
                            "step": 24 * (mi + 1),
                            "uniform": {"mean": 0.2 * (mi + 1)},
                            "contrast": {"mean": -0.1 * (si + 1)},
                            "dipole": {"mean": 0.05 * (mi - si)},
                            "io_swap": {"delta_r": -0.05 * mi},
                            "atl_swap": {"delta_r": -0.03 * si},
                            "indian_swap": {"delta_r": -0.04 * mi},
                            "atlantic_swap": {"delta_r": -0.02 * si},
                            "region_weights": [0.1 * (si + 1), 0.2],
                            "elapsed": 1.2 + mi + 0.1 * si,
                            "started_at": f"2026-12-27T00:0{si}:00Z",
                            "finished_at": f"2026-12-27T00:1{si}:00Z",
                            "wall_seconds": 1.25 + mi + 0.1 * si,
                            "base_rmse": 0.5 + 0.01 * mi + 0.001 * si,
                            "response_uniform": {"mean": 0.2 * (mi + 1)},
                            "perturb_contrast": {"mean": -0.1 * (si + 1)},
                            "swap_indian": {"delta_r": -0.05 * mi},
                            "metrics": {"r": 0.7 + 0.01 * si},
                            "scores": {"long_rmse": 0.8 + 0.02 * mi},
                            "predictions_tag": f"{m}-{seed}",
                            "forecast_mean": 0.01 * (mi - si),
                            "rmse": 0.6 + 0.01 * si,
                            "corr": 0.8 - 0.01 * mi,
                            "bias": 0.02 * si,
                            "amp_ratio": 0.9 + 0.01 * mi,
                            "partial_corr": 0.4 + 0.01 * si,
                            "stats": {"base": {"mean": 0.05 * (mi - si)}},
                            "checks": {"base_ok": (si % 2 == 0)},
                            "digests": {"model_sha256": f"{mi}{si}" * 32},
                        },
                    )
                    out_dir = base / "analogs"
                    summary = analogs.run_analogs(run_root, out_dir)
                    ref = _brute_force_analogs(s0, h, truth, ham, active_preds, models)

                    # Verify summary metadata
                    self.assertEqual(summary["schema_version"], 1)
                    self.assertEqual(summary["models"], list(models))
                    self.assertEqual(summary["neural_models"], list(neural_models))
                    self.assertEqual(summary["seeds"], [42, 43, 44, 45, 46])
                    self.assertEqual(
                        summary["inputs"]["eval_summary_present"], include_eval_summary
                    )
                    self.assertEqual(
                        summary["consistency_checks"]["physical_sha256_verified_count"],
                        len(neural_models) * 5,
                    )
                    self.assertTrue(
                        summary["consistency_checks"]["forecast_groups_share_inputs_and_masks"]
                    )
                    self.assertEqual(
                        summary["consistency_checks"]["forecast_groups_verified"],
                        list(models),
                    )
                    expected_shared_keys = sorted(
                        [
                            "wet_mask_sha256",
                            "perturb_mask_sha256",
                            "grid",
                            "nino34_box",
                            "indian_box",
                            "atlantic_box",
                            "input_stats",
                            "proxy_stats",
                            "truth_sha256",
                            "archive_name",
                            "godas_version",
                            "stats.S0",
                            "stats.H",
                            "stats.truth",
                            "checks.wet_cells",
                            "digests.godas_sha256",
                        ]
                    )
                    self.assertEqual(
                        summary["consistency_checks"]["shared_metadata_keys"],
                        expected_shared_keys,
                    )
                    self.assertIsNotNone(
                        summary["consistency_checks"]["shared_metadata_sha256"]
                    )
                    self.assertEqual(summary["input_stats"]["S0"]["count"], 34 * 12 * 22)
                    self.assertEqual(summary["input_stats"]["H"]["count"], 34 * 12 * 22)
                    self.assertEqual(summary["input_stats"]["truth"]["count"], 34 * 12 * 22)
                    caveats_joined = " ".join(summary["caveats"]).lower()
                    self.assertIn("independent", caveats_joined)
                    self.assertIn("select", caveats_joined)
                    self.assertIn("sign", caveats_joined)
                    self.assertIn("stationary", caveats_joined)

                    # Band CSV
                    band_header, band_rows = _read_csv_dicts(out_dir / "band_summary.csv")
                    self.assertEqual(
                        band_header,
                        [
                            "subset",
                            "band",
                            "lead_start",
                            "lead_end",
                            "n_pairs",
                            "n_cells",
                            "n_cells_total",
                            "is_empty",
                        ]
                        + diff_cols,
                    )
                    self.assertEqual(len(band_rows), 18)
                    self.assertEqual(
                        summary["outputs"]["band_summary_csv"]["sha256"],
                        _sha256_file(out_dir / "band_summary.csv"),
                    )
                    for r in band_rows:
                        expected = ref["band"][(r["subset"], r["band"])]
                        self.assertEqual(int(r["n_pairs"]), expected["n_pairs"])
                        self.assertEqual(int(r["n_cells"]), expected["n_cells"])
                        self.assertEqual(int(r["n_cells_total"]), expected["n_cells_total"])
                        self.assertEqual(r["is_empty"], "true" if expected["is_empty"] else "false")
                        for col in diff_cols:
                            if expected["is_empty"]:
                                self.assertEqual(r[col], "")
                            else:
                                self.assertAlmostEqual(float(r[col]), expected[col], places=12)

                    # Lead CSV
                    lead_header, lead_rows = _read_csv_dicts(out_dir / "lead_summary.csv")
                    self.assertEqual(
                        lead_header,
                        ["subset", "lead", "n_pairs", "n_cells", "n_cells_total", "is_empty"]
                        + diff_cols,
                    )
                    self.assertEqual(len(lead_rows), 66)
                    self.assertEqual(
                        summary["outputs"]["lead_summary_csv"]["sha256"],
                        _sha256_file(out_dir / "lead_summary.csv"),
                    )
                    for r in lead_rows:
                        expected = ref["lead"][(r["subset"], int(r["lead"]))]
                        self.assertEqual(int(r["n_pairs"]), expected["n_pairs"])
                        self.assertEqual(int(r["n_cells"]), expected["n_cells"])
                        self.assertEqual(int(r["n_cells_total"]), 12)
                        for col in diff_cols:
                            if expected["is_empty"]:
                                self.assertEqual(r[col], "")
                            else:
                                self.assertAlmostEqual(float(r[col]), expected[col], places=12)

                    # Season-band CSV
                    sb_header, sb_rows = _read_csv_dicts(out_dir / "season_band_summary.csv")
                    self.assertEqual(
                        sb_header,
                        [
                            "subset",
                            "season",
                            "season_name",
                            "band",
                            "lead_start",
                            "lead_end",
                            "n_pairs",
                            "n_cells",
                            "n_cells_total",
                            "is_empty",
                        ]
                        + diff_cols,
                    )
                    self.assertEqual(len(sb_rows), 216)
                    self.assertEqual(
                        summary["outputs"]["season_band_summary_csv"]["sha256"],
                        _sha256_file(out_dir / "season_band_summary.csv"),
                    )
                    for r in sb_rows:
                        season = int(r["season"])
                        self.assertEqual(r["season_name"], analogs.SEASON_NAMES[season - 1])
                        expected = ref["season_band"][(r["subset"], season, r["band"])]
                        self.assertEqual(int(r["n_pairs"]), expected["n_pairs"])
                        self.assertEqual(int(r["n_cells"]), expected["n_cells"])
                        for col in diff_cols:
                            if expected["is_empty"]:
                                self.assertEqual(r[col], "")
                            else:
                                self.assertAlmostEqual(float(r[col]), expected[col], places=12)

                    # Cell CSV
                    cell_header, cell_rows = _read_csv_dicts(out_dir / "cell_summary.csv")
                    self.assertEqual(
                        cell_header,
                        [
                            "subset",
                            "season",
                            "season_name",
                            "lead",
                            "init_month",
                            "n_pairs",
                            "n_cells",
                            "n_cells_total",
                            "is_empty",
                        ]
                        + diff_cols,
                    )
                    self.assertEqual(len(cell_rows), 792)
                    self.assertEqual(
                        summary["outputs"]["cell_summary_csv"]["sha256"],
                        _sha256_file(out_dir / "cell_summary.csv"),
                    )
                    for r in cell_rows:
                        season = int(r["season"])
                        lead = int(r["lead"])
                        self.assertEqual(r["season_name"], analogs.SEASON_NAMES[season - 1])
                        self.assertEqual(int(r["init_month"]), ((season - lead) % 12) + 1)
                        expected = ref["cell"][(r["subset"], season, lead)]
                        self.assertEqual(int(r["n_pairs"]), expected["n_pairs"])
                        self.assertEqual(int(r["n_cells"]), expected["n_cells"])
                        self.assertEqual(int(r["n_cells_total"]), 1)
                        for col in diff_cols:
                            if expected["is_empty"]:
                                self.assertEqual(r[col], "")
                            else:
                                self.assertAlmostEqual(float(r[col]), expected[col], places=12)

                    _assert_no_leaked_paths_or_yearly_data(self, out_dir, run_root, base)

    def test_empty_subsets_bands_and_completely_empty_run(self) -> None:
        # Case 1: only cold pair in band 13-18 (k=0, l_idx=12 -> lead=14), warm empty everywhere
        s0 = _isolated_cube(np.float64)
        h = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        truth = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        ham = np.zeros(analogs.CUBE_SHAPE, dtype=np.float64)
        neural_preds = {
            m: np.zeros(analogs.SEED_CUBE_SHAPE, dtype=np.float64)
            for m in ("A", "B", "C", "Hu")
        }
        s0[0, 0, 12], s0[1, 0, 12] = -1.0, -1.1
        h[0, 0, 12], h[1, 0, 12] = 0.0, 0.5
        truth[0, 0, 12], truth[1, 0, 12] = 0.0, 1.5

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_root = _build_synthetic_run(
                base / "run",
                s0=s0,
                h=h,
                truth=truth,
                ham=ham,
                neural_preds=neural_preds,
                shared_meta={},
            )
            out_dir = base / "analogs"
            summary = analogs.run_analogs(run_root, out_dir)
            self.assertIsNone(summary["consistency_checks"]["shared_metadata_sha256"])

            raw_json = (out_dir / "summary.json").read_text(encoding="utf-8")
            parsed_json = json.loads(raw_json, parse_constant=_reject_json_constant)
            warm_all_band = parsed_json["band_summary"]["warm"]["2-23"]
            self.assertTrue(warm_all_band["empty"])
            self.assertEqual(warm_all_band["n_pairs"], 0)
            self.assertEqual(warm_all_band["n_cells"], 0)
            for val in warm_all_band["diffs"].values():
                self.assertIsNone(val)

            cold_13_18 = parsed_json["band_summary"]["cold"]["13-18"]
            self.assertFalse(cold_13_18["empty"])
            self.assertEqual(cold_13_18["n_pairs"], 1)
            self.assertEqual(cold_13_18["n_cells"], 1)
            self.assertTrue(parsed_json["band_summary"]["cold"]["2-6"]["empty"])

            _, band_rows = _read_csv_dicts(out_dir / "band_summary.csv")
            for r in band_rows:
                if r["subset"] == "warm" or (r["subset"] == "cold" and r["band"] == "2-6"):
                    self.assertEqual(r["is_empty"], "true")
                    self.assertEqual(r["n_pairs"], "0")
                    self.assertEqual(r["n_cells"], "0")
                    for col, val in r.items():
                        if col.startswith("diff_"):
                            self.assertEqual(val, "")

            _assert_no_leaked_paths_or_yearly_data(self, out_dir, run_root, base)

        # Case 2: completely empty run (zero pairs anywhere)
        empty_s0 = _isolated_cube(np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_root = _build_synthetic_run(
                base / "run",
                s0=empty_s0,
                h=h,
                truth=truth,
                ham=ham,
                neural_preds=neural_preds,
            )
            out_dir = base / "analogs"
            summary = analogs.run_analogs(run_root, out_dir)
            for sub in analogs.SUBSETS:
                for band_name, _, _ in analogs.BANDS:
                    entry = summary["band_summary"][sub][band_name]
                    self.assertTrue(entry["empty"])
                    self.assertEqual(entry["n_pairs"], 0)
                    self.assertEqual(entry["n_cells"], 0)
                    self.assertTrue(all(v is None for v in entry["diffs"].values()))


@unittest.skipIf(np is None, "numpy not installed")
class TestAnalogsIntegrityAndCLI(unittest.TestCase):
    """Integrity, cross-group consistency, base_tol, and CLI failure tests."""

    def _make_clean_inputs(self) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]:
        return _make_dense_inputs(99)

    def test_integrity_and_consistency_failures_write_no_outputs(self) -> None:
        s0, h, truth, ham, neural_preds = self._make_clean_inputs()
        cases = (
            "missing_predictions_npz",
            "predictions_unexpected_key",
            "predictions_missing_key",
            "predictions_wrong_shape",
            "predictions_non_floating_dtype",
            "predictions_non_finite_value",
            "predictions_object_pickle_array",
            "eval_summary_sha256_mismatch",
            "eval_summary_models_mismatch",
            "eval_summary_seeds_mismatch",
            "eval_summary_static_flag_mismatch",
            "eval_summary_non_finite_json",
            "missing_physical_dir",
            "extra_physical_model_dir_S",
            "missing_physical_model_dir_S",
            "missing_seed_npz",
            "missing_seed_json",
            "stray_seed_file",
            "stray_seed_subdir",
            "corrupted_npz_sha256",
            "wrong_json_model",
            "wrong_json_seed",
            "bool_seed_trap",
            "non_finite_seed_json_nan",
            "non_finite_seed_json_overflow",
            "duplicate_key_seed_json",
            "missing_required_array_S0",
            "wrong_shape_H",
            "non_floating_dtype_base",
            "non_finite_S0",
            "object_pickle_array_in_physical_npz",
            "mismatched_S0_across_seeds",
            "mismatched_H_across_models",
            "mismatched_truth_across_seeds",
            "mismatched_truth_vs_predictions",
            "mismatched_base_vs_predictions",
            "mismatched_base_wrong_seed_order",
            "mismatched_shared_metadata_value",
            "mismatched_shared_metadata_bool_vs_int",
            "missing_shared_metadata_key_in_one_seed",
            "mismatched_perturb_mask_sha256",
            "missing_perturb_mask_sha256",
            "mismatched_nested_stats_S0",
            "missing_nested_stats_S0",
            "mismatched_nested_checks_wet_cells",
            "missing_nested_checks_wet_cells",
            "negative_base_tol",
            "bool_base_tol",
            "overflow_int_base_tol",
            "out_path_is_existing_file",
        )

        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                include_s = case == "missing_physical_model_dir_S"
                include_eval_summary = case.startswith("eval_summary_")
                active_models = ("A", "B", "C", "Hu", "S") if include_s else ("A", "B", "C", "Hu")
                run_root = _build_synthetic_run(
                    base / "run",
                    s0=s0,
                    h=h,
                    truth=truth,
                    ham=ham,
                    neural_preds={m: neural_preds[m] for m in active_models},
                    include_s=include_s,
                    include_eval_summary=include_eval_summary,
                )
                out_dir = base / "out"
                pred_path = run_root / "eval" / "predictions.npz"
                eval_sum_path = run_root / "eval" / "summary.json"
                target_npz = run_root / "physical" / "B" / "44.npz"
                target_json = run_root / "physical" / "B" / "44.json"
                kwargs: Dict[str, Any] = {}

                def rewrite_npz_and_json(
                    npz_p: Path,
                    json_p: Path,
                    mut_fn: Any,
                ) -> None:
                    with np.load(npz_p, allow_pickle=False) as z:
                        data = {k: z[k].copy() for k in z.files}
                    mut_fn(data)
                    np.savez(npz_p, **data)
                    meta = json.loads(json_p.read_text(encoding="utf-8"))
                    meta["sha256"] = _sha256_file(npz_p)
                    _write_json(json_p, meta)

                if case == "missing_predictions_npz":
                    pred_path.unlink()
                elif case == "predictions_unexpected_key":
                    with np.load(pred_path, allow_pickle=False) as z:
                        d = {k: z[k].copy() for k in z.files}
                    d["extra"] = truth
                    np.savez(pred_path, **d)
                elif case == "predictions_missing_key":
                    with np.load(pred_path, allow_pickle=False) as z:
                        d = {k: z[k].copy() for k in z.files if k != "Hu"}
                    np.savez(pred_path, **d)
                elif case == "predictions_wrong_shape":
                    with np.load(pred_path, allow_pickle=False) as z:
                        d = {k: z[k].copy() for k in z.files}
                    d["A"] = d["A"][:, :33, :, :]
                    np.savez(pred_path, **d)
                elif case == "predictions_non_floating_dtype":
                    with np.load(pred_path, allow_pickle=False) as z:
                        d = {k: z[k].copy() for k in z.files}
                    d["Ham"] = np.zeros(analogs.CUBE_SHAPE, dtype=np.int32)
                    np.savez(pred_path, **d)
                elif case == "predictions_non_finite_value":
                    with np.load(pred_path, allow_pickle=False) as z:
                        d = {k: z[k].copy() for k in z.files}
                    d["B"][0, 0, 0, 0] = np.nan
                    np.savez(pred_path, **d)
                elif case == "predictions_object_pickle_array":
                    with np.load(pred_path, allow_pickle=False) as z:
                        d = {k: z[k].copy() for k in z.files}
                    obj = np.empty(analogs.CUBE_SHAPE, dtype=object)
                    obj.fill(0.0)
                    d["truth"] = obj
                    np.savez(pred_path, **d)
                elif case == "eval_summary_sha256_mismatch":
                    es = json.loads(eval_sum_path.read_text(encoding="utf-8"))
                    es["predictions_sha256"] = "0" * 64
                    _write_json(eval_sum_path, es)
                elif case == "eval_summary_models_mismatch":
                    es = json.loads(eval_sum_path.read_text(encoding="utf-8"))
                    es["models"] = ["A", "B", "C"]
                    _write_json(eval_sum_path, es)
                elif case == "eval_summary_seeds_mismatch":
                    es = json.loads(eval_sum_path.read_text(encoding="utf-8"))
                    es["seeds"] = [42, 43, 44, 45, True]
                    _write_json(eval_sum_path, es)
                elif case == "eval_summary_static_flag_mismatch":
                    es = json.loads(eval_sum_path.read_text(encoding="utf-8"))
                    es["static_required"] = True
                    _write_json(eval_sum_path, es)
                elif case == "eval_summary_non_finite_json":
                    txt = eval_sum_path.read_text(encoding="utf-8")
                    eval_sum_path.write_text(
                        txt.replace("false", "NaN"), encoding="utf-8"
                    )
                elif case == "missing_physical_dir":
                    for model_dir in list((run_root / "physical").iterdir()):
                        if model_dir.is_dir():
                            for f in model_dir.iterdir():
                                f.unlink()
                            model_dir.rmdir()
                    (run_root / "physical").rmdir()
                elif case == "extra_physical_model_dir_S":
                    (run_root / "physical" / "S").mkdir()
                elif case == "missing_physical_model_dir_S":
                    s_dir = run_root / "physical" / "S"
                    for f in s_dir.iterdir():
                        f.unlink()
                    s_dir.rmdir()
                elif case == "missing_seed_npz":
                    target_npz.unlink()
                elif case == "missing_seed_json":
                    target_json.unlink()
                elif case == "stray_seed_file":
                    (run_root / "physical" / "B" / "47.npz").write_bytes(b"stray")
                elif case == "stray_seed_subdir":
                    (run_root / "physical" / "B" / "extra").mkdir()
                elif case == "corrupted_npz_sha256":
                    target_npz.write_bytes(target_npz.read_bytes() + b"corrupt")
                elif case == "wrong_json_model":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["model"] = "C"
                    _write_json(target_json, meta)
                elif case == "wrong_json_seed":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["seed"] = 45
                    _write_json(target_json, meta)
                elif case == "bool_seed_trap":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["seed"] = True
                    _write_json(target_json, meta)
                elif case == "non_finite_seed_json_nan":
                    txt = target_json.read_text(encoding="utf-8")
                    self.assertIn('"seed": 44', txt)
                    target_json.write_text(
                        txt.replace('"seed": 44', '"seed": NaN', 1), encoding="utf-8"
                    )
                elif case == "non_finite_seed_json_overflow":
                    txt = target_json.read_text(encoding="utf-8")
                    self.assertIn('"seed": 44', txt)
                    target_json.write_text(
                        txt.replace('"seed": 44', '"seed": 1e400', 1), encoding="utf-8"
                    )
                elif case == "duplicate_key_seed_json":
                    raw = target_json.read_text(encoding="utf-8")
                    target_json.write_text(
                        raw[:-2] + ',\n  "seed": 44\n}\n', encoding="utf-8"
                    )
                elif case == "missing_required_array_S0":
                    rewrite_npz_and_json(target_npz, target_json, lambda d: d.pop("S0"))
                elif case == "wrong_shape_H":
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d.__setitem__("H", d["H"][:33, :, :]),
                    )
                elif case == "non_floating_dtype_base":
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d.__setitem__(
                            "base", np.zeros(analogs.CUBE_SHAPE, dtype=np.int32)
                        ),
                    )
                elif case == "non_finite_S0":
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d["S0"].__setitem__((0, 0, 0), np.inf),
                    )
                elif case == "object_pickle_array_in_physical_npz":
                    obj = np.empty(analogs.CUBE_SHAPE, dtype=object)
                    obj.fill(1.0)
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d.__setitem__("S0", obj),
                    )
                elif case == "mismatched_S0_across_seeds":
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d["S0"].__setitem__((0, 0, 0), d["S0"][0, 0, 0] + np.float32(0.01)),
                    )
                elif case == "mismatched_H_across_models":
                    hu_npz = run_root / "physical" / "Hu" / "42.npz"
                    hu_json = run_root / "physical" / "Hu" / "42.json"
                    rewrite_npz_and_json(
                        hu_npz,
                        hu_json,
                        lambda d: d["H"].__setitem__((0, 0, 0), d["H"][0, 0, 0] + np.float32(0.01)),
                    )
                elif case == "mismatched_truth_across_seeds":
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d["truth"].__setitem__(
                            (0, 0, 0), d["truth"][0, 0, 0] + np.float32(0.01)
                        ),
                    )
                elif case == "mismatched_truth_vs_predictions":
                    with np.load(pred_path, allow_pickle=False) as z:
                        d = {k: z[k].copy() for k in z.files}
                    d["truth"][0, 0, 0] += np.float32(0.01)
                    np.savez(pred_path, **d)
                elif case == "mismatched_base_vs_predictions":
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d["base"].__setitem__(
                            (0, 0, 0), d["base"][0, 0, 0] + np.float32(1e-3)
                        ),
                    )
                elif case == "mismatched_base_wrong_seed_order":
                    rewrite_npz_and_json(
                        target_npz,
                        target_json,
                        lambda d: d.__setitem__("base", neural_preds["B"][0].copy()),
                    )
                elif case == "mismatched_shared_metadata_value":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["wet_mask_sha256"] = "f" * 64
                    _write_json(target_json, meta)
                elif case == "mismatched_shared_metadata_bool_vs_int":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["godas_version"] = True
                    _write_json(target_json, meta)
                elif case == "missing_shared_metadata_key_in_one_seed":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta.pop("grid")
                    _write_json(target_json, meta)
                elif case == "mismatched_perturb_mask_sha256":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["perturb_mask_sha256"] = "e" * 64
                    _write_json(target_json, meta)
                elif case == "missing_perturb_mask_sha256":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta.pop("perturb_mask_sha256")
                    _write_json(target_json, meta)
                elif case == "mismatched_nested_stats_S0":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["stats"]["S0"]["mean"] = 999.0
                    _write_json(target_json, meta)
                elif case == "missing_nested_stats_S0":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["stats"].pop("S0")
                    _write_json(target_json, meta)
                elif case == "mismatched_nested_checks_wet_cells":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["checks"]["wet_cells"] = 999
                    _write_json(target_json, meta)
                elif case == "missing_nested_checks_wet_cells":
                    meta = json.loads(target_json.read_text(encoding="utf-8"))
                    meta["checks"].pop("wet_cells")
                    _write_json(target_json, meta)
                elif case == "negative_base_tol":
                    kwargs["base_tol"] = -1e-5
                elif case == "bool_base_tol":
                    kwargs["base_tol"] = True
                elif case == "overflow_int_base_tol":
                    kwargs["base_tol"] = 10 ** 400
                elif case == "out_path_is_existing_file":
                    out_dir.write_text("not a directory\n", encoding="utf-8")

                with self.assertRaises(analogs.AnalogError):
                    analogs.run_analogs(run_root, out_dir, **kwargs)
                if case == "out_path_is_existing_file":
                    self.assertTrue(out_dir.is_file())
                    self.assertEqual(
                        out_dir.read_text(encoding="utf-8"), "not a directory\n"
                    )
                else:
                    self.assertFalse(out_dir.exists())

    def test_base_tol_and_cli_main_roundtrip(self) -> None:
        s0, h, truth, ham, neural_preds = self._make_clean_inputs()
        # Pin entry [0, 0, 0, 0] to 0.0 so tolerance comparisons are exact: atol + rtol*0 = tol.
        neural_preds["A"][0, 0, 0, 0] = np.float32(0.0)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run_root = _build_synthetic_run(
                base / "run",
                s0=s0,
                h=h,
                truth=truth,
                ham=ham,
                neural_preds={m: neural_preds[m] for m in ("A", "B", "C", "Hu")},
                pred_dtype=np.float64,
                phys_dtype=np.float64,
            )
            npz_p = run_root / "physical" / "A" / "42.npz"
            json_p = run_root / "physical" / "A" / "42.json"

            # 1. Perturb base by 5e-6: passes default tol=1e-5
            with np.load(npz_p, allow_pickle=False) as z:
                data = {k: z[k].copy() for k in z.files}
            data["base"][0, 0, 0] = 5e-6
            np.savez(npz_p, **data)
            meta = json.loads(json_p.read_text(encoding="utf-8"))
            meta["sha256"] = _sha256_file(npz_p)
            _write_json(json_p, meta)

            out_pass_default = base / "out_pass_default"
            code_pass = analogs.main(
                ["--root", str(run_root), "--out", str(out_pass_default)]
            )
            self.assertEqual(code_pass, 0)
            summary_default = json.loads(
                (out_pass_default / "summary.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(
                summary_default["consistency_checks"]["max_base_abs_diff"],
                5e-6,
                places=12,
            )

            # 2. Perturb base by 2e-5: fails default 1e-5, passes --base-tol 1e-4
            with np.load(npz_p, allow_pickle=False) as z:
                data = {k: z[k].copy() for k in z.files}
            data["base"][0, 0, 0] = 2e-5
            np.savez(npz_p, **data)
            meta = json.loads(json_p.read_text(encoding="utf-8"))
            meta["sha256"] = _sha256_file(npz_p)
            _write_json(json_p, meta)

            out_fail = base / "out_fail"
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                code_fail = analogs.main(["--root", str(run_root), "--out", str(out_fail)])
            self.assertEqual(code_fail, 1)
            self.assertFalse(out_fail.exists())

            out_ok = base / "out_ok"
            code_ok = analogs.main(
                ["--root", str(run_root), "--out", str(out_ok), "--base-tol", "1e-4"]
            )
            self.assertEqual(code_ok, 0)
            summary = json.loads((out_ok / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["consistency_checks"]["base_tol"], 1e-4)
            self.assertAlmostEqual(
                summary["consistency_checks"]["max_base_abs_diff"], 2e-5, places=12
            )
            _assert_no_leaked_paths_or_yearly_data(self, out_ok, run_root, base)


if __name__ == "__main__":
    unittest.main()
