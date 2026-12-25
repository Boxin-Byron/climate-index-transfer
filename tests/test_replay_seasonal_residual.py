"""Synthetic unittest suite for validation/replay_seasonal_residual.py.

Design invariants:
- Standard-library unittest only (zero pytest dependency).
- Runs pure-Python tests cleanly under ``python -S -B -m unittest discover``.
- Zero real data access and zero imports of seasonal_residual/score_seasonal_residual.
- Neutral synthetic fixture paths only (no personal directory patterns).
- Python 3.9 compatible syntax, English comments and docstrings only.
"""

from __future__ import annotations

import ast
import calendar
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_multimodal as rm  # noqa: E402
from validation import replay_seasonal_residual as rsr  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_FULL_STACK = HAS_NUMPY and HAS_TORCH

REPLAY_MODULE_PATH = REPO_ROOT / "validation" / "replay_seasonal_residual.py"
FORBIDDEN_IMPORT_MODULES = frozenset({
    "seasonal_residual",
    "score_seasonal_residual",
    "scripts.seasonal_residual",
    "scripts.score_seasonal_residual",
    "multimodal_train",
    "multimodal_fields",
    "physical_fields",
    "multimodal_score",
    "scripts.multimodal_train",
    "scripts.multimodal_fields",
    "scripts.physical_fields",
    "scripts.multimodal_score",
})
_MOCK_USER = "mock_operator"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(list(header))
        for row in rows:
            writer.writerow(list(row))


def _make_pred_rows(
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    truth_slice: Sequence[float],
    pred_fn: Optional[Any] = None,
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for variant, step in rsr.EXPECTED_VAR_STEPS:
        for month in range(1, rsr.N_MONTHS + 1):
            t_val = float(truth_slice[month - 1])
            p_val = t_val + 0.01 * step if pred_fn is None else float(pred_fn(variant, step, month, t_val))
            rows.append([
                year, month, ocean_seed, adapter_seed,
                variant, step, repr(t_val), repr(p_val),
            ])
    return rows


def _dummy_expected_metrics() -> Dict[Tuple[str, int, str], Dict[str, float]]:
    out: Dict[Tuple[str, int, str], Dict[str, float]] = {}
    for idx, (variant, step) in enumerate(rsr.EXPECTED_VAR_STEPS):
        for s_idx, season in enumerate(rsr.ALL_SEASON_NAMES):
            base = 0.25 + 0.01 * idx + 0.001 * s_idx
            out[(variant, step, season)] = {
                "rmse": base,
                "r": 0.65,
                "mae": base * 0.8,
                "bias": 0.01,
                "sd_ratio": 0.95,
            }
    return out


def _metrics_rows_from_dict(
    metrics: Mapping[Tuple[str, int, str], Dict[str, float]],
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for variant, step in rsr.EXPECTED_VAR_STEPS:
        members = rsr.EXPECTED_BASE_MEMBERS if variant == "raw" else rsr.N_ENSEMBLE_MEMBERS
        trainable = rsr.EXPECTED_RESIDUAL_TRAINABLE[variant]
        for season in rsr.ALL_SEASON_NAMES:
            windows = rsr.EXPECTED_WINDOWS_ALL if season == "ALL" else rsr.EXPECTED_N_YEARS
            vals = metrics[(variant, step, season)]
            rows.append([
                variant,
                str(step),
                season,
                str(rsr.EXPECTED_N_YEARS),
                str(windows),
                str(members),
                str(trainable),
                repr(vals["rmse"]),
                repr(vals["r"]),
                repr(vals["mae"]),
                repr(vals["bias"]),
                repr(vals["sd_ratio"]),
            ])
    return rows


def _build_minimal_reference_dir(
    ref_root: Path,
    truth_all: Any,
    include_optional_cols: bool = True,
    ref_code_sha: Optional[Mapping[str, str]] = None,
) -> Dict[Tuple[int, int], str]:
    shas: Dict[Tuple[int, int], str] = {}
    for ocean_seed in rsr.OCEAN_SEEDS:
        for month in range(1, rsr.N_MONTHS + 1):
            entry_dir = ref_root / f"L{rsr.LEAD_MONTHS:02d}-M{month:02d}-S{ocean_seed}"
            header = (
                ["year", "month", "lead", "seed", "truth", "pre", "post"]
                if include_optional_cols
                else ["year", "truth", "post"]
            )
            rows: List[List[Any]] = []
            for year in range(rsr.TRAIN_FIRST_YEAR, rsr.TRAIN_LAST_YEAR + 1):
                flat_idx = (year - rsr.TRAIN_FIRST_YEAR) * rsr.N_MONTHS + (month - 1)
                t_val = float(truth_all[flat_idx])
                post_val = t_val + 0.1 * (ocean_seed - 41) + 0.02 * month
                if include_optional_cols:
                    rows.append([
                        year, month, rsr.LEAD_MONTHS, ocean_seed,
                        repr(t_val), repr(post_val + 0.05), repr(post_val),
                    ])
                else:
                    rows.append([year, repr(t_val), repr(post_val)])
            pred_path = entry_dir / "predictions.csv"
            _write_csv(pred_path, header, rows)
            pred_sha = _sha256_file(pred_path)
            shas[(ocean_seed, month)] = pred_sha
            meta: Dict[str, Any] = {
                "status": "completed",
                "smoke": False,
                "error": None,
                "lead": rsr.LEAD_MONTHS,
                "seed": ocean_seed,
                "month": month,
                "predictions_sha256": pred_sha,
            }
            if ref_code_sha is not None:
                meta["code_sha256"] = dict(ref_code_sha)
            _write_json(entry_dir / "run.json", meta)
    return shas


def _make_synthetic_base_fields(np_mod: Any, seed: int = 19) -> Dict[str, Any]:
    rng = np_mod.random.RandomState(seed)
    years = np_mod.repeat(np_mod.arange(rm.TRAIN_FIRST_YEAR, rm.TRAIN_LAST_YEAR + 1, dtype=np_mod.int64), 12)
    months = np_mod.tile(np_mod.arange(1, 13, dtype=np_mod.int64), 34)
    stamps = np_mod.arange(rm.FIRST_ATM_STAMP, rm.LAST_ATM_STAMP + 1, dtype=np_mod.int64)
    window = (
        np_mod.arange(rm.N_SAMPLES, dtype=np_mod.int64)[:, None]
        + np_mod.arange(3, dtype=np_mod.int64)[None, :]
    )
    ocean = rng.normal(0.0, 0.5, size=(rm.N_SAMPLES, 3, 2, 24, 72)).astype(np_mod.float32)
    t_idx = np_mod.arange(rm.N_SAMPLES, dtype=np_mod.float64)
    truth = (
        0.9 * np_mod.sin(2.0 * np_mod.pi * years / 3.7 + 0.35 * months)
        + 0.25 * np_mod.cos(0.17 * t_idx)
    ).astype(np_mod.float32)

    s_idx = np_mod.arange(rm.N_ATM_MONTHS, dtype=np_mod.float64)
    slp = (
        1013.0
        + 3.0 * np_mod.sin(0.29 * s_idx)[:, None, None]
        + rng.normal(0.0, 1.5, (rm.N_ATM_MONTHS, 9, 39))
    ).astype(np_mod.float64)
    olr = (
        240.0
        + 12.0 * np_mod.cos(0.31 * s_idx)[:, None, None]
        + rng.normal(0.0, 5.0, (rm.N_ATM_MONTHS, 17, 77))
    ).astype(np_mod.float64)
    olr5 = (
        240.0
        + 12.0 * np_mod.sin(0.23 * s_idx)[:, None, None]
        + rng.normal(0.0, 5.0, (rm.N_ATM_MONTHS, 9, 39))
    ).astype(np_mod.float64)
    soi = np_mod.clip(
        1.8 * np_mod.sin(0.41 * s_idx) + rng.normal(0.0, 0.8, (rm.N_ATM_MONTHS,)),
        -10.0,
        10.0,
    ).astype(np_mod.float64)
    return {
        "ocean": ocean,
        "truth": truth,
        "year": years,
        "month": months,
        "stamps": stamps,
        "window": window,
        "slp": slp,
        "olr": olr,
        "olr5": olr5,
        "soi": soi,
    }


def _make_synthetic_physical_fields(np_mod: Any, seed: int = 23) -> Dict[str, Any]:
    rng = np_mod.random.RandomState(seed)
    wind_stamps = np_mod.arange(rm.FIRST_ATM_STAMP, rm.LAST_ATM_STAMP + 1, dtype=np_mod.int64)
    salt_stamps = np_mod.arange(rm.FIRST_SALT_STAMP, rm.LAST_SALT_STAMP + 1, dtype=np_mod.int64)
    window = (
        np_mod.arange(rm.N_SAMPLES, dtype=np_mod.int64)[:, None]
        + np_mod.arange(3, dtype=np_mod.int64)[None, :]
    )
    days = np_mod.array(
        [calendar.monthrange(int(st) // 12, (int(st) % 12) + 1)[1] for st in wind_stamps],
        dtype=np_mod.int64,
    )
    wind = np_mod.full((rm.N_ATM_MONTHS, rm.WIND_MAX_DAYS, rm.WIND_LON_BANDS), np_mod.nan, dtype=np_mod.float64)
    for k, nd in enumerate(days):
        wind[k, : int(nd), :] = (
            1.2 * np_mod.sin(0.37 * k)
            + rng.normal(0.0, 2.0, size=(int(nd), rm.WIND_LON_BANDS))
        )
    s_idx = np_mod.arange(rm.N_ATM_MONTHS, dtype=np_mod.float64)
    salt = np_mod.empty((rm.N_ATM_MONTHS, 2, 11, 31), dtype=np_mod.float64)
    salt[:, 0] = 34.5 + 0.4 * np_mod.sin(0.27 * s_idx)[:, None, None] + rng.normal(0.0, 0.2, (rm.N_ATM_MONTHS, 11, 31))
    salt[:, 1] = 0.6 + 0.1 * np_mod.cos(0.33 * s_idx)[:, None, None] + rng.normal(0.0, 0.05, (rm.N_ATM_MONTHS, 11, 31))
    weight = np_mod.ones((rm.N_ATM_MONTHS, 2, 11, 31), dtype=np_mod.float64)
    return {
        "wind": wind,
        "days": days,
        "salt": salt,
        "weight": weight,
        "wind_stamps": wind_stamps,
        "salt_stamps": salt_stamps,
        "window": window,
    }


def _rewrite_json_sha(task_dir: Path, field_name: str, file_name: str) -> None:
    meta_path = task_dir / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta[field_name] = _sha256_file(task_dir / file_name)
    _write_json(meta_path, meta)


def _assert_no_leaks(
    testcase: unittest.TestCase,
    text: str,
    forbidden_paths: Sequence[Path] = (),
) -> None:
    testcase.assertIsNone(re.search(r"[A-Za-z]:[\\/]", text), msg=f"Drive path leaked: {text!r}")
    testcase.assertNotIn("\\\\", text, msg=f"UNC path leaked: {text!r}")
    testcase.assertIsNone(
        re.search(r"(?<![A-Za-z0-9._-])/[A-Za-z0-9_.-]+/", text),
        msg=f"POSIX path leaked: {text!r}",
    )
    testcase.assertIsNone(re.search(r"Y(?:19|20)\d{2}", text), msg=f"Tagged year leaked: {text!r}")
    testcase.assertIsNone(
        re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", text),
        msg=f"Bare year leaked: {text!r}",
    )
    testcase.assertNotIn(_MOCK_USER.lower(), text.lower(), msg=f"Username leaked: {text!r}")
    for raw_path in forbidden_paths:
        s = str(raw_path)
        if len(s) >= 4:
            testcase.assertNotIn(s.lower(), text.lower(), msg=f"Forbidden path leaked: {text!r}")


class TestPureHelpersAndSchemas(unittest.TestCase):
    """Pure-Python tests that run cleanly under ``python -S -B``."""

    def test_ast_isolation_and_lazy_imports(self) -> None:
        source = REPLAY_MODULE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(REPLAY_MODULE_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, FORBIDDEN_IMPORT_MODULES)
                    for part in alias.name.split("."):
                        self.assertNotIn(part, FORBIDDEN_IMPORT_MODULES)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod, FORBIDDEN_IMPORT_MODULES)
                for part in mod.split("."):
                    self.assertNotIn(part, FORBIDDEN_IMPORT_MODULES)
                for alias in node.names:
                    qualified = f"{mod}.{alias.name}" if mod else alias.name
                    self.assertNotIn(alias.name, FORBIDDEN_IMPORT_MODULES)
                    self.assertNotIn(qualified, FORBIDDEN_IMPORT_MODULES)
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    self.assertNotEqual(func.id, "run_command")
                elif isinstance(func, ast.Attribute):
                    self.assertNotEqual(func.attr, "run_command")
                if node.args:
                    is_dyn = (
                        (isinstance(func, ast.Name) and func.id == "__import__")
                        or (isinstance(func, ast.Attribute) and func.attr == "import_module")
                    )
                    first = node.args[0]
                    if is_dyn and isinstance(first, ast.Constant) and isinstance(first.value, str):
                        self.assertNotIn(first.value, FORBIDDEN_IMPORT_MODULES)

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], ("numpy", "torch", "models", "scripts", "pytest"))
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                self.assertNotIn(top, ("numpy", "torch", "models", "scripts", "pytest"))

    def test_residual_constants_and_schema_contract(self) -> None:
        self.assertEqual(rsr.EXPECTED_SCHEMA_VERSION, "seasonal-residual-run-v1")
        self.assertEqual(rsr.EXPECTED_ADAPTERS_SCHEMA, "seasonal-residual-adapters-v1")
        self.assertEqual(len(rsr.EXPECTED_CODE_KEYS), 9)
        self.assertIn("seasonal_residual.py", rsr.EXPECTED_CODE_KEYS)
        self.assertIn("score_grid.py", rsr.EXPECTED_CODE_KEYS)
        self.assertEqual(rsr.BACKBONE_FROZEN_STAGES, ("loaded", "pre_save", "post_save", "post_replay"))
        self.assertEqual(rsr.ZERO_INIT_KEYS, ("max_z_abs_diff", "max_delta_abs_diff", "max_pred_abs_diff"))
        self.assertEqual(rsr.RESIDUAL_VARIANTS, ("ocean", "joint", "both", "shift", "both_shift"))
        self.assertEqual(rsr.RESIDUAL_BASE_VARIANTS, ("ocean", "joint", "shift"))
        self.assertEqual(rsr.RESIDUAL_PHYSICAL_VARIANTS, ("both", "both_shift"))
        self.assertEqual(len(rsr.EXPECTED_VAR_STEPS), 16)
        self.assertEqual(rsr.EXPECTED_PRED_ROWS, 192)
        self.assertEqual(rsr.EXPECTED_METRICS_ROWS, 208)
        self.assertEqual(
            rsr.EXPECTED_METRICS_HEADER,
            [
                "variant", "step", "season", "n_years", "windows", "members",
                "trainable", "rmse", "r", "mae", "bias", "sd_ratio",
            ],
        )
        for variant, count in rsr.EXPECTED_RESIDUAL_TRAINABLE.items():
            self.assertEqual(rm.EXPECTED_TRAINABLE_PARAMS[variant], count)

    def test_sharding_partitions_and_invalid_rejected(self) -> None:
        for shard_count in (1, 2, 3, 4, 18, 25):
            seen: List[int] = []
            for shard_index in range(shard_count):
                years = rsr.assigned_years(shard_count, shard_index)
                for year in years:
                    self.assertEqual((year - 2000) % shard_count, shard_index)
                seen.extend(years)
            self.assertEqual(len(seen), len(rsr.TEST_YEARS))
            self.assertEqual(sorted(seen), list(rsr.TEST_YEARS))

        for bad_count, bad_idx in ((0, 0), (-1, 0), (4, -1), (4, 4), (True, 0), (2, False), (2.0, 0)):
            with self.assertRaises(rsr.VerificationError):
                rsr.assigned_years(bad_count, bad_idx)

    def test_cli_parser_and_sanitized_invalid_args(self) -> None:
        parser = rsr._build_parser()
        args = parser.parse_args([
            "--runs-root", "r",
            "--fields", "f.npz",
            "--physical-fields", "p.npz",
            "--pooled", "pool",
            "--reference", "ref",
            "--scores", "sc",
            "--shard-count", "4",
            "--shard-index", "2",
            "--threads", "2",
        ])
        self.assertEqual(args.runs_root, Path("r"))
        self.assertEqual(args.reference, Path("ref"))
        self.assertEqual(args.scores, Path("sc"))
        self.assertEqual(args.shard_count, 4)
        self.assertEqual(args.shard_index, 2)
        self.assertEqual(args.threads, 2)

        with self.assertRaises(rsr.VerificationError):
            parser.parse_args([
                "--runs-root", "r",
                "--fields", "f.npz",
                "--physical-fields", "p.npz",
                "--pooled", "pool",
            ])

        base_args = [
            "--runs-root", "r",
            "--fields", "f.npz",
            "--physical-fields", "p.npz",
            "--pooled", "pool",
            "--reference", "ref",
        ]
        bad_invocations = [
            base_args + ["--shard-count", f"/srv/fixtures/{_MOCK_USER}/Y2005"],
            base_args + ["--shard-count", f"X:\\fixtures\\{_MOCK_USER}\\2005"],
            base_args + ["--bad_2005"],
            base_args[:-2],
        ]
        with mock.patch("getpass.getuser", return_value=_MOCK_USER), mock.patch.dict(
            os.environ, {"USERNAME": _MOCK_USER, "USER": _MOCK_USER}, clear=False
        ):
            for argv in bad_invocations:
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = rsr.main(argv)
                self.assertEqual(rc, 1)
                self.assertEqual(out_buf.getvalue(), "")
                err_text = err_buf.getvalue()
                self.assertTrue(err_text.startswith("FAIL "))
                self.assertEqual(len(err_text.strip().splitlines()), 1)
                _assert_no_leaks(self, err_text)

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc_help = rsr.main(["--help"])
            self.assertEqual(rc_help, 0)

    def test_sanitize_error_strips_paths_user_and_years(self) -> None:
        forbidden = Path(f"X:/fixtures/MockProject/{_MOCK_USER}")
        exc = ValueError(
            f"Failed at X:\\fixtures\\MockProject\\{_MOCK_USER}\\Y2005-S42 "
            f"and /srv/fixtures/MockProject/{_MOCK_USER}/2005 "
            "and \\\\fileserver\\fixtures\\MockProject\\1999 "
            "for fold_2005_S42 and err2005"
        )
        with mock.patch("getpass.getuser", return_value=_MOCK_USER), mock.patch.dict(
            os.environ, {"USERNAME": _MOCK_USER, "USER": _MOCK_USER}, clear=False
        ):
            cleaned = rsr.sanitize_error(exc, [forbidden])
        self.assertIn("fold_<year>_S42", cleaned)
        self.assertIn("err<year>", cleaned)
        self.assertEqual(len(cleaned.splitlines()), 1)
        _assert_no_leaks(self, cleaned, [forbidden])

    def test_parse_predictions_csv_192_rows_and_rejections(self) -> None:
        truth = [0.1 * m for m in range(1, 13)]
        valid_rows = _make_pred_rows(2000, 42, 101, truth)
        self.assertEqual(len(valid_rows), 192)

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "predictions.csv"
            _write_csv(pred_path, rsr.EXPECTED_PRED_HEADER, valid_rows)
            parsed = rsr.parse_predictions_csv(pred_path, 2000, 42, 101, truth)
            self.assertEqual(len(parsed), 192)

            # Missing row.
            _write_csv(pred_path, rsr.EXPECTED_PRED_HEADER, valid_rows[:-1])
            with self.assertRaises(rsr.VerificationError):
                rsr.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Duplicate row.
            _write_csv(pred_path, rsr.EXPECTED_PRED_HEADER, valid_rows[:-1] + [valid_rows[0]])
            with self.assertRaises(rsr.VerificationError):
                rsr.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Unknown variant extra row.
            extra = list(valid_rows[0])
            extra[4] = "no_slp"
            _write_csv(pred_path, rsr.EXPECTED_PRED_HEADER, valid_rows + [extra])
            with self.assertRaises(rsr.VerificationError):
                rsr.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Wrong header.
            _write_csv(pred_path, ["bad"] + rsr.EXPECTED_PRED_HEADER[1:], valid_rows)
            with self.assertRaises(rsr.VerificationError):
                rsr.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Wrong column count.
            bad_col = [list(r) for r in valid_rows]
            bad_col[0] = bad_col[0][:-1]
            _write_csv(pred_path, rsr.EXPECTED_PRED_HEADER, bad_col)
            with self.assertRaises(rsr.VerificationError):
                rsr.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Wrong year / seed / month / non-finite / truth drift.
            for idx, col, val in (
                (0, 0, 2001),
                (0, 2, 43),
                (0, 3, 102),
                (0, 1, 13),
                (0, 7, "nan"),
                (0, 6, repr(truth[0] + 2e-5)),
            ):
                mut = [list(r) for r in valid_rows]
                mut[idx][col] = val
                _write_csv(pred_path, rsr.EXPECTED_PRED_HEADER, mut)
                with self.assertRaises(rsr.VerificationError):
                    rsr.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

    def test_validate_metrics_csv_208_rows_and_rejections(self) -> None:
        expected = _dummy_expected_metrics()
        base_rows = _metrics_rows_from_dict(expected)
        self.assertEqual(len(base_rows), 208)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            _write_csv(path, rsr.EXPECTED_METRICS_HEADER, base_rows)
            self.assertEqual(rsr.validate_metrics_csv(path, expected), 0.0)

            # Pass within 1e-7 tolerance (+5e-8).
            within = [list(r) for r in base_rows]
            within[0][7] = f"{float(within[0][7]) + 5e-8:.12f}"
            _write_csv(path, rsr.EXPECTED_METRICS_HEADER, within)
            err = rsr.validate_metrics_csv(path, expected)
            self.assertLessEqual(err, rsr.METRICS_TOL)
            self.assertGreater(err, 4e-8)

            # 207 and 209 rows rejected.
            _write_csv(path, rsr.EXPECTED_METRICS_HEADER, base_rows[:-1])
            with self.assertRaises(rsr.VerificationError):
                rsr.validate_metrics_csv(path, expected)
            extra = ["monthly_ocean", "0", "ALL", "18", "216", "3", "0", "0.5", "0.5", "0.4", "0.0", "0.9"]
            _write_csv(path, rsr.EXPECTED_METRICS_HEADER, base_rows + [extra])
            with self.assertRaises(rsr.VerificationError):
                rsr.validate_metrics_csv(path, expected)

            idx_joint = next(i for i, r in enumerate(base_rows) if r[0] == "joint" and r[1] == "60" and r[2] == "JFM")
            idx_all = next(i for i, r in enumerate(base_rows) if r[0] == "joint" and r[1] == "60" and r[2] == "ALL")
            idx_raw = next(i for i, r in enumerate(base_rows) if r[0] == "raw")

            # Reject unknown variants, wrong members/windows/n_years/trainable/step/drift/floats.
            mutations: List[Tuple[int, int, str]] = [
                (0, 0, "monthly_ocean"),
                (0, 0, "no_slp"),
                (idx_raw, 5, "9"),
                (idx_joint, 5, "3"),
                (idx_all, 4, "18"),
                (idx_joint, 4, "216"),
                (idx_joint, 3, "17"),
                (idx_joint, 6, "999"),
                (idx_raw, 1, "20"),
                (idx_joint, 1, "10"),
                (idx_joint, 1, "060"),
                (0, 7, "0.25_0"),
                (0, 7, " 0.25 "),
                (0, 7, "nan"),
                (0, 7, repr(float(base_rows[0][7]) + 2e-7)),
            ]
            for r_idx, c_idx, bad_val in mutations:
                mut = [list(r) for r in base_rows]
                mut[r_idx][c_idx] = bad_val
                _write_csv(path, rsr.EXPECTED_METRICS_HEADER, mut)
                with self.assertRaises(rsr.VerificationError):
                    rsr.validate_metrics_csv(path, expected)

            # Duplicate row (exact and leading-zero string).
            dup = [list(r) for r in base_rows]
            dup[1] = list(dup[0])
            _write_csv(path, rsr.EXPECTED_METRICS_HEADER, dup)
            with self.assertRaises(rsr.VerificationError):
                rsr.validate_metrics_csv(path, expected)

            # Wrong header and column count.
            _write_csv(path, rsr.EXPECTED_METRICS_HEADER[:-1] + ["bad"], base_rows)
            with self.assertRaises(rsr.VerificationError):
                rsr.validate_metrics_csv(path, expected)
            bad_cols = [list(r) for r in base_rows]
            bad_cols[0] = bad_cols[0][:-1]
            _write_csv(path, rsr.EXPECTED_METRICS_HEADER, bad_cols)
            with self.assertRaises(rsr.VerificationError):
                rsr.validate_metrics_csv(path, expected)


@unittest.skipUnless(HAS_NUMPY, "numpy unavailable")
class TestReferenceAndScoringNumpy(unittest.TestCase):
    """NumPy-only tests for ensemble-mean-first scoring and 34-year reference loading."""

    def test_compute_ensemble_metrics_ensemble_mean_first_vs_score_first(self) -> None:
        import numpy as np

        truth_by_ym = {
            (year, month): float(np.sin(0.45 * (year - 2000) + 0.3 * month))
            for year in rsr.TEST_YEARS
            for month in range(1, 13)
        }
        raw_offsets = [-1.0, 0.0, 1.0]
        adapted_offsets = [-1.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        member_preds: Dict[Tuple[str, int, int, int], List[float]] = {}
        score_first_rmse: Dict[Tuple[str, int, str], float] = {}

        for variant, step in rsr.EXPECTED_VAR_STEPS:
            offsets = raw_offsets if variant == "raw" else adapted_offsets
            for m_idx, season in enumerate(rsr.SEASONS, start=1):
                for year in rsr.TEST_YEARS:
                    center = 0.99 * truth_by_ym[(year, m_idx)]
                    member_preds[(variant, step, year, m_idx)] = [center + off for off in offsets]
                indiv_rmses = [
                    float(np.sqrt(np.mean([
                        ((0.99 * truth_by_ym[(y, m_idx)] + off) - truth_by_ym[(y, m_idx)]) ** 2
                        for y in rsr.TEST_YEARS
                    ])))
                    for off in offsets
                ]
                score_first_rmse[(variant, step, season)] = float(np.mean(indiv_rmses))

        metrics = rsr.compute_ensemble_metrics(member_preds, truth_by_ym)
        self.assertEqual(len(metrics), 208)
        self.assertLess(metrics[("joint", 60, "JFM")]["rmse"], 0.05)
        self.assertGreater(score_first_rmse[("joint", 60, "JFM")], 0.5)
        self.assertAlmostEqual(
            metrics[("joint", 60, "ALL")]["rmse"],
            float(np.mean([metrics[("joint", 60, sea)]["rmse"] for sea in rsr.SEASONS])),
            places=12,
        )

        # Reject score-first metrics CSV.
        wrong = {k: dict(v) for k, v in metrics.items()}
        wrong[("joint", 60, "JFM")]["rmse"] = score_first_rmse[("joint", 60, "JFM")]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "score_first.csv"
            _write_csv(p, rsr.EXPECTED_METRICS_HEADER, _metrics_rows_from_dict(wrong))
            with self.assertRaises(rsr.VerificationError):
                rsr.validate_metrics_csv(p, metrics)

        # Reject wrong member counts and zero variance.
        bad_raw = dict(member_preds)
        bad_raw[("raw", 0, 2000, 1)] = [0.1] * 9
        with self.assertRaises(rsr.VerificationError):
            rsr.compute_ensemble_metrics(bad_raw, truth_by_ym)

        bad_joint = dict(member_preds)
        bad_joint[("joint", 60, 2000, 1)] = [0.1] * 3
        with self.assertRaises(rsr.VerificationError):
            rsr.compute_ensemble_metrics(bad_joint, truth_by_ym)

        const_preds = {
            k: [0.5] * (3 if k[0] == "raw" else 9)
            for k in member_preds
        }
        with self.assertRaises(rsr.VerificationError):
            rsr.compute_ensemble_metrics(const_preds, truth_by_ym)

    def test_load_reference_forecasts_all_34_years_and_validations(self) -> None:
        import numpy as np

        n_samples = (rsr.TRAIN_LAST_YEAR - rsr.TRAIN_FIRST_YEAR + 1) * rsr.N_MONTHS
        truth_all = np.zeros((n_samples,), dtype=np.float32)
        for y in range(rsr.TRAIN_FIRST_YEAR, rsr.TRAIN_LAST_YEAR + 1):
            for m in range(1, rsr.N_MONTHS + 1):
                idx = (y - rsr.TRAIN_FIRST_YEAR) * rsr.N_MONTHS + (m - 1)
                truth_all[idx] = np.float32(1.0 if ((y + m) % 2 == 0) else -1.0)
        base_fields = {"truth": truth_all}
        ref_code_sha = {"train_grid.py": "c" * 64}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _fresh(name: str, code_sha: Optional[Mapping[str, str]] = ref_code_sha) -> Path:
                dest = root / name
                _build_minimal_reference_dir(dest, truth_all, ref_code_sha=code_sha)
                return dest

            good = _fresh("good")
            loaded, shas = rsr._load_reference_forecasts_with_shas(good, base_fields)
            self.assertEqual(len(loaded), len(rsr.OCEAN_SEEDS) * rsr.N_MONTHS * 34)
            self.assertEqual(len(shas), len(rsr.OCEAN_SEEDS) * rsr.N_MONTHS)
            # Confirm post.pt is not required inside reference directories.
            self.assertFalse((good / "L07-M01-S42" / "post.pt").exists())

            # Missing training year (1984 and 1999) and missing test year (2017) rejected.
            for drop_year in (1984, 1999, 2017):
                d = _fresh(f"drop_{drop_year}")
                p_csv = d / "L07-M01-S42" / "predictions.csv"
                rows = list(csv.reader(p_csv.read_text(encoding="utf-8").splitlines()))
                _write_csv(p_csv, rows[0], [r for r in rows[1:] if int(r[0]) != drop_year])
                _rewrite_json_sha(d / "L07-M01-S42", "predictions_sha256", "predictions.csv")
                with self.assertRaises(rsr.VerificationError):
                    rsr.load_reference_forecasts(d, base_fields)

            # Tampered training-period truth (1984..1999) rejected.
            d_tr = _fresh("bad_train_truth")
            p_csv = d_tr / "L07-M01-S42" / "predictions.csv"
            rows = list(csv.reader(p_csv.read_text(encoding="utf-8").splitlines()))
            rows[1][4] = repr(float(rows[1][4]) + 0.01)
            _write_csv(p_csv, rows[0], rows[1:])
            _rewrite_json_sha(d_tr / "L07-M01-S42", "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                rsr.load_reference_forecasts(d_tr, base_fields)

            # Mean-preserving year swap (2000 vs 2001) rejected.
            d_sy = _fresh("swap_year")
            p_csv = d_sy / "L07-M01-S42" / "predictions.csv"
            rows = list(csv.reader(p_csv.read_text(encoding="utf-8").splitlines()))
            i0 = next(i for i, r in enumerate(rows[1:], 1) if int(r[0]) == 2000)
            i1 = next(i for i, r in enumerate(rows[1:], 1) if int(r[0]) == 2001)
            rows[i0][4], rows[i1][4] = rows[i1][4], rows[i0][4]
            _write_csv(p_csv, rows[0], rows[1:])
            _rewrite_json_sha(d_sy / "L07-M01-S42", "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                rsr.load_reference_forecasts(d_sy, base_fields)

            # Mean-preserving month swap (M01 vs M02) rejected.
            d_sm = _fresh("swap_month")
            p1 = d_sm / "L07-M01-S42" / "predictions.csv"
            p2 = d_sm / "L07-M02-S42" / "predictions.csv"
            r1 = list(csv.reader(p1.read_text(encoding="utf-8").splitlines()))
            r2 = list(csv.reader(p2.read_text(encoding="utf-8").splitlines()))
            for a_row, b_row in zip(r1[1:], r2[1:]):
                a_row[4], b_row[4] = b_row[4], a_row[4]
            _write_csv(p1, r1[0], r1[1:])
            _write_csv(p2, r2[0], r2[1:])
            for sub in ("L07-M01-S42", "L07-M02-S42"):
                _rewrite_json_sha(d_sm / sub, "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                rsr.load_reference_forecasts(d_sm, base_fields)

            # Extra/out-of-range years (1983, 2018, 9999) and duplicate year rejected.
            for extra_y in (1983, 2018, 9999, 2017):
                d_ex = _fresh(f"extra_{extra_y}")
                p_csv = d_ex / "L07-M01-S42" / "predictions.csv"
                rows = list(csv.reader(p_csv.read_text(encoding="utf-8").splitlines()))
                ex_row = list(rows[-1])
                ex_row[0] = str(extra_y)
                _write_csv(p_csv, rows[0], rows[1:] + [ex_row])
                _rewrite_json_sha(d_ex / "L07-M01-S42", "predictions_sha256", "predictions.csv")
                with self.assertRaises(rsr.VerificationError):
                    rsr.load_reference_forecasts(d_ex, base_fields)

            # failed.json, smoke: true, bad status/seed/month/lead/sha/code_sha256 rejected.
            d_fail = _fresh("failed")
            _write_json(d_fail / "L07-M01-S42" / "failed.json", {"status": "failed"})
            with self.assertRaises(rsr.VerificationError):
                rsr.load_reference_forecasts(d_fail, base_fields)

            for key, bad_val in (
                ("smoke", True),
                ("status", "running"),
                ("seed", 43),
                ("month", 2),
                ("lead", 6),
                ("predictions_sha256", "0" * 64),
                ("code_sha256", {"train_grid.py": "d" * 64}),
            ):
                d_m = _fresh(f"meta_{key}")
                mp = d_m / "L07-M01-S42" / "run.json"
                meta = json.loads(mp.read_text(encoding="utf-8"))
                meta[key] = bad_val
                _write_json(mp, meta)
                with self.assertRaises(rsr.VerificationError):
                    rsr.load_reference_forecasts(d_m, base_fields)

            # start_month fallback accepted; mismatched start_month rejected.
            d_start = _fresh("start_month")
            mp = d_start / "L07-M01-S42" / "run.json"
            meta = json.loads(mp.read_text(encoding="utf-8"))
            meta["start_month"] = meta.pop("month")
            _write_json(mp, meta)
            self.assertIn((42, 1, 2000), rsr.load_reference_forecasts(d_start, base_fields))
            meta["start_month"] = 2
            _write_json(mp, meta)
            with self.assertRaises(rsr.VerificationError):
                rsr.load_reference_forecasts(d_start, base_fields)

            # Optional identity column mismatch and non-finite pre rejected.
            d_col = _fresh("bad_col")
            p_csv = d_col / "L07-M01-S42" / "predictions.csv"
            rows = list(csv.reader(p_csv.read_text(encoding="utf-8").splitlines()))
            rows[1][3] = "99"
            _write_csv(p_csv, rows[0], rows[1:])
            _rewrite_json_sha(d_col / "L07-M01-S42", "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                rsr.load_reference_forecasts(d_col, base_fields)

            d_pre = _fresh("bad_pre")
            p_csv = d_pre / "L07-M01-S42" / "predictions.csv"
            rows = list(csv.reader(p_csv.read_text(encoding="utf-8").splitlines()))
            rows[1][5] = "nan"
            _write_csv(p_csv, rows[0], rows[1:])
            _rewrite_json_sha(d_pre / "L07-M01-S42", "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                rsr.load_reference_forecasts(d_pre, base_fields)


@unittest.skipUnless(HAS_FULL_STACK, "numpy/torch unavailable")
class TestEndToEndResidualReplay(unittest.TestCase):
    """End-to-end synthetic replay & scoring tests with real adapters and dummy frozen backbone."""

    @classmethod
    def setUpClass(cls) -> None:
        import numpy as np
        import torch
        from torch import nn
        from models.multimodal import FusionAdapter
        from models.physical import PhysicalAdapter

        class DummyBackbone(nn.Module):
            def __init__(self, seed: int) -> None:
                super().__init__()
                gen = torch.Generator().manual_seed(seed)
                self.proj = nn.Linear(2, 32)
                self.month_emb = nn.Linear(2, 32, bias=False)
                self.head = nn.Linear(32, 1)
                with torch.no_grad():
                    self.proj.weight.copy_(torch.randn(32, 2, generator=gen) * 0.25)
                    self.proj.bias.copy_(torch.randn(32, generator=gen) * 0.1)
                    self.month_emb.weight.copy_(torch.randn(32, 2, generator=gen) * 0.15)
                    self.head.weight.copy_(torch.randn(1, 32, generator=gen) * 0.35)
                    self.head.bias.fill_(0.12 * (seed - 41))
                self.eval()
                self.requires_grad_(False)

            def tokens(self, x: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
                spatial = x.mean(dim=(3, 4))
                ang = (month.to(dtype=x.dtype) - 1.0) * (2.0 * np.pi / 12.0)
                cal = torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1)
                return self.proj(spatial) + self.month_emb(cal).unsqueeze(1)

            def decode(self, z: torch.Tensor) -> torch.Tensor:
                return self.head(z.mean(dim=1)).squeeze(-1)

        cls._dummy_cls = DummyBackbone
        cls._tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls._tmpdir.name)

        base_fields = _make_synthetic_base_fields(np, seed=29)
        phys_fields = _make_synthetic_physical_fields(np, seed=31)
        base_dir = root / "mm-fields"
        base_dir.mkdir()
        base_path = base_dir / "fields.npz"
        np.savez(str(base_path), **base_fields)
        base_sha = _sha256_file(base_path)
        _write_json(base_dir / "run.json", {
            "schema_version": "multimodal_fields_v1",
            "status": "completed",
            "fields_npz": base_path.name,
            "fields_npz_sha256": base_sha,
            "shapes": {k: [int(d) for d in v.shape] for k, v in base_fields.items()},
        })

        phys_dir = root / "phys-fields"
        phys_dir.mkdir()
        phys_path = phys_dir / "fields.npz"
        np.savez(str(phys_path), **phys_fields)
        phys_sha = _sha256_file(phys_path)
        _write_json(phys_dir / "run.json", {
            "schema_version": "physical_fields_v1",
            "status": "completed",
            "fields_npz": phys_path.name,
            "fields_sha256": phys_sha,
            "shapes": {k: [int(d) for d in v.shape] for k, v in phys_fields.items()},
            "dtypes": {k: str(v.dtype) for k, v in phys_fields.items()},
        })

        pooled_dir = root / "pooled"
        pooled_dir.mkdir()
        post_shas: Dict[int, str] = {}
        backbones: Dict[int, Any] = {}
        for oseed in rsr.OCEAN_SEEDS:
            sdir = pooled_dir / f"S{oseed}"
            sdir.mkdir()
            bb = DummyBackbone(oseed)
            post_path = sdir / "post.pt"
            torch.save(bb.state_dict(), str(post_path))
            post_shas[oseed] = _sha256_file(post_path)
            _write_json(sdir / "run.json", {
                "schema_version": "pooled_ocean_v1",
                "status": "completed",
                "smoke": False,
                "seed": oseed,
                "weights_sha256": {"post": post_shas[oseed]},
            })
            backbones[oseed] = bb

        cached_folds: Dict[int, Dict[str, Any]] = {}
        cached_ocean: Dict[Tuple[int, int], Dict[str, Any]] = {}
        with torch.no_grad():
            for year in rsr.TEST_YEARS:
                atm_fold = rm.standardize_atm_test(base_fields, year)
                phys_fold = rm.standardize_physical_test(phys_fields, year, base_fields=base_fields)
                cached_folds[year] = {
                    "train": atm_fold["train"],
                    "test": atm_fold["test"],
                    "slp": torch.from_numpy(np.ascontiguousarray(atm_fold["slp"], dtype=np.float32)),
                    "olr": torch.from_numpy(np.ascontiguousarray(atm_fold["olr"], dtype=np.float32)),
                    "olr5": torch.from_numpy(np.ascontiguousarray(atm_fold["olr5"], dtype=np.float32)),
                    "soi": torch.from_numpy(np.ascontiguousarray(atm_fold["soi"], dtype=np.float32)),
                    "wind": torch.from_numpy(np.ascontiguousarray(phys_fold["wind"], dtype=np.float32)),
                    "days": torch.from_numpy(np.ascontiguousarray(phys_fold["days"], dtype=np.int64)),
                    "salt": torch.from_numpy(np.ascontiguousarray(phys_fold["salt"], dtype=np.float32)),
                }
                tr_idx, te_idx = atm_fold["train"], atm_fold["test"]
                for oseed in rsr.OCEAN_SEEDS:
                    bb = backbones[oseed]
                    z_tr = rm._cache_tokens(np, torch, bb, base_fields["ocean"][tr_idx], base_fields["month"][tr_idx])
                    z_te = rm._cache_tokens(np, torch, bb, base_fields["ocean"][te_idx], base_fields["month"][te_idx])
                    scale = rm._compute_expected_scale(torch, z_tr)
                    base_pooled = bb.decode(z_te)
                    cached_ocean[(year, oseed)] = {
                        "z_test": z_te,
                        "scale": scale,
                        "base_pooled": base_pooled,
                    }

        # Build 36 full 34-year reference dirs (no post.pt required).
        ref_dir = root / "reference"
        ref_dir.mkdir()
        ref_post: Dict[Tuple[int, int, int], float] = {}
        ref_shas_by_seed: Dict[int, Dict[str, str]] = {s: {} for s in rsr.OCEAN_SEEDS}
        ref_code_sha = {"train_grid.py": "c" * 64}
        for oseed in rsr.OCEAN_SEEDS:
            for month in range(1, rsr.N_MONTHS + 1):
                rname = f"L{rsr.LEAD_MONTHS:02d}-M{month:02d}-S{oseed}"
                entry_dir = ref_dir / rname
                rows = []
                for year in range(rm.TRAIN_FIRST_YEAR, rm.TRAIN_LAST_YEAR + 1):
                    flat_idx = (year - rm.TRAIN_FIRST_YEAR) * 12 + (month - 1)
                    t_val = float(base_fields["truth"][flat_idx])
                    if year in rsr.TEST_YEARS:
                        bp = float(cached_ocean[(year, oseed)]["base_pooled"][month - 1].item())
                        post_val = 0.7 * t_val + 0.3 * bp + 0.45 + 0.11 * (oseed - 42) + 0.03 * month
                    else:
                        post_val = 0.8 * t_val + 0.25 + 0.05 * (oseed - 42) + 0.02 * month
                    ref_post[(oseed, month, year)] = post_val
                    rows.append([
                        year, month, rsr.LEAD_MONTHS, oseed,
                        repr(t_val), repr(post_val + 0.06), repr(post_val),
                    ])
                pred_path = entry_dir / "predictions.csv"
                _write_csv(pred_path, ["year", "month", "lead", "seed", "truth", "pre", "post"], rows)
                pred_sha = _sha256_file(pred_path)
                ref_shas_by_seed[oseed][rname] = pred_sha
                _write_json(entry_dir / "run.json", {
                    "status": "completed",
                    "smoke": False,
                    "error": None,
                    "lead": rsr.LEAD_MONTHS,
                    "seed": oseed,
                    "month": month,
                    "code_sha256": ref_code_sha,
                    "predictions_sha256": pred_sha,
                })

        # Build all 162 tasks with exact real manifest schema.
        code_sha = {k: f"{i:064x}" for i, k in enumerate(rsr.EXPECTED_CODE_KEYS, start=1)}
        runs_root = root / "runs"
        runs_root.mkdir()
        member_preds: Dict[Tuple[str, int, int, int], List[float]] = {
            (v, s, y, m): []
            for v, s in rsr.EXPECTED_VAR_STEPS
            for y in rsr.TEST_YEARS
            for m in range(1, 13)
        }
        truth_by_ym: Dict[Tuple[int, int], float] = {}

        with torch.no_grad():
            for year in rsr.TEST_YEARS:
                fold = cached_folds[year]
                truth_list = [float(base_fields["truth"][int(i)]) for i in fold["test"]]
                for m in range(1, 13):
                    truth_by_ym[(year, m)] = truth_list[m - 1]
                for oseed in rsr.OCEAN_SEEDS:
                    bb = backbones[oseed]
                    oc = cached_ocean[(year, oseed)]
                    z_test, scale, base_pooled = oc["z_test"], oc["scale"], oc["base_pooled"]
                    p_ref_vals = [ref_post[(oseed, m, year)] for m in range(1, 13)]
                    p_ref_t = torch.tensor(p_ref_vals, dtype=torch.float32)
                    for m in range(1, 13):
                        member_preds[("raw", 0, year, m)].append(p_ref_vals[m - 1])

                    for aseed in rsr.ADAPTER_SEEDS:
                        task_id = (year - 2000) * 9 + (oseed - 42) * 3 + (aseed - 101)
                        task_name = f"Y{year}-S{oseed}-A{aseed}"
                        tdir = runs_root / task_name
                        tdir.mkdir()
                        adapters_dict: Dict[str, Dict[int, Dict[str, Any]]] = {}
                        param_counts: Dict[str, Dict[str, int]] = {}
                        csv_rows: List[List[Any]] = [
                            [year, m, oseed, aseed, "raw", 0, repr(truth_list[m - 1]), repr(p_ref_vals[m - 1])]
                            for m in range(1, 13)
                        ]
                        for v_idx, variant in enumerate(rsr.RESIDUAL_VARIANTS):
                            is_phys = variant in rsr.RESIDUAL_PHYSICAL_SET
                            step_map: Dict[int, Dict[str, Any]] = {}
                            for step in rsr.STEPS:
                                ad = (
                                    PhysicalAdapter(variant, init_seed=aseed)
                                    if is_phys
                                    else FusionAdapter(variant, init_seed=aseed)
                                )
                                if variant not in param_counts:
                                    total_p = sum(int(p.numel()) for p in ad.parameters())
                                    train_p = sum(int(p.numel()) for p in ad.parameters() if p.requires_grad)
                                    param_counts[variant] = {"total": total_p, "trainable": train_p}
                                gen = torch.Generator().manual_seed(100000 + task_id * 100 + v_idx * 10 + step)
                                out_layer = ad.base.out_proj if is_phys else ad.out_proj
                                out_layer.weight.copy_(torch.randn(out_layer.weight.shape, generator=gen) * 0.45)
                                out_layer.bias.copy_(torch.randn(out_layer.bias.shape, generator=gen) * 0.15)
                                ad.eval()
                                if is_phys:
                                    z_out = ad(
                                        z_test, fold["slp"], fold["olr"], fold["olr5"],
                                        fold["soi"], scale, fold["wind"], fold["days"], fold["salt"],
                                    )
                                else:
                                    z_out = ad(
                                        z_test, fold["slp"], fold["olr"], fold["olr5"],
                                        fold["soi"], scale,
                                    )
                                pred = p_ref_t + (bb.decode(z_out) - base_pooled)
                                for m in range(1, 13):
                                    pv = float(pred[m - 1].item())
                                    csv_rows.append([
                                        year, m, oseed, aseed, variant, step,
                                        repr(truth_list[m - 1]), repr(pv),
                                    ])
                                    member_preds[(variant, step, year, m)].append(pv)
                                step_map[int(step)] = {
                                    k: v.detach().cpu().clone()
                                    for k, v in ad.state_dict().items()
                                }
                            adapters_dict[variant] = step_map

                        adapters_path = tdir / "adapters.pt"
                        torch.save({
                            "schema_version": rsr.EXPECTED_ADAPTERS_SCHEMA,
                            "task_id": task_id,
                            "year": year,
                            "ocean_seed": oseed,
                            "adapter_seed": aseed,
                            "lead": rsr.LEAD_MONTHS,
                            "smoke": False,
                            "variants": list(rsr.RESIDUAL_VARIANTS),
                            "steps": list(rsr.STEPS),
                            "primary_step": rsr.PRIMARY_STEP,
                            "scale": scale.detach().cpu().clone(),
                            "adapters": adapters_dict,
                        }, str(adapters_path))
                        pred_path = tdir / "predictions.csv"
                        _write_csv(pred_path, rsr.EXPECTED_PRED_HEADER, csv_rows)

                        _write_json(tdir / "run.json", {
                            "schema_version": rsr.EXPECTED_SCHEMA_VERSION,
                            "adapters_schema": rsr.EXPECTED_ADAPTERS_SCHEMA,
                            "status": "completed",
                            "smoke": False,
                            "task_id": task_id,
                            "task_name": task_name,
                            "year": year,
                            "ocean_seed": oseed,
                            "adapter_seed": aseed,
                            "lead": rsr.LEAD_MONTHS,
                            "variants": list(rsr.RESIDUAL_VARIANTS),
                            "steps": list(rsr.STEPS),
                            "primary_step": rsr.PRIMARY_STEP,
                            "n_train": (year - 1985) * 12,
                            "n_test": 12,
                            "train_end_year": year - 2,
                            "param_counts": param_counts,
                            "optimizer": {
                                "name": "AdamW",
                                "lr": 1e-3,
                                "weight_decay": 1e-4,
                                "grad_clip_norm": 1.0,
                                "micro_batch_size": 0,
                                "full_batch_equivalent": True,
                            },
                            "seeds": {
                                "ocean_seed": oseed,
                                "adapter_seed": aseed,
                                "threads": 1,
                                "deterministic_algorithms": True,
                            },
                            "train_losses": {
                                v: {str(s): 0.25 for s in rsr.STEPS}
                                for v in rsr.RESIDUAL_VARIANTS
                            },
                            "zero_init_checks": {
                                v: {
                                    "max_z_abs_diff": 0.0,
                                    "max_delta_abs_diff": 0.0,
                                    "max_pred_abs_diff": 0.0,
                                }
                                for v in rsr.RESIDUAL_VARIANTS
                            },
                            "backbone_frozen_checks": {
                                stage: True for stage in rsr.BACKBONE_FROZEN_STAGES
                            },
                            "reference_truth_max_abs_diff": 0.0,
                            "prediction_rows": rsr.EXPECTED_PRED_ROWS,
                            "code_sha256": code_sha,
                            "fields_sha256": base_sha,
                            "physical_fields_sha256": phys_sha,
                            "post_sha256": post_shas[oseed],
                            "reference_sha256": ref_shas_by_seed[oseed],
                            "adapters_sha256": _sha256_file(adapters_path),
                            "predictions_sha256": _sha256_file(pred_path),
                        })

        scores_dir = root / "scores"
        scores_dir.mkdir()
        metrics = rsr.compute_ensemble_metrics(member_preds, truth_by_ym)
        _write_csv(scores_dir / "metrics.csv", rsr.EXPECTED_METRICS_HEADER, _metrics_rows_from_dict(metrics))

        cls.root = root
        cls.runs_root = runs_root
        cls.fields = base_path
        cls.physical_fields = phys_path
        cls.pooled = pooled_dir
        cls.reference = ref_dir
        cls.scores = scores_dir
        cls.cached_folds = cached_folds
        cls.cached_ocean = cached_ocean
        cls.backbones = backbones
        cls.ref_post = ref_post

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _fake_load_frozen(self, seed_dir: Path, *, expected_seed: Optional[int] = None, repo_root: Any = None) -> Any:
        import torch

        bb = self._dummy_cls(int(expected_seed))
        state = torch.load(str(Path(seed_dir) / "post.pt"), map_location="cpu", weights_only=True)
        bb.load_state_dict(state, strict=True)
        bb.eval()
        bb.requires_grad_(False)
        return bb

    def _run_shard0(
        self,
        runs_root: Optional[Path] = None,
        pooled: Optional[Path] = None,
        reference: Optional[Path] = None,
        scores: Optional[Path] = None,
        shard_index: int = 0,
    ) -> Dict[str, Any]:
        with mock.patch("scripts.pooled_ocean.load_frozen", side_effect=self._fake_load_frozen):
            return rsr.verify_replay(
                runs_root=self.runs_root if runs_root is None else runs_root,
                fields_path=self.fields,
                physical_fields_path=self.physical_fields,
                pooled_dir=self.pooled if pooled is None else pooled,
                reference_dir=self.reference if reference is None else reference,
                scores_dir=scores,
                shard_count=18,
                shard_index=shard_index,
                threads=1,
            )

    def test_zero_init_adapter_equals_reference_p(self) -> None:
        import torch
        from models.multimodal import FusionAdapter

        fold = self.cached_folds[2000]
        oc = self.cached_ocean[(2000, 42)]
        bb = self.backbones[42]
        p_ref_t = torch.tensor([self.ref_post[(42, m, 2000)] for m in range(1, 13)], dtype=torch.float32)
        zero_ad = FusionAdapter("joint", init_seed=101)
        zero_ad.eval()
        with torch.no_grad():
            z_out = zero_ad(oc["z_test"], fold["slp"], fold["olr"], fold["olr5"], fold["soi"], oc["scale"])
            pred_zero = p_ref_t + (bb.decode(z_out) - oc["base_pooled"])
        self.assertTrue(torch.allclose(pred_zero, p_ref_t, atol=1e-6))
        self.assertGreater(float(torch.max(torch.abs(p_ref_t - oc["base_pooled"])).item()), 0.1)

    def test_four_shards_and_scores_cli_pass(self) -> None:
        forbidden = [self.runs_root, self.fields, self.physical_fields, self.pooled, self.reference, self.scores]
        totals = {"years": 0, "tasks": 0, "weights": 0, "predictions": 0}
        with mock.patch("scripts.pooled_ocean.load_frozen", side_effect=self._fake_load_frozen), mock.patch(
            "getpass.getuser", return_value=_MOCK_USER
        ), mock.patch.dict(os.environ, {"USERNAME": _MOCK_USER, "USER": _MOCK_USER}, clear=False):
            for shard_i in range(4):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = rsr.main([
                        "--runs-root", str(self.runs_root),
                        "--fields", str(self.fields),
                        "--physical-fields", str(self.physical_fields),
                        "--pooled", str(self.pooled),
                        "--reference", str(self.reference),
                        "--shard-count", "4",
                        "--shard-index", str(shard_i),
                        "--threads", "1",
                    ])
                self.assertEqual(rc, 0, msg=err_buf.getvalue())
                self.assertEqual(err_buf.getvalue(), "")
                line = out_buf.getvalue()
                self.assertTrue(line.startswith("PASS "))
                self.assertIn("max_score_err=skipped", line)
                _assert_no_leaks(self, line, forbidden)
                kv = dict(tok.split("=") for tok in line.strip().split()[1:])
                for k in totals:
                    totals[k] += int(kv[k])
                self.assertLessEqual(float(kv["max_err"]), rsr.REPLAY_TOL)

            self.assertEqual(totals, {"years": 18, "tasks": 162, "weights": 2430, "predictions": 31104})

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = rsr.main([
                    "--runs-root", str(self.runs_root),
                    "--fields", str(self.fields),
                    "--physical-fields", str(self.physical_fields),
                    "--pooled", str(self.pooled),
                    "--reference", str(self.reference),
                    "--scores", str(self.scores),
                    "--shard-count", "4",
                    "--shard-index", "0",
                    "--threads", "1",
                ])
            self.assertEqual(rc, 0, msg=err_buf.getvalue())
            line = out_buf.getvalue()
            self.assertTrue(line.startswith("PASS "))
            self.assertNotIn("max_score_err=skipped", line)
            _assert_no_leaks(self, line, forbidden)
            kv = dict(tok.split("=") for tok in line.strip().split()[1:])
            self.assertLessEqual(float(kv["max_score_err"]), rsr.METRICS_TOL)

    def test_formula_and_unshifted_test_input_rejections(self) -> None:
        import torch
        from models.multimodal import FusionAdapter
        from models.physical import PhysicalAdapter

        victim = self.runs_root / "Y2000-S42-A101"
        orig_preds = (victim / "predictions.csv").read_bytes()
        orig_run = (victim / "run.json").read_bytes()
        fold = self.cached_folds[2000]
        oc = self.cached_ocean[(2000, 42)]
        bb = self.backbones[42]
        p_ref_t = torch.tensor([self.ref_post[(42, m, 2000)] for m in range(1, 13)], dtype=torch.float32)

        def restore() -> None:
            (victim / "predictions.csv").write_bytes(orig_preds)
            (victim / "run.json").write_bytes(orig_run)

        try:
            # 1. Old formula f(Adapter(z)) rejected.
            pl = torch.load(str(victim / "adapters.pt"), map_location="cpu", weights_only=True)
            ad = FusionAdapter("joint", init_seed=101)
            ad.load_state_dict(pl["adapters"]["joint"][60], strict=True)
            ad.eval()
            with torch.no_grad():
                old_pred = bb.decode(ad(oc["z_test"], fold["slp"], fold["olr"], fold["olr5"], fold["soi"], oc["scale"]))
            rows = list(csv.reader(orig_preds.decode("utf-8").splitlines()))
            for r in rows[1:]:
                if r[4] == "joint" and int(r[5]) == 60:
                    r[7] = repr(float(old_pred[int(r[1]) - 1].item()))
            _write_csv(victim / "predictions.csv", rows[0], rows[1:])
            _rewrite_json_sha(victim, "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0()
            restore()

            # 2. Shifted test inputs for shift and both_shift rejected.
            for variant in ("shift", "both_shift"):
                is_phys = variant == "both_shift"
                ad = PhysicalAdapter(variant, init_seed=101) if is_phys else FusionAdapter(variant, init_seed=101)
                ad.load_state_dict(pl["adapters"][variant][60], strict=True)
                ad.eval()
                with torch.no_grad():
                    if is_phys:
                        z_out = ad(
                            oc["z_test"],
                            torch.roll(fold["slp"], 1, 0),
                            torch.roll(fold["olr"], 1, 0),
                            torch.roll(fold["olr5"], 1, 0),
                            torch.roll(fold["soi"], 1, 0),
                            oc["scale"],
                            torch.roll(fold["wind"], 1, 0),
                            torch.roll(fold["days"], 1, 0),
                            torch.roll(fold["salt"], 1, 0),
                        )
                    else:
                        z_out = ad(
                            oc["z_test"],
                            torch.roll(fold["slp"], 1, 0),
                            torch.roll(fold["olr"], 1, 0),
                            torch.roll(fold["olr5"], 1, 0),
                            torch.roll(fold["soi"], 1, 0),
                            oc["scale"],
                        )
                    sh_pred = p_ref_t + (bb.decode(z_out) - oc["base_pooled"])
                rows = list(csv.reader(orig_preds.decode("utf-8").splitlines()))
                for r in rows[1:]:
                    if r[4] == variant and int(r[5]) == 60:
                        r[7] = repr(float(sh_pred[int(r[1]) - 1].item()))
                _write_csv(victim / "predictions.csv", rows[0], rows[1:])
                _rewrite_json_sha(victim, "predictions_sha256", "predictions.csv")
                with self.assertRaises(rsr.VerificationError):
                    self._run_shard0()
                restore()
        finally:
            restore()

    def test_cross_month_and_cross_seed_alignment_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)

            # 1. Swap post between reference M01 and M02.
            ref_m = troot / "ref_m"
            shutil.copytree(self.reference, ref_m)
            p1, p2 = ref_m / "L07-M01-S42" / "predictions.csv", ref_m / "L07-M02-S42" / "predictions.csv"
            r1 = list(csv.reader(p1.read_text(encoding="utf-8").splitlines()))
            r2 = list(csv.reader(p2.read_text(encoding="utf-8").splitlines()))
            for a_row, b_row in zip(r1[1:], r2[1:]):
                a_row[6], b_row[6] = b_row[6], a_row[6]
            _write_csv(p1, r1[0], r1[1:])
            _write_csv(p2, r2[0], r2[1:])
            for sub in ("L07-M01-S42", "L07-M02-S42"):
                _rewrite_json_sha(ref_m / sub, "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0(reference=ref_m)

            # 2. Swap post between reference S42 and S43.
            ref_s = troot / "ref_s"
            shutil.copytree(self.reference, ref_s)
            p1, p2 = ref_s / "L07-M01-S42" / "predictions.csv", ref_s / "L07-M01-S43" / "predictions.csv"
            r1 = list(csv.reader(p1.read_text(encoding="utf-8").splitlines()))
            r2 = list(csv.reader(p2.read_text(encoding="utf-8").splitlines()))
            for a_row, b_row in zip(r1[1:], r2[1:]):
                a_row[6], b_row[6] = b_row[6], a_row[6]
            _write_csv(p1, r1[0], r1[1:])
            _write_csv(p2, r2[0], r2[1:])
            for sub in ("L07-M01-S42", "L07-M01-S43"):
                _rewrite_json_sha(ref_s / sub, "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0(reference=ref_s)

            # 3. Wrong ocean seed backbone (S43 post.pt placed into S42 with updated SHAs).
            pooled_sw = troot / "pooled_sw"
            shutil.copytree(self.pooled, pooled_sw)
            shutil.copy2(pooled_sw / "S43" / "post.pt", pooled_sw / "S42" / "post.pt")
            new_sha = _sha256_file(pooled_sw / "S42" / "post.pt")
            s42_mp = pooled_sw / "S42" / "run.json"
            s42_meta = json.loads(s42_mp.read_text(encoding="utf-8"))
            s42_meta["weights_sha256"]["post"] = new_sha
            _write_json(s42_mp, s42_meta)
            runs_sw = troot / "runs_sw"
            for oseed in rsr.OCEAN_SEEDS:
                for aseed in rsr.ADAPTER_SEEDS:
                    name = f"Y2000-S{oseed}-A{aseed}"
                    shutil.copytree(self.runs_root / name, runs_sw / name)
                    if oseed == 42:
                        mp = runs_sw / name / "run.json"
                        m = json.loads(mp.read_text(encoding="utf-8"))
                        m["post_sha256"] = new_sha
                        _write_json(mp, m)
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0(runs_root=runs_sw, pooled=pooled_sw)

        # 4. Swap two months inside a task's predictions.csv.
        victim = self.runs_root / "Y2000-S42-A101"
        orig_preds = (victim / "predictions.csv").read_bytes()
        orig_run = (victim / "run.json").read_bytes()
        try:
            rows = list(csv.reader(orig_preds.decode("utf-8").splitlines()))
            i1 = next(i for i, r in enumerate(rows[1:], 1) if r[4] == "joint" and int(r[5]) == 60 and int(r[1]) == 1)
            i2 = next(i for i, r in enumerate(rows[1:], 1) if r[4] == "joint" and int(r[5]) == 60 and int(r[1]) == 2)
            rows[i1][7], rows[i2][7] = rows[i2][7], rows[i1][7]
            _write_csv(victim / "predictions.csv", rows[0], rows[1:])
            _rewrite_json_sha(victim, "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0()
        finally:
            (victim / "predictions.csv").write_bytes(orig_preds)
            (victim / "run.json").write_bytes(orig_run)

    def test_manifest_and_reference_sha_rejections(self) -> None:
        victim = self.runs_root / "Y2000-S42-A101"
        orig_run = (victim / "run.json").read_bytes()
        orig_meta = json.loads(orig_run.decode("utf-8"))

        def restore() -> None:
            (victim / "run.json").write_bytes(orig_run)
            failed = victim / "failed.json"
            if failed.exists():
                failed.unlink()

        try:
            # Tamper a 1984..1999 training-period post value in L07-M01-S42/predictions.csv
            # leaving test years 2000..2017 untouched and updating reference run.json SHA.
            with tempfile.TemporaryDirectory() as tmp:
                ref_tr = Path(tmp) / "ref_train_tamper"
                shutil.copytree(self.reference, ref_tr)
                p_csv = ref_tr / "L07-M01-S42" / "predictions.csv"
                rows = list(csv.reader(p_csv.read_text(encoding="utf-8").splitlines()))
                self.assertEqual(int(rows[1][0]), 1984)
                rows[1][6] = repr(float(rows[1][6]) + 0.5)
                _write_csv(p_csv, rows[0], rows[1:])
                _rewrite_json_sha(ref_tr / "L07-M01-S42", "predictions_sha256", "predictions.csv")
                with self.assertRaises(rsr.VerificationError):
                    self._run_shard0(reference=ref_tr)

            # Single-field manifest mutations.
            def _bad_meta(**updates: Any) -> Dict[str, Any]:
                m = json.loads(orig_run.decode("utf-8"))
                for k, v in updates.items():
                    if v is rsr._UNSET:
                        m.pop(k, None)
                    else:
                        m[k] = v
                return m

            bad_code_missing = dict(orig_meta["code_sha256"])
            bad_code_missing.pop("score_grid.py")
            bad_code_extra = dict(orig_meta["code_sha256"])
            bad_code_extra["extra.py"] = "f" * 64
            bad_code_drift = dict(orig_meta["code_sha256"])
            bad_code_drift["seasonal_residual.py"] = "e" * 64
            bad_ref_sha = dict(orig_meta["reference_sha256"])
            bad_ref_sha["L07-M01-S42"] = "0" * 64
            bad_ref_short = dict(orig_meta["reference_sha256"])
            bad_ref_short.pop("L07-M12-S42")
            bad_frozen = dict(orig_meta["backbone_frozen_checks"])
            bad_frozen["post_replay"] = False
            bad_pcount = json.loads(json.dumps(orig_meta["param_counts"]))
            bad_pcount["joint"]["trainable"] = 999
            bad_zinit = json.loads(json.dumps(orig_meta["zero_init_checks"]))
            bad_zinit["joint"]["max_z_abs_diff"] = 1e-8

            bad_manifests = [
                _bad_meta(reference_sha256=rsr._UNSET),
                _bad_meta(reference_sha256=bad_ref_short),
                _bad_meta(reference_sha256=bad_ref_sha),
                _bad_meta(schema_version="wrong-v1"),
                _bad_meta(adapters_schema="wrong-adapters-v1"),
                _bad_meta(code_sha256=bad_code_missing),
                _bad_meta(code_sha256=bad_code_extra),
                _bad_meta(code_sha256=bad_code_drift),
                _bad_meta(variants=list(reversed(orig_meta["variants"]))),
                _bad_meta(smoke=True),
                _bad_meta(status="running"),
                _bad_meta(fields_sha256="0" * 64),
                _bad_meta(physical_fields_sha256="0" * 64),
                _bad_meta(post_sha256="0" * 64),
                _bad_meta(predictions_sha256="0" * 64),
                _bad_meta(adapters_sha256="0" * 64),
                _bad_meta(backbone_frozen_checks=bad_frozen),
                _bad_meta(param_counts=bad_pcount),
                _bad_meta(zero_init_checks=bad_zinit),
                _bad_meta(reference_truth_max_abs_diff=1e-3),
            ]
            for bad in bad_manifests:
                _write_json(victim / "run.json", bad)
                with self.assertRaises(rsr.VerificationError):
                    self._run_shard0()
                restore()

            _write_json(victim / "failed.json", {"status": "failed"})
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0()
            restore()
        finally:
            restore()

    def test_adapters_payload_and_replay_rejections(self) -> None:
        import torch

        victim = self.runs_root / "Y2000-S42-A101"
        orig_ad = (victim / "adapters.pt").read_bytes()
        orig_preds = (victim / "predictions.csv").read_bytes()
        orig_run = (victim / "run.json").read_bytes()

        def restore() -> None:
            (victim / "adapters.pt").write_bytes(orig_ad)
            (victim / "predictions.csv").write_bytes(orig_preds)
            (victim / "run.json").write_bytes(orig_run)

        def mutate_ad(fn: Any) -> None:
            pl = torch.load(str(victim / "adapters.pt"), map_location="cpu", weights_only=True)
            fn(pl)
            torch.save(pl, str(victim / "adapters.pt"))
            _rewrite_json_sha(victim, "adapters_sha256", "adapters.pt")

        try:
            adapter_mutators: List[Any] = [
                lambda p: p.pop("lead"),
                lambda p: p.__setitem__("schema_version", "wrong-v1"),
                lambda p: p.__setitem__("smoke", True),
                lambda p: p["adapters"]["joint"].__setitem__("20", p["adapters"]["joint"].pop(20)),
                lambda p: p["adapters"]["joint"].__setitem__(True, p["adapters"]["joint"].pop(20)),
                lambda p: p["adapters"].pop("joint"),
                lambda p: p["adapters"].__setitem__("no_slp", p["adapters"]["joint"]),
                lambda p: p["adapters"]["joint"][60].__setitem__("out_proj.bias", torch.zeros((31,), dtype=torch.float32)),
                lambda p: p["adapters"]["joint"][60]["out_proj.bias"].__setitem__(0, float("nan")),
                lambda p: p["adapters"]["joint"][60]["slp_encoder.dct_h"].add_(1e-4),
                lambda p: p["adapters"]["both"][60]["tag_wind"].add_(1e-4),
                lambda p: p["scale"].add_(2e-5),
            ]
            for fn in adapter_mutators:
                mutate_ad(fn)
                with self.assertRaises(rsr.VerificationError):
                    self._run_shard0()
                restore()

            # Single adapted prediction error > 1e-5.
            rows = list(csv.reader(orig_preds.decode("utf-8").splitlines()))
            for r in rows[1:]:
                if r[4] == "joint" and int(r[5]) == 60 and int(r[1]) == 1:
                    r[7] = repr(float(r[7]) + 2e-5)
                    break
            _write_csv(victim / "predictions.csv", rows[0], rows[1:])
            _rewrite_json_sha(victim, "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0()
            restore()

            # raw mismatch with P + sanitized FAIL CLI output.
            rows = list(csv.reader(orig_preds.decode("utf-8").splitlines()))
            rows[1][7] = repr(float(rows[1][7]) + 2e-4)
            _write_csv(victim / "predictions.csv", rows[0], rows[1:])
            _rewrite_json_sha(victim, "predictions_sha256", "predictions.csv")
            with mock.patch("scripts.pooled_ocean.load_frozen", side_effect=self._fake_load_frozen), mock.patch(
                "getpass.getuser", return_value=_MOCK_USER
            ), mock.patch.dict(os.environ, {"USERNAME": _MOCK_USER, "USER": _MOCK_USER}, clear=False):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = rsr.main([
                        "--runs-root", str(self.runs_root),
                        "--fields", str(self.fields),
                        "--physical-fields", str(self.physical_fields),
                        "--pooled", str(self.pooled),
                        "--reference", str(self.reference),
                        "--shard-count", "18",
                        "--shard-index", "0",
                    ])
            self.assertEqual(rc, 1)
            self.assertEqual(out_buf.getvalue(), "")
            self.assertTrue(err_buf.getvalue().startswith("FAIL "))
            _assert_no_leaks(self, err_buf.getvalue(), [self.runs_root, self.fields, self.reference])
            restore()
        finally:
            restore()

    def test_scores_rejections(self) -> None:
        # 1. scores/failed.json rejected.
        with tempfile.TemporaryDirectory() as tmp:
            sc_fail = Path(tmp) / "scores_fail"
            shutil.copytree(self.scores, sc_fail)
            _write_json(sc_fail / "failed.json", {"status": "failed"})
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0(scores=sc_fail)

            # 2. metrics.csv drift (+2e-7 > 1e-7) rejected.
            sc_drift = Path(tmp) / "scores_drift"
            shutil.copytree(self.scores, sc_drift)
            m_csv = sc_drift / "metrics.csv"
            rows = list(csv.reader(m_csv.read_text(encoding="utf-8").splitlines()))
            rows[1][7] = repr(float(rows[1][7]) + 2e-7)
            _write_csv(m_csv, rows[0], rows[1:])
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0(scores=sc_drift)

        # 3. Cross-adapter raw mismatch on skipped shard year caught by _verify_scores.
        victim = self.runs_root / "Y2000-S42-A102"
        orig_preds = (victim / "predictions.csv").read_bytes()
        orig_run = (victim / "run.json").read_bytes()
        try:
            rows = list(csv.reader(orig_preds.decode("utf-8").splitlines()))
            rows[1][7] = repr(float(rows[1][7]) + 1e-3)
            _write_csv(victim / "predictions.csv", rows[0], rows[1:])
            _rewrite_json_sha(victim, "predictions_sha256", "predictions.csv")
            with self.assertRaises(rsr.VerificationError):
                self._run_shard0(scores=self.scores, shard_index=1)
        finally:
            (victim / "predictions.csv").write_bytes(orig_preds)
            (victim / "run.json").write_bytes(orig_run)


if __name__ == "__main__":
    unittest.main()
