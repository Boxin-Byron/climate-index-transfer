"""Unit and end-to-end synthetic tests for ``validation.replay_multimodal``.

All tests use synthetic data only and never touch real climate archives.
Optional dependency guards apply strictly to ``numpy`` and ``torch``; project
modules are imported directly.
"""

from __future__ import annotations

import ast
import calendar
import contextlib
import csv
import getpass
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import validation.replay_multimodal as replay

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None

FORBIDDEN_IMPORT_MODULES = frozenset({
    "scripts.multimodal_train",
    "scripts.multimodal_fields",
    "scripts.physical_fields",
    "scripts.multimodal_score",
    "multimodal_train",
    "multimodal_fields",
    "physical_fields",
    "multimodal_score",
})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_predictions_csv(path: Path, rows: list) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(replay.EXPECTED_PRED_HEADER)
        writer.writerows(rows)


def _make_pred_rows(
    year: int,
    ocean_seed: int,
    adapter_seed: int,
    truth_slice: list,
    pred_fn=None,
) -> list:
    rows = []
    for variant, step in replay.EXPECTED_VAR_STEPS:
        for month in range(1, 13):
            truth_val = float(truth_slice[month - 1])
            if pred_fn is None:
                pred_val = truth_val + 0.01 * step
            else:
                pred_val = float(pred_fn(variant, step, month, truth_val))
            rows.append([
                year, month, ocean_seed, adapter_seed,
                variant, step, f"{truth_val:.10g}", f"{pred_val:.10g}",
            ])
    return rows


def _make_synthetic_base_fields(np, seed: int = 7) -> dict:
    rng = np.random.RandomState(seed)
    year = np.repeat(np.arange(1984, 2018, dtype=np.int64), 12)
    month = np.tile(np.arange(1, 13, dtype=np.int64), 34)
    stamps = np.arange(replay.FIRST_ATM_STAMP, replay.LAST_ATM_STAMP + 1, dtype=np.int64)
    window = (
        np.arange(replay.N_SAMPLES, dtype=np.int64)[:, None]
        + np.arange(3, dtype=np.int64)[None, :]
    )
    ocean = rng.normal(0.0, 0.5, size=(replay.N_SAMPLES, 3, 2, 24, 72)).astype(np.float32)
    truth = rng.normal(0.0, 1.0, size=(replay.N_SAMPLES,)).astype(np.float32)
    # Add calendar-dependent offsets so wrong calendar grouping fails clearly.
    cal = (stamps % 12).astype(np.float64)
    slp = (1010.0 + 0.5 * cal[:, None, None] + rng.normal(0.0, 2.0, size=(410, 9, 39))).astype(np.float64)
    olr = (240.0 + 2.0 * cal[:, None, None] + rng.normal(0.0, 8.0, size=(410, 17, 77))).astype(np.float64)
    olr5 = (240.0 + 1.5 * cal[:, None, None] + rng.normal(0.0, 8.0, size=(410, 9, 39))).astype(np.float64)
    soi = (0.1 * cal + rng.normal(0.0, 1.2, size=(410,))).astype(np.float64)
    soi = np.clip(soi, -10.0, 10.0)
    return {
        "ocean": ocean,
        "truth": truth,
        "year": year,
        "month": month,
        "stamps": stamps,
        "window": window,
        "slp": slp,
        "olr": olr,
        "olr5": olr5,
        "soi": soi,
    }


def _make_synthetic_physical_fields(np, seed: int = 11) -> dict:
    rng = np.random.RandomState(seed)
    wind_stamps = np.arange(replay.FIRST_ATM_STAMP, replay.LAST_ATM_STAMP + 1, dtype=np.int64)
    salt_stamps = np.arange(replay.FIRST_SALT_STAMP, replay.LAST_SALT_STAMP + 1, dtype=np.int64)
    window = (
        np.arange(replay.N_SAMPLES, dtype=np.int64)[:, None]
        + np.arange(3, dtype=np.int64)[None, :]
    )
    days = np.array(
        [calendar.monthrange(int(st) // 12, (int(st) % 12) + 1)[1] for st in wind_stamps],
        dtype=np.int64,
    )
    wind = np.full((410, 31, 8), np.nan, dtype=np.float64)
    for k, nd in enumerate(days):
        cal_m = int(wind_stamps[k] % 12)
        wind[k, :nd, :] = (0.3 * cal_m) + rng.normal(0.0, 3.0, size=(int(nd), 8))

    salt_cal = (salt_stamps % 12).astype(np.float64)
    surf = 34.0 + 0.15 * salt_cal[:, None, None] + rng.normal(0.0, 0.4, size=(410, 11, 31))
    deep = 35.0 + 0.08 * salt_cal[:, None, None] + rng.normal(0.0, 0.4, size=(410, 11, 31))
    salt = np.stack([surf, deep - surf], axis=1).astype(np.float64)
    weight = rng.uniform(0.0, 1.0, size=(410, 2, 11, 31)).astype(np.float64)
    return {
        "wind": wind,
        "days": days,
        "salt": salt,
        "weight": weight,
        "wind_stamps": wind_stamps,
        "salt_stamps": salt_stamps,
        "window": window,
    }


def _save_base_fields_dir(np, target_dir: Path, fields: dict) -> tuple:
    target_dir.mkdir(parents=True, exist_ok=True)
    npz_path = target_dir / "fields.npz"
    np.savez(str(npz_path), **fields)
    sha = _sha256_file(npz_path)
    meta = {
        "schema_version": "multimodal_fields_v1",
        "status": "completed",
        "fields_npz": npz_path.name,
        "fields_npz_sha256": sha,
        "shapes": {k: [int(d) for d in v.shape] for k, v in fields.items()},
    }
    _write_json(target_dir / "run.json", meta)
    return npz_path, sha


def _save_physical_fields_dir(np, target_dir: Path, fields: dict) -> tuple:
    target_dir.mkdir(parents=True, exist_ok=True)
    npz_path = target_dir / "fields.npz"
    np.savez(str(npz_path), **fields)
    sha = _sha256_file(npz_path)
    meta = {
        "schema_version": "physical_fields_v1",
        "status": "completed",
        "fields_npz": npz_path.name,
        "fields_sha256": sha,
        "shapes": {k: [int(d) for d in v.shape] for k, v in fields.items()},
        "dtypes": {k: str(v.dtype) for k, v in fields.items()},
    }
    _write_json(target_dir / "run.json", meta)
    return npz_path, sha


class TestShardingAndPureHelpers(unittest.TestCase):
    """Pure-Python tests that run without numpy or torch."""

    def test_no_forbidden_imports(self) -> None:
        src_path = Path(replay.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, FORBIDDEN_IMPORT_MODULES)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod, FORBIDDEN_IMPORT_MODULES)
                for alias in node.names:
                    qualified = f"{mod}.{alias.name}" if mod else alias.name
                    self.assertNotIn(qualified, FORBIDDEN_IMPORT_MODULES)
                if mod == "models.multimodal":
                    imported = {alias.name for alias in node.names}
                    self.assertNotIn("train_scale", imported)
            elif isinstance(node, ast.Call) and node.args:
                func = node.func
                is_dyn_import = (
                    (isinstance(func, ast.Name) and func.id == "__import__")
                    or (isinstance(func, ast.Attribute) and func.attr == "import_module")
                )
                first = node.args[0]
                if is_dyn_import and isinstance(first, ast.Constant) and isinstance(first.value, str):
                    self.assertNotIn(first.value, FORBIDDEN_IMPORT_MODULES)
        # Ensure module top-level imports remain stdlib-only.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], ("numpy", "torch", "models", "scripts"))
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                self.assertNotIn(root, ("numpy", "torch", "models", "scripts"))

    def test_assigned_years_partitions(self) -> None:
        all_years = list(range(2000, 2018))
        for count in (1, 2, 4, 5, 18):
            seen = []
            for idx in range(count):
                shard = replay.assigned_years(count, idx)
                for y in shard:
                    self.assertEqual((y - 2000) % count, idx)
                seen.extend(shard)
            self.assertEqual(len(seen), len(set(seen)))
            self.assertEqual(sorted(seen), all_years)

    def test_assigned_years_invalid(self) -> None:
        for count, idx in ((0, 0), (-1, 0), (4, -1), (4, 4), (True, 0), (4, False)):
            with self.assertRaises(replay.VerificationError):
                replay.assigned_years(count, idx)

    def test_cli_invalid_shard_exits_nonzero(self) -> None:
        stderr = io.StringIO()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = replay.main([
                "--runs-root", "missing_runs",
                "--fields", "missing_fields.npz",
                "--physical-fields", "missing_phys.npz",
                "--pooled", "missing_pooled",
                "--shard-count", "0",
            ])
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        err_text = stderr.getvalue()
        self.assertEqual(len(err_text.strip().splitlines()), 1)

    def test_predictions_csv_validation(self) -> None:
        truth = [0.1 * m for m in range(1, 13)]
        valid_rows = _make_pred_rows(2000, 42, 101, truth)
        self.assertEqual(len(valid_rows), 912)

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "predictions.csv"
            _write_predictions_csv(pred_path, valid_rows)
            parsed = replay.parse_predictions_csv(pred_path, 2000, 42, 101, truth)
            self.assertEqual(len(parsed), 912)

            # Missing row.
            _write_predictions_csv(pred_path, valid_rows[:-1])
            with self.assertRaises(replay.VerificationError):
                replay.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Duplicate row.
            _write_predictions_csv(pred_path, valid_rows[:-1] + [valid_rows[0]])
            with self.assertRaises(replay.VerificationError):
                replay.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Extra row / unknown variant.
            bad_extra = list(valid_rows[0])
            bad_extra[4] = "unknown_variant"
            _write_predictions_csv(pred_path, valid_rows + [bad_extra])
            with self.assertRaises(replay.VerificationError):
                replay.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Tampered truth (+2e-5 > 1e-5).
            bad_truth = [list(r) for r in valid_rows]
            bad_truth[0][6] = f"{truth[0] + 2e-5:.10g}"
            _write_predictions_csv(pred_path, bad_truth)
            with self.assertRaises(replay.VerificationError):
                replay.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Non-finite pred.
            bad_nan = [list(r) for r in valid_rows]
            bad_nan[0][7] = "nan"
            _write_predictions_csv(pred_path, bad_nan)
            with self.assertRaises(replay.VerificationError):
                replay.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

            # Wrong header.
            with pred_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["bad"] + replay.EXPECTED_PRED_HEADER[1:])
                writer.writerows(valid_rows)
            with self.assertRaises(replay.VerificationError):
                replay.parse_predictions_csv(pred_path, 2000, 42, 101, truth)

    def test_validate_metrics_csv_checks(self) -> None:
        expected = {
            (variant, step, season): {
                "rmse": 0.5,
                "r": 0.7,
                "mae": 0.4,
                "bias": -0.02,
                "sd_ratio": 0.95,
            }
            for variant, step in replay.EXPECTED_VAR_STEPS
            for season in replay.ALL_SEASON_NAMES
        }
        self.assertEqual(len(expected), 988)

        def write_metrics(path: Path, rows: list, header: list = None) -> None:
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(replay.EXPECTED_METRICS_HEADER if header is None else header)
                writer.writerows(rows)

        def make_row(
            variant: str,
            step: int,
            season: str,
            rmse: str = "0.5",
            r_val: str = "0.7",
            mae: str = "0.4",
            bias: str = "-0.02",
            sd_ratio: str = "0.95",
        ) -> list:
            windows = "216" if season == "ALL" else "18"
            members = "3" if variant in ("raw", "monthly_ocean") else "9"
            trainable = str(replay.EXPECTED_TRAINABLE_PARAMS[variant])
            return [
                variant, str(step), season, "18", windows, members,
                trainable, rmse, r_val, mae, bias, sd_ratio,
            ]

        base_rows = [make_row(v, st, sea) for (v, st, sea) in expected.keys()]
        monthly_rows = [
            make_row("monthly_ocean", 0, sea, "0.9", "0.3", "0.8", "0.1", "0.6")
            for sea in replay.ALL_SEASON_NAMES
        ]
        full_rows = base_rows + monthly_rows
        self.assertEqual(len(full_rows), 1001)

        idx_joint = next(i for i, r in enumerate(full_rows) if r[0] == "joint" and r[1] == "60" and r[2] == "JFM")
        idx_joint_all = next(i for i, r in enumerate(full_rows) if r[0] == "joint" and r[1] == "60" and r[2] == "ALL")
        idx_raw = next(i for i, r in enumerate(full_rows) if r[0] == "raw" and r[2] == "JFM")
        idx_mo = next(i for i, r in enumerate(full_rows) if r[0] == "monthly_ocean" and r[2] == "JFM")
        idx_mo_all = next(i for i, r in enumerate(full_rows) if r[0] == "monthly_ocean" and r[2] == "ALL")

        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = Path(tmp) / "metrics.csv"

            # Exact 12-column, 1001-row pass.
            write_metrics(metrics_path, full_rows)
            self.assertEqual(replay.validate_metrics_csv(metrics_path, expected), 0.0)

            # Fail on old 8-column header.
            old_header = ["variant", "step", "season", "rmse", "r", "mae", "bias", "sd_ratio"]
            write_metrics(metrics_path, full_rows, header=old_header)
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            # Fail on wrong row column counts (8, 11, 13).
            for bad_row in (full_rows[0][:8], full_rows[0][:11], full_rows[0] + ["0"]):
                bad_cols = [list(r) for r in full_rows]
                bad_cols[0] = bad_row
                write_metrics(metrics_path, bad_cols)
                with self.assertRaises(replay.VerificationError):
                    replay.validate_metrics_csv(metrics_path, expected)

            # Fail on missing monthly_ocean rows (988 rows or 1000 rows).
            write_metrics(metrics_path, base_rows)
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)
            write_metrics(metrics_path, full_rows[:-1])
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            # Fail on duplicate monthly_ocean row.
            write_metrics(metrics_path, full_rows + [monthly_rows[0]])
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            # Fail on invalid monthly_ocean step values.
            for bad_step in ("", " ", "ref", "1", "60"):
                bad_mo = [list(r) for r in full_rows]
                bad_mo[idx_mo][1] = bad_step
                write_metrics(metrics_path, bad_mo)
                with self.assertRaises(replay.VerificationError):
                    replay.validate_metrics_csv(metrics_path, expected)

            # Fail on empty or non-finite metric cell on monthly_ocean.
            for bad_metric in ("", "nan", "inf"):
                bad_mo = [list(r) for r in full_rows]
                bad_mo[idx_mo][7] = bad_metric
                write_metrics(metrics_path, bad_mo)
                with self.assertRaises(replay.VerificationError):
                    replay.validate_metrics_csv(metrics_path, expected)

            # Fail on wrong n_years (17, 19) on variant and monthly_ocean.
            for row_idx in (idx_joint, idx_mo):
                for bad_ny in ("17", "19"):
                    bad_ny_rows = [list(r) for r in full_rows]
                    bad_ny_rows[row_idx][3] = bad_ny
                    write_metrics(metrics_path, bad_ny_rows)
                    with self.assertRaises(replay.VerificationError):
                        replay.validate_metrics_csv(metrics_path, expected)

            # Fail on wrong windows (216 on JFM, 18 on ALL) on variant and monthly_ocean.
            for row_idx, bad_win in (
                (idx_joint, "216"),
                (idx_joint_all, "18"),
                (idx_mo, "216"),
                (idx_mo_all, "18"),
            ):
                bad_win_rows = [list(r) for r in full_rows]
                bad_win_rows[row_idx][4] = bad_win
                write_metrics(metrics_path, bad_win_rows)
                with self.assertRaises(replay.VerificationError):
                    replay.validate_metrics_csv(metrics_path, expected)

            # Fail on wrong members (3 on variant, 9 on raw, 9 on monthly_ocean).
            for row_idx, bad_mem in (
                (idx_joint, "3"),
                (idx_raw, "9"),
                (idx_mo, "9"),
            ):
                bad_mem_rows = [list(r) for r in full_rows]
                bad_mem_rows[row_idx][5] = bad_mem
                write_metrics(metrics_path, bad_mem_rows)
                with self.assertRaises(replay.VerificationError):
                    replay.validate_metrics_csv(metrics_path, expected)

            # Fail on wrong trainable (521 on joint, 1 on raw, 1 on monthly_ocean).
            for row_idx, bad_trn in (
                (idx_joint, "521"),
                (idx_raw, "1"),
                (idx_mo, "1"),
            ):
                bad_trn_rows = [list(r) for r in full_rows]
                bad_trn_rows[row_idx][6] = bad_trn
                write_metrics(metrics_path, bad_trn_rows)
                with self.assertRaises(replay.VerificationError):
                    replay.validate_metrics_csv(metrics_path, expected)

            # Pass within 1e-7 tolerance (+5e-8).
            within = [list(r) for r in full_rows]
            within[0][7] = f"{0.5 + 5e-8:.12f}"
            write_metrics(metrics_path, within)
            err = replay.validate_metrics_csv(metrics_path, expected)
            self.assertLessEqual(err, replay.METRICS_TOL)
            self.assertGreater(err, 4e-8)

            # Fail on > 1e-7 tamper (+2e-7).
            outside = [list(r) for r in full_rows]
            outside[0][7] = f"{0.5 + 2e-7:.12f}"
            write_metrics(metrics_path, outside)
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            # Fail on non-canonical integer step ("060") and duplicate "60"/"060".
            dup_060 = [list(r) for r in full_rows]
            step60_idx = next(i for i, r in enumerate(dup_060) if r[1] == "60")
            padded = list(dup_060[step60_idx])
            padded[1] = "060"
            write_metrics(metrics_path, dup_060 + [padded])
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            replaced_060 = [list(r) for r in full_rows]
            replaced_060[step60_idx][1] = "060"
            write_metrics(metrics_path, replaced_060)
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            # Fail on underscore or whitespace-padded float cell.
            for bad_num in ("0.5_0", " 0.5 "):
                bad_float = [list(r) for r in full_rows]
                bad_float[0][7] = bad_num
                write_metrics(metrics_path, bad_float)
                with self.assertRaises(replay.VerificationError):
                    replay.validate_metrics_csv(metrics_path, expected)

            # Fail on missing variant/raw row.
            write_metrics(metrics_path, full_rows[1:])
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            # Fail on duplicate variant/raw row.
            write_metrics(metrics_path, full_rows + [full_rows[0]])
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

            # Fail on unknown variant.
            bad_var = make_row("joint", 60, "JFM")
            bad_var[0] = "nonexistent"
            write_metrics(metrics_path, full_rows + [bad_var])
            with self.assertRaises(replay.VerificationError):
                replay.validate_metrics_csv(metrics_path, expected)

    def test_sanitize_error_strips_paths_and_user(self) -> None:
        user = getpass.getuser()
        fake_path = Path(tempfile.gettempdir()) / "secret_dir"
        exc = ValueError(f"failed at {fake_path} for {user} on C:\\private\\data.npz")
        cleaned = replay._sanitize_error(exc, [fake_path])
        self.assertNotIn(str(fake_path), cleaned)
        self.assertNotIn("C:\\private\\data.npz", cleaned)
        if len(user) >= 2:
            self.assertNotIn(user.lower(), cleaned.lower())
        self.assertEqual(len(cleaned.splitlines()), 1)


@unittest.skipUnless(HAS_NUMPY, "numpy unavailable")
class TestStandardizationAndPhysical(unittest.TestCase):
    """NumPy-based tests for causal folds, wind masking/shuffling, salinity lag, and metrics."""

    def test_metrics_header_matches_scorer(self) -> None:
        import scripts.multimodal_score as scorer

        self.assertEqual(len(scorer.METRICS_HEADER), 12)
        self.assertEqual(replay.EXPECTED_METRICS_HEADER, scorer.METRICS_HEADER)
        self.assertEqual(replay.ALL_25_VARIANTS, scorer.VARIANTS)
        self.assertEqual(replay.STEPS, scorer.STEPS)
        self.assertEqual(replay.SEASONS, scorer.SEASONS)

    def test_atm_standardization_and_causality(self) -> None:
        import numpy as np

        fields = _make_synthetic_base_fields(np, seed=3)
        year = 2005
        fold = replay.standardize_atm_test(fields, year)
        n_train = (year - 1985) * 12
        self.assertTrue(np.array_equal(fold["train"], np.arange(0, n_train, dtype=np.int64)))
        self.assertTrue(np.array_equal(
            fold["test"], np.arange((year - 1984) * 12, (year - 1983) * 12, dtype=np.int64)
        ))
        self.assertEqual(fold["slp"].dtype, np.float32)
        self.assertEqual(fold["slp"].shape, (12, 3, 9, 39))
        self.assertEqual(fold["olr"].shape, (12, 3, 17, 77))
        self.assertEqual(fold["olr5"].shape, (12, 3, 9, 39))
        self.assertEqual(fold["soi"].shape, (12, 3, 1))

        # Manual population z-score (ddof=0) on unique training months 0..n_train+1.
        uniq = np.arange(0, n_train + 2, dtype=np.int64)
        stamps = fields["stamps"]
        test_win = fields["window"][fold["test"]]
        for local_i in range(12):
            for slot_j in range(3):
                raw_k = int(test_win[local_i, slot_j])
                cal_m = int(stamps[raw_k] % 12)
                sel = uniq[(stamps[uniq] % 12) == cal_m]
                mu = np.mean(fields["slp"][sel], axis=0, dtype=np.float64)
                sd = np.std(fields["slp"][sel], axis=0, ddof=0, dtype=np.float64)
                exp = ((fields["slp"][raw_k] - mu) / sd).astype(np.float32)
                self.assertTrue(np.allclose(fold["slp"][local_i, slot_j], exp, atol=1e-6, rtol=0.0))

        # Mutate gap-year and post-test raw months; test fold must remain bit-identical.
        mutated = {k: np.array(v, copy=True) for k, v in fields.items()}
        gap_start = n_train + 2
        gap_end = int(fold["test"][0])
        post_start = int(test_win[-1, -1]) + 1
        mutated["slp"][gap_start:gap_end] = 1140.0
        mutated["slp"][post_start:] = 810.0
        mutated["soi"][gap_start:gap_end] = 12.0
        mutated["soi"][post_start:] = -12.0
        fold_mut = replay.standardize_atm_test(mutated, year)
        for key in ("slp", "olr", "olr5", "soi"):
            self.assertTrue(np.array_equal(fold[key], fold_mut[key]))

    def test_daily_wind_mask_leap_shuffle_and_salt_lag(self) -> None:
        import numpy as np

        phys = _make_synthetic_physical_fields(np, seed=5)
        self.assertEqual(int(phys["days"].sum()), 12480)

        # Reject non-NaN trailing invalid wind slot in raw physical NPZ.
        with tempfile.TemporaryDirectory() as tmp:
            bad_phys = {k: np.array(v, copy=True) for k, v in phys.items()}
            feb_idx = int(np.flatnonzero(bad_phys["days"] == 28)[0])
            bad_phys["wind"][feb_idx, 28, 0] = 0.0
            bad_path, _ = _save_physical_fields_dir(np, Path(tmp), bad_phys)
            with self.assertRaises(replay.VerificationError):
                replay.validate_physical_fields(bad_path)

        # Year 2000 includes leap Feb 2000 (29 days); year 2001 includes Feb 2001 (28 days).
        p2000 = replay.standardize_physical_test(phys, 2000)
        p2001 = replay.standardize_physical_test(phys, 2001)
        self.assertEqual(int(p2000["days"][9, 1]), 29)
        self.assertEqual(int(p2001["days"][9, 1]), 28)
        self.assertTrue(np.all(p2000["wind"][9, 1, 29:, :] == 0.0))
        self.assertTrue(np.all(p2001["wind"][9, 1, 28:, :] == 0.0))
        self.assertTrue(np.all(p2000["wind_shuffled"][9, 1, 29:, :] == 0.0))

        # Verify valid-day pooling across leap (29) and non-leap (28) Feb training months.
        uniq = np.arange(0, 182, dtype=np.int64)
        feb_sel = uniq[(phys["wind_stamps"][uniq] % 12) == 1]
        feb_valid = np.concatenate([phys["wind"][k, :int(phys["days"][k]), :] for k in feb_sel], axis=0)
        mu_feb = np.mean(feb_valid, axis=0, dtype=np.float64)
        sd_feb = np.std(feb_valid, axis=0, ddof=0, dtype=np.float64)
        raw_feb2000 = int(phys["window"][p2000["test"][9], 1])
        exp_feb2000 = ((phys["wind"][raw_feb2000, :29, :] - mu_feb) / sd_feb).astype(np.float32)
        self.assertTrue(np.allclose(p2000["wind"][9, 1, :29, :], exp_feb2000, atol=1e-6, rtol=0.0))

        # Verify exact wind_shuffled permutation across 8 bands and overlapping windows.
        global_0 = int(p2000["test"][0])
        n_valid_01 = int(p2000["days"][0, 1])
        expected_perm = np.random.RandomState(20261225 + global_0 + 1).permutation(n_valid_01)
        expected_shuf = p2000["wind"][0, 1, expected_perm, :]
        self.assertTrue(np.array_equal(p2000["wind_shuffled"][0, 1, :n_valid_01, :], expected_shuf))
        # Overlapping raw month 193 appears at (0, 1) and (1, 0).
        self.assertTrue(np.array_equal(p2000["wind_shuffled"][0, 1], p2000["wind_shuffled"][1, 0]))
        # Overlapping raw month 194 appears at (0, 2), (1, 1), and (2, 0).
        self.assertTrue(np.array_equal(p2000["wind_shuffled"][0, 2], p2000["wind_shuffled"][1, 1]))
        self.assertTrue(np.array_equal(p2000["wind_shuffled"][1, 1], p2000["wind_shuffled"][2, 0]))

        # Verify salinity groups by salt_stamps % 12 (1 month earlier than wind_stamps).
        raw_k = int(phys["window"][p2000["test"][0], 0])
        salt_cal = int(phys["salt_stamps"][raw_k] % 12)
        wind_cal = int(phys["wind_stamps"][raw_k] % 12)
        self.assertEqual((salt_cal + 1) % 12, wind_cal)
        sel_salt = uniq[(phys["salt_stamps"][uniq] % 12) == salt_cal]
        sel_wrong = uniq[(phys["salt_stamps"][uniq] % 12) == wind_cal]
        self.assertGreater(sel_salt.size, 0)
        self.assertGreater(sel_wrong.size, 0)
        self.assertEqual(int(np.intersect1d(sel_salt, sel_wrong).size), 0)
        mu_s = np.mean(phys["salt"][sel_salt], axis=0, dtype=np.float64)
        sd_s = np.std(phys["salt"][sel_salt], axis=0, ddof=0, dtype=np.float64)
        exp_salt = ((phys["salt"][raw_k] - mu_s) / sd_s).astype(np.float32)
        self.assertTrue(np.allclose(p2000["salt"][0, 0], exp_salt, atol=1e-6, rtol=0.0))

        mu_w = np.mean(phys["salt"][sel_wrong], axis=0, dtype=np.float64)
        sd_w = np.std(phys["salt"][sel_wrong], axis=0, ddof=0, dtype=np.float64)
        self.assertFalse(np.allclose(mu_s, mu_w, atol=1e-6, rtol=0.0))
        self.assertFalse(np.allclose(sd_s, sd_w, atol=1e-6, rtol=0.0))
        wrong_salt = ((phys["salt"][raw_k] - mu_w) / sd_w).astype(np.float32)
        self.assertGreater(float(np.max(np.abs(p2000["salt"][0, 0] - wrong_salt))), 1e-2)

    def test_compute_ensemble_metrics_closed_form(self) -> None:
        import numpy as np

        truth_by_ym = {
            (year, month): float(year - 2008) + 0.1 * month
            for year in replay.TEST_YEARS
            for month in range(1, 13)
        }
        member_preds = {}
        # Ensemble mean equals 2.0 * truth + 1.0 exactly (member offsets cancel out).
        offsets = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
        for variant, step in replay.EXPECTED_VAR_STEPS:
            for year in replay.TEST_YEARS:
                for month in range(1, 13):
                    t_val = truth_by_ym[(year, month)]
                    mean_pred = 2.0 * t_val + 1.0
                    member_preds[(variant, step, year, month)] = [mean_pred + 0.2 * d for d in offsets]

        metrics = replay.compute_ensemble_metrics(member_preds, truth_by_ym)
        self.assertEqual(len(metrics), 988)

        # Closed-form check for JFM (month=1).
        t_jfm = np.array([truth_by_ym[(y, 1)] for y in replay.TEST_YEARS], dtype=np.float64)
        p_jfm = 2.0 * t_jfm + 1.0
        exp_rmse = float(np.sqrt(np.mean((p_jfm - t_jfm) ** 2)))
        exp_mae = float(np.mean(np.abs(p_jfm - t_jfm)))
        exp_bias = float(np.mean(p_jfm - t_jfm))
        jfm = metrics[("joint", 60, "JFM")]
        self.assertAlmostEqual(jfm["rmse"], exp_rmse, places=12)
        self.assertAlmostEqual(jfm["r"], 1.0, places=12)
        self.assertAlmostEqual(jfm["mae"], exp_mae, places=12)
        self.assertAlmostEqual(jfm["bias"], exp_bias, places=12)
        self.assertAlmostEqual(jfm["sd_ratio"], 2.0, places=12)

        all_row = metrics[("joint", 60, "ALL")]
        exp_all_rmse = float(np.mean([metrics[("joint", 60, sea)]["rmse"] for sea in replay.SEASONS]))
        self.assertAlmostEqual(all_row["rmse"], exp_all_rmse, places=12)
        self.assertAlmostEqual(all_row["r"], 1.0, places=12)
        self.assertAlmostEqual(all_row["sd_ratio"], 2.0, places=12)

        # Zero-variance predictions must fail explicitly.
        const_preds = {k: [0.5] * 9 for k in member_preds}
        with self.assertRaises(replay.VerificationError):
            replay.compute_ensemble_metrics(const_preds, truth_by_ym)

    def test_verify_scores_full_162_and_cross_member_checks(self) -> None:
        import numpy as np

        truth_all = np.array(
            [
                (1984 + i // 12 - 2008) * 0.25 + 0.05 * ((i % 12) + 1)
                for i in range(replay.N_SAMPLES)
            ],
            dtype=np.float32,
        )
        base_fields = {"truth": truth_all}
        base_sha = "a" * 64
        phys_sha = "b" * 64
        post_shas = {42: "c" * 64, 43: "d" * 64, 44: "e" * 64}
        code_sha = {k: f"{i:064x}" for i, k in enumerate(replay.EXPECTED_CODE_KEYS, start=1)}

        member_preds = {
            (variant, step, year, month): []
            for variant, step in replay.EXPECTED_VAR_STEPS
            for year in replay.TEST_YEARS
            for month in range(1, 13)
        }
        truth_by_ym = {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root = root / "runs"
            scores_dir = root / "scores"
            runs_root.mkdir(parents=True, exist_ok=True)
            scores_dir.mkdir(parents=True, exist_ok=True)

            for year in replay.TEST_YEARS:
                start_idx = (year - replay.TRAIN_FIRST_YEAR) * 12
                truth_slice = [float(truth_all[start_idx + m - 1]) for m in range(1, 13)]
                for m in range(1, 13):
                    truth_by_ym[(year, m)] = truth_slice[m - 1]
                for s in replay.OCEAN_SEEDS:
                    for a in replay.ADAPTER_SEEDS:
                        task_id = (year - 2000) * 9 + (s - 42) * 3 + (a - 101)
                        tname = f"Y{year}-S{s}-A{a}"
                        tdir = runs_root / tname
                        tdir.mkdir(parents=True, exist_ok=True)

                        def _pred(variant, step, month, t_val, _s=s, _a=a):
                            if variant == "raw":
                                return 1.2 * t_val + 0.01 * (_s - 43)
                            return 1.5 * t_val + 0.1 + 0.005 * step + 0.002 * (_s - 43) + 0.001 * (_a - 102)

                        rows = _make_pred_rows(year, s, a, truth_slice, pred_fn=_pred)
                        for r in rows:
                            member_preds[(r[4], int(r[5]), year, int(r[1]))].append(float(r[7]))

                        pred_path = tdir / "predictions.csv"
                        _write_predictions_csv(pred_path, rows)
                        _write_json(tdir / "run.json", {
                            "schema_version": "mm-run-v1",
                            "status": "completed",
                            "smoke": False,
                            "task_id": task_id,
                            "task_name": tname,
                            "year": year,
                            "ocean_seed": s,
                            "adapter_seed": a,
                            "lead": 7,
                            "variants": list(replay.ALL_25_VARIANTS),
                            "steps": list(replay.STEPS),
                            "primary_step": 60,
                            "n_train": (year - 1985) * 12,
                            "n_test": 12,
                            "train_end_year": year - 2,
                            "prediction_rows": 912,
                            "adapters_schema": "mm-adapters-v1",
                            "code_sha256": code_sha,
                            "fields_sha256": base_sha,
                            "physical_fields_sha256": phys_sha,
                            "post_sha256": post_shas[s],
                            "predictions_sha256": _sha256_file(pred_path),
                        })

            expected = replay.compute_ensemble_metrics(member_preds, truth_by_ym)
            metrics_path = scores_dir / "metrics.csv"
            with metrics_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(replay.EXPECTED_METRICS_HEADER)
                for (variant, step, season), vals in expected.items():
                    windows = 216 if season == "ALL" else 18
                    members = 3 if variant == "raw" else 9
                    trainable = replay.EXPECTED_TRAINABLE_PARAMS[variant]
                    writer.writerow([
                        variant, str(step), season, "18", str(windows),
                        str(members), str(trainable),
                        f"{vals['rmse']:.12g}", f"{vals['r']:.12g}",
                        f"{vals['mae']:.12g}", f"{vals['bias']:.12g}",
                        f"{vals['sd_ratio']:.12g}",
                    ])
                for season in replay.ALL_SEASON_NAMES:
                    windows = 216 if season == "ALL" else 18
                    writer.writerow([
                        "monthly_ocean", "0", season, "18", str(windows),
                        "3", "0", "0.9", "0.3", "0.8", "0.1", "0.6",
                    ])

            err = replay._verify_scores(
                runs_root=runs_root,
                scores_dir=scores_dir,
                base_fields=base_fields,
                base_fields_sha=base_sha,
                phys_fields_sha=phys_sha,
                post_shas=post_shas,
                ref_code_sha=None,
            )
            self.assertLessEqual(err, replay.METRICS_TOL)

            victim = runs_root / "Y2000-S42-A102"
            orig_preds = (victim / "predictions.csv").read_bytes()
            orig_run = (victim / "run.json").read_bytes()

            def restore_victim() -> None:
                (victim / "predictions.csv").write_bytes(orig_preds)
                (victim / "run.json").write_bytes(orig_run)

            # Cross-member truth tamper (+1e-9 passes TRUTH_TOL=1e-5, fails 1e-12 check).
            lines = orig_preds.decode("utf-8").splitlines()
            parts = lines[1].split(",")
            parts[6] = f"{float(parts[6]) + 1e-9:.12g}"
            lines[1] = ",".join(parts)
            (victim / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            meta = json.loads(orig_run.decode("utf-8"))
            meta["predictions_sha256"] = _sha256_file(victim / "predictions.csv")
            _write_json(victim / "run.json", meta)
            with self.assertRaises(replay.VerificationError):
                replay._verify_scores(runs_root, scores_dir, base_fields, base_sha, phys_sha, post_shas, None)
            restore_victim()

            # Cross-seed raw inconsistency (+2e-5 > 1e-5).
            lines = orig_preds.decode("utf-8").splitlines()
            parts = lines[1].split(",")
            parts[7] = f"{float(parts[7]) + 2e-5:.12g}"
            lines[1] = ",".join(parts)
            (victim / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            meta = json.loads(orig_run.decode("utf-8"))
            meta["predictions_sha256"] = _sha256_file(victim / "predictions.csv")
            _write_json(victim / "run.json", meta)
            with self.assertRaises(replay.VerificationError):
                replay._verify_scores(runs_root, scores_dir, base_fields, base_sha, phys_sha, post_shas, None)
            restore_victim()

            # code_sha256 drift across tasks.
            meta = json.loads(orig_run.decode("utf-8"))
            drifted = dict(meta["code_sha256"])
            drifted["physical.py"] = "f" * 64
            meta["code_sha256"] = drifted
            _write_json(victim / "run.json", meta)
            with self.assertRaises(replay.VerificationError):
                replay._verify_scores(runs_root, scores_dir, base_fields, base_sha, phys_sha, post_shas, None)
            restore_victim()


@unittest.skipUnless(HAS_NUMPY and HAS_TORCH, "numpy/torch unavailable")
class TestEndToEndReplay(unittest.TestCase):
    """End-to-end synthetic CLI replay test with real adapters and dummy frozen backbone."""

    def test_end_to_end_pass_and_tamper_detection(self) -> None:
        import numpy as np
        import torch
        from torch import nn

        from models.multimodal import FusionAdapter
        from models.physical import PhysicalAdapter

        for variant in replay.ALL_25_VARIANTS:
            adapter = (
                PhysicalAdapter(variant, init_seed=101)
                if variant in replay.PHYSICAL_VARIANT_SET
                else FusionAdapter(variant, init_seed=101)
            )
            trainable = sum(
                int(p.numel()) * (2 if p.is_complex() else 1)
                for p in adapter.parameters()
                if p.requires_grad
            )
            self.assertEqual(trainable, replay.EXPECTED_TRAINABLE_PARAMS[variant])

        class DummyBackbone(nn.Module):
            def __init__(self, seed: int) -> None:
                super().__init__()
                gen = torch.Generator().manual_seed(seed)
                self.proj = nn.Linear(2, 32)
                self.month_emb = nn.Linear(2, 32, bias=False)
                self.head = nn.Linear(32, 1)
                with torch.no_grad():
                    self.proj.weight.copy_(torch.randn(32, 2, generator=gen) * 0.2)
                    self.proj.bias.copy_(torch.randn(32, generator=gen) * 0.1)
                    self.month_emb.weight.copy_(torch.randn(32, 2, generator=gen) * 0.1)
                    self.head.weight.copy_(torch.randn(1, 32, generator=gen) * 0.2)
                    self.head.bias.zero_()
                self.eval()
                self.requires_grad_(False)

            def tokens(self, x: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
                spatial = x.mean(dim=(3, 4))
                ang = (month.to(dtype=x.dtype) - 1.0) * (2.0 * np.pi / 12.0)
                cal = torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1)
                return self.proj(spatial) + self.month_emb(cal).unsqueeze(1)

            def decode(self, z: torch.Tensor) -> torch.Tensor:
                return self.head(z.mean(dim=1)).squeeze(-1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_fields = _make_synthetic_base_fields(np, seed=13)
            phys_fields = _make_synthetic_physical_fields(np, seed=17)
            base_path, base_sha = _save_base_fields_dir(np, root / "mm-fields", base_fields)
            phys_path, phys_sha = _save_physical_fields_dir(np, root / "phys-fields", phys_fields)

            pooled_dir = root / "pooled"
            pooled_dir.mkdir(parents=True, exist_ok=True)
            post_shas = {}
            backbones = {}
            for s in replay.OCEAN_SEEDS:
                sdir = pooled_dir / f"S{s}"
                sdir.mkdir(parents=True, exist_ok=True)
                backbones[s] = DummyBackbone(s)
                post_path = sdir / "post.pt"
                torch.save(backbones[s].state_dict(), str(post_path))
                post_shas[s] = _sha256_file(post_path)
                _write_json(sdir / "run.json", {
                    "schema_version": "pooled_ocean_v1",
                    "status": "completed",
                    "smoke": False,
                    "seed": s,
                    "weights_sha256": {"post": post_shas[s]},
                })

            year = 2000
            atm_fold = replay.standardize_atm_test(base_fields, year)
            phys_fold = replay.standardize_physical_test(phys_fields, year, base_fields=base_fields)
            train_idx = atm_fold["train"]
            test_idx = atm_fold["test"]
            truth_slice = [float(base_fields["truth"][int(i)]) for i in test_idx]

            slp_t = torch.from_numpy(atm_fold["slp"])
            olr_t = torch.from_numpy(atm_fold["olr"])
            olr5_t = torch.from_numpy(atm_fold["olr5"])
            soi_t = torch.from_numpy(atm_fold["soi"])
            wind_t = torch.from_numpy(phys_fold["wind"])
            wind_shuf_t = torch.from_numpy(phys_fold["wind_shuffled"])
            days_t = torch.from_numpy(phys_fold["days"])
            salt_t = torch.from_numpy(phys_fold["salt"])

            code_sha = {k: f"{i:064x}" for i, k in enumerate(replay.EXPECTED_CODE_KEYS, start=1)}
            runs_root = root / "runs"
            runs_root.mkdir(parents=True, exist_ok=True)

            with torch.no_grad():
                for s in replay.OCEAN_SEEDS:
                    bb = backbones[s]
                    x_tr = torch.from_numpy(base_fields["ocean"][train_idx])
                    m_tr = torch.from_numpy(base_fields["month"][train_idx])
                    x_te = torch.from_numpy(base_fields["ocean"][test_idx])
                    m_te = torch.from_numpy(base_fields["month"][test_idx])
                    z_tr = bb.tokens(x_tr, m_tr)
                    z_te = bb.tokens(x_te, m_te)
                    scale = torch.clamp(
                        torch.sqrt(torch.mean(z_tr.to(torch.float64) ** 2, dim=(0, 1))),
                        min=1e-3,
                    ).to(torch.float32)
                    raw_pred = bb.decode(z_te)

                    for a in replay.ADAPTER_SEEDS:
                        task_id = (year - 2000) * 9 + (s - 42) * 3 + (a - 101)
                        tname = f"Y{year}-S{s}-A{a}"
                        tdir = runs_root / tname
                        tdir.mkdir(parents=True, exist_ok=True)

                        adapters_dict = {}
                        pred_rows = [
                            [year, m, s, a, "raw", 0, f"{truth_slice[m - 1]:.10g}", f"{float(raw_pred[m - 1].item()):.10g}"]
                            for m in range(1, 13)
                        ]

                        for v_idx, variant in enumerate(replay.ALL_25_VARIANTS):
                            is_phys = variant in replay.PHYSICAL_VARIANT_SET
                            w_in = wind_shuf_t if variant == "wind_shuffled" else wind_t
                            adapters_dict[variant] = {}
                            for step in replay.STEPS:
                                ad = (
                                    PhysicalAdapter(variant, init_seed=a)
                                    if is_phys
                                    else FusionAdapter(variant, init_seed=a)
                                )
                                # Apply deterministic non-zero residual weights to test all branches.
                                out_proj = ad.base.out_proj if is_phys else ad.out_proj
                                gen = torch.Generator().manual_seed(a * 1000 + v_idx * 10 + step)
                                out_proj.weight.copy_(torch.randn(out_proj.weight.shape, generator=gen) * 0.08)
                                out_proj.bias.copy_(torch.randn(out_proj.bias.shape, generator=gen) * 0.02)
                                ad.eval()
                                state = {k: v.detach().cpu().clone() for k, v in ad.state_dict().items()}
                                adapters_dict[variant][int(step)] = state
                                if is_phys:
                                    z_out = ad(z_te, slp_t, olr_t, olr5_t, soi_t, scale, w_in, days_t, salt_t)
                                else:
                                    z_out = ad(z_te, slp_t, olr_t, olr5_t, soi_t, scale)
                                pred = bb.decode(z_out)
                                for m in range(1, 13):
                                    pred_rows.append([
                                        year, m, s, a, variant, step,
                                        f"{truth_slice[m - 1]:.10g}",
                                        f"{float(pred[m - 1].item()):.10g}",
                                    ])

                        adapters_path = tdir / "adapters.pt"
                        torch.save({
                            "schema_version": "mm-adapters-v1",
                            "task_id": task_id,
                            "year": year,
                            "ocean_seed": s,
                            "adapter_seed": a,
                            "lead": 7,
                            "smoke": False,
                            "variants": list(replay.ALL_25_VARIANTS),
                            "steps": list(replay.STEPS),
                            "primary_step": 60,
                            "scale": scale.detach().cpu().clone(),
                            "adapters": adapters_dict,
                        }, str(adapters_path))
                        pred_path = tdir / "predictions.csv"
                        _write_predictions_csv(pred_path, pred_rows)

                        _write_json(tdir / "run.json", {
                            "schema_version": "mm-run-v1",
                            "status": "completed",
                            "smoke": False,
                            "task_id": task_id,
                            "task_name": tname,
                            "year": year,
                            "ocean_seed": s,
                            "adapter_seed": a,
                            "lead": 7,
                            "variants": list(replay.ALL_25_VARIANTS),
                            "steps": list(replay.STEPS),
                            "primary_step": 60,
                            "n_train": (year - 1985) * 12,
                            "n_test": 12,
                            "train_end_year": year - 2,
                            "prediction_rows": 912,
                            "adapters_schema": "mm-adapters-v1",
                            "code_sha256": code_sha,
                            "fields_sha256": base_sha,
                            "physical_fields_sha256": phys_sha,
                            "post_sha256": post_shas[s],
                            "adapters_sha256": _sha256_file(adapters_path),
                            "predictions_sha256": _sha256_file(pred_path),
                        })

            def fake_load_frozen(seed_dir: Path, *, expected_seed=None, repo_root=None):
                return backbones[int(expected_seed)]

            cli_args = [
                "--runs-root", str(runs_root),
                "--fields", str(base_path),
                "--physical-fields", str(phys_path),
                "--pooled", str(pooled_dir),
                "--shard-count", "18",
                "--shard-index", "0",
                "--threads", "1",
            ]

            with mock.patch("scripts.pooled_ocean.load_frozen", side_effect=fake_load_frozen):
                # Clean pass check.
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = replay.main(cli_args)
                self.assertEqual(rc, 0, msg=err_buf.getvalue())
                self.assertEqual(err_buf.getvalue(), "")
                out_line = out_buf.getvalue().strip()
                self.assertEqual(len(out_buf.getvalue().strip().splitlines()), 1)
                self.assertTrue(out_line.startswith("PASS years=1 tasks=9 weights=675 predictions=8208 "))
                self.assertIn("max_score_err=skipped", out_line)
                self.assertNotIn(str(root), out_line)
                self.assertNotIn("2000", out_line)
                user = getpass.getuser()
                if len(user) >= 2:
                    self.assertNotIn(user.lower(), out_line.lower())

                # Backup task Y2000-S42-A101 files before tamper tests.
                victim = runs_root / "Y2000-S42-A101"
                orig_adapters = (victim / "adapters.pt").read_bytes()
                orig_preds = (victim / "predictions.csv").read_bytes()
                orig_run = (victim / "run.json").read_bytes()

                def restore() -> None:
                    (victim / "adapters.pt").write_bytes(orig_adapters)
                    (victim / "predictions.csv").write_bytes(orig_preds)
                    (victim / "run.json").write_bytes(orig_run)
                    failed = victim / "failed.json"
                    if failed.exists():
                        failed.unlink()

                def assert_fails() -> None:
                    ob, eb = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(ob), contextlib.redirect_stderr(eb):
                        code = replay.main(cli_args)
                    self.assertEqual(code, 1)
                    self.assertEqual(ob.getvalue(), "")
                    self.assertEqual(len(eb.getvalue().strip().splitlines()), 1)
                    self.assertNotIn(str(root), eb.getvalue())

                # 1. Tamper adapter weight (update SHA so replay check fires).
                payload = torch.load(str(victim / "adapters.pt"), map_location="cpu", weights_only=True)
                payload["adapters"]["joint"][60]["out_proj.bias"] += 0.1
                torch.save(payload, str(victim / "adapters.pt"))
                meta = json.loads(orig_run.decode("utf-8"))
                meta["adapters_sha256"] = _sha256_file(victim / "adapters.pt")
                _write_json(victim / "run.json", meta)
                assert_fails()
                restore()

                # 2. Tamper one prediction (+2e-5 > 1e-5, update SHA).
                lines = orig_preds.decode("utf-8").splitlines()
                parts = lines[1].split(",")
                parts[7] = f"{float(parts[7]) + 2e-5:.10g}"
                lines[1] = ",".join(parts)
                (victim / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
                meta = json.loads(orig_run.decode("utf-8"))
                meta["predictions_sha256"] = _sha256_file(victim / "predictions.csv")
                _write_json(victim / "run.json", meta)
                assert_fails()
                restore()

                # 3. Tamper saved scale (+2e-5 > 1e-5, update SHA).
                payload = torch.load(str(victim / "adapters.pt"), map_location="cpu", weights_only=True)
                payload["scale"] = payload["scale"] + 2e-5
                torch.save(payload, str(victim / "adapters.pt"))
                meta = json.loads(orig_run.decode("utf-8"))
                meta["adapters_sha256"] = _sha256_file(victim / "adapters.pt")
                _write_json(victim / "run.json", meta)
                assert_fails()
                restore()

                # 4. Tamper adapters_sha256 in run.json.
                meta = json.loads(orig_run.decode("utf-8"))
                meta["adapters_sha256"] = "0" * 64
                _write_json(victim / "run.json", meta)
                assert_fails()
                restore()

                # 5. Presence of failed.json fails.
                (victim / "failed.json").write_text("{}\n", encoding="utf-8")
                assert_fails()
                restore()

                # 6. smoke=True in run.json fails.
                meta = json.loads(orig_run.decode("utf-8"))
                meta["smoke"] = True
                _write_json(victim / "run.json", meta)
                assert_fails()
                restore()


if __name__ == "__main__":
    unittest.main()
