"""Unit tests for scripts/transfer_curve.py (Python 3.9, stdlib-only at import time)."""

import contextlib
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_djf as djf  # noqa: E402
from scripts import train_grid as tg  # noqa: E402
from scripts import transfer_curve as tc  # noqa: E402


def _make_valid_source_manifest(task, code_sha=None):
    spec = tg.window_spec(task.lead, task.month)
    if code_sha is None:
        code_sha = {k: ("a" * 64) for k in tc.SOURCE_CODE_FILES}
    return {
        "schema_version": "grid_v1",
        "status": "completed",
        "smoke": False,
        "synthetic": False,
        "error": None,
        "task_id": task.task_id,
        "lead": task.lead,
        "month": task.month,
        "seed": task.seed,
        "spatial": "fno",
        "temporal": "transformer",
        "months": 3,
        "target_months": list(spec["target_months"]),
        "input_slice": list(spec["input_slice"]),
        "label_kind": "3mv",
        "train_label_source": "archive_3mv",
        "cross_year": False,
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "dropped_rows": {"CMIP5": 0, "SODA": 0, "rule": "none"},
        "n_eval": 34,
        "parameters": 75155,
        "pre_epochs": 24,
        "ft_epochs": 10,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
        "train_mse": {
            "pre": [0.5] * 24,
            "post": [0.3] * 10,
            "scratch": [0.4] * 10,
        },
        "final_train_mse": {"pre": 0.5, "post": 0.3, "scratch": 0.4},
        "weights": {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"},
        "weights_saved_before_eval": True,
        "threads": 1,
        "code_sha256": dict(code_sha),
    }


def _read_csv_rows(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def _write_synthetic_soda_nc(data_dir, sst, t300, labels):
    """Write ONLY SODA input and label NetCDF files (never creates any GODAS file)."""
    import numpy as np
    from scipy.io import netcdf_file

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    inp_path = data_dir / tc.SODA_INPUT_FILE
    with netcdf_file(str(inp_path), "w") as ds:
        ds.createDimension("time", tc.SODA_ROWS)
        ds.createDimension("lev", tc.RECORD_MONTHS)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = np.arange(1, tc.RECORD_MONTHS + 1, dtype=np.int32)
        v_lat = ds.createVariable("lat", "i", ("lat",))
        v_lat[:] = np.arange(-55, 61, 5, dtype=np.int32)
        v_lon = ds.createVariable("lon", "i", ("lon",))
        v_lon[:] = np.arange(0, 360, 5, dtype=np.int32)
        v_sst = ds.createVariable("sst", "f", ("time", "lev", "lat", "lon"))
        v_sst[:] = np.asarray(sst, dtype=np.float32)
        v_t300 = ds.createVariable("t300", "f", ("time", "lev", "lat", "lon"))
        v_t300[:] = np.asarray(t300, dtype=np.float32)

    lbl_path = data_dir / tc.SODA_LABEL_FILE
    with netcdf_file(str(lbl_path), "w") as ds:
        ds.createDimension("time", tc.SODA_ROWS)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = np.arange(1, 13, dtype=np.int32)
        v_pr = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
        v_pr[:] = np.asarray(labels, dtype=np.float32).reshape(tc.SODA_ROWS, 12, 1, 1)


def _write_synthetic_soda_labels_only(data_dir, labels):
    import numpy as np
    from scipy.io import netcdf_file

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    lbl_path = data_dir / tc.SODA_LABEL_FILE
    with netcdf_file(str(lbl_path), "w") as ds:
        ds.createDimension("time", tc.SODA_ROWS)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = np.arange(1, 13, dtype=np.int32)
        v_pr = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
        v_pr[:] = np.asarray(labels, dtype=np.float32).reshape(tc.SODA_ROWS, 12, 1, 1)


# ---------------------------------------------------------------------------
# 1. Pure-stdlib contract tests (always run without optional third-party deps)
# ---------------------------------------------------------------------------
class TestTransferCurveContracts(unittest.TestCase):
    def test_task_id_bounds_and_types(self):
        self.assertEqual(tc.MIN_TASK_ID, 36)
        self.assertEqual(tc.MAX_TASK_ID, 827)
        self.assertEqual(tc.N_FORMAL_TASKS, 792)
        self.assertEqual(tc.N_FORMAL_CELLS, 264)

        tasks = tc.expected_formal_tasks()
        self.assertEqual(len(tasks), 792)
        self.assertEqual(tasks[0], tg.GridTask(36, 2, 1, 42))
        self.assertEqual(tasks[-1], tg.GridTask(827, 23, 12, 44))
        self.assertEqual([t.task_id for t in tasks], list(range(36, 828)))

        for bad in (0, 1, 35, -1, 828, 1000, True, False, 36.0, "36", None):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                tc.decode_formal_task(bad)

    def test_soda_split_and_zero_leakage_calendar(self):
        self.assertEqual(tc.TRAIN_ROWS, tuple(range(0, 74)))
        self.assertEqual(tc.GAP_ROWS, tuple(range(74, 77)))
        self.assertEqual(tc.VAL_ROWS, tuple(range(77, 100)))
        self.assertEqual(tc.TRAIN_YEARS, tuple(range(1873, 1947)))
        self.assertEqual(tc.GAP_YEARS, tuple(range(1947, 1950)))
        self.assertEqual(tc.VAL_YEARS, tuple(range(1950, 1973)))
        self.assertEqual((tc.N_TRAIN, tc.N_GAP, tc.N_VAL), (74, 3, 23))
        self.assertEqual(set(tc.TRAIN_ROWS) & set(tc.GAP_ROWS), set())
        self.assertEqual(set(tc.TRAIN_ROWS) & set(tc.VAL_ROWS), set())
        self.assertEqual(set(tc.GAP_ROWS) & set(tc.VAL_ROWS), set())

        # Hardest case: L=23, M=1 (JFM), input_slice=(0, 3) -> Jan 1948 > Feb 1947.
        worst = tc.verify_split_no_overlap(23, 1)
        self.assertEqual(worst["input_slice"], (0, 3))
        self.assertEqual(worst["earliest_val_input_ym"], (1948, 1))
        self.assertEqual(worst["latest_train_target_all_ym"], (1947, 2))
        self.assertEqual(worst["gap_months_after_all_train"], 11)

        for lead in tc.FORMAL_LEADS:
            for month in tc.MONTHS_OF_YEAR:
                info = tc.verify_split_no_overlap(lead, month)
                self.assertGreaterEqual(info["gap_months_after_all_train"], 11)

        with self.assertRaises(ValueError):
            tc.verify_split_no_overlap(1, 1)

    def test_no_godas_filenames_in_module(self):
        src_text = Path(tc.__file__).read_text(encoding="utf-8")
        self.assertNotIn("GODAS.input", src_text)
        self.assertNotIn("GODAS.label", src_text)
        self.assertNotIn("load_godas", src_text)

    def test_source_manifest_strict_validation(self):
        task = tc.decode_formal_task(tg.encode_task(7, 12, 42))
        base = _make_valid_source_manifest(task)
        tc.validate_source_manifest(base, task)

        # Optional fields omitted should also pass.
        minimal = dict(base)
        minimal.pop("synthetic")
        minimal.pop("error")
        tc.validate_source_manifest(minimal, task)

        mutations = [
            ("schema_version", "grid_v2"),
            ("status", "failed"),
            ("smoke", True),
            ("synthetic", True),
            ("error", "boom"),
            ("spatial", "cnn"),
            ("temporal", "lstm"),
            ("months", 6),
            ("task_id", task.task_id + 1),
            ("lead", 8),
            ("lead", True),
            ("month", 11),
            ("seed", 43),
            ("target_months", [11, 12, 1]),
            ("input_slice", [26, 29]),
            ("label_kind", "2mv"),
            ("train_label_source", "sst_reconstructed_2mv"),
            ("cross_year", True),
            ("n_train", {"CMIP5": 2940, "SODA": 100}),
            ("n_train", {"CMIP5": True, "SODA": 100}),
            ("dropped_rows", {"CMIP5": 21, "SODA": 1, "rule": "none"}),
            ("pre_epochs", 10),
            ("ft_epochs", 20),
            ("pre_batch_size", 64),
            ("ft_batch_size", 16),
            ("pre_lr", 0.001),
            ("ft_lr", 0.001),
            ("weight_decay", 0.0),
            ("grad_clip", 2.0),
            ("n_eval", 30),
            ("weights_saved_before_eval", False),
            ("weights", {"pre": "pre.pt", "post": "post.pt"}),
            ("parameters", 75154),
            ("parameters", True),
            ("code_sha256", {"factorial.py": "a" * 64}),
            ("code_sha256", {k: "Z" * 64 for k in tc.SOURCE_CODE_FILES}),
            ("train_mse", {"pre": [0.1] * 23, "post": [0.1] * 10, "scratch": [0.1] * 10}),
            ("train_mse", {"pre": [0.1] * 24, "post": [-0.1] + [0.1] * 9, "scratch": [0.1] * 10}),
        ]
        for key, bad_val in mutations:
            mut = dict(base)
            mut[key] = bad_val
            with self.assertRaises(ValueError, msg=f"mutation {key}={bad_val!r} should fail"):
                tc.validate_source_manifest(mut, task)

    def test_validate_source_run_file_checks(self):
        task = tc.decode_formal_task(tg.encode_task(2, 1, 42))
        run_name = tg.run_dir_name(task)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / run_name
            src_dir.mkdir()

            # Missing run.json and pre.pt.
            with self.assertRaises(FileNotFoundError):
                tc.validate_source_run(root, task)

            # Write valid run.json and empty pre.pt.
            (src_dir / "run.json").write_text(
                json.dumps(_make_valid_source_manifest(task)), encoding="utf-8"
            )
            (src_dir / "pre.pt").write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                tc.validate_source_run(root, task)

            # Non-empty pre.pt -> passes.
            (src_dir / "pre.pt").write_bytes(b"dummy-weights")
            info, pre_path, r_sha, p_sha = tc.validate_source_run(root, task)
            self.assertEqual(info["task_id"], task.task_id)
            self.assertEqual(pre_path, src_dir / "pre.pt")
            self.assertEqual(len(r_sha), 64)
            self.assertEqual(len(p_sha), 64)

            # failed.json present -> rejected even with valid run.json.
            (src_dir / "failed.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.validate_source_run(root, task)
            (src_dir / "failed.json").unlink()

            # Non-finite JSON constant NaN -> rejected.
            (src_dir / "run.json").write_text('{"schema_version": "grid_v1", "x": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.validate_source_run(root, task)

    def test_archive_guard_and_json_clean(self):
        with self.assertRaises(ValueError):
            tc.ensure_unarchived(REPO_ROOT / "results")
        with self.assertRaises(ValueError):
            tc.ensure_unarchived(REPO_ROOT / "results" / "transfer_curve")

        tc.check_json_clean({"ok": "L02-M01-S42", "mse": [0.1] * 20})
        with self.assertRaises(ValueError):
            tc.check_json_clean({"bad_path": "runs/transfer-curve"})
        with self.assertRaises(ValueError):
            tc.check_json_clean({"bad_win": "D:\\foo\\bar"})
        with self.assertRaises(ValueError):
            tc.check_json_clean({"too_long": [0.0] * tc.N_VAL})

    def test_cli_parsing_both_modes(self):
        with mock.patch.object(tc, "run_task", return_value={}) as m_run:
            rc = tc.main([
                "--task-id", "36",
                "--runs-root", "src_runs",
                "--out-root", "dst_runs",
            ])
            self.assertEqual(rc, 0)
            m_run.assert_called_once_with(
                task_id=36,
                runs_root=Path("src_runs"),
                data_dir=Path("data"),
                out_root=Path("dst_runs"),
                threads=1,
            )

        # Summarize with --out-root only.
        with mock.patch.object(tc, "summarize_runs", return_value=Path("out_dir")) as m_sum:
            with mock.patch("os.listdir", return_value=["a"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = tc.main([
                        "--summarize",
                        "--out-root", "curve_runs",
                        "--out", "summary_out",
                        "--draws", "200",
                    ])
            self.assertEqual(rc, 0)
            m_sum.assert_called_once_with(
                runs_root=Path("curve_runs"),
                out=Path("summary_out"),
                data_dir=None,
                source_runs_root=None,
                draws=200,
                seed=tc.BOOTSTRAP_SEED,
                block_years=tc.DEFAULT_BLOCK_YEARS,
                allow_code_hash_drift=False,
            )

        # Summarize with --runs-root only (alternative convention).
        with mock.patch.object(tc, "summarize_runs", return_value=Path("out_dir")) as m_sum:
            with mock.patch("os.listdir", return_value=["a"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = tc.main([
                        "--summarize",
                        "--runs-root", "curve_runs",
                        "--out", "summary_out",
                    ])
            self.assertEqual(rc, 0)
            self.assertEqual(m_sum.call_args.kwargs["runs_root"], Path("curve_runs"))
            self.assertIsNone(m_sum.call_args.kwargs["source_runs_root"])

        # Summarize with BOTH --out-root and --runs-root -> cross-checks source pre.pt.
        with mock.patch.object(tc, "summarize_runs", return_value=Path("out_dir")) as m_sum:
            with mock.patch("os.listdir", return_value=["a"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = tc.main([
                        "--summarize",
                        "--out-root", "curve_runs",
                        "--runs-root", "lead_v1_runs",
                        "--data", "soda_data",
                        "--out", "summary_out",
                        "--allow-code-hash-drift",
                    ])
            self.assertEqual(rc, 0)
            self.assertEqual(m_sum.call_args.kwargs["runs_root"], Path("curve_runs"))
            self.assertEqual(m_sum.call_args.kwargs["source_runs_root"], Path("lead_v1_runs"))
            self.assertEqual(m_sum.call_args.kwargs["data_dir"], Path("soda_data"))
            self.assertTrue(m_sum.call_args.kwargs["allow_code_hash_drift"])

        # Invalid CLI combinations must exit with SystemExit(2).
        bad_argvs = [
            ["--task-id", "0", "--runs-root", "a", "--out-root", "b"],
            ["--task-id", "35", "--runs-root", "a", "--out-root", "b"],
            ["--task-id", "828", "--runs-root", "a", "--out-root", "b"],
            ["--task-id", "36", "--runs-root", "a", "--out-root", "b", "--out", "c"],
            ["--runs-root", "a", "--out-root", "b"],
            ["--summarize", "--task-id", "36", "--out-root", "a", "--out", "b"],
            ["--summarize", "--out-root", "a"],
            ["--summarize", "--out", "b"],
        ]
        for argv in bad_argvs:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit, msg=f"argv {argv!r} should fail"):
                    tc.main(argv)


# ---------------------------------------------------------------------------
# 2. Analytical metrics & bootstrap matrix-multiply exactness (requires numpy)
# ---------------------------------------------------------------------------
class TestTransferCurveNumericAndBootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as _np
        except ImportError as exc:
            raise unittest.SkipTest(f"numpy unavailable: {exc}")
        cls.np = _np

    def test_hand_computed_metrics_and_undefined_r_propagation(self):
        np = self.np
        tr_pattern = np.resize(np.array([-1.0, 1.0], dtype=np.float64), tc.N_TRAIN)
        va_pattern = np.resize(np.array([-1.0, 1.0], dtype=np.float64), tc.N_VAL)
        train_truth = np.broadcast_to(tr_pattern[None, None, :], (22, 12, tc.N_TRAIN)).copy()
        val_truth = np.broadcast_to(va_pattern[None, None, :], (22, 12, tc.N_VAL)).copy()

        # Construct predictions with known exact RMSE per (lead, checkpoint):
        # pred = truth + shift(lead, ckpt) -> r = 1.0, rmse = shift.
        ckpt_shifts = np.array([0.80, 0.65, 0.55, 0.52, 0.50, 0.60], dtype=np.float64)
        lead_offsets = np.arange(22, dtype=np.float64) * 0.01  # L=2 -> 0.00, ..., L=23 -> 0.21
        train_ens = np.empty((22, 12, 6, tc.N_TRAIN), dtype=np.float64)
        val_ens = np.empty((22, 12, 6, tc.N_VAL), dtype=np.float64)
        for li in range(22):
            for ci in range(6):
                val_shift = ckpt_shifts[ci] + lead_offsets[li]
                tr_shift = 0.5 * val_shift
                train_ens[li, :, ci, :] = train_truth[li, :, :] + tr_shift
                val_ens[li, :, ci, :] = val_truth[li, :, :] + val_shift

        csvs, key_contrasts, undef = tc.build_summary_tables(
            train_ens, train_truth, val_ens, val_truth, draws=30, seed=12345, block_years=3, chunk=10
        )
        self.assertTrue(all(v == 0 for v in undef["train"].values()))
        self.assertTrue(all(v == 0 for v in undef["val"].values()))

        # Parse bands.csv and verify exact analytical values across all 6 bands.
        bands_rows = list(csv.DictReader(io.StringIO(csvs["bands.csv"])))
        self.assertEqual(len(bands_rows), 36)
        by_band_ep = {(r["band"], int(r["epoch"])): r for r in bands_rows}
        expected_cells = {"2-6": 60, "7-12": 72, "13-18": 72, "19-23": 60, "13-23": 132, "2-23": 264}
        for band_name, leads in tc.LEAD_BANDS:
            mean_off = sum((L - 2) * 0.01 for L in leads) / len(leads)
            for ci, ep in enumerate(tc.CHECKPOINTS):
                row = by_band_ep[(band_name, ep)]
                self.assertEqual(int(row["cells"]), expected_cells[band_name])
                want_val_rmse = ckpt_shifts[ci] + mean_off
                self.assertAlmostEqual(float(row["val_rmse"]), want_val_rmse, places=12)
                self.assertAlmostEqual(float(row["train_rmse"]), 0.5 * want_val_rmse, places=12)
                self.assertAlmostEqual(float(row["val_r"]), 1.0, places=12)
                self.assertAlmostEqual(float(row["train_r"]), 1.0, places=12)

        # Verify key_contrasts: 10-0 = -0.30, 10-3 = -0.05, 20-10 = +0.10 identically on all bands!
        for band_name, _ in tc.LEAD_BANDS:
            self.assertAlmostEqual(key_contrasts[band_name]["net_10_minus_0"]["delta_val_rmse"], -0.30, places=12)
            self.assertAlmostEqual(key_contrasts[band_name]["mid_10_minus_3"]["delta_val_rmse"], -0.05, places=12)
            self.assertAlmostEqual(key_contrasts[band_name]["post10_20_minus_10"]["delta_val_rmse"], 0.10, places=12)

        # Undefined-r propagation: constant forecast on cell (L=2, M=1) at ep00.
        val_ens_const = val_ens.copy()
        val_ens_const[0, 0, 0, :] = 0.0
        csvs2, _, undef2 = tc.build_summary_tables(
            train_ens, train_truth, val_ens_const, val_truth, draws=20, seed=12345, block_years=3, chunk=10
        )
        self.assertEqual(undef2["val"]["ep00"], 1)
        cells2 = {(int(r["lead"]), int(r["month"]), int(r["epoch"])): r
                  for r in csv.DictReader(io.StringIO(csvs2["cells.csv"]))}
        self.assertEqual(cells2[(2, 1, 0)]["val_r"], "")
        self.assertTrue(math.isfinite(float(cells2[(2, 1, 0)]["val_rmse"])))

        leads2 = {(int(r["lead"]), int(r["epoch"])): r
                  for r in csv.DictReader(io.StringIO(csvs2["leads.csv"]))}
        self.assertEqual(leads2[(2, 0)]["val_r"], "")
        self.assertNotEqual(leads2[(3, 0)]["val_r"], "")

        bands2 = {(r["band"], int(r["epoch"])): r
                  for r in csv.DictReader(io.StringIO(csvs2["bands.csv"]))}
        self.assertEqual(bands2[("2-6", 0)]["val_r"], "")
        self.assertEqual(bands2[("2-23", 0)]["val_r"], "")
        self.assertNotEqual(bands2[("7-12", 0)]["val_r"], "")
        self.assertNotEqual(bands2[("13-23", 0)]["val_r"], "")

        # Zero-variance truth must raise ValueError.
        with self.assertRaises(ValueError):
            tc.compute_rmse_and_r_1d([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])
        bad_truth = val_truth.copy()
        bad_truth[0, 0, :] = 1.0
        with self.assertRaises(ValueError):
            tc.compute_rmse_and_r_nd(val_ens, bad_truth[:, :, None, :])

    def test_bootstrap_matmul_exact_vs_bruteforce(self):
        np = self.np
        rng = np.random.RandomState(20260101)
        val_truth = rng.normal(0.0, 1.0, size=(22, 12, tc.N_VAL))
        val_ens = val_truth[:, :, None, :] + rng.normal(0.0, 0.55, size=(22, 12, 6, tc.N_VAL))

        draws = 120
        seed = tc.BOOTSTRAP_SEED
        block = tc.DEFAULT_BLOCK_YEARS
        # Use chunk=37 (non-divisor of 120) to verify chunk boundary handling.
        band_cis, lead_cis = tc.bootstrap_paired_rmse(
            val_ens, val_truth, draws=draws, seed=seed, block_years=block, chunk=37
        )

        # Brute-force reference implementation.
        idx = tc.block_indices(tc.N_VAL, block, draws, seed)
        ckpt_to_idx = {ep: i for i, ep in enumerate(tc.CHECKPOINTS)}
        brute_rmse = np.empty((draws, 22, 12, 6), dtype=np.float64)
        for d in range(draws):
            sel = idx[d]
            err = val_ens[:, :, :, sel] - val_truth[:, :, None, sel]
            brute_rmse[d] = np.sqrt(np.mean(err * err, axis=-1))

        for band_name, leads in tc.LEAD_BANDS:
            lslice = slice(leads[0] - 2, leads[-1] - 1)
            for ep_a, ep_b, _ in tc.PAIRED_CONTRASTS:
                ia, ib = ckpt_to_idx[ep_a], ckpt_to_idx[ep_b]
                diffs = np.mean(brute_rmse[:, lslice, :, ia] - brute_rmse[:, lslice, :, ib], axis=(1, 2))
                ref_lo, ref_hi = np.percentile(diffs, [2.5, 97.5])
                got_lo, got_hi = band_cis[(band_name, ep_a, ep_b)]
                self.assertAlmostEqual(got_lo, float(ref_lo), delta=1e-12)
                self.assertAlmostEqual(got_hi, float(ref_hi), delta=1e-12)

        for li, lead in enumerate(tc.FORMAL_LEADS):
            for ep_a, ep_b, _ in tc.PAIRED_CONTRASTS:
                ia, ib = ckpt_to_idx[ep_a], ckpt_to_idx[ep_b]
                diffs = np.mean(brute_rmse[:, li, :, ia] - brute_rmse[:, li, :, ib], axis=1)
                ref_lo, ref_hi = np.percentile(diffs, [2.5, 97.5])
                got_lo, got_hi = lead_cis[(lead, ep_a, ep_b)]
                self.assertAlmostEqual(got_lo, float(ref_lo), delta=1e-12)
                self.assertAlmostEqual(got_hi, float(ref_hi), delta=1e-12)


# ---------------------------------------------------------------------------
# 3. End-to-end --summarize mode & strict integrity checks (requires numpy)
# ---------------------------------------------------------------------------
class TestTransferCurveSummarizeEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as _np
        except ImportError as exc:
            raise unittest.SkipTest(f"numpy unavailable: {exc}")
        cls.np = _np

        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.base = Path(cls._tmp.name)
        cls.curve_root = cls.base / "curve_runs"
        cls.source_root = cls.base / "source_runs"
        cls.curve_root.mkdir()
        cls.source_root.mkdir()

        # Precompute shared synthetic SODA labels (100 rows x 12 months) and fast template files.
        rng = _np.random.RandomState(777)
        cls.soda_labels = rng.normal(0.0, 1.0, size=(tc.SODA_ROWS, 12)).astype(_np.float32)
        cls.on_disk_code = tc.compute_code_sha256(REPO_ROOT)
        cls.src_code = {k: ("b" * 64) for k in tc.SOURCE_CODE_FILES}

        # Populate allow-listed extra directories to verify they are tolerated.
        (cls.curve_root / "smoke").mkdir()
        (cls.curve_root / "logs").mkdir()

        dummy_weights = {fname: f"dummy-{fname}".encode("utf-8") for fname in tc.WEIGHT_FILENAMES.values()}
        dummy_w_sha = {fname: sha256(blob).hexdigest() for fname, blob in dummy_weights.items()}

        # Precompute per-month truth & prediction CSV payloads (reused across leads for speed,
        # with lead/seed offsets so predictions vary realistically).
        for task in tc.expected_formal_tasks():
            name = tg.run_dir_name(task)
            spec = tg.window_spec(task.lead, task.month)
            mi = task.month - 1
            tr_truth = cls.soda_labels[list(tc.TRAIN_ROWS), mi].astype(_np.float64)
            va_truth = cls.soda_labels[list(tc.VAL_ROWS), mi].astype(_np.float64)

            # Write matching source run dir for --runs-root cross-check.
            src_dir = cls.source_root / name
            src_dir.mkdir()
            src_manifest = _make_valid_source_manifest(task, code_sha=cls.src_code)
            src_run_bytes = (json.dumps(src_manifest) + "\n").encode("utf-8")
            src_pre_bytes = f"pre-{task.task_id}".encode("utf-8")
            (src_dir / "run.json").write_bytes(src_run_bytes)
            (src_dir / "pre.pt").write_bytes(src_pre_bytes)
            src_run_sha = sha256(src_run_bytes).hexdigest()
            src_pre_sha = sha256(src_pre_bytes).hexdigest()

            rdir = cls.curve_root / name
            rdir.mkdir()
            for fname, blob in dummy_weights.items():
                (rdir / fname).write_bytes(blob)

            seed_off = (task.seed - 42) * 0.02
            lead_off = (task.lead - 2) * 0.005
            shifts = (0.50, 0.42, 0.36, 0.35, 0.34, 0.39)
            tr_preds = {}
            va_preds = {}
            ckpt_metrics = {}
            for ck, sh in zip(tc.CHECKPOINT_KEYS, shifts):
                tr_p = tr_truth + (0.5 * sh + lead_off + seed_off)
                va_p = va_truth + (sh + lead_off + seed_off)
                tr_preds[ck] = tr_p.tolist()
                va_preds[ck] = va_p.tolist()
                tr_rmse, tr_r = tc.compute_rmse_and_r_1d(tr_p, tr_truth)
                va_rmse, va_r = tc.compute_rmse_and_r_1d(va_p, va_truth)
                ckpt_metrics[ck] = {
                    "train_rmse": tr_rmse,
                    "train_r": tr_r,
                    "val_rmse": va_rmse,
                    "val_r": va_r,
                }

            tr_sha = tc.atomic_write_curve_predictions_csv(
                rdir / tc.PRED_FILENAMES["train"], tc.TRAIN_YEARS, tr_truth.tolist(), tr_preds
            )
            va_sha = tc.atomic_write_curve_predictions_csv(
                rdir / tc.PRED_FILENAMES["val"], tc.VAL_YEARS, va_truth.tolist(), va_preds
            )

            rec = {
                "schema_version": tc.SCHEMA_VERSION,
                "status": "completed",
                "task_id": task.task_id,
                "lead": task.lead,
                "month": task.month,
                "seed": task.seed,
                "spatial": tc.SPATIAL,
                "temporal": tc.TEMPORAL,
                "months": tc.MONTHS,
                "target_months": list(spec["target_months"]),
                "input_slice": list(spec["input_slice"]),
                "label_kind": "3mv",
                "split": dict(tc.SPLIT_SPEC),
                "godas_accessed": False,
                "checkpoints": list(tc.CHECKPOINTS),
                "total_epochs": tc.TOTAL_EPOCHS,
                "lr": tc.FT_LR,
                "weight_decay": tc.WEIGHT_DECAY,
                "grad_clip": tc.GRAD_CLIP,
                "batch_size": tc.BATCH_SIZE,
                "order_seed": task.seed + 1,
                "parameters": tc.N_PARAMS,
                "threads": 1,
                "source_pre": {
                    "run_dir": name,
                    "schema_version": "grid_v1",
                    "run_json_sha256": src_run_sha,
                    "pre_pt_sha256": src_pre_sha,
                    "code_sha256": dict(cls.src_code),
                },
                "train_mse": [0.25] * tc.TOTAL_EPOCHS,
                "checkpoint_metrics": ckpt_metrics,
                "weights": dict(tc.WEIGHT_FILENAMES),
                "weights_sha256": dict(dummy_w_sha),
                "predictions": dict(tc.PRED_FILENAMES),
                "predictions_sha256": {
                    tc.PRED_FILENAMES["train"]: tr_sha,
                    tc.PRED_FILENAMES["val"]: va_sha,
                },
                "code_sha256": dict(cls.on_disk_code),
                "versions": {"python": "3.9.0", "torch": "2.0.0", "numpy": "1.24.0", "scipy": "1.10.0"},
                "elapsed_seconds": {"load": 0.1, "train_eval": 1.0, "total": 1.1},
                "slurm_job_id": None,
                "slurm_array_task_id": None,
            }
            (rdir / "run.json").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    def test_summarize_happy_path_and_schema(self):
        out_dir = self.base / "summary_ok"
        data_dir = None
        try:
            import scipy  # noqa: F401
            data_dir = self.base / "soda_data"
            _write_synthetic_soda_labels_only(data_dir, self.soda_labels)
        except ImportError:
            data_dir = None

        result = tc.summarize_runs(
            runs_root=self.curve_root,
            out=out_dir,
            data_dir=data_dir,
            source_runs_root=self.source_root,
            draws=50,
            seed=tc.BOOTSTRAP_SEED,
            block_years=3,
            chunk=25,
        )
        self.assertEqual(result, out_dir.resolve())
        self.assertEqual(set(p.name for p in out_dir.iterdir()), set(tc.PUBLIC_TABLES))

        # No .pt or per-year predictions leaked into summary directory.
        for p in out_dir.iterdir():
            self.assertFalse(p.name.endswith(".pt"))
            self.assertNotIn("predictions", p.name)
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, msg=f"CRLF found in {p.name}")

        expected_rows = {
            "cells.csv": 1584,
            "leads.csv": 132,
            "bands.csv": 36,
            "paired_bands.csv": 66,
            "paired_leads.csv": 242,
        }
        for fname, n_want in expected_rows.items():
            text = (out_dir / fname).read_text(encoding="utf-8")
            self.assertIsNone(tc._PATHLIKE.search(text), msg=f"pathlike text in {fname}")
            _, body = _read_csv_rows(out_dir / fname)
            self.assertEqual(len(body), n_want, msg=f"row count mismatch for {fname}")

        audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
        tc.check_json_clean(audit, max_list=tc.N_VAL - 1)
        self.assertEqual(audit["schema_version"], tc.SUMMARY_SCHEMA_VERSION)
        self.assertIs(audit["godas_accessed"], False)
        self.assertIs(audit["source_pre_verified"], True)
        self.assertEqual(audit["soda_labels_verified"], data_dir is not None)
        self.assertEqual(audit["split"], tc.SPLIT_SPEC)
        self.assertEqual(audit["rows"], expected_rows)
        for band_name, _ in tc.LEAD_BANDS:
            for role in tc.KEY_CONTRAST_ROLES:
                self.assertIn(role, audit["key_contrasts"][band_name])
        caveats_joined = " ".join(audit["interpretation_caveats"]).lower()
        self.assertIn("n_val=23", caveats_joined)
        self.assertIn("overlapping", caveats_joined)
        self.assertIn("pointwise", caveats_joined)
        self.assertIn("post-hoc", caveats_joined)

        # Re-running to existing --out raises FileExistsError.
        with self.assertRaises(FileExistsError):
            tc.summarize_runs(self.curve_root, out_dir, draws=10)

    def test_summarize_rejects_output_guards_and_corruptions(self):
        # 1. Stale .partial blocks rerun.
        out_stale = self.base / "summary_stale"
        stale_partial = out_stale.with_name(out_stale.name + ".partial")
        stale_partial.mkdir()
        try:
            with self.assertRaises(FileExistsError):
                tc.summarize_runs(self.curve_root, out_stale, draws=10)
        finally:
            stale_partial.rmdir()

        # 2. Output under results/ rejected.
        with self.assertRaises(ValueError):
            tc.summarize_runs(self.curve_root, REPO_ROOT / "results" / "forbidden_summary", draws=10)

        # 3. Extra L01-* directory rejected.
        extra_l01 = self.curve_root / "L01-M01-S42"
        extra_l01.mkdir()
        try:
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_l01", draws=10)
        finally:
            extra_l01.rmdir()

        # 4. Missing task directory rejected.
        target_dir = self.curve_root / "L02-M01-S42"
        parked_dir = self.base / "parked_L02-M01-S42"
        shutil.move(str(target_dir), str(parked_dir))
        try:
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_missing", draws=10)
        finally:
            shutil.move(str(parked_dir), str(target_dir))

        # 5. failed.json present rejected.
        failed_path = target_dir / "failed.json"
        failed_path.write_text('{"status": "failed"}\n', encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_failedjson", draws=10)
        finally:
            failed_path.unlink()

        # 6. Corrupted weight SHA-256 rejected.
        ep10 = target_dir / "ep10.pt"
        orig_ep10 = ep10.read_bytes()
        ep10.write_bytes(orig_ep10 + b"X")
        try:
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_wsha", draws=10)
        finally:
            ep10.write_bytes(orig_ep10)

        # 7. Corrupted prediction SHA-256 rejected.
        val_csv = target_dir / tc.PRED_FILENAMES["val"]
        orig_val_csv = val_csv.read_bytes()
        val_csv.write_bytes(orig_val_csv + b" ")
        try:
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_psha", draws=10)
        finally:
            val_csv.write_bytes(orig_val_csv)

        # 8. Mismatched truth between seeds of same cell rejected (even with updated SHA & metrics).
        run_json_path = target_dir / "run.json"
        orig_run_json = run_json_path.read_text(encoding="utf-8")
        try:
            parsed_val = tc.read_curve_predictions_csv(val_csv, tc.VAL_YEARS)
            altered_truth = parsed_val["truth"].copy()
            altered_truth[0] += 0.25
            va_preds = {ck: parsed_val[ck].tolist() for ck in tc.CHECKPOINT_KEYS}
            new_va_sha = tc.atomic_write_curve_predictions_csv(
                val_csv, tc.VAL_YEARS, altered_truth.tolist(), va_preds
            )
            rec = json.loads(orig_run_json)
            rec["predictions_sha256"][tc.PRED_FILENAMES["val"]] = new_va_sha
            for ck in tc.CHECKPOINT_KEYS:
                va_rmse, va_r = tc.compute_rmse_and_r_1d(parsed_val[ck], altered_truth)
                rec["checkpoint_metrics"][ck]["val_rmse"] = va_rmse
                rec["checkpoint_metrics"][ck]["val_r"] = va_r
            run_json_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_seedtruth", draws=10)
        finally:
            val_csv.write_bytes(orig_val_csv)
            run_json_path.write_text(orig_run_json, encoding="utf-8")

        # 9. Mismatched code_sha256 across runs rejected.
        try:
            rec = json.loads(orig_run_json)
            rec["code_sha256"]["transfer_curve.py"] = "0" * 64
            run_json_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_codedrift", draws=10)
        finally:
            run_json_path.write_text(orig_run_json, encoding="utf-8")

        # 10. Source pre.pt SHA-256 mismatch when --runs-root is provided rejected.
        src_pre = self.source_root / "L02-M01-S42" / "pre.pt"
        orig_src_pre = src_pre.read_bytes()
        src_pre.write_bytes(orig_src_pre + b"corrupt")
        try:
            with self.assertRaises(ValueError):
                tc.summarize_runs(
                    self.curve_root,
                    self.base / "fail_srcpre",
                    source_runs_root=self.source_root,
                    draws=10,
                )
        finally:
            src_pre.write_bytes(orig_src_pre)

        # 11. Uniform code_sha256 drift vs on-disk rejected by default, accepted with opt-in flag.
        drifted_disk = dict(self.on_disk_code, **{"transfer_curve.py": "f" * 64})
        with mock.patch.object(tc, "compute_code_sha256", return_value=drifted_disk):
            with self.assertRaises(ValueError):
                tc.summarize_runs(self.curve_root, self.base / "fail_diskdrift", draws=10)
            out_drift = self.base / "summary_diskdrift_ok"
            tc.summarize_runs(
                self.curve_root,
                out_drift,
                draws=10,
                allow_code_hash_drift=True,
            )
            audit_drift = json.loads((out_drift / "audit.json").read_text(encoding="utf-8"))
            self.assertIs(audit_drift["code_hash_drift"], True)
            self.assertIs(audit_drift["allow_code_hash_drift"], True)


# ---------------------------------------------------------------------------
# 4. Real PyTorch + NetCDF single-task end-to-end tests (CPU)
# ---------------------------------------------------------------------------
class TestTransferCurveSingleTaskEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as _np
            import scipy.io  # noqa: F401
            import torch as _torch
            from models.factorial import SeasonalForecaster, count_parameters
        except ImportError as exc:
            raise unittest.SkipTest(f"Optional dependency unavailable: {exc}")
        cls.np = _np
        cls.torch = _torch
        cls.SeasonalForecaster = SeasonalForecaster
        cls.count_parameters = staticmethod(count_parameters)
        # Configure interop threads once before any PyTorch parallel work starts.
        tc.configure_runtime(1, 42)

    @staticmethod
    def _max_state_dict_diff(sd_a, sd_b):
        if set(sd_a.keys()) != set(sd_b.keys()):
            raise AssertionError("state_dict keys differ")
        max_diff = 0.0
        for key in sd_a:
            diff = float((sd_a[key] - sd_b[key]).abs().max().item())
            if diff > max_diff:
                max_diff = diff
        return max_diff

    def test_gap_rows_never_accessed_by_load_soda_split(self):
        np = self.np
        rng = np.random.RandomState(101)
        sst = rng.normal(0.0, 0.5, size=(tc.SODA_ROWS, tc.RECORD_MONTHS, 24, 72)).astype(np.float32)
        t300 = rng.normal(0.0, 0.5, size=(tc.SODA_ROWS, tc.RECORD_MONTHS, 24, 72)).astype(np.float32)
        labels = rng.normal(0.0, 1.0, size=(tc.SODA_ROWS, 12)).astype(np.float32)

        # Poison gap rows 74..76 with NaN: load_soda_split must NEVER read them!
        sst[list(tc.GAP_ROWS)] = np.nan
        t300[list(tc.GAP_ROWS)] = np.nan
        labels[list(tc.GAP_ROWS)] = np.nan

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "soda_only"
            _write_synthetic_soda_nc(data_dir, sst, t300, labels)
            task = tc.decode_formal_task(tg.encode_task(23, 1, 42))
            train_data, val_data = tc.load_soda_split(data_dir, task)
            self.assertEqual(train_data[2], 74)
            self.assertEqual(val_data[2], 23)
            self.assertEqual(tuple(train_data[0].shape), (74, 3, 2, 24, 72))
            self.assertEqual(tuple(val_data[0].shape), (23, 3, 2, 24, 72))
            self.assertTrue(bool(self.torch.isfinite(train_data[0]).all().item()))
            self.assertTrue(bool(self.torch.isfinite(val_data[0]).all().item()))
            self.assertTrue(bool(self.torch.isfinite(train_data[1]).all().item()))
            self.assertTrue(bool(self.torch.isfinite(val_data[1]).all().item()))

    def test_end_to_end_real_model_trajectory_and_recipe_alignment(self):
        np = self.np
        torch = self.torch
        task = tc.decode_formal_task(tg.encode_task(7, 12, 42))
        run_name = tg.run_dir_name(task)

        rng = np.random.RandomState(2026)
        sst = rng.normal(0.0, 0.4, size=(tc.SODA_ROWS, tc.RECORD_MONTHS, 24, 72)).astype(np.float32)
        t300 = rng.normal(0.0, 0.4, size=(tc.SODA_ROWS, tc.RECORD_MONTHS, 24, 72)).astype(np.float32)
        # Mild signal linked to spatial mean so training loss moves smoothly.
        labels = np.empty((tc.SODA_ROWS, 12), dtype=np.float32)
        for col in range(12):
            labels[:, col] = (
                sst[:, 24 + col].mean(axis=(1, 2))
                + 0.3 * rng.normal(0.0, 1.0, size=tc.SODA_ROWS)
            ).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "soda_only_data"
            src_root = root / "lead_v1"
            out_root = root / "transfer_curve_out"
            _write_synthetic_soda_nc(data_dir, sst, t300, labels)
            # Confirm zero GODAS files exist in data_dir.
            self.assertEqual(
                sorted(p.name for p in data_dir.iterdir()),
                sorted([tc.SODA_INPUT_FILE, tc.SODA_LABEL_FILE]),
            )

            # Build real CMIP5 pre.pt snapshot and valid grid_v1 manifest.
            src_dir = src_root / run_name
            src_dir.mkdir(parents=True)
            torch.manual_seed(task.seed)
            init_model = self.SeasonalForecaster("fno", "transformer", months=3)
            self.assertEqual(self.count_parameters(init_model, real_equivalent=True), 75155)
            init_sd = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
            pre_pt_path = src_dir / "pre.pt"
            torch.save(init_sd, str(pre_pt_path))
            (src_dir / "run.json").write_text(
                json.dumps(_make_valid_source_manifest(task)) + "\n", encoding="utf-8"
            )

            # Spy on torch.load to verify weights_only=True is enforced.
            load_calls = []
            orig_load = torch.load

            def _spy_load(*args, **kwargs):
                load_calls.append(dict(kwargs))
                return orig_load(*args, **kwargs)

            with mock.patch("torch.load", side_effect=_spy_load):
                record = tc.run_task(
                    task_id=task.task_id,
                    runs_root=src_root,
                    data_dir=data_dir,
                    out_root=out_root,
                    threads=1,
                )

            self.assertGreaterEqual(len(load_calls), 1)
            self.assertTrue(all(call.get("weights_only") is True for call in load_calls))

            run_dir = out_root / run_name
            self.assertTrue((run_dir / "run.json").is_file())
            self.assertFalse((run_dir / "failed.json").exists())
            self.assertIs(record["godas_accessed"], False)
            self.assertEqual(record["parameters"], 75155)
            self.assertEqual(len(record["train_mse"]), 20)
            self.assertEqual(record["order_seed"], task.seed + 1)
            tc.check_json_clean(record, max_list=tc.N_VAL - 1)
            tc.validate_curve_manifest(record, task)

            # Re-running to the same directory must raise FileExistsError without overwriting.
            orig_run_bytes = (run_dir / "run.json").read_bytes()
            with self.assertRaises(FileExistsError):
                tc.run_task(
                    task_id=task.task_id,
                    runs_root=src_root,
                    data_dir=data_dir,
                    out_root=out_root,
                    threads=1,
                )
            self.assertEqual((run_dir / "run.json").read_bytes(), orig_run_bytes)
            self.assertFalse((run_dir / "failed.json").exists())

            # All 6 weight snapshots exist, load with weights_only=True, and match SHA-256.
            loaded_sds = {}
            for ck, fname in tc.WEIGHT_FILENAMES.items():
                wpath = run_dir / fname
                self.assertTrue(wpath.is_file() and wpath.stat().st_size > 0)
                self.assertEqual(tc._sha256_file(wpath), record["weights_sha256"][fname])
                loaded_sds[ck] = torch.load(str(wpath), map_location="cpu", weights_only=True)

            # ep00.pt must be bit-identical to source pre.pt.
            for k in init_sd:
                self.assertTrue(
                    torch.equal(loaded_sds["ep00"][k], init_sd[k]),
                    msg=f"ep00.pt differs from source pre.pt at {k}",
                )

            # Replay ep00.pt, ep10.pt, ep20.pt and verify predictions CSVs match within 1e-6.
            train_data, val_data = tc.load_soda_split(data_dir, task)
            tr_csv = tc.read_curve_predictions_csv(run_dir / "train_predictions.csv", tc.TRAIN_YEARS)
            va_csv = tc.read_curve_predictions_csv(run_dir / "val_predictions.csv", tc.VAL_YEARS)
            for ck in ("ep00", "ep10", "ep20"):
                replay_model, _ = tc.load_pretrained_model(run_dir / f"{ck}.pt")
                tr_rep = np.asarray(tc.predict_dataset(replay_model, train_data, tc.BATCH_SIZE), dtype=np.float64)
                va_rep = np.asarray(tc.predict_dataset(replay_model, val_data, tc.BATCH_SIZE), dtype=np.float64)
                self.assertLessEqual(float(np.max(np.abs(tr_rep - tr_csv[ck]))), 1e-6)
                self.assertLessEqual(float(np.max(np.abs(va_rep - va_csv[ck]))), 1e-6)

            # Single-trajectory invariance: continuous 20-epoch run WITHOUT intermediate evals/saves.
            tc.configure_runtime(1, task.seed)
            cont_model, _ = tc.load_pretrained_model(pre_pt_path)
            torch.manual_seed(task.seed + 1)
            gen = torch.Generator().manual_seed(task.seed + 1)
            opt = torch.optim.AdamW(cont_model.parameters(), lr=tc.FT_LR, weight_decay=tc.WEIGHT_DECAY)
            cont_model.train()
            sd_cont_10 = None
            x_tr, y_tr, n_tr = train_data
            for ep in range(1, 21):
                order = torch.randperm(n_tr, generator=gen)
                for bidx in order.split(tc.BATCH_SIZE):
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.mse_loss(cont_model(x_tr[bidx]), y_tr[bidx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        cont_model.parameters(), tc.GRAD_CLIP, error_if_nonfinite=True
                    )
                    opt.step()
                if ep == 10:
                    sd_cont_10 = {k: v.detach().clone() for k, v in cont_model.state_dict().items()}
            sd_cont_20 = {k: v.detach().clone() for k, v in cont_model.state_dict().items()}
            self.assertLessEqual(self._max_state_dict_diff(sd_cont_10, loaded_sds["ep10"]), 1e-7)
            self.assertLessEqual(self._max_state_dict_diff(sd_cont_20, loaded_sds["ep20"]), 1e-7)

            # Exact recipe alignment at epoch 10 against train_djf.TorchBackend.fit_stage.
            tc.configure_runtime(1, task.seed)
            djf_model, _ = tc.load_pretrained_model(pre_pt_path)
            be = djf.TorchBackend(repo_root=REPO_ROOT)
            with contextlib.redirect_stdout(io.StringIO()):
                djf_losses = be.fit_stage(
                    model=djf_model,
                    dataset=train_data,
                    stage_name="post",
                    epochs=10,
                    lr=tc.FT_LR,
                    batch_size=tc.BATCH_SIZE,
                    weight_decay=tc.WEIGHT_DECAY,
                    grad_clip=tc.GRAD_CLIP,
                    order_seed=task.seed + 1,
                )
            self.assertLessEqual(
                self._max_state_dict_diff(djf_model.state_dict(), loaded_sds["ep10"]), 1e-7
            )
            for ep_idx in range(10):
                self.assertAlmostEqual(djf_losses[ep_idx], record["train_mse"][ep_idx], places=12)

            # Non-finite weight in pre.pt -> fails, writes failed.json and NOT run.json.
            bad_src_root = root / "bad_lead_v1"
            bad_src_dir = bad_src_root / run_name
            bad_src_dir.mkdir(parents=True)
            bad_sd = {k: v.detach().clone() for k, v in init_sd.items()}
            bad_sd["head.weight"].fill_(float("nan"))
            torch.save(bad_sd, str(bad_src_dir / "pre.pt"))
            (bad_src_dir / "run.json").write_text(
                json.dumps(_make_valid_source_manifest(task)) + "\n", encoding="utf-8"
            )
            bad_out_root = root / "bad_curve_out"
            with self.assertRaises(ValueError):
                tc.run_task(
                    task_id=task.task_id,
                    runs_root=bad_src_root,
                    data_dir=data_dir,
                    out_root=bad_out_root,
                    threads=1,
                )
            bad_run_dir = bad_out_root / run_name
            self.assertTrue((bad_run_dir / "failed.json").is_file())
            self.assertFalse((bad_run_dir / "run.json").exists())

            # Non-finite complex FNO weight in pre.pt also rejected directly.
            bad_complex_pt = root / "bad_complex.pt"
            bad_complex_sd = {k: v.detach().clone() for k, v in init_sd.items()}
            bad_complex_sd["encoder.blocks.0.spectral.weight_pos"][0, 0, 0, 0] = complex(0.0, float("nan"))
            torch.save(bad_complex_sd, str(bad_complex_pt))
            with self.assertRaises(ValueError):
                tc.load_pretrained_model(bad_complex_pt)


if __name__ == "__main__":
    unittest.main()
