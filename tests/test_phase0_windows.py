"""Unit tests for validation/phase0_windows.py (synthetic data only).

Pure-stdlib contract tests always execute without third-party dependencies.
Synthetic NetCDF verification tests skip cleanly via unittest.SkipTest if
numpy or scipy is unavailable.
"""

import ast
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import phase0_windows as p0  # noqa: E402


_STDLIB_TOP_LEVEL_ALLOWLIST = frozenset(
    {
        "argparse",
        "collections",
        "csv",
        "hashlib",
        "io",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "sys",
        "typing",
    }
)
_FORBIDDEN_IMPORTS = frozenset({"torch", "models", "indices", "xro"})


def _validated_production_specs():
    return {
        src: p0._validate_source_spec(src, p0.SOURCES[src])
        for src in p0.SOURCE_ORDER
    }


class TestPhase0WindowContracts(unittest.TestCase):
    """Pure-stdlib contract tests that always run."""

    def test_production_source_definitions_and_common_parity(self):
        self.assertEqual(tuple(p0.SOURCES.keys()), ("CMIP5", "SODA", "GODAS"))
        self.assertEqual(p0.SOURCES["CMIP5"]["channels"], ("sst1", "t300"))
        self.assertEqual(p0.SOURCES["SODA"]["channels"], ("sst", "t300"))
        self.assertEqual(p0.SOURCES["GODAS"]["channels"], ("sst", "t300"))
        for src in p0.SOURCE_ORDER:
            self.assertEqual(p0.SOURCES[src]["label_var"], "pr")
        self.assertEqual(p0.SOURCES["CMIP5"]["rows"], 2961)
        self.assertEqual(p0.SOURCES["CMIP5"]["segment"], 141)
        self.assertEqual(p0.SOURCES["SODA"]["rows"], 100)
        self.assertEqual(p0.SOURCES["SODA"]["segment"], 100)
        self.assertEqual(p0.SOURCES["GODAS"]["rows"], 36)
        self.assertEqual(p0.SOURCES["GODAS"]["segment"], 36)

        specs = _validated_production_specs()
        window_rows, common_contract, cross_row = p0.build_common_window_table(specs)

        self.assertEqual(len(window_rows), 3 * 4 * 22 * 12)
        self.assertEqual(len(window_rows), 3168)
        self.assertTrue(common_contract["all_sources_parity_ok"])

        expected_totals = {
            "GODAS": (34, 8976, 8976),
            "SODA": (98, 25872, 25872),
            "CMIP5": (139, 36696, 770616),
        }
        for src, (rows_pm, pairs_pm, total_pairs) in expected_totals.items():
            info = common_contract["by_source"][src]
            self.assertTrue(info["parity_ok"])
            self.assertEqual(info["common_rows_per_member"], rows_pm)
            self.assertEqual(info["pairs_per_member"], pairs_pm)
            self.assertEqual(info["total_pairs"], total_pairs)
            for w in p0.WINDOW_LENGTHS:
                self.assertEqual(info["pairs_by_window"][str(w)], total_pairs)

        # Verify identical targets across all 4 window lengths for every (source, L, k).
        by_src_w = {}
        for row in window_rows:
            key = (row["source"], row["window_length"])
            by_src_w.setdefault(key, []).append(
                (
                    row["lead"],
                    row["k"],
                    row["first_target_start"],
                    row["first_target_end"],
                    row["last_target_start"],
                    row["last_target_end"],
                    row["total_samples"],
                )
            )
        for src in p0.SOURCE_ORDER:
            ref = by_src_w[(src, 3)]
            for w in (6, 12, 24):
                self.assertEqual(by_src_w[(src, w)], ref)

        self.assertEqual(cross_row["total_lead_season_pairs"], 264)
        self.assertEqual(cross_row["by_window"]["3"]["requires_cross_row"], 0)
        self.assertEqual(cross_row["by_window"]["3"]["max_lookback"], 0)
        self.assertEqual(cross_row["by_window"]["6"]["requires_cross_row"], 6)
        self.assertEqual(cross_row["by_window"]["6"]["max_lookback"], 1)
        self.assertEqual(cross_row["by_window"]["12"]["requires_cross_row"], 45)
        self.assertEqual(cross_row["by_window"]["12"]["max_lookback"], 1)
        self.assertEqual(cross_row["by_window"]["24"]["requires_cross_row"], 186)
        self.assertEqual(cross_row["by_window"]["24"]["lookback_1"], 141)
        self.assertEqual(cross_row["by_window"]["24"]["lookback_2"], 45)
        self.assertEqual(cross_row["by_window"]["24"]["max_lookback"], 2)

    def test_negative_index_rejection(self):
        # Negative start_in must raise ValueError (never wrap around!).
        with self.assertRaises(ValueError):
            p0.window_spec(0, 0, 23, 6, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(1, 0, 23, 24, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(0, 0, 23, 24, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(-1, 0, 2, 3, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(2, -1, 2, 3, 36)

    def test_cross_member_boundary_rejection(self):
        with self.assertRaises(ValueError):
            p0.resolve_member_window(-1, 2, 0, 23, 24, 21, 141)
        with self.assertRaises(ValueError):
            p0.resolve_member_window(21, 2, 0, 23, 24, 21, 141)
        # Member 1 row 1 with W=24, L=23, k=0 has start_in=-9 and must NOT read member 0.
        with self.assertRaises(ValueError):
            p0.resolve_member_window(1, 1, 0, 23, 24, 21, 141)

        # Valid member-isolated resolution across all 21 CMIP5 members.
        for m in range(21):
            spec = p0.resolve_member_window(m, 2, 0, 23, 24, 21, 141)
            self.assertEqual(spec["global_input_row"], m * 141)
            self.assertEqual(spec["global_label_row"], m * 141 + 2)
            self.assertGreaterEqual(spec["global_input_row"], m * 141)
            self.assertLess(spec["global_input_row"], (m + 1) * 141)
            self.assertGreaterEqual(spec["global_label_row"], m * 141)
            self.assertLess(spec["global_label_row"], (m + 1) * 141)

    def test_invalid_calendar_and_bool_rejection(self):
        # Invalid leads
        for bad_lead in (0, 1, 24, -2):
            with self.assertRaises(ValueError):
                p0.window_spec(2, 0, bad_lead, 3, 36)
        # Invalid seasons
        for bad_k in (-1, 12):
            with self.assertRaises(ValueError):
                p0.window_spec(2, bad_k, 7, 3, 36)
        # Invalid window lengths
        for bad_w in (0, 1, 9, 36, -3):
            with self.assertRaises(ValueError):
                p0.window_spec(2, 0, 7, bad_w, 36)
        # Out-of-bounds row / n_rows
        with self.assertRaises(ValueError):
            p0.window_spec(36, 0, 7, 3, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(0, 0, 7, 3, 0)

        # Bool arguments must be rejected everywhere.
        with self.assertRaises(ValueError):
            p0.window_spec(True, 0, 7, 3, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(2, False, 7, 3, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(2, 0, True, 3, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(2, 0, 7, True, 36)
        with self.assertRaises(ValueError):
            p0.window_spec(2, 0, 7, 3, True)
        with self.assertRaises(ValueError):
            p0.resolve_member_window(False, 2, 0, 7, 3, 2, 10)
        with self.assertRaises(ValueError):
            p0.resolve_member_window(0, 2, 0, 7, 3, True, 10)
        with self.assertRaises(ValueError):
            p0.resolve_member_window(0, 2, 0, 7, 3, 2, True)

    def test_cross_row_lookback_and_safe_slices(self):
        # W=3 never needs cross-row assembly.
        for lead in p0.LEADS:
            for k in range(p0.N_SEASONS):
                spec = p0.window_spec(2, k, lead, 3, 36)
                self.assertFalse(spec["requires_cross_row"])
                self.assertEqual(spec["row_lookback"], 0)
                self.assertEqual(spec["source_row"], 2)
                self.assertGreaterEqual(spec["slice_start"], 0)
                self.assertLessEqual(spec["slice_stop"], p0.RECORD_MONTHS)

        # Extreme lookback case: W=24, L=23, k=0 requires lookback=2 with safe slice [3, 27).
        for r in (2, 10, 35):
            spec = p0.window_spec(r, 0, 23, 24, 36)
            self.assertTrue(spec["requires_cross_row"])
            self.assertEqual(spec["row_lookback"], 2)
            self.assertEqual(spec["source_row"], r - 2)
            self.assertEqual(spec["slice_start"], 3)
            self.assertEqual(spec["slice_stop"], 27)
            self.assertEqual(12 * spec["source_row"] + spec["slice_start"], spec["start_in"])
            self.assertEqual(12 * spec["source_row"] + spec["slice_stop"] - 1, spec["last_in"])

    def test_tail_label_retention(self):
        n_rows = 36
        last_r = n_rows - 1
        for lead in (2, 7, 23):
            for w in p0.WINDOW_LENGTHS:
                s_ond = p0.window_spec(last_r, 9, lead, w, n_rows)
                s_ndj = p0.window_spec(last_r, 10, lead, w, n_rows)
                s_djf = p0.window_spec(last_r, 11, lead, w, n_rows)
                self.assertEqual(s_ond["target_beyond_input_months"], 0)
                self.assertEqual(s_ndj["target_beyond_input_months"], 1)
                self.assertEqual(s_djf["target_beyond_input_months"], 2)

    def test_dev_fold_safety_and_legacy_74_77_guard(self):
        prod_segments = {src: p0.SOURCES[src]["segment"] for src in p0.SOURCE_ORDER}
        result = p0.check_dev_folds(prod_segments)
        self.assertTrue(result["all_dev_folds_safe"])
        self.assertEqual(len(result["folds"]), 4)
        for fold in result["folds"]:
            self.assertTrue(fold["all_windows_safe"])
            self.assertEqual(fold["gap_rows"], 4)
            self.assertEqual(fold["by_window"]["24"]["margin_months"], 2)
            self.assertEqual(fold["by_window"]["24"]["overlap_months"], 0)

        legacy = result["legacy_74_77_guard"]
        self.assertTrue(legacy["guard_confirmed"])
        self.assertTrue(legacy["by_window"]["3"]["safe"])
        self.assertTrue(legacy["by_window"]["6"]["safe"])
        self.assertTrue(legacy["by_window"]["12"]["safe"])
        self.assertFalse(legacy["by_window"]["24"]["safe"])
        self.assertEqual(legacy["by_window"]["24"]["train_max_target_month"], 913)
        self.assertEqual(legacy["by_window"]["24"]["val_min_input_month"], 903)
        self.assertEqual(legacy["by_window"]["24"]["margin_months"], -10)
        self.assertEqual(legacy["by_window"]["24"]["overlap_months"], 11)

        # Any narrower gap (val_start - train_end == 3) fails W=24.
        narrow_soda = p0.evaluate_fold_safety("narrow_soda", "SODA", 2, 36, 39, 60, 100)
        self.assertFalse(narrow_soda["all_windows_safe"])
        self.assertTrue(narrow_soda["by_window"]["12"]["safe"])
        self.assertFalse(narrow_soda["by_window"]["24"]["safe"])
        self.assertEqual(narrow_soda["by_window"]["24"]["margin_months"], -10)
        self.assertEqual(narrow_soda["by_window"]["24"]["overlap_months"], 11)

        narrow_cmip = p0.evaluate_fold_safety("narrow_cmip", "CMIP5", 2, 110, 113, 141, 141)
        self.assertFalse(narrow_cmip["all_windows_safe"])
        self.assertFalse(narrow_cmip["by_window"]["24"]["safe"])
        self.assertEqual(narrow_cmip["by_window"]["24"]["margin_months"], -10)

    def test_cli_overwrite_and_results_archive_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()

            # 1. Existing directory refused without modification.
            existing_dir = root / "already_exists"
            existing_dir.mkdir()
            sentinel = existing_dir / "keep.txt"
            sentinel.write_text("unchanged", encoding="utf-8")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = p0.main(["--data", str(data_dir), "--out", str(existing_dir)])
            self.assertEqual(rc, 1)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")
            self.assertFalse((existing_dir / "audit.json").exists())
            self.assertNotIn(str(root), err_buf.getvalue())

            # 2. Existing regular file refused without modification.
            existing_file = root / "existing_file"
            existing_file.write_text("do_not_touch", encoding="utf-8")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = p0.main(["--data", str(data_dir), "--out", str(existing_file)])
            self.assertEqual(rc, 1)
            self.assertEqual(existing_file.read_text(encoding="utf-8"), "do_not_touch")

            # 3. Symlink refused (test directly with mock if OS restricts symlink creation).
            sym_path = root / "sym_out"
            try:
                sym_path.symlink_to(root / "nonexistent_target")
            except OSError:
                with mock.patch.object(Path, "is_symlink", return_value=True):
                    with self.assertRaises(ValueError):
                        p0.validate_out_dir(root / "mocked_sym")
            else:
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc = p0.main(["--data", str(data_dir), "--out", str(sym_path)])
                self.assertEqual(rc, 1)

            # 4. Writing inside repository results/ archive is refused.
            results_root = p0.REPO_ROOT / "results"
            results_child = results_root / "phase0-test-must-not-exist"
            with self.assertRaises(ValueError):
                p0.validate_out_dir(results_root)
            with self.assertRaises(ValueError):
                p0.validate_out_dir(results_child)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = p0.main(["--data", str(data_dir), "--out", str(results_child)])
            self.assertEqual(rc, 1)
            self.assertFalse(results_child.exists())
            self.assertNotIn(str(p0.REPO_ROOT), err_buf.getvalue())

    def test_static_ast_import_hygiene(self):
        src_path = REPO_ROOT / "validation" / "phase0_windows.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))

        # Top-level imports must be stdlib only.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertIn(root_mod, _STDLIB_TOP_LEVEL_ALLOWLIST)
            elif isinstance(node, ast.ImportFrom):
                self.assertIsNotNone(node.module)
                root_mod = node.module.split(".")[0]
                self.assertIn(root_mod, _STDLIB_TOP_LEVEL_ALLOWLIST)

        # Entire module must never import torch, models, indices, or xro.
        allowed_anywhere = _STDLIB_TOP_LEVEL_ALLOWLIST | {"numpy", "scipy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertNotIn(root_mod, _FORBIDDEN_IMPORTS)
                    self.assertIn(root_mod, allowed_anywhere)
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None:
                    root_mod = node.module.split(".")[0]
                    self.assertNotIn(root_mod, _FORBIDDEN_IMPORTS)
                    self.assertIn(root_mod, allowed_anywhere)


class TestPhase0SyntheticNetCDF(unittest.TestCase):
    """Synthetic NetCDF tests; skipped cleanly when numpy or scipy is absent."""

    np = None
    netcdf_file = None

    @classmethod
    def setUpClass(cls):
        try:
            import numpy as np
            from scipy.io import netcdf_file
        except ImportError as exc:
            raise unittest.SkipTest("numpy/scipy unavailable: %s" % exc)
        cls.np = np
        cls.netcdf_file = netcdf_file

    def _synthetic_sources(self):
        return {
            "CMIP5": {
                "input": "CMIP5.input.36mon.1861_2001.nc",
                "label": "CMIP5.label.12mon.1863_2003.nc",
                "channels": ("sst1", "t300"),
                "label_var": "pr",
                "rows": 20,
                "segment": 10,
                "role": "constructible_superset",
            },
            "SODA": {
                "input": "SODA.input.36mon.1871_1970.nc",
                "label": "SODA.label.12mon.1873_1972.nc",
                "channels": ("sst", "t300"),
                "label_var": "pr",
                "rows": 10,
                "segment": 10,
                "role": "constructible_superset",
            },
            "GODAS": {
                "input": "GODAS.input.36mon.1980_2015.nc",
                "label": "GODAS.label.12mn_3mv.1982_2017.nc",
                "channels": ("sst", "t300"),
                "label_var": "pr",
                "rows": 6,
                "segment": 6,
                "role": "used_hindcast_eval",
            },
        }

    def _synthetic_folds(self):
        return (
            ("SODA_syn", "SODA", 2, 4, 8, 10),
            ("CMIP5_syn", "CMIP5", 2, 4, 8, 10),
        )

    def _build_member_timelines(self, n_members, segment, seed_offset):
        np = self.np
        n_months = 12 * segment + 24
        # Deterministic distinct float32 timelines well within [-50, 50].
        t_idx = np.arange(n_months, dtype=np.float32)[:, None, None]
        lat_idx = np.arange(24, dtype=np.float32)[None, :, None]
        lon_idx = np.arange(72, dtype=np.float32)[None, None, :]
        timelines = np.empty((n_members, 2, n_months, 24, 72), dtype=np.float32)
        for m in range(n_members):
            # Large member-specific offset ensures adjacent members never match across boundary.
            member_shift = np.float32((-12.0 if m % 2 == 0 else 17.375) + 0.5 * seed_offset + 3.0 * m)
            timelines[m, 0] = member_shift + np.float32(0.05) * t_idx + np.float32(0.01) * lat_idx + np.float32(0.001) * lon_idx
            timelines[m, 1] = -member_shift + np.float32(0.04) * t_idx - np.float32(0.01) * lat_idx + np.float32(0.002) * lon_idx
        return timelines

    def _rows_from_timelines(self, timelines, segment):
        np = self.np
        n_members = timelines.shape[0]
        rows = n_members * segment
        out = np.empty((2, rows, 36, 24, 72), dtype=np.float32)
        for m in range(n_members):
            for r in range(segment):
                out[0, m * segment + r] = timelines[m, 0, 12 * r: 12 * r + 36]
                out[1, m * segment + r] = timelines[m, 1, 12 * r: 12 * r + 36]
        return out[0], out[1]

    def _write_input_nc(
        self,
        path,
        sst_name,
        t300_name,
        sst_arr,
        t300_arr,
        lev=None,
        lat=None,
        lon=None,
        include_sst=True,
    ):
        np = self.np
        lev_v = np.arange(1, 37, dtype=np.int32) if lev is None else lev
        lat_v = np.arange(-55, 61, 5, dtype=np.float32) if lat is None else lat
        lon_v = np.arange(0, 360, 5, dtype=np.float32) if lon is None else lon
        rows = int(sst_arr.shape[0])
        with self.netcdf_file(str(path), "w") as ds:
            ds.createDimension("time", rows)
            ds.createDimension("lev", int(lev_v.shape[0]))
            ds.createDimension("lat", int(lat_v.shape[0]))
            ds.createDimension("lon", int(lon_v.shape[0]))

            v_lev = ds.createVariable("lev", "i", ("lev",))
            v_lev[:] = lev_v
            v_lat = ds.createVariable("lat", "f", ("lat",))
            v_lat[:] = lat_v
            v_lon = ds.createVariable("lon", "f", ("lon",))
            v_lon[:] = lon_v

            if include_sst:
                v_sst = ds.createVariable(sst_name, "f", ("time", "lev", "lat", "lon"))
                v_sst[:] = sst_arr.astype(np.float32)
            v_t300 = ds.createVariable(t300_name, "f", ("time", "lev", "lat", "lon"))
            v_t300[:] = t300_arr.astype(np.float32)

    def _write_label_nc(
        self,
        path,
        rows,
        pr_arr=None,
        lev=None,
        include_pr=True,
    ):
        np = self.np
        lev_v = np.arange(1, 13, dtype=np.int32) if lev is None else lev
        if pr_arr is None:
            pr_arr = np.linspace(-1.5, 1.5, rows * 12, dtype=np.float32).reshape(rows, 12, 1, 1)
        with self.netcdf_file(str(path), "w") as ds:
            ds.createDimension("time", rows)
            ds.createDimension("lev", int(lev_v.shape[0]))
            ds.createDimension("lat", 1)
            ds.createDimension("lon", 1)

            v_lev = ds.createVariable("lev", "i", ("lev",))
            v_lev[:] = lev_v
            if include_pr:
                v_pr = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
                v_pr[:] = pr_arr.astype(np.float32)

    def _populate_valid_dataset(self, data_dir, syn_sources):
        timelines_map = {}
        for idx, src in enumerate(p0.SOURCE_ORDER):
            spec = syn_sources[src]
            n_members = spec["rows"] // spec["segment"]
            tl = self._build_member_timelines(n_members, spec["segment"], idx)
            timelines_map[src] = tl
            sst_arr, t300_arr = self._rows_from_timelines(tl, spec["segment"])
            self._write_input_nc(
                data_dir / spec["input"],
                spec["channels"][0],
                spec["channels"][1],
                sst_arr,
                t300_arr,
            )
            self._write_label_nc(data_dir / spec["label"], spec["rows"])
        return timelines_map

    def test_happy_path_e2e_cli_and_no_leakage(self):
        syn_sources = self._synthetic_sources()
        syn_folds = self._synthetic_folds()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "synthetic_data"
            data_dir.mkdir()
            self._populate_valid_dataset(data_dir, syn_sources)
            out_dir = root / "phase0_out"

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with mock.patch.object(p0, "SOURCES", syn_sources), \
                 mock.patch.object(p0, "DEV_FOLDS", syn_folds), \
                 mock.patch.object(p0, "CHUNK_ROWS", 4), \
                 contextlib.redirect_stdout(out_buf), \
                 contextlib.redirect_stderr(err_buf):
                rc = p0.main(["--data", str(data_dir), "--out", str(out_dir)])

            self.assertEqual(rc, 0, msg="stdout=%s stderr=%s" % (out_buf.getvalue(), err_buf.getvalue()))
            self.assertEqual(err_buf.getvalue(), "")

            sources_csv = out_dir / "sources.csv"
            windows_csv = out_dir / "windows.csv"
            audit_json = out_dir / "audit.json"
            self.assertTrue(sources_csv.is_file())
            self.assertTrue(windows_csv.is_file())
            self.assertTrue(audit_json.is_file())

            with sources_csv.open("r", encoding="utf-8", newline="") as fh:
                s_rows = list(csv.DictReader(fh))
            self.assertEqual(len(s_rows), 3)
            self.assertEqual([r["source"] for r in s_rows], ["CMIP5", "SODA", "GODAS"])
            for row in s_rows:
                self.assertEqual(row["status"], "PASS")
                self.assertEqual(row["overlap_mismatch_count"], "0")
                self.assertEqual(row["label_var"], "pr")
                self.assertEqual(row["label_semantic"], "nino34_3mv_not_precipitation")

            with windows_csv.open("r", encoding="utf-8", newline="") as fh:
                w_rows = list(csv.DictReader(fh))
            self.assertEqual(len(w_rows), 3168)

            audit = json.loads(audit_json.read_text(encoding="utf-8"))
            self.assertEqual(audit["schema_version"], "phase0_windows_v1")
            self.assertEqual(audit["scope"], "phase0_ocean_input_windows_partial")
            self.assertIs(audit["phase0_complete"], False)
            self.assertEqual(audit["status"], "PASS")
            self.assertEqual(audit["failures"], [])
            self.assertEqual(audit["outputs"]["sources_rows"], 3)
            self.assertEqual(audit["outputs"]["windows_rows"], 3168)
            self.assertEqual(audit["sources"]["CMIP5"]["overlap_checked_pairs"], 36)
            self.assertEqual(audit["sources"]["SODA"]["overlap_checked_pairs"], 18)
            self.assertEqual(audit["sources"]["GODAS"]["overlap_checked_pairs"], 10)
            self.assertTrue(audit["dev_fold_safety"]["all_dev_folds_safe"])
            self.assertTrue(audit["dev_fold_safety"]["legacy_74_77_guard"]["guard_confirmed"])
            self.assertTrue(audit["cross_row_window_summary"]["all_runtime_checks_ok"])
            self.assertEqual(
                audit["boundary_guards"],
                {
                    "touched_2018_plus": False,
                    "models_imported": False,
                    "extra_indices_computed": False,
                    "raw_fields_written": False,
                    "annual_series_written": False,
                },
            )

            # Verify zero leakage of temp paths or raw synthetic grid values.
            all_text = "\n".join(
                [
                    sources_csv.read_text(encoding="utf-8"),
                    windows_csv.read_text(encoding="utf-8"),
                    audit_json.read_text(encoding="utf-8"),
                    out_buf.getvalue(),
                    err_buf.getvalue(),
                ]
            )
            self.assertNotIn(str(root), all_text)
            self.assertNotIn(str(data_dir), all_text)
            self.assertNotIn(str(out_dir), all_text)
            self.assertNotIn("17.375", all_text)

            # Second run to same --out must refuse overwrite.
            before_bytes = audit_json.read_bytes()
            err2 = io.StringIO()
            with mock.patch.object(p0, "SOURCES", syn_sources), \
                 mock.patch.object(p0, "DEV_FOLDS", syn_folds), \
                 contextlib.redirect_stderr(err2):
                rc2 = p0.main(["--data", str(data_dir), "--out", str(out_dir)])
            self.assertEqual(rc2, 1)
            self.assertEqual(audit_json.read_bytes(), before_bytes)

    def test_adjacent_cmip5_members_isolated(self):
        syn_sources = self._synthetic_sources()
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            tl_map = self._populate_valid_dataset(data_dir, syn_sources)
            cmip_meta = p0._validate_source_spec("CMIP5", syn_sources["CMIP5"])

            # Confirm member 0 last row and member 1 first row differ dramatically.
            sst_arr, _ = self._rows_from_timelines(tl_map["CMIP5"], 10)
            self.assertFalse(self.np.array_equal(sst_arr[9, 12:], sst_arr[10, :24]))

            rec, failures = p0.verify_source_netcdf(data_dir, cmip_meta, chunk_rows=4)
            self.assertEqual(rec["status"], "PASS")
            self.assertEqual(failures, [])
            # 2 members * (10 - 1) consecutive pairs * 2 channels = 36 (never 19 * 2 = 38).
            self.assertEqual(rec["overlap_checked_pairs"], 36)
            self.assertEqual(rec["overlap_mismatch_count"], 0)
            self.assertTrue(rec["overlap_ok"])

    def test_within_member_overlap_corruption_sst_and_t300(self):
        syn_sources = self._synthetic_sources()
        syn_folds = self._synthetic_folds()
        for corrupt_channel in ("sst1", "t300"):
            with self.subTest(channel=corrupt_channel):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    data_dir = root / "data"
                    data_dir.mkdir()
                    tl_map = self._populate_valid_dataset(data_dir, syn_sources)
                    sst_arr, t300_arr = self._rows_from_timelines(tl_map["CMIP5"], 10)
                    if corrupt_channel == "sst1":
                        # Intra-chunk mismatch: row 5 overlapping with row 4 in member 0.
                        sst_arr[5, 0, 0, 0] += self.np.float32(1.0)
                    else:
                        # Cross-chunk mismatch (chunk_rows=4): row 14 overlapping with row 13 in member 1.
                        t300_arr[14, 10, 5, 5] += self.np.float32(1.0)
                    self._write_input_nc(
                        data_dir / syn_sources["CMIP5"]["input"],
                        "sst1",
                        "t300",
                        sst_arr,
                        t300_arr,
                    )

                    cmip_meta = p0._validate_source_spec("CMIP5", syn_sources["CMIP5"])
                    rec, failures = p0.verify_source_netcdf(data_dir, cmip_meta, chunk_rows=4)
                    self.assertEqual(rec["status"], "FAIL")
                    self.assertFalse(rec["overlap_ok"])
                    self.assertEqual(rec["overlap_mismatch_count"], 1)
                    self.assertGreaterEqual(len(failures), 1)

                    out_dir = root / "out"
                    out_buf = io.StringIO()
                    with mock.patch.object(p0, "SOURCES", syn_sources), \
                         mock.patch.object(p0, "DEV_FOLDS", syn_folds), \
                         mock.patch.object(p0, "CHUNK_ROWS", 4), \
                         contextlib.redirect_stdout(out_buf):
                        rc = p0.main(["--data", str(data_dir), "--out", str(out_dir)])
                    self.assertEqual(rc, 1)
                    audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
                    self.assertEqual(audit["status"], "FAIL")
                    self.assertEqual(audit["sources"]["CMIP5"]["overlap_mismatch_count"], 1)

    def test_bad_axes_missing_vars_and_non_finite_values(self):
        np = self.np
        syn_sources = self._synthetic_sources()
        cases = (
            "bad_input_lev",
            "bad_input_lat",
            "bad_input_lon",
            "bad_label_lev",
            "missing_sst1",
            "missing_pr",
            "nan_in_input",
            "oob_in_label",
        )
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    data_dir = Path(tmp)
                    tl_map = self._populate_valid_dataset(data_dir, syn_sources)
                    spec = syn_sources["CMIP5"]
                    sst_arr, t300_arr = self._rows_from_timelines(tl_map["CMIP5"], spec["segment"])
                    in_path = data_dir / spec["input"]
                    lb_path = data_dir / spec["label"]

                    if case == "bad_input_lev":
                        self._write_input_nc(
                            in_path, "sst1", "t300", sst_arr, t300_arr,
                            lev=np.arange(0, 36, dtype=np.int32),
                        )
                    elif case == "bad_input_lat":
                        self._write_input_nc(
                            in_path, "sst1", "t300", sst_arr, t300_arr,
                            lat=np.arange(-60, 56, 5, dtype=np.float32),
                        )
                    elif case == "bad_input_lon":
                        self._write_input_nc(
                            in_path, "sst1", "t300", sst_arr, t300_arr,
                            lon=np.arange(-180, 180, 5, dtype=np.float32),
                        )
                    elif case == "bad_label_lev":
                        self._write_label_nc(
                            lb_path, spec["rows"], lev=np.arange(0, 12, dtype=np.int32)
                        )
                    elif case == "missing_sst1":
                        self._write_input_nc(
                            in_path, "sst", "t300", sst_arr, t300_arr, include_sst=True
                        )
                    elif case == "missing_pr":
                        self._write_label_nc(lb_path, spec["rows"], include_pr=False)
                    elif case == "nan_in_input":
                        sst_arr[3, 4, 2, 2] = np.float32(np.nan)
                        self._write_input_nc(in_path, "sst1", "t300", sst_arr, t300_arr)
                    elif case == "oob_in_label":
                        pr_arr = np.zeros((spec["rows"], 12, 1, 1), dtype=np.float32)
                        pr_arr[2, 5, 0, 0] = np.float32(101.5)
                        self._write_label_nc(lb_path, spec["rows"], pr_arr=pr_arr)

                    cmip_meta = p0._validate_source_spec("CMIP5", spec)
                    rec, failures = p0.verify_source_netcdf(data_dir, cmip_meta, chunk_rows=4)
                    self.assertEqual(rec["status"], "FAIL")
                    self.assertGreaterEqual(len(failures), 1)
                    for item in failures:
                        self.assertNotIn(str(data_dir), item["message"])

    def test_cross_row_window_value_equivalence_on_synthetic_netcdf(self):
        np = self.np
        syn_sources = self._synthetic_sources()
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            tl_map = self._populate_valid_dataset(data_dir, syn_sources)
            member1_sst = tl_map["CMIP5"][1, 0]
            in_path = data_dir / syn_sources["CMIP5"]["input"]

            test_cases = (
                (2, 0, 23, 24, 2),  # extreme lookback=2
                (3, 0, 10, 24, 1),  # lookback=1
                (2, 1, 20, 12, 1),  # W=12 lookback=1
                (2, 0, 23, 6, 1),   # W=6 lookback=1
                (2, 5, 7, 3, 0),    # W=3 in-row
            )
            with self.netcdf_file(str(in_path), "r", mmap=True) as ds:
                var = ds.variables["sst1"]
                try:
                    for r, k, lead, w, want_lb in test_cases:
                        spec = p0.resolve_member_window(1, r, k, lead, w, 2, 10)
                        self.assertEqual(spec["row_lookback"], want_lb)
                        extracted = np.array(
                            var.data[spec["global_input_row"], spec["slice_start"]:spec["slice_stop"]],
                            dtype=np.float32,
                            copy=True,
                        )
                        truth = member1_sst[spec["start_in"]:spec["last_in"] + 1]
                        self.assertEqual(extracted.shape, (w, 24, 72))
                        self.assertTrue(np.array_equal(extracted, truth))

                        if spec["requires_cross_row"]:
                            # Confirm naive negative slice on label row would fail (empty or wrong).
                            naive = np.array(
                                var.data[spec["global_label_row"], spec["local_start"]:spec["local_stop"]],
                                dtype=np.float32,
                                copy=True,
                            )
                            self.assertFalse(
                                naive.shape == truth.shape and bool(np.array_equal(naive, truth))
                            )
                finally:
                    del var


if __name__ == "__main__":
    unittest.main()
