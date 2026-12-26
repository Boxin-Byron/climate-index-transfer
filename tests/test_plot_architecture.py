"""Synthetic unit tests for scripts/plot_architecture.py."""

import ast
import copy
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import re
import struct
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_architecture.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_architecture", str(SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_architecture module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PA = _load_module()

SUMMARY_HEADER = ",".join(PA.SUMMARY_REQUIRED_COLUMNS)
PAIRED_HEADER = ",".join(PA.PAIRED_REQUIRED_COLUMNS)

METHOD_META = {
    "fno_tf_post": ("fno_tf", "post"),
    "drop_tf_post": ("drop_tf", "post"),
    "ham30_post": ("ham30", "post"),
    "ham": ("ham", "baseline"),
}

# Purely synthetic sentinel summary metrics (r, rmse) across 7 leads x 4 methods.
SYNTHETIC_SUMMARY = {
    "fno_tf_post": {
        "L03": (0.881234, 0.412345),
        "L07": (0.712345, 0.618765),
        "L12": (0.531234, 0.771234),
        "L15": (0.421234, 0.824567),
        "L18": (0.331234, 0.878901),
        "L21": (0.241234, 0.923456),
        "L23": (0.161234, 0.958765),
    },
    "drop_tf_post": {
        "L03": (0.889012, 0.404321),
        "L07": (0.724567, 0.606543),
        "L12": (0.562345, 0.742345),
        "L15": (0.456789, 0.791234),
        "L18": (0.368901, 0.842345),
        "L21": (0.289012, 0.876543),
        "L23": (0.214567, 0.903456),
    },
    "ham30_post": {
        "L03": (0.873456, 0.419876),
        "L07": (0.704321, 0.625432),
        "L12": (0.514567, 0.783456),
        "L15": (0.402345, 0.836789),
        "L18": (0.304567, 0.892345),
        "L21": (0.205678, 0.935678),
        "L23": (0.132345, 0.967890),
    },
    "ham": {
        "L03": (0.858765, 0.448901),
        "L07": (0.745678, 0.592345),
        "L12": (0.634567, 0.708901),
        "L15": (0.552345, 0.754321),
        "L18": (0.471234, 0.793456),
        "L21": (0.382345, 0.829012),
        "L23": (0.312345, 0.851234),
    },
}

# Purely synthetic sentinel paired LONG comparisons (delta_rmse, rmse_low, rmse_high).
SYNTHETIC_PAIRED = {
    "drop_tf_post": (-0.044500, -0.068200, -0.021100),
    "ham30_post": (-0.011200, -0.039400, 0.016800),
    "cnn_tf_post": (0.014600, -0.012400, 0.041900),
    "early_fno_post": (0.004200, -0.023500, 0.031700),
}


def _summary_row(scope, method, variant, stage, cells, n_years, r_val, rmse_val):
    r_str = "" if r_val is None else ("%.6f" % r_val if isinstance(r_val, float) else str(r_val))
    rmse_str = "%.6f" % rmse_val if isinstance(rmse_val, float) else str(rmse_val)
    return "%s,%s,%s,%s,%s,%s,%s,%s,0.500000,0.400000,0.010000,0.750000" % (
        scope, method, variant, stage, cells, n_years, r_str, rmse_str,
    )


def _paired_row(scope, a_method, b_method, cells, n_years, block_years, draws, delta_rmse, rmse_low, rmse_high):
    d_str = "%.6f" % delta_rmse if isinstance(delta_rmse, float) else str(delta_rmse)
    lo_str = "%.6f" % rmse_low if isinstance(rmse_low, float) else str(rmse_low)
    hi_str = "%.6f" % rmse_high if isinstance(rmse_high, float) else str(rmse_high)
    return "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0.010000,-0.020000,0.040000" % (
        scope, a_method, b_method, cells, n_years, block_years, draws, d_str, lo_str, hi_str,
    )


def _make_synthetic_summary_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _summary_row("L03", "zero", "zero", "baseline", 12, 34, None, 0.880000),
            _summary_row("L15", "zero", "zero", "baseline", 12, 34, None, 0.880000),
            _summary_row("L03", "persistence", "persistence", "baseline", 12, 34, 0.650000, 0.720000),
            _summary_row("L07", "fno_tf_pre", "fno_tf", "pre", 12, 34, 0.680000, 0.640000),
            _summary_row("L12", "cnn_tf_post", "cnn_tf", "post", 12, 34, 0.480000, 0.800000),
            _summary_row("L18", "early_fno_post", "early_fno", "post", 12, 34, 0.310000, 0.880000),
            _summary_row("L05", "fno_tf_post", "fno_tf", "post", 12, 34, 0.780000, 0.520000),
            _summary_row("LONG", "fno_tf_post", "fno_tf", "post", 48, 34, 0.270000, 0.900000),
            _summary_row("ALL", "ham", "ham", "baseline", 84, 34, 0.550000, 0.720000),
            _summary_row("ALL", "zero", "zero", "baseline", 84, 34, None, 0.880000),
        ])
    core = []
    for method, leads_map in SYNTHETIC_SUMMARY.items():
        variant, stage = METHOD_META[method]
        for scope, (r_val, rmse_val) in leads_map.items():
            core.append(_summary_row(scope, method, variant, stage, 12, 34, r_val, rmse_val))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([SUMMARY_HEADER] + rows) + "\n"


def _make_synthetic_paired_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _paired_row("L03", "drop_tf_post", "fno_tf_post", 12, 34, 3, 10000, -0.005000, -0.020000, 0.010000),
            _paired_row("L15", "ham30_post", "fno_tf_post", 12, 34, 3, 10000, 0.002000, -0.025000, 0.029000),
            _paired_row("ALL", "drop_tf_post", "fno_tf_post", 84, 34, 3, 10000, -0.030000, -0.050000, -0.010000),
            _paired_row("LONG", "fno_tf_post", "ham", 48, 34, 3, 10000, 0.085000, 0.020000, 0.150000),
            _paired_row("LONG", "drop_tf_post", "drop_tf_pre", 48, 34, 3, 10000, -0.031000, -0.080000, 0.015000),
            _paired_row("LONG", "other_method", "fno_tf_post", 48, 34, 3, 10000, "nan", "nan", "nan"),
        ])
    core = []
    for a_method, (delta_val, low_val, high_val) in SYNTHETIC_PAIRED.items():
        core.append(
            _paired_row("LONG", a_method, "fno_tf_post", 48, 34, 3, 10000, delta_val, low_val, high_val)
        )
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([PAIRED_HEADER] + rows) + "\n"


def _write_csv(path, text, newline="\n"):
    raw = text.replace("\n", newline).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_input_dir(in_dir, summary_text=None, paired_text=None, newline="\n"):
    in_dir.mkdir(parents=True, exist_ok=True)
    s_text = _make_synthetic_summary_csv() if summary_text is None else summary_text
    p_text = _make_synthetic_paired_csv() if paired_text is None else paired_text
    s_sha = _write_csv(in_dir / "summary.csv", s_text, newline=newline)
    p_sha = _write_csv(in_dir / "paired.csv", p_text, newline=newline)
    return s_sha, p_sha


class TestVerificationAndParsing(unittest.TestCase):
    def test_expected_sha256_constants_exact(self):
        self.assertEqual(
            PA.SUMMARY_SHA256,
            "edc9ffa40ae30d62faf017307c66424b3e3c651c1f11e76ba3611ef7bd0d193f",
        )
        self.assertEqual(
            PA.PAIRED_SHA256,
            "6aca418db96729f01c6e3ea1de973769fcc7f01c27922bf8c3b91635fa42df7f",
        )

    def test_verify_and_read_inputs_directory_and_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing directory
            missing_dir = tmp_path / "missing_dir"
            with self.assertRaises(FileNotFoundError) as ctx_miss_dir:
                PA.verify_and_read_inputs(missing_dir)
            self.assertNotIn(tmp, str(ctx_miss_dir.exception))

            # Regular file passed as directory
            file_as_dir = tmp_path / "not_a_dir.csv"
            file_as_dir.write_text("dummy\n", encoding="utf-8")
            with self.assertRaises(OSError) as ctx_file_dir:
                PA.verify_and_read_inputs(file_as_dir)
            self.assertNotIn(tmp, str(ctx_file_dir.exception))

            # Missing summary.csv
            only_paired = tmp_path / "only_paired"
            only_paired.mkdir()
            p_sha_only = _write_csv(only_paired / "paired.csv", _make_synthetic_paired_csv())
            with mock.patch.object(PA, "PAIRED_SHA256", p_sha_only):
                with self.assertRaises(FileNotFoundError) as ctx_no_s:
                    PA.verify_and_read_inputs(only_paired)
                self.assertNotIn(tmp, str(ctx_no_s.exception))

            # Missing paired.csv
            only_summary = tmp_path / "only_summary"
            only_summary.mkdir()
            s_sha_only = _write_csv(only_summary / "summary.csv", _make_synthetic_summary_csv())
            with mock.patch.object(PA, "SUMMARY_SHA256", s_sha_only):
                with self.assertRaises(FileNotFoundError) as ctx_no_p:
                    PA.verify_and_read_inputs(only_summary)
                self.assertNotIn(tmp, str(ctx_no_p.exception))

            # Subdirectory named summary.csv or paired.csv
            subdir_s = tmp_path / "subdir_summary"
            (subdir_s / "summary.csv").mkdir(parents=True)
            _write_csv(subdir_s / "paired.csv", _make_synthetic_paired_csv())
            with self.assertRaises(IsADirectoryError) as ctx_sub_s:
                PA.verify_and_read_inputs(subdir_s)
            self.assertNotIn(tmp, str(ctx_sub_s.exception))

            subdir_p = tmp_path / "subdir_paired"
            subdir_p.mkdir()
            s_sha_sp = _write_csv(subdir_p / "summary.csv", _make_synthetic_summary_csv())
            (subdir_p / "paired.csv").mkdir()
            with mock.patch.object(PA, "SUMMARY_SHA256", s_sha_sp):
                with self.assertRaises(IsADirectoryError) as ctx_sub_p:
                    PA.verify_and_read_inputs(subdir_p)
                self.assertNotIn(tmp, str(ctx_sub_p.exception))

            # Valid input directory: uppercase and lowercase SHA matching
            in_dir = tmp_path / "valid_in"
            s_text = _make_synthetic_summary_csv()
            p_text = _make_synthetic_paired_csv()
            s_sha, p_sha = _write_input_dir(in_dir, s_text, p_text, newline="\n")

            with mock.patch.object(PA, "SUMMARY_SHA256", s_sha.upper()), \
                    mock.patch.object(PA, "PAIRED_SHA256", p_sha.upper()):
                got_s, got_p = PA.verify_and_read_inputs(in_dir)
                self.assertEqual(got_s, s_text)
                self.assertEqual(got_p, p_text)

            with mock.patch.object(PA, "SUMMARY_SHA256", s_sha), \
                    mock.patch.object(PA, "PAIRED_SHA256", p_sha):
                got_s, got_p = PA.verify_and_read_inputs(in_dir)
                self.assertEqual(got_s, s_text)
                self.assertEqual(got_p, p_text)

                # Single-byte tamper and CRLF tamper on each file
                for fname in ("summary.csv", "paired.csv"):
                    fpath = in_dir / fname
                    orig = fpath.read_bytes()
                    try:
                        fpath.write_bytes(orig + b" ")
                        with self.assertRaises(ValueError) as ctx_tamper:
                            PA.verify_and_read_inputs(in_dir)
                        self.assertNotIn(tmp, str(ctx_tamper.exception))

                        fpath.write_bytes(orig.replace(b"\n", b"\r\n"))
                        with self.assertRaises(ValueError) as ctx_crlf:
                            PA.verify_and_read_inputs(in_dir)
                        self.assertNotIn(tmp, str(ctx_crlf.exception))
                    finally:
                        fpath.write_bytes(orig)

            # Invalid UTF-8 on summary.csv and paired.csv
            bad_utf8 = b"\xff\xfe\x80\x81"
            bad_sha = hashlib.sha256(bad_utf8).hexdigest()

            bad_s_dir = tmp_path / "bad_utf8_s"
            bad_s_dir.mkdir()
            (bad_s_dir / "summary.csv").write_bytes(bad_utf8)
            p_sha_bs = _write_csv(bad_s_dir / "paired.csv", p_text)
            with mock.patch.object(PA, "SUMMARY_SHA256", bad_sha), \
                    mock.patch.object(PA, "PAIRED_SHA256", p_sha_bs):
                with self.assertRaises(ValueError) as ctx_us:
                    PA.verify_and_read_inputs(bad_s_dir)
                self.assertIn("Invalid UTF-8", str(ctx_us.exception))
                self.assertNotIn(tmp, str(ctx_us.exception))

            bad_p_dir = tmp_path / "bad_utf8_p"
            bad_p_dir.mkdir()
            s_sha_bp = _write_csv(bad_p_dir / "summary.csv", s_text)
            (bad_p_dir / "paired.csv").write_bytes(bad_utf8)
            with mock.patch.object(PA, "SUMMARY_SHA256", s_sha_bp), \
                    mock.patch.object(PA, "PAIRED_SHA256", bad_sha):
                with self.assertRaises(ValueError) as ctx_up:
                    PA.verify_and_read_inputs(bad_p_dir)
                self.assertIn("Invalid UTF-8", str(ctx_up.exception))
                self.assertNotIn(tmp, str(ctx_up.exception))

    def test_summary_scrambled_and_unrelated_rows_parsed_cleanly(self):
        parsed = PA.parse_summary_csv(_make_synthetic_summary_csv(scrambled=True, include_extra=True))
        self.assertEqual(set(parsed.keys()), {"fno_tf_post", "drop_tf_post", "ham30_post", "ham"})
        for method, leads_map in SYNTHETIC_SUMMARY.items():
            self.assertEqual(set(parsed[method].keys()), {s for s, _m in PA.LEAD_SPECS})
            for scope, (exp_r, exp_rmse) in leads_map.items():
                self.assertAlmostEqual(parsed[method][scope]["r"], exp_r, places=6)
                self.assertAlmostEqual(parsed[method][scope]["rmse"], exp_rmse, places=6)

    def test_summary_validation_failures(self):
        base = _make_synthetic_summary_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate (scope, method)
        with self.assertRaises(ValueError):
            PA.parse_summary_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing required row (incomplete 7x4)
        with self.assertRaises(ValueError):
            PA.parse_summary_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong variant or stage
        for col_idx, bad_val in ((2, "wrong_var"), (3, "pre"), (3, "baseline")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PA.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Wrong stage on ham baseline row
        ham_idx = next(i for i, ln in enumerate(lines) if ",ham,ham,baseline," in ln)
        ham_parts = lines[ham_idx].split(",")
        ham_parts[3] = "post"
        with self.assertRaises(ValueError):
            PA.parse_summary_csv("\n".join(lines[:ham_idx] + [",".join(ham_parts)] + lines[ham_idx + 1:]) + "\n")

        # Wrong cells / n_years
        for col_idx, bad_val in ((4, "48"), (4, "0"), (5, "33"), (5, "35")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PA.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Invalid strict unsigned integers on cells and n_years
        for col_idx, bad_int in (
            (4, "12.0"), (4, "012"), (4, "+12"), (4, "-12"), (4, "abc"),
            (5, "34.0"), (5, "034"), (5, "+34"), (5, "-34"), (5, "abc"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PA.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Out-of-range, blank, or non-finite r
        for bad_r in ("1.05", "-1.05", "nan", "inf", "-inf", "abc", ""):
            parts = lines[1].split(",")
            parts[6] = bad_r
            with self.assertRaises(ValueError):
                PA.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Negative or non-finite rmse
        for bad_rmse in ("-0.01", "nan", "inf", "-inf", "abc", ""):
            parts = lines[1].split(",")
            parts[7] = bad_rmse
            with self.assertRaises(ValueError):
                PA.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Malformed headers and row widths
        with self.assertRaises(ValueError):
            PA.parse_summary_csv("")
        with self.assertRaises(ValueError):
            PA.parse_summary_csv(lines[0] + ",scope\n" + lines[1] + ",L03\n")
        with self.assertRaises(ValueError):
            PA.parse_summary_csv(lines[0] + ",\n" + lines[1] + ",\n")
        missing_col = ",".join(PA.SUMMARY_REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PA.parse_summary_csv(missing_col + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PA.parse_summary_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PA.parse_summary_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")

    def test_paired_scrambled_and_unrelated_rows_parsed_cleanly(self):
        parsed = PA.parse_paired_csv(_make_synthetic_paired_csv(scrambled=True, include_extra=True))
        self.assertEqual(
            list(parsed.keys()),
            ["drop_tf_post", "ham30_post", "cnn_tf_post", "early_fno_post"],
        )
        for a_method, (exp_d, exp_lo, exp_hi) in SYNTHETIC_PAIRED.items():
            self.assertAlmostEqual(parsed[a_method]["delta_rmse"], exp_d, places=6)
            self.assertAlmostEqual(parsed[a_method]["rmse_low"], exp_lo, places=6)
            self.assertAlmostEqual(parsed[a_method]["rmse_high"], exp_hi, places=6)

    def test_paired_validation_failures(self):
        base = _make_synthetic_paired_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate (scope, a, b)
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing required comparison
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong cells / n_years / block_years / draws
        for col_idx, bad_val in ((3, "12"), (3, "84"), (4, "33"), (5, "5"), (6, "5000")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PA.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Invalid strict uints
        for col_idx, bad_int in (
            (3, "48.0"), (3, "048"), (3, "+48"), (3, "-48"), (3, "abc"),
            (4, "034"), (4, "+34"),
            (5, "03"), (5, "-3"),
            (6, "010000"), (6, "10000.0"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PA.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Non-finite floats on delta_rmse, rmse_low, rmse_high
        for col_idx in (7, 8, 9):
            for bad_v in ("nan", "inf", "-inf", "abc", ""):
                parts = lines[1].split(",")
                parts[col_idx] = bad_v
                with self.assertRaises(ValueError):
                    PA.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Invalid CI ordering: rmse_low > delta_rmse
        parts_lo = lines[1].split(",")
        parts_lo[8] = "%.6f" % (float(parts_lo[7]) + 0.005)
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("\n".join([lines[0], ",".join(parts_lo)] + lines[2:]) + "\n")

        # Invalid CI ordering: delta_rmse > rmse_high
        parts_hi = lines[1].split(",")
        parts_hi[9] = "%.6f" % (float(parts_hi[7]) - 0.005)
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("\n".join([lines[0], ",".join(parts_hi)] + lines[2:]) + "\n")

        # Swapped CI bounds: rmse_low > rmse_high
        parts_sw = lines[1].split(",")
        parts_sw[8], parts_sw[9] = parts_sw[9], parts_sw[8]
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("\n".join([lines[0], ",".join(parts_sw)] + lines[2:]) + "\n")

        # Malformed headers and row widths
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("")
        with self.assertRaises(ValueError):
            PA.parse_paired_csv(lines[0] + ",scope\n" + lines[1] + ",LONG\n")
        with self.assertRaises(ValueError):
            PA.parse_paired_csv(lines[0] + ",\n" + lines[1] + ",\n")
        missing_col = ",".join(PA.PAIRED_REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PA.parse_paired_csv(missing_col + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PA.parse_paired_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")


class TestSafetyAndStaticHygiene(unittest.TestCase):
    def test_cli_defaults_and_no_bypass_flags(self):
        args = PA.parse_args(["--out", "fresh_dir"])
        self.assertEqual(args.input, Path("results/nino34/lead_controls"))
        self.assertEqual(args.out, Path("fresh_dir"))

        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_req:
                PA.parse_args([])
            self.assertEqual(ctx_req.exception.code, 2)

        for flag in ("--force", "--overwrite", "--skip-sha256", "--no-verify"):
            with mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    PA.parse_args(["--out", "new_dir", flag])
                self.assertEqual(ctx.exception.code, 2)

    def test_non_overwrite_and_cli_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            _write_input_dir(in_dir)

            existing_dir = tmp_path / "existing_out"
            existing_dir.mkdir()
            sentinel = existing_dir / "architecture_controls.png"
            sentinel.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                PA.write_png(existing_dir, b"new-bytes")
            self.assertEqual(sentinel.read_bytes(), b"keep-me")

            err_dir = io.StringIO()
            with mock.patch("sys.stderr", err_dir):
                rc_dir = PA.main(["--input", str(in_dir), "--out", str(existing_dir)])
            self.assertEqual(rc_dir, 2)
            self.assertEqual(sentinel.read_bytes(), b"keep-me")
            self.assertNotIn(tmp, err_dir.getvalue())

            existing_file = tmp_path / "existing_file"
            existing_file.write_bytes(b"keep-file")
            with self.assertRaises(FileExistsError):
                PA.write_png(existing_file, b"new-bytes")
            self.assertEqual(existing_file.read_bytes(), b"keep-file")

            err_file = io.StringIO()
            with mock.patch("sys.stderr", err_file):
                rc_file = PA.main(["--input", str(in_dir), "--out", str(existing_file)])
            self.assertEqual(rc_file, 2)
            self.assertEqual(existing_file.read_bytes(), b"keep-file")
            self.assertNotIn(tmp, err_file.getvalue())

            broken_link = tmp_path / "broken_symlink"
            try:
                os.symlink(str(tmp_path / "nonexistent_target"), str(broken_link))
            except (OSError, NotImplementedError):
                broken_link = None
            if broken_link is not None:
                with self.assertRaises(FileExistsError):
                    PA.write_png(broken_link, b"new-bytes")
                err_link = io.StringIO()
                with mock.patch("sys.stderr", err_link):
                    rc_link = PA.main(["--input", str(in_dir), "--out", str(broken_link)])
                self.assertEqual(rc_link, 2)
                self.assertNotIn(tmp, err_link.getvalue())

            brand_new = tmp_path / "never_created"
            err_sha = io.StringIO()
            with mock.patch("sys.stderr", err_sha):
                rc_sha = PA.main(["--input", str(in_dir), "--out", str(brand_new)])
            self.assertEqual(rc_sha, 2)
            self.assertFalse(brand_new.exists())
            self.assertNotIn(tmp, err_sha.getvalue())

    def test_write_png_rollback_on_write_oserror(self):
        real_open = open

        class _FailingWriter:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self._inner.close()
                return False

            def write(self, data):
                self._inner.write(data[:4])
                self._inner.flush()
                raise OSError("simulated disk full")

        def _failing_open(path, mode="r", *args, **kwargs):
            handle = real_open(path, mode, *args, **kwargs)
            if mode == "xb":
                return _FailingWriter(handle)
            return handle

        with tempfile.TemporaryDirectory() as tmp:
            nested_out = Path(tmp) / "new_parent" / "new_out"
            with mock.patch("builtins.open", side_effect=_failing_open):
                with self.assertRaises(OSError):
                    PA.write_png(nested_out, b"\x89PNG\r\n\x1a\npartial-payload")
            self.assertFalse((nested_out / "architecture_controls.png").exists())
            self.assertFalse(nested_out.exists())
            self.assertFalse(nested_out.parent.exists())
            self.assertTrue(Path(tmp).exists())

            cli_out = Path(tmp) / "cli_parent" / "cli_out"
            err = io.StringIO()
            with mock.patch.object(PA, "load_verified_data", return_value={}), \
                    mock.patch.object(PA, "build_figure", return_value=object()), \
                    mock.patch.object(PA, "render_png_bytes", return_value=b"\x89PNG\r\n\x1a\npayload"), \
                    mock.patch("builtins.open", side_effect=_failing_open), \
                    mock.patch("sys.stderr", err):
                rc = PA.main(["--input", str(Path(tmp) / "unused_dir"), "--out", str(cli_out)])
            self.assertEqual(rc, 2)
            self.assertFalse((cli_out / "architecture_controls.png").exists())
            self.assertFalse(cli_out.exists())
            self.assertFalse(cli_out.parent.exists())
            self.assertNotIn(tmp, err.getvalue())

    def test_static_compatibility_and_hygiene(self):
        src = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_tokens = (
            "pyplot", "scipy", "ncols=", 'layout="constrained"', "layout='constrained'",
            "get_layout_engine", "cm.get_cmap", "get_cmap", ".collections",
            "C:\\Users", "/home/", "D:\\",
        )
        for token in forbidden_tokens:
            self.assertNotIn(token, src)
        self.assertIsNone(re.search(r"[\u4e00-\u9fff]", src))
        for node in ast.walk(tree):
            self.assertNotEqual(type(node).__name__, "Match")
            anns = []
            if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
                anns.append(node.annotation)
            if isinstance(node, ast.FunctionDef) and node.returns is not None:
                anns.append(node.returns)
            for ann in anns:
                for sub in ast.walk(ann):
                    self.assertFalse(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr))


def _boxes_overlap(b1, b2, tol=0.5):
    return (
        (b1.x0 < b2.x1 - tol)
        and (b2.x0 < b1.x1 - tol)
        and (b1.y0 < b2.y1 - tol)
        and (b2.y0 < b1.y1 - tol)
    )


class TestFigureRendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import matplotlib  # noqa: F401
            import numpy  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest("numpy/matplotlib unavailable: %s" % exc)

    def _build_synthetic_data(self):
        return {
            "summary": PA.parse_summary_csv(_make_synthetic_summary_csv(scrambled=True, include_extra=True)),
            "paired": PA.parse_paired_csv(_make_synthetic_paired_csv(scrambled=True, include_extra=True)),
        }

    def test_axes_lines_errorbars_and_edge_cases(self):
        data = self._build_synthetic_data()
        fig = PA.build_figure(data)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        self.assertEqual(len(fig.axes), 3)
        fig_w, fig_h = fig.get_size_inches()
        self.assertAlmostEqual(fig_w, PA.FIG_SIZE[0], places=6)
        self.assertAlmostEqual(fig_h, PA.FIG_SIZE[1], places=6)
        self.assertGreaterEqual(fig.get_dpi(), 300)
        self.assertEqual(fig.get_dpi(), PA.FIG_DPI)

        ax_a, ax_b, ax_c = fig.axes

        # Panels (a) and (b): equal widths, equal heights, aligned vertically
        box_a = ax_a.get_window_extent(renderer)
        box_b = ax_b.get_window_extent(renderer)
        self.assertAlmostEqual(box_a.width, box_b.width, delta=1.0)
        self.assertAlmostEqual(box_a.height, box_b.height, delta=1.0)
        self.assertAlmostEqual(box_a.y0, box_b.y0, delta=1.0)
        self.assertAlmostEqual(box_a.y1, box_b.y1, delta=1.0)

        # Panels (a) and (b): exact 7 numeric x-ticks, 4 distinct lines, ham dashed, exact data
        expected_leads = [3.0, 7.0, 12.0, 15.0, 18.0, 21.0, 23.0]
        for ax, metric, exp_ylabel in (
            (ax_a, "r", "Pearson r"),
            (ax_b, "rmse", "RMSE (\u00b0C)"),
        ):
            self.assertEqual([float(t) for t in ax.get_xticks()], expected_leads)
            self.assertEqual(ax.xaxis.label.get_text(), "Lead (months)")
            self.assertEqual(ax.yaxis.label.get_text(), exp_ylabel)
            self.assertIsNone(ax.get_legend())
            self.assertEqual(len(ax.texts), 0)
            self.assertEqual(len(ax.lines), 4)

            by_label = {ln.get_label(): ln for ln in ax.lines}
            self.assertEqual(len(by_label), 4)
            colors = set()
            markers = set()
            for method, label, _var, _stg, _col, _mk, exp_ls in PA.SUMMARY_METHOD_SPECS:
                ln = by_label[label]
                self.assertEqual([float(x) for x in ln.get_xdata()], expected_leads)
                expected_y = [data["summary"][method][scope][metric] for scope, _mo in PA.LEAD_SPECS]
                for got_y, exp_y in zip(ln.get_ydata(), expected_y):
                    self.assertAlmostEqual(float(got_y), exp_y, places=6)
                self.assertEqual(ln.get_linestyle(), exp_ls)
                colors.add(ln.get_color())
                markers.add(ln.get_marker())
            self.assertEqual(len(colors), 4)
            self.assertEqual(len(markers), 4)
            self.assertEqual(by_label["Ham archived CNN"].get_linestyle(), "--")

        # Panel (c): order, zero reference line, 4 error bars with exact endpoints, right-side labels
        self.assertIsNone(ax_c.get_legend())
        self.assertEqual([float(t) for t in ax_c.get_yticks()], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(
            [lbl.get_text() for lbl in ax_c.get_yticklabels()],
            [
                "FNO + Transformer, 30% dropout",
                "CNN, C30H30",
                "CNN + Transformer",
                "Six-channel FNO",
            ],
        )
        self.assertGreater(ax_c.get_ylim()[0], ax_c.get_ylim()[1])
        self.assertEqual(
            ax_c.xaxis.label.get_text(),
            "\u0394RMSE (\u00b0C, experiment minus FNO + Transformer, negative lowers error)",
        )

        # Vertical dashed zero reference line
        zero_lines = [ln for ln in ax_c.lines if ln.get_label() == "_zero_line"]
        self.assertEqual(len(zero_lines), 1)
        self.assertEqual([float(x) for x in zero_lines[0].get_xdata()], [0.0, 0.0])
        self.assertEqual(zero_lines[0].get_linestyle(), "--")

        # 4 ErrorbarContainers matching exact delta_rmse, rmse_low, rmse_high
        self.assertEqual(len(ax_c.containers), 4)
        c_colors = set()
        c_markers = set()
        min_lo = 0.0
        max_hi = 0.0
        for row_idx, (a_method, _label, _col, _mk) in enumerate(PA.PAIRED_SPECS):
            container = ax_c.containers[row_idx]
            data_line, caplines, barlinecols = container
            entry = data["paired"][a_method]
            exp_d = entry["delta_rmse"]
            exp_lo = entry["rmse_low"]
            exp_hi = entry["rmse_high"]
            min_lo = min(min_lo, exp_lo)
            max_hi = max(max_hi, exp_hi)

            self.assertEqual(len(data_line.get_xdata()), 1)
            self.assertAlmostEqual(float(data_line.get_xdata()[0]), exp_d, places=6)
            self.assertAlmostEqual(float(data_line.get_ydata()[0]), float(row_idx), places=6)
            c_colors.add(data_line.get_color())
            c_markers.add(data_line.get_marker())

            self.assertEqual(len(caplines), 2)
            cap_xs = sorted([float(caplines[0].get_xdata()[0]), float(caplines[1].get_xdata()[0])])
            self.assertAlmostEqual(cap_xs[0], exp_lo, places=6)
            self.assertAlmostEqual(cap_xs[1], exp_hi, places=6)

            self.assertEqual(len(barlinecols), 1)
            segs = barlinecols[0].get_segments()
            self.assertEqual(len(segs), 1)
            seg_xs = sorted([float(segs[0][0][0]), float(segs[0][1][0])])
            self.assertAlmostEqual(seg_xs[0], exp_lo, places=6)
            self.assertAlmostEqual(seg_xs[1], exp_hi, places=6)
            self.assertAlmostEqual(float(segs[0][0][1]), float(row_idx), places=6)
            self.assertAlmostEqual(float(segs[0][1][1]), float(row_idx), places=6)

        self.assertEqual(len(c_colors), 4)
        self.assertEqual(len(c_markers), 4)
        self.assertLess(ax_c.get_xlim()[0], min_lo)
        self.assertGreater(ax_c.get_xlim()[1], max_hi)
        self.assertLess(ax_c.get_xlim()[0], 0.0)
        self.assertGreater(ax_c.get_xlim()[1], 0.0)

        # Right-side column header + 4 signed 3-decimal value texts
        self.assertEqual(len(ax_c.texts), 5)
        self.assertEqual(ax_c.texts[0].get_text(), "\u0394RMSE")
        expected_right_labels = [
            "%+.3f" % data["paired"][a_method]["delta_rmse"]
            for a_method, _lbl, _col, _mk in PA.PAIRED_SPECS
        ]
        got_right_labels = [t.get_text() for t in ax_c.texts[1:]]
        self.assertEqual(got_right_labels, expected_right_labels)
        for txt_artist in ax_c.texts[1:]:
            self.assertRegex(txt_artist.get_text(), r"^[+-]\d+\.\d{3}$")

        # Edge case 1: all-negative deltas & intervals still span 0.0
        neg_data = copy.deepcopy(data)
        for idx, (a_method, _lbl, _col, _mk) in enumerate(PA.PAIRED_SPECS):
            d = -0.040 - 0.012 * idx
            neg_data["paired"][a_method] = {"delta_rmse": d, "rmse_low": d - 0.020, "rmse_high": d + 0.015}
        fig_neg = PA.build_figure(neg_data)
        fig_neg.canvas.draw()
        ax_c_neg = fig_neg.axes[2]
        self.assertLess(ax_c_neg.get_xlim()[0], -0.096)
        self.assertGreater(ax_c_neg.get_xlim()[1], 0.0)

        # Edge case 2: all-positive deltas & intervals still span 0.0
        pos_data = copy.deepcopy(data)
        for idx, (a_method, _lbl, _col, _mk) in enumerate(PA.PAIRED_SPECS):
            d = 0.030 + 0.010 * idx
            pos_data["paired"][a_method] = {"delta_rmse": d, "rmse_low": d - 0.012, "rmse_high": d + 0.018}
        fig_pos = PA.build_figure(pos_data)
        fig_pos.canvas.draw()
        ax_c_pos = fig_pos.axes[2]
        self.assertLess(ax_c_pos.get_xlim()[0], 0.0)
        self.assertGreater(ax_c_pos.get_xlim()[1], 0.078)

    def test_text_hygiene_legend_footnote_and_bounding_boxes(self):
        fig = PA.build_figure(self._build_synthetic_data())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox

        ax_a, ax_b, ax_c = fig.axes
        all_axes = (ax_a, ax_b, ax_c)

        # Shared figure-level legend
        self.assertEqual(len(fig.legends), 1)
        legend = fig.legends[0]
        self.assertEqual(
            [t.get_text() for t in legend.get_texts()],
            [
                "FNO + Transformer",
                "FNO + Transformer, 30% dropout",
                "CNN, C30H30",
                "Ham archived CNN",
            ],
        )

        # Suptitle and 2-line footnote
        self.assertEqual(len(fig.texts), 2)
        suptitle_artist, foot_artist = fig.texts[0], fig.texts[1]
        self.assertEqual(
            suptitle_artist.get_text(),
            "Architecture controls for long-lead Ni\u00f1o3.4 forecasts",
        )
        foot_txt = foot_artist.get_text()
        foot_lines = foot_txt.splitlines()
        self.assertEqual(len(foot_lines), 2)
        self.assertNotIn(";", foot_txt)
        foot_lower = foot_txt.lower()
        for token in (
            "godas 1984",
            "2017",
            "34 start years",
            "three seeds",
            "40 members",
            "15, 18, 21, 23",
            "12 seasons",
            "pointwise 95% intervals",
            "3-year blocks",
        ):
            self.assertIn(token, foot_lower)
        self.assertNotIn("simultaneous", foot_lower)

        # Panel titles
        expected_titles = [
            "(a) 12-season mean Pearson r",
            "(b) 12-season mean RMSE",
            "(c) Long-lead RMSE difference vs. FNO + Transformer",
        ]
        title_artists = []
        for ax, expected_title in zip(all_axes, expected_titles):
            found = [
                cand for cand in (getattr(ax, "_left_title", None), ax.title, getattr(ax, "_right_title", None))
                if cand is not None and cand.get_text().strip()
            ]
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].get_text(), expected_title)
            title_artists.append(found[0])

        # Strict text hygiene across EVERY text artist in the figure
        forbidden_ids = (
            "fno_tf_post", "drop_tf_post", "ham30_post", "cnn_tf_post", "early_fno_post",
            "fno_tf", "drop_tf", "ham30", "cnn_tf", "early_fno", "lead_controls",
        )
        all_text_artists = list(fig.texts) + list(legend.get_texts()) + list(title_artists)
        for ax in all_axes:
            all_text_artists.extend([ax.xaxis.label, ax.yaxis.label])
            all_text_artists.extend(ax.texts)
            all_text_artists.extend(lbl for lbl in ax.get_xticklabels() if lbl.get_visible())
            all_text_artists.extend(lbl for lbl in ax.get_yticklabels() if lbl.get_visible())
        for artist in all_text_artists:
            txt = artist.get_text()
            self.assertIsNone(re.search(r"[\u4e00-\u9fff]", txt), msg="Chinese text found: %r" % txt)
            self.assertNotIn(";", txt, msg="Semicolon found: %r" % txt)
            self.assertNotIn("simultaneous", txt.lower(), msg="Simultaneous claim found: %r" % txt)
            for fid in forbidden_ids:
                self.assertNotIn(fid, txt.lower(), msg="Internal ID %r found in %r" % (fid, txt))

        # Collect rendered bounding boxes
        ax_boxes = [ax.get_window_extent(renderer) for ax in all_axes]
        suptitle_box = suptitle_artist.get_window_extent(renderer)
        legend_box = legend.get_window_extent(renderer)
        title_boxes = [t.get_window_extent(renderer) for t in title_artists]
        foot_box = foot_artist.get_window_extent(renderer)
        xlabel_boxes = [ax.xaxis.label.get_window_extent(renderer) for ax in all_axes if ax.xaxis.label.get_text().strip()]
        ylabel_boxes = [ax.yaxis.label.get_window_extent(renderer) for ax in all_axes if ax.yaxis.label.get_text().strip()]
        right_col_boxes = [t.get_window_extent(renderer) for t in ax_c.texts]

        tick_boxes = []
        for ax, exp_nx in ((ax_a, 7), (ax_b, 7), (ax_c, None)):
            vis_x = [lbl.get_window_extent(renderer) for lbl in ax.get_xticklabels() if lbl.get_visible()]
            vis_x.sort(key=lambda b: b.x0)
            if exp_nx is not None:
                self.assertEqual(len(vis_x), exp_nx)
            else:
                self.assertGreaterEqual(len(vis_x), 2)
            for prev, curr in zip(vis_x, vis_x[1:]):
                self.assertLess(prev.x1, curr.x0)
            tick_boxes.extend(vis_x)

            vis_y = [lbl.get_window_extent(renderer) for lbl in ax.get_yticklabels() if lbl.get_visible()]
            vis_y.sort(key=lambda b: b.y0)
            self.assertGreaterEqual(len(vis_y), 2)
            for prev, curr in zip(vis_y, vis_y[1:]):
                self.assertLess(prev.y1, curr.y0)
            tick_boxes.extend(vis_y)

        # Nothing clipped outside figure bounds
        all_checked = (
            ax_boxes + [suptitle_box, legend_box, foot_box]
            + title_boxes + xlabel_boxes + ylabel_boxes + tick_boxes + right_col_boxes
        )
        for box in all_checked:
            self.assertGreaterEqual(box.x0, fig_box.x0 - 1.0)
            self.assertLessEqual(box.x1, fig_box.x1 + 1.0)
            self.assertGreaterEqual(box.y0, fig_box.y0 - 1.0)
            self.assertLessEqual(box.y1, fig_box.y1 + 1.0)

        # Panel titles fit within their own panel widths
        for tb, ab in zip(title_boxes, ax_boxes):
            self.assertLessEqual(tb.x1, ab.x1 + 1.0)

        # Right-side column stays strictly to the right of panel (c) frame and non-overlapping vertically
        for rbox in right_col_boxes:
            self.assertGreater(rbox.x0, ax_boxes[2].x1)
        sorted_right = sorted(right_col_boxes, key=lambda b: b.y0)
        for prev, curr in zip(sorted_right, sorted_right[1:]):
            self.assertLess(prev.y1, curr.y0)

        # Zero overlap among all layout groups
        self.assertFalse(_boxes_overlap(suptitle_box, legend_box))
        for other in ax_boxes + title_boxes + tick_boxes + xlabel_boxes + ylabel_boxes + right_col_boxes + [foot_box]:
            self.assertFalse(_boxes_overlap(suptitle_box, other))
            self.assertFalse(_boxes_overlap(legend_box, other))
        for idx, tb in enumerate(title_boxes):
            for other in ax_boxes + tick_boxes + xlabel_boxes + ylabel_boxes + right_col_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(tb, other))
            for other_tb in title_boxes[idx + 1:]:
                self.assertFalse(_boxes_overlap(tb, other_tb))
        all_axis_labels = xlabel_boxes + ylabel_boxes
        for idx, lbl_box in enumerate(all_axis_labels):
            for other in ax_boxes + tick_boxes + right_col_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(lbl_box, other))
            for other_lbl in all_axis_labels[idx + 1:]:
                self.assertFalse(_boxes_overlap(lbl_box, other_lbl))
        for rbox in right_col_boxes:
            for other in ax_boxes + tick_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(rbox, other))
        for idx, tk in enumerate(tick_boxes):
            for other_tk in tick_boxes[idx + 1:]:
                self.assertFalse(_boxes_overlap(tk, other_tk))
        for other in ax_boxes + tick_boxes:
            self.assertFalse(_boxes_overlap(foot_box, other))

    def test_png_output_and_cli_happy_path(self):
        expected_dims = (round(PA.FIG_SIZE[0] * PA.FIG_DPI), round(PA.FIG_SIZE[1] * PA.FIG_DPI))
        png = PA.render_png_bytes(PA.build_figure(self._build_synthetic_data()))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertNotIn(b"Software", png)
        self.assertEqual(struct.unpack(">II", png[16:24]), expected_dims)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "fresh_out"
            written = PA.write_png(out_dir, png)
            self.assertEqual(written, out_dir / "architecture_controls.png")
            self.assertEqual(list(out_dir.iterdir()), [written])
            self.assertEqual(written.read_bytes(), png)
            with self.assertRaises(FileExistsError):
                PA.write_png(out_dir, png)

            in_dir = tmp_path / "inputs"
            s_sha, p_sha = _write_input_dir(
                in_dir,
                _make_synthetic_summary_csv(scrambled=True, include_extra=True),
                _make_synthetic_paired_csv(scrambled=True, include_extra=True),
            )
            cli_out = tmp_path / "cli_fresh_out"

            with mock.patch.object(PA, "SUMMARY_SHA256", s_sha), \
                    mock.patch.object(PA, "PAIRED_SHA256", p_sha):
                err_ok = io.StringIO()
                with mock.patch("sys.stderr", err_ok):
                    rc_ok = PA.main(["--input", str(in_dir), "--out", str(cli_out)])
                self.assertEqual(rc_ok, 0)
                self.assertEqual(err_ok.getvalue(), "")

                target = cli_out / "architecture_controls.png"
                self.assertEqual(list(cli_out.iterdir()), [target])
                cli_png = target.read_bytes()
                self.assertTrue(cli_png.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertNotIn(b"Software", cli_png)
                self.assertEqual(struct.unpack(">II", cli_png[16:24]), expected_dims)

                err_repeat = io.StringIO()
                with mock.patch("sys.stderr", err_repeat):
                    rc_repeat = PA.main(["--input", str(in_dir), "--out", str(cli_out)])
                self.assertEqual(rc_repeat, 2)
                self.assertNotIn(tmp, err_repeat.getvalue())
                self.assertEqual(target.read_bytes(), cli_png)


if __name__ == "__main__":
    unittest.main()
