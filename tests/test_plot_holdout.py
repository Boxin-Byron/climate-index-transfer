"""Synthetic unit tests for scripts/plot_holdout.py."""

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
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_holdout.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_holdout", str(SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_holdout module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PH = _load_module()

CURVES_HEADER = ",".join(PH.CURVES_REQUIRED_COLUMNS)
DELTAS_HEADER = ",".join(PH.DELTAS_REQUIRED_COLUMNS)

EVAL_GROUP_META = {
    "train_mon": (18, 20),
    "time_val": (18, 27),
    "member_val": (3, 111),
}

# Purely synthetic sentinel curves (rmse, r):
# train_mon spans wide ~0.12-0.70, while time_val/member_val span narrow ~0.68-0.80.
SYNTHETIC_CURVES = {
    "train_mon": {
        "fno_tf": {
            4: (0.681234, 0.441234),
            8: (0.632345, 0.521234),
            12: (0.583456, 0.591234),
            16: (0.524567, 0.671234),
            20: (0.455678, 0.751234),
            24: (0.376789, 0.841234),
        },
        "drop_tf": {
            4: (0.698765, 0.411234),
            8: (0.651234, 0.491234),
            12: (0.612345, 0.551234),
            16: (0.573456, 0.611234),
            20: (0.534567, 0.671234),
            24: (0.495678, 0.731234),
        },
        "ham30": {
            4: (0.541234, 0.711234),
            8: (0.312345, 0.911234),
            12: (0.193456, 0.961234),
            16: (0.154567, 0.971234),
            20: (0.135678, 0.981234),
            24: (0.121234, 0.991234),
        },
    },
    "time_val": {
        "fno_tf": {
            4: (0.761234, 0.441234),
            8: (0.691234, 0.491234),
            12: (0.695678, 0.481234),
            16: (0.715432, 0.461234),
            20: (0.728901, 0.431234),
            24: (0.752345, 0.401234),
        },
        "drop_tf": {
            4: (0.768901, 0.431234),
            8: (0.701234, 0.481234),
            12: (0.684567, 0.491234),
            16: (0.698765, 0.471234),
            20: (0.709876, 0.461234),
            24: (0.731234, 0.441234),
        },
        "ham30": {
            4: (0.688765, 0.511234),
            8: (0.739876, 0.421234),
            12: (0.748901, 0.411234),
            16: (0.758765, 0.401234),
            20: (0.751234, 0.411234),
            24: (0.746543, 0.421234),
        },
    },
    "member_val": {
        "fno_tf": {
            4: (0.712345, 0.321234),
            8: (0.718765, 0.341234),
            12: (0.731234, 0.331234),
            16: (0.738901, 0.321234),
            20: (0.761234, 0.301234),
            24: (0.781234, 0.281234),
        },
        "drop_tf": {
            4: (0.719876, 0.311234),
            8: (0.708765, 0.341234),
            12: (0.719012, 0.331234),
            16: (0.723456, 0.321234),
            20: (0.731098, 0.311234),
            24: (0.744321, 0.301234),
        },
        "ham30": {
            4: (0.728765, 0.331234),
            8: (0.775432, 0.271234),
            12: (0.798765, 0.281234),
            16: (0.791234, 0.271234),
            20: (0.789012, 0.271234),
            24: (0.785432, 0.281234),
        },
    },
}

# Purely synthetic sentinel deltas (rmse_ep8, rmse_ep24) spanning negative and positive changes.
SYNTHETIC_DELTAS = {
    "fno_tf": {
        "L03": (0.315000, 0.329000),
        "L07": (0.518000, 0.547000),
        "L15": (0.672000, 0.718000),
        "L22": (0.714000, 0.776000),
    },
    "drop_tf": {
        "L03": (0.342000, 0.318000),
        "L07": (0.536000, 0.532000),
        "L15": (0.684000, 0.705000),
        "L22": (0.721000, 0.755000),
    },
    "ham30": {
        "L03": (0.312000, 0.323000),
        "L07": (0.531000, 0.534000),
        "L15": (0.715000, 0.717000),
        "L22": (0.764000, 0.775000),
    },
}


def _curve_row(variant, lead_group, eval_group, epoch, n_cells, n_members, n_years, rmse_val, r_val):
    return "%s,%s,%s,%s,%s,%s,%s,%.6f,%.6f" % (
        variant, lead_group, eval_group, epoch, n_cells, n_members, n_years, rmse_val, r_val,
    )


def _delta_row(variant, lead_group, eval_group, n_cells, n_members, n_years, ep8, ep24, delta=None):
    if delta is None:
        delta = ep24 - ep8
    return "%s,%s,%s,%s,%s,%s,%.6f,%.6f,%.6f" % (
        variant, lead_group, eval_group, n_cells, n_members, n_years, ep8, ep24, delta,
    )


def _make_synthetic_curves_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _curve_row("fno_tf", "ALL", "train_mon", 8, 16, 18, 20, 0.50, 0.68),
            _curve_row("fno_tf", "L03", "time_val", 8, 4, 18, 27, 0.32, 0.90),
            _curve_row("drop_tf", "L07", "member_val", 12, 4, 3, 111, 0.50, 0.73),
            _curve_row("ham30", "L15", "time_val", 24, 4, 18, 27, 0.72, 0.47),
            _curve_row("ham30", "L22", "member_val", 4, 4, 3, 111, 0.76, 0.22),
            _curve_row("fno_tf", "LONG", "member_late", 8, 8, 3, 27, 0.63, 0.36),
            _curve_row("other_model", "LONG", "time_val", 8, 8, 18, 27, 0.75, 0.40),
            _curve_row("fno_tf", "LONG", "time_val", 2, 8, 18, 27, 0.80, 0.38),
            _curve_row("drop_tf", "LONG", "train_mon", 28, 8, 18, 20, 0.45, 0.77),
        ])
    core = []
    for eval_group, variants_map in SYNTHETIC_CURVES.items():
        n_members, n_years = EVAL_GROUP_META[eval_group]
        for variant, epochs_map in variants_map.items():
            for ep, (rmse_val, r_val) in epochs_map.items():
                core.append(_curve_row(variant, "LONG", eval_group, ep, 8, n_members, n_years, rmse_val, r_val))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([CURVES_HEADER] + rows) + "\n"


def _make_synthetic_deltas_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _delta_row("fno_tf", "ALL", "time_val", 16, 18, 27, 0.56, 0.60),
            _delta_row("fno_tf", "LONG", "time_val", 8, 18, 27, 0.70, 0.76),
            _delta_row("drop_tf", "L03", "train_mon", 4, 18, 20, 0.31, 0.25),
            _delta_row("drop_tf", "L07", "member_val", 4, 3, 111, 0.49, 0.50),
            _delta_row("ham30", "L15", "member_late", 4, 3, 27, 0.67, 0.66),
            _delta_row("other_model", "L22", "time_val", 4, 18, 27, 0.70, 0.74),
        ])
    core = []
    for variant, leads_map in SYNTHETIC_DELTAS.items():
        for lead_group, (ep8, ep24) in leads_map.items():
            core.append(_delta_row(variant, lead_group, "time_val", 4, 18, 27, ep8, ep24))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([DELTAS_HEADER] + rows) + "\n"


def _write_csv(path, text, newline="\n"):
    raw = text.replace("\n", newline).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_input_dir(in_dir, curves_text=None, deltas_text=None, newline="\n"):
    in_dir.mkdir(parents=True, exist_ok=True)
    c_text = _make_synthetic_curves_csv() if curves_text is None else curves_text
    d_text = _make_synthetic_deltas_csv() if deltas_text is None else deltas_text
    c_sha = _write_csv(in_dir / "curves.csv", c_text, newline=newline)
    d_sha = _write_csv(in_dir / "deltas.csv", d_text, newline=newline)
    return c_sha, d_sha


class TestVerificationAndParsing(unittest.TestCase):
    def test_expected_sha256_constants_exact(self):
        self.assertEqual(
            PH.CURVES_SHA256,
            "d7be2eb3b4cdf58d7905b2a858871ca60a5993aa6a45b996584d9f142dcdca5a",
        )
        self.assertEqual(
            PH.DELTAS_SHA256,
            "2b99e0a1bc40ddb0c7ac3d515231501d40ea92996200e4dc2bace458aa125466",
        )

    def test_verify_and_read_inputs_directory_and_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing directory
            missing_dir = tmp_path / "missing_dir"
            with self.assertRaises(FileNotFoundError) as ctx_miss_dir:
                PH.verify_and_read_inputs(missing_dir)
            self.assertNotIn(tmp, str(ctx_miss_dir.exception))

            # Regular file passed as directory
            file_as_dir = tmp_path / "not_a_dir.csv"
            file_as_dir.write_text("dummy\n", encoding="utf-8")
            with self.assertRaises(OSError) as ctx_file_dir:
                PH.verify_and_read_inputs(file_as_dir)
            self.assertNotIn(tmp, str(ctx_file_dir.exception))

            # Missing curves.csv
            only_deltas = tmp_path / "only_deltas"
            only_deltas.mkdir()
            d_sha_only = _write_csv(only_deltas / "deltas.csv", _make_synthetic_deltas_csv())
            with mock.patch.object(PH, "DELTAS_SHA256", d_sha_only):
                with self.assertRaises(FileNotFoundError) as ctx_no_c:
                    PH.verify_and_read_inputs(only_deltas)
                self.assertNotIn(tmp, str(ctx_no_c.exception))

            # Missing deltas.csv
            only_curves = tmp_path / "only_curves"
            only_curves.mkdir()
            c_sha_only = _write_csv(only_curves / "curves.csv", _make_synthetic_curves_csv())
            with mock.patch.object(PH, "CURVES_SHA256", c_sha_only):
                with self.assertRaises(FileNotFoundError) as ctx_no_d:
                    PH.verify_and_read_inputs(only_curves)
                self.assertNotIn(tmp, str(ctx_no_d.exception))

            # Subdirectory named curves.csv or deltas.csv
            subdir_c = tmp_path / "subdir_curves"
            (subdir_c / "curves.csv").mkdir(parents=True)
            _write_csv(subdir_c / "deltas.csv", _make_synthetic_deltas_csv())
            with self.assertRaises(IsADirectoryError) as ctx_sub_c:
                PH.verify_and_read_inputs(subdir_c)
            self.assertNotIn(tmp, str(ctx_sub_c.exception))

            subdir_d = tmp_path / "subdir_deltas"
            subdir_d.mkdir()
            c_sha_sd = _write_csv(subdir_d / "curves.csv", _make_synthetic_curves_csv())
            (subdir_d / "deltas.csv").mkdir()
            with mock.patch.object(PH, "CURVES_SHA256", c_sha_sd):
                with self.assertRaises(IsADirectoryError) as ctx_sub_d:
                    PH.verify_and_read_inputs(subdir_d)
                self.assertNotIn(tmp, str(ctx_sub_d.exception))

            # Valid input directory: uppercase and lowercase SHA matching
            in_dir = tmp_path / "valid_in"
            c_text = _make_synthetic_curves_csv()
            d_text = _make_synthetic_deltas_csv()
            c_sha, d_sha = _write_input_dir(in_dir, c_text, d_text, newline="\n")

            with mock.patch.object(PH, "CURVES_SHA256", c_sha.upper()), \
                    mock.patch.object(PH, "DELTAS_SHA256", d_sha.upper()):
                got_c, got_d = PH.verify_and_read_inputs(in_dir)
                self.assertEqual(got_c, c_text)
                self.assertEqual(got_d, d_text)

            with mock.patch.object(PH, "CURVES_SHA256", c_sha), \
                    mock.patch.object(PH, "DELTAS_SHA256", d_sha):
                got_c, got_d = PH.verify_and_read_inputs(in_dir)
                self.assertEqual(got_c, c_text)
                self.assertEqual(got_d, d_text)

                # Single-byte tamper and CRLF tamper on each file
                for fname in ("curves.csv", "deltas.csv"):
                    fpath = in_dir / fname
                    orig = fpath.read_bytes()
                    try:
                        fpath.write_bytes(orig + b" ")
                        with self.assertRaises(ValueError) as ctx_tamper:
                            PH.verify_and_read_inputs(in_dir)
                        self.assertNotIn(tmp, str(ctx_tamper.exception))

                        fpath.write_bytes(orig.replace(b"\n", b"\r\n"))
                        with self.assertRaises(ValueError) as ctx_crlf:
                            PH.verify_and_read_inputs(in_dir)
                        self.assertNotIn(tmp, str(ctx_crlf.exception))
                    finally:
                        fpath.write_bytes(orig)

            # Invalid UTF-8 on curves.csv and deltas.csv
            bad_utf8 = b"\xff\xfe\x80\x81"
            bad_sha = hashlib.sha256(bad_utf8).hexdigest()

            bad_c_dir = tmp_path / "bad_utf8_c"
            bad_c_dir.mkdir()
            (bad_c_dir / "curves.csv").write_bytes(bad_utf8)
            d_sha_bc = _write_csv(bad_c_dir / "deltas.csv", d_text)
            with mock.patch.object(PH, "CURVES_SHA256", bad_sha), \
                    mock.patch.object(PH, "DELTAS_SHA256", d_sha_bc):
                with self.assertRaises(ValueError) as ctx_uc:
                    PH.verify_and_read_inputs(bad_c_dir)
                self.assertIn("Invalid UTF-8", str(ctx_uc.exception))
                self.assertNotIn(tmp, str(ctx_uc.exception))

            bad_d_dir = tmp_path / "bad_utf8_d"
            bad_d_dir.mkdir()
            c_sha_bd = _write_csv(bad_d_dir / "curves.csv", c_text)
            (bad_d_dir / "deltas.csv").write_bytes(bad_utf8)
            with mock.patch.object(PH, "CURVES_SHA256", c_sha_bd), \
                    mock.patch.object(PH, "DELTAS_SHA256", bad_sha):
                with self.assertRaises(ValueError) as ctx_ud:
                    PH.verify_and_read_inputs(bad_d_dir)
                self.assertIn("Invalid UTF-8", str(ctx_ud.exception))
                self.assertNotIn(tmp, str(ctx_ud.exception))

    def test_curves_scrambled_and_unrelated_rows_parsed_cleanly(self):
        parsed = PH.parse_curves_csv(_make_synthetic_curves_csv(scrambled=True, include_extra=True))
        self.assertEqual(set(parsed.keys()), {"train_mon", "time_val", "member_val"})
        for eval_group, variants_map in SYNTHETIC_CURVES.items():
            self.assertEqual(set(parsed[eval_group].keys()), {"fno_tf", "drop_tf", "ham30"})
            for variant, epochs_map in variants_map.items():
                self.assertEqual(set(parsed[eval_group][variant].keys()), set(PH.EPOCHS))
                for ep, (exp_rmse, exp_r) in epochs_map.items():
                    self.assertAlmostEqual(parsed[eval_group][variant][ep]["rmse"], exp_rmse, places=6)
                    self.assertAlmostEqual(parsed[eval_group][variant][ep]["r"], exp_r, places=6)

    def test_curves_validation_failures(self):
        base = _make_synthetic_curves_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate key
        with self.assertRaises(ValueError):
            PH.parse_curves_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing required row (incomplete 3x3x6)
        with self.assertRaises(ValueError):
            PH.parse_curves_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong n_cells (!= 8)
        for bad_cells in ("4", "16", "0"):
            parts = lines[1].split(",")
            parts[4] = bad_cells
            with self.assertRaises(ValueError):
                PH.parse_curves_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Wrong n_members / n_years for each eval_group
        for eg, bad_m, bad_y in (
            ("train_mon", "3", "27"),
            ("time_val", "3", "20"),
            ("member_val", "18", "27"),
        ):
            idx = next(i for i, ln in enumerate(lines) if (",%s," % eg) in ln)
            p_m = lines[idx].split(",")
            p_m[5] = bad_m
            with self.assertRaises(ValueError):
                PH.parse_curves_csv("\n".join(lines[:idx] + [",".join(p_m)] + lines[idx + 1:]) + "\n")
            p_y = lines[idx].split(",")
            p_y[6] = bad_y
            with self.assertRaises(ValueError):
                PH.parse_curves_csv("\n".join(lines[:idx] + [",".join(p_y)] + lines[idx + 1:]) + "\n")

        # Invalid strict unsigned integers on epoch, n_cells, n_members, n_years
        for col_idx, bad_int in (
            (3, "4.0"), (3, "04"), (3, "+4"), (3, "-4"), (3, "abc"),
            (4, "8.0"), (4, "08"), (4, "+8"), (4, "-8"),
            (5, "18.0"), (5, "018"), (5, "+18"), (5, "-18"),
            (6, "20.0"), (6, "020"), (6, "+20"), (6, "-20"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PH.parse_curves_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Negative or non-finite rmse
        for bad_rmse in ("-0.01", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[7] = bad_rmse
            with self.assertRaises(ValueError):
                PH.parse_curves_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Out-of-range or non-finite r
        for bad_r in ("1.05", "-1.05", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[8] = bad_r
            with self.assertRaises(ValueError):
                PH.parse_curves_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Malformed headers and row widths
        with self.assertRaises(ValueError):
            PH.parse_curves_csv("")
        with self.assertRaises(ValueError):
            PH.parse_curves_csv(lines[0] + ",variant\n" + lines[1] + ",fno_tf\n")
        with self.assertRaises(ValueError):
            PH.parse_curves_csv(lines[0] + ",\n" + lines[1] + ",\n")
        missing_col = ",".join(PH.CURVES_REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PH.parse_curves_csv(missing_col + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PH.parse_curves_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PH.parse_curves_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")

    def test_deltas_scrambled_and_unrelated_rows_parsed_cleanly(self):
        parsed = PH.parse_deltas_csv(_make_synthetic_deltas_csv(scrambled=True, include_extra=True))
        self.assertEqual(set(parsed.keys()), {"fno_tf", "drop_tf", "ham30"})
        for variant, leads_map in SYNTHETIC_DELTAS.items():
            self.assertEqual(set(parsed[variant].keys()), {"L03", "L07", "L15", "L22"})
            for lg, (exp_ep8, exp_ep24) in leads_map.items():
                self.assertAlmostEqual(parsed[variant][lg]["rmse_ep8"], exp_ep8, places=6)
                self.assertAlmostEqual(parsed[variant][lg]["rmse_ep24"], exp_ep24, places=6)
                self.assertAlmostEqual(parsed[variant][lg]["delta_rmse"], exp_ep24 - exp_ep8, places=6)

    def test_deltas_validation_failures(self):
        base = _make_synthetic_deltas_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate key
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing required row (incomplete 3x4)
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong n_cells / n_members / n_years
        for col_idx, bad_val in ((3, "8"), (4, "3"), (5, "20"), (5, "111")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PH.parse_deltas_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Invalid strict uints
        for col_idx, bad_int in (
            (3, "4.0"), (3, "04"), (3, "+4"), (3, "-4"), (3, "abc"),
            (4, "018"), (4, "+18"), (5, "027"), (5, "-27"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PH.parse_deltas_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Negative rmse_ep8 / rmse_ep24 and non-finite floats
        for col_idx, bad_vals in (
            (6, ("-0.01", "nan", "inf", "-inf", "abc")),
            (7, ("-0.01", "nan", "inf", "-inf", "abc")),
            (8, ("nan", "inf", "-inf", "abc")),
        ):
            for bad_v in bad_vals:
                parts = lines[1].split(",")
                parts[col_idx] = bad_v
                with self.assertRaises(ValueError):
                    PH.parse_deltas_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # delta_rmse != rmse_ep24 - rmse_ep8 mismatch
        parts = lines[1].split(",")
        parts[8] = "%.6f" % (float(parts[8]) + 1e-5)
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Malformed headers and row widths
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv("")
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv(lines[0] + ",variant\n" + lines[1] + ",fno_tf\n")
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv(lines[0] + ",\n" + lines[1] + ",\n")
        missing_col = ",".join(PH.DELTAS_REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv(missing_col + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PH.parse_deltas_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")


class TestSafetyAndStaticHygiene(unittest.TestCase):
    def test_cli_defaults_and_no_bypass_flags(self):
        args = PH.parse_args(["--out", "fresh_dir"])
        self.assertEqual(args.input, Path("results/nino34/member_holdout"))
        self.assertEqual(args.out, Path("fresh_dir"))

        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_req:
                PH.parse_args([])
            self.assertEqual(ctx_req.exception.code, 2)

        for flag in ("--force", "--overwrite", "--skip-sha256", "--no-verify"):
            with mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    PH.parse_args(["--out", "new_dir", flag])
                self.assertEqual(ctx.exception.code, 2)

    def test_non_overwrite_and_cli_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            _write_input_dir(in_dir)

            existing_dir = tmp_path / "existing_out"
            existing_dir.mkdir()
            sentinel = existing_dir / "pretraining_holdout.png"
            sentinel.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                PH.write_png(existing_dir, b"new-bytes")
            self.assertEqual(sentinel.read_bytes(), b"keep-me")

            err_dir = io.StringIO()
            with mock.patch("sys.stderr", err_dir):
                rc_dir = PH.main(["--input", str(in_dir), "--out", str(existing_dir)])
            self.assertEqual(rc_dir, 2)
            self.assertEqual(sentinel.read_bytes(), b"keep-me")
            self.assertNotIn(tmp, err_dir.getvalue())

            existing_file = tmp_path / "existing_file"
            existing_file.write_bytes(b"keep-file")
            with self.assertRaises(FileExistsError):
                PH.write_png(existing_file, b"new-bytes")
            self.assertEqual(existing_file.read_bytes(), b"keep-file")

            err_file = io.StringIO()
            with mock.patch("sys.stderr", err_file):
                rc_file = PH.main(["--input", str(in_dir), "--out", str(existing_file)])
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
                    PH.write_png(broken_link, b"new-bytes")
                err_link = io.StringIO()
                with mock.patch("sys.stderr", err_link):
                    rc_link = PH.main(["--input", str(in_dir), "--out", str(broken_link)])
                self.assertEqual(rc_link, 2)
                self.assertNotIn(tmp, err_link.getvalue())

            brand_new = tmp_path / "never_created"
            err_sha = io.StringIO()
            with mock.patch("sys.stderr", err_sha):
                rc_sha = PH.main(["--input", str(in_dir), "--out", str(brand_new)])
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
                    PH.write_png(nested_out, b"\x89PNG\r\n\x1a\npartial-payload")
            self.assertFalse((nested_out / "pretraining_holdout.png").exists())
            self.assertFalse(nested_out.exists())
            self.assertFalse(nested_out.parent.exists())
            self.assertTrue(Path(tmp).exists())

            cli_out = Path(tmp) / "cli_parent" / "cli_out"
            err = io.StringIO()
            with mock.patch.object(PH, "load_verified_data", return_value={}), \
                    mock.patch.object(PH, "build_figure", return_value=object()), \
                    mock.patch.object(PH, "render_png_bytes", return_value=b"\x89PNG\r\n\x1a\npayload"), \
                    mock.patch("builtins.open", side_effect=_failing_open), \
                    mock.patch("sys.stderr", err):
                rc = PH.main(["--input", str(Path(tmp) / "unused_dir"), "--out", str(cli_out)])
            self.assertEqual(rc, 2)
            self.assertFalse((cli_out / "pretraining_holdout.png").exists())
            self.assertFalse(cli_out.exists())
            self.assertFalse(cli_out.parent.exists())
            self.assertNotIn(tmp, err.getvalue())

    def test_static_compatibility_and_hygiene(self):
        src = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_tokens = (
            "pyplot", "scipy", "ncols=", 'layout="constrained"', "layout='constrained'",
            "get_layout_engine", "cm.get_cmap", "get_cmap",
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
            "curves": PH.parse_curves_csv(_make_synthetic_curves_csv(scrambled=True, include_extra=True)),
            "deltas": PH.parse_deltas_csv(_make_synthetic_deltas_csv(scrambled=True, include_extra=True)),
        }

    def test_axes_scales_trajectories_snapshots_and_deltas(self):
        data = self._build_synthetic_data()
        fig = PH.build_figure(data)
        fig.canvas.draw()

        self.assertEqual(len(fig.axes), 4)
        fig_w, fig_h = fig.get_size_inches()
        self.assertGreaterEqual(fig_w, 7.5)
        self.assertLessEqual(fig_w, 8.5)
        self.assertAlmostEqual(fig_w, PH.FIG_SIZE[0], places=6)
        self.assertAlmostEqual(fig_h, PH.FIG_SIZE[1], places=6)
        self.assertGreaterEqual(fig.get_dpi(), 300)
        self.assertEqual(fig.get_dpi(), PH.FIG_DPI)

        ax_a, ax_b, ax_c, ax_d = fig.axes

        # Separate y-scale for (a), exact shared y-limits and y-ticks for (b) and (c)
        self.assertNotEqual(ax_a.get_ylim(), ax_b.get_ylim())
        self.assertGreater(ax_a.get_ylim()[1] - ax_a.get_ylim()[0], ax_b.get_ylim()[1] - ax_b.get_ylim()[0])
        self.assertGreaterEqual(len(ax_a.get_yticks()), 4)
        self.assertEqual(ax_b.get_ylim(), ax_c.get_ylim())
        self.assertEqual(
            [round(float(t), 8) for t in ax_b.get_yticks()],
            [round(float(t), 8) for t in ax_c.get_yticks()],
        )
        for ax in (ax_b, ax_c, ax_d):
            self.assertGreaterEqual(len(ax.get_yticks()), 4)

        # Visible y-labels and y-tick labels on ALL 4 panels; no shaded bands or in-panel text
        for ax, exp_ylabel in (
            (ax_a, "RMSE (\u00b0C)"),
            (ax_b, "RMSE (\u00b0C)"),
            (ax_c, "RMSE (\u00b0C)"),
            (ax_d, "\u0394RMSE (\u00b0C)"),
        ):
            self.assertEqual(ax.yaxis.label.get_text(), exp_ylabel)
            self.assertTrue(any(lbl.get_visible() for lbl in ax.get_yticklabels()))
            self.assertEqual(len(ax.collections), 0)
            self.assertEqual(len(ax.patches), 0)
            self.assertEqual(len(ax.texts), 0)

        # Panels (a), (b), (c): numeric epochs, all 6 points for all 3 models, snapshot guides & markers
        for ax, eval_group in ((ax_a, "train_mon"), (ax_b, "time_val"), (ax_c, "member_val")):
            self.assertEqual([float(t) for t in ax.get_xticks()], [4.0, 8.0, 12.0, 16.0, 20.0, 24.0])
            self.assertEqual(ax.xaxis.label.get_text(), "CMIP5 epoch")
            self.assertEqual(len(ax.lines), 8)
            by_label = {ln.get_label(): ln for ln in ax.lines}
            self.assertEqual(len(by_label), 8)

            # Vertical dotted guides at epochs 8 and 24
            for ep in (8, 24):
                guide = by_label["_snapshot_guide_%d" % ep]
                self.assertEqual([float(x) for x in guide.get_xdata()], [float(ep), float(ep)])
                self.assertEqual(guide.get_linestyle(), ":")

            colors = set()
            markers = set()
            for variant, label, _color, _marker in PH.MODEL_SPECS:
                traj = by_label[label]
                self.assertEqual([float(x) for x in traj.get_xdata()], [4.0, 8.0, 12.0, 16.0, 20.0, 24.0])
                expected_y = [data["curves"][eval_group][variant][ep]["rmse"] for ep in PH.EPOCHS]
                for got_y, exp_y in zip(traj.get_ydata(), expected_y):
                    self.assertAlmostEqual(float(got_y), exp_y, places=6)
                colors.add(traj.get_color())
                markers.add(traj.get_marker())

                snap = by_label["_snapshot_%s" % variant]
                self.assertIn(snap.get_linestyle(), ("None", "none", ""))
                self.assertEqual([float(x) for x in snap.get_xdata()], [8.0, 24.0])
                exp_snap_y = [data["curves"][eval_group][variant][ep]["rmse"] for ep in (8, 24)]
                for got_y, exp_y in zip(snap.get_ydata(), exp_snap_y):
                    self.assertAlmostEqual(float(got_y), exp_y, places=6)
                self.assertGreater(snap.get_markersize(), traj.get_markersize())
                self.assertGreater(snap.get_zorder(), traj.get_zorder())
            self.assertEqual(len(colors), 3)
            self.assertEqual(len(markers), 3)

        # Panel (d): numeric lead months, dashed zero line, y-limits span 0.0, exact delta_rmse values
        self.assertEqual([float(t) for t in ax_d.get_xticks()], [3.0, 7.0, 15.0, 22.0])
        self.assertEqual(ax_d.xaxis.label.get_text(), "Lead time (months)")
        self.assertLess(ax_d.get_ylim()[0], 0.0)
        self.assertGreater(ax_d.get_ylim()[1], 0.0)
        self.assertEqual(len(ax_d.lines), 4)
        by_label_d = {ln.get_label(): ln for ln in ax_d.lines}
        zero_ln = by_label_d["_zero_line"]
        self.assertEqual(zero_ln.get_linestyle(), "--")
        self.assertEqual([float(y) for y in zero_ln.get_ydata()], [0.0, 0.0])

        for variant, label, _color, _marker in PH.MODEL_SPECS:
            ln = by_label_d[label]
            self.assertEqual([float(x) for x in ln.get_xdata()], [3.0, 7.0, 15.0, 22.0])
            expected_d = [data["deltas"][variant][lg]["delta_rmse"] for lg, _mo in PH.LEAD_SPECS]
            for got_y, exp_y in zip(ln.get_ydata(), expected_d):
                self.assertAlmostEqual(float(got_y), exp_y, places=6)

        # Edge case: all-positive delta_rmse still spans 0.0 on panel (d)
        pos_data = copy.deepcopy(data)
        for variant in pos_data["deltas"]:
            for lg in pos_data["deltas"][variant]:
                pos_data["deltas"][variant][lg]["delta_rmse"] = 0.035
        fig_pos = PH.build_figure(pos_data)
        fig_pos.canvas.draw()
        ax_d_pos = fig_pos.axes[3]
        self.assertLess(ax_d_pos.get_ylim()[0], 0.0)
        self.assertGreater(ax_d_pos.get_ylim()[1], 0.035)

    def test_legend_titles_footnote_hygiene_and_bounding_boxes(self):
        fig = PH.build_figure(self._build_synthetic_data())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox

        ax_a, ax_b, ax_c, ax_d = fig.axes
        all_axes = (ax_a, ax_b, ax_c, ax_d)

        # Shared figure-level legend
        self.assertEqual(len(fig.legends), 1)
        legend = fig.legends[0]
        legend_labels = [t.get_text() for t in legend.get_texts()]
        self.assertEqual(
            legend_labels,
            [
                "FNO + Transformer",
                "FNO + Transformer, 30% dropout",
                "CNN (C30H30)",
                "Snapshots (epochs 8 & 24)",
            ],
        )

        # Suptitle and 3-line footnote
        self.assertEqual(len(fig.texts), 2)
        suptitle_artist, foot_artist = fig.texts[0], fig.texts[1]
        self.assertEqual(suptitle_artist.get_text(), "CMIP5 pretraining | Generalization across time and members")
        foot_txt = foot_artist.get_text()
        foot_lines = foot_txt.splitlines()
        self.assertEqual(len(foot_lines), 3)
        for ln in foot_lines:
            self.assertLessEqual(len(ln), 105)
        self.assertNotIn(";", foot_txt)
        foot_lower = foot_txt.lower()
        for token in (
            "15 and 22 months",
            "mam, jja, son and djf",
            "ensembling three seeds",
            "panels b and c share an expanded rmse scale",
            "dotted lines mark epochs 8 and 24",
            "(d) positive values indicate a higher error at epoch 24 on the 27 held-out years",
        ):
            self.assertIn(token, foot_lower)
        self.assertNotIn("time_val", foot_lower)

        # Exact panel titles
        expected_titles = [
            "(a) Training subset\n18 training members, first 20 years",
            "(b) Held-out years\n18 training members, final 27 years",
            "(c) Held-out members\n3 unseen members, first 111 years",
            "(d) Change in held-out RMSE\nEpoch 24 minus epoch 8",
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

        # English-only check across EVERY text artist in the figure
        all_text_artists = list(fig.texts) + list(legend.get_texts()) + list(title_artists)
        for ax in all_axes:
            all_text_artists.extend([ax.xaxis.label, ax.yaxis.label])
            all_text_artists.extend(ax.texts)
            all_text_artists.extend(lbl for lbl in ax.get_xticklabels() if lbl.get_visible())
            all_text_artists.extend(lbl for lbl in ax.get_yticklabels() if lbl.get_visible())
        for artist in all_text_artists:
            txt = artist.get_text()
            self.assertIsNone(re.search(r"[\u4e00-\u9fff]", txt), msg="Chinese text found: %r" % txt)

        # 2x2 axes grid alignment
        ax_boxes = [ax.get_window_extent(renderer) for ax in all_axes]
        for box in ax_boxes[1:]:
            self.assertAlmostEqual(box.width, ax_boxes[0].width, delta=1.0)
            self.assertAlmostEqual(box.height, ax_boxes[0].height, delta=1.0)
        self.assertAlmostEqual(ax_boxes[0].x0, ax_boxes[2].x0, delta=1.0)
        self.assertAlmostEqual(ax_boxes[0].x1, ax_boxes[2].x1, delta=1.0)
        self.assertAlmostEqual(ax_boxes[1].x0, ax_boxes[3].x0, delta=1.0)
        self.assertAlmostEqual(ax_boxes[1].x1, ax_boxes[3].x1, delta=1.0)
        self.assertAlmostEqual(ax_boxes[0].y0, ax_boxes[1].y0, delta=1.0)
        self.assertAlmostEqual(ax_boxes[0].y1, ax_boxes[1].y1, delta=1.0)
        self.assertAlmostEqual(ax_boxes[2].y0, ax_boxes[3].y0, delta=1.0)
        self.assertAlmostEqual(ax_boxes[2].y1, ax_boxes[3].y1, delta=1.0)

        # Collect rendered bounding boxes
        suptitle_box = suptitle_artist.get_window_extent(renderer)
        legend_box = legend.get_window_extent(renderer)
        title_boxes = [t.get_window_extent(renderer) for t in title_artists]
        foot_box = foot_artist.get_window_extent(renderer)
        xlabel_boxes = [ax.xaxis.label.get_window_extent(renderer) for ax in all_axes]
        ylabel_boxes = [ax.yaxis.label.get_window_extent(renderer) for ax in all_axes]

        tick_boxes = []
        for ax, exp_nx in ((ax_a, 6), (ax_b, 6), (ax_c, 6), (ax_d, 4)):
            vis_x = [lbl.get_window_extent(renderer) for lbl in ax.get_xticklabels() if lbl.get_visible()]
            vis_x.sort(key=lambda b: b.x0)
            self.assertEqual(len(vis_x), exp_nx)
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
            + title_boxes + xlabel_boxes + ylabel_boxes + tick_boxes
        )
        for box in all_checked:
            self.assertGreaterEqual(box.x0, fig_box.x0 - 1.0)
            self.assertLessEqual(box.x1, fig_box.x1 + 1.0)
            self.assertGreaterEqual(box.y0, fig_box.y0 - 1.0)
            self.assertLessEqual(box.y1, fig_box.y1 + 1.0)

        # Every panel title fits within its own panel width
        for tb, ab in zip(title_boxes, ax_boxes):
            self.assertLessEqual(tb.x1, ab.x1 + 1.0)

        # Zero overlap among suptitle, legend, panel titles, axes, tick labels, axis labels, and footnote
        self.assertFalse(_boxes_overlap(suptitle_box, legend_box))
        for other in ax_boxes + title_boxes + tick_boxes + xlabel_boxes + ylabel_boxes + [foot_box]:
            self.assertFalse(_boxes_overlap(suptitle_box, other))
            self.assertFalse(_boxes_overlap(legend_box, other))
        for idx, tb in enumerate(title_boxes):
            for other in ax_boxes + tick_boxes + xlabel_boxes + ylabel_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(tb, other))
            for other_tb in title_boxes[idx + 1:]:
                self.assertFalse(_boxes_overlap(tb, other_tb))
        all_axis_labels = xlabel_boxes + ylabel_boxes
        for idx, lbl_box in enumerate(all_axis_labels):
            for other in ax_boxes + tick_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(lbl_box, other))
            for other_lbl in all_axis_labels[idx + 1:]:
                self.assertFalse(_boxes_overlap(lbl_box, other_lbl))
        for idx, tk in enumerate(tick_boxes):
            for other_tk in tick_boxes[idx + 1:]:
                self.assertFalse(_boxes_overlap(tk, other_tk))
        self.assertLessEqual(foot_box.x1, ax_boxes[1].x1 + 1.0)
        for other in ax_boxes + tick_boxes:
            self.assertFalse(_boxes_overlap(foot_box, other))

    def test_png_output_and_repeat_write_refusal(self):
        png = PH.render_png_bytes(PH.build_figure(self._build_synthetic_data()))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertNotIn(b"Software", png)
        expected_dims = (round(PH.FIG_SIZE[0] * PH.FIG_DPI), round(PH.FIG_SIZE[1] * PH.FIG_DPI))
        self.assertEqual(struct.unpack(">II", png[16:24]), expected_dims)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fresh_out"
            written = PH.write_png(out_dir, png)
            self.assertEqual(written, out_dir / "pretraining_holdout.png")
            self.assertEqual(list(out_dir.iterdir()), [written])
            self.assertEqual(written.read_bytes(), png)
            with self.assertRaises(FileExistsError):
                PH.write_png(out_dir, png)

    def test_cli_happy_path_and_repeat_rejection(self):
        expected_dims = (round(PH.FIG_SIZE[0] * PH.FIG_DPI), round(PH.FIG_SIZE[1] * PH.FIG_DPI))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            c_sha, d_sha = _write_input_dir(
                in_dir,
                _make_synthetic_curves_csv(scrambled=True, include_extra=True),
                _make_synthetic_deltas_csv(scrambled=True, include_extra=True),
            )
            cli_out = tmp_path / "cli_fresh_out"

            with mock.patch.object(PH, "CURVES_SHA256", c_sha), \
                    mock.patch.object(PH, "DELTAS_SHA256", d_sha):
                err_ok = io.StringIO()
                with mock.patch("sys.stderr", err_ok):
                    rc_ok = PH.main(["--input", str(in_dir), "--out", str(cli_out)])
                self.assertEqual(rc_ok, 0)
                self.assertEqual(err_ok.getvalue(), "")

                target = cli_out / "pretraining_holdout.png"
                self.assertEqual(list(cli_out.iterdir()), [target])
                cli_png = target.read_bytes()
                self.assertTrue(cli_png.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertNotIn(b"Software", cli_png)
                self.assertEqual(struct.unpack(">II", cli_png[16:24]), expected_dims)

                err_repeat = io.StringIO()
                with mock.patch("sys.stderr", err_repeat):
                    rc_repeat = PH.main(["--input", str(in_dir), "--out", str(cli_out)])
                self.assertEqual(rc_repeat, 2)
                self.assertNotIn(tmp, err_repeat.getvalue())
                self.assertEqual(target.read_bytes(), cli_png)


if __name__ == "__main__":
    unittest.main()
