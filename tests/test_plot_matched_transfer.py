"""Synthetic unit tests for scripts/plot_matched_transfer.py."""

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
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_matched_transfer.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_matched_transfer", str(SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_matched_transfer module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PM = _load_module()

BANDS_HEADER = ",".join(PM.BANDS_REQUIRED_COLUMNS)
LEADS_HEADER = ",".join(PM.LEADS_REQUIRED_COLUMNS)
PAIRED_HEADER = ",".join(PM.PAIRED_REQUIRED_COLUMNS)

METHODS = ("ham", "old", "anc_full_final", "xro_early")
XRO_FINAL_SENTINEL_R = -0.951234
XRO_FINAL_SENTINEL_RMSE = 4.987654

# Purely synthetic lead-time metrics (r, rmse) for leads 2..23 across the 4 methods.
_METHOD_LEAD_OFFSETS = {
    "ham": (0.000, 0.042),
    "old": (0.022, 0.025),
    "anc_full_final": (0.056, -0.014),
    "xro_early": (0.088, -0.048),
}
SYNTHETIC_LEADS = {
    method: {
        lead: (
            round(max(0.22, min(0.95, 0.905 - 0.024 * (lead - 2) + r_off)), 6),
            round(0.315 + 0.023 * (lead - 2) + rmse_off, 6),
        )
        for lead in PM.LEADS
    }
    for method, (r_off, rmse_off) in _METHOD_LEAD_OFFSETS.items()
}

# Purely synthetic seasonal metrics (r, rmse) for band 13-23 across JFM..DJF.
_SEASON_BASE_R = (
    0.58, 0.54, 0.48, 0.41, 0.36, 0.38,
    0.43, 0.49, 0.55, 0.61, 0.63, 0.60,
)
_METHOD_SEASON_OFFSETS = {
    "ham": (-0.075, 0.055),
    "old": (-0.032, 0.030),
    "anc_full_final": (0.035, -0.022),
    "xro_early": (0.082, -0.058),
}
SYNTHETIC_BANDS = {
    method: {
        season: (
            round(base_r + r_off, 6),
            round(0.76 - 0.25 * (base_r - 0.35) + rmse_off, 6),
        )
        for season, base_r in zip(PM.SEASONS, _SEASON_BASE_R)
    }
    for method, (r_off, rmse_off) in _METHOD_SEASON_OFFSETS.items()
}

# Purely synthetic teacher contrasts: (delta_rmse, rmse_low, rmse_high, sim_low, sim_high).
# Negative delta_rmse favors XRO over the baseline.
SYNTHETIC_PAIRED = {
    ("xro_pre", "both_pre"): (-0.084200, -0.114500, -0.053900, -0.132800, -0.035600),
    ("xro_early", "both_early"): (-0.056100, -0.082400, -0.029800, -0.098700, -0.013500),
    ("xro_early", "shrink_early"): (-0.041300, -0.068100, -0.014500, -0.084900, 0.002300),
    ("xro_early", "ro_early"): (-0.027400, -0.053000, -0.001800, -0.069200, 0.014400),
    ("xro_early", "linear_early"): (-0.018500, -0.044200, 0.007200, -0.060400, 0.023400),
}


def _lead_row(dataset, lead, season, method, cells, n_years, r_val, rmse_val):
    return "%s,%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f" % (
        dataset, lead, season, method, cells, n_years,
        r_val, rmse_val, rmse_val * 0.80, -0.015, 0.96,
    )


def _band_row(dataset, band, season, method, cells, n_years, r_val, rmse_val):
    return "%s,%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f" % (
        dataset, band, season, method, cells, n_years,
        r_val, rmse_val, rmse_val * 0.80, -0.012, 0.95,
    )


def _paired_row(
    dataset, family, a_key, b_key, cells, n_years, draws, block_years,
    delta_rmse, rmse_low, rmse_high, sim_low, sim_high,
):
    return "%s,%s,%s,%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f" % (
        dataset, family, a_key, b_key, cells, n_years, draws, block_years,
        delta_rmse, rmse_low, rmse_high, sim_low, sim_high,
        -delta_rmse * 1.1, -rmse_high * 1.1, -rmse_low * 1.1,
    )


def _make_synthetic_leads_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _lead_row("soda", 2, "ALL", "xro_early", 12, 23, 0.99, 0.05),
            _lead_row("soda", 15, "ALL", "anc_full_final", 12, 23, -0.50, 1.99),
            _lead_row("godas", 5, "JFM", "xro_early", 1, 34, 0.10, 1.40),
            _lead_row("godas", 1, "ALL", "xro_early", 12, 34, 0.99, 0.11),
            _lead_row("godas", 24, "ALL", "ham", 12, 34, 0.05, 1.25),
            _lead_row("godas", 13, "ALL", "both_early", 12, 34, 0.12, 1.15),
        ])
        for lead in PM.LEADS:
            rows.append(
                _lead_row(
                    "godas", lead, "ALL", "xro_final", 12, 34,
                    XRO_FINAL_SENTINEL_R, XRO_FINAL_SENTINEL_RMSE,
                )
            )
    core = []
    for method in METHODS:
        for lead in PM.LEADS:
            r_val, rmse_val = SYNTHETIC_LEADS[method][lead]
            core.append(_lead_row("godas", lead, "ALL", method, 12, 34, r_val, rmse_val))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([LEADS_HEADER] + rows) + "\n"


def _make_synthetic_bands_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _band_row("soda", "13-23", "JFM", "xro_early", 11, 23, 0.98, 0.12),
            _band_row("godas", "2-12", "JFM", "xro_early", 11, 34, 0.92, 0.25),
            _band_row("godas", "2-23", "DJF", "ham", 22, 34, 0.77, 0.51),
            _band_row("godas", "13-23", "ALL", "xro_early", 132, 34, 0.59, 0.65),
            _band_row("godas", "13-23", "ALL", "anc_full_final", 132, 34, 0.55, 0.68),
            _band_row("godas", "13-23", "MAM", "ro_early", 11, 34, 0.20, 0.95),
        ])
        for season in PM.SEASONS:
            rows.append(
                _band_row(
                    "godas", "13-23", season, "xro_final", 11, 34,
                    XRO_FINAL_SENTINEL_R, XRO_FINAL_SENTINEL_RMSE,
                )
            )
    core = []
    for method in METHODS:
        for season in PM.SEASONS:
            r_val, rmse_val = SYNTHETIC_BANDS[method][season]
            core.append(_band_row("godas", "13-23", season, method, 11, 34, r_val, rmse_val))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([BANDS_HEADER] + rows) + "\n"


def _make_synthetic_paired_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _paired_row("soda", "teacher", "xro_pre", "both_pre", 132, 23, 10000, 3, 0.50, 0.40, 0.60, 0.30, 0.70),
            _paired_row("godas", "benchmark", "xro_early", "ham", 132, 34, 10000, 3, -0.10, -0.15, -0.05, -0.18, -0.02),
            _paired_row("godas", "updates", "xro_early", "anc_full_final", 132, 34, 10000, 3, -0.03, -0.05, -0.01, -0.07, 0.01),
            _paired_row("godas", "teacher", "xro_final", "both_final", 132, 34, 10000, 3, 0.45, 0.35, 0.55, 0.25, 0.65),
            _paired_row("godas", "teacher", "xro_pre", "ro_pre", 132, 34, 10000, 3, 0.35, 0.25, 0.45, 0.15, 0.55),
        ])
    core = []
    for a_key, b_key, _label in PM.CONTRAST_SPECS:
        vals = SYNTHETIC_PAIRED[(a_key, b_key)]
        core.append(_paired_row("godas", "teacher", a_key, b_key, 132, 34, 10000, 3, *vals))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([PAIRED_HEADER] + rows) + "\n"


def _write_csv(path, text, newline="\n"):
    raw = text.replace("\n", newline).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_input_dir(in_dir, bands_text=None, leads_text=None, paired_text=None, newline="\n"):
    in_dir.mkdir(parents=True, exist_ok=True)
    b_text = _make_synthetic_bands_csv() if bands_text is None else bands_text
    l_text = _make_synthetic_leads_csv() if leads_text is None else leads_text
    p_text = _make_synthetic_paired_csv() if paired_text is None else paired_text
    b_sha = _write_csv(in_dir / "bands.csv", b_text, newline=newline)
    l_sha = _write_csv(in_dir / "leads.csv", l_text, newline=newline)
    p_sha = _write_csv(in_dir / "paired.csv", p_text, newline=newline)
    return b_sha, l_sha, p_sha


class TestVerificationAndParsing(unittest.TestCase):
    def test_expected_sha256_constants_exact(self):
        self.assertEqual(
            PM.BANDS_SHA256,
            "462a451c41cbc1760deaa432386656bec915be7b2822c3f59facad75304e8620",
        )
        self.assertEqual(
            PM.LEADS_SHA256,
            "626622d8944f15b98af16df2a558555b39dcb121e79b63167bf718d19189c049",
        )
        self.assertEqual(
            PM.PAIRED_SHA256,
            "5d58822e23cca5d3e7ab58512a08777c460a567ac62678c3eb8ef7fbb96d0f4a",
        )

    def test_verify_and_read_inputs_directory_and_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing directory
            missing_dir = tmp_path / "missing_dir"
            with self.assertRaises(FileNotFoundError) as ctx_miss_dir:
                PM.verify_and_read_inputs(missing_dir)
            self.assertNotIn(tmp, str(ctx_miss_dir.exception))

            # Regular file passed as directory
            file_as_dir = tmp_path / "not_a_dir.csv"
            file_as_dir.write_text("dummy\n", encoding="utf-8")
            with self.assertRaises(OSError) as ctx_file_dir:
                PM.verify_and_read_inputs(file_as_dir)
            self.assertNotIn(tmp, str(ctx_file_dir.exception))

            # Valid input directory
            in_dir = tmp_path / "valid_in"
            b_text = _make_synthetic_bands_csv()
            l_text = _make_synthetic_leads_csv()
            p_text = _make_synthetic_paired_csv()
            b_sha, l_sha, p_sha = _write_input_dir(in_dir, b_text, l_text, p_text, newline="\n")

            # Missing each required file one by one
            for drop_name in ("bands.csv", "leads.csv", "paired.csv"):
                partial = tmp_path / ("missing_" + drop_name)
                b_s, l_s, p_s = _write_input_dir(partial, b_text, l_text, p_text)
                (partial / drop_name).unlink()
                with mock.patch.object(PM, "BANDS_SHA256", b_s), \
                        mock.patch.object(PM, "LEADS_SHA256", l_s), \
                        mock.patch.object(PM, "PAIRED_SHA256", p_s):
                    with self.assertRaises(FileNotFoundError) as ctx_drop:
                        PM.verify_and_read_inputs(partial)
                    self.assertNotIn(tmp, str(ctx_drop.exception))

            # Directory-as-file for each required CSV
            for dir_name in ("bands.csv", "leads.csv", "paired.csv"):
                sub = tmp_path / ("dir_as_" + dir_name)
                b_s, l_s, p_s = _write_input_dir(sub, b_text, l_text, p_text)
                (sub / dir_name).unlink()
                (sub / dir_name).mkdir()
                with mock.patch.object(PM, "BANDS_SHA256", b_s), \
                        mock.patch.object(PM, "LEADS_SHA256", l_s), \
                        mock.patch.object(PM, "PAIRED_SHA256", p_s):
                    with self.assertRaises(IsADirectoryError) as ctx_sub:
                        PM.verify_and_read_inputs(sub)
                    self.assertNotIn(tmp, str(ctx_sub.exception))

            # Case-insensitive SHA-256 hex matching (uppercase and lowercase)
            with mock.patch.object(PM, "BANDS_SHA256", b_sha.upper()), \
                    mock.patch.object(PM, "LEADS_SHA256", l_sha.upper()), \
                    mock.patch.object(PM, "PAIRED_SHA256", p_sha.upper()):
                got_b, got_l, got_p = PM.verify_and_read_inputs(in_dir)
                self.assertEqual(got_b, b_text)
                self.assertEqual(got_l, l_text)
                self.assertEqual(got_p, p_text)

            with mock.patch.object(PM, "BANDS_SHA256", b_sha), \
                    mock.patch.object(PM, "LEADS_SHA256", l_sha), \
                    mock.patch.object(PM, "PAIRED_SHA256", p_sha):
                got_b, got_l, got_p = PM.verify_and_read_inputs(in_dir)
                self.assertEqual(got_b, b_text)
                self.assertEqual(got_l, l_text)
                self.assertEqual(got_p, p_text)

                # Single-byte tamper and CRLF tamper on each file
                for fname in ("bands.csv", "leads.csv", "paired.csv"):
                    fpath = in_dir / fname
                    orig = fpath.read_bytes()
                    try:
                        fpath.write_bytes(orig + b" ")
                        with self.assertRaises(ValueError) as ctx_tamper:
                            PM.verify_and_read_inputs(in_dir)
                        self.assertNotIn(tmp, str(ctx_tamper.exception))

                        fpath.write_bytes(orig.replace(b"\n", b"\r\n"))
                        with self.assertRaises(ValueError) as ctx_crlf:
                            PM.verify_and_read_inputs(in_dir)
                        self.assertNotIn(tmp, str(ctx_crlf.exception))
                    finally:
                        fpath.write_bytes(orig)

            # Invalid UTF-8 on each file
            bad_utf8 = b"\xff\xfe\x80\x81"
            bad_sha = hashlib.sha256(bad_utf8).hexdigest()
            for fname, attr in (
                ("bands.csv", "BANDS_SHA256"),
                ("leads.csv", "LEADS_SHA256"),
                ("paired.csv", "PAIRED_SHA256"),
            ):
                bad_dir = tmp_path / ("bad_utf8_" + fname)
                b_s, l_s, p_s = _write_input_dir(bad_dir, b_text, l_text, p_text)
                (bad_dir / fname).write_bytes(bad_utf8)
                shas = {"BANDS_SHA256": b_s, "LEADS_SHA256": l_s, "PAIRED_SHA256": p_s}
                shas[attr] = bad_sha
                with mock.patch.object(PM, "BANDS_SHA256", shas["BANDS_SHA256"]), \
                        mock.patch.object(PM, "LEADS_SHA256", shas["LEADS_SHA256"]), \
                        mock.patch.object(PM, "PAIRED_SHA256", shas["PAIRED_SHA256"]):
                    with self.assertRaises(ValueError) as ctx_u:
                        PM.verify_and_read_inputs(bad_dir)
                    self.assertIn("Invalid UTF-8", str(ctx_u.exception))
                    self.assertNotIn(tmp, str(ctx_u.exception))

    def test_leads_parsing_filters_and_strict_validation(self):
        parsed = PM.parse_leads_csv(_make_synthetic_leads_csv(scrambled=True, include_extra=True))
        self.assertEqual(list(parsed.keys()), list(METHODS))
        total_entries = sum(len(v) for v in parsed.values())
        self.assertEqual(total_entries, 88)
        for method in METHODS:
            self.assertEqual(list(parsed[method].keys()), list(PM.LEADS))
            for lead in PM.LEADS:
                exp_r, exp_rmse = SYNTHETIC_LEADS[method][lead]
                self.assertAlmostEqual(parsed[method][lead]["r"], exp_r, places=6)
                self.assertAlmostEqual(parsed[method][lead]["rmse"], exp_rmse, places=6)
                # Ensure anc_full_final is never mixed with xro_final sentinel
                self.assertNotAlmostEqual(parsed[method][lead]["r"], XRO_FINAL_SENTINEL_R, places=3)
                self.assertNotAlmostEqual(parsed[method][lead]["rmse"], XRO_FINAL_SENTINEL_RMSE, places=3)

        base = _make_synthetic_leads_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate (lead, method)
        with self.assertRaises(ValueError):
            PM.parse_leads_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing row (< 88)
        with self.assertRaises(ValueError):
            PM.parse_leads_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong cells (!= 12) and n_years (!= 34)
        for col_idx, bad_val in ((4, "11"), (4, "132"), (5, "23"), (5, "33")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PM.parse_leads_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad strict uints on lead, cells, n_years
        for col_idx, bad_int in (
            (1, "2.0"), (1, "02"), (1, "+2"), (1, "-2"), (1, "abc"),
            (4, "12.0"), (4, "012"), (4, "+12"), (4, "-12"),
            (5, "34.0"), (5, "034"), (5, "+34"), (5, "-34"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PM.parse_leads_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Out-of-range or non-finite r; negative or non-finite rmse
        for bad_r in ("1.05", "-1.05", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[6] = bad_r
            with self.assertRaises(ValueError):
                PM.parse_leads_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")
        for bad_rmse in ("-0.01", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[7] = bad_rmse
            with self.assertRaises(ValueError):
                PM.parse_leads_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Malformed headers and row widths
        with self.assertRaises(ValueError):
            PM.parse_leads_csv("")
        with self.assertRaises(ValueError):
            PM.parse_leads_csv(lines[0] + ",method\n" + lines[1] + ",ham\n")
        with self.assertRaises(ValueError):
            PM.parse_leads_csv(lines[0] + ",\n" + lines[1] + ",\n")
        missing_col = ",".join(PM.LEADS_REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PM.parse_leads_csv(missing_col + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PM.parse_leads_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PM.parse_leads_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")

    def test_bands_parsing_filters_and_strict_validation(self):
        parsed = PM.parse_bands_csv(_make_synthetic_bands_csv(scrambled=True, include_extra=True))
        self.assertEqual(list(parsed.keys()), list(METHODS))
        total_entries = sum(len(v) for v in parsed.values())
        self.assertEqual(total_entries, 48)
        for method in METHODS:
            self.assertEqual(list(parsed[method].keys()), list(PM.SEASONS))
            for season in PM.SEASONS:
                exp_r, exp_rmse = SYNTHETIC_BANDS[method][season]
                self.assertAlmostEqual(parsed[method][season]["r"], exp_r, places=6)
                self.assertAlmostEqual(parsed[method][season]["rmse"], exp_rmse, places=6)
                self.assertNotAlmostEqual(parsed[method][season]["r"], XRO_FINAL_SENTINEL_R, places=3)
                self.assertNotAlmostEqual(parsed[method][season]["rmse"], XRO_FINAL_SENTINEL_RMSE, places=3)

        base = _make_synthetic_bands_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate (season, method)
        with self.assertRaises(ValueError):
            PM.parse_bands_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing row (< 48)
        with self.assertRaises(ValueError):
            PM.parse_bands_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong cells (!= 11) and n_years (!= 34)
        for col_idx, bad_val in ((4, "12"), (4, "132"), (5, "23"), (5, "35")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PM.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad strict uints
        for col_idx, bad_int in (
            (4, "11.0"), (4, "011"), (4, "+11"), (4, "-11"), (4, "abc"),
            (5, "34.0"), (5, "034"), (5, "+34"), (5, "-34"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PM.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad r and rmse
        for bad_r in ("1.02", "-1.02", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[6] = bad_r
            with self.assertRaises(ValueError):
                PM.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")
        for bad_rmse in ("-0.001", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[7] = bad_rmse
            with self.assertRaises(ValueError):
                PM.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Malformed headers and row widths
        with self.assertRaises(ValueError):
            PM.parse_bands_csv("")
        with self.assertRaises(ValueError):
            PM.parse_bands_csv(lines[0] + ",band\n" + lines[1] + ",13-23\n")
        missing_col = ",".join(PM.BANDS_REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PM.parse_bands_csv(missing_col + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PM.parse_bands_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PM.parse_bands_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")

    def test_paired_parsing_filters_and_strict_validation(self):
        parsed = PM.parse_paired_csv(_make_synthetic_paired_csv(scrambled=True, include_extra=True))
        expected_keys = [(a_k, b_k) for a_k, b_k, _lbl in PM.CONTRAST_SPECS]
        self.assertEqual(list(parsed.keys()), expected_keys)
        self.assertEqual(len(parsed), 5)
        for key in expected_keys:
            exp_d, exp_rl, exp_rh, exp_sl, exp_sh = SYNTHETIC_PAIRED[key]
            got = parsed[key]
            self.assertAlmostEqual(got["delta_rmse"], exp_d, places=6)
            self.assertAlmostEqual(got["rmse_low"], exp_rl, places=6)
            self.assertAlmostEqual(got["rmse_high"], exp_rh, places=6)
            self.assertAlmostEqual(got["sim_low"], exp_sl, places=6)
            self.assertAlmostEqual(got["sim_high"], exp_sh, places=6)
            self.assertLess(got["delta_rmse"], 0.0)

        base = _make_synthetic_paired_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate (a, b)
        with self.assertRaises(ValueError):
            PM.parse_paired_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing contrast (< 5)
        with self.assertRaises(ValueError):
            PM.parse_paired_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong cells (!= 132), n_years (!= 34), draws (!= 10000), block_years (!= 3)
        for col_idx, bad_val in ((4, "12"), (5, "23"), (6, "5000"), (7, "2")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PM.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad strict uints
        for col_idx, bad_int in (
            (4, "0132"), (4, "132.0"), (5, "+34"), (6, "10000.0"), (7, "03"), (7, "-3"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PM.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Non-finite floats on delta_rmse, rmse_low, rmse_high, sim_low, sim_high
        for col_idx in (8, 9, 10, 11, 12):
            for bad_f in ("nan", "inf", "-inf", "abc"):
                parts = lines[1].split(",")
                parts[col_idx] = bad_f
                with self.assertRaises(ValueError):
                    PM.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Violated interval ordering:
        # cols: 8=delta_rmse, 9=rmse_low, 10=rmse_high, 11=sim_low, 12=sim_high
        ordering_violations = [
            # sim_low > rmse_low
            (11, "-0.100000"),
            # rmse_low > delta_rmse
            (9, "-0.070000"),
            # delta_rmse > rmse_high
            (10, "-0.090000"),
            # rmse_high > sim_high
            (12, "-0.060000"),
        ]
        for col_idx, bad_bound in ordering_violations:
            parts = lines[1].split(",")
            parts[col_idx] = bad_bound
            with self.assertRaises(ValueError):
                PM.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Malformed headers and row widths
        with self.assertRaises(ValueError):
            PM.parse_paired_csv("")
        with self.assertRaises(ValueError):
            PM.parse_paired_csv(lines[0] + ",a\n" + lines[1] + ",xro_pre\n")
        missing_col = ",".join(PM.PAIRED_REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PM.parse_paired_csv(missing_col + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PM.parse_paired_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PM.parse_paired_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")


class TestSafetyAndStaticHygiene(unittest.TestCase):
    def test_cli_defaults_and_no_bypass_flags(self):
        args = PM.parse_args(["--out", "fresh_dir"])
        self.assertEqual(args.input, Path("results/nino34/matched_steps"))
        self.assertEqual(args.out, Path("fresh_dir"))

        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_req:
                PM.parse_args([])
            self.assertEqual(ctx_req.exception.code, 2)

        for flag in ("--force", "--overwrite", "--skip-sha256", "--no-verify"):
            with mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    PM.parse_args(["--out", "new_dir", flag])
                self.assertEqual(ctx.exception.code, 2)

    def test_non_overwrite_and_cli_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            _write_input_dir(in_dir)

            existing_dir = tmp_path / "existing_out"
            existing_dir.mkdir()
            sentinel = existing_dir / "matched_transfer.png"
            sentinel.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                PM.write_png(existing_dir, b"new-bytes")
            self.assertEqual(sentinel.read_bytes(), b"keep-me")

            err_dir = io.StringIO()
            with mock.patch("sys.stderr", err_dir):
                rc_dir = PM.main(["--input", str(in_dir), "--out", str(existing_dir)])
            self.assertEqual(rc_dir, 2)
            self.assertEqual(sentinel.read_bytes(), b"keep-me")
            self.assertNotIn(tmp, err_dir.getvalue())

            existing_file = tmp_path / "existing_file"
            existing_file.write_bytes(b"keep-file")
            with self.assertRaises(FileExistsError):
                PM.write_png(existing_file, b"new-bytes")
            self.assertEqual(existing_file.read_bytes(), b"keep-file")

            err_file = io.StringIO()
            with mock.patch("sys.stderr", err_file):
                rc_file = PM.main(["--input", str(in_dir), "--out", str(existing_file)])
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
                    PM.write_png(broken_link, b"new-bytes")
                err_link = io.StringIO()
                with mock.patch("sys.stderr", err_link):
                    rc_link = PM.main(["--input", str(in_dir), "--out", str(broken_link)])
                self.assertEqual(rc_link, 2)
                self.assertNotIn(tmp, err_link.getvalue())

            brand_new = tmp_path / "never_created"
            err_sha = io.StringIO()
            with mock.patch("sys.stderr", err_sha):
                rc_sha = PM.main(["--input", str(in_dir), "--out", str(brand_new)])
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
                    PM.write_png(nested_out, b"\x89PNG\r\n\x1a\npartial-payload")
            self.assertFalse((nested_out / "matched_transfer.png").exists())
            self.assertFalse(nested_out.exists())
            self.assertFalse(nested_out.parent.exists())
            self.assertTrue(Path(tmp).exists())

            cli_out = Path(tmp) / "cli_parent" / "cli_out"
            err = io.StringIO()
            with mock.patch.object(PM, "load_verified_data", return_value={}), \
                    mock.patch.object(PM, "build_figure", return_value=object()), \
                    mock.patch.object(PM, "render_png_bytes", return_value=b"\x89PNG\r\n\x1a\npayload"), \
                    mock.patch("builtins.open", side_effect=_failing_open), \
                    mock.patch("sys.stderr", err):
                rc = PM.main(["--input", str(Path(tmp) / "unused_dir"), "--out", str(cli_out)])
            self.assertEqual(rc, 2)
            self.assertFalse((cli_out / "matched_transfer.png").exists())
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


def _patch_x_span(patch):
    verts = patch.get_patch_transform().transform(patch.get_path().vertices)
    xs = [float(v[0]) for v in verts]
    return min(xs), max(xs)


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
            "bands": PM.parse_bands_csv(_make_synthetic_bands_csv(scrambled=True, include_extra=True)),
            "leads": PM.parse_leads_csv(_make_synthetic_leads_csv(scrambled=True, include_extra=True)),
            "paired": PM.parse_paired_csv(_make_synthetic_paired_csv(scrambled=True, include_extra=True)),
        }

    def test_panels_curves_shading_seasons_and_contrasts(self):
        data = self._build_synthetic_data()
        fig = PM.build_figure(data)
        fig.canvas.draw()

        self.assertEqual(len(fig.axes), 4)
        fig_w, fig_h = fig.get_size_inches()
        self.assertAlmostEqual(fig_w, PM.FIG_SIZE[0], places=6)
        self.assertAlmostEqual(fig_h, PM.FIG_SIZE[1], places=6)
        self.assertGreaterEqual(fig.get_dpi(), 300)
        self.assertEqual(fig.get_dpi(), PM.FIG_DPI)

        ax_a, ax_b, ax_c, ax_d = fig.axes

        # Panels (a) and (b): 4 curves, exact coordinates, styles, and shaded 13-23 window
        for ax, metric, exp_ylabel in (
            (ax_a, "r", "Pearson r"),
            (ax_b, "rmse", "RMSE (\u00b0C)"),
        ):
            self.assertEqual(ax.xaxis.label.get_text(), "Lead time (months)")
            self.assertEqual(ax.yaxis.label.get_text(), exp_ylabel)
            self.assertEqual([int(round(t)) for t in ax.get_xticks()], list(PM.LEAD_XTICKS))
            self.assertEqual(len(ax.lines), 4)
            self.assertEqual(len(ax.patches), 1)
            shade_lo, shade_hi = _patch_x_span(ax.patches[0])
            self.assertAlmostEqual(shade_lo, 13.0, places=6)
            self.assertAlmostEqual(shade_hi, 23.0, places=6)
            self.assertEqual(ax.patches[0].get_zorder(), 0)

            by_label = {ln.get_label(): ln for ln in ax.lines}
            self.assertEqual(len(by_label), 4)
            for method, label, color, lstyle, lwidth, _mk, _ms1, _ms2, _ms3, zorder in PM.CURVE_SPECS:
                ln = by_label[label]
                self.assertEqual(ln.get_color(), color)
                self.assertEqual(ln.get_linestyle(), lstyle)
                self.assertAlmostEqual(float(ln.get_linewidth()), lwidth, places=6)
                self.assertEqual(ln.get_zorder(), zorder)
                self.assertEqual([int(round(x)) for x in ln.get_xdata()], list(PM.LEADS))
                expected_y = [data["leads"][method][lead][metric] for lead in PM.LEADS]
                for got_y, exp_y in zip(ln.get_ydata(), expected_y):
                    self.assertAlmostEqual(float(got_y), exp_y, places=6)
                    self.assertNotAlmostEqual(float(got_y), XRO_FINAL_SENTINEL_R, places=3)
                    self.assertNotAlmostEqual(float(got_y), XRO_FINAL_SENTINEL_RMSE, places=3)

            # Focal xro_early styling: orange, thickest line, highest zorder; ham black dashed
            focal_ln = by_label["Shared, labels only (50 steps)"]
            ham_ln = by_label["Ham archived CNN"]
            self.assertEqual(focal_ln.get_color(), "#D55E00")
            self.assertEqual(ham_ln.get_color(), "#1A1A1A")
            self.assertEqual(ham_ln.get_linestyle(), "--")
            for other_lbl, other_ln in by_label.items():
                if other_lbl != "Shared, labels only (50 steps)":
                    self.assertGreater(float(focal_ln.get_linewidth()), float(other_ln.get_linewidth()))
                    self.assertGreater(focal_ln.get_zorder(), other_ln.get_zorder())

        # Panel (a) correlation bounds and Panel (b) RMSE lower bound
        self.assertGreaterEqual(ax_a.get_ylim()[0], -1.0 - 1e-9)
        self.assertLessEqual(ax_a.get_ylim()[1], 1.0 + 1e-9)
        self.assertGreaterEqual(ax_b.get_ylim()[0], 0.0)

        # Panel (c): 12 rotated target seasons JFM..DJF, 4 curves, exact values
        self.assertEqual(ax_c.xaxis.label.get_text(), "Target season")
        self.assertEqual(ax_c.yaxis.label.get_text(), "Pearson r")
        self.assertEqual(len(ax_c.patches), 0)
        self.assertEqual(len(ax_c.lines), 4)
        c_labels = [lbl.get_text() for lbl in ax_c.get_xticklabels()]
        self.assertEqual(c_labels, list(PM.SEASONS))
        for lbl in ax_c.get_xticklabels():
            self.assertGreater(float(lbl.get_rotation()), 0.0)
        by_label_c = {ln.get_label(): ln for ln in ax_c.lines}
        for method, label, color, lstyle, lwidth, _mk, _ms1, _ms2, _ms3, zorder in PM.CURVE_SPECS:
            ln = by_label_c[label]
            self.assertEqual(ln.get_color(), color)
            self.assertEqual(ln.get_linestyle(), lstyle)
            self.assertAlmostEqual(float(ln.get_linewidth()), lwidth, places=6)
            self.assertEqual(ln.get_zorder(), zorder)
            self.assertEqual([int(round(x)) for x in ln.get_xdata()], list(range(12)))
            expected_y = [data["bands"][method][season]["r"] for season in PM.SEASONS]
            for got_y, exp_y in zip(ln.get_ydata(), expected_y):
                self.assertAlmostEqual(float(got_y), exp_y, places=6)
                self.assertNotAlmostEqual(float(got_y), XRO_FINAL_SENTINEL_R, places=3)

        # Panel (d): 5 horizontal intervals, zero line, inverted y-axis, exact labels & values
        self.assertEqual(ax_d.xaxis.label.get_text(), "\u0394RMSE (\u00b0C)")
        self.assertEqual(len(ax_d.patches), 0)
        self.assertGreater(ax_d.get_ylim()[0], ax_d.get_ylim()[1])
        self.assertLess(ax_d.get_xlim()[0], 0.0)
        self.assertGreater(ax_d.get_xlim()[1], 0.0)
        d_ylabels = [lbl.get_text() for lbl in ax_d.get_yticklabels()]
        self.assertEqual(
            d_ylabels,
            [
                "No teacher, 0 steps",
                "No teacher, 50",
                "Zero target, 50",
                "Two-state RO, 50",
                "Linear, 50",
            ],
        )
        by_label_d = {ln.get_label(): ln for ln in ax_d.lines}
        zero_ln = by_label_d["_zero_line"]
        self.assertEqual(zero_ln.get_linestyle(), "--")
        self.assertEqual([float(x) for x in zero_ln.get_xdata()], [0.0, 0.0])

        for idx, (a_key, b_key, _lbl) in enumerate(PM.CONTRAST_SPECS):
            entry = data["paired"][(a_key, b_key)]
            sim_ln = by_label_d["_sim_%d" % idx]
            pw_ln = by_label_d["_pw_%d" % idx]
            pt_ln = by_label_d["_pt_%d" % idx]
            self.assertEqual([float(y) for y in sim_ln.get_ydata()], [float(idx), float(idx)])
            self.assertEqual([float(y) for y in pw_ln.get_ydata()], [float(idx), float(idx)])
            self.assertEqual([float(y) for y in pt_ln.get_ydata()], [float(idx)])
            self.assertAlmostEqual(float(sim_ln.get_xdata()[0]), entry["sim_low"], places=6)
            self.assertAlmostEqual(float(sim_ln.get_xdata()[1]), entry["sim_high"], places=6)
            self.assertAlmostEqual(float(pw_ln.get_xdata()[0]), entry["rmse_low"], places=6)
            self.assertAlmostEqual(float(pw_ln.get_xdata()[1]), entry["rmse_high"], places=6)
            self.assertAlmostEqual(float(pt_ln.get_xdata()[0]), entry["delta_rmse"], places=6)
            self.assertGreater(float(pw_ln.get_linewidth()), float(sim_ln.get_linewidth()))
            self.assertGreater(pw_ln.get_zorder(), sim_ln.get_zorder())
            self.assertGreater(pt_ln.get_zorder(), pw_ln.get_zorder())

        # Edge cases for panel (d): all-negative and all-positive intervals still span 0.0
        for shift in (-0.12, 0.14):
            shifted = copy.deepcopy(data)
            for key in shifted["paired"]:
                shifted["paired"][key] = {
                    "delta_rmse": shift,
                    "rmse_low": shift - 0.015,
                    "rmse_high": shift + 0.015,
                    "sim_low": shift - 0.025,
                    "sim_high": shift + 0.025,
                }
            fig_s = PM.build_figure(shifted)
            fig_s.canvas.draw()
            ax_ds = fig_s.axes[3]
            self.assertLess(ax_ds.get_xlim()[0], 0.0)
            self.assertGreater(ax_ds.get_xlim()[1], 0.0)
            self.assertLessEqual(ax_ds.get_xlim()[0], shift - 0.025)
            self.assertGreaterEqual(ax_ds.get_xlim()[1], shift + 0.025)

    def test_legend_titles_footnote_hygiene_and_bounding_boxes(self):
        fig = PM.build_figure(self._build_synthetic_data())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox

        ax_a, ax_b, ax_c, ax_d = fig.axes
        all_axes = (ax_a, ax_b, ax_c, ax_d)

        # Shared figure-level legend in exact order
        self.assertEqual(len(fig.legends), 1)
        legend = fig.legends[0]
        legend_labels = [t.get_text() for t in legend.get_texts()]
        self.assertEqual(
            legend_labels,
            [
                "Ham archived CNN",
                "Separate FNO + Transformer",
                "Shared, XRO annealed (620 steps)",
                "Shared, labels only (50 steps)",
            ],
        )

        # Suptitle and 3-line footnote
        self.assertEqual(len(fig.texts), 2)
        suptitle_artist, foot_artist = fig.texts[0], fig.texts[1]
        self.assertEqual(suptitle_artist.get_text(), "XRO pretraining and transfer for Ni\u00f1o3.4")
        foot_txt = foot_artist.get_text()
        foot_lines = foot_txt.splitlines()
        self.assertEqual(len(foot_lines), 3)
        for ln in foot_lines:
            self.assertLessEqual(len(ln), 105)
        self.assertIn("GODAS 1984\u20132017", foot_txt)
        self.assertEqual(
            foot_lines[1],
            "Panel (d) compares pretraining targets at 0 or 50 label-only updates, leads 13\u201323 months.",
        )
        self.assertIn("pointwise and simultaneous 95% intervals (12 comparisons)", foot_txt)
        self.assertIn("12-season", foot_txt)
        self.assertIn("13\u201323 months", foot_txt)

        # Exact panel titles
        expected_titles = [
            "(a) Lead-time correlation\nMean across 12 seasons at each lead",
            "(b) Lead-time RMSE\nMean across 12 seasons at each lead",
            "(c) Seasonal correlation\nMean across leads 13\u201323 months",
            "(d) Pretraining contrasts (leads 13\u201323)\nXRO minus baseline (negative favors XRO)",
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

        # Pure English, zero semicolons, zero internal variable names across EVERY visible text artist
        all_text_artists = list(fig.texts) + list(legend.get_texts()) + list(title_artists)
        non_contrast_artists = list(fig.texts) + list(legend.get_texts()) + list(title_artists)
        for ax in all_axes:
            all_text_artists.extend([ax.xaxis.label, ax.yaxis.label])
            non_contrast_artists.extend([ax.xaxis.label, ax.yaxis.label])
            all_text_artists.extend(ax.texts)
            non_contrast_artists.extend(ax.texts)
            vis_x_lbls = [lbl for lbl in ax.get_xticklabels() if lbl.get_visible()]
            vis_y_lbls = [lbl for lbl in ax.get_yticklabels() if lbl.get_visible()]
            all_text_artists.extend(vis_x_lbls)
            all_text_artists.extend(vis_y_lbls)
            non_contrast_artists.extend(vis_x_lbls)
            if ax is not ax_d:
                non_contrast_artists.extend(vis_y_lbls)

        forbidden_internal = (
            "ham", "old", "anc_full_final", "xro_early", "xro_final", "xro_pre",
            "both_pre", "both_early", "shrink_early", "ro_early", "linear_early",
            "sim_low", "sim_high", "rmse_low", "rmse_high", "delta_rmse",
            "godas", "soda", "n_years", "block_years",
        )
        for artist in all_text_artists:
            txt = artist.get_text()
            self.assertIsNone(re.search(r"[\u4e00-\u9fff]", txt), msg="Chinese text found: %r" % txt)
            self.assertNotIn(";", txt, msg="Semicolon found in figure text: %r" % txt)
            for tok in forbidden_internal:
                self.assertIsNone(
                    re.search(r"\b" + re.escape(tok) + r"\b", txt),
                    msg="Internal token %r leaked into figure text %r" % (tok, txt),
                )
        for artist in non_contrast_artists:
            txt = artist.get_text()
            self.assertIsNone(
                re.search(r"\bteacher\b", txt, flags=re.IGNORECASE),
                msg="Internal family label 'teacher' leaked into %r" % txt,
            )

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
        xlabel_boxes = [
            ax.xaxis.label.get_window_extent(renderer)
            for ax in all_axes
            if ax.xaxis.label.get_text().strip()
        ]
        ylabel_boxes = [
            ax.yaxis.label.get_window_extent(renderer)
            for ax in all_axes
            if ax.yaxis.label.get_text().strip()
        ]

        tick_boxes = []
        for ax, min_nx in ((ax_a, 8), (ax_b, 8), (ax_c, 12), (ax_d, 2)):
            vis_x = [lbl.get_window_extent(renderer) for lbl in ax.get_xticklabels() if lbl.get_visible()]
            vis_x.sort(key=lambda b: b.x0)
            self.assertGreaterEqual(len(vis_x), min_nx)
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

        # Panel (d) y-tick labels have generous clearance from panel (c) right spine
        d_y_boxes = [lbl.get_window_extent(renderer) for lbl in ax_d.get_yticklabels() if lbl.get_visible()]
        self.assertEqual(len(d_y_boxes), 5)
        for dyb in d_y_boxes:
            self.assertGreater(dyb.x0, ax_boxes[2].x1 + 15.0)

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
        png = PM.render_png_bytes(PM.build_figure(self._build_synthetic_data()))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertNotIn(b"Software", png)
        expected_dims = (round(PM.FIG_SIZE[0] * PM.FIG_DPI), round(PM.FIG_SIZE[1] * PM.FIG_DPI))
        self.assertEqual(struct.unpack(">II", png[16:24]), expected_dims)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fresh_out"
            written = PM.write_png(out_dir, png)
            self.assertEqual(written, out_dir / "matched_transfer.png")
            self.assertEqual(list(out_dir.iterdir()), [written])
            self.assertEqual(written.read_bytes(), png)
            with self.assertRaises(FileExistsError):
                PM.write_png(out_dir, png)

    def test_cli_happy_path_and_repeat_rejection(self):
        expected_dims = (round(PM.FIG_SIZE[0] * PM.FIG_DPI), round(PM.FIG_SIZE[1] * PM.FIG_DPI))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            b_sha, l_sha, p_sha = _write_input_dir(
                in_dir,
                _make_synthetic_bands_csv(scrambled=True, include_extra=True),
                _make_synthetic_leads_csv(scrambled=True, include_extra=True),
                _make_synthetic_paired_csv(scrambled=True, include_extra=True),
            )
            cli_out = tmp_path / "cli_fresh_out"

            with mock.patch.object(PM, "BANDS_SHA256", b_sha), \
                    mock.patch.object(PM, "LEADS_SHA256", l_sha), \
                    mock.patch.object(PM, "PAIRED_SHA256", p_sha):
                err_ok = io.StringIO()
                with mock.patch("sys.stderr", err_ok):
                    rc_ok = PM.main(["--input", str(in_dir), "--out", str(cli_out)])
                self.assertEqual(rc_ok, 0)
                self.assertEqual(err_ok.getvalue(), "")

                target = cli_out / "matched_transfer.png"
                self.assertEqual(list(cli_out.iterdir()), [target])
                cli_png = target.read_bytes()
                self.assertTrue(cli_png.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertNotIn(b"Software", cli_png)
                self.assertEqual(struct.unpack(">II", cli_png[16:24]), expected_dims)

                err_repeat = io.StringIO()
                with mock.patch("sys.stderr", err_repeat):
                    rc_repeat = PM.main(["--input", str(in_dir), "--out", str(cli_out)])
                self.assertEqual(rc_repeat, 2)
                self.assertNotIn(tmp, err_repeat.getvalue())
                self.assertEqual(target.read_bytes(), cli_png)


if __name__ == "__main__":
    unittest.main()
