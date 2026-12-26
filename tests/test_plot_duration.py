"""Synthetic unit tests for scripts/plot_duration.py."""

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
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_duration.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_duration", str(SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_duration module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PD = _load_module()

SUMMARY_HEADER = ",".join(PD.SUMMARY_HEADER)
CELLS_HEADER = ",".join(PD.CELLS_HEADER)
PAIRED_HEADER = ",".join(PD.PAIRED_HEADER)
SEEDS_HEADER = "scope,method,stage,seed,cells,n_years,r,rmse"

SENTINEL_R = -0.951234
SENTINEL_RMSE = 4.987654


def _build_synthetic_truth():
    """Construct internally consistent, purely synthetic metrics for all tables."""
    cells_p24 = {}
    cells_p08 = {}
    for li, lead in enumerate(PD.LEADS):
        for mi, month in enumerate(PD.MONTHS):
            season_wave = 0.032 * (((mi + 2) % 12) - 5.5) / 5.5
            rmse_24 = round(0.815 + 0.0085 * li + 0.018 * abs(season_wave), 6)
            # Mix of negative (favoring 8 epochs) and positive (favoring 24 epochs) cells
            diff = round(-0.048 + 0.0042 * li + 0.026 * (((mi % 6) - 2.5) / 2.5), 6)
            rmse_08 = round(rmse_24 + diff, 6)
            r_24 = round(max(0.20, min(0.65, 0.44 - 0.011 * li - 0.03 * abs(season_wave))), 6)
            r_08 = round(max(0.20, min(0.70, r_24 - 0.75 * diff)), 6)
            cells_p24[(lead, month)] = (r_24, rmse_24)
            cells_p08[(lead, month)] = (r_08, rmse_08)

    mean_r_24 = round(sum(v[0] for v in cells_p24.values()) / 132.0, 6)
    mean_rmse_24 = round(sum(v[1] for v in cells_p24.values()) / 132.0, 6)
    mean_r_08 = round(sum(v[0] for v in cells_p08.values()) / 132.0, 6)
    mean_rmse_08 = round(sum(v[1] for v in cells_p08.values()) / 132.0, 6)

    mean_r_d24 = round(mean_r_24 + 0.019, 6)
    mean_rmse_d24 = round(mean_rmse_24 - 0.017, 6)
    mean_r_d08 = round(mean_r_08 + 0.007, 6)
    mean_rmse_d08 = round(mean_rmse_08 - 0.005, 6)

    summary = {
        ("plain24", "ft"): (mean_r_24, mean_rmse_24),
        ("drop24", "ft"): (mean_r_d24, mean_rmse_d24),
        ("plain08", "ft"): (mean_r_08, mean_rmse_08),
        ("drop08", "ft"): (mean_r_d08, mean_rmse_d08),
        ("xro_early", "ref"): (0.468000, 0.779000),
        ("ham", "ref"): (0.335000, 0.902000),
    }

    p08 = summary[("plain08", "ft")][1]
    p24 = summary[("plain24", "ft")][1]
    d08 = summary[("drop08", "ft")][1]
    d24 = summary[("drop24", "ft")][1]

    raw_deltas = {
        ("plain08", "plain24"): round(p08 - p24, 6),
        ("drop24", "plain24"): round(d24 - p24, 6),
        ("drop08", "plain08"): round(d08 - p08, 6),
        ("drop08", "drop24"): round(d08 - d24, 6),
        ("drop08-plain08", "drop24-plain24"): round((d08 - p08) - (d24 - p24), 6),
    }
    paired = {}
    for key, delta in raw_deltas.items():
        paired[key] = (
            delta,
            round(delta - 0.014, 6),
            round(delta + 0.014, 6),
            round(delta - 0.024, 6),
            round(delta + 0.024, 6),
        )

    return summary, cells_p08, cells_p24, paired


SYNTH_SUMMARY, SYNTH_CELLS_P08, SYNTH_CELLS_P24, SYNTH_PAIRED = _build_synthetic_truth()


def _summary_row(scope, method, stage, cells, n_years, r_val, rmse_val, bias=-0.012, sd_ratio=0.96):
    return "%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f" % (
        scope, method, stage, cells, n_years, r_val, rmse_val, bias, sd_ratio,
    )


def _cell_row(lead, month, season, method, stage, n_years, r_val, rmse_val, bias=-0.010, sd_ratio=0.95):
    return "%s,%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f" % (
        lead, month, season, method, stage, n_years, r_val, rmse_val, bias, sd_ratio,
    )


def _paired_row(
    scope, a_key, b_key, cells, n_years, block_years, draws,
    delta_rmse, rmse_low, rmse_high, sim_low, sim_high,
):
    return "%s,%s,%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f" % (
        scope, a_key, b_key, cells, n_years, block_years, draws,
        delta_rmse, rmse_low, rmse_high, sim_low, sim_high,
        -delta_rmse * 0.9, -rmse_high * 0.9, -rmse_low * 0.9,
    )


def _make_summary_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _summary_row("ALL", "plain24", "pre", 132, 34, SENTINEL_R, SENTINEL_RMSE),
            _summary_row("ALL", "drop24", "pre", 132, 34, SENTINEL_R, SENTINEL_RMSE),
            _summary_row("ALL", "plain08", "pre", 132, 34, SENTINEL_R, SENTINEL_RMSE),
            _summary_row("ALL", "drop08", "pre", 132, 34, SENTINEL_R, SENTINEL_RMSE),
            _summary_row("OTHER128", "plain08", "ft", 128, 34, SENTINEL_R, SENTINEL_RMSE),
            _summary_row("NEW84", "plain24", "ft", 84, 34, SENTINEL_R, SENTINEL_RMSE),
            _summary_row("L13", "ham", "ref", 12, 34, SENTINEL_R, SENTINEL_RMSE),
        ])
    core = []
    for method, stage, _lbl, _col, _mk, _ms in PD.SUMMARY_SPECS:
        r_val, rmse_val = SYNTH_SUMMARY[(method, stage)]
        core.append(_summary_row("ALL", method, stage, 132, 34, r_val, rmse_val))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([SUMMARY_HEADER] + rows) + "\n"


def _make_cells_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _cell_row(13, 1, "JFM", "plain08", "pre", 34, SENTINEL_R, SENTINEL_RMSE),
            _cell_row(13, 1, "JFM", "plain24", "pre", 34, SENTINEL_R, SENTINEL_RMSE),
            _cell_row(15, 6, "JJA", "drop08", "ft", 34, SENTINEL_R, SENTINEL_RMSE),
            _cell_row(23, 12, "DJF", "ham", "ref", 34, SENTINEL_R, SENTINEL_RMSE),
        ])
    core = []
    for lead in PD.LEADS:
        for month in PD.MONTHS:
            season = PD.SEASONS[month - 1]
            r08, rmse08 = SYNTH_CELLS_P08[(lead, month)]
            r24, rmse24 = SYNTH_CELLS_P24[(lead, month)]
            core.append(_cell_row(lead, month, season, "plain08", "ft", 34, r08, rmse08))
            core.append(_cell_row(lead, month, season, "plain24", "ft", 34, r24, rmse24))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([CELLS_HEADER] + rows) + "\n"


def _make_paired_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _paired_row("OTHER128", "plain08", "plain24", 128, 34, 3, 10000, 0.50, 0.40, 0.60, 0.30, 0.70),
            _paired_row("L13", "drop08", "plain08", 12, 34, 3, 10000, 0.45, 0.35, 0.55, 0.25, 0.65),
            _paired_row("ALL", "plain08", "ham", 132, 34, 3, 10000, -0.05, -0.08, -0.02, -0.10, 0.00),
            _paired_row("ALL", "drop08", "xro_early", 132, 34, 3, 10000, 0.04, 0.01, 0.07, -0.01, 0.09),
        ])
    core = []
    for a_key, b_key, _lbl in PD.CONTRAST_SPECS:
        vals = SYNTH_PAIRED[(a_key, b_key)]
        core.append(_paired_row("ALL", a_key, b_key, 132, 34, 3, 10000, *vals))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([PAIRED_HEADER] + rows) + "\n"


def _make_seeds_csv():
    return (
        SEEDS_HEADER + "\n"
        "ALL,plain08,ft,42,132,34,0.400000,0.840000\n"
        "ALL,plain24,ft,42,132,34,0.380000,0.865000\n"
    )


def _write_manifest(in_dir, file_bytes_map):
    lines = []
    for fname in PD.MANIFEST_FILES:
        digest = hashlib.sha256(file_bytes_map[fname]).hexdigest()
        lines.append("%s  %s" % (digest, fname))
    manifest_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    (in_dir / PD.CHECKSUMS_FILENAME).write_bytes(manifest_bytes)
    return manifest_bytes


def _write_input_dir(
    in_dir,
    summary_text=None,
    cells_text=None,
    paired_text=None,
    seeds_text=None,
    newline="\n",
):
    in_dir.mkdir(parents=True, exist_ok=True)
    texts = {
        "cells.csv": _make_cells_csv() if cells_text is None else cells_text,
        "paired.csv": _make_paired_csv() if paired_text is None else paired_text,
        "seeds.csv": _make_seeds_csv() if seeds_text is None else seeds_text,
        "summary.csv": _make_summary_csv() if summary_text is None else summary_text,
    }
    raw_map = {}
    for fname, text in texts.items():
        raw = text.replace("\n", newline).encode("utf-8")
        (in_dir / fname).write_bytes(raw)
        raw_map[fname] = raw
    _write_manifest(in_dir, raw_map)
    return raw_map


class TestChecksumsAndFileSafety(unittest.TestCase):
    def test_valid_manifest_and_directory_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing directory
            with self.assertRaises(FileNotFoundError) as ctx_miss:
                PD.verify_and_read_inputs(tmp_path / "missing_dir")
            self.assertNotIn(tmp, str(ctx_miss.exception))

            # Regular file passed as directory
            file_as_dir = tmp_path / "not_a_dir.txt"
            file_as_dir.write_text("dummy\n", encoding="utf-8")
            with self.assertRaises(NotADirectoryError) as ctx_file:
                PD.verify_and_read_inputs(file_as_dir)
            self.assertNotIn(tmp, str(ctx_file.exception))

            # Valid input directory
            in_dir = tmp_path / "valid_in"
            s_text = _make_summary_csv(scrambled=True, include_extra=True)
            c_text = _make_cells_csv(scrambled=True, include_extra=True)
            p_text = _make_paired_csv(scrambled=True, include_extra=True)
            _write_input_dir(in_dir, summary_text=s_text, cells_text=c_text, paired_text=p_text)
            got_s, got_c, got_p = PD.verify_and_read_inputs(in_dir)
            self.assertEqual(got_s, s_text)
            self.assertEqual(got_c, c_text)
            self.assertEqual(got_p, p_text)

    def test_missing_directory_as_file_and_symlink_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing checksums.sha256 and each of the 4 CSVs (including seeds.csv)
            for drop_name in (PD.CHECKSUMS_FILENAME,) + PD.MANIFEST_FILES:
                d = tmp_path / ("missing_" + drop_name)
                _write_input_dir(d)
                (d / drop_name).unlink()
                with self.assertRaises(FileNotFoundError) as ctx:
                    PD.verify_and_read_inputs(d)
                self.assertNotIn(tmp, str(ctx.exception))

            # Directory-as-file for checksums.sha256 and all 4 CSVs
            for dir_name in (PD.CHECKSUMS_FILENAME,) + PD.MANIFEST_FILES:
                d = tmp_path / ("dir_as_" + dir_name)
                _write_input_dir(d)
                (d / dir_name).unlink()
                (d / dir_name).mkdir()
                with self.assertRaises(IsADirectoryError) as ctx:
                    PD.verify_and_read_inputs(d)
                self.assertNotIn(tmp, str(ctx.exception))

            # Symlink-as-file (valid and broken) rejected when OS supports symlinks
            ext_target = tmp_path / "outside.csv"
            ext_target.write_bytes(b"external\n")
            missing_target = tmp_path / "does_not_exist.csv"
            for link_name in (PD.CHECKSUMS_FILENAME, "summary.csv", "cells.csv", "paired.csv", "seeds.csv"):
                d = tmp_path / ("sym_" + link_name)
                _write_input_dir(d)
                (d / link_name).unlink()
                try:
                    os.symlink(str(ext_target), str(d / link_name))
                except (OSError, NotImplementedError):
                    break
                with self.assertRaises(ValueError) as ctx_sym:
                    PD.verify_and_read_inputs(d)
                self.assertIn("Symlink", str(ctx_sym.exception))
                self.assertNotIn(tmp, str(ctx_sym.exception))

                d_broken = tmp_path / ("broken_sym_" + link_name)
                _write_input_dir(d_broken)
                (d_broken / link_name).unlink()
                os.symlink(str(missing_target), str(d_broken / link_name))
                with self.assertRaises(ValueError) as ctx_bsym:
                    PD.verify_and_read_inputs(d_broken)
                self.assertIn("Symlink", str(ctx_bsym.exception))
                self.assertNotIn(tmp, str(ctx_bsym.exception))

    def test_strict_checksums_manifest_format_and_tamper_detection(self):
        valid_hex = "a" * 64
        valid_lines = ["%s  %s" % (valid_hex, fn) for fn in PD.MANIFEST_FILES]

        # Valid with or without final newline
        parsed_nl = PD.parse_checksums_manifest("\n".join(valid_lines) + "\n")
        self.assertEqual(list(parsed_nl.keys()), list(PD.MANIFEST_FILES))
        parsed_no_nl = PD.parse_checksums_manifest("\n".join(valid_lines))
        self.assertEqual(parsed_no_nl, parsed_nl)

        bad_manifests = [
            "",
            "\n",
            "\n".join(valid_lines[:3]) + "\n",
            "\n".join(valid_lines + ["%s  extra.csv" % valid_hex]) + "\n",
            "\n".join(valid_lines) + "\n\n",
            valid_lines[0] + "\n\n" + "\n".join(valid_lines[1:]) + "\n",
            "\r\n".join(valid_lines) + "\r\n",
            # Uppercase hex
            "\n".join(["%s  %s" % ("A" * 64, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            # Short / long hex
            "\n".join(["%s  %s" % ("a" * 63, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            "\n".join(["%s  %s" % ("a" * 65, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            # Wrong separators: single space, three spaces, tab, binary star
            "\n".join(["%s %s" % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            "\n".join(["%s   %s" % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            "\n".join(["%s\t%s" % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            "\n".join(["%s *%s" % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            "\n".join(["%s  *%s" % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            # Path prefixes and trailing whitespace
            "\n".join(["%s  ./%s" % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            "\n".join(["%s  sub/%s" % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            "\n".join(["%s  %s " % (valid_hex, PD.MANIFEST_FILES[0])] + valid_lines[1:]) + "\n",
            # Swapped order
            "\n".join([valid_lines[1], valid_lines[0], valid_lines[2], valid_lines[3]]) + "\n",
            # Duplicate filename
            "\n".join([valid_lines[0], valid_lines[0], valid_lines[2], valid_lines[3]]) + "\n",
        ]
        for bad in bad_manifests:
            with self.assertRaises(ValueError):
                PD.parse_checksums_manifest(bad)

        # Single-byte tamper, CRLF tamper, and invalid UTF-8 detection
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "tamper_in"
            _write_input_dir(in_dir)

            for fname in PD.MANIFEST_FILES:
                fpath = in_dir / fname
                orig = fpath.read_bytes()
                try:
                    fpath.write_bytes(orig + b" ")
                    with self.assertRaises(ValueError) as ctx_b:
                        PD.verify_and_read_inputs(in_dir)
                    self.assertNotIn(tmp, str(ctx_b.exception))

                    fpath.write_bytes(orig.replace(b"\n", b"\r\n"))
                    with self.assertRaises(ValueError) as ctx_cr:
                        PD.verify_and_read_inputs(in_dir)
                    self.assertNotIn(tmp, str(ctx_cr.exception))
                finally:
                    fpath.write_bytes(orig)

            # Invalid UTF-8 in checksums.sha256
            bad_m = tmp_path / "bad_utf8_manifest"
            _write_input_dir(bad_m)
            (bad_m / PD.CHECKSUMS_FILENAME).write_bytes(b"\xff\xfe\x80\x81")
            with self.assertRaises(ValueError) as ctx_um:
                PD.verify_and_read_inputs(bad_m)
            self.assertIn("Invalid UTF-8", str(ctx_um.exception))
            self.assertNotIn(tmp, str(ctx_um.exception))

            # Invalid UTF-8 in each of the 3 used CSVs (with matching SHA-256)
            bad_bytes = b"\xff\xfe\x80\x81"
            for fname in ("summary.csv", "cells.csv", "paired.csv"):
                d = tmp_path / ("bad_utf8_" + fname)
                raw_map = _write_input_dir(d)
                (d / fname).write_bytes(bad_bytes)
                raw_map[fname] = bad_bytes
                _write_manifest(d, raw_map)
                with self.assertRaises(ValueError) as ctx_u:
                    PD.verify_and_read_inputs(d)
                self.assertIn("Invalid UTF-8", str(ctx_u.exception))
                self.assertNotIn(tmp, str(ctx_u.exception))


class TestParsingAndCrossTableValidation(unittest.TestCase):
    def test_summary_parsing_and_strict_validation(self):
        parsed = PD.parse_summary_csv(_make_summary_csv(scrambled=True, include_extra=True))
        expected_keys = [(spec[0], spec[1]) for spec in PD.SUMMARY_SPECS]
        self.assertEqual(list(parsed.keys()), expected_keys)
        for key in expected_keys:
            exp_r, exp_rmse = SYNTH_SUMMARY[key]
            self.assertAlmostEqual(parsed[key]["r"], exp_r, places=6)
            self.assertAlmostEqual(parsed[key]["rmse"], exp_rmse, places=6)
            self.assertNotAlmostEqual(parsed[key]["r"], SENTINEL_R, places=3)
            self.assertNotAlmostEqual(parsed[key]["rmse"], SENTINEL_RMSE, places=3)

        base = _make_summary_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate and missing rows
        with self.assertRaises(ValueError):
            PD.parse_summary_csv("\n".join(lines + [lines[1]]) + "\n")
        with self.assertRaises(ValueError):
            PD.parse_summary_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Wrong cells (!= 132) and n_years (!= 34) and bad strict uints
        for col_idx, bad_val in (
            (3, "128"), (3, "0132"), (3, "132.0"), (3, "+132"), (3, "-132"),
            (4, "23"), (4, "034"), (4, "34.0"), (4, "abc"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PD.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad floats: r, rmse, bias, sd_ratio
        for bad_r in ("1.05", "-1.05", "nan", "inf", "-inf", "", "abc"):
            parts = lines[1].split(",")
            parts[5] = bad_r
            with self.assertRaises(ValueError):
                PD.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")
        for bad_rmse in ("-0.001", "nan", "inf", "-inf", "", "abc"):
            parts = lines[1].split(",")
            parts[6] = bad_rmse
            with self.assertRaises(ValueError):
                PD.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")
        for col_idx in (7, 8):
            for bad_f in ("nan", "inf", "-inf", ""):
                parts = lines[1].split(",")
                parts[col_idx] = bad_f
                with self.assertRaises(ValueError):
                    PD.parse_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")
        parts_neg_sd = lines[1].split(",")
        parts_neg_sd[8] = "-0.01"
        with self.assertRaises(ValueError):
            PD.parse_summary_csv("\n".join([lines[0], ",".join(parts_neg_sd)] + lines[2:]) + "\n")

        # Header & row-width errors (missing, extra, reordered, duplicate, empty)
        with self.assertRaises(ValueError):
            PD.parse_summary_csv("")
        with self.assertRaises(ValueError):
            PD.parse_summary_csv(lines[0] + ",extra\n" + lines[1] + ",0\n")
        reordered = list(PD.SUMMARY_HEADER)
        reordered[0], reordered[1] = reordered[1], reordered[0]
        with self.assertRaises(ValueError):
            PD.parse_summary_csv(",".join(reordered) + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PD.parse_summary_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PD.parse_summary_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")

    def test_cells_parsing_axis_alignment_and_strict_validation(self):
        parsed = PD.parse_cells_csv(_make_cells_csv(scrambled=True, include_extra=True))
        diff = parsed["diff"]
        self.assertEqual(len(diff), 12)
        for mi, month in enumerate(PD.MONTHS):
            self.assertEqual(len(diff[mi]), 11)
            for li, lead in enumerate(PD.LEADS):
                exp_diff = SYNTH_CELLS_P08[(lead, month)][1] - SYNTH_CELLS_P24[(lead, month)][1]
                self.assertAlmostEqual(diff[mi][li], exp_diff, places=6)

        base = _make_cells_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate and missing cell
        with self.assertRaises(ValueError):
            PD.parse_cells_csv("\n".join(lines + [lines[1]]) + "\n")
        with self.assertRaises(ValueError):
            PD.parse_cells_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Out-of-range lead (12, 24) and month (0, 13) for target model
        for col_idx, bad_val in ((0, "12"), (0, "24"), (0, "013"), (1, "0"), (1, "13"), (1, "01")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PD.parse_cells_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Season-month alignment mismatch (wrong axis)
        parts_bad_season = lines[1].split(",")
        parts_bad_season[2] = "DJF"  # line 1 is month=1 (JFM)
        with self.assertRaises(ValueError):
            PD.parse_cells_csv("\n".join([lines[0], ",".join(parts_bad_season)] + lines[2:]) + "\n")

        # Wrong n_years, non-finite / invalid floats, and negative sd_ratio
        for col_idx, bad_val in (
            (5, "33"), (6, "1.1"), (6, "nan"), (6, ""),
            (7, "-0.01"), (7, "inf"), (8, "nan"), (9, "-inf"), (9, "-0.01"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PD.parse_cells_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad header & row width
        reordered = list(PD.CELLS_HEADER)
        reordered[0], reordered[1] = reordered[1], reordered[0]
        with self.assertRaises(ValueError):
            PD.parse_cells_csv(",".join(reordered) + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PD.parse_cells_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")

    def test_paired_parsing_and_strict_validation(self):
        parsed = PD.parse_paired_csv(_make_paired_csv(scrambled=True, include_extra=True))
        expected_keys = [(a_k, b_k) for a_k, b_k, _lbl in PD.CONTRAST_SPECS]
        self.assertEqual(list(parsed.keys()), expected_keys)
        for key in expected_keys:
            exp_d, exp_rl, exp_rh, exp_sl, exp_sh = SYNTH_PAIRED[key]
            got = parsed[key]
            self.assertAlmostEqual(got["delta_rmse"], exp_d, places=6)
            self.assertAlmostEqual(got["rmse_low"], exp_rl, places=6)
            self.assertAlmostEqual(got["rmse_high"], exp_rh, places=6)
            self.assertAlmostEqual(got["sim_low"], exp_sl, places=6)
            self.assertAlmostEqual(got["sim_high"], exp_sh, places=6)

        base = _make_paired_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate and missing contrast
        with self.assertRaises(ValueError):
            PD.parse_paired_csv("\n".join(lines + [lines[1]]) + "\n")
        with self.assertRaises(ValueError):
            PD.parse_paired_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Reversed (b, a) pair fails missing-key validation
        parts_rev = lines[1].split(",")
        parts_rev[1], parts_rev[2] = parts_rev[2], parts_rev[1]
        with self.assertRaises(ValueError):
            PD.parse_paired_csv("\n".join([lines[0], ",".join(parts_rev)] + lines[2:]) + "\n")

        # Wrong cells, n_years, block_years, draws
        for col_idx, bad_val in (
            (3, "128"), (4, "33"), (5, "2"), (6, "5000"),
            (3, "0132"), (5, "+3"), (6, "10000.0"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PD.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Non-finite floats on RMSE contrast columns
        for col_idx in (7, 8, 9, 10, 11):
            for bad_f in ("nan", "inf", "-inf", "", "abc"):
                parts = lines[1].split(",")
                parts[col_idx] = bad_f
                with self.assertRaises(ValueError):
                    PD.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Interval ordering violations:
        # 7=delta_rmse, 8=rmse_low, 9=rmse_high, 10=sim_low, 11=sim_high
        d0 = SYNTH_PAIRED[("plain08", "plain24")][0]
        ordering_violations = [
            (10, "%.6f" % (d0 - 0.005)),  # sim_low > rmse_low
            (8, "%.6f" % (d0 + 0.005)),   # rmse_low > delta_rmse
            (9, "%.6f" % (d0 - 0.005)),   # delta_rmse > rmse_high
            (11, "%.6f" % (d0 + 0.005)),  # rmse_high > sim_high
        ]
        for col_idx, bad_bound in ordering_violations:
            parts = lines[1].split(",")
            parts[col_idx] = bad_bound
            with self.assertRaises(ValueError):
                PD.parse_paired_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Header & row width errors
        reordered = list(PD.PAIRED_HEADER)
        reordered[1], reordered[2] = reordered[2], reordered[1]
        with self.assertRaises(ValueError):
            PD.parse_paired_csv(",".join(reordered) + "\n" + lines[1] + "\n")
        with self.assertRaises(ValueError):
            PD.parse_paired_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")

    def test_cross_table_consistency_and_direction_checks(self):
        summary = PD.parse_summary_csv(_make_summary_csv(scrambled=True, include_extra=True))
        cells = PD.parse_cells_csv(_make_cells_csv(scrambled=True, include_extra=True))
        paired = PD.parse_paired_csv(_make_paired_csv(scrambled=True, include_extra=True))
        PD.validate_cross_table_consistency(summary, cells, paired)

        # Mismatched cells vs summary for plain08
        bad_cells_a = copy.deepcopy(cells)
        bad_cells_a["mean_rmse_a"] = float(bad_cells_a["mean_rmse_a"]) + 0.005
        with self.assertRaises(ValueError):
            PD.validate_cross_table_consistency(summary, bad_cells_a, paired)

        # Mismatched cells vs summary for plain24 RMSE
        bad_cells_b = copy.deepcopy(cells)
        bad_cells_b["mean_rmse_b"] = float(bad_cells_b["mean_rmse_b"]) - 0.005
        with self.assertRaises(ValueError):
            PD.validate_cross_table_consistency(summary, bad_cells_b, paired)

        # Mismatched cells vs summary for plain08 and plain24 mean r
        bad_cells_ra = copy.deepcopy(cells)
        bad_cells_ra["mean_r_a"] = float(bad_cells_ra["mean_r_a"]) + 0.005
        with self.assertRaises(ValueError):
            PD.validate_cross_table_consistency(summary, bad_cells_ra, paired)

        bad_cells_rb = copy.deepcopy(cells)
        bad_cells_rb["mean_r_b"] = float(bad_cells_rb["mean_r_b"]) - 0.005
        with self.assertRaises(ValueError):
            PD.validate_cross_table_consistency(summary, bad_cells_rb, paired)

        # Inverted heatmap sign (plain24 - plain08 instead of plain08 - plain24)
        bad_cells_sign = copy.deepcopy(cells)
        bad_cells_sign["mean_diff"] = -float(bad_cells_sign["mean_diff"])
        with self.assertRaises(ValueError):
            PD.validate_cross_table_consistency(summary, bad_cells_sign, paired)

        # Flipped sign on any of the 5 paired contrasts (including interaction)
        for key in paired:
            bad_paired = copy.deepcopy(paired)
            bad_paired[key]["delta_rmse"] = -bad_paired[key]["delta_rmse"]
            with self.assertRaises(ValueError):
                PD.validate_cross_table_consistency(summary, cells, bad_paired)

        # End-to-end load_verified_data on valid synthetic directory
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "consistent_in"
            _write_input_dir(
                in_dir,
                summary_text=_make_summary_csv(scrambled=True, include_extra=True),
                cells_text=_make_cells_csv(scrambled=True, include_extra=True),
                paired_text=_make_paired_csv(scrambled=True, include_extra=True),
            )
            loaded = PD.load_verified_data(in_dir)
            self.assertEqual(set(loaded.keys()), {"summary", "cells", "paired"})


class TestSafetyAndStaticHygiene(unittest.TestCase):
    def test_cli_defaults_and_no_bypass_flags(self):
        args = PD.parse_args(["--out", "fresh_dir"])
        self.assertEqual(args.input, Path("results/nino34/duration"))
        self.assertEqual(args.out, Path("fresh_dir"))

        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_req:
                PD.parse_args([])
            self.assertEqual(ctx_req.exception.code, 2)

        for flag in ("--force", "--overwrite", "--skip-sha256", "--no-verify"):
            with mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    PD.parse_args(["--out", "new_dir", flag])
                self.assertEqual(ctx.exception.code, 2)

    def test_non_overwrite_and_cli_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            _write_input_dir(in_dir)

            existing_dir = tmp_path / "existing_out"
            existing_dir.mkdir()
            sentinel = existing_dir / PD.OUT_FILENAME
            sentinel.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                PD.write_png(existing_dir, b"new-bytes")
            self.assertEqual(sentinel.read_bytes(), b"keep-me")

            err_dir = io.StringIO()
            with mock.patch("sys.stderr", err_dir):
                rc_dir = PD.main(["--input", str(in_dir), "--out", str(existing_dir)])
            self.assertEqual(rc_dir, 2)
            self.assertEqual(sentinel.read_bytes(), b"keep-me")
            self.assertNotIn(tmp, err_dir.getvalue())

            existing_file = tmp_path / "existing_file"
            existing_file.write_bytes(b"keep-file")
            with self.assertRaises(FileExistsError):
                PD.write_png(existing_file, b"new-bytes")
            self.assertEqual(existing_file.read_bytes(), b"keep-file")

            err_file = io.StringIO()
            with mock.patch("sys.stderr", err_file):
                rc_file = PD.main(["--input", str(in_dir), "--out", str(existing_file)])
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
                    PD.write_png(broken_link, b"new-bytes")
                err_link = io.StringIO()
                with mock.patch("sys.stderr", err_link):
                    rc_link = PD.main(["--input", str(in_dir), "--out", str(broken_link)])
                self.assertEqual(rc_link, 2)
                self.assertNotIn(tmp, err_link.getvalue())

            # Tampered input must fail without creating --out
            (in_dir / "seeds.csv").write_bytes(b"tampered\n")
            brand_new = tmp_path / "never_created"
            err_sha = io.StringIO()
            with mock.patch("sys.stderr", err_sha):
                rc_sha = PD.main(["--input", str(in_dir), "--out", str(brand_new)])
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
                    PD.write_png(nested_out, b"\x89PNG\r\n\x1a\npartial-payload")
            self.assertFalse((nested_out / PD.OUT_FILENAME).exists())
            self.assertFalse(nested_out.exists())
            self.assertFalse(nested_out.parent.exists())
            self.assertTrue(Path(tmp).exists())

            cli_out = Path(tmp) / "cli_parent" / "cli_out"
            err = io.StringIO()
            with mock.patch.object(PD, "load_verified_data", return_value={}), \
                    mock.patch.object(PD, "build_figure", return_value=object()), \
                    mock.patch.object(PD, "render_png_bytes", return_value=b"\x89PNG\r\n\x1a\npayload"), \
                    mock.patch("builtins.open", side_effect=_failing_open), \
                    mock.patch("sys.stderr", err):
                rc = PD.main(["--input", str(Path(tmp) / "unused_dir"), "--out", str(cli_out)])
            self.assertEqual(rc, 2)
            self.assertFalse((cli_out / PD.OUT_FILENAME).exists())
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

        # Top-level imports must be stdlib-only (no top-level numpy or matplotlib)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertNotIn(root_mod, ("numpy", "matplotlib"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                self.assertNotIn(root_mod, ("numpy", "matplotlib"))

        # Python 3.9 compatibility: no Match statements, no PEP 604 | unions in annotations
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
        summary = PD.parse_summary_csv(_make_summary_csv(scrambled=True, include_extra=True))
        cells = PD.parse_cells_csv(_make_cells_csv(scrambled=True, include_extra=True))
        paired = PD.parse_paired_csv(_make_paired_csv(scrambled=True, include_extra=True))
        PD.validate_cross_table_consistency(summary, cells, paired)
        return {"summary": summary, "cells": cells, "paired": paired}

    def test_panels_values_styles_heatmap_direction_and_contrasts(self):
        data = self._build_synthetic_data()
        fig = PD.build_figure(data)
        fig.canvas.draw()

        self.assertEqual(len(fig.axes), 5)  # ax_a, ax_b, ax_c, cax, ax_d
        fig_w, fig_h = fig.get_size_inches()
        self.assertAlmostEqual(fig_w, PD.FIG_SIZE[0], places=6)
        self.assertAlmostEqual(fig_h, PD.FIG_SIZE[1], places=6)
        self.assertEqual(fig.get_dpi(), PD.FIG_DPI)
        self.assertGreaterEqual(fig.get_dpi(), 300)

        ax_a, ax_b, ax_c, cax, ax_d = fig.axes

        # Panels (a) and (b): exact 6-row order, exact values, identical colors/markers, 3-decimal labels
        expected_labels = [
            "FNO 24 epochs",
            "FNO 24 + dropout",
            "FNO 8 epochs",
            "FNO 8 + dropout",
            "Shared + XRO (50 steps)",
            "Ham archived CNN",
        ]
        self.assertEqual([t.get_text() for t in ax_a.get_yticklabels()], expected_labels)
        self.assertEqual([t.get_text() for t in ax_b.get_yticklabels() if t.get_visible() and t.get_text()], [])

        for ax in (ax_a, ax_b):
            self.assertGreater(ax.get_ylim()[0], ax.get_ylim()[1])
            div_lines = [ln for ln in ax.lines if ln.get_label() == "_group_divider"]
            self.assertEqual(len(div_lines), 1)
            self.assertEqual(div_lines[0].get_linestyle(), ":")
            self.assertEqual([float(y) for y in div_lines[0].get_ydata()], [3.5, 3.5])

        by_lbl_a = {ln.get_label(): ln for ln in ax_a.lines if not ln.get_label().startswith("_")}
        by_lbl_b = {ln.get_label(): ln for ln in ax_b.lines if not ln.get_label().startswith("_")}
        self.assertEqual(list(by_lbl_a.keys()), expected_labels)
        self.assertEqual(list(by_lbl_b.keys()), expected_labels)

        seen_colors = set()
        seen_markers = set()
        for idx, (method, stage, label, color, marker, _ms) in enumerate(PD.SUMMARY_SPECS):
            ln_a = by_lbl_a[label]
            ln_b = by_lbl_b[label]
            self.assertEqual(ln_a.get_color(), color)
            self.assertEqual(ln_b.get_color(), color)
            self.assertEqual(ln_a.get_marker(), marker)
            self.assertEqual(ln_b.get_marker(), marker)
            seen_colors.add(color)
            seen_markers.add(marker)

            exp_rmse = data["summary"][(method, stage)]["rmse"]
            exp_r = data["summary"][(method, stage)]["r"]
            self.assertAlmostEqual(float(ln_a.get_xdata()[0]), exp_rmse, places=6)
            self.assertAlmostEqual(float(ln_a.get_ydata()[0]), float(idx), places=6)
            self.assertAlmostEqual(float(ln_b.get_xdata()[0]), exp_r, places=6)
            self.assertAlmostEqual(float(ln_b.get_ydata()[0]), float(idx), places=6)
            self.assertNotAlmostEqual(float(ln_a.get_xdata()[0]), SENTINEL_RMSE, places=3)
            self.assertNotAlmostEqual(float(ln_b.get_xdata()[0]), SENTINEL_R, places=3)

            self.assertEqual(ax_a.texts[idx].get_text(), "%.3f" % exp_rmse)
            self.assertEqual(ax_b.texts[idx].get_text(), "%.3f" % exp_r)
            self.assertEqual(ax_a.texts[idx].get_ha(), "right")
            self.assertEqual(ax_b.texts[idx].get_ha(), "right")
        self.assertEqual(len(seen_colors), 6)
        self.assertEqual(len(seen_markers), 6)

        # Near-zero negative value normalizes to "0.000" (never "-0.000")
        neg_zero_data = copy.deepcopy(data)
        neg_zero_data["summary"][("ham", "ref")]["r"] = -0.0001
        fig_nz = PD.build_figure(neg_zero_data)
        fig_nz.canvas.draw()
        self.assertEqual(fig_nz.axes[1].texts[5].get_text(), "0.000")

        # Panel (c): heatmap shape, orientation, exact sign, symmetric zero-centered diverging colormap
        import numpy as np

        self.assertEqual(len(ax_c.images), 1)
        im = ax_c.images[0]
        self.assertEqual(im.origin, "upper")
        self.assertGreater(ax_c.get_ylim()[0], ax_c.get_ylim()[1])
        arr = np.asarray(im.get_array(), dtype=float)
        self.assertEqual(arr.shape, (12, 11))
        for mi, month in enumerate(PD.MONTHS):
            for li, lead in enumerate(PD.LEADS):
                exp_diff = SYNTH_CELLS_P08[(lead, month)][1] - SYNTH_CELLS_P24[(lead, month)][1]
                self.assertAlmostEqual(float(arr[mi, li]), exp_diff, places=6)
        self.assertEqual([t.get_text() for t in ax_c.get_xticklabels()], [str(L) for L in PD.LEADS])
        self.assertEqual([t.get_text() for t in ax_c.get_yticklabels()], list(PD.SEASONS))

        vmin, vmax = im.get_clim()
        self.assertLess(vmin, 0.0)
        self.assertGreater(vmax, 0.0)
        self.assertAlmostEqual(vmin, -vmax, places=12)
        self.assertGreaterEqual(vmax, float(np.max(np.abs(arr))) - 1e-12)

        # Verify blue=negative (better for 8 epochs), white=zero, red=positive (worse)
        neg_rgba = im.cmap(0.0)
        mid_rgba = im.cmap(0.5)
        pos_rgba = im.cmap(1.0)
        self.assertGreater(neg_rgba[2], neg_rgba[0])
        self.assertGreater(mid_rgba[0], 0.95)
        self.assertGreater(mid_rgba[1], 0.95)
        self.assertGreater(mid_rgba[2], 0.95)
        self.assertGreater(pos_rgba[0], pos_rgba[2])

        cb_ticks = [float(t) for t in cax.get_yticks()]
        self.assertTrue(any(abs(t) < 1e-12 for t in cb_ticks))
        self.assertAlmostEqual(cb_ticks[0], -cb_ticks[-1], places=12)

        # Degenerate all-zero heatmap edge case still produces symmetric norm
        zero_data = copy.deepcopy(data)
        zero_data["cells"]["diff"] = [[0.0 for _ in PD.LEADS] for _ in PD.MONTHS]
        fig_z = PD.build_figure(zero_data)
        fig_z.canvas.draw()
        im_z = fig_z.axes[2].images[0]
        vmin_z, vmax_z = im_z.get_clim()
        self.assertLess(vmin_z, 0.0)
        self.assertAlmostEqual(vmin_z, -vmax_z, places=12)

        # Panel (d): 5 contrasts, zero line, thick pointwise vs thin simultaneous bars
        self.assertGreater(ax_d.get_ylim()[0], ax_d.get_ylim()[1])
        self.assertLess(ax_d.get_xlim()[0], 0.0)
        self.assertGreater(ax_d.get_xlim()[1], 0.0)
        self.assertEqual(
            [t.get_text() for t in ax_d.get_yticklabels()],
            [
                "8 \u2212 24 epochs",
                "Dropout \u2212 none (24)",
                "Dropout \u2212 none (8)",
                "8 \u2212 24 (dropout)",
                "Interaction (8 \u2212 24)",
            ],
        )
        by_lbl_d = {ln.get_label(): ln for ln in ax_d.lines}
        zero_ln = by_lbl_d["_zero_line"]
        self.assertEqual(zero_ln.get_linestyle(), "--")
        self.assertEqual([float(x) for x in zero_ln.get_xdata()], [0.0, 0.0])
        div_d = by_lbl_d["_interaction_divider"]
        self.assertEqual(div_d.get_linestyle(), ":")
        self.assertEqual([float(y) for y in div_d.get_ydata()], [3.5, 3.5])

        for idx, (a_key, b_key, _lbl) in enumerate(PD.CONTRAST_SPECS):
            entry = data["paired"][(a_key, b_key)]
            sim_ln = by_lbl_d["_sim_%d" % idx]
            pw_ln = by_lbl_d["_pw_%d" % idx]
            pt_ln = by_lbl_d["_pt_%d" % idx]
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

        # Edge cases for panel (d): all-negative and all-positive contrasts still span 0.0
        for shift in (-0.11, 0.12):
            shifted = copy.deepcopy(data)
            for key in shifted["paired"]:
                shifted["paired"][key] = {
                    "delta_rmse": shift,
                    "rmse_low": shift - 0.015,
                    "rmse_high": shift + 0.015,
                    "sim_low": shift - 0.025,
                    "sim_high": shift + 0.025,
                }
            fig_s = PD.build_figure(shifted)
            fig_s.canvas.draw()
            ax_ds = fig_s.axes[4]
            self.assertLess(ax_ds.get_xlim()[0], 0.0)
            self.assertGreater(ax_ds.get_xlim()[1], 0.0)
            self.assertLessEqual(ax_ds.get_xlim()[0], shift - 0.025)
            self.assertGreaterEqual(ax_ds.get_xlim()[1], shift + 0.025)

    def test_text_hygiene_footnote_and_bounding_boxes(self):
        fig = PD.build_figure(self._build_synthetic_data())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox

        ax_a, ax_b, ax_c, cax, ax_d = fig.axes
        panel_axes = (ax_a, ax_b, ax_c, ax_d)
        all_axes = (ax_a, ax_b, ax_c, cax, ax_d)

        # Suptitle and footnote checks
        self.assertEqual(len(fig.texts), 2)
        suptitle_artist, foot_artist = fig.texts[0], fig.texts[1]
        self.assertEqual(
            suptitle_artist.get_text(),
            "Pretraining and regularization in long-lead Ni\u00f1o3.4 forecasts",
        )
        foot_txt = foot_artist.get_text()
        self.assertIn("GODAS 1984\u20132017", foot_txt)
        self.assertIn("132 lead\u2013season cells", foot_txt)
        self.assertIn("3 seeds", foot_txt)
        self.assertIn("10 fine-tuning epochs", foot_txt)
        self.assertIn("Shared + XRO", foot_txt)
        self.assertIn("Ham CNN", foot_txt)
        self.assertIn("pointwise and 16-contrast simultaneous 95% intervals (132-cell scope)", foot_txt)
        self.assertIn("Interaction is dropout effect at 8 minus 24 epochs", foot_txt)
        self.assertNotIn("all families", foot_txt.lower())
        self.assertNotIn("all scopes", foot_txt.lower())

        # Collect titles
        expected_titles = [
            "(a) Mean RMSE across 132 cells\nLeads 13\u201323 months, lower is better",
            "(b) Mean correlation across 132 cells\nLeads 13\u201323 months, higher is better",
            "(c) Cell-level RMSE difference\n8 minus 24 epochs (blue favors 8 epochs)",
            "(d) Paired \u0394RMSE contrasts\nNegative favors 8 epochs or dropout",
        ]
        title_artists = []
        for ax, exp_title in zip(panel_axes, expected_titles):
            found = [
                cand for cand in (getattr(ax, "_left_title", None), ax.title, getattr(ax, "_right_title", None))
                if cand is not None and cand.get_text().strip()
            ]
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].get_text(), exp_title)
            title_artists.append(found[0])

        # Pure English, zero semicolons, zero leaked internal identifiers across EVERY visible text artist
        all_text_artists = list(fig.texts) + list(title_artists)
        for ax in all_axes:
            all_text_artists.extend([ax.xaxis.label, ax.yaxis.label])
            all_text_artists.extend(ax.texts)
            all_text_artists.extend(
                [lbl for lbl in ax.get_xticklabels() if lbl.get_visible() and lbl.get_text().strip()]
            )
            all_text_artists.extend(
                [lbl for lbl in ax.get_yticklabels() if lbl.get_visible() and lbl.get_text().strip()]
            )

        forbidden_internal = (
            "plain24", "plain08", "drop24", "drop08", "xro_early", "ham",
            "ft", "pre", "ref", "ALL", "OTHER128", "NEW84", "MATCH48",
            "sim_low", "sim_high", "rmse_low", "rmse_high", "delta_rmse",
            "n_years", "block_years", "godas", "sd_ratio",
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

        # Rendered bounding boxes
        ax_boxes = [ax.get_window_extent(renderer) for ax in all_axes]
        panel_boxes = [ax.get_window_extent(renderer) for ax in panel_axes]
        suptitle_box = suptitle_artist.get_window_extent(renderer)
        foot_box = foot_artist.get_window_extent(renderer)
        title_boxes = [t.get_window_extent(renderer) for t in title_artists]
        ann_a_boxes = [t.get_window_extent(renderer) for t in ax_a.texts]
        ann_b_boxes = [t.get_window_extent(renderer) for t in ax_b.texts]
        ann_boxes = ann_a_boxes + ann_b_boxes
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
        for ax, min_nx, min_ny in (
            (ax_a, 2, 6),
            (ax_b, 2, 0),
            (ax_c, 11, 12),
            (cax, 0, 5),
            (ax_d, 2, 5),
        ):
            vis_x = [
                lbl.get_window_extent(renderer)
                for lbl in ax.get_xticklabels()
                if lbl.get_visible() and lbl.get_text().strip()
            ]
            vis_x.sort(key=lambda b: b.x0)
            self.assertGreaterEqual(len(vis_x), min_nx)
            for prev, curr in zip(vis_x, vis_x[1:]):
                self.assertLess(prev.x1, curr.x0)
            tick_boxes.extend(vis_x)

            vis_y = [
                lbl.get_window_extent(renderer)
                for lbl in ax.get_yticklabels()
                if lbl.get_visible() and lbl.get_text().strip()
            ]
            vis_y.sort(key=lambda b: b.y0)
            self.assertGreaterEqual(len(vis_y), min_ny)
            for prev, curr in zip(vis_y, vis_y[1:]):
                self.assertLess(prev.y1, curr.y0)
            tick_boxes.extend(vis_y)

        # Nothing clipped outside figure bounds
        all_checked = (
            ax_boxes + [suptitle_box, foot_box]
            + title_boxes + ann_boxes + xlabel_boxes + ylabel_boxes + tick_boxes
        )
        for box in all_checked:
            self.assertGreaterEqual(box.x0, fig_box.x0 - 1.0)
            self.assertLessEqual(box.x1, fig_box.x1 + 1.0)
            self.assertGreaterEqual(box.y0, fig_box.y0 - 1.0)
            self.assertLessEqual(box.y1, fig_box.y1 + 1.0)

        # Every panel title fits within its own panel width
        for tb, pb in zip(title_boxes, panel_boxes):
            self.assertLessEqual(tb.x1, pb.x1 + 1.0)

        # Clean horizontal clearance: (a) annotations vs (b), and colorbar vs (d) y-tick labels
        ax_b_box = ax_b.get_window_extent(renderer)
        for ab in ann_a_boxes:
            self.assertLess(ab.x1, ax_b_box.x0 - 15.0)
        cb_lbl_box = cax.yaxis.label.get_window_extent(renderer)
        d_y_boxes = [
            lbl.get_window_extent(renderer)
            for lbl in ax_d.get_yticklabels()
            if lbl.get_visible() and lbl.get_text().strip()
        ]
        for dyb in d_y_boxes:
            self.assertGreater(dyb.x0, cb_lbl_box.x1 + 10.0)

        # Zero overlap across all elements
        for other in ax_boxes + title_boxes + ann_boxes + tick_boxes + xlabel_boxes + ylabel_boxes + [foot_box]:
            self.assertFalse(_boxes_overlap(suptitle_box, other))
        for idx, tb in enumerate(title_boxes):
            for other in ax_boxes + ann_boxes + tick_boxes + xlabel_boxes + ylabel_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(tb, other))
            for other_tb in title_boxes[idx + 1:]:
                self.assertFalse(_boxes_overlap(tb, other_tb))
        for idx, ab in enumerate(ann_boxes):
            for other in ax_boxes + tick_boxes + xlabel_boxes + ylabel_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(ab, other))
            for other_ab in ann_boxes[idx + 1:]:
                self.assertFalse(_boxes_overlap(ab, other_ab))
        all_axis_labels = xlabel_boxes + ylabel_boxes
        for idx, lbl_box in enumerate(all_axis_labels):
            for other in ax_boxes + tick_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(lbl_box, other))
            for other_lbl in all_axis_labels[idx + 1:]:
                self.assertFalse(_boxes_overlap(lbl_box, other_lbl))
        for idx, tk in enumerate(tick_boxes):
            for other_tk in tick_boxes[idx + 1:]:
                self.assertFalse(_boxes_overlap(tk, other_tk))
        for other in ax_boxes + tick_boxes:
            self.assertFalse(_boxes_overlap(foot_box, other))

    def test_png_output_and_cli_happy_path_and_repeat_refusal(self):
        expected_dims = (round(PD.FIG_SIZE[0] * PD.FIG_DPI), round(PD.FIG_SIZE[1] * PD.FIG_DPI))
        png = PD.render_png_bytes(PD.build_figure(self._build_synthetic_data()))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertNotIn(b"Software", png)
        self.assertEqual(struct.unpack(">II", png[16:24]), expected_dims)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            _write_input_dir(
                in_dir,
                summary_text=_make_summary_csv(scrambled=True, include_extra=True),
                cells_text=_make_cells_csv(scrambled=True, include_extra=True),
                paired_text=_make_paired_csv(scrambled=True, include_extra=True),
            )
            cli_out = tmp_path / "cli_fresh_out"

            err_ok = io.StringIO()
            with mock.patch("sys.stderr", err_ok):
                rc_ok = PD.main(["--input", str(in_dir), "--out", str(cli_out)])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(err_ok.getvalue(), "")

            target = cli_out / PD.OUT_FILENAME
            self.assertEqual(list(cli_out.iterdir()), [target])
            cli_png = target.read_bytes()
            self.assertTrue(cli_png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertNotIn(b"Software", cli_png)
            self.assertEqual(struct.unpack(">II", cli_png[16:24]), expected_dims)

            err_repeat = io.StringIO()
            with mock.patch("sys.stderr", err_repeat):
                rc_repeat = PD.main(["--input", str(in_dir), "--out", str(cli_out)])
            self.assertEqual(rc_repeat, 2)
            self.assertNotIn(tmp, err_repeat.getvalue())
            self.assertEqual(target.read_bytes(), cli_png)


if __name__ == "__main__":
    unittest.main()
