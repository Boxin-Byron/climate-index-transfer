"""Unit tests for scripts/plot_memory.py.

Stdlib-only tests always execute (SHA-256 whitelist, CSV parsing/validation,
non-overwrite enforcement, CLI contract, static compatibility hygiene).
Plotting and rendered bounding-box verification tests cleanly raise
``unittest.SkipTest`` when ``numpy`` or ``matplotlib`` is unavailable.
"""
import ast
import contextlib
import hashlib
import io
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import plot_memory  # noqa: E402


def _require_plotting_or_skip():
    try:
        import numpy  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise unittest.SkipTest("numpy/matplotlib unavailable: %s" % exc)


# ------------------------------------------------------- synthetic fixtures ---

def _make_cell_metrics_csv(
    scramble=True,
    bad_season=False,
    duplicate_key=False,
    missing_month=None,
    bad_nyears=False,
    bad_r=None,
    bad_nrmse=None,
):
    header = "lead,target_month,target_season,method,n_years,r,nrmse"
    rows = []
    months = list(range(1, 13))
    if scramble:
        months = [12, 5, 1, 9, 3, 11, 7, 2, 10, 4, 8, 6]

    # Unrelated lead and zero method with blank r/nrmse must be ignored cleanly.
    rows.append("2,1,JFM,post,34,0.85,0.52")
    rows.append("7,1,JFM,zero,34,,")
    rows.append("7,2,FMA,zero,34,,1.00")

    for m in months:
        if missing_month is not None and m == missing_month:
            continue
        season = plot_memory.SEASONS[m - 1]
        if bad_season and m == 1:
            season = "MAM"
        ny = 33 if (bad_nyears and m == 3) else 34
        r_post = 0.40 + 0.03 * m
        r_ham = 0.35 + 0.025 * m
        nrmse_post = 0.92 - 0.02 * m
        nrmse_ham = 0.96 - 0.018 * m
        if bad_r is not None and m == 4:
            r_post_s = str(bad_r)
        else:
            r_post_s = "%.6f" % r_post
        if bad_nrmse is not None and m == 5:
            nrmse_post_s = str(bad_nrmse)
        else:
            nrmse_post_s = "%.6f" % nrmse_post
        rows.append("7,%d,%s,post,%d,%s,%s" % (m, season, ny, r_post_s, nrmse_post_s))
        rows.append("7,%d,%s,ham,%d,%.6f,%.6f" % (m, season, ny, r_ham, nrmse_ham))

    if duplicate_key:
        rows.append("7,1,JFM,post,34,0.430000,0.900000")
    return header + "\n" + "\n".join(rows) + "\n"


def _make_band_summary_csv(
    scramble=True,
    all_group_value="",
    zero_pad_months=False,
    duplicate_padded_month=False,
    bad_group_label=False,
    duplicate_key=False,
    extra_all_row=False,
    missing_band=None,
    bad_cells=False,
    bad_sd_ratio=False,
    bad_mse_negative=False,
    summary_murphy_residual=0.0,
):
    header = (
        "band,group_by,group_value,group_label,method,cells,n_years,"
        "r,nrmse,sd_ratio,mse,murphy_bias_sq,murphy_scale,murphy_unexplained"
    )
    rows = []
    # Unrelated zero method and non-target groupings/bands must be ignored cleanly.
    rows.append("2-6,ALL,ALL,All,zero,60,34,,1.00,,0.90,0.00,0.00,0.90")
    rows.append("13-23,target_month,1,JFM,zero,11,34,,1.00,,0.90,0.00,0.00,0.90")
    rows.append("2-6,crosses_spring,1,Crosses,post,30,34,0.75,0.65,0.90,0.40,0.02,0.04,0.34")
    rows.append("7-12,origin_month,03,Mar,ham,6,34,0.50,0.85,0.88,0.65,0.03,0.06,0.56")
    rows.append("1-23,ALL,ALL,All,post,276,34,0.42,0.90,0.70,0.72,0.05,0.08,0.59")
    rows.append("2-23,ALL,ALL,All,ham,264,34,0.40,0.92,0.76,0.75,0.03,0.06,0.66")

    months = [7, 12, 3, 1, 9, 2, 11, 5, 8, 4, 10, 6] if scramble else list(range(1, 13))
    for m in months:
        label = plot_memory.SEASONS[m - 1]
        if bad_group_label and m == 1:
            label = "MAM"
        elif m == 2:
            # Non-3-letter descriptive label should be accepted without assuming format.
            label = "02_FMA"
        gv = "%02d" % m if zero_pad_months else str(m)
        cells_1323 = 12 if (bad_cells and m == 1) else 11
        r_post = -0.10 + 0.04 * m
        r_ham = -0.05 + 0.03 * m
        nrmse_post = 1.15 - 0.015 * m
        nrmse_ham = 1.10 - 0.012 * m
        rows.append(
            "13-23,target_month,%s,%s,post,%d,34,%.6f,%.6f,0.60,0.95,0.05,0.10,0.80"
            % (gv, label, cells_1323, r_post, nrmse_post)
        )
        rows.append(
            "13-23,target_month,%s,%s,ham,%d,34,%.6f,%.6f,0.70,0.90,0.04,0.08,0.78"
            % (gv, label, cells_1323, r_ham, nrmse_ham)
        )

    if duplicate_padded_month:
        rows.append("13-23,target_month,01,JFM,post,11,34,-0.060000,1.135000,0.60,0.95,0.05,0.10,0.80")

    band_specs = [
        # band, cells, post(r, sd, bias, scale, unexp), ham(r, sd, bias, scale, unexp)
        ("2-6", 60, (0.84, 0.95, 0.02, 0.03, 0.25), (0.80, 1.06, 0.03, 0.04, 0.29)),
        ("7-12", 72, (0.58, 0.78, 0.04, 0.06, 0.50), (0.52, 0.92, 0.03, 0.05, 0.54)),
        ("13-18", 72, (0.28, 0.62, 0.06, 0.09, 0.75), (0.22, 0.74, 0.03, 0.05, 0.73)),
        ("19-23", 60, (-0.05, 0.45, 0.08, 0.14, 0.90), (0.04, 0.56, 0.03, 0.06, 0.85)),
    ]
    if scramble:
        band_specs = [band_specs[2], band_specs[3], band_specs[1], band_specs[0]]

    for band, cells, p, h in band_specs:
        if missing_band is not None and band == missing_band:
            continue
        c = cells + 1 if (bad_cells and band == "2-6") else cells
        p_sd = -0.10 if (bad_sd_ratio and band == "7-12") else p[1]
        p_mse = p[2] + p[3] + p[4]
        if bad_mse_negative and band == "2-6":
            p_mse = -0.01
        elif summary_murphy_residual != 0.0 and band == "7-12":
            p_mse = p_mse + summary_murphy_residual
        h_mse = h[2] + h[3] + h[4]
        rows.append(
            "%s,ALL,%s,All,post,%d,34,%.6f,0.80,%.6f,%.7f,%.6f,%.6f,%.6f"
            % (band, all_group_value, c, p[0], p_sd, p_mse, p[2], p[3], p[4])
        )
        rows.append(
            "%s,ALL,%s,All,ham,%d,34,%.6f,0.82,%.6f,%.7f,%.6f,%.6f,%.6f"
            % (band, all_group_value, c, h[0], h[1], h_mse, h[2], h[3], h[4])
        )

    if duplicate_key:
        rows.append("2-6,ALL,%s,All,post,60,34,0.84,0.80,0.95,0.30,0.02,0.03,0.25" % all_group_value)
    if extra_all_row:
        rows.append("2-6,ALL,OTHER_ALL,All,post,60,34,0.84,0.80,0.95,0.30,0.02,0.03,0.25")
    return header + "\n" + "\n".join(rows) + "\n"


def _make_band_pairs_csv(
    scramble=True,
    all_group_value="ALL",
    duplicate_key=False,
    missing_band=None,
    bad_draws=False,
    bad_cells=False,
    bad_interval_order=False,
    bad_nonfinite=False,
    bad_murphy_identity=False,
    mismatch_summary=False,
    murphy_residual=0.0,
    cross_residual=0.0,
):
    header = (
        "band,group_by,group_value,a,b,cells,n_years,block_years,draws,"
        "delta_mse,delta_mse_low,delta_mse_high,"
        "delta_murphy_bias_sq,delta_murphy_bias_sq_low,delta_murphy_bias_sq_high,"
        "delta_murphy_scale,delta_murphy_scale_low,delta_murphy_scale_high,"
        "delta_murphy_unexplained,delta_murphy_unexplained_low,delta_murphy_unexplained_high"
    )
    rows = []
    # Unrelated block_years, model pairs, groupings, and bands must be ignored cleanly.
    rows.append(
        "2-6,ALL,ALL,post,ham,60,34,1,10000,-0.06,-0.10,-0.01,-0.01,-0.02,0.00,-0.01,-0.03,0.01,-0.04,-0.08,0.00"
    )
    rows.append(
        "2-6,ALL,ALL,pre,ham,60,34,3,10000,0.01,-0.04,0.06,0.00,-0.01,0.01,0.00,-0.02,0.02,0.01,-0.03,0.05"
    )
    rows.append(
        "2-6,crosses_spring,1,post,ham,30,34,3,10000,-0.04,-0.09,0.01,-0.01,-0.02,0.01,-0.01,-0.03,0.01,-0.02,-0.06,0.02"
    )
    rows.append(
        "7-12,origin_month,03,post,ham,6,34,3,10000,-0.01,-0.08,0.06,0.00,-0.02,0.02,0.01,-0.02,0.04,-0.02,-0.07,0.03"
    )
    rows.append(
        "1-23,ALL,ALL,post,ham,276,34,3,10000,0.03,-0.04,0.10,0.01,-0.01,0.03,0.02,0.00,0.05,0.00,-0.05,0.05"
    )
    rows.append(
        "2-23,ALL,ALL,post,ham,264,34,3,10000,0.04,-0.03,0.11,0.02,0.00,0.04,0.02,0.00,0.05,0.00,-0.05,0.05"
    )

    # Exact post - ham diffs matching _make_band_summary_csv
    specs = [
        ("2-6", 60, -0.06, -0.01, -0.01, -0.04),
        ("7-12", 72, -0.02, 0.01, 0.01, -0.04),
        ("13-18", 72, 0.09, 0.03, 0.04, 0.02),
        ("19-23", 60, 0.18, 0.05, 0.08, 0.05),
    ]
    if scramble:
        specs = [specs[2], specs[3], specs[1], specs[0]]

    for band, cells, dtot, dbias, dscale, dunexp in specs:
        if missing_band is not None and band == missing_band:
            continue
        c = cells + 2 if (bad_cells and band == "13-18") else cells
        draws = 5000 if (bad_draws and band == "2-6") else 10000
        if bad_murphy_identity and band == "7-12":
            dtot = dtot + 0.005
        if murphy_residual != 0.0 and band == "7-12":
            dtot = dtot + murphy_residual
        if mismatch_summary and band == "19-23":
            dtot += 0.02
            dunexp += 0.02
        if cross_residual != 0.0 and band == "19-23":
            dtot += cross_residual
            dunexp += cross_residual
        lo_tot, hi_tot = dtot - 0.05, dtot + 0.07
        if bad_interval_order and band == "2-6":
            lo_tot, hi_tot = 0.08, -0.02
        tot_s = "nan" if (bad_nonfinite and band == "13-18") else ("%.7f" % dtot)
        rows.append(
            "%s,ALL,%s,post,ham,%d,34,3,%d,%s,%.6f,%.6f,%.7f,%.6f,%.6f,%.7f,%.6f,%.6f,%.7f,%.6f,%.6f"
            % (
                band, all_group_value, c, draws,
                tot_s, lo_tot, hi_tot,
                dbias, dbias - 0.02, dbias + 0.03,
                dscale, dscale - 0.03, dscale + 0.04,
                dunexp, dunexp - 0.04, dunexp + 0.05,
            )
        )

    if duplicate_key:
        rows.append(
            "2-6,ALL,%s,post,ham,60,34,3,10000,-0.06,-0.11,0.01,-0.01,-0.03,0.02,-0.01,-0.04,0.03,-0.04,-0.08,0.01"
            % all_group_value
        )
    return header + "\n" + "\n".join(rows) + "\n"


def _make_synthetic_memory_data():
    """Construct pure in-memory synthetic data exercising challenging plot edge cases."""
    lead7 = plot_memory.SeasonalitySeries(
        post_r=(0.78, 0.72, 0.56, 0.44, 0.38, 0.46, 0.58, 0.68, 0.75, 0.80, 0.82, 0.81),
        ham_r=(0.74, 0.66, 0.51, 0.40, 0.35, 0.42, 0.55, 0.63, 0.70, 0.76, 0.78, 0.77),
        post_nrmse=(0.64, 0.71, 0.84, 0.92, 0.96, 0.89, 0.82, 0.74, 0.67, 0.61, 0.58, 0.60),
        ham_nrmse=(0.69, 0.76, 0.88, 0.95, 0.99, 0.93, 0.85, 0.79, 0.73, 0.66, 0.63, 0.65),
    )
    long_band = plot_memory.SeasonalitySeries(
        post_r=(0.24, 0.14, 0.02, -0.08, -0.12, -0.04, 0.08, 0.18, 0.28, 0.34, 0.36, 0.30),
        ham_r=(0.18, 0.10, -0.02, -0.06, -0.09, 0.01, 0.12, 0.21, 0.26, 0.30, 0.31, 0.25),
        post_nrmse=(1.04, 1.09, 1.15, 1.19, 1.21, 1.16, 1.11, 1.06, 1.01, 0.97, 0.96, 1.00),
        ham_nrmse=(1.01, 1.05, 1.11, 1.14, 1.16, 1.12, 1.08, 1.03, 0.99, 0.96, 0.95, 0.98),
    )
    metrics = plot_memory.BandMetricSeries(
        post_r=(0.84, 0.58, 0.28, -0.06),
        ham_r=(0.80, 0.52, 0.20, 0.04),
        post_sd_ratio=(0.94, 0.78, 0.62, 0.45),
        ham_sd_ratio=(1.08, 0.92, 0.74, 0.55),
    )
    delta_mse = (
        plot_memory.BandDeltaMse(
            band="2-6",
            cells=60,
            total=plot_memory.DeltaMseInterval(-0.06, -0.12, -0.01),
            bias_sq=plot_memory.DeltaMseInterval(-0.01, -0.03, 0.01),
            scale=plot_memory.DeltaMseInterval(-0.01, -0.04, 0.02),
            unexplained=plot_memory.DeltaMseInterval(-0.04, -0.09, 0.00),
        ),
        plot_memory.BandDeltaMse(
            band="7-12",
            cells=72,
            total=plot_memory.DeltaMseInterval(-0.02, -0.10, 0.06),
            bias_sq=plot_memory.DeltaMseInterval(0.01, -0.01, 0.04),
            scale=plot_memory.DeltaMseInterval(0.01, -0.03, 0.06),
            unexplained=plot_memory.DeltaMseInterval(-0.04, -0.11, 0.03),
        ),
        plot_memory.BandDeltaMse(
            band="13-18",
            cells=72,
            total=plot_memory.DeltaMseInterval(0.09, -0.02, 0.22),
            bias_sq=plot_memory.DeltaMseInterval(0.03, 0.00, 0.08),
            scale=plot_memory.DeltaMseInterval(0.04, -0.01, 0.11),
            unexplained=plot_memory.DeltaMseInterval(0.02, -0.07, 0.12),
        ),
        plot_memory.BandDeltaMse(
            band="19-23",
            cells=60,
            total=plot_memory.DeltaMseInterval(0.18, 0.05, 0.34),
            # Deliberate percentile-bootstrap edge case: point < low with low <= high.
            bias_sq=plot_memory.DeltaMseInterval(0.05, 0.06, 0.14),
            scale=plot_memory.DeltaMseInterval(0.08, 0.01, 0.17),
            unexplained=plot_memory.DeltaMseInterval(0.05, -0.06, 0.18),
        ),
    )
    return plot_memory.MemoryPlotData(
        seasonality=plot_memory.SeasonalityData(
            seasons=plot_memory.SEASONS,
            lead7=lead7,
            long_band=long_band,
        ),
        long_errors=plot_memory.LongErrorsData(
            bands=plot_memory.LEAD_BANDS,
            band_labels=plot_memory.LEAD_BAND_LABELS,
            metrics=metrics,
            delta_mse=delta_mse,
        ),
    )


# ------------------------------------------------------- stdlib-only tests ----

class TestSha256AndCli(unittest.TestCase):
    def test_expected_sha256_whitelist(self):
        expected = {
            "band_pairs.csv": "0c043862ee6a59a0d740d8b4ab9f8881762d80cba987e551bcfe32b73714c88c",
            "band_summary.csv": "3590e90bc61ecf2e6c5dbb2bb1cc6b868f5e06e1db23f4d02cbaf9f386ea31c7",
            "cell_metrics.csv": "0e7857df96a7f9d07e971f061335244f59b9355908524c514a772920625b5767",
        }
        self.assertEqual(plot_memory.EXPECTED_SHA256, expected)
        for name, digest in plot_memory.EXPECTED_SHA256.items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$", msg=name)

    def test_verify_missing_directory_and_no_path_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nonexistent_dir"
            with self.assertRaises(plot_memory.PlotDataError) as ctx:
                plot_memory.verify_input_checksums(missing)
            msg = str(ctx.exception)
            self.assertNotIn(str(Path(tmp)), msg)

    def test_verify_incomplete_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "band_pairs.csv").write_text("a\n1\n", encoding="utf-8")
            (d / "band_summary.csv").write_text("a\n1\n", encoding="utf-8")
            with self.assertRaises(plot_memory.PlotDataError) as ctx:
                plot_memory.verify_input_checksums(d)
            msg = str(ctx.exception)
            self.assertNotIn(str(d), msg)

    def test_verify_tampered_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "cell_metrics.csv").write_bytes(_make_cell_metrics_csv().encode("utf-8"))
            (d / "band_summary.csv").write_bytes(_make_band_summary_csv().encode("utf-8"))
            (d / "band_pairs.csv").write_bytes(_make_band_pairs_csv().encode("utf-8"))
            with self.assertRaises(plot_memory.PlotDataError) as ctx:
                plot_memory.verify_input_checksums(d)
            msg = str(ctx.exception)
            self.assertIn("SHA-256 mismatch", msg)
            self.assertNotIn(str(d), msg)

    def test_verify_crlf_sensitivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            payloads = {
                "cell_metrics.csv": _make_cell_metrics_csv().encode("utf-8"),
                "band_summary.csv": _make_band_summary_csv().encode("utf-8"),
                "band_pairs.csv": _make_band_pairs_csv().encode("utf-8"),
            }
            lf_hashes = {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()}
            for name, raw in payloads.items():
                (d / name).write_bytes(raw)
            with mock.patch.dict(plot_memory.EXPECTED_SHA256, lf_hashes, clear=True):
                verified = plot_memory.verify_input_checksums(d)
                self.assertEqual(set(verified.keys()), set(lf_hashes.keys()))
                # Convert one file to CRLF and confirm raw-byte checksum rejects it.
                (d / "band_pairs.csv").write_bytes(payloads["band_pairs.csv"].replace(b"\n", b"\r\n"))
                with self.assertRaises(plot_memory.PlotDataError) as ctx:
                    plot_memory.verify_input_checksums(d)
                self.assertIn("band_pairs.csv", str(ctx.exception))
                self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_cli_defaults_and_no_bypass_flag(self):
        parser = plot_memory.build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.input, Path("results/nino34/calendar"))
        self.assertEqual(args.out, Path("results/nino34/calendar/figures"))
        for forbidden in ("--force", "--overwrite", "--skip-sha256", "--no-verify"):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args([forbidden])

    def test_cli_rejects_synthetic_csv_dir_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_in = Path(tmp) / "fake_in"
            fake_in.mkdir()
            (fake_in / "cell_metrics.csv").write_bytes(_make_cell_metrics_csv().encode("utf-8"))
            (fake_in / "band_summary.csv").write_bytes(_make_band_summary_csv().encode("utf-8"))
            (fake_in / "band_pairs.csv").write_bytes(_make_band_pairs_csv().encode("utf-8"))
            out_dir = Path(tmp) / "out_figs"
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = plot_memory.main(["--input", str(fake_in), "--out", str(out_dir)])
            self.assertEqual(rc, 2)
            self.assertFalse(out_dir.exists())
            self.assertNotIn(str(fake_in), err_buf.getvalue())


class TestCsvParsingAndValidation(unittest.TestCase):
    def test_scrambled_rows_sorted_and_zero_blanks_ignored(self):
        lead7 = plot_memory.parse_cell_metrics_text(_make_cell_metrics_csv(scramble=True))
        self.assertEqual(len(lead7.post_r), 12)
        # Increasing with target_month 1..12 verifies JFM..DJF sorting despite scrambled input.
        self.assertTrue(all(lead7.post_r[i] < lead7.post_r[i + 1] for i in range(11)))

        long_band, metrics, murphy = plot_memory.parse_band_summary_text(
            _make_band_summary_csv(scramble=True, all_group_value="")
        )
        self.assertEqual(len(long_band.post_r), 12)
        self.assertTrue(all(long_band.post_r[i] < long_band.post_r[i + 1] for i in range(11)))
        # Ascending bands 2-6, 7-12, 13-18, 19-23 have decreasing post_r.
        self.assertEqual(metrics.post_r, (0.84, 0.58, 0.28, -0.05))
        self.assertEqual(metrics.ham_sd_ratio, (1.06, 0.92, 0.74, 0.56))

        pairs = plot_memory.parse_band_pairs_text(_make_band_pairs_csv(scramble=True))
        self.assertEqual(tuple(p.band for p in pairs), ("2-6", "7-12", "13-18", "19-23"))
        self.assertEqual(tuple(p.cells for p in pairs), (60, 72, 72, 60))
        plot_memory._cross_check_band_murphy(murphy, pairs)

    def test_cell_metrics_validation_failures(self):
        for kwargs in (
            {"bad_season": True},
            {"duplicate_key": True},
            {"missing_month": 6},
            {"bad_nyears": True},
            {"bad_r": 1.05},
            {"bad_r": "nan"},
            {"bad_nrmse": -0.01},
        ):
            with self.assertRaises(plot_memory.PlotDataError, msg=str(kwargs)):
                plot_memory.parse_cell_metrics_text(_make_cell_metrics_csv(**kwargs))

    def test_zero_padded_target_month_and_duplicate_rejection(self):
        long_band, _, _ = plot_memory.parse_band_summary_text(
            _make_band_summary_csv(scramble=True, zero_pad_months=True)
        )
        self.assertEqual(len(long_band.post_r), 12)
        self.assertTrue(all(long_band.post_r[i] < long_band.post_r[i + 1] for i in range(11)))

        # Mixing "1" and "01" for the same target_month must be rejected as duplicate.
        with self.assertRaises(plot_memory.PlotDataError):
            plot_memory.parse_band_summary_text(
                _make_band_summary_csv(zero_pad_months=False, duplicate_padded_month=True)
            )

        # _parse_int still rejects floats, signs, internal whitespace, and out-of-range values.
        self.assertEqual(plot_memory._parse_int("07", "t.csv", "ctx", "m", 1, 12), 7)
        for bad in ("1.0", "+1", "-1", "0 1", "", "0", "13"):
            with self.assertRaises(plot_memory.PlotDataError, msg=repr(bad)):
                plot_memory._parse_int(bad, "t.csv", "ctx", "m", 1, 12)

    def test_rounding_tolerance_and_murphy_identity_bounds(self):
        # 6-decimal CSV rounding residuals (1.5e-6 to 2.0e-6) must pass both checks.
        _, _, murphy_ok = plot_memory.parse_band_summary_text(
            _make_band_summary_csv(summary_murphy_residual=2.0e-6)
        )
        pairs_ok = plot_memory.parse_band_pairs_text(
            _make_band_pairs_csv(murphy_residual=2.0e-6, cross_residual=1.5e-6)
        )
        plot_memory._cross_check_band_murphy(murphy_ok, pairs_ok)

        # Discrepancies exceeding 5e-6 (e.g., 1e-5) must be rejected.
        with self.assertRaises(plot_memory.PlotDataError):
            plot_memory.parse_band_summary_text(
                _make_band_summary_csv(summary_murphy_residual=1.0e-5)
            )
        with self.assertRaises(plot_memory.PlotDataError):
            plot_memory.parse_band_pairs_text(
                _make_band_pairs_csv(murphy_residual=1.0e-5)
            )
        _, _, murphy_clean = plot_memory.parse_band_summary_text(_make_band_summary_csv())
        pairs_bad_cross = plot_memory.parse_band_pairs_text(
            _make_band_pairs_csv(cross_residual=1.0e-5)
        )
        with self.assertRaises(plot_memory.PlotDataError):
            plot_memory._cross_check_band_murphy(murphy_clean, pairs_bad_cross)

    def test_band_summary_validation_failures(self):
        for kwargs in (
            {"bad_group_label": True},
            {"duplicate_key": True},
            {"extra_all_row": True},
            {"missing_band": "19-23"},
            {"bad_cells": True},
            {"bad_sd_ratio": True},
            {"bad_mse_negative": True},
            {"summary_murphy_residual": 1.0e-5},
        ):
            with self.assertRaises(plot_memory.PlotDataError, msg=str(kwargs)):
                plot_memory.parse_band_summary_text(_make_band_summary_csv(**kwargs))

    def test_band_pairs_validation_failures(self):
        for kwargs in (
            {"duplicate_key": True},
            {"missing_band": "13-18"},
            {"bad_draws": True},
            {"bad_cells": True},
            {"bad_interval_order": True},
            {"bad_nonfinite": True},
            {"bad_murphy_identity": True},
        ):
            with self.assertRaises(plot_memory.PlotDataError, msg=str(kwargs)):
                plot_memory.parse_band_pairs_text(_make_band_pairs_csv(**kwargs))

    def test_cross_table_mismatch_rejected(self):
        _, _, murphy = plot_memory.parse_band_summary_text(_make_band_summary_csv())
        pairs = plot_memory.parse_band_pairs_text(_make_band_pairs_csv(mismatch_summary=True))
        with self.assertRaises(plot_memory.PlotDataError):
            plot_memory._cross_check_band_murphy(murphy, pairs)

    def test_in_memory_validation_rejects_bad_order_or_murphy(self):
        data = _make_synthetic_memory_data()
        bad_season = plot_memory.SeasonalityData(
            seasons=tuple(reversed(plot_memory.SEASONS)),
            lead7=data.seasonality.lead7,
            long_band=data.seasonality.long_band,
        )
        with self.assertRaises(plot_memory.PlotDataError):
            plot_memory.validate_seasonality_data(bad_season)

        bad_bands = plot_memory.LongErrorsData(
            bands=("13-18", "19-23", "7-12", "2-6"),
            band_labels=data.long_errors.band_labels,
            metrics=data.long_errors.metrics,
            delta_mse=data.long_errors.delta_mse,
        )
        with self.assertRaises(plot_memory.PlotDataError):
            plot_memory.validate_long_errors_data(bad_bands)


class TestNonOverwriteAndHygiene(unittest.TestCase):
    def test_non_overwrite_rejects_file_as_out_dir(self):
        data = _make_synthetic_memory_data()
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "not_a_dir"
            sentinel = b"sentinel-bytes"
            out_file.write_bytes(sentinel)
            with self.assertRaises(plot_memory.PlotOutputError):
                plot_memory.write_figures(data, out_file)
            self.assertEqual(out_file.read_bytes(), sentinel)

    def test_non_overwrite_rejects_existing_png_before_rendering(self):
        data = _make_synthetic_memory_data()
        for existing_name in plot_memory.FIGURE_FILES:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                existing_path = out_dir / existing_name
                sentinel = b"do-not-overwrite"
                existing_path.write_bytes(sentinel)
                with self.assertRaises(plot_memory.PlotOutputError) as ctx:
                    plot_memory.write_figures(data, out_dir)
                self.assertIsInstance(ctx.exception, FileExistsError)
                self.assertIn(existing_name, str(ctx.exception))
                self.assertNotIn(str(out_dir), str(ctx.exception))
                self.assertEqual(existing_path.read_bytes(), sentinel)

    def test_mid_write_failure_rolls_back_created_files(self):
        data = _make_synthetic_memory_data()
        fake_png = plot_memory.PNG_MAGIC + b"fake-png-payload"
        real_open = open
        call_count = {"n": 0}

        class _FailingWriter:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                self._inner.close()
                return False

            def write(self, _data):
                self._inner.write(b"partial")
                raise OSError("simulated disk full")

        def _patched_open(path, mode="r", *args, **kwargs):
            if mode == "xb":
                call_count["n"] += 1
                fh = real_open(path, mode, *args, **kwargs)
                if call_count["n"] == 2:
                    return _FailingWriter(fh)
                return fh
            return real_open(path, mode, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "figs"
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    mock.patch.object(plot_memory, "build_seasonality_figure", return_value=object())
                )
                stack.enter_context(
                    mock.patch.object(plot_memory, "build_long_errors_figure", return_value=object())
                )
                stack.enter_context(
                    mock.patch.object(plot_memory, "_render_figure_to_png_bytes", return_value=fake_png)
                )
                stack.enter_context(mock.patch("builtins.open", side_effect=_patched_open))
                with self.assertRaises(plot_memory.PlotOutputError):
                    plot_memory.write_figures(data, out_dir)
            # Both the completed first file and partially written second file must be rolled back.
            self.assertEqual(list(out_dir.iterdir()), [])

    def test_static_compatibility_hygiene(self):
        src_path = SCRIPTS_DIR / "plot_memory.py"
        src = src_path.read_text(encoding="utf-8")
        ast.parse(src)
        self.assertNotIn("scipy", src)
        self.assertNotIn("ncols=", src)
        self.assertNotIn('layout="constrained"', src)
        self.assertNotIn("layout='constrained'", src)
        self.assertNotIn("get_layout_engine", src)
        self.assertNotIn("twinx", src)
        self.assertNotIn("pyplot", src)
        self.assertIsNone(re.search(r"[\u4e00-\u9fff]", src))


# ---------------------------------------------- plotting & visual tests -------

def _boxes_overlap(a, b, tol=1.0):
    return (min(a.x1, b.x1) - max(a.x0, b.x0) > tol) and (
        min(a.y1, b.y1) - max(a.y0, b.y0) > tol
    )


def _collect_all_text(fig):
    parts = []
    for txt in fig.texts:
        if txt.get_visible() and txt.get_text():
            parts.append(txt.get_text())
    for leg in fig.legends:
        if leg.get_visible():
            for txt in leg.get_texts():
                parts.append(txt.get_text())
    for ax in fig.axes:
        if ax.get_title(loc="left"):
            parts.append(ax.get_title(loc="left"))
        if ax.get_title(loc="center"):
            parts.append(ax.get_title(loc="center"))
        if ax.get_xlabel():
            parts.append(ax.get_xlabel())
        if ax.get_ylabel():
            parts.append(ax.get_ylabel())
        for tick in ax.xaxis.get_major_ticks():
            if tick.label1.get_visible() and tick.label1.get_text():
                parts.append(tick.label1.get_text())
        for tick in ax.yaxis.get_major_ticks():
            if tick.label1.get_visible() and tick.label1.get_text():
                parts.append(tick.label1.get_text())
    return "\n".join(parts)


class TestPlotMemoryRendering(unittest.TestCase):
    def setUp(self):
        _require_plotting_or_skip()
        self.data = _make_synthetic_memory_data()

    def _assert_clean_layout(self, fig):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_bbox = fig.bbox

        major_boxes = []
        ax_boxes = []

        for idx, ax in enumerate(fig.axes):
            ax_box = ax.get_window_extent(renderer)
            ax_boxes.append(("ax_%d" % idx, ax_box))
            for title_obj in (ax._left_title, ax.title, ax._right_title):
                if title_obj.get_visible() and title_obj.get_text().strip():
                    major_boxes.append(("title_%d" % idx, title_obj.get_window_extent(renderer)))
            if ax.xaxis.label.get_visible() and ax.xaxis.label.get_text().strip():
                major_boxes.append(("xlabel_%d" % idx, ax.xaxis.label.get_window_extent(renderer)))
            if ax.yaxis.label.get_visible() and ax.yaxis.label.get_text().strip():
                major_boxes.append(("ylabel_%d" % idx, ax.yaxis.label.get_window_extent(renderer)))

            # Verify adjacent visible x-tick labels on the same axis do not overlap.
            xtick_boxes = []
            for tick in ax.xaxis.get_major_ticks():
                if tick.label1.get_visible() and tick.label1.get_text().strip():
                    tb = tick.label1.get_window_extent(renderer)
                    self.assertGreaterEqual(tb.x0, fig_bbox.x0 - 1.5)
                    self.assertGreaterEqual(tb.y0, fig_bbox.y0 - 1.5)
                    self.assertLessEqual(tb.x1, fig_bbox.x1 + 1.5)
                    self.assertLessEqual(tb.y1, fig_bbox.y1 + 1.5)
                    xtick_boxes.append(tb)
            for i in range(len(xtick_boxes) - 1):
                self.assertFalse(
                    _boxes_overlap(xtick_boxes[i], xtick_boxes[i + 1], tol=1.0),
                    msg="Adjacent x-tick labels overlapped on ax_%d" % idx,
                )

            # Verify visible y-tick labels stay inside figure bounds.
            for tick in ax.yaxis.get_major_ticks():
                if tick.label1.get_visible() and tick.label1.get_text().strip():
                    tb = tick.label1.get_window_extent(renderer)
                    self.assertGreaterEqual(tb.x0, fig_bbox.x0 - 1.5)
                    self.assertGreaterEqual(tb.y0, fig_bbox.y0 - 1.5)
                    self.assertLessEqual(tb.x1, fig_bbox.x1 + 1.5)
                    self.assertLessEqual(tb.y1, fig_bbox.y1 + 1.5)

        legend_boxes = []
        for idx, leg in enumerate(fig.legends):
            lb = leg.get_window_extent(renderer)
            legend_boxes.append(("legend_%d" % idx, lb))
            major_boxes.append(("legend_%d" % idx, lb))

        footnote_boxes = []
        for idx, txt in enumerate(fig.texts):
            if txt.get_visible() and txt.get_text().strip():
                fb = txt.get_window_extent(renderer)
                footnote_boxes.append(("footnote_%d" % idx, fb))
                major_boxes.append(("footnote_%d" % idx, fb))

        # No major element clipped outside figure bounds.
        for name, box in major_boxes:
            self.assertGreaterEqual(box.x0, fig_bbox.x0 - 1.5, msg="%s clipped left" % name)
            self.assertGreaterEqual(box.y0, fig_bbox.y0 - 1.5, msg="%s clipped bottom" % name)
            self.assertLessEqual(box.x1, fig_bbox.x1 + 1.5, msg="%s clipped right" % name)
            self.assertLessEqual(box.y1, fig_bbox.y1 + 1.5, msg="%s clipped top" % name)

        # No pairwise overlap between major elements (titles, labels, legends, footnotes).
        for i in range(len(major_boxes)):
            n1, b1 = major_boxes[i]
            for j in range(i + 1, len(major_boxes)):
                n2, b2 = major_boxes[j]
                self.assertFalse(
                    _boxes_overlap(b1, b2, tol=1.0),
                    msg="Overlap between %s and %s" % (n1, n2),
                )

        # Legends and footnotes must not overlap any axes plotting box.
        for name, box in legend_boxes + footnote_boxes:
            for ax_name, ax_box in ax_boxes:
                self.assertFalse(
                    _boxes_overlap(box, ax_box, tol=1.0),
                    msg="Overlap between %s and %s" % (name, ax_name),
                )

        # Panel titles must not overlap any axes plotting box.
        for name, box in major_boxes:
            if name.startswith("title_"):
                for ax_name, ax_box in ax_boxes:
                    self.assertFalse(
                        _boxes_overlap(box, ax_box, tol=1.0),
                        msg="Overlap between %s and %s" % (name, ax_name),
                    )

    def test_build_seasonality_figure_structure_and_layout(self):
        fig = plot_memory.build_seasonality_figure(self.data.seasonality)
        self.assertEqual(len(fig.axes), 4)
        ax_a, ax_b, ax_c, ax_d = fig.axes

        # Identical y-limits per column.
        self.assertEqual(ax_a.get_ylim(), ax_c.get_ylim())
        self.assertEqual(ax_b.get_ylim(), ax_d.get_ylim())
        self.assertLessEqual(ax_a.get_ylim()[0], -0.12)
        self.assertGreaterEqual(ax_b.get_ylim()[1], 1.21)

        # 12 season labels on bottom row; top row tick labels hidden.
        self.assertEqual([t.get_text() for t in ax_c.get_xticklabels()], list(plot_memory.SEASONS))
        self.assertEqual([t.get_text() for t in ax_d.get_xticklabels()], list(plot_memory.SEASONS))
        fig.canvas.draw()
        for top_ax in (ax_a, ax_b):
            self.assertFalse(any(t.label1.get_visible() for t in top_ax.xaxis.get_major_ticks()))

        self.assertEqual(len(fig.legends), 1)
        all_text = _collect_all_text(fig)
        self.assertIsNone(re.search(r"[\u4e00-\u9fff]", all_text))
        self.assertNotIn(";", all_text)
        self.assertNotIn(":", all_text)
        self.assertNotIn("(post)", all_text)
        self.assertIn("fine-tuned", all_text)
        self.assertNotIn("difference convention", all_text.lower())
        self.assertNotIn("FNO \u2212 Ham", all_text)
        for token in ("1984", "2017", "34 target years", "equally", "non-causal", "FNO", "Ham"):
            self.assertIn(token, all_text)

        self._assert_clean_layout(fig)

    def test_build_long_errors_figure_structure_and_layout(self):
        fig = plot_memory.build_long_errors_figure(self.data.long_errors)
        # Strictly 3 axes (no twin / dual y-axes).
        self.assertEqual(len(fig.axes), 3)
        ax_a, ax_b, ax_c = fig.axes

        fig.canvas.draw()
        expected_ticks = [0.0, 1.0, 2.0, 3.0]
        self.assertEqual(list(ax_a.get_xticks()), list(ax_b.get_xticks()))
        self.assertEqual(list(ax_a.get_xticks()), expected_ticks)
        self.assertFalse(any(t.label1.get_visible() for t in ax_a.xaxis.get_major_ticks()))
        self.assertFalse(any(lbl.get_visible() for lbl in ax_a.get_xticklabels()))

        expected_labels = list(plot_memory.LEAD_BAND_LABELS)
        for ax in (ax_b, ax_c):
            self.assertEqual([t.get_text() for t in ax.get_xticklabels()], expected_labels)

        self.assertIn("\u00b0C\u00b2", ax_c.get_ylabel())

        # Verify explicit full-width zero reference line on panel (c).
        has_zero_line = any(
            len(line.get_ydata()) == 2
            and len(line.get_xdata()) == 2
            and float(line.get_xdata()[0]) == 0.0
            and float(line.get_xdata()[1]) == 1.0
            and float(line.get_ydata()[0]) == 0.0
            and float(line.get_ydata()[1]) == 0.0
            for line in ax_c.get_lines()
        )
        self.assertTrue(has_zero_line, msg="Missing y=0 reference line on panel (c)")

        # Verify all 16 point markers (4 bands x 4 Murphy terms) exist on panel (c).
        marker_lines = [
            line for line in ax_c.get_lines()
            if line.get_linestyle() in ("None", "none") and line.get_marker() not in ("None", "none", "")
        ]
        self.assertEqual(len(marker_lines), 16)

        self.assertEqual(len(fig.legends), 2)
        all_text = _collect_all_text(fig)
        self.assertIsNone(re.search(r"[\u4e00-\u9fff]", all_text))
        self.assertNotIn(";", all_text)
        self.assertNotIn(":", all_text)
        self.assertNotIn("(post)", all_text)
        self.assertIn("fine-tuned", all_text)
        for token in (
            "1984", "2017", "34 target years", "equally", "non-causal",
            "Difference = FNO \u2212 Ham", "95%", "3-year", "10,000", "\u00b0C\u00b2",
        ):
            self.assertIn(token, all_text)

        self._assert_clean_layout(fig)

    def test_write_figures_png_valid_size_and_non_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "figs"
            p_season, p_errors = plot_memory.write_figures(self.data, out_dir)
            self.assertEqual(p_season.name, "seasonality.png")
            self.assertEqual(p_errors.name, "long_errors.png")
            self.assertEqual(
                sorted(p.name for p in out_dir.iterdir()),
                ["long_errors.png", "seasonality.png"],
            )

            raw_season = p_season.read_bytes()
            raw_errors = p_errors.read_bytes()
            for name, payload in (("seasonality.png", raw_season), ("long_errors.png", raw_errors)):
                self.assertTrue(payload.startswith(plot_memory.PNG_MAGIC), msg=name)
                self.assertGreater(len(payload), 5000, msg=name)
                self.assertLess(len(payload), plot_memory.MAX_PNG_BYTES, msg=name)

            # Second call on the same directory must refuse to overwrite and preserve bytes.
            with self.assertRaises(plot_memory.PlotOutputError) as ctx:
                plot_memory.write_figures(self.data, out_dir)
            self.assertIsInstance(ctx.exception, FileExistsError)
            self.assertEqual(p_season.read_bytes(), raw_season)
            self.assertEqual(p_errors.read_bytes(), raw_errors)


if __name__ == "__main__":
    unittest.main()
