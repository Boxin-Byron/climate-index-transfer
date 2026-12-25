"""Synthetic unit tests for scripts/plot_transfer_steps.py."""

import ast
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
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_transfer_steps.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_transfer_steps", str(SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_transfer_steps module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PT = _load_module()

CSV_HEADER = ",".join(PT.REQUIRED_COLUMNS)

# Purely synthetic sentinel metrics (r, rmse) in realistic plotting ranges.
SYNTHETIC_METRICS = {
    "soda": {
        "pre": (0.312345, 0.841234),
        "labels_early": (0.354321, 0.802345),
        "labels_final": (0.418765, 0.745678),
        "full_early": (0.338901, 0.819012),
        "full_final": (0.389012, 0.771234),
        "readout_early": (0.321098, 0.832109),
        "readout_final": (0.342109, 0.815432),
        "adapter_early": (0.329876, 0.826543),
        "adapter_final": (0.361234, 0.793210),
    },
    "godas_short": {
        "pre": (0.281234, 0.823456),
        "labels_early": (0.332345, 0.781234),
        "labels_final": (0.405678, 0.724567),
        "full_early": (0.314567, 0.796789),
        "full_final": (0.371234, 0.752345),
        "readout_early": (0.295678, 0.811234),
        "readout_final": (0.318901, 0.794567),
        "adapter_early": (0.304567, 0.805678),
        "adapter_final": (0.341234, 0.776543),
        "ham": (0.365432, 0.761234),
    },
    "godas_full": {
        "pre": (0.294321, 0.812345),
        "labels_early": (0.356789, 0.762345),
        "labels_final": (0.442345, 0.698765),
        "full_early": (0.335678, 0.778901),
        "full_final": (0.401234, 0.731234),
        "readout_early": (0.308765, 0.798765),
        "readout_final": (0.334567, 0.780123),
        "adapter_early": (0.319876, 0.791234),
        "adapter_final": (0.359876, 0.760987),
        "ham": (0.365432, 0.761234),
    },
}

DATASET_NYEARS = {"soda": 23, "godas_short": 34, "godas_full": 34}


def _row(dataset, band, season, method, cells, n_years, r_val, rmse_val):
    return "%s,%s,%s,%s,%s,%s,%.6f,%.6f,0.550000,-0.020000,0.880000" % (
        dataset, band, season, method, cells, n_years, r_val, rmse_val,
    )


def _make_synthetic_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _row("soda", "2-6", "ALL", "pre", 60, 23, 0.81, 0.45),
            _row("soda", "2-6", "ALL", "ham", 60, 23, 0.79, 0.48),
            _row("soda", "7-12", "ALL", "labels_final", 72, 23, 0.62, 0.65),
            _row("soda", "13-23", "JFM", "pre", 11, 23, 0.35, 0.80),
            _row("godas_short", "13-23", "DJF", "ham", 11, 34, 0.40, 0.75),
            _row("ersst", "13-23", "ALL", "pre", 132, 34, 0.30, 0.82),
            _row("soda", "13-23", "ALL", "both_pre", 132, 23, 0.25, 0.88),
            _row("soda", "13-23", "ALL", "full_mid", 132, 23, 0.36, 0.79),
            _row("godas_short", "13-23", "ALL", "out_mid", 132, 34, 0.33, 0.78),
            _row("godas_full", "13-23", "ALL", "old", 132, 34, 0.20, 0.90),
        ])
    core = []
    for dataset, methods_map in SYNTHETIC_METRICS.items():
        n_years = DATASET_NYEARS[dataset]
        for method, (r_val, rmse_val) in methods_map.items():
            core.append(_row(dataset, "13-23", "ALL", method, 132, n_years, r_val, rmse_val))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([CSV_HEADER] + rows) + "\n"


def _write_csv(path, text, newline="\n"):
    raw = text.replace("\n", newline).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class TestVerificationAndParsing(unittest.TestCase):
    def test_expected_sha256_whitelist_exact(self):
        self.assertEqual(
            PT.EXPECTED_SHA256,
            "72540cd6a3796243e0fb070c4b9c57cf9a5b897b6062aca433fd41212d99be8a",
        )

    def test_verify_and_read_input_checks_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.csv"
            with self.assertRaises(FileNotFoundError) as ctx_miss:
                PT.verify_and_read_input(missing)
            self.assertNotIn(tmp, str(ctx_miss.exception))

            as_dir = Path(tmp) / "some_dir"
            as_dir.mkdir()
            with self.assertRaises(OSError) as ctx_dir:
                PT.verify_and_read_input(as_dir)
            self.assertNotIn(tmp, str(ctx_dir.exception))

            csv_path = Path(tmp) / "bands.csv"
            csv_text = _make_synthetic_csv()
            digest = _write_csv(csv_path, csv_text, newline="\n")
            with mock.patch.object(PT, "EXPECTED_SHA256", digest.upper()):
                self.assertEqual(PT.verify_and_read_input(csv_path), csv_text)

            with mock.patch.object(PT, "EXPECTED_SHA256", digest):
                self.assertEqual(PT.verify_and_read_input(csv_path), csv_text)

                orig = csv_path.read_bytes()
                csv_path.write_bytes(orig + b" ")
                with self.assertRaises(ValueError) as ctx_tamper:
                    PT.verify_and_read_input(csv_path)
                self.assertNotIn(tmp, str(ctx_tamper.exception))

                csv_path.write_bytes(orig.replace(b"\n", b"\r\n"))
                with self.assertRaises(ValueError) as ctx_crlf:
                    PT.verify_and_read_input(csv_path)
                self.assertNotIn(tmp, str(ctx_crlf.exception))

            bad_utf8 = b"\xff\xfe\x80\x81"
            csv_path.write_bytes(bad_utf8)
            bad_digest = hashlib.sha256(bad_utf8).hexdigest()
            with mock.patch.object(PT, "EXPECTED_SHA256", bad_digest):
                with self.assertRaises(ValueError) as ctx_utf8:
                    PT.verify_and_read_input(csv_path)
                self.assertIn("Invalid UTF-8", str(ctx_utf8.exception))
                self.assertNotIn(tmp, str(ctx_utf8.exception))

    def test_scrambled_and_unrelated_rows_parsed_cleanly(self):
        parsed = PT.parse_bands_csv(_make_synthetic_csv(scrambled=True, include_extra=True))
        self.assertEqual(set(parsed.keys()), {"soda", "godas_short", "godas_full"})
        self.assertNotIn("ham", parsed["soda"])
        self.assertIn("ham", parsed["godas_short"])
        self.assertIn("ham", parsed["godas_full"])
        for dataset, methods_map in SYNTHETIC_METRICS.items():
            self.assertEqual(set(parsed[dataset].keys()), set(methods_map.keys()))
            for method, (exp_r, exp_rmse) in methods_map.items():
                self.assertAlmostEqual(parsed[dataset][method]["r"], exp_r, places=6)
                self.assertAlmostEqual(parsed[dataset][method]["rmse"], exp_rmse, places=6)

    def test_parsing_validation_failures(self):
        base = _make_synthetic_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate (dataset, method) key
        with self.assertRaises(ValueError):
            PT.parse_bands_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing required core method
        with self.assertRaises(ValueError):
            PT.parse_bands_csv("\n".join([lines[0]] + lines[2:]) + "\n")

        # Missing ham on godas_short and godas_full
        for ds_name in ("godas_short", "godas_full"):
            filtered = [ln for ln in lines if not (ln.startswith(ds_name + ",") and ",ham," in ln)]
            self.assertEqual(len(filtered), len(lines) - 1)
            with self.assertRaises(ValueError):
                PT.parse_bands_csv("\n".join(filtered) + "\n")

        # Unexpected ham on soda in band 13-23 / ALL
        soda_ham = _row("soda", "13-23", "ALL", "ham", 132, 23, 0.35, 0.78)
        with self.assertRaises(ValueError):
            PT.parse_bands_csv("\n".join(lines + [soda_ham]) + "\n")

        # Wrong cells (!= 132) and wrong n_years
        for col_idx, bad_val in ((4, "131"), (4, "12"), (5, "34")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PT.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Wrong n_years on godas_short and godas_full (23 instead of 34)
        for ds_name in ("godas_short", "godas_full"):
            ds_idx = next(i for i, ln in enumerate(lines) if ln.startswith(ds_name + ","))
            ds_parts = lines[ds_idx].split(",")
            ds_parts[5] = "23"
            with self.assertRaises(ValueError):
                PT.parse_bands_csv("\n".join(lines[:ds_idx] + [",".join(ds_parts)] + lines[ds_idx + 1:]) + "\n")

        # Bad strict integers (floats, leading zeros, signs, non-digits)
        for col_idx, bad_int in (
            (4, "132.0"),
            (4, "0132"),
            (4, "+132"),
            (4, "-1"),
            (4, "abc"),
            (5, "23.0"),
            (5, "023"),
            (5, "+23"),
            (5, "-23"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PT.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Out-of-range r and non-finite floats
        for bad_r in ("1.05", "-1.05", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[6] = bad_r
            with self.assertRaises(ValueError):
                PT.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Negative rmse and non-finite floats
        for bad_rmse in ("-0.01", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[7] = bad_rmse
            with self.assertRaises(ValueError):
                PT.parse_bands_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad headers: empty, duplicate column, blank column name, missing required column
        with self.assertRaises(ValueError):
            PT.parse_bands_csv("")
        with self.assertRaises(ValueError):
            PT.parse_bands_csv(lines[0] + ",dataset\n" + lines[1] + ",soda\n")
        with self.assertRaises(ValueError):
            PT.parse_bands_csv(lines[0] + ",\n" + lines[1] + ",\n")
        missing_col_header = ",".join(PT.REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PT.parse_bands_csv(missing_col_header + "\n" + lines[1] + "\n")

        # Malformed row widths: extra column and short row
        with self.assertRaises(ValueError):
            PT.parse_bands_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PT.parse_bands_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")


class TestSafetyAndStaticHygiene(unittest.TestCase):
    def test_cli_defaults_and_no_bypass_flags(self):
        args = PT.parse_args(["--out", "fresh_dir"])
        self.assertEqual(args.input, Path("results/nino34/anchored/bands.csv"))
        self.assertEqual(args.out, Path("fresh_dir"))

        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_req:
                PT.parse_args([])
            self.assertEqual(ctx_req.exception.code, 2)

        for flag in ("--force", "--overwrite", "--skip-sha256", "--no-verify"):
            with mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    PT.parse_args(["--out", "new_dir", flag])
                self.assertEqual(ctx.exception.code, 2)

    def test_non_overwrite_and_cli_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bands.csv"
            _write_csv(csv_path, _make_synthetic_csv())

            existing_dir = Path(tmp) / "existing_out"
            existing_dir.mkdir()
            sentinel = existing_dir / "transfer_steps.png"
            sentinel.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                PT.write_png(existing_dir, b"new-bytes")
            self.assertEqual(sentinel.read_bytes(), b"keep-me")

            err_dir = io.StringIO()
            with mock.patch("sys.stderr", err_dir):
                rc_dir = PT.main(["--input", str(csv_path), "--out", str(existing_dir)])
            self.assertEqual(rc_dir, 2)
            self.assertEqual(sentinel.read_bytes(), b"keep-me")
            self.assertNotIn(tmp, err_dir.getvalue())

            existing_file = Path(tmp) / "existing_file"
            existing_file.write_bytes(b"keep-file")
            with self.assertRaises(FileExistsError):
                PT.write_png(existing_file, b"new-bytes")
            self.assertEqual(existing_file.read_bytes(), b"keep-file")

            err_file = io.StringIO()
            with mock.patch("sys.stderr", err_file):
                rc_file = PT.main(["--input", str(csv_path), "--out", str(existing_file)])
            self.assertEqual(rc_file, 2)
            self.assertEqual(existing_file.read_bytes(), b"keep-file")
            self.assertNotIn(tmp, err_file.getvalue())

            broken_link = Path(tmp) / "broken_symlink"
            try:
                os.symlink(str(Path(tmp) / "nonexistent_target"), str(broken_link))
            except (OSError, NotImplementedError):
                broken_link = None
            if broken_link is not None:
                with self.assertRaises(FileExistsError):
                    PT.write_png(broken_link, b"new-bytes")
                err_link = io.StringIO()
                with mock.patch("sys.stderr", err_link):
                    rc_link = PT.main(["--input", str(csv_path), "--out", str(broken_link)])
                self.assertEqual(rc_link, 2)
                self.assertNotIn(tmp, err_link.getvalue())

            brand_new = Path(tmp) / "never_created"
            err_sha = io.StringIO()
            with mock.patch("sys.stderr", err_sha):
                rc_sha = PT.main(["--input", str(csv_path), "--out", str(brand_new)])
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
                    PT.write_png(nested_out, b"\x89PNG\r\n\x1a\npartial-payload")
            self.assertFalse((nested_out / "transfer_steps.png").exists())
            self.assertFalse(nested_out.exists())
            self.assertFalse(nested_out.parent.exists())
            self.assertTrue(Path(tmp).exists())

            cli_out = Path(tmp) / "cli_parent" / "cli_out"
            err = io.StringIO()
            with mock.patch.object(PT, "load_verified_data", return_value={}), \
                    mock.patch.object(PT, "build_figure", return_value=object()), \
                    mock.patch.object(PT, "render_png_bytes", return_value=b"\x89PNG\r\n\x1a\npayload"), \
                    mock.patch("builtins.open", side_effect=_failing_open), \
                    mock.patch("sys.stderr", err):
                rc = PT.main(["--input", str(Path(tmp) / "unused.csv"), "--out", str(cli_out)])
            self.assertEqual(rc, 2)
            self.assertFalse((cli_out / "transfer_steps.png").exists())
            self.assertFalse(cli_out.exists())
            self.assertFalse(cli_out.parent.exists())
            self.assertNotIn(tmp, err.getvalue())

    def test_static_compatibility_and_hygiene(self):
        src = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_tokens = (
            "pyplot", "scipy", "ncols=", 'layout="constrained"', "layout='constrained'",
            "get_layout_engine", "cm.get_cmap", "get_cmap",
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
        return PT.parse_bands_csv(_make_synthetic_csv(scrambled=True, include_extra=True))

    def test_axes_trajectories_ticks_highlighting_and_ham_reference(self):
        from matplotlib.colors import to_rgb

        data = self._build_synthetic_data()
        fig = PT.build_figure(data)
        fig.canvas.draw()

        self.assertEqual(len(fig.axes), 6)
        fig_w, fig_h = fig.get_size_inches()
        self.assertGreaterEqual(fig_w, 7.8)
        self.assertLessEqual(fig_w, 8.7)
        self.assertAlmostEqual(fig_w, PT.FIG_SIZE[0], places=6)
        self.assertAlmostEqual(fig_h, PT.FIG_SIZE[1], places=6)
        self.assertGreaterEqual(fig.get_dpi(), 300)
        self.assertEqual(fig.get_dpi(), PT.FIG_DPI)

        ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = fig.axes
        row0 = (ax_a, ax_b, ax_c)
        row1 = (ax_d, ax_e, ax_f)

        # Shared y-limits and identical y-ticks within each row
        for row_axes in (row0, row1):
            ref_ylim = row_axes[0].get_ylim()
            ref_yticks = [round(float(t), 8) for t in row_axes[0].get_yticks()]
            for ax in row_axes[1:]:
                self.assertEqual(ax.get_ylim(), ref_ylim)
                self.assertEqual([round(float(t), 8) for t in ax.get_yticks()], ref_yticks)

        # Y-axis labels and y-tick label visibility
        self.assertEqual(ax_a.yaxis.label.get_text(), "RMSE (\u00b0C)")
        self.assertEqual(ax_d.yaxis.label.get_text(), "Pearson r")
        for ax in (ax_b, ax_c, ax_e, ax_f):
            self.assertEqual(ax.yaxis.label.get_text(), "")
            self.assertFalse(any(lbl.get_visible() for lbl in ax.get_yticklabels()))
        for ax in (ax_a, ax_d):
            self.assertTrue(any(lbl.get_visible() for lbl in ax.get_yticklabels()))

        # X-ticks, x-tick label visibility, and shared x-axis label on (e)
        expected_xlabels = (
            ["Initial", "40", "460"],
            ["Initial", "40", "460"],
            ["Initial", "50", "620"],
        )
        for col_idx, ax_top in enumerate(row0):
            self.assertEqual([float(t) for t in ax_top.get_xticks()], [0.0, 1.0, 2.0])
            self.assertFalse(any(lbl.get_visible() for lbl in ax_top.get_xticklabels()))
            self.assertEqual(ax_top.xaxis.label.get_text(), "")
        for col_idx, ax_bot in enumerate(row1):
            self.assertEqual([float(t) for t in ax_bot.get_xticks()], [0.0, 1.0, 2.0])
            vis_x = [lbl.get_text() for lbl in ax_bot.get_xticklabels() if lbl.get_visible()]
            self.assertEqual(vis_x, expected_xlabels[col_idx])
        self.assertEqual(ax_d.xaxis.label.get_text(), "")
        self.assertEqual(ax_f.xaxis.label.get_text(), "")
        xlabel_e = ax_e.xaxis.label.get_text().lower()
        self.assertIn("optimizer steps", xlabel_e)
        self.assertIn("categorical spacing", xlabel_e)

        # Trajectory data, shared initial marker, mode styling, and Ham reference lines
        mode_labels = [spec[1] for spec in PT.MODE_SPECS]
        for row_idx, (metric, _ylabel, _lo, _hi) in enumerate(PT.ROW_SPECS):
            for col_idx, (dataset, _top_t, _bot_t, _xl, _ny, require_ham) in enumerate(PT.DATASET_SPECS):
                ax = fig.axes[row_idx * 3 + col_idx]
                self.assertEqual(len(ax.texts), 0)

                expected_line_count = 6 if require_ham else 5
                self.assertEqual(len(ax.lines), expected_line_count)

                by_label = {ln.get_label(): ln for ln in ax.lines}
                self.assertEqual(len(by_label), expected_line_count)

                pre_val = data[dataset]["pre"][metric]
                colors = set()
                markers = set()
                mode_lines = {}
                for mode, label, _color, _marker, _lw, _ms, _zo, _alpha in PT.MODE_SPECS:
                    ln = by_label[label]
                    mode_lines[mode] = ln
                    self.assertEqual([float(x) for x in ln.get_xdata()], [0.0, 1.0, 2.0])
                    expected_y = [
                        pre_val,
                        data[dataset]["%s_early" % mode][metric],
                        data[dataset]["%s_final" % mode][metric],
                    ]
                    for got_y, exp_y in zip(ln.get_ydata(), expected_y):
                        self.assertAlmostEqual(float(got_y), exp_y, places=6)
                    self.assertEqual(list(ln.get_markevery()), [1, 2])
                    colors.add(ln.get_color())
                    markers.add(ln.get_marker())
                self.assertEqual(len(colors), 4)
                self.assertEqual(len(markers), 4)

                # Highlight check for Full, labels only
                hl_line = mode_lines["labels"]
                for other_mode in ("full", "readout", "adapter"):
                    self.assertGreater(hl_line.get_linewidth(), mode_lines[other_mode].get_linewidth())
                    self.assertGreater(hl_line.get_zorder(), mode_lines[other_mode].get_zorder())

                # Shared initial point drawn once at (0, pre)
                init_lines = [ln for ln in ax.lines if ln.get_label() == PT.INITIAL_LABEL]
                self.assertEqual(len(init_lines), 1)
                init_ln = init_lines[0]
                self.assertIn(init_ln.get_linestyle(), ("None", "none", ""))
                self.assertNotIn(init_ln.get_marker(), ("None", "", None))
                self.assertEqual([float(x) for x in init_ln.get_xdata()], [0.0])
                self.assertAlmostEqual(float(init_ln.get_ydata()[0]), pre_val, places=6)

                # Ham horizontal reference line only on GODAS panels
                if require_ham:
                    self.assertIn(PT.HAM_LABEL, by_label)
                    ham_ln = by_label[PT.HAM_LABEL]
                    self.assertEqual(ham_ln.get_linestyle(), "--")
                    ham_val = data[dataset]["ham"][metric]
                    ham_ys = list(ham_ln.get_ydata())
                    self.assertEqual(len(ham_ys), 2)
                    for got_y in ham_ys:
                        self.assertAlmostEqual(float(got_y), ham_val, places=6)
                    r_c, g_c, b_c = to_rgb(ham_ln.get_color())
                    self.assertAlmostEqual(r_c, g_c, places=6)
                    self.assertAlmostEqual(g_c, b_c, places=6)
                    self.assertGreaterEqual(r_c, 0.35)
                    self.assertLessEqual(r_c, 0.80)
                else:
                    self.assertNotIn(PT.HAM_LABEL, by_label)
                    self.assertEqual(set(by_label.keys()), set(mode_labels) | {PT.INITIAL_LABEL})

    def test_legend_titles_footnote_hygiene_and_bounding_boxes(self):
        fig = PT.build_figure(self._build_synthetic_data())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox

        ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = fig.axes
        all_axes = (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f)

        # Shared figure-level legend
        self.assertEqual(len(fig.legends), 1)
        legend = fig.legends[0]
        legend_labels = [t.get_text() for t in legend.get_texts()]
        self.assertEqual(
            legend_labels,
            [
                "Full, labels only",
                "Full + XRO",
                "Readout",
                "Adapter",
                PT.INITIAL_LABEL,
                PT.HAM_LABEL,
            ],
        )

        # Shared title and footnote
        self.assertEqual(len(fig.texts), 2)
        suptitle_artist, foot_artist = fig.texts[0], fig.texts[1]
        self.assertEqual(suptitle_artist.get_text(), PT.TITLE_TEXT)
        foot_txt = foot_artist.get_text()
        foot_lower = foot_txt.lower()
        for token in (
            "132 cells",
            "three-seed mean",
            "categorical",
            "unequal",
            "observed snapshots",
            "continuous observations",
        ):
            self.assertIn(token, foot_lower)

        # Exact panel titles
        expected_titles = [
            PT.DATASET_SPECS[0][1],
            PT.DATASET_SPECS[1][1],
            PT.DATASET_SPECS[2][1],
            PT.DATASET_SPECS[0][2],
            PT.DATASET_SPECS[1][2],
            PT.DATASET_SPECS[2][2],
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

        # 2x3 axes grid alignment
        ax_boxes = [ax.get_window_extent(renderer) for ax in all_axes]
        for box in ax_boxes[1:]:
            self.assertAlmostEqual(box.width, ax_boxes[0].width, delta=1.0)
            self.assertAlmostEqual(box.height, ax_boxes[0].height, delta=1.0)
        for col in range(3):
            self.assertAlmostEqual(ax_boxes[col].x0, ax_boxes[col + 3].x0, delta=1.0)
            self.assertAlmostEqual(ax_boxes[col].x1, ax_boxes[col + 3].x1, delta=1.0)
        for row_start in (0, 3):
            for col in (1, 2):
                self.assertAlmostEqual(ax_boxes[row_start].y0, ax_boxes[row_start + col].y0, delta=1.0)
                self.assertAlmostEqual(ax_boxes[row_start].y1, ax_boxes[row_start + col].y1, delta=1.0)

        # Collect rendered bounding boxes
        suptitle_box = suptitle_artist.get_window_extent(renderer)
        legend_box = legend.get_window_extent(renderer)
        title_boxes = [t.get_window_extent(renderer) for t in title_artists]
        foot_box = foot_artist.get_window_extent(renderer)
        xlabel_box = ax_e.xaxis.label.get_window_extent(renderer)
        ylabel_boxes = [ax.yaxis.label.get_window_extent(renderer) for ax in (ax_a, ax_d)]

        tick_boxes = []
        for ax in (ax_d, ax_e, ax_f):
            vis_x = [lbl.get_window_extent(renderer) for lbl in ax.get_xticklabels() if lbl.get_visible()]
            vis_x.sort(key=lambda b: b.x0)
            self.assertEqual(len(vis_x), 3)
            for prev, curr in zip(vis_x, vis_x[1:]):
                self.assertLess(prev.x1, curr.x0)
            tick_boxes.extend(vis_x)
        for ax in (ax_a, ax_d):
            vis_y = [lbl.get_window_extent(renderer) for lbl in ax.get_yticklabels() if lbl.get_visible()]
            vis_y.sort(key=lambda b: b.y0)
            self.assertGreaterEqual(len(vis_y), 2)
            for prev, curr in zip(vis_y, vis_y[1:]):
                self.assertLess(prev.y1, curr.y0)
            tick_boxes.extend(vis_y)

        # Nothing clipped outside figure bounds
        all_checked = (
            ax_boxes + [suptitle_box, legend_box, foot_box, xlabel_box]
            + title_boxes + ylabel_boxes + tick_boxes
        )
        for box in all_checked:
            self.assertGreaterEqual(box.x0, fig_box.x0 - 1.0)
            self.assertLessEqual(box.x1, fig_box.x1 + 1.0)
            self.assertGreaterEqual(box.y0, fig_box.y0 - 1.0)
            self.assertLessEqual(box.y1, fig_box.y1 + 1.0)

        # Top-row panel titles fit within their own panel widths and do not collide
        for tb, ab in zip(title_boxes[:3], ax_boxes[:3]):
            self.assertLessEqual(tb.x1, ab.x1 + 1.0)
        self.assertFalse(_boxes_overlap(title_boxes[0], title_boxes[1]))
        self.assertFalse(_boxes_overlap(title_boxes[1], title_boxes[2]))

        # Zero overlap among suptitle, legend, panel titles, axes, tick labels, axis labels, and footnote
        self.assertFalse(_boxes_overlap(suptitle_box, legend_box))
        for other in ax_boxes + title_boxes + tick_boxes + ylabel_boxes + [xlabel_box, foot_box]:
            self.assertFalse(_boxes_overlap(suptitle_box, other))
            self.assertFalse(_boxes_overlap(legend_box, other))
        for tb in title_boxes:
            for ab in ax_boxes:
                self.assertFalse(_boxes_overlap(tb, ab))
            for other in tick_boxes + ylabel_boxes + [xlabel_box, foot_box]:
                self.assertFalse(_boxes_overlap(tb, other))
        for lbl_box in [xlabel_box] + ylabel_boxes:
            for other in ax_boxes + tick_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(lbl_box, other))
        self.assertLessEqual(foot_box.x1, ax_boxes[2].x1 + 1.0)
        for other in ax_boxes + tick_boxes:
            self.assertFalse(_boxes_overlap(foot_box, other))

    def test_png_output_and_repeat_write_refusal(self):
        png = PT.render_png_bytes(PT.build_figure(self._build_synthetic_data()))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertNotIn(b"Software", png)
        expected_dims = (round(PT.FIG_SIZE[0] * PT.FIG_DPI), round(PT.FIG_SIZE[1] * PT.FIG_DPI))
        self.assertEqual(struct.unpack(">II", png[16:24]), expected_dims)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fresh_out"
            written = PT.write_png(out_dir, png)
            self.assertEqual(written, out_dir / "transfer_steps.png")
            self.assertEqual(list(out_dir.iterdir()), [written])
            self.assertEqual(written.read_bytes(), png)
            with self.assertRaises(FileExistsError):
                PT.write_png(out_dir, png)

    def test_cli_happy_path_and_repeat_rejection(self):
        expected_dims = (round(PT.FIG_SIZE[0] * PT.FIG_DPI), round(PT.FIG_SIZE[1] * PT.FIG_DPI))
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bands.csv"
            digest = _write_csv(csv_path, _make_synthetic_csv(scrambled=True, include_extra=True))
            cli_out = Path(tmp) / "cli_fresh_out"

            with mock.patch.object(PT, "EXPECTED_SHA256", digest):
                err_ok = io.StringIO()
                with mock.patch("sys.stderr", err_ok):
                    rc_ok = PT.main(["--input", str(csv_path), "--out", str(cli_out)])
                self.assertEqual(rc_ok, 0)
                self.assertEqual(err_ok.getvalue(), "")

                target = cli_out / "transfer_steps.png"
                self.assertEqual(list(cli_out.iterdir()), [target])
                cli_png = target.read_bytes()
                self.assertTrue(cli_png.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertNotIn(b"Software", cli_png)
                self.assertEqual(struct.unpack(">II", cli_png[16:24]), expected_dims)

                err_repeat = io.StringIO()
                with mock.patch("sys.stderr", err_repeat):
                    rc_repeat = PT.main(["--input", str(csv_path), "--out", str(cli_out)])
                self.assertEqual(rc_repeat, 2)
                self.assertNotIn(tmp, err_repeat.getvalue())
                self.assertEqual(target.read_bytes(), cli_png)


if __name__ == "__main__":
    unittest.main()
