"""Synthetic unit tests for scripts/plot_season_interaction.py."""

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
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_season_interaction.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_season_interaction", str(SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_season_interaction module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PS = _load_module()

CSV_HEADER = ",".join(PS.REQUIRED_COLUMNS)
TAIL_FIELDS = "0.0,0.0,0.0,0.0,17,3,10000,20261225,year_sync_circular_block_3y_10000_seed20261225"

SENTINELS = {
    ("ham", "r"): (0.812345, 0.123456, 0.567890),
    ("post", "r"): (0.934059, 0.234567, 0.678901),
    ("xro", "r"): (0.945678, 0.345678, 0.723456),
    ("xro-post", "rmse"): (-0.185000, 0.145000, -0.095000),
}


def _row(scope_type, scope, cells, qty, metric, season, month, n_years, value):
    return "%s,%s,%s,%s,%s,%s,%s,%s,%.6f,%s" % (
        scope_type, scope, cells, qty, metric, season, month, n_years, value, TAIL_FIELDS,
    )


def _make_synthetic_csv(cross_half=True, scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.extend([
            _row("band", "2-6", 60, "post", "r", "JFM", 1, 34, 0.85),
            _row("band", "13-23", 132, "xro-post", "rmse", "DJF", 12, 34, -0.05),
            _row("lead", "2", 1, "post-ham", "r", "JFM", 1, 34, 0.10),
            _row("lead", "2", 1, "xro-ham", "rmse", "JFM", 1, 34, -0.12),
            _row("lead", "2", 1, "ham", "rmse", "JFM", 1, 34, 0.35),
            _row("lead", "2", 1, "post", "nrmse", "JFM", 1, 34, 0.40),
            _row("lead", "2", 1, "xro-post", "r", "JFM", 1, 34, 0.03),
            _row("lead", "1", 1, "post", "r", "JFM", 1, 34, 0.98),
            _row("lead", "24", 1, "xro", "r", "DJF", 12, 34, 0.20),
        ])
    core = []
    panel_offsets = {("ham", "r"): -0.06, ("post", "r"): 0.02, ("xro", "r"): 0.08}
    for qty, metric in PS.PANEL_KEYS:
        s_top_left, s_bot_right, s_lead7 = SENTINELS[(qty, metric)]
        for month_idx, season in enumerate(PS.SEASONS):
            month = month_idx + 1
            for lead_idx, lead in enumerate(PS.LEADS):
                if metric == "r":
                    if cross_half:
                        val = 0.86 + panel_offsets[(qty, metric)] - 0.032 * lead_idx - 0.012 * abs(month_idx - 5.5)
                        val = max(-0.08, min(0.98, val))
                    else:
                        val = 0.72 + 0.008 * (21 - lead_idx) - 0.004 * month_idx
                else:
                    val = -0.22 + 0.020 * lead_idx + 0.015 * ((month_idx % 4) - 1.5)
                    val = max(-0.28, min(0.28, val))
                if cross_half and month == 1 and lead == 2:
                    val = s_top_left
                elif cross_half and month == 12 and lead == 23:
                    val = s_bot_right
                elif cross_half and month == 7 and lead == 7:
                    val = s_lead7
                core.append(_row("lead", str(lead), 1, qty, metric, season, month, 34, val))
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
            PS.EXPECTED_SHA256,
            "84bfdd7e3bd6ab07581da78ad0b168459713a78619c9d15bf379dead4c01358a",
        )

    def test_verify_and_read_input_checks_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.csv"
            with self.assertRaises(FileNotFoundError) as ctx_miss:
                PS.verify_and_read_input(missing)
            self.assertNotIn(tmp, str(ctx_miss.exception))

            as_dir = Path(tmp) / "some_dir"
            as_dir.mkdir()
            with self.assertRaises(OSError) as ctx_dir:
                PS.verify_and_read_input(as_dir)
            self.assertNotIn(tmp, str(ctx_dir.exception))

            csv_path = Path(tmp) / "season_profiles.csv"
            csv_text = _make_synthetic_csv()
            digest = _write_csv(csv_path, csv_text, newline="\n")
            with mock.patch.object(PS, "EXPECTED_SHA256", digest):
                self.assertEqual(PS.verify_and_read_input(csv_path), csv_text)

                orig = csv_path.read_bytes()
                csv_path.write_bytes(orig + b" ")
                with self.assertRaises(ValueError) as ctx_tamper:
                    PS.verify_and_read_input(csv_path)
                self.assertNotIn(tmp, str(ctx_tamper.exception))

                csv_path.write_bytes(orig.replace(b"\n", b"\r\n"))
                with self.assertRaises(ValueError) as ctx_crlf:
                    PS.verify_and_read_input(csv_path)
                self.assertNotIn(tmp, str(ctx_crlf.exception))

            bad_utf8 = b"\xff\xfe\x80\x81"
            csv_path.write_bytes(bad_utf8)
            bad_digest = hashlib.sha256(bad_utf8).hexdigest()
            with mock.patch.object(PS, "EXPECTED_SHA256", bad_digest):
                with self.assertRaises(ValueError) as ctx_utf8:
                    PS.verify_and_read_input(csv_path)
                self.assertIn("Invalid UTF-8", str(ctx_utf8.exception))
                self.assertNotIn(tmp, str(ctx_utf8.exception))

    def test_scrambled_and_unrelated_rows_parsed_cleanly(self):
        grids = PS.parse_season_profiles_csv(_make_synthetic_csv(scrambled=True, include_extra=True))
        self.assertEqual(set(grids.keys()), set(PS.PANEL_KEYS))
        for panel_key in PS.PANEL_KEYS:
            grid = grids[panel_key]
            self.assertEqual(len(grid), 12)
            self.assertTrue(all(len(row) == 22 for row in grid))
            s_top_left, s_bot_right, s_lead7 = SENTINELS[panel_key]
            self.assertAlmostEqual(grid[0][0], s_top_left, places=6)
            self.assertAlmostEqual(grid[11][21], s_bot_right, places=6)
            self.assertAlmostEqual(grid[6][5], s_lead7, places=6)

    def test_parsing_validation_failures(self):
        base = _make_synthetic_csv(include_extra=False)
        lines = base.strip().splitlines()

        # Duplicate cell key
        with self.assertRaises(ValueError):
            PS.parse_season_profiles_csv("\n".join(lines + [lines[1]]) + "\n")

        # Missing cell (incomplete 12 x 22)
        with self.assertRaises(ValueError):
            PS.parse_season_profiles_csv("\n".join(lines[:-1]) + "\n")

        # Wrong cells / n_years / mismatched season / out-of-range month
        for col_idx, bad_val in (
            (2, "2"),
            (7, "33"),
            (5, "FMA"),
            (6, "0"),
            (6, "13"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PS.parse_season_profiles_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad strict integers (floats, signs, leading zeros, non-digits)
        for col_idx, bad_int in (
            (1, "2.0"),
            (1, "+2"),
            (1, "-2"),
            (1, "02"),
            (1, "two"),
            (2, "1.0"),
            (6, "1.0"),
            (6, "01"),
            (7, "34.0"),
        ):
            parts = lines[1].split(",")
            parts[col_idx] = bad_int
            with self.assertRaises(ValueError):
                PS.parse_season_profiles_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # |r| > 1 and non-finite float values
        for bad_val in ("1.05", "-1.05", "nan", "inf", "-inf", "abc"):
            parts = lines[1].split(",")
            parts[8] = bad_val
            with self.assertRaises(ValueError):
                PS.parse_season_profiles_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

        # Bad header: empty, duplicate column, missing required column
        with self.assertRaises(ValueError):
            PS.parse_season_profiles_csv("")
        with self.assertRaises(ValueError):
            PS.parse_season_profiles_csv(lines[0] + ",scope\n" + lines[1] + ",2\n")
        missing_col_header = ",".join(PS.REQUIRED_COLUMNS[:-1])
        with self.assertRaises(ValueError):
            PS.parse_season_profiles_csv(missing_col_header + "\n" + lines[1] + "\n")

        # Malformed row width: extra column and short row
        with self.assertRaises(ValueError):
            PS.parse_season_profiles_csv("\n".join([lines[0], lines[1] + ",extra"] + lines[2:]) + "\n")
        short_row = ",".join(lines[1].split(",")[:-1])
        with self.assertRaises(ValueError):
            PS.parse_season_profiles_csv("\n".join([lines[0], short_row] + lines[2:]) + "\n")


class TestSafetyAndStaticHygiene(unittest.TestCase):
    def test_cli_defaults_and_no_bypass_flags(self):
        args = PS.parse_args(["--out", "fresh_dir"])
        self.assertEqual(args.input, Path("results/nino34/season_interaction/season_profiles.csv"))
        self.assertEqual(args.out, Path("fresh_dir"))

        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_req:
                PS.parse_args([])
            self.assertEqual(ctx_req.exception.code, 2)

        for flag in ("--force", "--overwrite", "--skip-sha256", "--no-verify"):
            with mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    PS.parse_args(["--out", "new_dir", flag])
                self.assertEqual(ctx.exception.code, 2)

    def test_non_overwrite_and_cli_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "season_profiles.csv"
            _write_csv(csv_path, _make_synthetic_csv())

            existing_dir = Path(tmp) / "existing_out"
            existing_dir.mkdir()
            sentinel = existing_dir / "season_landscape.png"
            sentinel.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                PS.write_png(existing_dir, b"new-bytes")
            self.assertEqual(sentinel.read_bytes(), b"keep-me")

            err_dir = io.StringIO()
            with mock.patch("sys.stderr", err_dir):
                rc_dir = PS.main(["--input", str(csv_path), "--out", str(existing_dir)])
            self.assertEqual(rc_dir, 2)
            self.assertEqual(sentinel.read_bytes(), b"keep-me")
            self.assertNotIn(tmp, err_dir.getvalue())

            existing_file = Path(tmp) / "existing_file"
            existing_file.write_bytes(b"keep-file")
            with self.assertRaises(FileExistsError):
                PS.write_png(existing_file, b"new-bytes")
            self.assertEqual(existing_file.read_bytes(), b"keep-file")

            err_file = io.StringIO()
            with mock.patch("sys.stderr", err_file):
                rc_file = PS.main(["--input", str(csv_path), "--out", str(existing_file)])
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
                    PS.write_png(broken_link, b"new-bytes")

            brand_new = Path(tmp) / "never_created"
            err_sha = io.StringIO()
            with mock.patch("sys.stderr", err_sha):
                rc_sha = PS.main(["--input", str(csv_path), "--out", str(brand_new)])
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
                    PS.write_png(nested_out, b"\x89PNG\r\n\x1a\npartial-payload")
            self.assertFalse((nested_out / "season_landscape.png").exists())
            self.assertFalse(nested_out.exists())
            self.assertFalse(nested_out.parent.exists())
            self.assertTrue(Path(tmp).exists())

            cli_out = Path(tmp) / "cli_parent" / "cli_out"
            err = io.StringIO()
            with mock.patch.object(PS, "load_verified_data", return_value={}), \
                    mock.patch.object(PS, "build_figure", return_value=object()), \
                    mock.patch.object(PS, "render_png_bytes", return_value=b"\x89PNG\r\n\x1a\npayload"), \
                    mock.patch("builtins.open", side_effect=_failing_open), \
                    mock.patch("sys.stderr", err):
                rc = PS.main(["--input", str(Path(tmp) / "unused.csv"), "--out", str(cli_out)])
            self.assertEqual(rc, 2)
            self.assertFalse((cli_out / "season_landscape.png").exists())
            self.assertFalse(cli_out.exists())
            self.assertFalse(cli_out.parent.exists())
            self.assertNotIn(tmp, err.getvalue())

    def test_static_compatibility_and_hygiene(self):
        src = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        line_count = len(src.splitlines())
        self.assertGreaterEqual(line_count, 170)
        self.assertLessEqual(line_count, 260)
        forbidden_tokens = (
            "pyplot", "scipy", "ncols=", 'layout="constrained"', "layout='constrained'",
            "get_layout_engine", "cm.get_cmap", "get_cmap", ".collections",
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

    def _build_synthetic_data(self, cross_half=True):
        return PS.parse_season_profiles_csv(_make_synthetic_csv(cross_half=cross_half, scrambled=True))

    def test_axes_orientation_colorbars_contours_and_ticks(self):
        data = self._build_synthetic_data(cross_half=True)
        fig = PS.build_figure(data)
        fig.canvas.draw()

        self.assertEqual(len(fig.axes), 6)
        ax_a, ax_b, ax_c, ax_d, cax_top, cax_bot = fig.axes
        heat_axes = (ax_a, ax_b, ax_c, ax_d)

        for ax, (panel_key, _title) in zip(heat_axes, PS.PANEL_SPECS):
            self.assertEqual(len(ax.images), 1)
            im = ax.images[0]
            arr = im.get_array()
            self.assertEqual(arr.shape, (12, 22))
            s_top_left, s_bot_right, s_lead7 = SENTINELS[panel_key]
            self.assertAlmostEqual(float(arr[0, 0]), s_top_left, places=6)
            self.assertAlmostEqual(float(arr[11, 21]), s_bot_right, places=6)
            self.assertAlmostEqual(float(arr[6, 5]), s_lead7, places=6)
            self.assertEqual(ax.get_xlim(), (1.5, 23.5))
            self.assertEqual(ax.get_ylim(), (11.5, -0.5))

            guide_xs = sorted({round(float(ln.get_xdata()[0]), 3) for ln in ax.lines})
            self.assertEqual(guide_xs, [6.5, 7.5])

            xticks = [int(round(t)) for t in ax.get_xticks()]
            self.assertTrue(all(2 <= t <= 23 for t in xticks))
            self.assertEqual(xticks[0], 2)
            self.assertEqual(xticks[-1], 23)
            self.assertIn(7, xticks)
            self.assertTrue(all(b - a >= 2 for a, b in zip(xticks, xticks[1:])))

        # Color scales and colormaps
        for ax in (ax_a, ax_b, ax_c):
            im = ax.images[0]
            self.assertEqual(im.get_clim(), (-0.1, 1.0))
            self.assertEqual(im.get_cmap().name, "viridis")
            self.assertEqual(len(ax.collections), 1)
            contour_artist = ax.collections[0]
            self.assertGreater(len(contour_artist.get_paths()), 0)
            if hasattr(contour_artist, "levels"):
                self.assertEqual([float(v) for v in contour_artist.levels], [0.5])

        im_d = ax_d.images[0]
        self.assertEqual(im_d.get_clim(), (-0.30, 0.30))
        self.assertEqual(len(ax_d.collections), 0)
        cmap_d = im_d.get_cmap()
        r0, _g0, b0, _a0 = cmap_d(0.0)
        rm, gm, bm, _am = cmap_d(0.5)
        r1, _g1, b1, _a1 = cmap_d(1.0)
        self.assertGreater(b0, r0)
        self.assertAlmostEqual(rm, 1.0, places=6)
        self.assertAlmostEqual(gm, 1.0, places=6)
        self.assertAlmostEqual(bm, 1.0, places=6)
        self.assertGreater(r1, b1)

        # Top colorbar has white 0.5 marker line
        self.assertTrue(any(list(ln.get_ydata()) == [0.5, 0.5] for ln in cax_top.lines))
        self.assertEqual(cax_top.get_ylim(), (-0.1, 1.0))
        self.assertEqual(cax_bot.get_ylim(), (-0.30, 0.30))

        # Tick label visibility and bold lead-7 label on bottom row
        for ax in (ax_a, ax_b):
            self.assertFalse(any(lbl.get_visible() for lbl in ax.get_xticklabels()))
        for ax in (ax_c, ax_d):
            vis_x = [lbl for lbl in ax.get_xticklabels() if lbl.get_visible()]
            self.assertEqual(len(vis_x), len(PS.LEAD_TICKS))
            lbl_7 = [lbl for lbl in vis_x if lbl.get_text() == "7"][0]
            self.assertIn(str(lbl_7.get_fontweight()).lower(), ("bold", "700"))
        for ax in (ax_a, ax_c):
            vis_y = [lbl.get_text() for lbl in ax.get_yticklabels() if lbl.get_visible()]
            self.assertEqual(vis_y, list(PS.SEASONS))
        for ax in (ax_b, ax_d):
            self.assertFalse(any(lbl.get_visible() for lbl in ax.get_yticklabels()))

    def test_no_contour_edge_case_does_not_crash(self):
        data = self._build_synthetic_data(cross_half=False)
        fig = PS.build_figure(data)
        fig.canvas.draw()
        for ax in fig.axes[:4]:
            self.assertEqual(len(ax.collections), 0)
        png = PS.render_png_bytes(fig)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_text_hygiene_and_layout_bounding_boxes(self):
        fig = PS.build_figure(self._build_synthetic_data(cross_half=True))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox

        ax_a, ax_b, ax_c, ax_d, cax_top, cax_bot = fig.axes
        heat_axes = (ax_a, ax_b, ax_c, ax_d)
        cbar_axes = (cax_top, cax_bot)

        # Collect titles and verify exact text
        title_artists = []
        for ax, (_key, expected_title) in zip(heat_axes, PS.PANEL_SPECS):
            found = [
                cand for cand in (getattr(ax, "_left_title", None), ax.title, getattr(ax, "_right_title", None))
                if cand is not None and cand.get_text().strip()
            ]
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].get_text(), expected_title)
            title_artists.append(found[0])

        # Verify English-only text hygiene across EVERY text artist in the figure
        all_texts = list(fig.texts) + list(title_artists)
        for ax in fig.axes:
            all_texts.extend([ax.xaxis.label, ax.yaxis.label])
            all_texts.extend(ax.texts)
            all_texts.extend(lbl for lbl in ax.get_xticklabels() if lbl.get_visible())
            all_texts.extend(lbl for lbl in ax.get_yticklabels() if lbl.get_visible())
        for artist in all_texts:
            txt = artist.get_text()
            self.assertIsNone(re.search(r"[\u4e00-\u9fff]", txt), msg="Chinese text found: %r" % txt)
            self.assertNotIn(":", txt, msg="Colon found in text: %r" % txt)
            self.assertNotIn(";", txt, msg="Semicolon found in text: %r" % txt)
            self.assertIsNone(re.search(r"\bnot\b", txt, re.IGNORECASE), msg="Forbidden word 'not': %r" % txt)
            self.assertNotIn("rather than", txt.lower(), msg="Forbidden phrase found: %r" % txt)

        # Footnote and panel-d colorbar content checks
        self.assertEqual(len(fig.texts), 1)
        foot_txt = fig.texts[0].get_text()
        for token in ("1984", "2017", "34", "0.5", "blue", "lower error", "lead 7"):
            self.assertIn(token, foot_txt.lower())
        self.assertIn("blue", cax_bot.yaxis.label.get_text().lower())

        # Alignment of all 4 heatmap boxes and 2 colorbar boxes
        heat_boxes = [ax.get_window_extent(renderer) for ax in heat_axes]
        cbar_boxes = [ax.get_window_extent(renderer) for ax in cbar_axes]
        for box in heat_boxes[1:]:
            self.assertAlmostEqual(box.width, heat_boxes[0].width, delta=1.0)
            self.assertAlmostEqual(box.height, heat_boxes[0].height, delta=1.0)
        self.assertAlmostEqual(heat_boxes[0].x0, heat_boxes[2].x0, delta=1.0)
        self.assertAlmostEqual(heat_boxes[1].x0, heat_boxes[3].x0, delta=1.0)
        self.assertAlmostEqual(heat_boxes[0].y0, heat_boxes[1].y0, delta=1.0)
        self.assertAlmostEqual(heat_boxes[2].y0, heat_boxes[3].y0, delta=1.0)
        self.assertAlmostEqual(cbar_boxes[0].y0, heat_boxes[0].y0, delta=1.0)
        self.assertAlmostEqual(cbar_boxes[0].y1, heat_boxes[0].y1, delta=1.0)
        self.assertAlmostEqual(cbar_boxes[1].y0, heat_boxes[2].y0, delta=1.0)
        self.assertAlmostEqual(cbar_boxes[1].y1, heat_boxes[2].y1, delta=1.0)

        # Nothing clipped outside figure bounds
        title_boxes = [t.get_window_extent(renderer) for t in title_artists]
        foot_box = fig.texts[0].get_window_extent(renderer)
        xlabel_boxes = [ax.xaxis.label.get_window_extent(renderer) for ax in (ax_c, ax_d)]
        ylabel_boxes = [ax.yaxis.label.get_window_extent(renderer) for ax in (ax_a, ax_c)]
        cbar_label_boxes = [cax.yaxis.label.get_window_extent(renderer) for cax in cbar_axes]
        cbar_tick_boxes = [
            lbl.get_window_extent(renderer)
            for cax in cbar_axes
            for lbl in cax.get_yticklabels()
            if lbl.get_visible() and lbl.get_text().strip()
        ]
        self.assertEqual(len(cbar_tick_boxes), len(PS.CORR_TICKS) + len(PS.DIFF_TICKS))
        all_checked = (
            heat_boxes + cbar_boxes + title_boxes + [foot_box]
            + xlabel_boxes + ylabel_boxes + cbar_label_boxes + cbar_tick_boxes
        )
        for box in all_checked:
            self.assertGreaterEqual(box.x0, fig_box.x0 - 1.0)
            self.assertLessEqual(box.x1, fig_box.x1 + 1.0)
            self.assertGreaterEqual(box.y0, fig_box.y0 - 1.0)
            self.assertLessEqual(box.y1, fig_box.y1 + 1.0)

        # Titles fit within their own panel widths and do not collide
        for tb, hb in zip(title_boxes, heat_boxes):
            self.assertLessEqual(tb.x1, hb.x1 + 1.0)
        self.assertFalse(_boxes_overlap(title_boxes[0], title_boxes[1]))
        self.assertFalse(_boxes_overlap(title_boxes[2], title_boxes[3]))

        # Adjacent x-tick labels on bottom row and y-tick labels on left column do not overlap
        heat_tick_boxes = []
        for ax in (ax_c, ax_d):
            vis_x = [lbl.get_window_extent(renderer) for lbl in ax.get_xticklabels() if lbl.get_visible()]
            vis_x.sort(key=lambda b: b.x0)
            for b in vis_x:
                self.assertGreaterEqual(b.x0, fig_box.x0 - 1.0)
                self.assertLessEqual(b.x1, fig_box.x1 + 1.0)
                self.assertGreaterEqual(b.y0, fig_box.y0 - 1.0)
            for prev, curr in zip(vis_x, vis_x[1:]):
                self.assertLess(prev.x1, curr.x0)
            heat_tick_boxes.extend(vis_x)
        for ax in (ax_a, ax_c):
            vis_y = [lbl.get_window_extent(renderer) for lbl in ax.get_yticklabels() if lbl.get_visible()]
            vis_y.sort(key=lambda b: b.y0)
            for b in vis_y:
                self.assertGreaterEqual(b.x0, fig_box.x0 - 1.0)
                self.assertGreaterEqual(b.y0, fig_box.y0 - 1.0)
                self.assertLessEqual(b.y1, fig_box.y1 + 1.0)
            for prev, curr in zip(vis_y, vis_y[1:]):
                self.assertLess(prev.y1, curr.y0)
            heat_tick_boxes.extend(vis_y)

        # Colorbars, their ticks, and labels stay strictly clear of heatmaps, ticks, titles, footnote, and each other
        cbar_all = cbar_boxes + cbar_label_boxes + cbar_tick_boxes
        for cb_box in cbar_all:
            for other in heat_boxes + title_boxes + xlabel_boxes + ylabel_boxes + heat_tick_boxes + [foot_box]:
                self.assertFalse(_boxes_overlap(cb_box, other))
        self.assertFalse(_boxes_overlap(cbar_label_boxes[0], cbar_label_boxes[1]))
        for ct_box in cbar_tick_boxes:
            for cl_box in cbar_label_boxes:
                self.assertFalse(_boxes_overlap(ct_box, cl_box))

        # Axis labels stay strictly clear of heatmap tick labels
        for lbl_box in xlabel_boxes + ylabel_boxes:
            for tk_box in heat_tick_boxes:
                self.assertFalse(_boxes_overlap(lbl_box, tk_box))

        # Footnote stays aligned within figure content block and does not overlap titles/xlabels/axes
        self.assertLessEqual(foot_box.x1, cbar_boxes[0].x1 + 1.0)
        for other in heat_boxes + title_boxes + xlabel_boxes + ylabel_boxes + heat_tick_boxes:
            self.assertFalse(_boxes_overlap(foot_box, other))
        for tb in title_boxes:
            for hb in heat_boxes:
                self.assertFalse(_boxes_overlap(tb, hb))
        for xb in xlabel_boxes:
            for hb in heat_boxes:
                self.assertFalse(_boxes_overlap(xb, hb))

    def test_png_output_and_repeat_write_refusal(self):
        png = PS.render_png_bytes(PS.build_figure(self._build_synthetic_data(cross_half=True)))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", png[16:24]), (2200, 1500))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fresh_out"
            written = PS.write_png(out_dir, png)
            self.assertEqual(written, out_dir / "season_landscape.png")
            self.assertEqual(written.read_bytes(), png)
            with self.assertRaises(FileExistsError):
                PS.write_png(out_dir, png)


if __name__ == "__main__":
    unittest.main()
