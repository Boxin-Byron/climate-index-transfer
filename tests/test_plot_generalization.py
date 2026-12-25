"""Synthetic unit tests for scripts/plot_generalization.py."""

import ast
import hashlib
import importlib.util
import io
from pathlib import Path
import re
import struct
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_generalization.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_generalization", str(SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_generalization module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PG = _load_module()

BANDS_HEADER = "band,epoch,cells,n_train,train_rmse,train_r,n_val,val_rmse,val_r"
PAIRED_HEADER = (
    "lead,epoch_a,epoch_b,contrast_role,cells,n_val,block_years,draws,"
    "val_rmse_a,val_rmse_b,delta_val_rmse,ci_low,ci_high,train_delta_rmse"
)
SUMMARY_HEADER = "period,stage,task,feature_set,target,lead,n_seasons,n_eval_years,r,rmse"


def _make_bands_csv(val_below_train=False, crossing=False, scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.append("2-6,0,60,74,0.52,0.74,23,0.47,0.79")
        rows.append("7-12,10,72,74,0.61,0.65,23,0.66,0.60")
        rows.append("13-23,99,132,74,0.30,0.90,23,0.90,0.40")
    train_vals = [0.760, 0.700, 0.630, 0.560, 0.450, 0.340]
    val_vals = [0.842, 0.785, 0.741, 0.719, 0.698, 0.754]
    if val_below_train:
        train_vals = [0.820, 0.790, 0.760, 0.740, 0.710, 0.690]
        val_vals = [0.640, 0.625, 0.610, 0.595, 0.580, 0.605]
    elif crossing:
        train_vals = [0.935, 0.818, 0.712, 0.638, 0.452, 0.142]
        val_vals = [0.861, 0.831, 0.768, 0.731, 0.714, 0.769]
    core = []
    for ep, tr, va in zip(PG.EPOCHS, train_vals, val_vals):
        core.append("13-23,%d,132,74,%.6f,0.60,23,%.6f,0.55" % (ep, tr, va))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([BANDS_HEADER] + rows) + "\n"


def _make_paired_csv(point_outside_ci=False, scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.append("2,1,0,vs_0,12,23,3,10000,0.35,0.33,0.02,0.005,0.04,-0.05")
        rows.append("1,10,0,net_10_minus_0,12,23,3,10000,0.30,0.31,-0.01,-0.03,0.01,-0.04")
    core = []
    for idx, ld in enumerate(PG.LEADS):
        d1 = -0.02 - 0.006 * idx
        lo1, hi1 = d1 - 0.04, d1 + 0.04
        if point_outside_ci and ld == 12:
            lo1, hi1 = d1 + 0.01, d1 + 0.05
        core.append(
            "%d,10,0,net_10_minus_0,12,23,3,10000,0.60,0.70,%.6f,%.6f,%.6f,-0.12"
            % (ld, d1, lo1, hi1)
        )
        d2 = 0.01 + 0.004 * idx
        core.append(
            "%d,20,10,post10_20_minus_10,12,23,3,10000,0.65,0.60,%.6f,%.6f,%.6f,-0.08"
            % (ld, d2, d2 - 0.03, d2 + 0.035)
        )
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([PAIRED_HEADER] + rows) + "\n"


def _make_summary_csv(scrambled=False, include_extra=True):
    rows = []
    if include_extra:
        rows.append("soda_dev,pre,decode,spatial32,T,2,12,23,0.95,0.20")
        rows.append("godas_eval,pre,decode,spatial32,T,2,12,34,0.90,0.25")
        rows.append("godas_eval,post,forecast,spatial32,T,2,12,34,0.50,0.55")
        rows.append("godas_eval,post,decode,other32,T,2,12,34,0.80,0.30")
        rows.append("godas_eval,post,decode,spatial32,NINO4,2,12,34,0.82,0.28")
    core = []
    bases = {
        ("T", "spatial96_ref"): 0.96,
        ("T", "spatial32"): 0.91,
        ("T", "temporal32"): 0.78,
        ("H", "spatial96_ref"): 0.62,
        ("H", "spatial32"): 0.44,
        ("H", "temporal32"): 0.16,
    }
    for target in PG.DECODE_TARGETS:
        for feat in PG.FEATURE_KEYS:
            base = bases[(target, feat)]
            for idx, ld in enumerate(PG.LEADS):
                val = max(-0.95, min(0.99, base - 0.008 * idx))
                core.append("godas_eval,post,decode,%s,%s,%d,12,34,%.6f,0.30" % (feat, target, ld, val))
    if scrambled:
        core.reverse()
    rows.extend(core)
    return "\n".join([SUMMARY_HEADER] + rows) + "\n"


def _write_synthetic_tree(root, newline="\n"):
    mapping = {
        "transfer_curve/bands.csv": _make_bands_csv(),
        "transfer_curve/paired_leads.csv": _make_paired_csv(),
        "memory_probes/lead_summary.csv": _make_summary_csv(),
    }
    digests = {}
    for rel, content in mapping.items():
        raw = content.replace("\n", newline).encode("utf-8")
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        digests[rel] = hashlib.sha256(raw).hexdigest()
    return digests


class TestVerificationAndParsing(unittest.TestCase):
    def test_expected_sha256_whitelist_exact(self):
        self.assertEqual(
            PG.EXPECTED_SHA256,
            {
                "transfer_curve/bands.csv": (
                    "d5f5b7d96d5e7c5360a369507cd1d1ddd213468276d1363a27bdfe2af9f875bd"
                ),
                "transfer_curve/paired_leads.csv": (
                    "89766ce40a0abe9e729a1e82f16bfc98d87654085ccbc09de2efa6d1ed61a251"
                ),
                "memory_probes/lead_summary.csv": (
                    "e7a5af49df93a085e546ee201edc84da94695f58034f54961b2bd4a0fd0cbd99"
                ),
            },
        )

    def test_verify_and_read_inputs_checks_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "missing_root"
            with self.assertRaises(FileNotFoundError) as ctx:
                PG.verify_and_read_inputs(root)
            self.assertNotIn(tmp, str(ctx.exception))

            root.mkdir()
            with self.assertRaises(FileNotFoundError) as ctx_missing:
                PG.verify_and_read_inputs(root)
            self.assertNotIn(tmp, str(ctx_missing.exception))

            digests = _write_synthetic_tree(root, newline="\n")
            with mock.patch.object(PG, "EXPECTED_SHA256", digests):
                texts = PG.verify_and_read_inputs(root)
                self.assertEqual(set(texts.keys()), set(digests.keys()))

                # Tampered single byte must fail.
                bands_path = root / "transfer_curve/bands.csv"
                orig = bands_path.read_bytes()
                bands_path.write_bytes(orig + b" ")
                with self.assertRaises(ValueError) as ctx_tamper:
                    PG.verify_and_read_inputs(root)
                self.assertNotIn(tmp, str(ctx_tamper.exception))

                # CRLF vs LF mismatch must fail.
                bands_path.write_bytes(orig.replace(b"\n", b"\r\n"))
                with self.assertRaises(ValueError):
                    PG.verify_and_read_inputs(root)

            # Invalid UTF-8 bytes with matching SHA-256 must fail cleanly without path leak.
            bad_utf8 = b"\xff\xfe\x80\x81"
            bands_path.write_bytes(bad_utf8)
            digests_bad_utf8 = dict(digests)
            digests_bad_utf8["transfer_curve/bands.csv"] = hashlib.sha256(bad_utf8).hexdigest()
            with mock.patch.object(PG, "EXPECTED_SHA256", digests_bad_utf8):
                with self.assertRaises(ValueError) as ctx_utf8:
                    PG.verify_and_read_inputs(root)
                self.assertIn("Invalid UTF-8", str(ctx_utf8.exception))
                self.assertNotIn(tmp, str(ctx_utf8.exception))

    def test_scrambled_and_unrelated_rows_parsed_cleanly(self):
        bands = PG.parse_bands_csv(_make_bands_csv(scrambled=True, include_extra=True))
        self.assertEqual(len(bands["train_rmse"]), 6)
        self.assertAlmostEqual(bands["val_rmse"][0], 0.842)
        self.assertAlmostEqual(bands["val_rmse"][-1], 0.754)

        paired = PG.parse_paired_leads_csv(_make_paired_csv(scrambled=True, include_extra=True))
        self.assertEqual(len(paired[(10, 0)]["delta"]), 22)
        self.assertAlmostEqual(paired[(10, 0)]["delta"][0], -0.02)
        self.assertAlmostEqual(paired[(20, 10)]["delta"][-1], 0.01 + 0.004 * 21)

        decode = PG.parse_lead_summary_csv(_make_summary_csv(scrambled=True, include_extra=True))
        self.assertEqual(len(decode), 6)
        self.assertAlmostEqual(decode[("T", "spatial96_ref")][0], 0.96)
        self.assertAlmostEqual(decode[("H", "temporal32")][0], 0.16)

    def test_bands_validation_failures(self):
        base = _make_bands_csv(include_extra=False)
        lines = base.strip().splitlines()
        # Duplicate key
        with self.assertRaises(ValueError):
            PG.parse_bands_csv("\n".join(lines + [lines[1]]) + "\n")
        # Missing epoch
        with self.assertRaises(ValueError):
            PG.parse_bands_csv("\n".join(lines[:-1]) + "\n")
        # Non-finite value
        with self.assertRaises(ValueError):
            PG.parse_bands_csv(base.replace("0.842000", "nan", 1))
        with self.assertRaises(ValueError):
            PG.parse_bands_csv(base.replace("0.760000", "inf", 1))
        # Negative RMSE
        with self.assertRaises(ValueError):
            PG.parse_bands_csv(base.replace("0.842000", "-0.01", 1))
        # Wrong cells / n_train / n_val
        with self.assertRaises(ValueError):
            PG.parse_bands_csv(base.replace(",132,", ",120,", 1))
        with self.assertRaises(ValueError):
            PG.parse_bands_csv(base.replace(",74,", ",70,", 1))
        with self.assertRaises(ValueError):
            PG.parse_bands_csv(base.replace(",23,", ",20,", 1))

    def test_paired_leads_validation_failures(self):
        base = _make_paired_csv(include_extra=False)
        lines = base.strip().splitlines()
        # Duplicate key
        with self.assertRaises(ValueError):
            PG.parse_paired_leads_csv("\n".join(lines + [lines[1]]) + "\n")
        # Missing lead
        with self.assertRaises(ValueError):
            PG.parse_paired_leads_csv("\n".join(lines[:-1]) + "\n")
        # Wrong contrast_role
        with self.assertRaises(ValueError):
            PG.parse_paired_leads_csv(base.replace("net_10_minus_0", "wrong_role", 1))
        # ci_low > ci_high
        bad_ci = lines[1].split(",")
        bad_ci[11], bad_ci[12] = "0.05", "-0.05"
        with self.assertRaises(ValueError):
            PG.parse_paired_leads_csv("\n".join([lines[0], ",".join(bad_ci)] + lines[2:]) + "\n")
        # Non-finite delta
        bad_nan = lines[1].split(",")
        bad_nan[10] = "nan"
        with self.assertRaises(ValueError):
            PG.parse_paired_leads_csv("\n".join([lines[0], ",".join(bad_nan)] + lines[2:]) + "\n")
        # Wrong cells / n_val / block_years / draws
        for col_idx, bad_val in ((4, "10"), (5, "20"), (6, "5"), (7, "5000")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PG.parse_paired_leads_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")

    def test_lead_summary_validation_failures(self):
        base = _make_summary_csv(include_extra=False)
        lines = base.strip().splitlines()
        # Duplicate key
        with self.assertRaises(ValueError):
            PG.parse_lead_summary_csv("\n".join(lines + [lines[1]]) + "\n")
        # Missing required row
        with self.assertRaises(ValueError):
            PG.parse_lead_summary_csv("\n".join(lines[:-1]) + "\n")
        # |r| > 1 and non-finite r
        for bad_r in ("1.05", "-1.05", "nan", "-inf"):
            parts = lines[1].split(",")
            parts[8] = bad_r
            with self.assertRaises(ValueError):
                PG.parse_lead_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")
        # Wrong n_seasons / n_eval_years
        for col_idx, bad_val in ((6, "11"), (7, "30")):
            parts = lines[1].split(",")
            parts[col_idx] = bad_val
            with self.assertRaises(ValueError):
                PG.parse_lead_summary_csv("\n".join([lines[0], ",".join(parts)] + lines[2:]) + "\n")


class TestSafetyAndStaticHygiene(unittest.TestCase):
    def test_non_overwrite_and_cli_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic_root"
            _write_synthetic_tree(root)

            # Existing output directory must be rejected without touching contents.
            existing_dir = Path(tmp) / "existing_out"
            existing_dir.mkdir()
            sentinel = existing_dir / "generalization.png"
            sentinel.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                PG.write_png(existing_dir, b"new-bytes")
            self.assertEqual(sentinel.read_bytes(), b"keep-me")

            err = io.StringIO()
            with mock.patch("sys.stderr", err):
                rc = PG.main(["--root", str(root), "--out", str(existing_dir)])
            self.assertEqual(rc, 2)
            self.assertEqual(sentinel.read_bytes(), b"keep-me")
            self.assertNotIn(tmp, err.getvalue())

            # Existing file at --out must be rejected without overwriting.
            existing_file = Path(tmp) / "existing_file"
            existing_file.write_bytes(b"original-file")
            with self.assertRaises(FileExistsError):
                PG.write_png(existing_file, b"new-bytes")
            self.assertEqual(existing_file.read_bytes(), b"original-file")
            err_file = io.StringIO()
            with mock.patch("sys.stderr", err_file):
                rc_file = PG.main(["--root", str(root), "--out", str(existing_file)])
            self.assertEqual(rc_file, 2)
            self.assertEqual(existing_file.read_bytes(), b"original-file")
            self.assertNotIn(tmp, err_file.getvalue())

            # Synthetic CSVs fail SHA-256 -> rc=2 and --out is NOT created.
            brand_new = Path(tmp) / "never_created"
            err2 = io.StringIO()
            with mock.patch("sys.stderr", err2):
                rc2 = PG.main(["--root", str(root), "--out", str(brand_new)])
            self.assertEqual(rc2, 2)
            self.assertFalse(brand_new.exists())
            self.assertNotIn(tmp, err2.getvalue())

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
                    PG.write_png(nested_out, b"\x89PNG\r\n\x1a\npartial-payload")
            self.assertFalse((nested_out / "generalization.png").exists())
            self.assertFalse(nested_out.exists())
            self.assertFalse(nested_out.parent.exists())
            self.assertTrue(Path(tmp).exists())

            # Also verify CLI returns rc=2 with no path leak and clean rollback.
            cli_out = Path(tmp) / "cli_parent" / "cli_out"
            err = io.StringIO()
            with mock.patch.object(PG, "load_verified_data", return_value={}), \
                    mock.patch.object(PG, "build_figure", return_value=object()), \
                    mock.patch.object(PG, "render_png_bytes", return_value=b"\x89PNG\r\n\x1a\npayload"), \
                    mock.patch("builtins.open", side_effect=_failing_open), \
                    mock.patch("sys.stderr", err):
                rc = PG.main(["--root", str(Path(tmp)), "--out", str(cli_out)])
            self.assertEqual(rc, 2)
            self.assertFalse((cli_out / "generalization.png").exists())
            self.assertFalse(cli_out.exists())
            self.assertFalse(cli_out.parent.exists())
            self.assertNotIn(tmp, err.getvalue())

    def test_no_bypass_cli_flags(self):
        for flag in ("--force", "--overwrite", "--skip-sha256"):
            with mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    PG.parse_args(["--out", "new_dir", flag])
                self.assertEqual(ctx.exception.code, 2)

    def test_static_compatibility_and_hygiene(self):
        src = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        line_count = len(src.splitlines())
        self.assertGreaterEqual(line_count, 200)
        self.assertLessEqual(line_count, 310)
        for forbidden in ("pyplot", "scipy", "ncols=", 'layout="constrained"', "get_layout_engine"):
            self.assertNotIn(forbidden, src)
        for hardcoded in ("0.865", "0.717", "0.772"):
            self.assertNotIn(hardcoded, src)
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

    def _build_synthetic_data(self, val_below_train=False, crossing=False, point_outside_ci=False):
        return {
            "bands": PG.parse_bands_csv(_make_bands_csv(val_below_train=val_below_train, crossing=crossing)),
            "paired": PG.parse_paired_leads_csv(_make_paired_csv(point_outside_ci=point_outside_ci)),
            "decode": PG.parse_lead_summary_csv(_make_summary_csv()),
        }

    def _assert_panel_a_marker_clearance(self, fig, data):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_a = fig.axes[0]
        radius_px = 2.6 * (fig.dpi / 72.0)
        points = []
        for ep, tr, va in zip(PG.EPOCHS, data["bands"]["train_rmse"], data["bands"]["val_rmse"]):
            points.append(ax_a.transData.transform((ep, tr)))
            points.append(ax_a.transData.transform((ep, va)))
        for txt in ax_a.texts:
            tb = txt.get_window_extent(renderer)
            for px, py in points:
                overlap_x = (tb.x0 < px + radius_px + 2.0) and (px - radius_px - 2.0 < tb.x1)
                overlap_y = (tb.y0 < py + radius_px + 2.0) and (py - radius_px - 2.0 < tb.y1)
                self.assertFalse(
                    overlap_x and overlap_y,
                    msg="Text %r collides with marker at (%.1f, %.1f)" % (txt.get_text(), px, py),
                )

    def _assert_layout_and_text_clean(self, fig, expected_ann):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox

        self.assertEqual(len(fig.axes), 4)
        ax_a, ax_b, ax_c, ax_d = fig.axes
        self.assertEqual([int(round(t)) for t in ax_a.get_xticks()], list(PG.EPOCHS))
        self.assertEqual(ax_c.get_ylim(), ax_d.get_ylim())
        self.assertEqual(ax_b.get_xlim(), ax_c.get_xlim())
        self.assertEqual(ax_b.get_xlim(), ax_d.get_xlim())
        self.assertEqual(list(ax_b.get_xticks()), list(ax_c.get_xticks()))
        self.assertEqual(list(ax_b.get_xticks()), list(ax_d.get_xticks()))

        ann_texts = [t.get_text() for t in ax_a.texts]
        for expected in expected_ann:
            self.assertIn(expected, ann_texts)

        # Collect all visible text across figure and verify English-only hygiene.
        title_artists = []
        for ax in fig.axes:
            found = [
                cand for cand in (getattr(ax, "_left_title", None), ax.title, getattr(ax, "_right_title", None))
                if cand is not None and cand.get_text().strip()
            ]
            self.assertEqual(len(found), 1)
            title_artists.append(found[0])

        all_text_artists = list(fig.texts) + list(title_artists)
        for leg in fig.legends:
            all_text_artists.extend(leg.get_texts())
        for ax in fig.axes:
            all_text_artists.extend([ax.xaxis.label, ax.yaxis.label])
            all_text_artists.extend(ax.texts)
            all_text_artists.extend(ax.get_xticklabels())
            all_text_artists.extend(ax.get_yticklabels())
        for artist in all_text_artists:
            txt = artist.get_text()
            self.assertIsNone(re.search(r"[\u4e00-\u9fff]", txt), msg="Chinese text found: %r" % txt)
            self.assertNotIn(":", txt, msg="Colon found in text: %r" % txt)
            self.assertNotIn(";", txt, msg="Semicolon found in text: %r" % txt)
            self.assertNotIn("rather than", txt.lower(), msg="Forbidden phrase found: %r" % txt)

        self.assertIn("Original schedule", ann_texts)
        self.assertEqual(ax_c.get_ylabel(), "Reconstruction r")
        self.assertEqual(ax_d.get_ylabel(), "Reconstruction r")
        self.assertEqual(title_artists[0].get_text(), "(a) SODA mean RMSE at leads 13\u201323")
        self.assertEqual(title_artists[2].get_text(), "(c) Reconstructing initial Ni\u00f1o3.4")
        self.assertEqual(title_artists[3].get_text(), "(d) Reconstructing initial T300")

        # Check major elements stay inside figure bounds.
        leg_boxes = [leg.get_window_extent(renderer) for leg in fig.legends]
        foot_boxes = [t.get_window_extent(renderer) for t in fig.texts]
        ax_boxes = [ax.get_window_extent(renderer) for ax in fig.axes]
        title_boxes = [t.get_window_extent(renderer) for t in title_artists]
        xlabel_boxes = [ax.xaxis.label.get_window_extent(renderer) for ax in fig.axes]
        ylabel_boxes = [ax.yaxis.label.get_window_extent(renderer) for ax in fig.axes]
        for box in leg_boxes + foot_boxes + ax_boxes + title_boxes + xlabel_boxes + ylabel_boxes:
            self.assertGreaterEqual(box.x0, fig_box.x0 - 1.0)
            self.assertLessEqual(box.x1, fig_box.x1 + 1.0)
            self.assertGreaterEqual(box.y0, fig_box.y0 - 1.0)
            self.assertLessEqual(box.y1, fig_box.y1 + 1.0)
        for tb, ab in zip(title_boxes, ax_boxes):
            self.assertLessEqual(tb.x1, ab.x1 + 1.0)

        # No adjacent x-tick label overlap on any panel, and tick labels stay in bounds.
        for ax in fig.axes:
            vis_ticks = [
                lbl.get_window_extent(renderer)
                for lbl in ax.get_xticklabels()
                if lbl.get_visible() and lbl.get_text().strip()
            ]
            self.assertEqual(len(vis_ticks), len(ax.get_xticks()))
            vis_ticks.sort(key=lambda b: b.x0)
            for box in vis_ticks:
                self.assertGreaterEqual(box.x0, fig_box.x0 - 1.0)
                self.assertLessEqual(box.x1, fig_box.x1 + 1.0)
                self.assertGreaterEqual(box.y0, fig_box.y0 - 1.0)
            for prev, curr in zip(vis_ticks, vis_ticks[1:]):
                self.assertLess(prev.x1, curr.x0)

        # Legends and footnote must not overlap axes, titles, xlabels, or each other.
        outer = leg_boxes + foot_boxes
        for i in range(len(outer)):
            for j in range(i + 1, len(outer)):
                self.assertFalse(_boxes_overlap(outer[i], outer[j]))
            for target_box in ax_boxes + title_boxes + xlabel_boxes:
                self.assertFalse(_boxes_overlap(outer[i], target_box))

        # Panel (a) annotations and vertical marker label stay inside ax_a and do not overlap.
        ax_a_box = ax_a.get_window_extent(renderer)
        a_text_boxes = [t.get_window_extent(renderer) for t in ax_a.texts]
        for tb in a_text_boxes:
            self.assertGreaterEqual(tb.x0, ax_a_box.x0 - 1.0)
            self.assertLessEqual(tb.x1, ax_a_box.x1 + 1.0)
            self.assertGreaterEqual(tb.y0, ax_a_box.y0 - 1.0)
            self.assertLessEqual(tb.y1, ax_a_box.y1 + 1.0)
        for i in range(len(a_text_boxes)):
            for j in range(i + 1, len(a_text_boxes)):
                self.assertFalse(_boxes_overlap(a_text_boxes[i], a_text_boxes[j]))

    def test_render_standard_and_edge_case_figures(self):
        # Standard realistic synthetic curves.
        data1 = self._build_synthetic_data(val_below_train=False, point_outside_ci=False)
        fig1 = PG.build_figure(data1)
        self._assert_layout_and_text_clean(fig1, ["0.842", "0.698", "0.754"])
        self._assert_panel_a_marker_clearance(fig1, data1)
        png1 = PG.render_png_bytes(fig1)
        self.assertTrue(png1.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", png1[16:24]), (2300, 1550))

        # Edge cases: val < train on (a), and point < ci_low on (b).
        data2 = self._build_synthetic_data(val_below_train=True, point_outside_ci=True)
        fig2 = PG.build_figure(data2)
        self._assert_layout_and_text_clean(fig2, ["0.640", "0.580", "0.605"])
        self._assert_panel_a_marker_clearance(fig2, data2)
        png2 = PG.render_png_bytes(fig2)
        self.assertEqual(struct.unpack(">II", png2[16:24]), (2300, 1550))

        # Crossing curve: val[0] < train[0] and val[1..20] > train[1..20].
        data3 = self._build_synthetic_data(crossing=True, point_outside_ci=False)
        fig3 = PG.build_figure(data3)
        self._assert_layout_and_text_clean(fig3, ["0.861", "0.714", "0.769"])
        self._assert_panel_a_marker_clearance(fig3, data3)
        png3 = PG.render_png_bytes(fig3)
        self.assertEqual(struct.unpack(">II", png3[16:24]), (2300, 1550))

        # Write to brand-new directory and verify refusal on repeat write.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fresh_out"
            written = PG.write_png(out_dir, png1)
            self.assertEqual(written, out_dir / "generalization.png")
            self.assertEqual(written.read_bytes(), png1)
            with self.assertRaises(FileExistsError):
                PG.write_png(out_dir, png2)


if __name__ == "__main__":
    unittest.main()
