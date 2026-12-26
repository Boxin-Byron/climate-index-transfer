"""Unit tests for scripts/plot_ocean_comparison.py.

Verifies visual geometry (zero text overlaps, zero line/arrow crossings over text,
alignment & topology), text/word budgets, PNG resolution & aspect ratio, SVG
integrity, and strict overwrite refusal.
"""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import plot_ocean_comparison as poc  # noqa: E402

try:
    import matplotlib  # noqa: F401

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _boxes_overlap(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    """Return True if two axis-aligned boxes overlap (optionally inflated by pad)."""
    return (
        a[0] - pad < b[2] + pad
        and b[0] - pad < a[2] + pad
        and a[1] - pad < b[3] + pad
        and b[1] - pad < a[3] + pad
    )


def _segment_intersects_box(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    box: Tuple[float, float, float, float],
) -> bool:
    """Exact Liang-Barsky segment vs axis-aligned bounding box intersection test."""
    x0, y0 = p0
    x1, y1 = p1
    xmin, ymin, xmax, ymax = box
    dx = x1 - x0
    dy = y1 - y0
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if p == 0.0:
            if q < 0.0:
                return False
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 <= t1


def _read_png_dimensions(png_path: Path) -> Tuple[int, int]:
    """Parse (width, height) directly from PNG IHDR header without external libs."""
    header = png_path.read_bytes()[:24]
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a valid PNG file: {png_path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


class TestPurePythonHelpers(unittest.TestCase):
    """Tests that run even if matplotlib is not installed."""

    def test_count_words_ignores_bare_symbols(self) -> None:
        self.assertEqual(poc.count_words(["SSTa + T300a"]), 2)
        self.assertEqual(poc.count_words(["Time → longitude → latitude"]), 3)
        self.assertEqual(poc.count_words(["raw + ΔX", "20 → 80 ch"]), 5)

    def test_overwrite_refusal_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing_file = Path(tmp) / "already_a_file.txt"
            existing_file.write_text("keep me", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                poc._validate_output_dir(existing_file)
            rc = poc.main(["--out", str(existing_file)])
            self.assertNotEqual(rc, 0)
            self.assertEqual(existing_file.read_text(encoding="utf-8"), "keep me")

    def test_overwrite_refusal_non_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            non_empty = Path(tmp) / "non_empty"
            non_empty.mkdir()
            sentinel = non_empty / "dummy.txt"
            sentinel.write_text("do not touch", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                poc._validate_output_dir(non_empty)
            rc = poc.main(["--out", str(non_empty)])
            self.assertNotEqual(rc, 0)
            self.assertFalse((non_empty / poc.OUTPUT_PNG_NAME).exists())
            self.assertFalse((non_empty / poc.OUTPUT_SVG_NAME).exists())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "do not touch")


    def test_invalid_dpi_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bad_dpi_out"
            with self.assertRaises(ValueError):
                poc.save_comparison_figure(out_dir, dpi=0)
            with self.assertRaises(ValueError):
                poc.save_comparison_figure(out_dir, dpi=-120)
            rc = poc.main(["--out", str(out_dir), "--dpi", "0"])
            self.assertNotEqual(rc, 0)
            self.assertFalse(out_dir.exists())


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is required for diagram tests")
class TestPlotOceanComparison(unittest.TestCase):
    """Full geometry, content, output, and overwrite tests for the comparison figure."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fig, cls.meta = poc.build_comparison_figure(dpi=poc.DEFAULT_DPI)
        cls.fig.canvas.draw()
        cls.renderer = cls.fig.canvas.get_renderer()
        cls.ax = cls.fig.axes[0]

    def _get_text_bboxes_display(self) -> List[Tuple[str, Tuple[float, float, float, float]]]:
        """Collect (label, display_bbox) for every Text artist on the axes."""
        items: List[Tuple[str, Tuple[float, float, float, float]]] = []
        for artist in self.ax.texts:
            bb = artist.get_window_extent(renderer=self.renderer)
            items.append((artist.get_text(), (float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1))))
        return items

    def test_all_axes_texts_tracked_in_metadata(self) -> None:
        meta_artists = [entry["artist"] for entry in self.meta["texts"]]
        self.assertEqual(len(meta_artists), len(self.ax.texts))
        for artist in self.ax.texts:
            self.assertIn(artist, meta_artists)

    def test_no_text_overlap(self) -> None:
        items = self._get_text_bboxes_display()
        self.assertGreater(len(items), 0)
        for i in range(len(items)):
            label_i, box_i = items[i]
            for j in range(i + 1, len(items)):
                label_j, box_j = items[j]
                self.assertFalse(
                    _boxes_overlap(box_i, box_j, pad=1.0),
                    f"Text overlap detected between {label_i!r} ({box_i}) and {label_j!r} ({box_j})",
                )

    def test_all_texts_within_canvas_bounds(self) -> None:
        fig_w_px, fig_h_px = self.fig.canvas.get_width_height()
        for label, (x0, y0, x1, y1) in self._get_text_bboxes_display():
            self.assertGreaterEqual(x0, 0.0, f"Text {label!r} clips left canvas edge")
            self.assertGreaterEqual(y0, 0.0, f"Text {label!r} clips bottom canvas edge")
            self.assertLessEqual(x1, float(fig_w_px), f"Text {label!r} clips right canvas edge")
            self.assertLessEqual(y1, float(fig_h_px), f"Text {label!r} clips top canvas edge")

    def test_unboxed_texts_do_not_overlap_boxed_nodes(self) -> None:
        nodes_by_id: Dict[str, Dict[str, object]] = {
            n["id"]: n for n in self.meta["nodes"]
        }
        boxed_display: List[Tuple[str, Tuple[float, float, float, float]]] = []
        for node in self.meta["nodes"]:
            if not node.get("boxed"):
                continue
            x0, y0, x1, y1 = node["bbox"]
            p_ll = self.ax.transData.transform((x0, y0))
            p_ur = self.ax.transData.transform((x1, y1))
            boxed_display.append(
                (
                    str(node["id"]),
                    (float(p_ll[0]), float(p_ll[1]), float(p_ur[0]), float(p_ur[1])),
                )
            )

        for entry in self.meta["texts"]:
            node_id = entry["node_id"]
            is_boxed_node_label = (
                entry["role"] in ("node_main", "node_sub")
                and node_id is not None
                and bool(nodes_by_id[node_id].get("boxed"))
            )
            if is_boxed_node_label:
                continue
            bb = entry["artist"].get_window_extent(renderer=self.renderer)
            tbox = (float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1))
            for bid, nbox in boxed_display:
                self.assertFalse(
                    _boxes_overlap(tbox, nbox),
                    f"Unboxed text {entry['text']!r} ({tbox}) overlaps boxed node {bid} ({nbox})",
                )

    def test_boxed_node_texts_fit_inside_boxes(self) -> None:
        nodes_by_id: Dict[str, Dict[str, object]] = {
            n["id"]: n for n in self.meta["nodes"]
        }
        for entry in self.meta["texts"]:
            if entry["role"] not in ("node_main", "node_sub"):
                continue
            node_id = entry["node_id"]
            node = nodes_by_id[node_id]
            if not node.get("boxed"):
                continue
            x0, y0, x1, y1 = node["bbox"]
            p_ll = self.ax.transData.transform((x0, y0))
            p_ur = self.ax.transData.transform((x1, y1))
            bb = entry["artist"].get_window_extent(renderer=self.renderer)
            self.assertGreaterEqual(
                bb.x0,
                p_ll[0],
                f"Text {entry['text']!r} overflows left edge of node {node_id}",
            )
            self.assertLessEqual(
                bb.x1,
                p_ur[0],
                f"Text {entry['text']!r} overflows right edge of node {node_id}",
            )
            self.assertGreaterEqual(
                bb.y0,
                p_ll[1],
                f"Text {entry['text']!r} overflows bottom edge of node {node_id}",
            )
            self.assertLessEqual(
                bb.y1,
                p_ur[1],
                f"Text {entry['text']!r} overflows top edge of node {node_id}",
            )

    def test_no_line_or_arrow_crosses_text(self) -> None:
        text_items = self._get_text_bboxes_display()
        self.assertGreater(len(self.meta["arrows"]), 0)

        # Check all recorded arrows, connectors, bypass segments, and divider
        for poly in self.meta["arrows"]:
            for idx in range(len(poly) - 1):
                p0 = tuple(self.ax.transData.transform(poly[idx]))
                p1 = tuple(self.ax.transData.transform(poly[idx + 1]))
                for label, tbox in text_items:
                    self.assertFalse(
                        _segment_intersects_box(p0, p1, tbox),
                        f"Arrow/connector segment {poly[idx]}->{poly[idx + 1]} crosses text {label!r}",
                    )

        # Also verify every matplotlib Line2D artist on the axes
        for line in self.ax.lines:
            xdata = line.get_xdata()
            ydata = line.get_ydata()
            for idx in range(len(xdata) - 1):
                p0 = tuple(self.ax.transData.transform((float(xdata[idx]), float(ydata[idx]))))
                p1 = tuple(self.ax.transData.transform((float(xdata[idx + 1]), float(ydata[idx + 1]))))
                for label, tbox in text_items:
                    self.assertFalse(
                        _segment_intersects_box(p0, p1, tbox),
                        f"Axes line segment crosses text {label!r}",
                    )

    def test_word_budget_and_node_label_limits(self) -> None:
        all_texts = [entry["text"] for entry in self.meta["texts"]]
        self.assertEqual(self.meta["word_count"], poc.count_words(all_texts))
        self.assertLessEqual(self.meta["word_count"], 100)
        # Even strict whitespace token count (including bare symbols) must stay <= 100
        raw_whitespace_tokens = sum(len(t.split()) for t in all_texts)
        self.assertLessEqual(raw_whitespace_tokens, 100)

        # Every node has <= 1 main label and <= 1 sub-label
        counts_by_node: Dict[str, Dict[str, int]] = {}
        for entry in self.meta["texts"]:
            role = entry["role"]
            if role in ("row_title", "bypass_label", "junction_label", "footnote"):
                continue
            node_id = entry["node_id"]
            self.assertIsNotNone(node_id)
            bucket = counts_by_node.setdefault(node_id, {"node_main": 0, "node_sub": 0})
            self.assertIn(role, bucket)
            bucket[role] += 1

        for node_id, counts in counts_by_node.items():
            self.assertLessEqual(counts["node_main"], 1, f"Node {node_id} has >1 main label")
            self.assertLessEqual(counts["node_sub"], 1, f"Node {node_id} has >1 sub-label")

    def test_required_content_glyphs_and_no_forbidden_elements(self) -> None:
        joined = "\n".join(entry["text"] for entry in self.meta["texts"])
        required_substrings = [
            "A   Previous model",
            "B   Proposed model",
            "3 months",
            "SSTa + T300a",
            "Shared FNO",
            "1×1",
            "FNO",
            "4×4",
            "864",
            "32",
            "3 tokens × 32",
            "Temporal Transformer",
            "Last token",
            "1 scalar",
            "Local CNN",
            "Global FNO",
            "16",
            "raw",
            "ΔX",
            "4 ch",
            "20",
            "2×2",
            "2×2 fold",
            "80",
            "1,296",
            "432",
            "Axial Transformer",
            "Time → longitude → latitude",
            "22 lead queries",
            "attend to all tokens",
            "22 scalars",
            "per origin",
            "Example: 3 observed months. Proposed design has not been trained.",
        ]
        for token in required_substrings:
            self.assertIn(token, joined, f"Missing required text token: {token!r}")

        # Exactly 3 monthly token bars in Row A (mutually disjoint)
        a_tokens = self.meta["row_a_token_patches"]
        self.assertEqual(len(a_tokens), 3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(_boxes_overlap(a_tokens[i], a_tokens[j]))

        # Exactly 3 separate non-overlapping checkerboard panels in Row B
        b_panels = self.meta["row_b_checkerboard_panels"]
        self.assertEqual(len(b_panels), 3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(_boxes_overlap(b_panels[i], b_panels[j]))

        # No legend box
        self.assertIsNone(self.ax.get_legend())

        # No red/green warning hex colors in palette
        for name, hex_color in self.meta["palette"].items():
            rgb = hex_color.lstrip("#")
            r = int(rgb[0:2], 16)
            g = int(rgb[2:4], 16)
            b = int(rgb[4:6], 16)
            # Reject saturated red warning tones (high R, very low G and B)
            self.assertFalse(
                r > 180 and g < 60 and b < 60,
                f"Forbidden red warning color in palette[{name!r}]: {hex_color}",
            )

    def test_alignment_and_topology(self) -> None:
        nodes = {n["id"]: n for n in self.meta["nodes"]}

        # Row A spine: consistent y baseline and strictly increasing x left-to-right
        row_a_order = [
            "row_a_fno",
            "row_a_pool",
            "row_a_tokens",
            "row_a_transformer",
            "row_a_readout",
            "row_a_output",
        ]
        row_a_ys = [nodes[nid]["center"][1] for nid in row_a_order]
        row_a_xs = [nodes[nid]["center"][0] for nid in row_a_order]
        for y in row_a_ys:
            self.assertAlmostEqual(y, self.meta["row_a_y"], places=4)
        self.assertEqual(row_a_xs, sorted(row_a_xs))
        self.assertEqual(len(set(row_a_xs)), len(row_a_xs))

        # Row B spine: consistent y baseline strictly below Row A, monotonic x
        row_b_spine = [
            "row_b_fuse",
            "row_b_concat",
            "row_b_shuffle",
            "row_b_checkerboards",
            "row_b_transformer",
            "row_b_queries",
            "row_b_output",
        ]
        self.assertLess(self.meta["row_b_y"], self.meta["row_a_y"])
        row_b_xs = [nodes[nid]["center"][0] for nid in row_b_spine]
        for nid in row_b_spine:
            self.assertAlmostEqual(nodes[nid]["center"][1], self.meta["row_b_y"], places=4)
        self.assertEqual(row_b_xs, sorted(row_b_xs))
        self.assertEqual(len(set(row_b_xs)), len(row_b_xs))

        # Parallel Local CNN above Global FNO, symmetrically straddling Row B spine
        cnn = nodes["row_b_cnn"]
        fno = nodes["row_b_fno"]
        self.assertAlmostEqual(cnn["center"][0], fno["center"][0], places=4)
        self.assertGreater(cnn["center"][1], self.meta["row_b_y"])
        self.assertLess(fno["center"][1], self.meta["row_b_y"])
        self.assertAlmostEqual(
            0.5 * (cnn["center"][1] + fno["center"][1]),
            self.meta["row_b_y"],
            places=4,
        )
        self.assertLess(cnn["bbox"][2], nodes["row_b_fuse"]["bbox"][0])

        # Bypass strictly below Global FNO and joins concat BEFORE 2x2 fold
        self.assertLess(self.meta["bypass_y"], fno["bbox"][1])
        self.assertGreater(nodes["row_b_concat"]["center"][0], nodes["row_b_fuse"]["bbox"][2])
        self.assertLess(nodes["row_b_concat"]["center"][0], nodes["row_b_shuffle"]["bbox"][0])

        # Shared input strictly left of both tracks and vertically between Row A and Row B
        inp = nodes["shared_input"]
        self.assertLess(inp["bbox"][2], nodes["row_a_fno"]["bbox"][0])
        self.assertLess(inp["bbox"][2], cnn["bbox"][0])
        self.assertLess(self.meta["row_b_y"], inp["center"][1])
        self.assertLess(inp["center"][1], self.meta["row_a_y"])

        # Footnote strictly below bypass and Row B
        self.assertLess(self.meta["footnote_y"], self.meta["bypass_y"])

    def test_save_outputs_png_resolution_svg_and_overwrite_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ocean_fig_run"
            rc = poc.main(["--out", str(out_dir)])
            self.assertEqual(rc, 0)

            png_path = out_dir / poc.OUTPUT_PNG_NAME
            svg_path = out_dir / poc.OUTPUT_SVG_NAME
            self.assertTrue(png_path.is_file())
            self.assertTrue(svg_path.is_file())
            self.assertGreater(png_path.stat().st_size, 0)
            self.assertGreater(svg_path.stat().st_size, 0)

            # Verify PNG IHDR resolution and banner aspect ratio
            width, height = _read_png_dimensions(png_path)
            self.assertGreaterEqual(width, 3200)
            aspect = width / float(height)
            self.assertGreaterEqual(aspect, 1.50)
            self.assertLessEqual(aspect, 1.64)

            # Verify SVG content
            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertIn("Previous model", svg_text)
            self.assertIn("Proposed model", svg_text)
            self.assertIn("Axial Transformer", svg_text)

            # Snapshot bytes and verify overwrite refusal preserves them unchanged
            orig_png_bytes = png_path.read_bytes()
            orig_svg_bytes = svg_path.read_bytes()

            with self.assertRaises(FileExistsError):
                poc.save_comparison_figure(out_dir)

            rc_second = poc.main(["--out", str(out_dir)])
            self.assertNotEqual(rc_second, 0)
            self.assertEqual(png_path.read_bytes(), orig_png_bytes)
            self.assertEqual(svg_path.read_bytes(), orig_svg_bytes)

    def test_existing_empty_dir_succeeds_once_then_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "precreated_empty"
            empty_dir.mkdir()

            rc_first = poc.main(["--out", str(empty_dir)])
            self.assertEqual(rc_first, 0)

            png_path = empty_dir / poc.OUTPUT_PNG_NAME
            svg_path = empty_dir / poc.OUTPUT_SVG_NAME
            self.assertTrue(png_path.is_file())
            self.assertTrue(svg_path.is_file())
            first_png_bytes = png_path.read_bytes()
            first_svg_bytes = svg_path.read_bytes()

            with self.assertRaises(FileExistsError):
                poc.save_comparison_figure(empty_dir)

            rc_second = poc.main(["--out", str(empty_dir)])
            self.assertNotEqual(rc_second, 0)
            self.assertEqual(png_path.read_bytes(), first_png_bytes)
            self.assertEqual(svg_path.read_bytes(), first_svg_bytes)


if __name__ == "__main__":
    unittest.main()
