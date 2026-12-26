"""Synthetic unit tests for scripts/plot_fno_baseline.py.

Pure-Python parameter, text-integrity, and logical-geometry tests always run.
Matplotlib rendering/CLI tests skip cleanly if matplotlib is unavailable.
PyTorch architecture-grounding tests skip cleanly if torch is unavailable.
"""

import io
from contextlib import redirect_stderr
from pathlib import Path
import re
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import plot_fno_baseline as pfb  # noqa: E402


def _has_module(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True


HAS_MATPLOTLIB = _has_module("matplotlib")
HAS_TORCH = _has_module("torch")


def _rects_overlap(
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    eps: float = 1e-9,
) -> bool:
    """Return True if two axis-aligned open rectangles intersect."""
    return (ax0 + eps < bx1) and (bx0 + eps < ax1) and (ay0 + eps < by1) and (by0 + eps < ay1)


def _segment_intersects_rect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    shrink: float = 0.0,
) -> bool:
    """Liang-Barsky test for intersection between segment p1-p2 and [x0, x1] x [y0, y1]."""
    rx0 = x0 + shrink
    ry0 = y0 + shrink
    rx1 = x1 - shrink
    ry1 = y1 - shrink
    if rx0 >= rx1 or ry0 >= ry1:
        return False

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    t0 = 0.0
    t1 = 1.0

    for p_val, q_val in (
        (-dx, p1[0] - rx0),
        (dx, rx1 - p1[0]),
        (-dy, p1[1] - ry0),
        (dy, ry1 - p1[1]),
    ):
        if abs(p_val) < 1e-12:
            if q_val < 0.0:
                return False
        else:
            t_val = q_val / p_val
            if p_val < 0.0:
                if t_val > t1:
                    return False
                if t_val > t0:
                    t0 = t_val
            else:
                if t_val < t0:
                    return False
                if t_val < t1:
                    t1 = t_val
    return t0 <= t1


def _ancestors(box_id: str, box_map: Dict[str, pfb.BoxSpec]) -> List[str]:
    """Return all ancestor box IDs for box_id."""
    result: List[str] = []
    cur = box_map[box_id].parent_id
    while cur is not None:
        result.append(cur)
        cur = box_map[cur].parent_id
    return result


class TestParameterBreakdown(unittest.TestCase):
    """Verify exact real-equivalent scalar parameter arithmetic."""

    def test_parameter_arithmetic(self) -> None:
        params = pfb.get_parameter_breakdown()
        self.assertEqual(params.lift, 2 * 10 + 10)
        self.assertEqual(params.spectral_conv, 2 * (10 * 10 * 6 * 8 * 2))
        self.assertEqual(params.local_bypass, 10 * 10 + 10)
        self.assertEqual(params.single_fno_block, params.spectral_conv + params.local_bypass)
        self.assertEqual(params.single_fno_block, 19310)
        self.assertEqual(params.fno_blocks, 2 * params.single_fno_block)
        self.assertEqual(params.fno_blocks, 38620)
        self.assertEqual(params.reduce, 10 * 8 + 8)
        self.assertEqual(params.spatial_head, 8 * 6 * 18 * 32 + 32)
        self.assertEqual(params.spatial_head, 27680)
        self.assertEqual(
            params.fno_encoder,
            params.lift + params.fno_blocks + params.reduce + params.spatial_head,
        )
        self.assertEqual(params.fno_encoder, 66418)
        self.assertEqual(params.pos_embedding, 3 * 32)
        self.assertEqual(params.transformer_encoder, 8608)
        self.assertEqual(
            params.transformer_temporal,
            params.pos_embedding + params.transformer_encoder,
        )
        self.assertEqual(params.transformer_temporal, 8704)
        self.assertEqual(params.linear_readout, 32 * 1 + 1)
        self.assertEqual(params.linear_readout, 33)
        self.assertEqual(
            params.total,
            params.fno_encoder + params.transformer_temporal + params.linear_readout,
        )
        self.assertEqual(params.total, 75155)
        self.assertEqual(params.dropout_added, 0)


class TestTextIntegrity(unittest.TestCase):
    """Verify required content, zero semicolons, font sizes, and privacy hygiene."""

    def setUp(self) -> None:
        self.spec = pfb.build_diagram_spec()
        self.all_texts = pfb.collect_all_diagram_texts(self.spec)
        self.joined = "\n".join(self.all_texts)

    def test_zero_semicolons_in_any_figure_text(self) -> None:
        for text in self.all_texts:
            self.assertNotIn(";", text, f"Unexpected semicolon in figure text: {text!r}")

    def test_required_architectural_facts_present(self) -> None:
        required_fragments = (
            "Executed baseline",
            "75,155",
            "66,418",
            "8,704",
            "33 params",
            "SSTa, T300a",
            "[3, 2, 24, 72]",
            "[3B, 2, 24, 72]",
            "FNOEncoder",
            "2 x FNOBlock",
            "SpectralConv2d",
            "Lat Zero-Pad +4 N / +4 S",
            "rfft2",
            "Top 6 & bottom 6 lat bands",
            "W+, W-",
            "Local Bypass Branch",
            "SPATIAL COMPRESSION BOTTLENECK",
            "SpatialProjectionHead",
            "Before temporal interaction",
            "AvgPool2d (4x4, stride 4) -> [8, 6, 18]",
            "Flatten -> [864]",
            "Linear (864 -> 32) + Tanh -> [32]",
            "TransformerTemporal",
            "Transformer Encoder",
            "1 Pre-LN layer, 4 heads, FFN 64",
            "GELU, final LayerNorm(32)",
            "All 3 tokens attend mutually.",
            "Reading the final token does not mean looking only at the last month.",
            "[:, -1, :]",
            "DropFNOTransformer",
            "Dropout 30%",
            "train only",
            "Linear (32 -> 1)",
            "Scalar Niño3.4",
            "[1] -> scalar",
            "plain08 / plain24",
            "drop08 / drop24",
            "CMIP5 pretraining epochs",
        )
        for fragment in required_fragments:
            self.assertIn(fragment, self.joined, f"Missing required text: {fragment!r}")

    def test_not_horizonnet_and_no_personal_paths(self) -> None:
        self.assertNotIn("HorizonNet", self.joined)
        forbidden_patterns = (
            r"[A-Za-z]:\\",
            r"/home/",
            r"/Users/",
            r"\\Users\\",
        )
        for pattern in forbidden_patterns:
            self.assertIsNone(
                re.search(pattern, self.joined),
                f"Forbidden path-like pattern {pattern!r} found in figure text",
            )

    def test_minimum_legible_font_sizes(self) -> None:
        text_map = {t.text_id: t for t in self.spec.texts}
        self.assertGreaterEqual(text_map["main_title"].fontsize, 14.0)
        for item in self.spec.texts:
            self.assertGreaterEqual(
                item.fontsize, 8.5, f"Text {item.text_id!r} below 8.5 pt"
            )
        for box in self.spec.boxes:
            if box.title:
                if box.role == "module":
                    self.assertGreaterEqual(
                        box.title_fontsize,
                        10.0,
                        f"Module title {box.box_id!r} below 10.0 pt",
                    )
                else:
                    self.assertGreaterEqual(
                        box.title_fontsize,
                        8.5,
                        f"Box title {box.box_id!r} below 8.5 pt",
                    )
            if box.body_lines:
                self.assertGreaterEqual(
                    box.body_fontsize,
                    9.0,
                    f"Body text of {box.box_id!r} below 9.0 pt",
                )


class TestLogicalGeometry(unittest.TestCase):
    """Verify canvas bounds, containment, non-overlap, ordering, and connector routing."""

    def setUp(self) -> None:
        self.spec = pfb.build_diagram_spec()
        self.box_map = {box.box_id: box for box in self.spec.boxes}

    def test_all_boxes_within_canvas_and_contained_in_parent(self) -> None:
        for box in self.spec.boxes:
            self.assertGreater(box.width, 0.0)
            self.assertGreater(box.height, 0.0)
            self.assertGreaterEqual(box.x, 0.10, f"{box.box_id} too close to left edge")
            self.assertGreaterEqual(box.y, 0.10, f"{box.box_id} too close to bottom edge")
            self.assertLessEqual(
                box.x2, self.spec.width - 0.10, f"{box.box_id} too close to right edge"
            )
            self.assertLessEqual(
                box.y2, self.spec.height - 0.10, f"{box.box_id} too close to top edge"
            )
            if box.parent_id is not None:
                parent = self.box_map[box.parent_id]
                self.assertGreaterEqual(
                    box.x, parent.x, f"{box.box_id} overflows parent {parent.box_id} left"
                )
                self.assertGreaterEqual(
                    box.y, parent.y, f"{box.box_id} overflows parent {parent.box_id} bottom"
                )
                self.assertLessEqual(
                    box.x2, parent.x2, f"{box.box_id} overflows parent {parent.box_id} right"
                )
                self.assertLessEqual(
                    box.y2, parent.y2, f"{box.box_id} overflows parent {parent.box_id} top"
                )

    def test_zero_pairwise_overlap_among_peer_boxes(self) -> None:
        boxes = self.spec.boxes
        for i in range(len(boxes)):
            a = boxes[i]
            anc_a = set(_ancestors(a.box_id, self.box_map))
            for j in range(i + 1, len(boxes)):
                b = boxes[j]
                anc_b = set(_ancestors(b.box_id, self.box_map))
                if a.box_id in anc_b or b.box_id in anc_a:
                    continue
                self.assertFalse(
                    _rects_overlap(a.x, a.y, a.x2, a.y2, b.x, b.y, b.x2, b.y2),
                    f"Peer boxes overlap: {a.box_id} and {b.box_id}",
                )

    def test_pipeline_ordering_and_dropout_sites(self) -> None:
        tier1_order = (
            "input_ocean",
            "fno_lift",
            "fno_blocks",
            "fno_reduce",
            "spatial_bottleneck",
        )
        for left_id, right_id in zip(tier1_order, tier1_order[1:]):
            self.assertLess(
                self.box_map[left_id].x2,
                self.box_map[right_id].x,
                f"Expected {left_id} strictly left of {right_id}",
            )

        # Spatial compression bottleneck strictly precedes temporal mixing (higher tier)
        self.assertGreater(
            self.box_map["spatial_bottleneck"].y,
            self.box_map["transformer_group"].y2,
        )

        # Exactly two optional dropout module boxes, dashed, placed before temporal & readout
        dropout_boxes = [
            box for box in self.spec.boxes if box.box_id.startswith("dropout_site_")
        ]
        self.assertEqual(len(dropout_boxes), 2)
        for dbox in dropout_boxes:
            self.assertEqual(dbox.linestyle, "--")

        tier3_order = (
            "unfold_seq",
            "dropout_site_1",
            "pos_emb",
            "tf_encoder",
            "select_last",
            "dropout_site_2",
            "linear_readout",
        )
        for left_id, right_id in zip(tier3_order, tier3_order[1:]):
            self.assertLess(
                self.box_map[left_id].x2,
                self.box_map[right_id].x,
                f"Expected {left_id} strictly left of {right_id}",
            )
        self.assertLess(
            self.box_map["dropout_site_1"].x2, self.box_map["transformer_group"].x
        )
        self.assertGreater(
            self.box_map["dropout_site_2"].x, self.box_map["transformer_group"].x2
        )

    def test_arrows_do_not_cross_unrelated_boxes(self) -> None:
        for arrow in self.spec.arrows:
            allowed = {arrow.source_id, arrow.target_id}
            allowed.update(_ancestors(arrow.source_id, self.box_map))
            allowed.update(_ancestors(arrow.target_id, self.box_map))
            for p1, p2 in zip(arrow.points, arrow.points[1:]):
                for box in self.spec.boxes:
                    if box.box_id in allowed:
                        continue
                    self.assertFalse(
                        _segment_intersects_rect(
                            p1, p2, box.x, box.y, box.x2, box.y2, shrink=1e-4
                        ),
                        f"Arrow {arrow.arrow_id} segment {p1}->{p2} crosses box {box.box_id}",
                    )


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is required for rendering and CLI tests")
class TestMatplotlibRenderingAndCLI(unittest.TestCase):
    """Verify rendered Agg pixel bounding boxes, text-arrow clearance, and CLI outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        import matplotlib

        matplotlib.use("Agg")

    def test_rendered_text_bounds_no_overlap_and_zero_arrow_crossings(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        spec = pfb.build_diagram_spec()
        box_map = {box.box_id: box for box in spec.boxes}
        fig = pfb.render_figure(spec=spec, dpi=150)
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ax = fig.axes[0]
            fig_bbox = fig.bbox

            box_disp_extents: Dict[str, Tuple[float, float, float, float]] = {}
            for box in spec.boxes:
                corners = ax.transData.transform([(box.x, box.y), (box.x2, box.y2)])
                box_disp_extents[box.box_id] = (
                    float(corners[0, 0]),
                    float(corners[0, 1]),
                    float(corners[1, 0]),
                    float(corners[1, 1]),
                )

            text_extents: List[Tuple[str, Tuple[float, float, float, float]]] = []
            for text_artist in ax.texts:
                gid = text_artist.get_gid() or text_artist.get_text()
                self.assertNotIn(";", text_artist.get_text())
                bbox = text_artist.get_window_extent(renderer=renderer)
                x0, y0, x1, y1 = float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)

                # Inside figure canvas pixel bounds
                self.assertGreaterEqual(x0, fig_bbox.x0, f"Text {gid} clips left edge")
                self.assertGreaterEqual(y0, fig_bbox.y0, f"Text {gid} clips bottom edge")
                self.assertLessEqual(x1, fig_bbox.x1, f"Text {gid} clips right edge")
                self.assertLessEqual(y1, fig_bbox.y1, f"Text {gid} clips top edge")
                text_extents.append((gid, (x0, y0, x1, y1)))

                # Determine owner box and verify containment within owner
                owner_box_id: Optional[str] = None
                if gid.startswith("boxtext:"):
                    owner_box_id = gid.split(":")[1]
                elif gid.startswith("text:"):
                    tag = gid.split(":")[1]
                    if tag != "canvas":
                        owner_box_id = tag

                if owner_box_id is not None:
                    bx0, by0, bx1, by1 = box_disp_extents[owner_box_id]
                    self.assertGreaterEqual(
                        x0, bx0, f"Text {gid} overflows left of box {owner_box_id}"
                    )
                    self.assertGreaterEqual(
                        y0, by0, f"Text {gid} overflows bottom of box {owner_box_id}"
                    )
                    self.assertLessEqual(
                        x1, bx1, f"Text {gid} overflows right of box {owner_box_id}"
                    )
                    self.assertLessEqual(
                        y1, by1, f"Text {gid} overflows top of box {owner_box_id}"
                    )
                    allowed_boxes = {owner_box_id}
                    allowed_boxes.update(_ancestors(owner_box_id, box_map))
                else:
                    allowed_boxes = set()

                # Zero overlap with any unrelated box (including children and neighbors)
                for other_id, (bx0, by0, bx1, by1) in box_disp_extents.items():
                    if other_id in allowed_boxes:
                        continue
                    self.assertFalse(
                        _rects_overlap(x0, y0, x1, y1, bx0, by0, bx1, by1),
                        f"Rendered text {gid} overlaps unrelated box {other_id}",
                    )

            # Zero pairwise overlap among all rendered Text artists
            for i in range(len(text_extents)):
                gid_a, (ax0, ay0, ax1, ay1) = text_extents[i]
                for j in range(i + 1, len(text_extents)):
                    gid_b, (bx0, by0, bx1, by1) = text_extents[j]
                    self.assertFalse(
                        _rects_overlap(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1),
                        f"Rendered text bounding boxes overlap: {gid_a} vs {gid_b}",
                    )

            # Zero intersections between any arrow polyline segment and any Text bbox
            for arrow in spec.arrows:
                disp_pts = ax.transData.transform(list(arrow.points))
                for idx in range(len(disp_pts) - 1):
                    p1 = (float(disp_pts[idx, 0]), float(disp_pts[idx, 1]))
                    p2 = (float(disp_pts[idx + 1, 0]), float(disp_pts[idx + 1, 1]))
                    for gid, (tx0, ty0, tx1, ty1) in text_extents:
                        self.assertFalse(
                            _segment_intersects_rect(p1, p2, tx0, ty0, tx1, ty1),
                            f"Arrow {arrow.arrow_id} crosses rendered text {gid}",
                        )

            # Zero intersections between horizontal divider rules and any Text bbox
            for hline in spec.hlines:
                disp_pts = ax.transData.transform([(hline.x1, hline.y), (hline.x2, hline.y)])
                p1 = (float(disp_pts[0, 0]), float(disp_pts[0, 1]))
                p2 = (float(disp_pts[1, 0]), float(disp_pts[1, 1]))
                for gid, (tx0, ty0, tx1, ty1) in text_extents:
                    self.assertFalse(
                        _segment_intersects_rect(p1, p2, tx0, ty0, tx1, ty1),
                        f"Divider {hline.line_id} crosses rendered text {gid}",
                    )
        finally:
            plt.close(fig)

    def test_cli_outputs_svg_xml_and_overwrite_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            out_dir = Path(tmp_str) / "baseline_diagram_out"
            rc = pfb.main(["--out", str(out_dir)])
            self.assertEqual(rc, 0)

            png_path = out_dir / pfb.PNG_FILENAME
            svg_path = out_dir / pfb.SVG_FILENAME
            self.assertTrue(png_path.is_file())
            self.assertTrue(svg_path.is_file())

            png_bytes = png_path.read_bytes()
            self.assertGreater(len(png_bytes), 1024)
            self.assertEqual(png_bytes[:8], b"\x89PNG\r\n\x1a\n")

            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertGreater(len(svg_text), 1024)
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))

            svg_text_nodes = [
                "".join(elem.itertext())
                for elem in root.iter()
                if elem.tag.endswith("text")
            ]
            self.assertGreater(
                len(svg_text_nodes), 20, "Expected vector <text> nodes (svg.fonttype=none)"
            )
            for node_text in svg_text_nodes:
                self.assertNotIn(";", node_text)
            joined_svg = "\n".join(svg_text_nodes)
            for expected in (
                "Executed baseline",
                "SpatialProjectionHead",
                "TransformerTemporal",
                "75,155",
                "DropFNOTransformer",
            ):
                self.assertIn(expected, joined_svg)
            self.assertNotIn(str(out_dir), svg_text)

            # Second invocation without --overwrite must refuse and leave files untouched
            svg_before = svg_path.read_bytes()
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                rc_refuse = pfb.main(["--out", str(out_dir)])
            self.assertNotEqual(rc_refuse, 0)
            self.assertEqual(png_path.read_bytes(), png_bytes)
            self.assertEqual(svg_path.read_bytes(), svg_before)
            self.assertNotIn(str(out_dir), stderr_buf.getvalue())

            with self.assertRaises(FileExistsError) as ctx:
                pfb.save_diagram(out_dir, overwrite=False)
            self.assertNotIn(str(out_dir), str(ctx.exception))

            # Explicit --overwrite succeeds
            rc_overwrite = pfb.main(["--out", str(out_dir), "--overwrite"])
            self.assertEqual(rc_overwrite, 0)


@unittest.skipUnless(HAS_TORCH, "torch is required for PyTorch architecture grounding tests")
class TestPyTorchArchitectureGrounding(unittest.TestCase):
    """Verify every parameter count, tensor shape, and behavior against live PyTorch models."""

    def test_exact_parameter_counts_match_diagram(self) -> None:
        from models.factorial import SeasonalForecaster, count_parameters
        from models.lead_controls import DropFNOTransformer

        params = pfb.get_parameter_breakdown()
        model = SeasonalForecaster("fno", "transformer", months=3)
        drop_model = DropFNOTransformer(dropout=0.3)

        self.assertEqual(count_parameters(model, real_equivalent=True), params.total)
        self.assertEqual(count_parameters(drop_model, real_equivalent=True), params.total)
        self.assertEqual(count_parameters(model.encoder, real_equivalent=True), params.fno_encoder)
        self.assertEqual(count_parameters(model.encoder.lift, real_equivalent=True), params.lift)
        self.assertEqual(len(model.encoder.blocks), 2)
        for block in model.encoder.blocks:
            self.assertEqual(
                count_parameters(block.spectral, real_equivalent=True), params.spectral_conv
            )
            self.assertEqual(
                count_parameters(block.bypass, real_equivalent=True), params.local_bypass
            )
            self.assertEqual(
                count_parameters(block, real_equivalent=True), params.single_fno_block
            )
        self.assertEqual(
            count_parameters(model.encoder.blocks, real_equivalent=True), params.fno_blocks
        )
        self.assertEqual(
            count_parameters(model.encoder.reduce, real_equivalent=True), params.reduce
        )
        self.assertEqual(
            count_parameters(model.encoder.head, real_equivalent=True), params.spatial_head
        )
        self.assertEqual(
            count_parameters(model.temporal_module, real_equivalent=True),
            params.transformer_temporal,
        )
        self.assertEqual(
            model.temporal_module.pos_embedding.numel(), params.pos_embedding
        )
        self.assertEqual(
            count_parameters(model.temporal_module.encoder, real_equivalent=True),
            params.transformer_encoder,
        )
        self.assertEqual(
            count_parameters(model.head, real_equivalent=True), params.linear_readout
        )

    def test_intermediate_tensor_shapes_and_mutual_attention(self) -> None:
        import torch
        from torch import nn
        import torch.nn.functional as F

        from models.factorial import SeasonalForecaster

        torch.manual_seed(0)
        model = SeasonalForecaster("fno", "transformer", months=3).eval()
        x = torch.randn(2, 3, 2, 24, 72)

        with torch.no_grad():
            frames = x.reshape(2 * 3, 2, 24, 72)
            self.assertEqual(tuple(frames.shape), (6, 2, 24, 72))

            h = F.silu(model.encoder.lift(frames))
            self.assertEqual(tuple(h.shape), (6, 10, 24, 72))

            # Inspect first FNOBlock spectral padding, rfft2, modes, and local bypass
            blk0 = model.encoder.blocks[0]
            self.assertEqual(blk0.spectral.lat_pad, 4)
            self.assertEqual(blk0.spectral.modes_lat, 6)
            self.assertEqual(blk0.spectral.modes_lon, 8)
            self.assertEqual(tuple(blk0.spectral.weight_pos.shape), (10, 10, 6, 8))
            self.assertEqual(tuple(blk0.spectral.weight_neg.shape), (10, 10, 6, 8))

            h_pad = F.pad(h, (0, 0, 4, 4), mode="constant", value=0.0)
            self.assertEqual(tuple(h_pad.shape), (6, 10, 32, 72))
            h_ft = torch.fft.rfft2(h_pad, norm="ortho")
            self.assertEqual(tuple(h_ft.shape), (6, 10, 32, 37))
            self.assertTrue(h_ft.is_complex())

            spec_out = blk0.spectral(h)
            bypass_out = blk0.bypass(h)
            self.assertEqual(tuple(spec_out.shape), (6, 10, 24, 72))
            self.assertEqual(tuple(bypass_out.shape), (6, 10, 24, 72))

            for block in model.encoder.blocks:
                h = block(h)
            self.assertEqual(tuple(h.shape), (6, 10, 24, 72))

            h = F.silu(model.encoder.reduce(h))
            self.assertEqual(tuple(h.shape), (6, 8, 24, 72))

            # SpatialProjectionHead stages: AvgPool2d -> Flatten -> Linear -> Tanh
            pool, flatten, linear, tanh = model.encoder.head.net
            self.assertIsInstance(pool, nn.AvgPool2d)
            self.assertIsInstance(flatten, nn.Flatten)
            self.assertIsInstance(linear, nn.Linear)
            self.assertIsInstance(tanh, nn.Tanh)

            pooled = pool(h)
            self.assertEqual(tuple(pooled.shape), (6, 8, 6, 18))
            flat = flatten(pooled)
            self.assertEqual(tuple(flat.shape), (6, 864))
            tok = tanh(linear(flat))
            self.assertEqual(tuple(tok.shape), (6, 32))

            seq = tok.reshape(2, 3, 32)
            self.assertEqual(tuple(seq.shape), (2, 3, 32))

            # TransformerTemporal structure and mutual attention
            tm = model.temporal_module
            self.assertEqual(tuple(tm.pos_embedding.shape), (1, 3, 32))
            self.assertEqual(len(tm.encoder.layers), 1)
            layer0 = tm.encoder.layers[0]
            self.assertEqual(layer0.self_attn.num_heads, 4)
            self.assertEqual(layer0.linear1.out_features, 64)
            self.assertTrue(layer0.norm_first)
            self.assertEqual(layer0.dropout.p, 0.0)
            self.assertIsInstance(tm.encoder.norm, nn.LayerNorm)

            enc_out = tm.encoder(seq + tm.pos_embedding)
            self.assertEqual(tuple(enc_out.shape), (2, 3, 32))
            last_tok = enc_out[:, -1, :]
            self.assertEqual(tuple(last_tok.shape), (2, 32))
            pred = model.head(last_tok).squeeze(-1)
            self.assertEqual(tuple(pred.shape), (2,))
            self.assertTrue(torch.allclose(pred, model(x), atol=1e-6))

            # Perturbing only month 0 (oldest token) changes final-step output token and forecast
            x_pert = x.clone()
            x_pert[:, 0] = x_pert[:, 0] + 1.5
            seq_pert = model.encoder(x_pert.reshape(6, 2, 24, 72)).reshape(2, 3, 32)
            self.assertTrue(torch.allclose(seq_pert[:, 1:], seq[:, 1:], atol=1e-6))
            last_tok_pert = tm(seq_pert)
            pred_pert = model(x_pert)
            self.assertGreater((last_tok_pert - last_tok).abs().max().item(), 1e-5)
            self.assertGreater((pred_pert - pred).abs().max().item(), 1e-5)

    def test_drop_fno_transformer_sites_and_eval_parity(self) -> None:
        import torch
        from torch import nn

        from models.factorial import SeasonalForecaster
        from models.lead_controls import DropFNOTransformer

        torch.manual_seed(42)
        base_model = SeasonalForecaster("fno", "transformer", months=3)
        torch.manual_seed(42)
        drop_model = DropFNOTransformer(dropout=0.3)

        dropout_modules = [
            (name, mod)
            for name, mod in drop_model.named_modules()
            if isinstance(mod, nn.Dropout) and mod.p > 0.0
        ]
        self.assertEqual(
            [name for name, _ in dropout_modules],
            ["spatial_dropout", "head_dropout"],
        )
        for _, mod in dropout_modules:
            self.assertAlmostEqual(mod.p, 0.3)

        # Identical state_dict keys and exact eval parity
        self.assertEqual(
            list(base_model.state_dict().keys()),
            list(drop_model.state_dict().keys()),
        )
        x = torch.randn(4, 3, 2, 24, 72)
        base_model.eval()
        drop_model.eval()
        with torch.no_grad():
            out_base = base_model(x)
            out_drop_eval = drop_model(x)
        self.assertTrue(torch.equal(out_base, out_drop_eval))

        # Active stochastic dropout in train mode
        drop_model.train()
        with torch.no_grad():
            torch.manual_seed(101)
            out_train_1 = drop_model(x)
            torch.manual_seed(202)
            out_train_2 = drop_model(x)
        self.assertFalse(torch.allclose(out_train_1, out_train_2))
        self.assertFalse(torch.allclose(out_train_1, out_drop_eval))


if __name__ == "__main__":
    unittest.main()
