#!/usr/bin/env python3
"""Unit tests for scripts/plot_ocean_blueprint.py.

Run with:
    python -B -m unittest tests/test_plot_ocean_blueprint.py -v
"""

from __future__ import annotations

import ast
import importlib.util
import io
import re
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "plot_ocean_blueprint.py"


def _load_blueprint_module():
    spec = importlib.util.spec_from_file_location("plot_ocean_blueprint", _SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load plot_ocean_blueprint module specification")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bp_mod = _load_blueprint_module()


def _independent_segment_hits_interior(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    box_rect: Tuple[float, float, float, float],
    eps: float = 1e-4,
) -> bool:
    """Independent Liang-Barsky segment vs shrunk-AABB interior check."""
    x0, y0 = p0
    x1, y1 = p1
    rx0, ry0, rx1, ry1 = box_rect
    rx0 += eps
    ry0 += eps
    rx1 -= eps
    ry1 -= eps
    if rx0 >= rx1 or ry0 >= ry1:
        return False
    dx = x1 - x0
    dy = y1 - y0
    t_min, t_max = 0.0, 1.0
    for p, q in (
        (-dx, x0 - rx0),
        (dx, rx1 - x0),
        (-dy, y0 - ry0),
        (dy, ry1 - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            ratio = q / p
            if p < 0.0:
                if ratio > t_max:
                    return False
                if ratio > t_min:
                    t_min = ratio
            else:
                if ratio < t_min:
                    return False
                if ratio < t_max:
                    t_max = ratio
    return t_min <= t_max


class TestShapeArithmetic(unittest.TestCase):
    def test_valid_window_lengths_symbolic_and_numeric_batch(self) -> None:
        expected_tokens = {3: 1296, 6: 2592, 12: 5184, 24: 10368}
        for t_months, total_tokens in expected_tokens.items():
            for batch in (None, 1, 8):
                b = "B" if batch is None else batch
                shapes = bp_mod.compute_stage_shapes(t_months, batch_size=batch)
                self.assertEqual(shapes["input_x"], (b, t_months, 2, 24, 72))
                self.assertEqual(shapes["local_cnn"], (b, t_months, 8, 24, 72))
                self.assertEqual(shapes["full_domain_fno"], (b, t_months, 8, 24, 72))
                self.assertEqual(shapes["concat_c"], (b, t_months, 16, 24, 72))
                self.assertEqual(shapes["fused_z"], (b, t_months, 16, 24, 72))
                self.assertEqual(shapes["bypass_raw_diff"], (b, t_months, 4, 24, 72))
                self.assertEqual(shapes["prefold_concat"], (b, t_months, 20, 24, 72))
                self.assertEqual(shapes["folded_2x2"], (b, t_months, 12, 36, 80))
                self.assertEqual(shapes["metadata_conditioned"], (b, t_months, 12, 36, 80))
                self.assertEqual(shapes["axial_tokens_kv"], (b, total_tokens, 80))
                self.assertEqual(shapes["queries_q"], (b, 22, 80))
                self.assertEqual(shapes["cross_attn_out"], (b, 22, 80))
                self.assertEqual(shapes["scalar_pred"], (b, 22))

            counts = bp_mod.compute_token_counts(t_months)
            self.assertEqual(counts["tokens_per_month"], 432)
            self.assertEqual(counts["total_tokens"], total_tokens)
            self.assertEqual(counts["legacy_tokens_per_month"], 1)
            self.assertEqual(counts["legacy_total_tokens"], t_months)
            self.assertEqual(counts["retention_ratio"], 432)

    def test_invalid_window_lengths_and_batch_sizes(self) -> None:
        for bad_t in (0, -3, 1, 2, 4, 5, 9, 18, 36, True, False, 3.0, "3"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for T={bad_t!r}"):
                bp_mod.compute_stage_shapes(bad_t)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"Expected ValueError for T={bad_t!r}"):
                bp_mod.compute_token_counts(bad_t)  # type: ignore[arg-type]

        for bad_batch in (0, -1, True, False, 2.5, "4"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for batch={bad_batch!r}"):
                bp_mod.compute_stage_shapes(3, batch_size=bad_batch)  # type: ignore[arg-type]

    def test_top_level_imports_are_stdlib_only(self) -> None:
        source = _SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden_top_level = {"matplotlib", "numpy", "torch", "scipy", "pandas", "xarray"}
        top_modules = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_modules.add(node.module.split(".")[0])
        self.assertTrue(
            top_modules.isdisjoint(forbidden_top_level),
            f"Non-stdlib top-level imports found: {top_modules & forbidden_top_level}",
        )


class TestArchitecturalSpec(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = bp_mod.build_blueprint_spec()
        self.bmap = self.spec.box_map()
        self.joined_text = "\n".join(self.spec.all_text_strings())

    def test_required_stage_boxes_present(self) -> None:
        required_ids = (
            "header_band",
            "status_badge",
            "stage1_input",
            "stage2a_cnn",
            "stage2b_fno",
            "stage3_fusion",
            "stage4_concat",
            "stage4_bypass",
            "stage5_fold",
            "stage6_metadata",
            "stage6_ocean_mask",
            "stage7_axial",
            "stage7_sub1_temporal",
            "stage7_sub2_lon",
            "stage7_sub3_lat",
            "stage7_sub4_ffn",
            "stage8_queries",
            "stage8_readout",
            "row3_contrast",
            "contrast_legacy",
            "contrast_cand_a",
            "row3_protocol",
        )
        for box_id in required_ids:
            self.assertIn(box_id, self.bmap, f"Missing required box_id: {box_id}")

    def test_axial_transformer_exact_four_step_ordering(self) -> None:
        sub_ids = (
            "stage7_sub1_temporal",
            "stage7_sub2_lon",
            "stage7_sub3_lat",
            "stage7_sub4_ffn",
        )
        sub_boxes = [self.bmap[sid] for sid in sub_ids]

        # Strictly ordered top-to-bottom inside stage7_axial
        for idx in range(len(sub_boxes) - 1):
            self.assertGreater(
                sub_boxes[idx].y0,
                sub_boxes[idx + 1].y1,
                f"Sub-block {sub_ids[idx]} must sit strictly above {sub_ids[idx + 1]}",
            )

        sub_texts = [" ".join(line.text for line in box.lines) for box in sub_boxes]
        self.assertIn("Temporal Attn", sub_texts[0])
        self.assertIn("observed T months only", sub_texts[0])
        self.assertIn("Longitude Attn", sub_texts[1])
        self.assertIn("36", sub_texts[1])
        self.assertIn("Latitude Attn", sub_texts[2])
        self.assertIn("12", sub_texts[2])
        self.assertIn("FFN", sub_texts[3])

        # Internal connectors enforce exact 1 -> 2 -> 3 -> 4 sequence
        internal_pairs = {
            (arr.source_id, arr.target_id)
            for arr in self.spec.arrows
            if arr.parent_id == "stage7_axial"
        }
        self.assertEqual(
            internal_pairs,
            {
                ("stage7_sub1_temporal", "stage7_sub2_lon"),
                ("stage7_sub2_lon", "stage7_sub3_lat"),
                ("stage7_sub3_lat", "stage7_sub4_ffn"),
            },
        )

    def test_key_scientific_specifications_represented(self) -> None:
        expected_tokens = (
            "[B, T, 2, 24, 72]",
            "SSTa",
            "T300a",
            "[B, T, 8, 24, 72]",
            "[B, T, 16, 24, 72]",
            "SiLU(Conv1x1(C))",
            "[B, T, 4, 24, 72]",
            "[B, T, 20, 24, 72]",
            "[B, T, 12, 36, 80]",
            "432",
            "1,296",
            "10,368",
            "d_head=20",
            "[B, 22, 80]",
            "[B, 22]",
            "264",
            "L=2..23",
            "L=1",
            "Valid Ocean Mask",
            "No early global mean",
            "No 1-vector collapse",
            "Metadata only",
            "exact reshape",
            "Overlapping 3-mo mean",
            "overlapping 3-mo",
        )
        for token in expected_tokens:
            self.assertIn(token, self.joined_text, f"Missing specification text: {token!r}")

    def test_valid_ocean_mask_is_independent_source(self) -> None:
        incoming = [a for a in self.spec.arrows if a.target_id == "stage6_ocean_mask"]
        self.assertEqual(incoming, [], "Valid Ocean Mask must not receive post-fold Stage 6 arrows")
        outgoing = [a for a in self.spec.arrows if a.source_id == "stage6_ocean_mask"]
        self.assertEqual(
            {a.target_id for a in outgoing},
            {"stage6_metadata", "stage7_axial", "stage8_readout"},
        )
        for arrow in outgoing:
            self.assertEqual(arrow.linestyle, "dashed")


class TestTextHygiene(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = bp_mod.build_blueprint_spec()
        self.texts = self.spec.all_text_strings()

    def test_all_rendered_strings_pass_hygiene(self) -> None:
        self.assertEqual(bp_mod.check_text_hygiene(self.texts), [])

        cjk_re = re.compile(r"[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]")
        forbidden_term = "x" + "ro"
        path_re = re.compile(
            r"(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|/(?:home|Users|tmp|mnt|var|etc|opt)/)",
            re.IGNORECASE,
        )
        for item in self.texts:
            self.assertNotIn(";", item, f"Semicolon found in rendered text: {item!r}")
            self.assertIsNone(cjk_re.search(item), f"CJK found in rendered text: {item!r}")
            self.assertNotIn(
                forbidden_term,
                item.lower(),
                f"Forbidden reference term found in rendered text: {item!r}",
            )
            self.assertNotIn(
                "lossless",
                item.lower(),
                f"Overclaiming term 'lossless' found in rendered text: {item!r}",
            )
            self.assertIsNone(path_re.search(item), f"Path pattern found in rendered text: {item!r}")

    def test_disclaimers_and_legacy_contrast_present(self) -> None:
        lower_all = "\n".join(self.texts).lower()
        for phrase in (
            "proposed blueprint",
            "untrained",
            "unverified",
            "no skill claim",
            "legacy 3-token",
            "1 token / month",
            "3 tokens total",
            "432 tokens / month",
        ):
            self.assertIn(phrase, lower_all, f"Expected disclaimer/contrast phrase: {phrase!r}")

    def test_hygiene_checker_catches_violations(self) -> None:
        self.assertTrue(bp_mod.check_text_hygiene(["bad; semicolon"]))
        self.assertTrue(bp_mod.check_text_hygiene(["\u6d4b\u8bd5"]))
        self.assertTrue(bp_mod.check_text_hygiene(["mentions " + "X" + "RO"]))
        self.assertTrue(bp_mod.check_text_hygiene([chr(67) + ":\\sample\\out"]))
        self.assertTrue(bp_mod.check_text_hygiene(["/" + "home" + "/user/run"]))


class TestGeometryAndLayout(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = bp_mod.build_blueprint_spec()
        self.bmap = self.spec.box_map()

    def test_canvas_dimensions(self) -> None:
        self.assertAlmostEqual(self.spec.canvas_width, 12.8, places=6)
        self.assertAlmostEqual(self.spec.canvas_height, 8.3, places=6)
        self.assertEqual(self.spec.dpi, 300)

    def test_builtin_geometry_validator_clean(self) -> None:
        self.assertEqual(bp_mod.validate_geometry(self.spec), [])

    def test_box_bounds_non_overlap_and_child_containment(self) -> None:
        top_boxes = [b for b in self.spec.boxes if b.parent_id is None]
        for box in self.spec.boxes:
            self.assertGreater(box.w, 0.0)
            self.assertGreater(box.h, 0.0)
            self.assertGreaterEqual(box.x0, 0.15)
            self.assertLessEqual(box.x1, self.spec.canvas_width - 0.15)
            self.assertGreaterEqual(box.y0, 0.15)
            self.assertLessEqual(box.y1, self.spec.canvas_height - 0.10)

        for i in range(len(top_boxes)):
            for j in range(i + 1, len(top_boxes)):
                a, b = top_boxes[i], top_boxes[j]
                overlaps = (
                    (a.x0 < b.x1 - 1e-4)
                    and (a.x1 > b.x0 + 1e-4)
                    and (a.y0 < b.y1 - 1e-4)
                    and (a.y1 > b.y0 + 1e-4)
                )
                self.assertFalse(overlaps, f"Top-level overlap: {a.box_id} vs {b.box_id}")

        children_by_parent = {}
        for box in self.spec.boxes:
            if box.parent_id is not None:
                parent = self.bmap[box.parent_id]
                self.assertGreaterEqual(box.x0, parent.x0 + 0.02)
                self.assertLessEqual(box.x1, parent.x1 - 0.02)
                self.assertGreaterEqual(box.y0, parent.y0 + 0.02)
                self.assertLessEqual(box.y1, parent.body_y1 - 0.02)
                children_by_parent.setdefault(box.parent_id, []).append(box)

        for parent_id, kids in children_by_parent.items():
            for i in range(len(kids)):
                for j in range(i + 1, len(kids)):
                    a, b = kids[i], kids[j]
                    overlaps = (
                        (a.x0 < b.x1 - 1e-4)
                        and (a.x1 > b.x0 + 1e-4)
                        and (a.y0 < b.y1 - 1e-4)
                        and (a.y1 > b.y0 + 1e-4)
                    )
                    self.assertFalse(
                        overlaps, f"Child overlap in {parent_id}: {a.box_id} vs {b.box_id}"
                    )

    def test_arrow_polylines_bounds_alignment_and_zero_box_penetration(self) -> None:
        for arrow in self.spec.arrows:
            self.assertGreaterEqual(len(arrow.points), 2)
            for px, py in arrow.points:
                self.assertGreaterEqual(px, 0.0)
                self.assertLessEqual(px, self.spec.canvas_width)
                self.assertGreaterEqual(py, 0.0)
                self.assertLessEqual(py, self.spec.canvas_height)

            src = self.bmap[arrow.source_id]
            dst = self.bmap[arrow.target_id]
            self.assertTrue(
                bp_mod._point_on_box_boundary(arrow.points[0], src),
                f"Arrow {arrow.arrow_id} start not on {src.box_id} boundary",
            )
            self.assertTrue(
                bp_mod._point_on_box_boundary(arrow.points[-1], dst),
                f"Arrow {arrow.arrow_id} end not on {dst.box_id} boundary",
            )

            for seg_idx in range(len(arrow.points) - 1):
                p0 = arrow.points[seg_idx]
                p1 = arrow.points[seg_idx + 1]
                for box in self.spec.boxes:
                    if arrow.parent_id is not None and box.box_id == arrow.parent_id:
                        continue
                    hit = _independent_segment_hits_interior(
                        p0, p1, (box.x0, box.y0, box.x1, box.y1)
                    )
                    self.assertFalse(
                        hit,
                        f"Arrow {arrow.arrow_id} seg {seg_idx} penetrates box {box.box_id}",
                    )

    def test_conservative_text_fit_every_box(self) -> None:
        for box in self.spec.boxes:
            usable_w = box.w - 2.0 * box.pad_x
            usable_h = (box.h - box.header_height) - 2.0 * box.pad_y
            if box.title:
                tw = bp_mod.estimate_text_width(box.title, box.title_fontsize, bold=True)
                self.assertLessEqual(
                    tw,
                    usable_w + 0.02,
                    f"Box {box.box_id} title too wide ({tw:.3f} > {usable_w:.3f})",
                )
            total_h = 0.0
            for line in box.lines:
                lw = bp_mod.estimate_text_width(line.text, line.fontsize, bold=line.bold)
                self.assertLessEqual(
                    lw,
                    usable_w + 0.02,
                    f"Box {box.box_id} line {line.text!r} too wide ({lw:.3f} > {usable_w:.3f})",
                )
                total_h += bp_mod.estimate_line_height(line.fontsize)
            if box.lines:
                self.assertLessEqual(
                    total_h,
                    usable_h + 0.03,
                    f"Box {box.box_id} text block too tall ({total_h:.3f} > {usable_h:.3f})",
                )


class TestOutputSafetyAndRendering(unittest.TestCase):
    def test_validate_output_dir_refuses_existing_file_empty_and_nonempty_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_root:
            root = Path(tmp_root)

            existing_file = root / "already_file.txt"
            existing_file.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                bp_mod.validate_output_dir(existing_file)

            empty_dir = root / "already_empty_dir"
            empty_dir.mkdir()
            with self.assertRaises(FileExistsError):
                bp_mod.validate_output_dir(empty_dir)

            nonempty_dir = root / "already_nonempty_dir"
            nonempty_dir.mkdir()
            (nonempty_dir / "marker.txt").write_text("do not overwrite", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                bp_mod.validate_output_dir(nonempty_dir)

            with self.assertRaises(FileExistsError) as dot_ctx:
                bp_mod.validate_output_dir(".")
            self.assertIn("output path", str(dot_ctx.exception))

            fresh_dir = root / "fresh_subdir"
            validated = bp_mod.validate_output_dir(fresh_dir)
            self.assertEqual(validated, fresh_dir)
            self.assertFalse(fresh_dir.exists())

    def test_cli_render_outputs_and_refuses_overwrite(self) -> None:
        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("matplotlib is not installed in this environment")

        with tempfile.TemporaryDirectory() as tmp_root:
            out_dir = Path(tmp_root) / "blueprint_out"

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                rc = bp_mod.main(["--out", str(out_dir)])
            self.assertEqual(rc, 0, f"CLI failed: {stderr_buf.getvalue()}")

            created_files = sorted(p.name for p in out_dir.iterdir())
            self.assertEqual(created_files, ["ocean_blueprint.png", "ocean_blueprint.svg"])

            # PNG magic bytes + exact IHDR pixel dimensions (12.8*300 x 8.3*300)
            png_path = out_dir / "ocean_blueprint.png"
            png_bytes = png_path.read_bytes()
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(png_bytes[12:16], b"IHDR")
            width_px, height_px = struct.unpack(">II", png_bytes[16:24])
            self.assertEqual((width_px, height_px), (3840, 2490))

            # SVG XML structure + hygiene
            svg_path = out_dir / "ocean_blueprint.svg"
            svg_bytes = svg_path.read_bytes()
            svg_text = svg_bytes.decode("utf-8")
            bp_mod.assert_svg_clean(svg_text)

            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            text_nodes: List[str] = []
            for elem in root.iter():
                if elem.tag.endswith("text") or elem.tag.endswith("tspan"):
                    txt = "".join(elem.itertext())
                    text_nodes.append(txt)
                    self.assertNotIn(";", txt)
            self.assertGreater(len(text_nodes), 20)

            forbidden_term = "x" + "ro"
            self.assertNotIn(forbidden_term, svg_text.lower())
            cjk_re = re.compile(r"[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]")
            self.assertIsNone(cjk_re.search(svg_text))
            path_re = re.compile(
                r"(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|/(?:home|Users|tmp|mnt|var|etc|opt)/)",
                re.IGNORECASE,
            )
            self.assertIsNone(path_re.search(svg_text))

            # Overwrite refusal via CLI and render_blueprint API, preserving exact bytes
            stderr_again = io.StringIO()
            with redirect_stderr(stderr_again):
                rc_again = bp_mod.main(["--out", str(out_dir)])
            self.assertNotEqual(rc_again, 0)

            with self.assertRaises(FileExistsError):
                bp_mod.render_blueprint(out_dir)

            self.assertEqual(png_path.read_bytes(), png_bytes)
            self.assertEqual(svg_path.read_bytes(), svg_bytes)


if __name__ == "__main__":
    unittest.main()
