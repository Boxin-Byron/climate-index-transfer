"""Unit tests for scripts.plot_ocean_states using purely synthetic CSV data."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from typing import Dict, List, Sequence
import xml.etree.ElementTree as ET

from scripts import plot_ocean_states as mod

try:
    import matplotlib  # noqa: F401
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

POINTS_HEADER = (
    "source", "band", "lead_start", "lead_end", "n_cells_total",
    "n_warm_cells", "n_cold_cells", "n_common_cells", "n_warm_pairs", "n_cold_pairs",
    "warm_s0", "warm_h", "warm_truth", "warm_b",
    "cold_s0", "cold_h", "cold_truth", "cold_b",
    "cmw_s0", "cmw_h", "cmw_truth", "cmw_b", "cmw_b_minus_truth",
)
STABILITY_HEADER = (
    "band", "metric", "point", "boot_n_total", "boot_n_valid", "boot_p025", "boot_p975",
    "n_cells_total", "point_common_cells", "boot_cells_min", "boot_cells_p025",
    "boot_cells_p50", "boot_cells_p975", "boot_cells_max",
    "l3o_n_total", "l3o_n_valid", "l3o_min", "l3o_max", "l3o_cells_min", "l3o_cells_max",
)
_REQUIRED_TEXT_TOKENS = (
    "1984–2017", "1875–1972", "common season–lead cells", "upper 300 m",
    "positive contrast", "larger for cold starts than for warm starts",
    "central 95%", "3-year", "circular block bootstrap",
    "point estimates only", "exploratory",
)
_FORBIDDEN_TEXT_TOKENS = (
    ":", ";", "_", "*", "p <", "p<", "future enso", "el ni", "la ni",
    "boot_p025", "boot_p975", "cmw_truth", "cmw_b", "warm_truth", "cold_truth",
    "warm_b", "cold_b", "n_common_cells", "boot_n_valid", "points.csv", "stability.csv",
    "13-23", "13–23", "2-23", "2–23", "2-12", "2–12",
)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(["" if row.get(col) is None else str(row[col]) for col in header])


def _synthetic_tables(out_of_interval: bool = False):
    godas_vals = {
        "2-6": (0.10, 0.12, 0.18, 0.21),
        "7-12": (0.05, 0.08, 0.20, 0.14),
        "13-18": (-0.15, -0.05, 0.30, 0.12),
        "19-23": (-0.22, -0.10, 0.08, 0.04),
    }
    soda_vals = {
        "2-6": (0.09, 0.16),
        "7-12": (0.04, 0.15),
        "13-18": (-0.10, 0.18),
        "19-23": (-0.12, 0.02),
    }
    p_rows: List[Dict[str, object]] = []
    s_rows: List[Dict[str, object]] = []
    for band, ls, le in mod.PLOT_BANDS:
        wt, wb, ct, cb = godas_vals[band]
        cmw_t, cmw_b = round(ct - wt, 6), round(cb - wb, 6)
        n_cells = 12 * (le - ls + 1)
        p_rows.append({
            "source": "GODAS", "band": band, "lead_start": ls, "lead_end": le,
            "n_cells_total": n_cells, "n_warm_cells": 20, "n_cold_cells": 20,
            "n_common_cells": 18, "n_warm_pairs": 40, "n_cold_pairs": 36,
            "warm_s0": 0.01, "warm_h": 0.35, "warm_truth": wt, "warm_b": wb,
            "cold_s0": -0.01, "cold_h": 0.36, "cold_truth": ct, "cold_b": cb,
            "cmw_s0": -0.02, "cmw_h": 0.01, "cmw_truth": cmw_t, "cmw_b": cmw_b,
            "cmw_b_minus_truth": round(cmw_b - cmw_t, 6),
        })
        swt, sct = soda_vals[band]
        p_rows.append({
            "source": "SODA", "band": band, "lead_start": ls, "lead_end": le,
            "n_cells_total": n_cells, "n_warm_cells": 20, "n_cold_cells": 20,
            "n_common_cells": 16, "n_warm_pairs": 80, "n_cold_pairs": 75,
            "warm_s0": 0.02, "warm_h": 0.34, "warm_truth": swt, "warm_b": None,
            "cold_s0": -0.01, "cold_h": 0.35, "cold_truth": sct, "cold_b": None,
            "cmw_s0": -0.03, "cmw_h": 0.01, "cmw_truth": round(sct - swt, 6),
            "cmw_b": None, "cmw_b_minus_truth": None,
        })
        for metric, pt in (("cmw_truth", cmw_t), ("cmw_b", cmw_b)):
            lo, hi = pt - 0.14, pt + 0.14
            if out_of_interval and band == "13-18" and metric == "cmw_truth":
                lo, hi = 0.05, 0.25  # point 0.45 lies strictly above interval
            elif out_of_interval and band == "7-12" and metric == "cmw_b":
                lo, hi = 0.18, 0.34  # point 0.06 lies strictly below interval
            s_rows.append({
                "band": band, "metric": metric, "point": pt,
                "boot_n_total": 100, "boot_n_valid": 100, "boot_p025": lo, "boot_p975": hi,
                "n_cells_total": n_cells, "point_common_cells": 18,
                "boot_cells_min": 10, "boot_cells_p025": 11, "boot_cells_p50": 15,
                "boot_cells_p975": 18, "boot_cells_max": 18,
                "l3o_n_total": 10, "l3o_n_valid": 10, "l3o_min": lo, "l3o_max": hi,
                "l3o_cells_min": 14, "l3o_cells_max": 18,
            })
        s_rows.append({
            "band": band, "metric": "warm_truth", "point": wt,
            "boot_n_total": 100, "boot_n_valid": 100, "boot_p025": wt - 0.1, "boot_p975": wt + 0.1,
            "n_cells_total": n_cells, "point_common_cells": 18,
            "boot_cells_min": 10, "boot_cells_p025": 11, "boot_cells_p50": 15,
            "boot_cells_p975": 18, "boot_cells_max": 18,
            "l3o_n_total": 10, "l3o_n_valid": 10, "l3o_min": wt - 0.1, "l3o_max": wt + 0.1,
            "l3o_cells_min": 14, "l3o_cells_max": 18,
        })
    # Add overlapping/merged bins with NaN values to verify they are excluded cleanly.
    for band, ls, le in (("13-23", 13, 23), ("2-23", 2, 23), ("2-12", 2, 12)):
        for src in ("GODAS", "SODA"):
            p_rows.append({
                "source": src, "band": band, "lead_start": ls, "lead_end": le,
                "n_cells_total": 132, "n_warm_cells": 0, "n_cold_cells": 0,
                "n_common_cells": 0, "n_warm_pairs": 0, "n_cold_pairs": 0,
                "warm_truth": "NaN", "cmw_truth": "NaN",
            })
        s_rows.append({
            "band": band, "metric": "cmw_truth", "point": "NaN",
            "boot_n_total": 100, "boot_n_valid": 0, "boot_p025": "", "boot_p975": "",
        })
    return p_rows, s_rows


def _write_synthetic_root(root: Path, out_of_interval: bool = False):
    p_rows, s_rows = _synthetic_tables(out_of_interval=out_of_interval)
    _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
    _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
    return p_rows, s_rows


class PlotOceanStatesValidationTests(unittest.TestCase):
    def test_import_without_numpy_or_matplotlib(self) -> None:
        script_path = Path(mod.__file__).resolve()
        saved = {name: sys.modules.get(name) for name in ("numpy", "matplotlib")}
        had = {name: name in sys.modules for name in ("numpy", "matplotlib")}
        temp_name = "_plot_ocean_states_isolated_import"
        try:
            sys.modules["numpy"] = None  # type: ignore[assignment]
            sys.modules["matplotlib"] = None  # type: ignore[assignment]
            spec = importlib.util.spec_from_file_location(temp_name, script_path)
            self.assertIsNotNone(spec)
            assert spec is not None and spec.loader is not None
            loaded = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded)
            self.assertEqual(loaded.BAND_ORDER, ("2-6", "7-12", "13-18", "19-23"))
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "state"
                root.mkdir()
                _write_synthetic_root(root)
                parsed = loaded.load_state_plot_inputs(root)
                self.assertEqual(parsed["bands"], ("2-6", "7-12", "13-18", "19-23"))
        finally:
            sys.modules.pop(temp_name, None)
            for name in ("numpy", "matplotlib"):
                if had[name]:
                    sys.modules[name] = saved[name]  # type: ignore[assignment]
                else:
                    sys.modules.pop(name, None)

    def test_load_filters_overlapping_bins_and_maps_exact_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "state"
            root.mkdir()
            _write_synthetic_root(root, out_of_interval=True)
            data = mod.load_state_plot_inputs(root)
            self.assertEqual(data["bands"], ("2-6", "7-12", "13-18", "19-23"))
            self.assertEqual(data["left"]["warm_truth"], [0.10, 0.05, -0.15, -0.22])
            self.assertEqual(data["left"]["cold_truth"], [0.18, 0.20, 0.30, 0.08])
            self.assertEqual(data["left"]["warm_b"], [0.12, 0.08, -0.05, -0.10])
            self.assertEqual(data["left"]["cold_b"], [0.21, 0.14, 0.12, 0.04])
            self.assertEqual(data["right"]["godas_obs"]["point"], [0.08, 0.15, 0.45, 0.30])
            self.assertEqual(data["right"]["godas_obs"]["lo"][2], 0.05)
            self.assertEqual(data["right"]["godas_obs"]["hi"][2], 0.25)
            self.assertEqual(data["right"]["godas_b"]["point"], [0.09, 0.06, 0.17, 0.14])
            self.assertEqual(data["right"]["godas_b"]["lo"][1], 0.18)
            self.assertEqual(data["right"]["godas_b"]["hi"][1], 0.34)
            self.assertEqual(data["right"]["soda_obs"]["point"], [0.07, 0.11, 0.28, 0.14])
            self.assertIsNone(data["right"]["soda_obs"]["lo"])
            self.assertIsNone(data["right"]["soda_obs"]["hi"])

    def test_missing_root_and_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                mod.load_state_plot_inputs(base / "absent")
            root = base / "state"
            root.mkdir()
            with self.assertRaises(FileNotFoundError):
                mod.load_state_plot_inputs(root)
            p_rows, _ = _synthetic_tables()
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            with self.assertRaises(FileNotFoundError):
                mod.load_state_plot_inputs(root)

    def test_missing_required_columns_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "state"
            root.mkdir()
            p_rows, s_rows = _synthetic_tables()
            _write_csv(root / "points.csv", [c for c in POINTS_HEADER if c != "cold_b"], p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", [c for c in STABILITY_HEADER if c != "boot_p975"], s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)

    def test_nonfinite_missing_duplicate_and_inverted_rows_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "state"
            root.mkdir()
            # NaN in required cell.
            p_rows, s_rows = _synthetic_tables()
            p_rows[0]["warm_truth"] = "NaN"
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Inf in stability bound.
            p_rows, s_rows = _synthetic_tables()
            s_rows[0]["boot_p975"] = "inf"
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Empty required cell.
            p_rows, s_rows = _synthetic_tables()
            p_rows[1]["cmw_truth"] = ""
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Duplicate row in points.csv (even in an overlapping band).
            p_rows, s_rows = _synthetic_tables()
            p_rows.append(dict(p_rows[-1]))
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Duplicate row in stability.csv.
            p_rows, s_rows = _synthetic_tables()
            s_rows.append(dict(s_rows[0]))
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Inverted interval: boot_p025 > boot_p975.
            p_rows, s_rows = _synthetic_tables()
            s_rows[0]["boot_p025"], s_rows[0]["boot_p975"] = 0.5, 0.2
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Missing required band.
            p_rows, s_rows = _synthetic_tables()
            p_rows = [r for r in p_rows if not (r["source"] == "SODA" and r["band"] == "19-23")]
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Non-empty Model B value for SODA.
            p_rows, s_rows = _synthetic_tables()
            p_rows[1]["warm_b"] = 0.1
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Mismatch between points.csv and stability.csv point.
            p_rows, s_rows = _synthetic_tables()
            s_rows[0]["point"] = float(s_rows[0]["point"]) + 0.05  # type: ignore[arg-type]
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # boot_n_valid == 0 on a required stability row.
            p_rows, s_rows = _synthetic_tables()
            s_rows[0]["boot_n_valid"] = 0
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # lead_start / lead_end mismatch on a required bin.
            p_rows, s_rows = _synthetic_tables()
            p_rows[0]["lead_end"] = 7
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # n_common_cells == 0 on a required bin.
            p_rows, s_rows = _synthetic_tables()
            p_rows[0]["n_common_cells"] = 0
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Non-empty cmw_b_minus_truth on SODA.
            p_rows, s_rows = _synthetic_tables()
            p_rows[1]["cmw_b_minus_truth"] = 0.02
            _write_csv(root / "points.csv", POINTS_HEADER, p_rows)
            _write_csv(root / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(root)
            # Non-directory --root rejected.
            not_dir = root / "not_a_dir.txt"
            not_dir.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(not_dir)

    def test_symlink_inputs_and_out_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            real_dir, link_root = base / "real", base / "state"
            real_dir.mkdir()
            link_root.mkdir()
            p_rows, s_rows = _synthetic_tables()
            real_pts = real_dir / "points.csv"
            _write_csv(real_pts, POINTS_HEADER, p_rows)
            _write_csv(link_root / "stability.csv", STABILITY_HEADER, s_rows)
            try:
                os.symlink(real_pts, link_root / "points.csv")
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            with self.assertRaises(ValueError):
                mod.load_state_plot_inputs(link_root)
            # Broken symlink as --out must also be rejected without overwrite.
            broken_out = base / "broken_out"
            os.symlink(base / "nonexistent_target", broken_out)
            _write_csv(real_dir / "stability.csv", STABILITY_HEADER, s_rows)
            with self.assertRaises(FileExistsError):
                mod.generate_state_plots(real_dir, broken_out)

    def test_refuses_existing_output_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "state"
            root.mkdir()
            _write_synthetic_root(root)
            existing_dir = base / "existing_dir"
            existing_dir.mkdir()
            with self.assertRaises(FileExistsError):
                mod.generate_state_plots(root, existing_dir)
            marker = existing_dir / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--root", str(root), "--out", str(existing_dir)]), 1)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
            existing_file = base / "existing_file"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                mod.generate_state_plots(root, existing_file)

    def test_text_and_footnote_constraints(self) -> None:
        self.assertEqual(len(mod.FIGURE_FOOTNOTE.splitlines()), 4)
        combined = "\n".join((mod.FIGURE_TITLE, mod.FIGURE_SUBTITLE, mod.FIGURE_FOOTNOTE))
        low = combined.lower()
        for required in _REQUIRED_TEXT_TOKENS:
            self.assertIn(required, low)
        for forbidden in _FORBIDDEN_TEXT_TOKENS:
            self.assertNotIn(forbidden, low)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
class PlotOceanStatesRenderTests(unittest.TestCase):
    def test_render_out_of_interval_segments_and_series_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "state"
            root.mkdir()
            _write_synthetic_root(root, out_of_interval=True)
            data = mod.load_state_plot_inputs(root)
            fig = mod.build_state_figure(data)
            self.assertEqual(len(fig.axes), 2)
            ax_left, ax_right = fig.axes

            # Both panels use exactly the 4 mutually exclusive bin labels and a y=0 dashed line.
            for ax in (ax_left, ax_right):
                self.assertEqual([lbl.get_text() for lbl in ax.get_xticklabels()], ["2–6", "7–12", "13–18", "19–23"])
                has_zero = any(
                    len(ln.get_ydata()) == 2
                    and float(ln.get_ydata()[0]) == 0.0
                    and float(ln.get_ydata()[1]) == 0.0
                    and ln.get_linestyle() == "--"
                    for ln in ax.lines
                )
                self.assertTrue(has_zero)

            # Left panel: exact colors, markers, solid+filled=obs, dashed+hollow=Model B, values, and tie visibility.
            left_series = [ln for ln in ax_left.lines if ln.get_marker() not in ("None", "", None)]
            self.assertEqual(len(left_series), 4)
            left_by_label = {ln.get_label(): ln for ln in left_series}
            expected_left = {
                "Warm state, obs.": ("#d55e00", "o", True, False, [0.10, 0.05, -0.15, -0.22]),
                "Cold state, obs.": ("#0072b2", "s", True, False, [0.18, 0.20, 0.30, 0.08]),
                "Warm state, Model B": ("#d55e00", "o", False, True, [0.12, 0.08, -0.05, -0.10]),
                "Cold state, Model B": ("#0072b2", "s", False, True, [0.21, 0.14, 0.12, 0.04]),
            }
            for lbl, (color, marker, is_solid, is_hollow, expected_ys) in expected_left.items():
                ln = left_by_label[lbl]
                self.assertEqual(str(ln.get_color()).lower(), color)
                self.assertEqual(ln.get_marker(), marker)
                self.assertEqual(ln.get_linestyle() == "-", is_solid)
                self.assertEqual(str(ln.get_markerfacecolor()).lower(), "#ffffff" if is_hollow else color)
                self.assertEqual([round(float(y), 6) for y in ln.get_ydata()], expected_ys)
            self.assertGreater(left_by_label["Warm state, Model B"].get_markersize(), left_by_label["Warm state, obs."].get_markersize())
            self.assertGreater(left_by_label["Cold state, Model B"].get_markersize(), left_by_label["Cold state, obs."].get_markersize())

            # Right panel: 3 marker-only offset series, 8 vertical bars, 16 horizontal caps (0 for SODA).
            right_series = [ln for ln in ax_right.lines if ln.get_marker() not in ("None", "", None)]
            self.assertEqual(len(right_series), 3)
            right_by_label = {ln.get_label(): ln for ln in right_series}
            expected_right = {
                "GODAS observed (95% int.)": ("#111111", "o", False, -0.2, [0.08, 0.15, 0.45, 0.30]),
                "Model B, GODAS (95% int.)": ("#d55e00", "s", True, 0.0, [0.09, 0.06, 0.17, 0.14]),
                "SODA earlier ref. (point only)": ("#009e73", "D", False, 0.2, [0.07, 0.11, 0.28, 0.14]),
            }
            for lbl, (color, marker, is_hollow, offset, expected_pts) in expected_right.items():
                ln = right_by_label[lbl]
                self.assertEqual(str(ln.get_linestyle()).lower(), "none")
                self.assertEqual(str(ln.get_color()).lower(), color)
                self.assertEqual(ln.get_marker(), marker)
                self.assertEqual(str(ln.get_markerfacecolor()).lower(), "#ffffff" if is_hollow else color)
                self.assertEqual([round(float(x), 2) for x in ln.get_xdata()], [round(i + offset, 2) for i in range(4)])
                self.assertEqual([round(float(y), 6) for y in ln.get_ydata()], expected_pts)

            v_segs, h_caps = [], []
            for coll in ax_right.collections:
                for seg in coll.get_segments():
                    x0, y0 = float(seg[0][0]), float(seg[0][1])
                    x1, y1 = float(seg[1][0]), float(seg[1][1])
                    if abs(x0 - x1) < 1e-12 and abs(y1 - y0) > 1e-12:
                        v_segs.append((round(x0, 2), round(min(y0, y1), 6), round(max(y0, y1), 6)))
                    elif abs(y0 - y1) < 1e-12 and abs(x1 - x0) > 1e-12:
                        h_caps.append((round(0.5 * (x0 + x1), 2), round(y0, 6)))
            self.assertEqual(len(v_segs), 8)
            self.assertEqual(len(h_caps), 16)
            soda_xs = {0.2, 1.2, 2.2, 3.2}
            self.assertTrue(all(x not in soda_xs for x, _lo, _hi in v_segs))
            self.assertTrue(all(xc not in soda_xs for xc, _y in h_caps))
            # Faithful out-of-interval endpoints and point markers preserved inside y-limits.
            self.assertIn((1.8, 0.05, 0.25), v_segs)  # GODAS obs 13-18 (point = 0.45)
            self.assertIn((1.0, 0.18, 0.34), v_segs)  # Model B 7-12 (point = 0.06)
            plotted_pts = {
                (round(float(x), 2), round(float(y), 6))
                for ln in right_series
                for x, y in zip(ln.get_xdata(), ln.get_ydata())
            }
            self.assertIn((1.8, 0.45), plotted_pts)
            self.assertIn((1.0, 0.06), plotted_pts)
            ylo, yhi = ax_right.get_ylim()
            self.assertLessEqual(ylo, 0.05)
            self.assertGreaterEqual(yhi, 0.45)

            # Verify required scientific text and absence of forbidden tokens on rendered figure.
            all_text = " ".join(t.get_text() for t in fig.findobj(match=lambda obj: hasattr(obj, "get_text"))).lower()
            for required in _REQUIRED_TEXT_TOKENS:
                self.assertIn(required, all_text)
            for forbidden in _FORBIDDEN_TEXT_TOKENS:
                self.assertNotIn(forbidden, all_text)

    def test_cli_writes_png_and_svg_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, out = base / "state", base / "state_figures"
            root.mkdir()
            _write_synthetic_root(root, out_of_interval=True)
            self.assertEqual(mod.main(["--root", str(root), "--out", str(out)]), 0)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["states.png", "states.svg"])
            png_bytes = (out / "states.png").read_bytes()
            svg_text = (out / "states.svg").read_text(encoding="utf-8")
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(png_bytes[12:16], b"IHDR")
            self.assertEqual(struct.unpack(">II", png_bytes[16:24]), (2596, 1232))
            self.assertIn("<svg", svg_text)
            # Parse SVG XML to verify real editable <text> nodes (svg.fonttype="none").
            svg_root = ET.fromstring(svg_text)
            text_nodes = [
                "".join(el.itertext())
                for el in svg_root.iter()
                if el.tag == "text" or el.tag.endswith("}text")
            ]
            self.assertGreater(len(text_nodes), 0)
            svg_joined = "\n".join(text_nodes)
            svg_low = svg_joined.lower()
            for required in _REQUIRED_TEXT_TOKENS:
                self.assertIn(required, svg_low)
            for forbidden in _FORBIDDEN_TEXT_TOKENS:
                self.assertNotIn(forbidden, svg_low)
            # Second invocation must refuse to overwrite existing output dir.
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--root", str(root), "--out", str(out)]), 1)
            self.assertEqual((out / "states.png").read_bytes(), png_bytes)


if __name__ == "__main__":
    unittest.main()
