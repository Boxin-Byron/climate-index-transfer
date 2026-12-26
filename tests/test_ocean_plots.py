"""Synthetic unit and end-to-end tests for ocean.plots (no real data, no torch)."""

from __future__ import annotations

import ast
import contextlib
import csv
import io
import json
from pathlib import Path
import struct
import tempfile
from typing import Any, Dict, List, Sequence, Tuple
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import matplotlib  # noqa: F401
except ImportError:  # pragma: no cover
    matplotlib = None  # type: ignore[assignment]

plots_mod = None
if np is not None:
    from ocean import plots as plots_mod

_PLOTS_PATH = Path(__file__).resolve().parents[1] / "ocean" / "plots.py"
_EXPECTED_FILES = (
    "skill.png", "skill.svg", "memory.png", "memory.svg", "sensitivity.png", "sensitivity.svg",
)
_SEASONS = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
_ALL_BANDS = ("2-23", "2-6", "7-12", "13-18", "19-23", "13-23")
_PLOT_BANDS = ("2-6", "7-12", "13-18", "19-23")
_DIAG_METRICS = (
    "partial_obs", "partial_pred", "heat_gain", "tilt_gain",
    "indian_dr", "indian_drmse", "atlantic_dr", "atlantic_drmse",
)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _read_csv(path: Path) -> List[List[str]]:
    return list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))


def _read_png_dimensions(png_bytes: bytes) -> Tuple[int, int]:
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n") or len(png_bytes) < 24:
        raise ValueError("Invalid PNG header")
    chunk_len, chunk_type = struct.unpack(">I4s", png_bytes[8:16])
    if chunk_len != 13 or chunk_type != b"IHDR":
        raise ValueError("Missing PNG IHDR chunk")
    w, h = struct.unpack(">II", png_bytes[16:24])
    return int(w), int(h)


def _svg_text(svg_path: Path) -> Tuple[int, str]:
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    items = [
        "".join(e.itertext()).strip()
        for e in root.iter()
        if (e.tag.endswith("}text") or e.tag == "text") and "".join(e.itertext()).strip()
    ]
    return len(items), "\n".join(items)


def _build_synthetic_results(
    root: Path,
    *,
    primary: str = "C",
    static_required: bool = False,
    controlled_skill: bool = False,
    empty_all_leads: Sequence[int] = (),
) -> Tuple[str, ...]:
    neural = ("A", "B", "C", "Hu", "S") if static_required else ("A", "B", "C", "Hu")
    all_models = neural + ("Ham",)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    gate = {
        "primary": primary, "coverage_met": False, "advance_authorized": False,
        "static_required": static_required, "models_scored": list(all_models),
        "n_years": 34, "n_seasons": 12, "n_leads": 22, "n_cells": 264,
    }
    (root / "scores" / "gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")

    obs_sd = [0.65 + 0.04 * i for i in range(12)]
    offsets = {"A": 0.02, "B": 0.04, "C": 0.06, "S": 0.01, "Hu": -0.02, "Ham": -0.05}
    lead_rows, cell_rows, season_rows = [], [], []
    for model in all_models:
        if controlled_skill:
            base_r, base_rmse = (0.70, 0.55) if model == primary else ((0.50, 0.75) if model == "Ham" else ((0.90, 0.35) if model == "Hu" else (0.62, 0.63)))
        else:
            base_r, base_rmse = 0.85 + offsets[model], 0.45 - 0.5 * offsets[model]
        for lead in range(2, 24):
            l_idx = lead - 2
            lr = base_r if controlled_skill else max(-0.95, min(0.95, base_r - 0.026 * l_idx))
            lrmse = base_rmse if controlled_skill else max(0.05, base_rmse + 0.028 * l_idx)
            lead_rows.append([model, lead, lr, lrmse, 0.01, 0.88, lrmse / 0.85])
            for season in range(1, 13):
                s_idx = season - 1
                cr = base_r if controlled_skill else max(-0.95, min(0.95, lr + 0.012 * (s_idx - 5.5)))
                crmse = base_rmse if controlled_skill else max(0.05, lrmse + 0.015 * (11 - s_idx))
                if controlled_skill and model == primary and season == 1 and lead == 2:
                    crmse = 0.75  # exact tie vs Ham tests strict <
                sd = obs_sd[s_idx]
                cell_rows.append([model, lead, season, cr, crmse, 0.0, 0.9, sd, crmse / sd])
        for season in range(1, 13):
            s_idx = season - 1
            sd = obs_sd[s_idx]
            srmse = 0.55 + 0.025 * (11 - s_idx) - 0.4 * offsets[model]
            season_rows.append([model, season, max(-0.95, min(0.95, 0.60 + 0.015 * s_idx + offsets[model])), srmse, 0.0, 0.87, srmse / sd, sd])

    _write_csv(root / "scores" / "leads.csv", ("model", "lead", "r", "rmse", "bias", "sd_ratio", "nrmse"), lead_rows)
    _write_csv(root / "scores" / "cells.csv", ("model", "lead", "season", "r", "rmse", "bias", "sd_ratio", "obs_sd", "nrmse"), cell_rows)
    _write_csv(root / "scores" / "seasons.csv", ("model", "season", "r", "rmse", "bias", "sd_ratio", "nrmse", "obs_sd"), season_rows)

    diag_lead_rows, diag_band_rows = [], []
    bands_header = (
        ["model", "band"] + list(_DIAG_METRICS)
        + [f"{m}_{suf}" for m in _DIAG_METRICS for suf in ("lo", "hi")]
        + [f"{m}_undefined" for m in _DIAG_METRICS]
    )
    for m_idx, model in enumerate(all_models):
        for lead in range(2, 24):
            p_obs = 0.52 - 0.03 * (lead - 2)
            p_pred = max(-0.95, min(0.95, p_obs + 0.02 * (m_idx - 2)))
            tail = [""] * 6 if model == "Ham" else [0.30 + 0.03 * m_idx, -0.12 + 0.02 * m_idx, -0.02, 0.04 + 0.01 * m_idx, -0.01, 0.02 + 0.01 * m_idx]
            diag_lead_rows.append([model, lead, p_obs, p_pred] + tail)
        for b_idx, band in enumerate(_ALL_BANDS):
            p_obs = 0.45 - 0.08 * b_idx
            p_pred = p_obs + 0.015 * (m_idx - 2)
            if model == "Ham":
                vals = [p_obs, p_pred] + [""] * 6
                cis = [p_obs - 0.08, p_obs + 0.08, p_pred - 0.08, p_pred + 0.08] + [""] * 12
                undef = [0, 0] + [""] * 6
            else:
                hg = 0.35 - 0.05 * b_idx + 0.03 * m_idx
                tg = -0.15 + 0.04 * b_idx + 0.02 * m_idx
                vals = [p_obs, p_pred, hg, tg, -0.02, 0.03 + 0.02 * b_idx + 0.008 * m_idx, -0.01, -0.01 + 0.015 * b_idx + 0.005 * m_idx]
                cis = [b for v in vals for b in (v - 0.04, v + 0.04)]
                if model == "A" and band == "2-6":
                    cis[4], cis[5] = hg + 0.01, hg + 0.06  # point outside CI exercises vlines/hlines path
                undef = [0] * 8
            diag_band_rows.append([model, band] + vals + cis + undef)

    _write_csv(root / "diagnostics" / "leads.csv", ("model", "lead") + _DIAG_METRICS, diag_lead_rows)
    _write_csv(root / "diagnostics" / "bands.csv", bands_header, diag_band_rows)

    analog_models = ("Ham",) + neural
    diff_cols = ["diff_S0", "diff_H", "diff_truth"] + [f"diff_{m}" for m in analog_models]
    analog_rows = []
    empty_all_set = set(empty_all_leads)
    for subset in ("all", "warm", "cold"):
        for lead in range(2, 24):
            if (subset in ("warm", "cold") and lead == 23) or (subset == "all" and lead in empty_all_set):
                analog_rows.append([subset, lead, 0, 0, 12, "true"] + [""] * len(diff_cols))
                continue
            l_idx = lead - 2
            d_truth = 0.36 - 0.022 * l_idx
            analog_rows.append(
                [subset, lead, 120, 12, 12, "false", -0.04 + 0.004 * l_idx, 0.48, d_truth]
                + [d_truth + 0.02 * (i - 2) for i in range(len(analog_models))]
            )
    _write_csv(
        root / "analogs" / "lead_summary.csv",
        ["subset", "lead", "n_pairs", "n_cells", "n_cells_total", "is_empty"] + diff_cols,
        analog_rows,
    )
    return all_models


class TestStaticImports(unittest.TestCase):
    def test_no_forbidden_imports(self) -> None:
        src = _PLOTS_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_PLOTS_PATH))
        forbidden_ocean = {"score", "diagnose", "analogs"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "torch")
                    self.assertNotIn(alias.name, {"ocean.score", "ocean.diagnose", "ocean.analogs"})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotEqual(mod.split(".")[0], "torch")
                self.assertNotIn(mod, {"ocean.score", "ocean.diagnose", "ocean.analogs"})
                if mod == "ocean" or (node.level > 0 and mod == ""):
                    for alias in node.names:
                        self.assertNotIn(alias.name, forbidden_ocean)
                if node.level > 0 and mod in forbidden_ocean:
                    self.fail(f"Forbidden relative import from .{mod}")
        self.assertIn('"svg.fonttype": "none"', src)
        self.assertIn('matplotlib.use("Agg")', src)


@unittest.skipIf(np is None, "numpy is required for ocean.plots validation tests")
class TestValidationAndOverwrite(unittest.TestCase):
    def _mutate_csv(self, rel: str, fn: Any, **kw: Any) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _build_synthetic_results(root, **kw)
            p = root / rel
            rows = _read_csv(p)
            hdr, body = fn(rows[0], rows[1:])
            _write_csv(p, hdr, body)
            with self.assertRaises(plots_mod.PlotDataError, msg=rel):
                plots_mod.load_plot_inputs(root)

    def test_missing_required_columns_rejected(self) -> None:
        for rel, col in (("scores/leads.csv", "rmse"), ("analogs/lead_summary.csv", "diff_S0")):
            def drop_col(h: List[str], b: List[List[str]], col: str = col) -> Tuple[List[str], List[List[str]]]:
                i = h.index(col)
                return h[:i] + h[i + 1 :], [r[:i] + r[i + 1 :] for r in b]
            self._mutate_csv(rel, drop_col)

    def test_missing_cell_band_and_lead_rejected(self) -> None:
        self._mutate_csv("scores/cells.csv", lambda h, b: (h, b[:-1]))
        self._mutate_csv("diagnostics/bands.csv", lambda h, b: (h, [r for r in b if not (r[0] == "A" and r[1] == "19-23")]))
        self._mutate_csv("analogs/lead_summary.csv", lambda h, b: (h, [r for r in b if not (r[0] == "all" and r[1] == "23")]))

    def test_duplicate_keys_rejected(self) -> None:
        self._mutate_csv("scores/cells.csv", lambda h, b: (h, b + [b[0]]))
        self._mutate_csv("diagnostics/bands.csv", lambda h, b: (h, b + [b[0]]))
        self._mutate_csv("analogs/lead_summary.csv", lambda h, b: (h, b + [b[-1]]))  # non-plotted subset dup

    def test_nonfinite_and_invalid_values_rejected(self) -> None:
        def set_nan(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("r")] = "nan"
            return h, b

        def blank_hg(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            row = next(r for r in b if r[0] == "A" and r[1] == "2-6")
            row[h.index("heat_gain")] = ""
            return h, b

        def invert_ci(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            row = next(r for r in b if r[0] == "A" and r[1] == "2-6")
            row[h.index("tilt_gain_lo")], row[h.index("tilt_gain_hi")] = "0.5", "0.1"
            return h, b

        def mark_empty_bad(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("is_empty")] = "true"
            return h, b

        def empty_with_value(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("is_empty")], b[0][h.index("n_pairs")], b[0][h.index("n_cells")] = "true", "0", "0"
            return h, b

        def nonempty_zero_pairs(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("n_pairs")], b[0][h.index("n_cells")] = "0", "0"
            return h, b

        def r_oob(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("r")] = "1.05"
            return h, b

        def bad_lead_unicode(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("lead")] = "²"
            return h, b

        def zero_sd(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("obs_sd")] = "0.0"
            return h, b

        def bad_subset(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[-1][h.index("subset")] = "hot"
            return h, b

        def pairs_lt_cells(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("n_pairs")], b[0][h.index("n_cells")] = "5", "12"
            return h, b

        self._mutate_csv("scores/leads.csv", set_nan)
        self._mutate_csv("scores/leads.csv", r_oob)
        self._mutate_csv("scores/leads.csv", bad_lead_unicode)
        self._mutate_csv("scores/seasons.csv", zero_sd)
        self._mutate_csv("diagnostics/bands.csv", blank_hg)
        self._mutate_csv("diagnostics/bands.csv", invert_ci)
        self._mutate_csv("analogs/lead_summary.csv", mark_empty_bad)
        self._mutate_csv("analogs/lead_summary.csv", empty_with_value)
        self._mutate_csv("analogs/lead_summary.csv", nonempty_zero_pairs)
        self._mutate_csv("analogs/lead_summary.csv", bad_subset)
        self._mutate_csv("analogs/lead_summary.csv", pairs_lt_cells)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run_all_empty"
            _build_synthetic_results(root, empty_all_leads=tuple(range(2, 24)))
            with self.assertRaises(plots_mod.PlotDataError):
                plots_mod.load_plot_inputs(root)

    def test_gate_and_cross_file_consistency(self) -> None:
        def bad_sd(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("obs_sd")] = "9.9"
            return h, b

        def bad_po(h: List[str], b: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
            b[0][h.index("partial_obs")] = "0.99"
            return h, b

        self._mutate_csv("scores/seasons.csv", bad_sd)
        self._mutate_csv("diagnostics/leads.csv", bad_po)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _build_synthetic_results(root, static_required=False)
            gpath = root / "scores" / "gate.json"
            gate = json.loads(gpath.read_text(encoding="utf-8"))
            gate["primary"] = "S"
            gpath.write_text(json.dumps(gate), encoding="utf-8")
            with self.assertRaises(plots_mod.PlotDataError):
                plots_mod.load_plot_inputs(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _build_synthetic_results(root, static_required=False)
            gpath = root / "scores" / "gate.json"
            gate = json.loads(gpath.read_text(encoding="utf-8"))
            gate["static_required"] = True
            gate["models_scored"] = ["A", "B", "C", "Hu", "S", "Ham"]
            gpath.write_text(json.dumps(gate), encoding="utf-8")
            with self.assertRaises(plots_mod.PlotDataError):
                plots_mod.load_plot_inputs(root)

    def test_overwrite_protection_and_no_partial_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "run", Path(tmp) / "existing"
            _build_synthetic_results(root)
            out.mkdir()
            sentinel = out / "skill.png"
            sentinel.write_bytes(b"KEEP_ME")
            with contextlib.redirect_stderr(io.StringIO()):
                code = plots_mod.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(code, 1)
            self.assertEqual(sentinel.read_bytes(), b"KEEP_ME")
            self.assertEqual([p.name for p in out.iterdir()], ["skill.png"])

        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "run", Path(tmp) / "nonempty"
            _build_synthetic_results(root)
            out.mkdir()
            (out / "other.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                plots_mod.generate_plots(root, out)

        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "missing_run", Path(tmp) / "never_created"
            with contextlib.redirect_stderr(io.StringIO()):
                code = plots_mod.main(["--root", str(root), "--out", str(out)])
            self.assertEqual(code, 1)
            self.assertFalse(out.exists())


@unittest.skipIf(np is None or matplotlib is None, "numpy and matplotlib are required for ocean.plots rendering tests")
class TestFigureRendering(unittest.TestCase):
    def test_end_to_end_five_models_no_s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "run", Path(tmp) / "figs"
            _build_synthetic_results(root, primary="C", static_required=False)
            self.assertEqual(plots_mod.main(["--root", str(root), "--out", str(out)]), 0)
            self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(_EXPECTED_FILES))

            for stem in ("skill", "memory", "sensitivity"):
                png_bytes = (out / f"{stem}.png").read_bytes()
                width, height = _read_png_dimensions(png_bytes)
                self.assertTrue(2500 <= width <= 2700 and height > 1000)
                self.assertLess(len(png_bytes), 2 * 1024 * 1024)

            n_skill, skill_txt = _svg_text(out / "skill.svg")
            self.assertGreater(n_skill, 10)
            for tok in ("C (Primary)", "Δr = C − Ham", "Δr = C − Hu", "positive favors C", "r = 0.5", "Niño3.4 RMSE (°C)", "1984–2017", "34 target start years", "Dot = lower RMSE against the same reference."):
                self.assertIn(tok, skill_txt)
            self.assertNotIn("S (Conditional)", skill_txt)

            _, mem_txt = _svg_text(out / "memory.svg")
            for tok in (
                "C (Primary)", "H = equatorial Pacific T300 anomaly", "S₀ = initial Niño3.4 SST anomaly",
                "Y = observed or predicted Niño3.4", "Partial r(H, Y | S₀)", "All matched pairs",
                "Difference (°C)", "Observed", "Initial SST difference",
                "Response to uniform warming", "Response to west–east contrast", "Response (°C per °C)",
                "±0.2 °C", "zero-mean pattern RMS", "positive contrast = western warming / eastern cooling",
                "Ham omitted", "2-6", "7-12", "13-18", "19-23",
            ):
                self.assertIn(tok, mem_txt)
            for forbidden in ("*", "2-23", "13-23", "S (Conditional)", "Empty matched-pair"):
                self.assertNotIn(forbidden, mem_txt)

            _, sens_txt = _svg_text(out / "sensitivity.svg")
            for tok in (
                "C (Primary)", "Indian Ocean", "Atlantic Ocean", "17-year", "ΔRMSE",
                "positive = worse", "observed standard deviation", "Niño3.4 RMSE or SD (°C)",
                "Niño3.4 RMSE / observed SD", "Ratio = 1.0", "2-6", "7-12", "13-18", "19-23",
            ):
                self.assertIn(tok, sens_txt)
            sens_low = sens_txt.lower()
            for forbidden in ("causal", "contribution", "driver", "observed impact", "real effect"):
                self.assertNotIn(forbidden, sens_low)
            self.assertNotIn("S (Conditional)", sens_txt)

            internal_tokens = ("heat_gain", "tilt_gain", "diff_s0", "subset=all", "partial_obs", "partial_pred", "nrmse", "obs/truth")
            for stem, txt in (("skill", skill_txt), ("memory", mem_txt), ("sensitivity", sens_txt)):
                self.assertNotIn(";", txt, msg=f"semicolon in {stem}.svg")
                low = txt.lower()
                for internal in internal_tokens:
                    self.assertNotIn(internal, low, msg=f"internal token {internal} in {stem}.svg")

    def test_end_to_end_with_optional_s_and_primary_switch(self) -> None:
        captured: Dict[str, Any] = {}
        orig_render = plots_mod._render_figure_bytes

        def _spy_render(fig: Any, stem: str) -> Tuple[bytes, bytes]:
            captured[stem] = fig
            return orig_render(fig, stem)

        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "run", Path(tmp) / "figs_s"
            _build_synthetic_results(root, primary="B", static_required=True)
            with mock.patch.object(plots_mod, "_render_figure_bytes", side_effect=_spy_render):
                self.assertEqual(plots_mod.main(["--root", str(root), "--out", str(out)]), 0)
            self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(_EXPECTED_FILES))
            for stem in ("skill", "memory", "sensitivity"):
                _, txt = _svg_text(out / f"{stem}.svg")
                self.assertIn("B (Primary)", txt)
                self.assertIn("S (Conditional)", txt)
                self.assertNotIn("C (Primary)", txt)
            _, skill_txt = _svg_text(out / "skill.svg")
            self.assertIn("Δr = B − Ham", skill_txt)
            self.assertIn("Δr = B − Hu", skill_txt)
            ax_p, ax_an, ax_hg, ax_tg = captured["memory"].axes
            self.assertEqual(len(ax_p.lines), 8)   # 1 zero + 1 obs + 6 models
            self.assertEqual(len(ax_an.lines), 9)  # 1 zero + 1 truth + 1 diff_S0 + 6 models
            for ax in (ax_hg, ax_tg):
                self.assertEqual(len(ax.lines), 9)         # 1 zero + 3 seps + 5 neural (Ham skipped)
                self.assertEqual(len(ax.collections), 15)  # 3 * 5 neural models
            ax_io, ax_atl, ax_sd, ax_nrmse = captured["sensitivity"].axes
            for ax in (ax_io, ax_atl):
                self.assertEqual(len(ax.lines), 9)
                self.assertEqual(len(ax.collections), 15)
            self.assertEqual(len(ax_sd.lines), 5)     # Obs SD + B + S + Hu + Ham
            self.assertEqual(len(ax_nrmse.lines), 5)  # ref 1.0 + B + S + Hu + Ham

    def test_numeric_semantics_directions_and_ham_skip(self) -> None:
        captured: Dict[str, Any] = {}
        orig_render = plots_mod._render_figure_bytes

        def _spy_render(fig: Any, stem: str) -> Tuple[bytes, bytes]:
            captured[stem] = fig
            return orig_render(fig, stem)

        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "run", Path(tmp) / "figs_num"
            _build_synthetic_results(root, primary="A", static_required=False, controlled_skill=True)
            with mock.patch.object(plots_mod, "_render_figure_bytes", side_effect=_spy_render):
                plots_mod.generate_plots(root, out)

            ax_ham, ax_hu = captured["skill"].axes[2], captured["skill"].axes[3]
            np.testing.assert_allclose(np.asarray(ax_ham.images[0].get_array(), dtype=np.float64), 0.20, atol=1e-12)
            np.testing.assert_allclose(np.asarray(ax_hu.images[0].get_array(), dtype=np.float64), -0.20, atol=1e-12)
            self.assertEqual(ax_ham.images[0].get_clim(), ax_hu.images[0].get_clim())
            vmin, vmax = ax_ham.images[0].get_clim()
            self.assertAlmostEqual(vmin, -vmax, places=12)
            self.assertEqual([t.get_text() for t in ax_ham.get_yticklabels()], list(_SEASONS))
            self.assertEqual(ax_ham.collections[0].get_offsets().shape[0], 263)  # 1 exact tie excluded
            self.assertEqual(len(ax_hu.collections), 0)

            ax_p, ax_an, ax_hg, ax_tg = captured["memory"].axes
            self.assertEqual(len(ax_p.lines), 7)   # 1 zero + 1 obs + 5 models
            self.assertEqual(len(ax_an.lines), 8)  # 1 zero + 1 truth + 1 diff_S0 + 5 models
            s0_y = np.asarray(ax_an.lines[2].get_ydata(), dtype=np.float64)
            self.assertLess(float(s0_y[0]), 0.0)
            self.assertGreater(float(s0_y[-1]), 0.0)
            for ax in (ax_hg, ax_tg):
                self.assertEqual(len(ax.lines), 8)          # 1 zero + 3 seps + 4 neural (Ham skipped)
                self.assertEqual(len(ax.collections), 12)   # 3 collections * 4 neural models
                self.assertEqual([t.get_text() for t in ax.get_xticklabels()], list(_PLOT_BANDS))

            ax_io, ax_atl, ax_sd, ax_nrmse = captured["sensitivity"].axes
            self.assertEqual(ax_io.get_ylim(), ax_atl.get_ylim())
            for ax in (ax_io, ax_atl):
                self.assertEqual(len(ax.lines), 8)
                self.assertEqual(len(ax.collections), 12)
                self.assertEqual([t.get_text() for t in ax.get_xticklabels()], list(_PLOT_BANDS))
                self.assertGreater(float(np.min(ax.lines[-1].get_ydata())), 0.0)
            self.assertEqual([t.get_text() for t in ax_sd.get_xticklabels()], list(_SEASONS))
            self.assertEqual([t.get_text() for t in ax_nrmse.get_xticklabels()], list(_SEASONS))
            self.assertEqual(len(ax_sd.lines), 4)     # Obs SD + A + Hu + Ham
            self.assertEqual(len(ax_nrmse.lines), 4)  # ref 1.0 + A + Hu + Ham

    def test_primary_switch_no_duplicates_and_no_missing_c(self) -> None:
        for static_req in (False, True):
            for primary in ("A", "B", "C"):
                captured: Dict[str, Any] = {}
                orig_render = plots_mod._render_figure_bytes
                with tempfile.TemporaryDirectory() as tmp:
                    root, out = Path(tmp) / "run", Path(tmp) / "figs"
                    all_m = _build_synthetic_results(root, primary=primary, static_required=static_req)
                    with mock.patch.object(plots_mod, "_render_figure_bytes", side_effect=lambda f, s, c=captured, o=orig_render: (c.__setitem__(s, f) or o(f, s))):
                        plots_mod.generate_plots(root, out)
                    expected_all = {f"{m} (Primary)" if m == primary else ("S (Conditional)" if m == "S" else m) for m in all_m}
                    skill_labels = [t.get_text() for t in captured["skill"].legends[0].get_texts()]
                    self.assertEqual(len(skill_labels), len(set(skill_labels)))
                    self.assertEqual(set(skill_labels), expected_all)
                    mem_top = [t.get_text() for t in captured["memory"].legends[0].get_texts()]
                    mem_bot = [t.get_text() for t in captured["memory"].legends[1].get_texts()]
                    self.assertEqual(len(mem_top), len(set(mem_top)))
                    self.assertEqual(len(mem_bot), len(set(mem_bot)))
                    self.assertEqual(set(mem_top), expected_all | {"Observed", "Initial SST difference"})
                    self.assertEqual(set(mem_bot), expected_all - {"Ham"})
                    sens_top = [t.get_text() for t in captured["sensitivity"].legends[0].get_texts()]
                    sens_bot = [t.get_text() for t in captured["sensitivity"].legends[1].get_texts()]
                    self.assertEqual(len(sens_top), len(set(sens_top)))
                    self.assertEqual(len(sens_bot), len(set(sens_bot)))
                    self.assertEqual(set(sens_top), expected_all - {"Ham"})
                    exp_s_bot = {"Observed SD (c)", f"{primary} (Primary)", "Hu", "Ham"} | ({"S (Conditional)"} if static_req else set())
                    self.assertEqual(set(sens_bot), exp_s_bot)

    def test_analog_sporadic_empty_leads_leave_nan_gap(self) -> None:
        captured: Dict[str, Any] = {}
        orig_render = plots_mod._render_figure_bytes
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "run", Path(tmp) / "figs_gap"
            _build_synthetic_results(root, primary="C", static_required=False, empty_all_leads=(2, 4, 15))
            with mock.patch.object(plots_mod, "_render_figure_bytes", side_effect=lambda f, s, c=captured, o=orig_render: (c.__setitem__(s, f) or o(f, s))):
                self.assertEqual(plots_mod.main(["--root", str(root), "--out", str(out)]), 0)
            ax_an = captured["memory"].axes[1]
            # Lead 3 (idx 1) is isolated between empty leads 2 (idx 0) and 4 (idx 2).
            for line_idx in (1, 2, 3):
                y = np.asarray(ax_an.lines[line_idx].get_ydata(), dtype=np.float64)
                self.assertTrue(np.isnan(y[0]) and np.isnan(y[2]) and np.isnan(y[13]))
                self.assertTrue(np.isfinite(y[1]))
            self.assertNotEqual(ax_an.lines[1].get_marker(), "None")
            _, mem_txt = _svg_text(out / "memory.svg")
            self.assertIn("Empty matched-pair lead(s) left blank: 2, 4, 15.", mem_txt)


if __name__ == "__main__":
    unittest.main()
