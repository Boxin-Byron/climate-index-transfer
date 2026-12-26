"""Synthetic unit tests for ocean.domains (no real data, no network)."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import struct
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.text import Text as MplText
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    MplText = None  # type: ignore[assignment]

from ocean import domains, perturb


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, header: Tuple[str, ...], rows: List[List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _read_png_dimensions(path: Path) -> Tuple[int, int]:
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError("Not a valid PNG file")
    chunk_len = struct.unpack(">I", raw[8:12])[0]
    chunk_type = raw[12:16]
    if chunk_len != 13 or chunk_type != b"IHDR":
        raise AssertionError("PNG missing valid IHDR chunk")
    width, height = struct.unpack(">II", raw[16:24])
    return int(width), int(height)


def _try_symlink(link_path: Path, target: Path) -> bool:
    try:
        link_path.symlink_to(target)
        return True
    except (OSError, NotImplementedError):
        return False


if np is not None:

    @dataclass(frozen=True)
    class _SyntheticArchive:
        name: str
        fields: np.ndarray
        labels: np.ndarray
        wet: np.ndarray
        lat: np.ndarray
        lon: np.ndarray

    def _make_synthetic_grid() -> Tuple[np.ndarray, np.ndarray]:
        return np.arange(-55.0, 65.0, 5.0, dtype=np.float32), np.arange(0.0, 360.0, 5.0, dtype=np.float32)

    def _make_synthetic_wet(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        wet = np.ones((1, 2, lat.size, lon.size), dtype=bool)
        wet[0, :, lat >= 50.0, :] = False
        wet[0, :, (lat >= -10.0) & (lat <= 30.0), :7] = False
        wet[0, :, (lat >= 5.0) & (lat <= 35.0), 15:21] = False
        wet[0, :, (lat >= -35.0) & (lat <= -15.0), 23:30] = False
        wet[0, :, (lat >= -25.0) & (lat <= 15.0), 57:64] = False
        wet[0, :, 10, 24] = False  # 5S, 120E both dry
        wet[0, 1, 12, 31] = False  # 5N, 155E T300-only dry
        wet[0, 0, 11, 42] = False  # 0N, 210E SST-only dry (inside S0)
        wet[0, :, 11, 56] = False  # 0N, 280E both dry
        wet[0, :, 9, 10] = False   # inside Indian box
        wet[0, :, 13, 66] = False  # inside Atlantic box
        return wet

    def _make_synthetic_godas_archive() -> _SyntheticArchive:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        fields = np.full((1, 456, 2, 24, 72), 99.12345, dtype=np.float32)
        labels = np.full((1, 36, 12), -88.54321, dtype=np.float32)
        return _SyntheticArchive("GODAS", fields, labels, wet, lat, lon)

    def _build_complete_run(
        root: Path,
        *,
        static_required: bool = False,
        primary: str = "A",
    ) -> Dict[str, Any]:
        seeded = ("A", "B", "C", "Hu", "S") if static_required else ("A", "B", "C", "Hu")
        all_models = seeded + ("Ham",)
        seeds = [42, 43, 44, 45, 46]

        eval_dir, diag_dir = root / "eval", root / "diagnostics"
        eval_dir.mkdir(parents=True, exist_ok=True)
        diag_dir.mkdir(parents=True, exist_ok=True)

        sel_path = root / "selection.json"
        sel_obj = {
            "primary": primary,
            "static_required": static_required,
            "models": list(seeded),
            "seeds": seeds,
            "epochs": [4, 8, 12],
            "steps": [0, 24, 72, 144, 240],
            "chosen": {m: {"epoch": 4, "step": 24, "rmse": 0.5} for m in seeded},
        }
        sel_path.write_text(json.dumps(sel_obj, indent=2) + "\n", encoding="utf-8")
        sel_sha = _sha256_file(sel_path)

        dev_csv = root / "dev_summary.csv"
        dev_csv.write_text("model,epoch,step,mean_seed_rmse,ensemble_r,ensemble_rmse,long_r,long_rmse,selected\n", encoding="utf-8")
        dev_sha = _sha256_file(dev_csv)

        refit_block = {
            m: {
                str(s): {
                    "epoch": 4,
                    "step": 24,
                    "model_path": f"refit/{m}/{s}/model.pt",
                    "model_sha256": "c" * 64,
                    "done_path": f"refit/{m}/{s}/done.json",
                    "done_sha256": "d" * 64,
                    "selection_sha256": sel_sha,
                    "dev_done_sha256": "e" * 64,
                    "dev_npz_sha256": "1" * 64,
                    "pre_sha256": "2" * 64,
                }
                for s in seeds
            }
            for m in seeded
        }
        freeze_path = root / "freeze.json"
        freeze_obj = {
            "version": 1,
            "primary": primary,
            "static_required": static_required,
            "models": list(seeded),
            "seeds": seeds,
            "selection": {"path": "selection.json", "sha256": sel_sha},
            "dev_summary": {"path": "dev_summary.csv", "sha256": dev_sha},
            "chosen": {m: {"epoch": 4, "step": 24, "rmse": 0.5} for m in seeded},
            "refit": refit_block,
            "code": {"ocean/__init__.py": "b" * 64},
        }
        freeze_path.write_text(json.dumps(freeze_obj, indent=2) + "\n", encoding="utf-8")
        freeze_sha = _sha256_file(freeze_path)

        rng = np.random.default_rng(2026)
        arrays: Dict[str, np.ndarray] = {
            "truth": rng.normal(0.0, 0.8, size=(34, 12, 22)).astype(np.float32),
            "Ham": rng.normal(0.0, 0.7, size=(34, 12, 22)).astype(np.float32),
        }
        for m in seeded:
            arrays[m] = rng.normal(0.0, 0.7, size=(5, 34, 12, 22)).astype(np.float32)
        pred_path = eval_dir / "predictions.npz"
        np.savez(pred_path, **arrays)
        pred_sha = _sha256_file(pred_path)

        eval_summary = {
            "predictions_path": "eval/predictions.npz",
            "predictions_sha256": pred_sha,
            "freeze_path": "freeze.json",
            "freeze_sha256": freeze_sha,
            "primary": primary,
            "static_required": static_required,
            "models": list(seeded),
            "seeds": seeds,
            "shapes": {k: list(v.shape) for k, v in arrays.items()},
            "ham_check": {"passed": True, "max_abs_diff": 0.0, "rmse_max_abs_diff": 0.0},
            "metrics": {m: {"mean_r": 0.5} for m in all_models},
        }
        (eval_dir / "summary.json").write_text(json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8")

        metrics, skill, n_all = domains._DIAG_METRICS, domains._SEASON_SKILL, len(all_models)
        _write_csv(diag_dir / "cells.csv", ("model", "season", "lead") + metrics, [["A", "1", "2"] + ["0.0"] * len(metrics) for _ in range(n_all * 12 * 22)])
        _write_csv(diag_dir / "leads.csv", ("model", "lead") + metrics, [["A", "2"] + ["0.0"] * len(metrics) for _ in range(n_all * 22)])
        bands_hdr = ("model", "band") + metrics + tuple(f"{m}_{s}" for m in metrics for s in ("lo", "hi")) + tuple(f"{m}_undefined" for m in metrics)
        _write_csv(diag_dir / "bands.csv", bands_hdr, [["A", "2-23"] + ["0.0"] * (len(bands_hdr) - 2) for _ in range(n_all * 6)])
        seasons_hdr = ("model", "band", "season", "season_name") + metrics + skill
        _write_csv(diag_dir / "seasons.csv", seasons_hdr, [["A", "2-23", "1", "JFM"] + ["0.0"] * (len(seasons_hdr) - 4) for _ in range(n_all * 6 * 12)])
        diag_summary = {
            "schema_version": "1.0",
            "models": list(all_models),
            "seeds": seeds,
            "n_years": 34,
            "n_seasons": 12,
            "n_leads": 22,
            "bands": {k: list(v) for k, v in domains._EXPECTED_BANDS.items()},
            "bootstrap": {"seed": 20261226, "block_length": 3, "n_draws": 10000, "ci_percentiles": [2.5, 97.5]},
            "verification": {"eval_atol": 1e-4, "ref_atol": 1e-6, "sha256_verified_files": len(seeded) * 5, "max_eval_abs_diff": {m: 0.0 for m in seeded}},
            "undefined_counts": {"cells": {}, "bootstrap_bands": {}},
            "seasonal_amj_vs_djf": {},
        }
        (diag_dir / "summary.json").write_text(json.dumps(diag_summary, indent=2) + "\n", encoding="utf-8")
        return {"seeded": seeded, "all_models": all_models}


class TestDomainCliParser(unittest.TestCase):
    """Pure-Python CLI parser and RC config checks."""

    def test_cli_accepts_expected_flags_and_plot_rc_complete(self) -> None:
        args = domains._build_parser().parse_args(["--root", "RUN", "--data", "data", "--out", "RUN/domains"])
        self.assertEqual(args.root, Path("RUN"))
        self.assertEqual(args.data, Path("data"))
        self.assertEqual(args.out, Path("RUN/domains"))
        self.assertEqual(domains._PLOT_RC["svg.fonttype"], "none")
        self.assertEqual(domains._PLOT_RC["savefig.bbox"], "standard")
        self.assertIn("hatch.linewidth", domains._PLOT_RC)


@unittest.skipUnless(np is not None, "numpy is required")
class TestDomainGeometryAndPatterns(unittest.TestCase):
    """Verify spatial box endpoints, coverage bounds, and prescribed perturbation properties."""

    def test_boxes_and_coverage_match_perturb(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        lat_edges = domains._grid_edges(lat, 24, 5.0, "lat")
        lon_edges = domains._grid_edges(lon, 72, 5.0, "lon")
        self.assertAlmostEqual(float(lat[0]), -55.0, places=6)
        self.assertAlmostEqual(float(lat[-1]), 60.0, places=6)
        self.assertAlmostEqual(float(lat_edges[0]), -57.5, places=6)
        self.assertAlmostEqual(float(lat_edges[-1]), 62.5, places=6)
        self.assertAlmostEqual(float(lon_edges[0]), -2.5, places=6)
        self.assertAlmostEqual(float(lon_edges[-1]), 357.5, places=6)

        masks = perturb.build_spatial_masks(lat, lon, wet)
        expected_rects = {
            "S0": (187.5, 242.5, -7.5, 7.5),
            "H": (117.5, 282.5, -7.5, 7.5),
            "indian": (37.5, 112.5, -22.5, 22.5),
            "atlantic": (302.5, 347.5, -22.5, 22.5),
        }
        for name, exp in expected_rects.items():
            self.assertEqual(domains._box_rect(masks["boxes"][name], lat_edges, lon_edges, name), exp, msg=name)
        self.assertFalse(np.any(masks["boxes"]["S0"] & ~masks["boxes"]["H"]))

    def test_uniform_and_dipole_perturbation_properties(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        wet_t300 = wet[0, 1]
        pat = perturb.build_perturbation_patterns(lat, lon, wet_t300, delta=0.2)
        h_wet, w = pat["h_wet"], pat["weights"]
        heat_pos, tilt_pos = 0.2 * pat["heat_unit"], 0.2 * pat["tilt_unit"]

        np.testing.assert_allclose(heat_pos[h_wet], 0.2, rtol=0.0, atol=1e-12)
        self.assertEqual(int(np.count_nonzero(heat_pos[~h_wet])), 0)
        self.assertLess(abs(float(np.sum(w * tilt_pos))), 1e-6)
        self.assertLess(abs(float(np.sqrt(np.sum(w * tilt_pos * tilt_pos))) - 0.2), 1e-6)
        self.assertEqual(int(np.count_nonzero(tilt_pos[~h_wet])), 0)

        west_wet = h_wet & (lon[None, :] < 200.0)
        east_wet = h_wet & (lon[None, :] >= 200.0)
        self.assertTrue(np.all(tilt_pos[west_wet] > 0.0))
        self.assertTrue(np.all(tilt_pos[east_wet] < 0.0))
        idx_eq, idx_200 = int(np.where(lat == 0.0)[0][0]), int(np.where(lon == 200.0)[0][0])
        self.assertGreater(float(tilt_pos[idx_eq, idx_200 - 1]), 0.0)
        self.assertLess(float(tilt_pos[idx_eq, idx_200]), 0.0)

        x = np.random.default_rng(11).normal(0.0, 1.0, size=(2, 3, 2, 24, 72)).astype(np.float32)
        for unit in (pat["heat_unit"], pat["tilt_unit"]):
            np.testing.assert_array_equal(perturb.apply_t300_perturbation(x, unit, 0.2)[:, :, 0], x[:, :, 0])


@unittest.skipUnless(np is not None, "numpy is required")
class TestPrerequisitesAndNoOverwrite(unittest.TestCase):
    """Verify strict pre-flight gating, zero GODAS access on failure, and overwrite refusal."""

    def _assert_rejected_no_godas(self, root: Path, out: Path, data_dir: Path) -> None:
        spy = mock.Mock(side_effect=AssertionError("load_archive must not be called"))
        with mock.patch.dict(sys.modules, {"ocean.data": types.SimpleNamespace(load_archive=spy)}):
            with self.assertRaises((FileNotFoundError, FileExistsError, ValueError)):
                domains.render_domains(root, data_dir, out)
        spy.assert_not_called()

    def test_invalid_or_incomplete_runs_block_godas_read(self) -> None:
        cases = (
            "missing_freeze", "missing_predictions", "missing_eval_summary",
            "missing_selection", "missing_dev_summary", "missing_diag_dir", "missing_diag_csv",
            "bad_freeze_sha", "bad_pred_sha", "bad_selection_sha", "bad_dev_summary_sha",
            "bool_freeze_version", "missing_chosen_model", "missing_refit_seed",
            "missing_S_array", "unexpected_S_array", "ham_check_failed", "npy_spoofing_npz",
            "bad_diag_n_draws", "bool_diag_n_draws", "bad_diag_ci_percentiles",
            "bad_diag_bootstrap_seed", "bad_diag_max_eval_diff", "bad_diag_verified_count",
            "bool_diag_bands",
        )
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    root, data_dir, out = tmp_path / "run", tmp_path / "data", tmp_path / "run" / "domains"
                    data_dir.mkdir()
                    _build_complete_run(root, static_required=(case == "missing_S_array"))

                    def _edit_json(rel: str, fn: Any) -> None:
                        p = root / rel
                        obj = json.loads(p.read_text(encoding="utf-8"))
                        fn(obj)
                        p.write_text(json.dumps(obj), encoding="utf-8")

                    def _resync_freeze_sha() -> None:
                        _edit_json("eval/summary.json", lambda o: o.__setitem__("freeze_sha256", _sha256_file(root / "freeze.json")))

                    def _resync_pred_sha() -> None:
                        _edit_json("eval/summary.json", lambda o: o.__setitem__("predictions_sha256", _sha256_file(root / "eval" / "predictions.npz")))

                    if case == "missing_freeze":
                        (root / "freeze.json").unlink()
                    elif case == "missing_predictions":
                        (root / "eval" / "predictions.npz").unlink()
                    elif case == "missing_eval_summary":
                        (root / "eval" / "summary.json").unlink()
                    elif case == "missing_selection":
                        (root / "selection.json").unlink()
                    elif case == "missing_dev_summary":
                        (root / "dev_summary.csv").unlink()
                    elif case == "missing_diag_dir":
                        for f in (root / "diagnostics").iterdir():
                            f.unlink()
                        (root / "diagnostics").rmdir()
                    elif case == "missing_diag_csv":
                        (root / "diagnostics" / "bands.csv").unlink()
                    elif case == "bad_freeze_sha":
                        _edit_json("eval/summary.json", lambda o: o.__setitem__("freeze_sha256", "0" * 64))
                    elif case == "bad_pred_sha":
                        _edit_json("eval/summary.json", lambda o: o.__setitem__("predictions_sha256", "f" * 64))
                    elif case == "bad_selection_sha":
                        _edit_json("selection.json", lambda o: o.__setitem__("primary", "B"))
                    elif case == "bad_dev_summary_sha":
                        (root / "dev_summary.csv").write_text("tampered\n", encoding="utf-8")
                    elif case == "bool_freeze_version":
                        _edit_json("freeze.json", lambda o: o.__setitem__("version", True))
                        _resync_freeze_sha()
                    elif case == "missing_chosen_model":
                        _edit_json("freeze.json", lambda o: o["chosen"].pop("Hu"))
                        _resync_freeze_sha()
                    elif case == "missing_refit_seed":
                        _edit_json("freeze.json", lambda o: o["refit"]["A"].pop("46"))
                        _resync_freeze_sha()
                    elif case == "missing_S_array":
                        p = root / "eval" / "predictions.npz"
                        with np.load(p, allow_pickle=False) as npz:
                            kept = {k: npz[k] for k in npz.files if k != "S"}
                        np.savez(p, **kept)
                        _resync_pred_sha()
                    elif case == "unexpected_S_array":
                        p = root / "eval" / "predictions.npz"
                        with np.load(p, allow_pickle=False) as npz:
                            kept = {k: npz[k] for k in npz.files}
                        kept["S"] = np.zeros((5, 34, 12, 22), dtype=np.float32)
                        np.savez(p, **kept)
                        _resync_pred_sha()
                    elif case == "ham_check_failed":
                        _edit_json("eval/summary.json", lambda o: o["ham_check"].__setitem__("passed", False))
                    elif case == "npy_spoofing_npz":
                        p = root / "eval" / "predictions.npz"
                        with p.open("wb") as fh:
                            np.save(fh, np.zeros((34, 12, 22), dtype=np.float32))
                        _resync_pred_sha()
                    elif case == "bad_diag_n_draws":
                        _edit_json("diagnostics/summary.json", lambda o: o["bootstrap"].__setitem__("n_draws", 500))
                    elif case == "bool_diag_n_draws":
                        _edit_json("diagnostics/summary.json", lambda o: o["bootstrap"].__setitem__("n_draws", True))
                    elif case == "bad_diag_ci_percentiles":
                        _edit_json("diagnostics/summary.json", lambda o: o["bootstrap"].__setitem__("ci_percentiles", [5.0, 95.0]))
                    elif case == "bad_diag_bootstrap_seed":
                        _edit_json("diagnostics/summary.json", lambda o: o["bootstrap"].__setitem__("seed", 12345))
                    elif case == "bad_diag_max_eval_diff":
                        _edit_json("diagnostics/summary.json", lambda o: o["verification"]["max_eval_abs_diff"].__setitem__("A", 2e-4))
                    elif case == "bad_diag_verified_count":
                        _edit_json("diagnostics/summary.json", lambda o: o["verification"].__setitem__("sha256_verified_files", 1))
                    elif case == "bool_diag_bands":
                        _edit_json("diagnostics/summary.json", lambda o: o["bands"].__setitem__("2-23", [True, 23]))

                    self._assert_rejected_no_godas(root, out, data_dir)
                    self.assertFalse(out.exists())

    def test_refuses_overwrite_and_rejects_file_or_symlink_paths(self) -> None:
        for fname in ("domains.png", "domains.svg", "other.txt"):
            with self.subTest(existing=fname):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    root, data_dir, out = tmp_path / "run", tmp_path / "data", tmp_path / "run" / "domains"
                    data_dir.mkdir()
                    out.mkdir(parents=True)
                    (out / fname).write_bytes(b"keep-me")
                    _build_complete_run(root)
                    self._assert_rejected_no_godas(root, out, data_dir)
                    self.assertEqual((out / fname).read_bytes(), b"keep-me")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root, data_dir, out_file = tmp_path / "run", tmp_path / "data", tmp_path / "not_a_dir"
            data_dir.mkdir()
            out_file.write_bytes(b"keep-file")
            _build_complete_run(root)
            self._assert_rejected_no_godas(root, out_file, data_dir)
            self.assertEqual(out_file.read_bytes(), b"keep-file")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root, data_dir, real_dir = tmp_path / "run", tmp_path / "data", tmp_path / "real_out"
            data_dir.mkdir()
            real_dir.mkdir()
            _build_complete_run(root)
            out_link = tmp_path / "link_out"
            if _try_symlink(out_link, real_dir):
                self._assert_rejected_no_godas(root, out_link, data_dir)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root, data_dir, real_eval = tmp_path / "run", tmp_path / "data", tmp_path / "real_eval"
            data_dir.mkdir()
            _build_complete_run(root)
            (root / "eval").rename(real_eval)
            if _try_symlink(root / "eval", real_eval):
                self._assert_rejected_no_godas(root, tmp_path / "out", data_dir)


@unittest.skipUnless(np is not None and matplotlib is not None, "numpy and matplotlib are required")
class TestRenderedOutputsPixelsAndText(unittest.TestCase):
    """End-to-end synthetic rendering, pixel color integrity, editable SVG, CLI, and text bounds."""

    def test_end_to_end_outputs_for_both_static_modes_and_cli(self) -> None:
        for static_req in (False, True):
            with self.subTest(static_required=static_req):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    root, data_dir, out = tmp_path / "run", tmp_path / "data", tmp_path / "run" / "domains"
                    data_dir.mkdir()
                    _build_complete_run(root, static_required=static_req)
                    spy = mock.Mock(return_value=_make_synthetic_godas_archive())
                    with mock.patch.dict(sys.modules, {"ocean.data": types.SimpleNamespace(load_archive=spy)}):
                        png_path, svg_path = domains.render_domains(root, data_dir, out)
                    spy.assert_called_once()
                    self.assertEqual(spy.call_args[0][1], "GODAS")
                    self.assertEqual(sorted(p.name for p in out.iterdir()), ["domains.png", "domains.svg"])

                    png_bytes = png_path.stat().st_size
                    self.assertGreater(png_bytes, 0)
                    self.assertLess(png_bytes, 2 * 1024 * 1024)
                    width, height = _read_png_dimensions(png_path)
                    self.assertTrue(2500 <= width <= 2900 and height > 1500)

                    svg_text = svg_path.read_text(encoding="utf-8")
                    self.assertIn("<svg", svg_text)
                    self.assertIn("<text", svg_text)
                    for forbidden in ("99.12345", "-88.54321", str(tmp_path), "C:\\", "/home/", "/Users/"):
                        self.assertNotIn(forbidden, svg_text)
                    svg_root = ET.fromstring(svg_text)
                    text_blob = " ".join("".join(el.itertext()) for el in svg_root.iter() if el.tag.endswith("text"))
                    for forbidden_text in ("1984", "2017"):
                        self.assertNotIn(forbidden_text, text_blob)
                    for required_phrase in ("SST + T300", "Fixed-SST subsurface T300 perturbations", "ΔSST = 0", "−q", "197.5°E"):
                        self.assertIn(required_phrase, text_blob)

        # CLI exit codes and sanitized stderr (never leaks personal/temp root paths)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root, data_dir, out = tmp_path / "run", tmp_path / "data", tmp_path / "run" / "domains"
            data_dir.mkdir()
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = domains.main(["--root", str(root), "--data", str(data_dir), "--out", str(out)])
            self.assertEqual(rc, 1)
            self.assertNotIn(str(tmp_path), stderr_buf.getvalue())

            _build_complete_run(root)
            spy = mock.Mock(return_value=_make_synthetic_godas_archive())
            with mock.patch.dict(sys.modules, {"ocean.data": types.SimpleNamespace(load_archive=spy)}):
                rc_ok = domains.main(["--root", str(root), "--data", str(data_dir), "--out", str(out)])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["domains.png", "domains.svg"])

    def test_rendered_pixels_preserve_bright_land_and_ocean_without_alpha_darkening(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        fig, _ = domains.build_domains_figure(lat, lon, wet)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        ax_map, ax_heat = fig.axes[0], fig.axes[1]

        def _rgb_at(ax: Any, x: float, y: float) -> np.ndarray:
            dx, dy = ax.transData.transform((x, y))
            return rgba[int(round(rgba.shape[0] - 1 - dy)), int(round(dx)), :3].astype(np.int32)

        # Open ocean and land far from boxes/labels must match base colors (no dark alpha wash)
        np.testing.assert_allclose(_rgb_at(ax_map, 180.0, -40.0), np.array([229, 242, 250]), atol=4)
        np.testing.assert_allclose(_rgb_at(ax_map, 15.0, 15.0), np.array([211, 216, 223]), atol=4)
        # Zoomed heat panel outside H must remain pale ocean, not opaque gray bad-value fill
        np.testing.assert_allclose(_rgb_at(ax_heat, 125.0, 15.0), np.array([229, 242, 250]), atol=4)
        # Tinted H (outside S0) and S0 remain bright and hue-differentiated
        h_rgb, s0_rgb = _rgb_at(ax_map, 150.0, 0.0), _rgb_at(ax_map, 215.0, 0.0)
        self.assertGreater(int(h_rgb[2]), int(h_rgb[0]) + 15)
        self.assertGreater(int(s0_rgb[0]), int(s0_rgb[2]) - 15)

    def test_all_visible_english_text_inside_canvas_and_non_overlapping(self) -> None:
        lat, lon = _make_synthetic_grid()
        wet = _make_synthetic_wet(lat, lon)
        fig, info = domains.build_domains_figure(lat, lon, wet)
        self.assertAlmostEqual(info["split_edge_lon"], 197.5, places=6)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        canvas_bbox, tol_px = fig.bbox, 2.0

        checked: List[Tuple[str, Any]] = []
        for obj in fig.findobj(MplText):
            if not obj.get_visible():
                continue
            txt = obj.get_text().strip()
            if not txt:
                continue
            bbox = obj.get_window_extent(renderer=renderer)
            if bbox.width <= 0.0 or bbox.height <= 0.0:
                continue
            self.assertGreaterEqual(bbox.x0, canvas_bbox.x0 - tol_px, msg=f"Left clip: {txt!r}")
            self.assertLessEqual(bbox.x1, canvas_bbox.x1 + tol_px, msg=f"Right clip: {txt!r}")
            self.assertGreaterEqual(bbox.y0, canvas_bbox.y0 - tol_px, msg=f"Bottom clip: {txt!r}")
            self.assertLessEqual(bbox.y1, canvas_bbox.y1 + tol_px, msg=f"Top clip: {txt!r}")
            checked.append((txt, bbox))

        self.assertGreater(len(checked), 20)
        # Check pairwise non-overlap across all major visible text elements
        for i in range(len(checked)):
            for j in range(i + 1, len(checked)):
                name_i, box_i = checked[i]
                name_j, box_j = checked[j]
                self.assertFalse(box_i.overlaps(box_j), msg=f"Overlap: {name_i!r} vs {name_j!r}")


if __name__ == "__main__":
    unittest.main()
