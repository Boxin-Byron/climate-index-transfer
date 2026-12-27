"""Synthetic unit tests for ocean_memory.intervene (no real data, no network)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from scipy.io import netcdf_file
except ImportError:
    netcdf_file = None  # type: ignore[assignment]

try:
    if torch is not None:
        import ocean.models as ocean_models
    else:
        ocean_models = None  # type: ignore[assignment]
except ImportError:
    ocean_models = None  # type: ignore[assignment]

import ocean_memory.intervene as intervene


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


if np is not None:

    def _make_grid() -> Tuple[np.ndarray, np.ndarray]:
        lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
        lon = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
        return lat, lon

    def _make_wet() -> np.ndarray:
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        wet[0, :, 0, :] = False
        wet[0, :, -1, :8] = False
        # Dry cells inside H box [lat -5..5 -> idx 10..12, lon 120..280 -> idx 24..56]
        wet[0, :, 10, 24] = False  # 5S, 120E dry in both
        wet[0, 1, 12, 30] = False  # 5N, 150E dry in T300a only (west)
        wet[0, 0, 11, 42] = False  # 0N, 210E dry in SSTa only (east, inside S0)
        wet[0, :, 11, 56] = False  # 0N, 280E dry in both (east)
        return wet

    def _write_synthetic_godas_nc(
        data_dir: Path,
        fields: np.ndarray,
        labels: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
    ) -> None:
        in_path = data_dir / "GODAS.input.36mon.1980_2015.nc"
        nc = netcdf_file(str(in_path), "w")
        try:
            nc.createDimension("row", 36)
            nc.createDimension("lev", 36)
            nc.createDimension("lat", 24)
            nc.createDimension("lon", 72)
            v_lev = nc.createVariable("lev", "d", ("lev",))
            v_lev[:] = np.arange(1.0, 37.0, dtype=np.float64)
            v_lat = nc.createVariable("lat", "f", ("lat",))
            v_lat[:] = lat.astype(np.float32)
            v_lon = nc.createVariable("lon", "f", ("lon",))
            v_lon[:] = lon.astype(np.float32)
            for ch_idx, ch_name in enumerate(("sst", "t300")):
                var = nc.createVariable(ch_name, "f", ("row", "lev", "lat", "lon"))
                for row_idx in range(36):
                    var[row_idx] = fields[0, 12 * row_idx : 12 * row_idx + 36, ch_idx]
        finally:
            nc.close()

        lbl_path = data_dir / "GODAS.label.12mn_3mv.1982_2017.nc"
        nc_lbl = netcdf_file(str(lbl_path), "w")
        try:
            nc_lbl.createDimension("row", 36)
            nc_lbl.createDimension("lev", 12)
            nc_lbl.createDimension("lat", 1)
            nc_lbl.createDimension("lon", 1)
            v_lev = nc_lbl.createVariable("lev", "d", ("lev",))
            v_lev[:] = np.arange(1.0, 13.0, dtype=np.float64)
            v_pr = nc_lbl.createVariable("pr", "f", ("row", "lev", "lat", "lon"))
            v_pr[:, :, 0, 0] = labels[0]
        finally:
            nc_lbl.close()


if np is not None and torch is not None and ocean_models is not None:

    def _sharpen_test_routing(branch: nn.Module) -> None:
        # Random initial logits can assign almost identical weights everywhere.
        # Exercise a clearly nonuniform synthetic field rather than testing
        # whether roundoff in an untrained model clears an effect-size cutoff.
        with torch.no_grad():
            for conv in (branch.logit_conv1, branch.logit_conv2):
                conv.weight.mul_(12.0)

    class _FastModelB(nn.Module):
        """Lightweight test stand-in for B wrapping a real Branch2Region(static=False)."""

        def __init__(self) -> None:
            super().__init__()
            self.branch2 = ocean_models.Branch2Region(static=False)
            _sharpen_test_routing(self.branch2)
            self.readout_b2 = nn.Linear(8, 22)
            self.readout_time = nn.Parameter(torch.tensor([-0.3, 0.2, 0.7], dtype=torch.float32))
            self.readout_month = nn.Embedding(12, 22)
            self.lead_scale = nn.Parameter(torch.linspace(0.8, 1.2, 22, dtype=torch.float32))

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            b, t = x.shape[:2]
            month_idx = torch.remainder(month.to(dtype=torch.long), 12)
            wet_bool = wet.to(dtype=torch.bool)
            x_clean = torch.where(wet_bool[:, None, :, :, :], x.to(dtype=torch.float32), x.new_zeros(()))
            wet_any = wet_bool[:, 0] | wet_bool[:, 1]
            wet_any_bt = wet_any[:, None, :, :].expand(b, t, 24, 72).reshape(b * t, 1, 24, 72)
            wet_any_bt_f = wet_any_bt.to(dtype=torch.float32)
            x_flat = x_clean.reshape(b * t, 2, 24, 72)

            f2 = self.branch2(x_flat, wet_any_bt, wet_any_bt_f)  # [b*t, 8, 24, 72]
            f2_mean = f2.reshape(b, t, 8, 24, 72).mean(dim=(1, 3, 4))
            t_mean = x_clean.mean(dim=(2, 3, 4))  # [b, t]
            t_term = (t_mean * self.readout_time[None, :]).sum(dim=1, keepdim=True)
            out = (
                self.readout_b2(f2_mean)
                + t_term * self.lead_scale[None, :]
                + self.readout_month(month_idx)
            )
            return out.to(dtype=torch.float32)

    class _FastModelC(nn.Module):
        """Lightweight test stand-in for C sensitive to T300a spatial structure, order, and month."""

        def __init__(self) -> None:
            super().__init__()
            lat_w = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32)[:, None]
            lon_w = torch.sin(torch.linspace(0.0, 8.0 * math.pi, 72, dtype=torch.float32))[None, :]
            self.register_buffer("spatial_pat", lat_w * lon_w)
            self.readout_time = nn.Parameter(torch.tensor([-0.4, 0.25, 0.8], dtype=torch.float32))
            self.readout_pat = nn.Parameter(torch.linspace(0.1, 0.5, 22, dtype=torch.float32))
            self.readout_month = nn.Embedding(12, 22)

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            month_idx = torch.remainder(month.to(dtype=torch.long), 12)
            wet_bool = wet.to(dtype=torch.bool)
            x_clean = torch.where(wet_bool[:, None, :, :, :], x.to(dtype=torch.float32), x.new_zeros(()))
            t_mean = x_clean.mean(dim=(2, 3, 4))
            t_term = (t_mean * self.readout_time[None, :]).sum(dim=1, keepdim=True)
            pat_term = (x_clean[:, :, 1] * self.spatial_pat[None, None, :, :]).mean(dim=(1, 2, 3))
            out = t_term + pat_term[:, None] * self.readout_pat[None, :] + self.readout_month(month_idx)
            return out.to(dtype=torch.float32)

    class _ConstantModelC(nn.Module):
        """Constant zero predictor for testing non-finite r=NaN CSV finiteness consistency."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("bias", torch.zeros(22, dtype=torch.float32))

        def forward(
            self,
            x: torch.Tensor,
            month: torch.Tensor,
            wet: torch.Tensor,
        ) -> torch.Tensor:
            del month, wet
            return self.bias[None, :].expand(x.shape[0], 22).clone()

    def _build_fast_model(name: str, months: int = 3) -> nn.Module:
        if months != 3:
            raise ValueError(f"Expected months=3, got {months}")
        if name == "B":
            return _FastModelB()
        if name == "C":
            return _FastModelC()
        raise ValueError(f"Unexpected model name {name!r}")

    def _build_fast_model_constant_c(name: str, months: int = 3) -> nn.Module:
        if months != 3:
            raise ValueError(f"Expected months=3, got {months}")
        if name == "B":
            return _FastModelB()
        if name == "C":
            return _ConstantModelC()
        raise ValueError(f"Unexpected model name {name!r}")

    def _make_synthetic_run_fixture(
        root_tmp: Path,
        *,
        with_sidecars: bool = True,
        pred_bias_b2: float = 0.0,
        include_seeds_key: bool = True,
        four_model_metadata: bool = False,
        constant_model_c: bool = False,
    ) -> Tuple[Path, Path]:
        import ocean.data as ocean_data
        import ocean.perturb as ocean_perturb

        old_dir = root_tmp / "old_run"
        data_dir = root_tmp / "data"
        data_dir.mkdir()

        rng = np.random.default_rng(2026)
        lat, lon = _make_grid()
        wet = _make_wet()
        fields = rng.normal(0.0, 0.7, size=(1, 456, 2, 24, 72)).astype(np.float32)
        fields = np.where(wet[:, None, :, :, :], fields, np.float32(0.0))
        labels = rng.normal(0.0, 0.9, size=(1, 36, 12)).astype(np.float32)
        _write_synthetic_godas_nc(data_dir, fields, labels, lat, lon)

        archive = ocean_data.load_archive(data_dir, "GODAS")
        issues = ocean_data.make_issues(archive, 2, 36, months=3)
        truth = np.ascontiguousarray(ocean_data.cube(issues, issues.y), dtype=np.float32)
        masks_info = ocean_perturb.build_spatial_masks(archive.lat, archive.lon, archive.wet)
        s0_cube, h_cube = ocean_perturb.compute_hydrographic_proxies(
            archive,
            issues,
            ocean_data.batch,
            ocean_data.cube,
            masks_info["s0_weights"],
            masks_info["h_weights"],
            batch_size=64,
        )

        refit_entries: Dict[str, Dict[str, Dict[str, Any]]] = {}
        eval_preds: Dict[str, np.ndarray] = {}

        builder_fn = _build_fast_model_constant_c if constant_model_c else _build_fast_model
        for model_name in ("B", "C"):
            refit_entries[model_name] = {}
            seed_cubes: List[np.ndarray] = []
            for s_idx, seed in enumerate(intervene.DEFAULT_SEEDS):
                torch.manual_seed(seed + (100 if model_name == "C" else 0))
                model_obj = builder_fn(model_name, months=3)
                model_obj.eval()

                mdir = old_dir / "refit" / model_name / str(seed)
                mdir.mkdir(parents=True)
                model_pt = mdir / "model.pt"
                torch.save(model_obj.state_dict(), model_pt)
                model_sha = _sha256_path(model_pt)

                done_path = mdir / "done.json"
                done_payload = {
                    "model": model_name,
                    "seed": seed,
                    "epoch": 4,
                    "step": 72,
                    "sha256": model_sha,
                }
                done_path.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
                done_sha = _sha256_path(done_path)

                refit_entries[model_name][str(seed)] = {
                    "epoch": 4,
                    "step": 72,
                    "model_path": f"refit/{model_name}/{seed}/model.pt",
                    "model_sha256": model_sha,
                    "done_path": f"refit/{model_name}/{seed}/done.json",
                    "done_sha256": done_sha,
                }

                base_cube = intervene.predict_with_transform(
                    model_obj,
                    archive,
                    issues,
                    ocean_data.batch,
                    ocean_data.cube,
                    batch_size=64,
                )
                saved_base = base_cube.copy()
                if model_name == "B" and s_idx == 2 and pred_bias_b2 != 0.0:
                    saved_base[0, 0, 0] = np.float32(saved_base[0, 0, 0] + pred_bias_b2)
                seed_cubes.append(saved_base)

            eval_preds[model_name] = np.ascontiguousarray(np.stack(seed_cubes, axis=0), dtype=np.float32)

        eval_dir = old_dir / "eval"
        eval_dir.mkdir(parents=True)
        pred_path = eval_dir / "predictions.npz"
        pred_payload: Dict[str, np.ndarray] = {
            "truth": truth,
            "B": eval_preds["B"],
            "C": eval_preds["C"],
        }
        if include_seeds_key:
            pred_payload["seeds"] = np.asarray(intervene.DEFAULT_SEEDS, dtype=np.int64)
        np.savez(pred_path, **pred_payload)
        pred_sha = _sha256_path(pred_path)

        sel_path = old_dir / "selection.json"
        sel_path.write_text(json.dumps({"primary": "B", "static_required": False}) + "\n", encoding="utf-8")
        sel_sha = _sha256_path(sel_path)

        meta_models = ["A", "B", "C", "Hu"] if four_model_metadata else ["B", "C"]
        n_states = 20 if four_model_metadata else 10

        freeze_path = old_dir / "freeze.json"
        freeze_payload = {
            "version": 1,
            "primary": "B",
            "static_required": False,
            "models": meta_models,
            "seeds": list(intervene.DEFAULT_SEEDS),
            "refit": refit_entries,
        }
        freeze_path.write_text(json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8")
        freeze_sha = _sha256_path(freeze_path)

        meta_dir = old_dir / "metadata"
        meta_dir.mkdir(parents=True)
        audit_payload = {
            "schema_version": 1,
            "reviews": {
                "selection_passed": True,
                "final_passed": True,
                "scores_pass": True,
                "physics_pass": True,
            },
            "models": meta_models,
            "seeds": list(intervene.DEFAULT_SEEDS),
            "max_errors": {
                "replay_max_abs_err": 0.0,
                "godas_truth_max_abs_err": 0.0,
                "scores_nonfinite_error": False,
                "physics_nonfinite_error": False,
                "physical_max_base_error": 0.0,
            },
            "replay": {
                "model_seed_states_replayed": n_states,
                "refit_states_verified": n_states,
                "unique_windows": 429,
                "total_cells_verified": n_states * 34 * 12 * 22,
                "tolerance": 1e-4,
            },
            "checks_counts": {
                "scores_total": 100,
                "scores_passed": 100,
                "scores_failed": 0,
                "physics_total": 100,
                "physics_passed": 100,
                "physics_failed": 0,
            },
            "time_ranges": {
                "godas_eval_rows": [2, 36],
                "godas_eval_target_years": "1984-2017",
            },
            "artifact_digests": {
                "selection_sha256": sel_sha,
                "freeze_sha256": freeze_sha,
                "predictions_sha256": pred_sha,
            },
        }
        (meta_dir / "audit.json").write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")

        for model_name in ("B", "C"):
            pdir = old_dir / "physical" / model_name
            pdir.mkdir(parents=True)
            for s_idx, seed in enumerate(intervene.DEFAULT_SEEDS):
                base_clean = eval_preds[model_name][s_idx].copy()
                if model_name == "B" and s_idx == 2 and pred_bias_b2 != 0.0:
                    base_clean[0, 0, 0] = np.float32(base_clean[0, 0, 0] - pred_bias_b2)
                phys_arrays = {
                    "truth": truth,
                    "base": base_clean,
                    "S0": s0_cube,
                    "H": h_cube,
                    "heat_plus": base_clean + np.float32(0.05),
                    "heat_minus": base_clean - np.float32(0.05),
                    "tilt_plus": base_clean + np.float32(0.02),
                    "tilt_minus": base_clean - np.float32(0.02),
                    "indian": base_clean * np.float32(0.95),
                    "atlantic": base_clean * np.float32(0.97),
                }
                npz_path = pdir / f"{seed}.npz"
                np.savez(npz_path, **phys_arrays)
                if with_sidecars:
                    npz_sha = _sha256_path(npz_path)
                    sidecar = {
                        "model": model_name,
                        "seed": seed,
                        "epoch": 4,
                        "step": 72,
                        "sha256": npz_sha,
                        "digests": {
                            "physical_npz": npz_sha,
                            "freeze_json": freeze_sha,
                            "eval_predictions_npz": pred_sha,
                            "refit_model_pt": refit_entries[model_name][str(seed)]["model_sha256"],
                        },
                    }
                    (pdir / f"{seed}.json").write_text(
                        json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
                    )

        return old_dir, data_dir


class TestPathAndInputSafety(unittest.TestCase):
    def test_assert_no_paths_in_json_rejects_paths_and_extensions(self) -> None:
        intervene._assert_no_paths_in_json({"ok": True, "label": "B_nowrite and B_static", "x": 0.0})
        for bad in (
            {"a": "refit/B/42/model.pt"},
            {"a": "dir\\file"},
            {"a": "C:temp"},
            {"a": "audit.json"},
            {"a": "probes.npz"},
            {"a": "interventions.csv"},
            {"bad/key": 1},
            {"a": float("nan")},
            {"a": float("inf")},
        ):
            with self.assertRaises(ValueError):
                intervene._assert_no_paths_in_json(bad)

    def test_validate_dirs_refuses_existing_and_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prev = base / "old"
            data = base / "data"
            prev.mkdir()
            data.mkdir()

            existing = base / "existing_out"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                intervene._validate_dirs(prev, data, existing)

            for conflict in (prev, data, prev / "nested", data / "nested"):
                with self.assertRaises((ValueError, FileExistsError)):
                    intervene._validate_dirs(prev, data, conflict)

            # Output directory containing previous directory must also be rejected.
            with self.assertRaises((ValueError, FileExistsError)):
                intervene._validate_dirs(prev, data, base)


@unittest.skipIf(np is None, "numpy not installed")
class TestInputInterventions(unittest.TestCase):
    def setUp(self) -> None:
        self.lat, self.lon = _make_grid()
        self.wet = _make_wet()
        rng = np.random.default_rng(77)
        self.x = rng.normal(0.0, 1.2, size=(4, 3, 2, 24, 72)).astype(np.float32)
        self.wet_batch = np.repeat(self.wet, 4, axis=0)
        self.x = np.where(self.wet_batch[:, None, :, :, :], self.x, np.float32(0.0))

    def test_smooth_conservation_and_isolation(self) -> None:
        tracker = intervene.SmoothConservationTracker()
        out = intervene.smooth_t300_batch(
            self.x, self.wet_batch, self.lat, self.lon, tracker=tracker
        )
        summary = tracker.finalize()
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["ssta_max_abs_diff"], 0.0)
        self.assertEqual(summary["outside_h_max_abs_diff"], 0.0)
        self.assertEqual(summary["dry_t300_max_abs_diff"], 0.0)
        self.assertLessEqual(summary["west_mean_max_abs_err"], 1e-5)
        self.assertLessEqual(summary["east_mean_max_abs_err"], 1e-5)
        self.assertLessEqual(summary["h_mean_max_abs_err"], 1e-5)
        self.assertLessEqual(summary["ew_diff_max_abs_err"], 1e-5)
        self.assertLessEqual(summary["h_trend_max_abs_err"], 1e-5)
        self.assertLessEqual(summary["ew_trend_max_abs_err"], 1e-5)
        self.assertLessEqual(summary["west_within_std_max"], 1e-5)
        self.assertLessEqual(summary["east_within_std_max"], 1e-5)

        # Ensure channel-specific dry cell (5N, 150E: dry in T300a, wet in SSTa) stayed 0.
        self.assertTrue(np.all(out[:, :, 1, 12, 30] == 0.0))
        self.assertTrue(np.array_equal(out[:, :, 0], self.x[:, :, 0]))
        # Ensure fine structure was actually removed inside H wet cells.
        self.assertGreater(float(np.max(np.abs(out[:, :, 1, 10:13, 24:57] - self.x[:, :, 1, 10:13, 24:57]))), 0.1)

    def test_smooth_rejects_nan_and_empty_subbox(self) -> None:
        bad = self.x.copy()
        bad[0, 1, 1, 11, 35] = np.float32("nan")
        with self.assertRaises(ValueError):
            intervene.smooth_t300_batch(bad, self.wet_batch, self.lat, self.lon)

        wet_empty_west = self.wet_batch.copy()
        wet_empty_west[:, 1, 10:13, 24:40] = False  # lon 120..195 all dry
        with self.assertRaises(ValueError):
            intervene.smooth_t300_batch(self.x, wet_empty_west, self.lat, self.lon)

    def test_reverse_and_repeat(self) -> None:
        rev = intervene.reverse_first_two_frames(self.x)
        self.assertTrue(np.array_equal(rev[:, 0], self.x[:, 1]))
        self.assertTrue(np.array_equal(rev[:, 1], self.x[:, 0]))
        self.assertTrue(np.array_equal(rev[:, 2], self.x[:, 2]))

        rep = intervene.repeat_last_frame(self.x)
        self.assertTrue(np.array_equal(rep[:, 0], self.x[:, 2]))
        self.assertTrue(np.array_equal(rep[:, 1], self.x[:, 2]))
        self.assertTrue(np.array_equal(rep[:, 2], self.x[:, 2]))

        bad_inf = self.x.copy()
        bad_inf[1, 0, 0, 5, 5] = np.float32("inf")
        with self.assertRaises(ValueError):
            intervene.reverse_first_two_frames(bad_inf)
        with self.assertRaises(ValueError):
            intervene.repeat_last_frame(bad_inf)


@unittest.skipIf(np is None or torch is None or ocean_models is None, "numpy/torch not installed")
class TestModelBHooks(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.model = ocean_models.build("B", months=3)
        _sharpen_test_routing(self.model.branch2)
        self.model.eval()
        rng = np.random.default_rng(101)
        wet = _make_wet()
        self.wet_np = np.repeat(wet, 2, axis=0)
        x_np = rng.normal(0.0, 0.8, size=(2, 3, 2, 24, 72)).astype(np.float32)
        x_np = np.where(self.wet_np[:, None, :, :, :], x_np, np.float32(0.0))
        self.x = torch.from_numpy(x_np)
        self.month = torch.tensor([0, 7], dtype=torch.long)
        self.wet = torch.from_numpy(self.wet_np)
        with torch.no_grad():
            self.base_out = self.model(self.x, self.month, self.wet).clone()

    def test_flatwrite_preserves_area_mean_zeros_variance_and_keeps_proj_local(self) -> None:
        proj_local_orig: List[torch.Tensor] = []
        proj_local_hooked: List[torch.Tensor] = []
        proj_write_orig: List[torch.Tensor] = []
        proj_write_hooked: List[torch.Tensor] = []

        def _cap(store: List[torch.Tensor]) -> Any:
            def _fn(_m: Any, _i: Tuple[Any, ...], o: torch.Tensor) -> None:
                store.append(o.detach().clone())

            return _fn

        h1 = self.model.branch2.proj_local.register_forward_hook(_cap(proj_local_orig))
        h2 = self.model.branch2.proj_write.register_forward_hook(_cap(proj_write_orig))
        try:
            with torch.no_grad():
                _ = self.model(self.x, self.month, self.wet)
        finally:
            h1.remove()
            h2.remove()

        stats: Dict[str, float] = {}
        h3 = self.model.branch2.proj_local.register_forward_hook(_cap(proj_local_hooked))
        try:
            with intervene.hook_b_flatwrite(self.model, stats=stats):
                h4 = self.model.branch2.proj_write.register_forward_hook(_cap(proj_write_hooked))
                try:
                    with torch.no_grad():
                        flat_out = self.model(self.x, self.month, self.wet)
                finally:
                    h4.remove()
        finally:
            h3.remove()

        self.assertTrue(torch.equal(proj_local_orig[0], proj_local_hooked[0]))
        self.assertLessEqual(stats["max_area_mean_err"], 1e-6)
        self.assertLessEqual(stats["max_within_wet_std"], 1e-6)
        self.assertEqual(stats["max_dry_abs"], 0.0)
        self.assertGreater(float((flat_out - self.base_out).abs().max().item()), 1e-5)

        # Manual check of area-weighted mean on captured proj_write output
        wet_any = (self.wet[:, 0] | self.wet[:, 1])[:, None, :, :].expand(2, 3, 24, 72).reshape(6, 1, 24, 72)
        area = self.model.branch2.cos_lat.to(dtype=torch.float64) * wet_any.to(dtype=torch.float64)
        exp_mean = (proj_write_orig[0].to(dtype=torch.float64) * area).sum(dim=(-2, -1), keepdim=True) / area.sum(dim=(-2, -1), keepdim=True)
        got_wet_vals = proj_write_hooked[0].to(dtype=torch.float64)
        diff = ((got_wet_vals - exp_mean) * wet_any.to(dtype=torch.float64)).abs().max().item()
        self.assertLessEqual(float(diff), 1e-6)
        dry_max = got_wet_vals.masked_fill(wet_any.expand_as(got_wet_vals), 0.0).abs().max().item()
        self.assertEqual(float(dry_max), 0.0)

        # All-dry edge case must remain finite and zero.
        wet_zero = torch.zeros_like(self.wet)
        with intervene.hook_b_flatwrite(self.model):
            with torch.no_grad():
                dry_out = self.model(self.x, self.month, wet_zero)
        self.assertTrue(bool(torch.all(torch.isfinite(dry_out)).item()))

    def test_nowrite_zeros_proj_write_and_keeps_proj_local(self) -> None:
        local_before: List[torch.Tensor] = []
        local_after: List[torch.Tensor] = []
        write_after: List[torch.Tensor] = []

        h1 = self.model.branch2.proj_local.register_forward_hook(
            lambda _m, _i, o: local_before.append(o.detach().clone())
        )
        try:
            with torch.no_grad():
                _ = self.model(self.x, self.month, self.wet)
        finally:
            h1.remove()

        h2 = self.model.branch2.proj_local.register_forward_hook(
            lambda _m, _i, o: local_after.append(o.detach().clone())
        )
        try:
            with intervene.hook_b_nowrite(self.model):
                h3 = self.model.branch2.proj_write.register_forward_hook(
                    lambda _m, _i, o: write_after.append(o.detach().clone())
                )
                try:
                    with torch.no_grad():
                        nowrite_out = self.model(self.x, self.month, self.wet)
                finally:
                    h3.remove()
        finally:
            h2.remove()

        self.assertTrue(torch.equal(local_before[0], local_after[0]))
        self.assertEqual(float(write_after[0].abs().max().item()), 0.0)
        self.assertGreater(float((nowrite_out - self.base_out).abs().max().item()), 1e-5)

        # All-dry edge case must remain finite with zero proj_write output.
        wet_zero = torch.zeros_like(self.wet)
        dry_write: List[torch.Tensor] = []
        with intervene.hook_b_nowrite(self.model):
            h_dry = self.model.branch2.proj_write.register_forward_hook(
                lambda _m, _i, o: dry_write.append(o.detach().clone())
            )
            try:
                with torch.no_grad():
                    dry_out = self.model(self.x, self.month, wet_zero)
            finally:
                h_dry.remove()
        self.assertTrue(bool(torch.all(torch.isfinite(dry_out)).item()))
        self.assertEqual(float(dry_write[0].abs().max().item()), 0.0)

    def test_static_matches_manual_formula_and_is_routing_independent_of_anomaly(self) -> None:
        b2 = self.model.branch2
        b, t = self.x.shape[:2]
        wet_any = (self.wet[:, 0] | self.wet[:, 1])[:, None, :, :].expand(b, t, 24, 72).reshape(b * t, 1, 24, 72)
        wet_any_f = wet_any.to(dtype=torch.float32)
        x_masked = torch.where(self.wet[:, None, :, :, :], self.x, self.x.new_zeros(()))
        x_flat = x_masked.reshape(b * t, 2, 24, 72)

        with torch.no_grad():
            g_dyn, w_dyn = b2.compute_region_weights(x_flat, wet_any, wet_any_f)
            g_zero, w_zero = b2.compute_region_weights(torch.zeros_like(x_flat), wet_any, wet_any_f)
            # Confirm dynamic routing actually depends on anomaly values (differs from zero-anomaly).
            self.assertGreater(float((g_dyn - g_zero).abs().max().item()), 1e-6)
            self.assertGreater(float((w_dyn - w_zero).abs().max().item()), 1e-6)

            local_real = b2._encode_local(x_flat, wet_any_f)
            has_valid = wet_any.reshape(b * t, 1, 24 * 72).any(dim=-1, keepdim=True)
            tokens = torch.einsum("nghw,nchw->ngc", g_zero, local_real)
            tokens = b2.token_attn(tokens, has_valid.to(dtype=x_flat.dtype))
            written = torch.einsum("nghw,ngc->nchw", w_zero, tokens)
            expected_b2 = (b2.proj_local(local_real) + b2.proj_write(written)) * wet_any_f

            captured_b2: List[torch.Tensor] = []
            with intervene.hook_b_static(self.model):
                h_outer = b2.register_forward_hook(
                    lambda _m, _i, o: captured_b2.append(o.detach().clone())
                )
                try:
                    static_out = self.model(self.x, self.month, self.wet)
                finally:
                    h_outer.remove()

            # Confirm a different anomaly x2 uses the exact same zero-anomaly weights with real features.
            x2 = self.x * 2.5 - 0.3
            x2_flat = torch.where(self.wet[:, None, :, :, :], x2, x2.new_zeros(())).reshape(b * t, 2, 24, 72)
            local_real_2 = b2._encode_local(x2_flat, wet_any_f)
            tokens_2 = torch.einsum("nghw,nchw->ngc", g_zero, local_real_2)
            tokens_2 = b2.token_attn(tokens_2, has_valid.to(dtype=x2_flat.dtype))
            written_2 = torch.einsum("nghw,ngc->nchw", w_zero, tokens_2)
            expected_b2_x2 = (b2.proj_local(local_real_2) + b2.proj_write(written_2)) * wet_any_f
            captured_b2_x2: List[torch.Tensor] = []
            with intervene.hook_b_static(self.model):
                h_outer_2 = b2.register_forward_hook(
                    lambda _m, _i, o: captured_b2_x2.append(o.detach().clone())
                )
                try:
                    _ = self.model(x2, self.month, self.wet)
                finally:
                    h_outer_2.remove()

        self.assertTrue(torch.allclose(captured_b2[0], expected_b2, rtol=0.0, atol=1e-6))
        self.assertTrue(torch.allclose(captured_b2_x2[0], expected_b2_x2, rtol=0.0, atol=1e-6))
        self.assertGreater(float((static_out - self.base_out).abs().max().item()), 1e-5)

        # All-dry edge case must remain finite with strictly zero branch2 output.
        wet_zero = torch.zeros_like(self.wet)
        dry_b2: List[torch.Tensor] = []
        with intervene.hook_b_static(self.model):
            h_dry = b2.register_forward_hook(
                lambda _m, _i, o: dry_b2.append(o.detach().clone())
            )
            try:
                with torch.no_grad():
                    dry_out = self.model(self.x, self.month, wet_zero)
            finally:
                h_dry.remove()
        self.assertTrue(bool(torch.all(torch.isfinite(dry_out)).item()))
        self.assertEqual(float(dry_b2[0].abs().max().item()), 0.0)

    def test_hook_cleanup_normal_and_exception_paths(self) -> None:
        b2 = self.model.branch2
        pw = b2.proj_write
        snap_b2 = (list(b2._forward_pre_hooks.keys()), list(b2._forward_hooks.keys()))
        snap_pw = (list(pw._forward_pre_hooks.keys()), list(pw._forward_hooks.keys()))

        for factory in (
            lambda: intervene.hook_b_flatwrite(self.model),
            lambda: intervene.hook_b_nowrite(self.model),
            lambda: intervene.hook_b_static(self.model),
        ):
            with self.assertRaises(RuntimeError):
                with factory():
                    raise RuntimeError("boom")
            self.assertEqual((list(b2._forward_pre_hooks.keys()), list(b2._forward_hooks.keys())), snap_b2)
            self.assertEqual((list(pw._forward_pre_hooks.keys()), list(pw._forward_hooks.keys())), snap_pw)
            with torch.no_grad():
                recheck = self.model(self.x, self.month, self.wet)
            self.assertTrue(torch.equal(recheck, self.base_out))


@unittest.skipIf(np is None, "numpy not installed")
class TestScoringAndCausality(unittest.TestCase):
    def test_scoring_ensemble_first_equal_cell_all_8_bands(self) -> None:
        rng = np.random.default_rng(55)
        truth = rng.normal(0.0, 1.0, size=(34, 12, 22)).astype(np.float32)
        b_base = (truth[None] * 0.7 + rng.normal(0.0, 0.3, size=(5, 34, 12, 22))).astype(np.float32)
        c_base = (truth[None] * 0.6 + rng.normal(0.0, 0.35, size=(5, 34, 12, 22))).astype(np.float32)
        b_int = (b_base * 0.8 + 0.1).astype(np.float32)

        probes = {
            "B_base": b_base,
            "C_base": c_base,
            "B_flatwrite": b_int,
            "B_nowrite": b_int,
            "B_static": b_int,
            "B_smooth": b_int,
            "C_smooth": c_base,
            "B_reverse": b_int,
            "C_reverse": c_base,
            "B_repeat": b_int,
            "C_repeat": c_base,
        }
        phys_cubes = {
            m: {
                "base": b_base if m == "B" else c_base,
                "S0": np.broadcast_to(truth[:, :, :1], (5, 34, 12, 22)).copy(),
                "H": np.broadcast_to(truth[:, :, :1] * 0.5, (5, 34, 12, 22)).copy(),
                **{k: (b_base if m == "B" else c_base) for k in intervene.PHYSICAL_PROBE_KEYS},
            }
            for m in ("B", "C")
        }
        rows = intervene.compute_interventions_rows(probes, truth, phys_cubes)
        band_names = [b[0] for b in intervene.BANDS]
        self.assertEqual(
            band_names,
            ["2-6", "7-12", "8-12", "8-19", "13-18", "19-23", "13-23", "2-23"],
        )

        # Verify hand-computed ensemble-first metrics for B_flatwrite at band 8-19.
        b_ens = np.mean(b_base.astype(np.float64), axis=0)
        i_ens = np.mean(b_int.astype(np.float64), axis=0)
        t64 = truth.astype(np.float64)
        sl = slice(8 - 2, 19 - 2 + 1)

        def _manual_band(arr: np.ndarray) -> Tuple[float, float, float]:
            rs, rmses, sds = [], [], []
            for s in range(12):
                for l_idx in range(sl.start, sl.stop):
                    p = arr[:, s, l_idx]
                    o = t64[:, s, l_idx]
                    pc = p - p.mean()
                    oc = o - o.mean()
                    rs.append(float(np.mean(pc * oc) / (np.std(p, ddof=0) * np.std(o, ddof=0))))
                    rmses.append(float(np.sqrt(np.mean((p - o) ** 2))))
                    sds.append(float(np.std(p, ddof=0) / np.std(o, ddof=0)))
            return float(np.mean(rs)), float(np.mean(rmses)), float(np.mean(sds))

        r_b, rmse_b, sd_b = _manual_band(b_ens)
        r_i, rmse_i, sd_i = _manual_band(i_ens)
        exp_diff_rms = float(np.sqrt(np.mean((i_ens[:, :, sl] - b_ens[:, :, sl]) ** 2)))

        match = [r for r in rows if r["name"] == "B_flatwrite" and r["band"] == "8-19"]
        self.assertEqual(len(match), 1)
        row = match[0]
        self.assertEqual(row["n_cells"], 12 * 12)
        self.assertAlmostEqual(row["r"], r_i, places=12)
        self.assertAlmostEqual(row["delta_r"], r_i - r_b, places=12)
        self.assertAlmostEqual(row["rmse"], rmse_i, places=12)
        self.assertAlmostEqual(row["delta_rmse"], rmse_i - rmse_b, places=12)
        self.assertAlmostEqual(row["sd_ratio"], sd_i, places=12)
        self.assertAlmostEqual(row["delta_sd_ratio"], sd_i - sd_b, places=12)
        self.assertAlmostEqual(row["pred_diff_rms"], exp_diff_rms, places=12)

        # Confirm ensemble-first differs from score-first on RMSE.
        score_first_rmse = float(
            np.mean([np.sqrt(np.mean((b_base[k].astype(np.float64) - t64) ** 2, axis=0))[:, sl] for k in range(5)])
        )
        self.assertNotAlmostEqual(rmse_b, score_first_rmse, places=4)


@unittest.skipIf(
    np is None or torch is None or netcdf_file is None or ocean_models is None,
    "numpy/torch/scipy not installed",
)
class TestEndToEndAndIntegrity(unittest.TestCase):
    def test_end_to_end_smoke_outputs_and_no_future_leakage(self) -> None:
        import ocean.data as ocean_data

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old_dir, data_dir = _make_synthetic_run_fixture(base, with_sidecars=True)
            out_dir = base / "out_intervene"

            with mock.patch("ocean.models.build", side_effect=_build_fast_model):
                rc = intervene.main(
                    [
                        "--previous",
                        str(old_dir),
                        "--data",
                        str(data_dir),
                        "--out",
                        str(out_dir),
                        "--threads",
                        "1",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(
                sorted(p.name for p in out_dir.iterdir()),
                ["consistency.json", "interventions.csv", "probes.npz"],
            )

            with np.load(out_dir / "probes.npz", allow_pickle=False) as npz:
                self.assertEqual(set(npz.files), set(intervene.PROBES_KEYS))
                self.assertEqual(len(npz.files), 11)
                loaded_probes: Dict[str, np.ndarray] = {}
                for key in intervene.PROBES_KEYS:
                    arr = npz[key]
                    self.assertEqual(arr.shape, (5, 34, 12, 22))
                    self.assertEqual(arr.dtype, np.float32)
                    self.assertTrue(bool(np.all(np.isfinite(arr))))
                    loaded_probes[key] = arr

            for key in ("B_flatwrite", "B_nowrite", "B_static", "B_smooth", "B_reverse", "B_repeat"):
                self.assertGreater(float(np.max(np.abs(loaded_probes[key] - loaded_probes["B_base"]))), 1e-5)
            for key in ("C_smooth", "C_reverse", "C_repeat"):
                self.assertGreater(float(np.max(np.abs(loaded_probes[key] - loaded_probes["C_base"]))), 1e-5)

            with (out_dir / "interventions.csv").open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(tuple(reader.fieldnames or ()), intervene.CSV_COLUMNS)
                csv_rows = list(reader)
            # 11 intervene + 2 phys_base + 4 phys_proxy + 12 phys_probe = 29 entries * 8 bands
            self.assertEqual(len(csv_rows), 29 * 8)

            consistency = json.loads((out_dir / "consistency.json").read_text(encoding="utf-8"))
            self.assertEqual(consistency["status"], "ok")
            intervene._assert_no_paths_in_json(consistency)
            self.assertTrue(consistency["baseline_check"]["passed"])
            self.assertLessEqual(consistency["baseline_check"]["max_abs_err_overall"], 1e-4)
            self.assertTrue(consistency["hook_checks"]["passed"])
            self.assertIn("b_nowrite_and_b_static", consistency["scientific_disclaimers"])
            self.assertIn("ood_input_interventions", consistency["scientific_disclaimers"])

            # Re-running onto the same --out must fail without overwriting.
            with mock.patch("ocean.models.build", side_effect=_build_fast_model):
                rc_dup = intervene.main(
                    ["--previous", str(old_dir), "--data", str(data_dir), "--out", str(out_dir)]
                )
            self.assertEqual(rc_dup, 1)

            # No-future-lookup check: mutate frames strictly after origin o and future labels.
            archive = ocean_data.load_archive(data_dir, "GODAS")
            issues = ocean_data.make_issues(archive, 2, 36, months=3)
            target_idx = 50
            origin_t = int(issues.origin[target_idx])
            fields_mut = archive.fields.copy()
            fields_mut[:, origin_t + 1 :, :, :, :] = np.float32(9.9)
            labels_mut = archive.labels.copy()
            labels_mut[:, :, :] = np.float32(-7.7)
            arch_mut = ocean_data.Archive(
                name=archive.name,
                fields=fields_mut,
                labels=labels_mut,
                wet=archive.wet,
                lat=archive.lat,
                lon=archive.lon,
            )
            x1, m1, w1, _y1, _v1 = ocean_data.batch(archive, issues, np.array([target_idx]))
            x2, m2, w2, _y2, _v2 = ocean_data.batch(arch_mut, issues, np.array([target_idx]))
            self.assertTrue(np.array_equal(x1, x2))
            self.assertTrue(np.array_equal(m1, m2))
            self.assertTrue(np.array_equal(w1, w2))
            s1 = intervene.smooth_t300_batch(x1, w1, archive.lat, archive.lon)
            s2 = intervene.smooth_t300_batch(x2, w2, arch_mut.lat, arch_mut.lon)
            self.assertTrue(np.array_equal(s1, s2))
            self.assertTrue(
                np.array_equal(intervene.reverse_first_two_frames(x1), intervene.reverse_first_two_frames(x2))
            )
            self.assertTrue(
                np.array_equal(intervene.repeat_last_frame(x1), intervene.repeat_last_frame(x2))
            )

    def test_audit_freeze_and_baseline_tolerance_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old_dir, data_dir = _make_synthetic_run_fixture(base, with_sidecars=True)

            # 1. Tamper audit.json review flag and replay_max_abs_err -> must fail.
            audit_p = old_dir / "metadata" / "audit.json"
            orig_audit = audit_p.read_text(encoding="utf-8")
            bad_audit = json.loads(orig_audit)
            bad_audit["reviews"]["final_passed"] = False
            audit_p.write_text(json.dumps(bad_audit), encoding="utf-8")
            with self.assertRaises(ValueError):
                intervene.verify_audit_json(old_dir)
            bad_audit = json.loads(orig_audit)
            bad_audit["max_errors"]["replay_max_abs_err"] = 2e-4
            audit_p.write_text(json.dumps(bad_audit), encoding="utf-8")
            with self.assertRaises(ValueError):
                intervene.verify_audit_json(old_dir)
            audit_p.write_text(orig_audit, encoding="utf-8")

            # 2. Tamper model weight byte and done.json -> freeze SHA-256 check must fail.
            w_path = old_dir / "refit" / "B" / "43" / "model.pt"
            orig_bytes = w_path.read_bytes()
            w_path.write_bytes(orig_bytes + b"x")
            with self.assertRaises(ValueError):
                intervene.verify_freeze_weights(old_dir)
            w_path.write_bytes(orig_bytes)

            d_path = old_dir / "refit" / "C" / "44" / "done.json"
            orig_done = d_path.read_text(encoding="utf-8")
            d_path.write_text(orig_done + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                intervene.verify_freeze_weights(old_dir)
            d_path.write_text(orig_done, encoding="utf-8")

            # 3. Baseline error > 1e-4 must fail cleanly.
            bad_root = base / "bad_base"
            bad_root.mkdir()
            old_bad, data_bad = _make_synthetic_run_fixture(
                bad_root, with_sidecars=False, pred_bias_b2=2e-4
            )
            with mock.patch("ocean.models.build", side_effect=_build_fast_model):
                with self.assertRaises(ValueError):
                    intervene.run_intervene(old_bad, data_bad, bad_root / "out")

            # 4. Tampered physical/*.npz (both sidecar SHA mismatch and numerical mismatch) must fail.
            phys_npz = old_dir / "physical" / "B" / "42.npz"
            phys_js = old_dir / "physical" / "B" / "42.json"
            orig_phys_bytes = phys_npz.read_bytes()
            orig_phys_js = phys_js.read_text(encoding="utf-8")
            with np.load(phys_npz, allow_pickle=False) as npz:
                tampered = {k: npz[k].copy() for k in npz.files}
            tampered["base"][0, 0, 0] = np.float32(tampered["base"][0, 0, 0] + 2e-4)
            np.savez(phys_npz, **tampered)
            with mock.patch("ocean.models.build", side_effect=_build_fast_model):
                with self.assertRaises(ValueError):
                    intervene.run_intervene(old_dir, data_dir, base / "out_phys_sha_bad")
            new_sha = _sha256_path(phys_npz)
            sc = json.loads(orig_phys_js)
            sc["sha256"] = new_sha
            sc["digests"]["physical_npz"] = new_sha
            phys_js.write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")
            with mock.patch("ocean.models.build", side_effect=_build_fast_model):
                with self.assertRaises(ValueError):
                    intervene.run_intervene(old_dir, data_dir, base / "out_phys_val_bad")
            phys_npz.write_bytes(orig_phys_bytes)
            phys_js.write_text(orig_phys_js, encoding="utf-8")

    def test_four_model_audit_no_seeds_key_and_without_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old_dir, data_dir = _make_synthetic_run_fixture(
                base,
                with_sidecars=False,
                include_seeds_key=False,
                four_model_metadata=True,
            )
            out_dir = base / "nested" / "out_real_schema"
            with mock.patch("ocean.models.build", side_effect=_build_fast_model):
                report = intervene.run_intervene(old_dir, data_dir, out_dir, threads=1)
            intervene._assert_no_paths_in_json(report)
            self.assertTrue(report["audit_check"]["passed"])
            self.assertEqual(report["audit_check"]["model_seed_states_replayed"], 20)
            self.assertEqual(report["physical_reference_check"]["artifacts_checked"], 10)
            self.assertEqual(report["physical_reference_check"]["sidecars_checked"], 0)
            self.assertTrue(report["input_intervention_checks"]["verified_on_single_pass"])
            self.assertTrue(report["finiteness_check"]["passed"])
            self.assertTrue(report["finiteness_check"]["probes_and_physical_all_finite"])
            self.assertEqual(report["finiteness_check"]["csv_nonfinite_row_count"], 0)

    def test_constant_forecast_reports_csv_nonfinite_consistently(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old_dir, data_dir = _make_synthetic_run_fixture(
                base,
                with_sidecars=True,
                constant_model_c=True,
            )
            out_dir = base / "out_const_c"
            with mock.patch("ocean.models.build", side_effect=_build_fast_model_constant_c):
                report = intervene.run_intervene(old_dir, data_dir, out_dir, threads=1)
            intervene._assert_no_paths_in_json(report)
            fc = report["finiteness_check"]
            self.assertTrue(fc["probes_and_physical_all_finite"])
            self.assertTrue(fc["probes_all_finite"])
            self.assertTrue(fc["physical_all_finite"])
            self.assertFalse(fc["csv_all_finite"])
            self.assertFalse(fc["passed"])
            self.assertGreater(fc["csv_nonfinite_row_count"], 0)
            self.assertTrue((out_dir / "probes.npz").is_file())


if __name__ == "__main__":
    unittest.main()
