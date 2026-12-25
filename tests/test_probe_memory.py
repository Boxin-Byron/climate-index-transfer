"""Unit tests for scripts.probe_memory using pure synthetic inputs (CPU only)."""

import csv
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Dict, Tuple
import unittest
from unittest import mock

for _pkg in ("numpy", "scipy", "torch"):
    try:
        _spec = importlib.util.find_spec(_pkg)
    except ModuleNotFoundError as _exc:
        if _exc.name != _pkg:
            raise
        _spec = None
    if _spec is None:
        raise unittest.SkipTest(f"Optional dependency {_pkg!r} is not installed")

import numpy as np  # noqa: E402
from scipy.io import netcdf_file  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.factorial import SeasonalForecaster, count_parameters  # noqa: E402
from scripts import horizon_data, probe_memory as pm, train_grid  # noqa: E402

LAT = np.arange(-55, 61, 5, dtype=np.float32)
LON = np.arange(0, 360, 5, dtype=np.float32)
INPUT_LEV = np.arange(1, 37, dtype=np.int32)
LABEL_LEV = np.arange(1, 13, dtype=np.int32)
FAKE_CODE_SHA: Dict[str, str] = {
    "factorial.py": "a" * 64,
    "train_djf.py": "b" * 64,
    "train_grid.py": "c" * 64,
    "climate_indices.py": "d" * 64,
}


def _windowize(monthly: np.ndarray, n_rows: int) -> Tuple[np.ndarray, np.ndarray]:
    sst = np.stack([monthly[12 * r : 12 * r + 36, 0] for r in range(n_rows)], axis=0).astype(np.float32)
    t300 = np.stack([monthly[12 * r : 12 * r + 36, 1] for r in range(n_rows)], axis=0).astype(np.float32)
    return sst, t300


def _write_input_nc(path: Path, sst: np.ndarray, t300: np.ndarray) -> None:
    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("lev", len(INPUT_LEV))
        ds.createDimension("lat", len(LAT))
        ds.createDimension("lon", len(LON))
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = INPUT_LEV
        v_lat = ds.createVariable("lat", "f", ("lat",))
        v_lat[:] = LAT
        v_lon = ds.createVariable("lon", "f", ("lon",))
        v_lon[:] = LON
        del v_lev, v_lat, v_lon
        for idx, (name, arr) in enumerate((("sst", sst), ("t300", t300))):
            dims = []
            for d_i, sz in enumerate(arr.shape):
                dname = f"c{idx}_d{d_i}"
                ds.createDimension(dname, sz)
                dims.append(dname)
            var = ds.createVariable(name, "f", tuple(dims))
            var[:] = arr
            del var


def _write_label_nc(path: Path, labels: np.ndarray) -> None:
    arr = np.asarray(labels, dtype=np.float32)[:, :, None, None]
    with netcdf_file(str(path), "w") as ds:
        ds.createDimension("lev", len(LABEL_LEV))
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = LABEL_LEV
        del v_lev
        dims = []
        for d_i, sz in enumerate(arr.shape):
            dname = f"p_d{d_i}"
            ds.createDimension(dname, sz)
            dims.append(dname)
        var = ds.createVariable("pr", "f", tuple(dims))
        var[:] = arr
        del var


def _build_synthetic_netcdf(data_dir: Path, seed: int = 123) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: Dict[str, np.ndarray] = {}
    for source, n_rows in (("SODA", 100), ("GODAS", 36)):
        lay = train_grid.SOURCES[source]
        n_months = 12 * n_rows + 24
        t_idx = np.arange(n_months, dtype=np.float32)
        base = rng.normal(0.0, 0.3, size=(n_months, 2, 24, 72)).astype(np.float32)
        # Ensure non-zero wet ocean cells everywhere in months 0..11 and smooth temporal variance
        base[:, 0] += (0.6 * np.sin(2.0 * math.pi * t_idx / 41.0))[:, None, None] + 0.15
        base[:, 1] += (0.5 * np.cos(2.0 * math.pi * t_idx / 37.0))[:, None, None] - 0.10
        sst_w, t300_w = _windowize(base, n_rows)
        labels = rng.normal(0.0, 1.0, size=(n_rows, 12)).astype(np.float32)
        _write_input_nc(data_dir / lay["input"], sst_w, t300_w)
        _write_label_nc(data_dir / lay["label"], labels)
        out[f"{source}_monthly"] = base
        out[f"{source}_sst_w"] = sst_w
        out[f"{source}_t300_w"] = t300_w
        out[f"{source}_labels"] = labels
    return out


def _make_run_json(lead: int, month: int, seed: int, code_sha: Dict[str, str] = FAKE_CODE_SHA) -> Dict[str, object]:
    spec = train_grid.window_spec(lead, month)
    return {
        "schema_version": "grid_v1",
        "status": "completed",
        "smoke": False,
        "synthetic": False,
        "error": None,
        "spatial": "fno",
        "temporal": "transformer",
        "months": 3,
        "lead": lead,
        "month": month,
        "seed": seed,
        "task_id": train_grid.encode_task(lead, month, seed),
        "input_slice": list(spec["input_slice"]),
        "target_months": spec["target_months"],
        "label_kind": "3mv",
        "cross_year": False,
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "n_eval": 34,
        "pre_epochs": 24,
        "ft_epochs": 10,
        "parameters": 75155,
        "weights_saved_before_eval": True,
        "weights": {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"},
        "code_sha256": dict(code_sha),
    }


def _write_predictions_csv(
    path: Path, truth: np.ndarray, pre: np.ndarray, post: np.ndarray, scratch: np.ndarray
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(pm.PRED_HEADER)
        for yr, t, p1, p2, sc in zip(pm.GODAS_YEARS, truth, pre, post, scratch):
            w.writerow([yr, repr(float(t)), repr(float(p1)), repr(float(p2)), repr(float(sc))])


class TestRidgeProbe(unittest.TestCase):
    def test_exact_closed_form_and_multi_target(self) -> None:
        rng = np.random.default_rng(7)
        x_tr = rng.normal(2.0, 3.0, size=(60, 5))
        x_te = rng.normal(-1.0, 2.5, size=(12, 5))
        y_tr = np.column_stack((
            1.5 + 0.8 * x_tr[:, 0] - 0.4 * x_tr[:, 2] + rng.normal(0.0, 0.2, size=60),
            -0.7 + 0.5 * x_tr[:, 1] + 0.9 * x_tr[:, 4] + rng.normal(0.0, 0.2, size=60),
        ))
        pred_2d = pm.fit_predict_ridge(x_tr, y_tr, x_te, alpha=0.1)
        self.assertEqual(pred_2d.shape, (12, 2))

        # Independent reference column by column
        mu = x_tr.mean(axis=0)
        sd = x_tr.std(axis=0, ddof=0)
        z_tr, z_te = (x_tr - mu) / sd, (x_te - mu) / sd
        gram = (z_tr.T @ z_tr) / 60.0 + 0.1 * np.eye(5)
        for col in range(2):
            b0 = y_tr[:, col].mean()
            w_ref = np.linalg.solve(gram, (z_tr.T @ (y_tr[:, col] - b0)) / 60.0)
            ref = b0 + z_te @ w_ref
            np.testing.assert_allclose(pred_2d[:, col], ref, atol=1e-13, rtol=1e-13)
            pred_1d = pm.fit_predict_ridge(x_tr, y_tr[:, col], x_te, alpha=0.1)
            np.testing.assert_allclose(pred_1d, ref, atol=1e-13, rtol=1e-13)

    def test_no_test_leakage_in_standardization(self) -> None:
        rng = np.random.default_rng(11)
        x_tr = rng.normal(0.0, 1.0, size=(50, 4))
        y_tr = 2.0 * x_tr[:, 0] - x_tr[:, 1] + 0.3
        x_te_single = rng.normal(0.0, 1.0, size=(1, 4))
        x_te_with_outlier = np.vstack((x_te_single, np.full((5, 4), 1e7)))
        p1 = pm.fit_predict_ridge(x_tr, y_tr, x_te_single)
        p2 = pm.fit_predict_ridge(x_tr, y_tr, x_te_with_outlier)
        np.testing.assert_allclose(p1[0], p2[0], atol=1e-14, rtol=1e-14)

    def test_constant_training_columns_zeroed_without_divzero(self) -> None:
        rng = np.random.default_rng(19)
        active_tr = rng.normal(0.0, 1.0, size=(40, 2))
        active_te = rng.normal(0.0, 1.0, size=(8, 2))
        y_tr = 3.0 + 1.2 * active_tr[:, 0] - 0.7 * active_tr[:, 1]
        const_tr = np.column_stack((np.full(40, 5.0), np.full(40, -2.0) + 1e-14 * rng.normal(size=40)))
        const_te = np.full((8, 2), 1e9)  # huge test values must be ignored since train col is constant

        pred_active = pm.fit_predict_ridge(active_tr, y_tr, active_te, alpha=0.1)
        pred_full = pm.fit_predict_ridge(
            np.hstack((active_tr, const_tr)), y_tr, np.hstack((active_te, const_te)), alpha=0.1
        )
        np.testing.assert_allclose(pred_full, pred_active, atol=1e-12, rtol=1e-12)

        # All-constant training features -> returns mean(y_train)
        pred_all_const = pm.fit_predict_ridge(const_tr, y_tr, const_te, alpha=0.1)
        np.testing.assert_allclose(pred_all_const, np.full(8, y_tr.mean()), atol=1e-13)

    def test_rejects_nonfinite_and_bad_args(self) -> None:
        x_tr = np.arange(20, dtype=np.float64).reshape(10, 2)
        y_tr = np.arange(10, dtype=np.float64)
        x_te = np.ones((2, 2), dtype=np.float64)
        for bad in (np.nan, np.inf, -np.inf):
            x_bad = x_tr.copy()
            x_bad[0, 0] = bad
            with self.assertRaises(ValueError):
                pm.fit_predict_ridge(x_bad, y_tr, x_te)
            y_bad = y_tr.copy()
            y_bad[0] = bad
            with self.assertRaises(ValueError):
                pm.fit_predict_ridge(x_tr, y_bad, x_te)
            xt_bad = x_te.copy()
            xt_bad[0, 0] = bad
            with self.assertRaises(ValueError):
                pm.fit_predict_ridge(x_tr, y_tr, xt_bad)
        with self.assertRaises(ValueError):
            pm.fit_predict_ridge(x_tr, y_tr, x_te, alpha=0.0)
        with self.assertRaises(ValueError):
            pm.fit_predict_ridge(x_tr, y_tr, x_te, alpha=True)
        with self.assertRaises(ValueError):
            pm.fit_predict_ridge(x_tr, np.empty((10, 0), dtype=np.float64), x_te)


class TestDataAlignmentAndReplay(unittest.TestCase):
    def test_synthetic_netcdf_alignment_all_264_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            raw = _build_synthetic_netcdf(data_dir, seed=21)
            soda_f, soda_l, soda_s = horizon_data.load_source(data_dir, "SODA")
            godas_f, godas_l, godas_s = horizon_data.load_source(data_dir, "GODAS")
            self.assertEqual(soda_f.shape, (1, 1224, 2, 24, 72))
            self.assertEqual(soda_l.shape, (1, 100, 12))
            self.assertEqual(soda_s.shape, (1, 1224, 10))
            self.assertEqual(godas_f.shape, (1, 456, 2, 24, 72))
            self.assertEqual(godas_l.shape, (1, 36, 12))
            self.assertEqual(godas_s.shape, (1, 456, 10))

            soda_idx = horizon_data.issue_index(1, 100, 0, 100)
            godas_idx = horizon_data.issue_index(1, 36, 2, 36)
            for lead in pm.LEADS:
                for month in pm.MONTHS:
                    k = month - 1
                    s0, s1 = train_grid.window_spec(lead, month)["input_slice"]
                    xs, ys, r4s = pm.cell_dataset(soda_f, soda_l, soda_s, soda_idx, 0, 100, lead, month)
                    xg, yg, r4g = pm.cell_dataset(godas_f, godas_l, godas_s, godas_idx, 2, 36, lead, month)
                    self.assertEqual(xs.shape, (100, 3, 2, 24, 72))
                    self.assertTrue(xs.flags["C_CONTIGUOUS"] and xs.dtype == np.float32)
                    self.assertEqual(xg.shape, (34, 3, 2, 24, 72))
                    self.assertTrue(xg.flags["C_CONTIGUOUS"] and xg.dtype == np.float32)
                    # Verify exact frame alignment against windowized raw SST and T300
                    np.testing.assert_array_equal(xs[:, :, 0], raw["SODA_sst_w"][:, s0:s1])
                    np.testing.assert_array_equal(xs[:, :, 1], raw["SODA_t300_w"][:, s0:s1])
                    np.testing.assert_array_equal(xg[:, :, 0], raw["GODAS_sst_w"][2:36, s0:s1])
                    np.testing.assert_array_equal(xg[:, :, 1], raw["GODAS_t300_w"][2:36, s0:s1])
                    np.testing.assert_allclose(ys, raw["SODA_labels"][:, k].astype(np.float64), atol=0.0)
                    np.testing.assert_allclose(yg, raw["GODAS_labels"][2:36, k].astype(np.float64), atol=0.0)
                    # Verify raw4 = [T, H, dT, dH]
                    orig_g = 12 * np.arange(2, 36, dtype=np.int64) + (s1 - 1)
                    exp_r4g = np.column_stack((
                        godas_s[0, orig_g, 0].astype(np.float64),
                        godas_s[0, orig_g, 1].astype(np.float64),
                        godas_s[0, orig_g, 0].astype(np.float64) - godas_s[0, orig_g - 2, 0].astype(np.float64),
                        godas_s[0, orig_g, 1].astype(np.float64) - godas_s[0, orig_g - 2, 1].astype(np.float64),
                    ))
                    np.testing.assert_array_equal(r4g, exp_r4g)
                    self.assertEqual(r4s.shape, (100, 4))

    def test_real_fno_transformer_feature_extraction_and_replay_check(self) -> None:
        pm.configure_cpu_runtime()
        torch.manual_seed(42)
        model = SeasonalForecaster("fno", "transformer", months=3)
        self.assertEqual(count_parameters(model, real_equivalent=True), 75155)
        model.eval()

        rng = np.random.default_rng(31)
        x_soda = rng.normal(0.0, 0.5, size=(100, 3, 2, 24, 72)).astype(np.float32)
        x_godas = rng.normal(0.0, 0.5, size=(34, 3, 2, 24, 72)).astype(np.float32)
        with torch.inference_mode():
            xg_t = torch.from_numpy(x_godas)
            sp_ref = model.encoder(xg_t.reshape(34 * 3, 2, 24, 72)).reshape(34, 3, 32)
            t32_ref = model.temporal_module(sp_ref)
            pred_ref = model(xg_t).numpy().astype(np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            pt_path = Path(tmp) / "pre.pt"
            torch.save(model.state_dict(), str(pt_path))
            sf, gf, err = pm.extract_stage_features(pt_path, x_soda, x_godas, pred_ref)
            self.assertLessEqual(err, 1e-5)
            self.assertEqual(sf["spatial32"].shape, (100, 32))
            self.assertEqual(sf["spatial96_ref"].shape, (100, 96))
            self.assertEqual(sf["temporal32"].shape, (100, 32))
            np.testing.assert_allclose(gf["spatial32"], sp_ref[:, -1, :].numpy().astype(np.float64), atol=1e-5)
            np.testing.assert_allclose(gf["spatial96_ref"], sp_ref.reshape(34, 96).numpy().astype(np.float64), atol=1e-5)
            np.testing.assert_allclose(gf["temporal32"], t32_ref.numpy().astype(np.float64), atol=1e-5)

            # Perturbed CSV prediction beyond 1e-5 must fail replay check
            with self.assertRaises(ValueError):
                pm.extract_stage_features(pt_path, x_soda, x_godas, pred_ref + 2e-5)


class TestVerificationAndProbes(unittest.TestCase):
    def test_verify_run_dir_strict_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "L07-M12-S42"
            rd.mkdir()
            y_g = np.linspace(-1.0, 1.0, 34, dtype=np.float64)
            run_obj = _make_run_json(7, 12, 42)
            (rd / "run.json").write_text(json.dumps(run_obj), encoding="utf-8")
            _write_predictions_csv(rd / "predictions.csv", y_g, y_g * 0.5, y_g * 0.6, y_g * 0.4)
            (rd / "pre.pt").write_bytes(b"weights_pre")
            (rd / "post.pt").write_bytes(b"weights_post")

            csha, preds, terr = pm.verify_run_dir(rd, 7, 12, 42, y_g)
            self.assertEqual(csha, FAKE_CODE_SHA)
            self.assertLessEqual(terr, 1e-12)
            self.assertEqual(preds["pre"].shape, (34,))

            # Inconsistent code_sha256 across runs
            with self.assertRaises(ValueError):
                pm.verify_run_dir(rd, 7, 12, 42, y_g, expected_code_sha=dict(FAKE_CODE_SHA, **{"factorial.py": "0" * 64}))

            # failed.json present
            (rd / "failed.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                pm.verify_run_dir(rd, 7, 12, 42, y_g)
            (rd / "failed.json").unlink()

            # NaN in run.json
            (rd / "run.json").write_text('{"schema_version": "grid_v1", "lead": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                pm.verify_run_dir(rd, 7, 12, 42, y_g)

            # Mutated fields in run.json
            for bad_patch in (
                {"smoke": True}, {"synthetic": True}, {"error": "err"}, {"lead": 8},
                {"parameters": 75154}, {"weights_saved_before_eval": False},
                {"n_train": {"CMIP5": 2960, "SODA": 100}}, {"weights": {"pre": "x.pt", "post": "post.pt"}},
                {"code_sha256": {"factorial.py": "z" * 64}},
            ):
                bad = dict(run_obj, **bad_patch)
                (rd / "run.json").write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    pm.verify_run_dir(rd, 7, 12, 42, y_g)
            (rd / "run.json").write_text(json.dumps(run_obj), encoding="utf-8")

            # Truth mismatch > 1e-6
            with self.assertRaises(ValueError):
                pm.verify_run_dir(rd, 7, 12, 42, y_g + 2e-6)

            # Empty post.pt
            (rd / "post.pt").write_bytes(b"")
            with self.assertRaises(ValueError):
                pm.verify_run_dir(rd, 7, 12, 42, y_g)

    def test_roll1_negative_control_shifts_only_train_raw4(self) -> None:
        rng = np.random.default_rng(55)
        n_tr, n_ev = 74, 23
        f_tr = {
            "spatial32": rng.normal(size=(n_tr, 32)),
            "spatial96_ref": rng.normal(size=(n_tr, 96)),
            "temporal32": rng.normal(size=(n_tr, 32)),
        }
        f_ev = {
            "spatial32": rng.normal(size=(n_ev, 32)),
            "spatial96_ref": rng.normal(size=(n_ev, 96)),
            "temporal32": rng.normal(size=(n_ev, 32)),
        }
        r4_tr = rng.normal(size=(n_tr, 4))
        r4_ev = rng.normal(size=(n_ev, 4))
        # Target is cleanly driven by raw4[:, 0] (T), uncorrelated with temporal32
        y_tr = 2.5 * r4_tr[:, 0] - 1.0 * r4_tr[:, 1]
        y_ev = 2.5 * r4_ev[:, 0] - 1.0 * r4_ev[:, 1]

        dec, fc = pm._fit_regime_probes(f_tr, f_ev, r4_tr, r4_ev, y_tr)
        self.assertEqual(dec.shape, (3, 4, n_ev))
        self.assertEqual(fc.shape, (4, n_ev))

        # Exact match for temporal32_raw4_roll1 against manual shift on train raw4 only
        x_tr_ctrl = np.concatenate((f_tr["temporal32"], np.roll(r4_tr, shift=1, axis=0)), axis=1)
        x_ev_ctrl = np.concatenate((f_ev["temporal32"], r4_ev), axis=1)
        expected_ctrl = pm.fit_predict_ridge(x_tr_ctrl, y_tr, x_ev_ctrl)
        np.testing.assert_allclose(fc[3], expected_ctrl, atol=1e-13)

        # Aligned temporal32_raw4 recovers y_ev strongly; roll1 destroys raw4 skill
        r_aligned, _ = pm.score_cell(fc[2], y_ev)
        r_ctrl, _ = pm.score_cell(fc[3], y_ev)
        self.assertGreater(r_aligned, 0.95)
        self.assertGreater(r_aligned - r_ctrl, 0.35)

    def test_score_cell_edge_cases(self) -> None:
        t = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        r_const, rmse_const = pm.score_cell(np.full(4, 2.5), t)
        self.assertTrue(math.isnan(r_const))
        self.assertAlmostEqual(rmse_const, math.sqrt(1.25), places=12)
        with self.assertRaises(ValueError):
            pm.score_cell(t, np.full(4, 1.0))  # zero-variance truth must raise


class TestEndToEndShardingAndSummarize(unittest.TestCase):
    def _build_full_synthetic_workspace(self, base: Path) -> Tuple[Path, Path]:
        data_dir, runs_root = base / "data", base / "runs"
        data_dir.mkdir()
        runs_root.mkdir()
        raw = _build_synthetic_netcdf(data_dir, seed=99)
        godas_labels = raw["GODAS_labels"]
        for lead in pm.LEADS:
            for month in pm.MONTHS:
                y_g = godas_labels[2:36, month - 1].astype(np.float64)
                for seed in pm.SEEDS:
                    rd = runs_root / f"L{lead:02d}-M{month:02d}-S{seed}"
                    rd.mkdir()
                    (rd / "run.json").write_text(json.dumps(_make_run_json(lead, month, seed)), encoding="utf-8")
                    # Deterministic replay targets stored in predictions.csv
                    scale_pre = 0.01 * (lead + month + seed)
                    scale_post = 0.02 * (lead + month + seed)
                    _write_predictions_csv(
                        rd / "predictions.csv", y_g,
                        np.full(34, scale_pre), np.full(34, scale_post), np.zeros(34),
                    )
                    (rd / "pre.pt").write_bytes(b"stub_pre")
                    (rd / "post.pt").write_bytes(b"stub_post")
        return data_dir, runs_root

    def _stub_extract(
        self, pt_path: Path, x_soda: np.ndarray, x_godas: np.ndarray, csv_stage_pred: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
        # Deterministic synthetic representations derived cleanly from input frames + run identity
        digest = int.from_bytes(sha256(f"{pt_path.parent.name}:{pt_path.name}".encode()).digest()[:4], "little")
        rng = np.random.default_rng(digest)
        w32 = rng.normal(0.0, 0.2, size=(6, 32))
        w96 = rng.normal(0.0, 0.2, size=(6, 96))
        wt = rng.normal(0.0, 0.2, size=(6, 32))

        def _encode(x: np.ndarray) -> Dict[str, np.ndarray]:
            # Compact 6-d summary of the 3 frames x 2 channels
            s = x.mean(axis=(3, 4)).reshape(x.shape[0], 6).astype(np.float64)
            return {
                "spatial32": np.tanh(s @ w32),
                "spatial96_ref": np.tanh(s @ w96),
                "temporal32": np.tanh(s @ wt),
            }

        return _encode(x_soda), _encode(x_godas), 0.0

    def test_sharded_run_no_overwrite_and_summarize_exactness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data_dir, runs_root = self._build_full_synthetic_workspace(base)
            probes_dir, summary_dir = base / "probes", base / "summary"

            with mock.patch.object(pm, "extract_stage_features", side_effect=self._stub_extract):
                # Run 2 shards covering all 22 leads via CLI main()
                self.assertEqual(
                    pm.main(["--data", str(data_dir), "--runs-root", str(runs_root),
                             "--out", str(probes_dir), "--part", "0", "--parts", "2"]),
                    0,
                )
                self.assertEqual(
                    pm.main(["--data", str(data_dir), "--runs-root", str(runs_root),
                             "--out", str(probes_dir), "--part", "1", "--parts", "2"]),
                    0,
                )
                # No-overwrite check on shard rerun
                with self.assertRaises(FileExistsError):
                    pm.run_shard(data_dir, runs_root, probes_dir, part=0, parts=2)

            # Audit manifests: no absolute paths, valid scope_note, exact hashes
            for p_idx in (0, 1):
                jp = probes_dir / f"part_{p_idx:02d}_of_02.json"
                raw_txt = jp.read_text(encoding="utf-8")
                self.assertNotIn(str(base), raw_txt)
                self.assertNotIn(":\\", raw_txt)
                self.assertNotIn(":\\\\", raw_txt)
                info = json.loads(raw_txt)
                self.assertEqual(info["npz_file"], f"part_{p_idx:02d}_of_02.npz")
                self.assertIn("linearly decodable", info["scope_note"].lower())
                self.assertIn("nonlinear", info["scope_note"].lower())
                self.assertEqual(info["run_code_sha256"], FAKE_CODE_SHA)

            # Summarize via CLI
            self.assertEqual(
                pm.main(["--summarize", "--root", str(probes_dir), "--out", str(summary_dir)]), 0
            )
            # No-overwrite check on summarize rerun
            with self.assertRaises(FileExistsError):
                pm.summarize_probes(probes_dir, summary_dir)

            # ONLY the 3 CSV files exist in summary_dir
            files = sorted(p.name for p in summary_dir.iterdir())
            self.assertEqual(files, ["band_summary.csv", "cell_summary.csv", "lead_summary.csv"])

            with (summary_dir / "cell_summary.csv").open("r", encoding="utf-8", newline="") as fh:
                c_rows = list(csv.reader(fh))
            with (summary_dir / "lead_summary.csv").open("r", encoding="utf-8", newline="") as fh:
                l_rows = list(csv.reader(fh))
            with (summary_dir / "band_summary.csv").open("r", encoding="utf-8", newline="") as fh:
                b_rows = list(csv.reader(fh))

            self.assertEqual(c_rows[0], ["period", "stage", "task", "feature_set", "target",
                                         "lead", "month", "season", "n_eval_years", "r", "rmse"])
            self.assertEqual(l_rows[0], ["period", "stage", "task", "feature_set", "target",
                                         "lead", "n_seasons", "n_eval_years", "r", "rmse"])
            self.assertEqual(b_rows[0], ["period", "stage", "task", "feature_set", "target",
                                         "lead_band", "n_leads", "n_cells", "n_eval_years", "r", "rmse"])
            self.assertEqual(len(c_rows) - 1, 3 * 16 * 22 * 12)
            self.assertEqual(len(l_rows) - 1, 3 * 16 * 22)
            self.assertEqual(len(b_rows) - 1, 3 * 16 * 6)

            # Independent check of seed-average-first + equal-weight lead & band averaging
            with np.load(str(probes_dir / "part_00_of_02.npz"), allow_pickle=False) as z0:
                ens = z0["pred_godas_pre_forecast"][0, 11, :, 2, :].mean(axis=0)  # lead=2, month=12 (DJF), temporal32_raw4
                truth = z0["truth_godas_eval_forecast"][0, 11, :]
                r_ref, rmse_ref = pm.score_cell(ens, truth)
            match_cell = [r for r in c_rows[1:] if r[:8] == ["godas_eval", "pre", "forecast", "temporal32_raw4", "nino34", "2", "12", "DJF"]]
            self.assertEqual(len(match_cell), 1)
            self.assertAlmostEqual(float(match_cell[0][9]), r_ref, places=12)
            self.assertAlmostEqual(float(match_cell[0][10]), rmse_ref, places=12)

            # Verify band 2-6 equals mean of its 5*12=60 cells
            c_2_6 = [r for r in c_rows[1:] if r[:5] == ["soda_dev", "pre", "decode", "temporal32", "T"] and 2 <= int(r[5]) <= 6]
            b_2_6 = [r for r in b_rows[1:] if r[:6] == ["soda_dev", "pre", "decode", "temporal32", "T", "2-6"]]
            self.assertEqual(len(c_2_6), 60)
            self.assertEqual(len(b_2_6), 1)
            self.assertEqual(b_2_6[0][6:9], ["5", "60", "23"])
            self.assertAlmostEqual(float(b_2_6[0][9]), float(np.mean([float(r[9]) for r in c_2_6])), places=12)
            self.assertAlmostEqual(float(b_2_6[0][10]), float(np.mean([float(r[10]) for r in c_2_6])), places=12)

            # Verify summarize integrity rejections
            # 1) Missing shard
            missing_dir = base / "missing_shard"
            missing_dir.mkdir()
            for fn in ("part_00_of_02.json", "part_00_of_02.npz"):
                (missing_dir / fn).write_bytes((probes_dir / fn).read_bytes())
            with self.assertRaises(ValueError):
                pm.summarize_probes(missing_dir, base / "sum_fail_1")

            # 2) Tampered NPZ fails sha256 check
            tamper_dir = base / "tamper_npz"
            tamper_dir.mkdir()
            for p in probes_dir.iterdir():
                (tamper_dir / p.name).write_bytes(p.read_bytes())
            (tamper_dir / "part_01_of_02.npz").write_bytes((tamper_dir / "part_01_of_02.npz").read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                pm.summarize_probes(tamper_dir, base / "sum_fail_2")

            # 3) Mismatched hash across shards
            mismatch_dir = base / "mismatch_hash"
            mismatch_dir.mkdir()
            for p in probes_dir.iterdir():
                (mismatch_dir / p.name).write_bytes(p.read_bytes())
            j1 = json.loads((mismatch_dir / "part_01_of_02.json").read_text(encoding="utf-8"))
            j1["script_sha256"] = "0" * 64
            (mismatch_dir / "part_01_of_02.json").write_text(json.dumps(j1), encoding="utf-8")
            with self.assertRaises(ValueError):
                pm.summarize_probes(mismatch_dir, base / "sum_fail_3")

            # 3b) Stray orphan .npz without manifest fails summarize
            orphan_dir = base / "orphan_npz"
            orphan_dir.mkdir()
            for p in probes_dir.iterdir():
                (orphan_dir / p.name).write_bytes(p.read_bytes())
            (orphan_dir / "part_02_of_02.npz").write_bytes(b"stray")
            with self.assertRaises(ValueError):
                pm.summarize_probes(orphan_dir, base / "sum_fail_orphan")

            # 4) Verify SODA-dev 3-year gap (rows 74:77) is strictly excluded from soda_dev_pre
            soda_f, soda_l, soda_s = horizon_data.load_source(data_dir, "SODA")
            godas_f, godas_l, godas_s = horizon_data.load_source(data_dir, "GODAS")
            soda_l_gap = soda_l.copy()
            soda_l_gap[0, 74:77, :] += 50.0
            def _load_gap(d: Path, src: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                return (soda_f, soda_l_gap, soda_s) if src == "SODA" else (godas_f, godas_l, godas_s)
            gap_a, gap_b = base / "gap_a", base / "gap_b"
            with mock.patch.object(pm, "extract_stage_features", side_effect=self._stub_extract):
                pm.run_shard(data_dir, runs_root, gap_a, part=0, parts=22)
                with mock.patch.object(horizon_data, "load_source", side_effect=_load_gap):
                    pm.run_shard(data_dir, runs_root, gap_b, part=0, parts=22)
            with np.load(str(gap_a / "part_00_of_22.npz"), allow_pickle=False) as za, \
                 np.load(str(gap_b / "part_00_of_22.npz"), allow_pickle=False) as zb:
                np.testing.assert_array_equal(za["pred_soda_dev_pre_forecast"], zb["pred_soda_dev_pre_forecast"])
                np.testing.assert_array_equal(za["truth_soda_dev_forecast"], zb["truth_soda_dev_forecast"])
                self.assertFalse(np.array_equal(za["pred_godas_pre_forecast"], zb["pred_godas_pre_forecast"]))

    def test_seed_average_first_and_constant_forecast_blank_r(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "probes"
            root.mkdir()
            nl, nm, ns = 22, 12, 3
            truth_sd_d = np.broadcast_to(np.linspace(-1.0, 1.0, 23), (nl, nm, 4, 23)).copy()
            truth_sd_f = np.broadcast_to(np.linspace(-1.0, 1.0, 23), (nl, nm, 23)).copy()
            truth_g_d = np.broadcast_to(np.linspace(-1.0, 1.0, 34), (nl, nm, 4, 34)).copy()
            truth_g_f = np.broadcast_to(np.linspace(-1.0, 1.0, 34), (nl, nm, 34)).copy()

            # Seeds where pointwise mean differs sharply from mean of per-seed metrics:
            # seed0 = +truth + noise, seed1 = +truth - noise, seed2 = +truth -> mean == exact truth (r=1, rmse=0)!
            noise34 = np.sin(np.arange(34, dtype=np.float64)) * 3.0
            p_g_f = np.zeros((nl, nm, ns, 4, 34), dtype=np.float64)
            p_g_f[:, :, 0, :, :] = truth_g_f[:, :, None, :] + noise34
            p_g_f[:, :, 1, :, :] = truth_g_f[:, :, None, :] - noise34
            p_g_f[:, :, 2, :, :] = truth_g_f[:, :, None, :]
            # Make feature 0 ("raw4") constant on godas_post so r is NaN -> blank "" in CSV
            p_g_f_post = p_g_f.copy()
            p_g_f_post[:, :, :, 0, :] = 0.5

            arrays = {
                "leads": np.asarray(pm.LEADS, dtype=np.int64),
                "months": np.asarray(pm.MONTHS, dtype=np.int64),
                "seeds": np.asarray(pm.SEEDS, dtype=np.int64),
                "truth_soda_dev_decode": truth_sd_d,
                "truth_soda_dev_forecast": truth_sd_f,
                "truth_godas_eval_decode": truth_g_d,
                "truth_godas_eval_forecast": truth_g_f,
                "pred_soda_dev_pre_decode": np.broadcast_to(truth_sd_d[:, :, None, None, :, :], (nl, nm, ns, 3, 4, 23)).copy(),
                "pred_soda_dev_pre_forecast": np.broadcast_to(truth_sd_f[:, :, None, None, :], (nl, nm, ns, 4, 23)).copy(),
                "pred_godas_pre_decode": np.broadcast_to(truth_g_d[:, :, None, None, :, :], (nl, nm, ns, 3, 4, 34)).copy(),
                "pred_godas_pre_forecast": p_g_f,
                "pred_godas_post_decode": np.broadcast_to(truth_g_d[:, :, None, None, :, :], (nl, nm, ns, 3, 4, 34)).copy(),
                "pred_godas_post_forecast": p_g_f_post,
            }
            npz_path = root / "part_00_of_01.npz"
            with npz_path.open("xb") as fh:
                np.savez_compressed(fh, **arrays)
            manifest = dict(
                pm._expected_cfg(), part=0, parts=1, leads=list(pm.LEADS), npz_file="part_00_of_01.npz",
                npz_sha256=pm._sha256_file(npz_path), script_sha256="1" * 64,
                horizon_data_sha256="2" * 64, factorial_sha256="3" * 64,
                run_code_sha256=FAKE_CODE_SHA, scope_note=pm.SCOPE_NOTE,
            )
            (root / "part_00_of_01.json").write_text(json.dumps(manifest), encoding="utf-8")

            out_dir = Path(tmp) / "summary"
            pm.summarize_probes(root, out_dir)
            with (out_dir / "band_summary.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))[1:]
            # godas_pre forecast temporal32: seed-mean == truth => r == 1.0, rmse == 0.0
            pre_row = [r for r in rows if r[:6] == ["godas_eval", "pre", "forecast", "temporal32", "nino34", "2-23"]][0]
            self.assertAlmostEqual(float(pre_row[9]), 1.0, places=12)
            self.assertAlmostEqual(float(pre_row[10]), 0.0, places=12)
            # godas_post forecast raw4: constant forecast => r is blank "", rmse > 0
            post_const = [r for r in rows if r[:6] == ["godas_eval", "post", "forecast", "raw4", "nino34", "2-23"]][0]
            self.assertEqual(post_const[9], "")
            self.assertGreater(float(post_const[10]), 0.0)

    def test_invalid_shard_and_cli_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            out_file = p / "not_a_dir"
            out_file.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                pm.run_shard(p, p, out_file, part=0, parts=1)
            for part, parts in ((-1, 2), (2, 2), (0, 0), (0, 23), (True, 2)):
                with self.assertRaises(ValueError):
                    pm.run_shard(p, p, p / "out", part=part, parts=parts)
            for argv in (
                ["--summarize", "--out", str(p / "o")],
                ["--summarize", "--root", str(p), "--data", str(p), "--out", str(p / "o")],
                ["--summarize", "--root", str(p), "--part", "0", "--out", str(p / "o")],
                ["--summarize", "--root", str(p), "--parts", "2", "--out", str(p / "o")],
                ["--out", str(p / "o")],
                ["--data", str(p), "--runs-root", str(p), "--root", str(p), "--out", str(p / "o")],
            ):
                with self.assertRaises(SystemExit):
                    pm.main(argv)


if __name__ == "__main__":
    unittest.main()
