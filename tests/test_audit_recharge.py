"""Unit tests for validation/audit_recharge.py using pure synthetic and mock objects."""

import contextlib
import csv
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import types
from typing import Any, Dict, Iterator, List, Optional, Tuple
import unittest
from unittest import mock
import warnings

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import audit_recharge as ar  # noqa: E402


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError:
        raise unittest.SkipTest("numpy is required")
    return np


def _require_scipy() -> Any:
    try:
        import scipy  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("scipy is required")
    return scipy


class _FakeDataArray:
    def __init__(self, values: Any) -> None:
        self.values = values


class _FakeDataset:
    def __init__(self, data_vars: Dict[str, Any]) -> None:
        self.data_vars: Dict[str, _FakeDataArray] = {}
        for key, val in data_vars.items():
            arr = val[1] if isinstance(val, tuple) and len(val) == 2 else val
            self.data_vars[key] = _FakeDataArray(arr)

    def __getitem__(self, key: str) -> _FakeDataArray:
        return self.data_vars[key]


@contextlib.contextmanager
def _ensure_xarray() -> Iterator[None]:
    if importlib.util.find_spec("xarray") is not None:
        yield
        return
    fake_xr = types.ModuleType("xarray")
    setattr(fake_xr, "Dataset", _FakeDataset)
    setattr(fake_xr, "DataArray", _FakeDataArray)
    with mock.patch.dict(sys.modules, {"xarray": fake_xr}):
        yield


def _make_stable_series(np_mod: Any, n_months: int, seed: int) -> Any:
    """Generate a bounded, full-rank damped 10-state synthetic anomaly trajectory."""
    rng = np_mod.random.RandomState(seed)
    series = np_mod.zeros((n_months, 10), dtype=np_mod.float64)
    series[0] = rng.uniform(-0.35, 0.35, size=10)
    for t in range(n_months - 1):
        phase = 2.0 * np_mod.pi * (t % 12) / 12.0
        decay = 0.30 + 0.05 * np_mod.cos(phase)
        series[t + 1] = decay * series[t] + rng.uniform(-0.35, 0.35, size=10)
    return series.astype(np_mod.float32)


def _labels_from_states(np_mod: Any, states: Any, n_rows: int) -> Any:
    """Construct seasonal 3-month Nino3.4 labels [M, N, 12] from states [M, 12*N+24, 10]."""
    n_members = states.shape[0]
    labels = np_mod.empty((n_members, n_rows, 12), dtype=np_mod.float32)
    for m in range(n_members):
        nino = states[m, :, 0].astype(np_mod.float64)
        for r in range(n_rows):
            for mo in range(12):
                idx = 24 + 12 * r + mo
                if idx + 2 < nino.shape[0]:
                    labels[m, r, mo] = float((nino[idx] + nino[idx + 1] + nino[idx + 2]) / 3.0)
                else:
                    labels[m, r, mo] = float(np_mod.mean(nino[idx:]))
    return labels


class _MockFitResult:
    def __init__(self, lac: Any, nlb: Any, nlth: Any, coeff: Any) -> None:
        self.Lac = _FakeDataArray(lac)
        self.NLb_Lac = _FakeDataArray(nlb)
        self.NLth_Lac = _FakeDataArray(nlth)
        self._coeff = coeff


def _make_mock_official_lib(
    np_mod: Any,
    *,
    linear_bump: float = 0.0,
    nl_bump: float = 0.0,
    unmasked_nlb_bump: float = 0.0,
    traj_bump: float = 0.0,
    init_bump: float = 0.0,
    emit_warning: bool = False,
) -> Any:
    from models.recharge import fit_operator, forecast

    class _MockXRO:
        def __init__(self, ncycle: int = 12, ac_order: int = 2) -> None:
            if ncycle != 12 or ac_order != 2:
                raise ValueError(f"Unexpected XRO init args: ncycle={ncycle}, ac_order={ac_order}")
            self.preprocess_calls: List[Tuple[Any, bool]] = []

        def _preprocess(self, X: Any, Y: Any, time: Any = None, is_remove_nan: bool = True) -> Tuple[Any, Any, Any]:
            self.preprocess_calls.append((time, is_remove_nan))
            return X, Y, time

        def fit_matrix(self, inp: Any, maskb: Optional[List[str]] = None, n_th: int = 1) -> _MockFitResult:
            if maskb != ["Nino34", "IOD"] or n_th != 1:
                raise ValueError(f"Unexpected fit_matrix args: maskb={maskb!r}, n_th={n_th}")
            self._preprocess(inp, inp, None, True)
            if emit_warning:
                warnings.warn("harmless red-noise estimation warning", RuntimeWarning)
            cols = [np_mod.asarray(inp[name].values, dtype=np_mod.float64) for name in ar.STATE_NAMES]
            arr = np_mod.column_stack(cols)
            coeff = fit_operator(arr, variant="xro")
            lac = np_mod.transpose(coeff[:, :, :10], (1, 2, 0)).copy()
            nlb = np_mod.zeros((10, 12), dtype=np_mod.float64)
            nlb[0, :] = coeff[:, 0, 10]
            nlb[5, :] = coeff[:, 5, 12]
            nlth = coeff[:, 0, 11][None, :].copy()
            if linear_bump:
                lac[0, 0, 0] += linear_bump
            if nl_bump:
                nlb[0, 0] += nl_bump
            if unmasked_nlb_bump:
                nlb[2, 0] += unmasked_nlb_bump
            return _MockFitResult(lac, nlb, nlth, coeff)

        def _integration_forecast(
            self,
            fit: _MockFitResult,
            x0: Any,
            m0: int,
            n_month: int = 24,
            ncopy: int = 1,
            noise_type: str = "zero",
        ) -> _FakeDataArray:
            if n_month != 24 or ncopy != 1 or noise_type != "zero":
                raise ValueError("Unexpected _integration_forecast arguments")
            x0_arr = np_mod.asarray(x0, dtype=np_mod.float64)
            traj = forecast(fit._coeff, x0_arr[None, :], np_mod.array([m0], dtype=np_mod.int64))[0]
            raw = np_mod.empty((10, 25, 1), dtype=np_mod.float64)
            raw[:, 0, 0] = x0_arr
            if init_bump:
                raw[0, 0, 0] += init_bump
            raw[:, 1:, 0] = traj.T
            if traj_bump:
                raw[0, 1:, 0] += traj_bump
            return _FakeDataArray(raw)

    return types.SimpleNamespace(XRO=_MockXRO)


class TestOfficialLoadingAndCLI(unittest.TestCase):
    """Pure-stdlib security and CLI tests (run even without numpy/scipy/xarray)."""

    def test_official_sha256_constant(self) -> None:
        self.assertEqual(
            ar.OFFICIAL_SHA256,
            "d0fac3afa3ae8a1a18e246df9dacf965670bff480dd74338baae4ac20dd631fa",
        )

    def test_load_official_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.py"
            with self.assertRaises(FileNotFoundError):
                ar.load_official_xro(missing)

    def test_load_official_mismatch_never_calls_spec_or_executes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "pwned.txt"
            script = Path(tmp) / "fake_xro.py"
            script.write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
                "raise RuntimeError('malicious payload executed')\n",
                encoding="utf-8",
            )
            with mock.patch.object(
                importlib.util, "spec_from_file_location", wraps=importlib.util.spec_from_file_location
            ) as spec_spy:
                with self.assertRaises(ValueError):
                    ar.load_official_xro(script, expected_sha256="0" * 64)
                spec_spy.assert_not_called()
            self.assertFalse(marker.exists())

    def test_load_official_matching_digest_and_toctou_resistant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "benign_xro.py"
            payload = b"class XRO:\n    marker = 'verified_bytes'\n"
            script.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()

            real_spec_fn = importlib.util.spec_from_file_location

            def swap_on_spec(name: str, location: str, *args: Any, **kwargs: Any) -> Any:
                # Overwrite file after read_bytes() to ensure TOCTOU swap cannot execute.
                Path(location).write_text("raise RuntimeError('TOCTOU executed')\n", encoding="utf-8")
                return real_spec_fn(name, location, *args, **kwargs)

            with mock.patch.object(importlib.util, "spec_from_file_location", side_effect=swap_on_spec) as spy:
                mod = ar.load_official_xro(script, expected_sha256=expected)
                spy.assert_called_once()
            self.assertEqual(mod.XRO.marker, "verified_bytes")
            self.assertNotIn("_official_xro_v01", sys.modules)

    def test_load_official_without_xro_attr_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "no_xro.py"
            raw = b"VALUE = 123\n"
            script.write_bytes(raw)
            with self.assertRaises(ValueError):
                ar.load_official_xro(script, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_cli_parser_defaults_and_no_bypass(self) -> None:
        parser = ar.build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.data, Path("data"))
        self.assertEqual(args.official, Path("data/external/XRO-d994524.py"))
        self.assertEqual(args.out, Path("runs/xro-alone-v1"))
        opt_strings = {opt for action in parser._actions for opt in action.option_strings}
        self.assertEqual(opt_strings, {"-h", "--help", "--data", "--official", "--out"})


class TestOfficialPatchAndComparison(unittest.TestCase):
    """NumPy-dependent unit tests for operator patch, official comparison, decoupling, and scoring."""

    def test_finite_only_patch_finite_inputs_and_remove_nan_false(self) -> None:
        np = _require_numpy()
        calls: List[Tuple[Any, Any, Any, bool]] = []

        class _DummyXRO:
            def __init__(self, ncycle: int = 12, ac_order: int = 2) -> None:
                self.args = (ncycle, ac_order)

            def _preprocess(self, X: Any, Y: Any, time: Any = None, is_remove_nan: bool = True) -> str:
                calls.append((X, Y, time, is_remove_nan))
                return "ok"

        op = ar.build_official_operator(types.SimpleNamespace(XRO=_DummyXRO))
        self.assertEqual(op.args, (12, 2))

        ds = _FakeDataset({"a": ("time", np.ones(4)), "b": ("time", np.zeros(4))})
        da = _FakeDataArray(np.arange(4, dtype=np.float64))
        arr = np.ones((4, 2), dtype=np.float64)

        self.assertEqual(op._preprocess(ds, da, "t0", True), "ok")
        self.assertEqual(op._preprocess(arr, ds, None, True), "ok")
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[0][3])
        self.assertFalse(calls[1][3])

    def test_finite_only_patch_rejects_nan_and_inf_without_calling_old(self) -> None:
        np = _require_numpy()
        called = []

        class _DummyXRO:
            def __init__(self, ncycle: int = 12, ac_order: int = 2) -> None:
                pass

            def _preprocess(self, X: Any, Y: Any, time: Any = None, is_remove_nan: bool = True) -> None:
                called.append(True)

        op = ar.build_official_operator(types.SimpleNamespace(XRO=_DummyXRO))
        good = np.ones(4, dtype=np.float64)
        bad_cases = [
            (_FakeDataset({"a": ("time", np.array([1.0, np.nan]))}), good),
            (good, _FakeDataset({"b": ("time", np.array([1.0, np.inf]))})),
            (_FakeDataArray(np.array([0.0, -np.inf])), good),
            (good, np.array([1.0, np.nan])),
        ]
        for x_obj, y_obj in bad_cases:
            with self.assertRaises(ValueError):
                op._preprocess(x_obj, y_obj, None, True)
        self.assertEqual(called, [])

    def test_compare_official_local_passes_and_ignores_warnings(self) -> None:
        np = _require_numpy()
        series = _make_stable_series(np, 144, seed=11)
        lib = _make_mock_official_lib(np, emit_warning=True)
        op = ar.build_official_operator(lib)
        with _ensure_xarray(), warnings.catch_warnings(record=True) as caught:
            warnings.filterwarnings(
                "error", message="harmless red-noise.*", category=RuntimeWarning
            )
            coeff, stats = ar.compare_official_local(op, series)
        leaked = [
            w for w in caught
            if issubclass(w.category, RuntimeWarning) and "red-noise" in str(w.message)
        ]
        self.assertEqual(leaked, [])
        self.assertEqual(coeff.shape, (12, 10, 13))
        self.assertTrue(stats["passed"])
        self.assertLessEqual(stats["coeff_max_diff"], ar.TOL_F64)
        self.assertLessEqual(stats["traj_max_diff"], ar.TOL_F64)
        self.assertLessEqual(stats["seasonal_max_diff"], ar.TOL_F32)

    def test_compare_official_local_rejects_each_perturbation(self) -> None:
        np = _require_numpy()
        series = _make_stable_series(np, 144, seed=12)
        cases = [
            {"linear_bump": 2e-7},
            {"nl_bump": 2e-7},
            {"unmasked_nlb_bump": 2e-7},
            {"traj_bump": 2e-7},
            {"init_bump": 2e-7},
        ]
        with _ensure_xarray():
            for kwargs in cases:
                op = ar.build_official_operator(_make_mock_official_lib(np, **kwargs))
                with self.assertRaises(ValueError, msg=f"Failed to reject {kwargs}"):
                    ar.compare_official_local(op, series)

            # Specifically isolate seasonal tolerance (> TOL_F32) while relaxing TOL_F64.
            op_seas = ar.build_official_operator(_make_mock_official_lib(np, traj_bump=2e-5))
            with mock.patch.object(ar, "TOL_F64", 1.0):
                with self.assertRaises(ValueError):
                    ar.compare_official_local(op_seas, series)

    def test_decouple_operator_exact_zeroing_and_immutability(self) -> None:
        np = _require_numpy()
        rng = np.random.RandomState(2026)
        orig = rng.normal(0.0, 1.0, size=(12, 10, 13))
        snap = orig.copy()
        dec = ar.decouple_operator(orig)

        self.assertTrue(np.array_equal(orig, snap))
        self.assertTrue(np.all(dec[:, :2, 2:10] == 0.0))
        self.assertTrue(np.all(dec[:, 2:10, :2] == 0.0))
        self.assertTrue(np.array_equal(dec[:, :2, :2], orig[:, :2, :2]))
        self.assertTrue(np.array_equal(dec[:, 2:10, 2:10], orig[:, 2:10, 2:10]))
        self.assertTrue(np.array_equal(dec[:, :, 10:], orig[:, :, 10:]))

        dec[0, 0, 0] = 999.0
        self.assertTrue(np.array_equal(orig, snap))

    def test_score_bands_exact_values_and_zero_variance(self) -> None:
        np = _require_numpy()
        rng = np.random.RandomState(31)
        truth = rng.normal(0.0, 1.0, size=(22, 12, 15)).astype(np.float32)
        arrays: Dict[str, Any] = {
            "truth": truth,
            "xro": (truth + 0.25).astype(np.float32),
            "linear": (-truth).astype(np.float32),
            "ro": np.full_like(truth, 0.5),  # zero-variance prediction -> r is NaN
            "decoupled": (2.0 * truth).astype(np.float32),
        }
        rows = ar.score_bands("dev", arrays)
        self.assertEqual(len(rows), 4 * 6)
        by_key = {(r["method"], r["band"]): r for r in rows}

        expected_cells = {"2-6": 60, "7-12": 72, "13-18": 72, "19-23": 60, "13-23": 132, "2-23": 264}
        for band, n_cells in expected_cells.items():
            row_xro = by_key[("xro", band)]
            self.assertEqual(row_xro["n_cells"], n_cells)
            self.assertEqual(row_xro["n_years"], 15)
            self.assertAlmostEqual(row_xro["r"], 1.0, places=5)
            self.assertAlmostEqual(row_xro["rmse"], 0.25, places=5)

            row_lin = by_key[("linear", band)]
            self.assertAlmostEqual(row_lin["r"], -1.0, places=5)

            row_ro = by_key[("ro", band)]
            self.assertTrue(math.isnan(row_ro["r"]))
            self.assertTrue(math.isfinite(row_ro["rmse"]))

        # Verify manual cell-mean RMSE matches band 13-23 for decoupled.
        t64 = truth.astype(np.float64)
        p64 = arrays["decoupled"].astype(np.float64)
        manual_rmse = float(np.sqrt(((p64[11:22] - t64[11:22]) ** 2).mean(axis=-1)).mean())
        self.assertAlmostEqual(by_key[("decoupled", "13-23")]["rmse"], manual_rmse, places=10)

        # Zero-variance truth must raise ValueError.
        bad_truth = truth.copy()
        bad_truth[0, 0, :] = 1.0
        with self.assertRaises(ValueError):
            ar.score_bands("dev", dict(arrays, truth=bad_truth))

        # n_years < 2, non-finite truth, and non-finite prediction must raise ValueError.
        one_year = {k: v[:, :, :1] for k, v in arrays.items()}
        with self.assertRaises(ValueError):
            ar.score_bands("dev", one_year)

        nan_truth = truth.copy()
        nan_truth[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            ar.score_bands("dev", dict(arrays, truth=nan_truth))

        inf_pred = arrays["xro"].copy()
        inf_pred[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            ar.score_bands("dev", dict(arrays, xro=inf_pred))


class TestHindcastAndEndToEnd(unittest.TestCase):
    """NumPy + SciPy tests covering hindcast_window and full run_audit pipeline."""

    def test_hindcast_window_bijection_dtype_manual_and_causality(self) -> None:
        np = _require_numpy()
        _require_scipy()
        from models.recharge import forecast, seasonal

        n_rows = 16
        states = _make_stable_series(np, 12 * n_rows + 24, seed=41)[None, :, :]
        labels = _labels_from_states(np, states, n_rows)
        ops = ar.fit_four_operators(_make_stable_series(np, 1440, seed=40))

        res = ar.hindcast_window(ops, states, labels, first=10, stop=16, min_origin=120)
        self.assertEqual(set(res.keys()), {"truth", "xro", "linear", "ro", "decoupled"})
        for key, arr in res.items():
            self.assertEqual(arr.shape, (22, 12, 6), msg=key)
            self.assertEqual(arr.dtype, np.float32, msg=key)
            self.assertTrue(np.all(np.isfinite(arr)), msg=key)

        # Cross-check exact manual origin/lead mapping for several (lead, month, year_offset).
        for lead, month, y_off in ((2, 0, 0), (13, 5, 2), (23, 11, 5)):
            row = 10 + y_off
            target_abs = 24 + 12 * row + month
            origin = target_abs - (lead - 1)
            self.assertEqual(res["truth"][lead - 2, month, y_off], labels[0, row, month])
            for name in ar.METHODS:
                manual = seasonal(
                    forecast(ops[name], states[0, [origin]], np.array([origin], dtype=np.int64))
                )[0, lead - 2]
                self.assertAlmostEqual(
                    float(res[name][lead - 2, month, y_off]),
                    float(manual),
                    places=6,
                )

        # Causal violation check: earliest origin for first=10 is 12*10+2 = 122.
        with self.assertRaises(ValueError):
            ar.hindcast_window(ops, states, labels, first=10, stop=16, min_origin=123)

    def test_run_audit_end_to_end_23_ops_shapes_and_causality(self) -> None:
        np = _require_numpy()
        _require_scipy()

        cmip_n_rows = 141
        cmip_states = np.stack(
            [_make_stable_series(np, 12 * cmip_n_rows + 24, seed=100 + m) for m in range(21)],
            axis=0,
        )
        cmip_labels = _labels_from_states(np, cmip_states, cmip_n_rows)

        soda_n_rows = 100
        soda_states = _make_stable_series(np, 12 * soda_n_rows + 24, seed=200)[None, :, :]
        soda_labels = _labels_from_states(np, soda_states, soda_n_rows)

        godas_n_rows = 36
        godas_states = _make_stable_series(np, 12 * godas_n_rows + 24, seed=300)[None, :, :]
        godas_labels = _labels_from_states(np, godas_states, godas_n_rows)

        events: List[str] = []

        def fake_load_source(_data_dir: Path, source: str) -> Tuple[Any, Any, Any]:
            events.append(f"load:{source}")
            if source == "CMIP5":
                return None, cmip_labels, cmip_states
            if source == "SODA":
                return None, soda_labels, soda_states
            if source == "GODAS":
                return None, godas_labels, godas_states
            raise ValueError(f"Unexpected source {source}")

        real_fit_four = ar.fit_four_operators

        def traced_fit_four(train_series: Any) -> Dict[str, Any]:
            events.append(f"fit_four:{int(np.asarray(train_series).shape[0])}")
            return real_fit_four(train_series)

        lib = _make_mock_official_lib(np, emit_warning=True)

        with tempfile.TemporaryDirectory() as tmp, _ensure_xarray():
            out_dir = Path(tmp) / "xro-alone-v1"
            with mock.patch.object(ar, "fit_four_operators", side_effect=traced_fit_four):
                ar.run_audit(
                    Path(tmp),
                    Path(tmp) / "unused.py",
                    out_dir,
                    load_source_fn=fake_load_source,
                    official_lib=lib,
                )

            # Strict causality: CMIP5 & SODA loaded, dev fit on 912 months, full fit on 1224, ONLY THEN GODAS loaded.
            self.assertEqual(
                events,
                ["load:CMIP5", "load:SODA", "fit_four:912", "fit_four:1224", "load:GODAS"],
            )

            # Part 1: qc.csv has exactly 23 summary rows (no per-year or per-origin rows).
            with (out_dir / "qc.csv").open("r", encoding="utf-8", newline="") as fh:
                qc_rows = list(csv.DictReader(fh))
                fh.seek(0)
                qc_header = next(csv.reader(fh))
            self.assertEqual(tuple(qc_header), ar.QC_HEADER)
            self.assertEqual(len(qc_rows), 23)
            self.assertEqual([r["operator"] for r in qc_rows[:2]], ["cmip5_m00", "cmip5_m01"])
            self.assertTrue(
                all(
                    int(r["n_months"]) == 1716 and int(r["n_origins"]) == 1713
                    for r in qc_rows[:21]
                )
            )
            self.assertEqual([r["operator"] for r in qc_rows[-2:]], ["soda_dev", "soda_full"])
            self.assertEqual(int(qc_rows[-2]["n_months"]), 912)
            self.assertEqual(int(qc_rows[-2]["n_origins"]), 909)
            self.assertEqual(int(qc_rows[-1]["n_months"]), 1224)
            self.assertEqual(int(qc_rows[-1]["n_origins"]), 1221)
            self.assertTrue(all(r["passed"] == "True" and r["all_origins_finite"] == "True" for r in qc_rows))

            # Part 2: dev.npz and godas.npz shapes, keys, dtypes, finiteness.
            expected_keys = {"truth", "xro", "linear", "ro", "decoupled"}
            with np.load(str(out_dir / "dev.npz")) as dev_npz:
                self.assertEqual(set(dev_npz.files), expected_keys)
                for key in expected_keys:
                    self.assertEqual(dev_npz[key].shape, (22, 12, 23))
                    self.assertEqual(dev_npz[key].dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(dev_npz[key])))

            with np.load(str(out_dir / "godas.npz")) as godas_npz:
                self.assertEqual(set(godas_npz.files), expected_keys)
                for key in expected_keys:
                    self.assertEqual(godas_npz[key].shape, (22, 12, 34))
                    self.assertEqual(godas_npz[key].dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(godas_npz[key])))

            # Part 2: bands.csv has exactly 4 methods x 2 splits x 6 bands = 48 rows.
            with (out_dir / "bands.csv").open("r", encoding="utf-8", newline="") as fh:
                band_rows = list(csv.DictReader(fh))
                fh.seek(0)
                band_header = next(csv.reader(fh))
            self.assertEqual(tuple(band_header), ar.BANDS_HEADER)
            self.assertEqual(len(band_rows), 48)
            self.assertEqual({r["method"] for r in band_rows}, set(ar.METHODS))
            self.assertEqual({r["split"] for r in band_rows}, {"dev", "godas"})
            self.assertEqual({r["band"] for r in band_rows}, {b[0] for b in ar.LEAD_BANDS})

            # Refuses to overwrite existing output directory.
            with self.assertRaises(FileExistsError):
                ar.run_audit(
                    Path(tmp),
                    Path(tmp) / "unused.py",
                    out_dir,
                    load_source_fn=fake_load_source,
                    official_lib=lib,
                )

    def test_run_audit_writes_qc_and_stops_on_qc_failure(self) -> None:
        np = _require_numpy()
        _require_scipy()

        cmip_states = _make_stable_series(np, 12 * 10 + 24, seed=501)[None, :, :]
        cmip_labels = _labels_from_states(np, cmip_states, 10)
        soda_states = _make_stable_series(np, 12 * 12 + 24, seed=502)[None, :, :]
        soda_labels = _labels_from_states(np, soda_states, 12)

        def fake_loader(_data_dir: Path, source: str) -> Tuple[Any, Any, Any]:
            if source == "CMIP5":
                return None, cmip_labels, cmip_states
            if source == "SODA":
                return None, soda_labels, soda_states
            raise AssertionError("GODAS must not be loaded when Part 1 QC fails")

        bad_lib = _make_mock_official_lib(np, linear_bump=1e-4)
        with tempfile.TemporaryDirectory() as tmp, _ensure_xarray():
            out_dir = Path(tmp) / "qc-fail"
            with self.assertRaises(ValueError):
                ar.run_audit(
                    Path(tmp),
                    Path(tmp) / "unused.py",
                    out_dir,
                    load_source_fn=fake_loader,
                    official_lib=bad_lib,
                    soda_dev_stop=8,
                    soda_eval_first=10,
                )
            self.assertTrue((out_dir / "qc.csv").is_file())
            self.assertFalse((out_dir / "dev.npz").exists())
            self.assertFalse((out_dir / "godas.npz").exists())
            self.assertFalse((out_dir / "bands.csv").exists())
            with (out_dir / "qc.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r["passed"] == "False" for r in rows))

    def test_run_audit_early_error_does_not_create_out_dir(self) -> None:
        np = _require_numpy()
        _require_scipy()

        def failing_loader(_data_dir: Path, _source: str) -> Tuple[Any, Any, Any]:
            raise RuntimeError("early load failure")

        lib = _make_mock_official_lib(np)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should-not-exist"
            with self.assertRaises(RuntimeError):
                ar.run_audit(
                    Path(tmp),
                    Path(tmp) / "unused.py",
                    out_dir,
                    load_source_fn=failing_loader,
                    official_lib=lib,
                )
            self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main()
