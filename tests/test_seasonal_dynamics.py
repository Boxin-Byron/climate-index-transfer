"""Synthetic unit tests for scripts/seasonal_dynamics.py (no real data reads)."""

import csv
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, List, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import seasonal_dynamics as sd  # noqa: E402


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


def _make_coupled_series(np_mod: Any, n_months: int, seed: int) -> Any:
    """Generate a bounded, full-rank, seasonally coupled 10-state synthetic series."""
    rng = np_mod.random.RandomState(seed)
    x = np_mod.zeros((n_months, 10), dtype=np_mod.float64)
    x[0] = rng.normal(0.0, 0.35, size=10)
    for t in range(n_months - 1):
        ph = 2.0 * np_mod.pi * (t % 12) / 12.0
        a = np_mod.eye(10, dtype=np_mod.float64) * (0.62 + 0.06 * np_mod.cos(ph))
        a[0, 1] = 0.14 + 0.04 * np_mod.sin(ph)
        a[1, 0] = -0.10 - 0.03 * np_mod.cos(ph)
        a[0, 2] = 0.06
        a[2, 0] = 0.05
        x[t + 1] = a @ x[t] + rng.normal(0.0, 0.25, size=10)
    return x.astype(np_mod.float32)


def _labels_from_states(np_mod: Any, states: Any, n_rows: int) -> Any:
    """Construct seasonal 3-month Nino3.4 labels [1, n_rows, 12] from states [1, 12*N+24, 10]."""
    nino = states[0, :, 0].astype(np_mod.float64)
    labels = np_mod.empty((1, n_rows, 12), dtype=np_mod.float32)
    for r in range(n_rows):
        for mo in range(12):
            idx = 24 + 12 * r + mo
            if idx + 2 < nino.shape[0]:
                labels[0, r, mo] = float((nino[idx] + nino[idx + 1] + nino[idx + 2]) / 3.0)
            else:
                labels[0, r, mo] = float(np_mod.mean(nino[idx:]))
    return labels


class TestStdlibCalendarCLIAndSafety(unittest.TestCase):
    """Pure-stdlib tests (run even without numpy/scipy)."""

    def test_cli_parser_defaults_and_overrides(self) -> None:
        parser = sd.build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.data, Path("data"))
        self.assertEqual(args.reference, Path("runs/xro-alone-v1"))
        self.assertEqual(args.out, Path("runs/calendar-mech-v1"))
        self.assertEqual(args.draws, 10000)
        self.assertEqual(args.seed, 20261225)
        self.assertEqual(args.block_years, 3)

        custom = parser.parse_args(["--draws", "500", "--seed", "7", "--block-years", "2"])
        self.assertEqual((custom.draws, custom.seed, custom.block_years), (500, 7, 2))

    def test_calendar_geometry_and_coexisting_leads(self) -> None:
        c21 = sd.calendar_cell_info(2, 1)
        self.assertEqual((c21["target_season"], c21["origin_month"], c21["origin_label"], c21["crosses_spring"]),
                         ("JFM", 12, "Dec", 0))
        c22 = sd.calendar_cell_info(2, 2)
        self.assertEqual((c22["target_season"], c22["origin_month"], c22["origin_label"], c22["crosses_spring"]),
                         ("FMA", 1, "Jan", 1))
        c91 = sd.calendar_cell_info(9, 1)
        self.assertEqual((c91["origin_month"], c91["origin_label"], c91["crosses_spring"]), (5, "May", 0))
        c92 = sd.calendar_cell_info(9, 2)
        self.assertEqual((c92["origin_month"], c92["origin_label"], c92["crosses_spring"]), (6, "Jun", 1))
        self.assertEqual(sd.calendar_cell_info(10, 1)["crosses_spring"], 1)

        with self.assertRaises(ValueError):
            sd.calendar_cell_info(1, 1)
        with self.assertRaises(ValueError):
            sd.calendar_cell_info(24, 1)
        with self.assertRaises(ValueError):
            sd.calendar_cell_info(2, 13)
        with self.assertRaises(ValueError):
            sd.calendar_cell_info(True, 1)  # type: ignore[arg-type]

        table, coex = sd.build_calendar_table()
        self.assertEqual(len(table), 22)
        self.assertEqual(tuple(item[0] for item in coex), tuple(range(2, 10)))
        self.assertEqual((len(coex[0][1]), len(coex[0][2])), (4, 8))
        self.assertEqual((len(coex[-1][1]), len(coex[-1][2])), (11, 1))

    def test_output_path_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fresh = base / "fresh-run"
            out, partial = sd.check_output_paths(fresh)
            self.assertEqual(out, fresh.resolve())
            self.assertEqual(partial, out.with_name(out.name + ".partial"))

            existing = base / "existing-run"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                sd.check_output_paths(existing)

            stale_target = base / "stale-run"
            (base / "stale-run.partial").mkdir()
            with self.assertRaises(FileExistsError):
                sd.check_output_paths(stale_target)

        with self.assertRaises(ValueError):
            sd.check_output_paths(REPO_ROOT / "results" / "forbidden-out")

    def test_serialize_csv_safety_and_nan_handling(self) -> None:
        text = sd.serialize_csv(["a", "b", "c"], [["ok", math.nan, -0.0], ["x", 1, 2.5]], nan_cols=("b",))
        self.assertNotIn("\r", text)
        self.assertEqual(text.splitlines(), ["a,b,c", "ok,,0.0", "x,1,2.5"])

        with self.assertRaises(ValueError):
            sd.serialize_csv(["a", "b"], [["ok", math.nan]], nan_cols=())
        with self.assertRaises(ValueError):
            sd.serialize_csv(["a", "b"], [["ok", math.inf]], nan_cols=("b",))
        with self.assertRaises(ValueError):
            sd.serialize_csv(["a"], [[True]])
        for bad in ("runs/xro-alone-v1", "/tmp/file", "C:\\data\\x"):
            with self.assertRaises(ValueError):
                sd.serialize_csv(["col"], [[bad]])


class TestVariantsAndSensitivity(unittest.TestCase):
    """NumPy tests for single-factor variants, T/H sensitivities, and non-finite rejection."""

    def test_variant_operators_and_immutability(self) -> None:
        np = _require_numpy()
        from validation.audit_recharge import decouple_operator

        rng = np.random.RandomState(101)
        orig = rng.normal(0.0, 0.2, size=(12, 10, 13))
        snap = orig.copy()
        ops = sd.build_variant_operators(orig)

        self.assertEqual(set(ops.keys()), set(sd.VARIANTS))
        self.assertTrue(np.array_equal(orig, snap))
        self.assertTrue(np.array_equal(ops["full"], orig))

        # flat averages both linear [:,:,:10] and nonlinear [:,:,10:] identically and tiles 12x.
        expected_mean = orig.mean(axis=0)
        for m in range(12):
            np.testing.assert_allclose(ops["flat"][m], expected_mean, atol=1e-14, rtol=0.0)
        np.testing.assert_allclose(ops["flat"][0, :, 10:], orig[:, :, 10:].mean(axis=0), atol=1e-14, rtol=0.0)

        # phase6 is exact 6-month cyclic roll along axis 0.
        for m in range(12):
            self.assertTrue(np.array_equal(ops["phase6"][m], orig[(m - 6) % 12]))

        # decoupled matches audit_recharge.decouple_operator exactly.
        ref_dec = decouple_operator(orig)
        self.assertTrue(np.array_equal(ops["decoupled"], ref_dec))
        self.assertTrue(np.all(ops["decoupled"][:, :2, 2:10] == 0.0))
        self.assertTrue(np.all(ops["decoupled"][:, 2:10, :2] == 0.0))

        # Mutating returned operator must not affect orig.
        ops["full"][0, 0, 0] = 999.0
        self.assertTrue(np.array_equal(orig, snap))

    def test_init_variants_zero_only_initial_and_evolve_freely(self) -> None:
        np = _require_numpy()
        from models.recharge import forecast

        coeff = np.zeros((12, 10, 13), dtype=np.float64)
        for m in range(12):
            coeff[m, :, :10] = -0.3 * np.eye(10)
            coeff[m, 0, 1] = 0.8   # H drives T
            coeff[m, 1, 0] = -0.7  # T drives H
            coeff[m, 0, 2] = 0.5   # Remote drives T
            coeff[m, 2, 0] = 0.6   # T drives Remote
        init_s = np.ones((4, 10), dtype=np.float64)
        snap = init_s.copy()
        origin = np.array([0, 3, 6, 9], dtype=np.int64)

        init_no_t = sd.build_variant_init(init_s, "noT")
        init_no_h = sd.build_variant_init(init_s, "noH")
        init_no_rem = sd.build_variant_init(init_s, "noRemote")
        self.assertTrue(np.array_equal(init_s, snap))
        self.assertTrue(np.all(init_no_t[:, 0] == 0.0) and np.all(init_no_t[:, 1:] == 1.0))
        self.assertTrue(np.all(init_no_h[:, 1] == 0.0) and np.all(init_no_h[:, 0] == 1.0))
        self.assertTrue(np.all(init_no_rem[:, 2:10] == 0.0) and np.all(init_no_rem[:, :2] == 1.0))

        # Unrestricted evolution restores nonzero T, H, and remote states via coupling.
        traj_no_t = forecast(coeff, init_no_t, origin)
        traj_no_h = forecast(coeff, init_no_h, origin)
        traj_no_rem = forecast(coeff, init_no_rem, origin)
        self.assertGreater(float(np.min(np.abs(traj_no_t[:, 2, 0]))), 1e-2)
        self.assertGreater(float(np.min(np.abs(traj_no_h[:, 2, 1]))), 1e-2)
        self.assertGreater(float(np.min(np.abs(traj_no_rem[:, 2, 2]))), 1e-2)

    def test_sensitivity_exact_linear_response_and_signed_vs_abs(self) -> None:
        np = _require_numpy()
        from models.recharge import forecast

        # Purely linear seasonal operator: finite-difference sensitivity equals exact unit impulse.
        lin_coeff = np.zeros((12, 10, 13), dtype=np.float64)
        for m in range(12):
            ph = 2.0 * np.pi * m / 12.0
            lin_coeff[m, :, :10] = (-0.5 - 0.1 * np.cos(ph)) * np.eye(10)
            lin_coeff[m, 0, 1] = 0.6 + 0.2 * np.sin(ph)
            lin_coeff[m, 1, 0] = -0.5 - 0.15 * np.cos(ph)
            lin_coeff[m, 0, 2] = 0.2 * np.cos(ph)

        rng = np.random.RandomState(202)
        init_s = rng.normal(0.0, 1.2, size=(12, 10))
        origin = np.arange(12, dtype=np.int64)

        for col in (0, 1):
            sens = sd.compute_sensitivity(lin_coeff, init_s, origin, col)
            unit = np.zeros((12, 10), dtype=np.float64)
            unit[:, col] = 1.0
            traj_u = forecast(lin_coeff, unit, origin)
            expected = (traj_u[:, :-2, 0] + traj_u[:, 1:-1, 0] + traj_u[:, 2:, 0]) / 3.0
            np.testing.assert_allclose(sens, expected, atol=1e-12, rtol=1e-12)

        # Nonlinear T*H term verifies perturbing col 0 holds H fixed and yields state-dependent response.
        nl_coeff = lin_coeff.copy()
        nl_coeff[:, 0, 11] = 0.25  # dT/dt += 0.25 * T * H (stays strictly damped for |H| <= 0.8)
        x_pos_h = np.zeros((2, 10), dtype=np.float64)
        x_pos_h[0, 1] = 0.8
        x_pos_h[1, 1] = -0.8
        s_t = sd.compute_sensitivity(nl_coeff, x_pos_h, np.array([0, 0], dtype=np.int64), col=0)
        self.assertGreater(float(s_t[0, 0]), float(s_t[1, 0]))

        # Reject bool col (False/True) explicitly.
        with self.assertRaises(ValueError):
            sd.compute_sensitivity(lin_coeff, init_s, origin, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sd.compute_sensitivity(lin_coeff, init_s, origin, True)  # type: ignore[arg-type]

        # Verify mixed-sign sens_T/sens_H through build_split_tables (signed vs abs on full, blank on non-full).
        n_yr = 8
        truth = rng.normal(0.0, 1.0, size=(22, 12, n_yr)).astype(np.float32)
        arrays = {"truth": truth}
        for vi, v in enumerate(sd.VARIANTS):
            arrays[v] = (truth + 0.1 * (vi + 1)).astype(np.float32)
        pat_t = np.array([-0.8, 0.4, -0.2, 0.6, -0.8, 0.4, -0.2, 0.6], dtype=np.float32)
        pat_h = np.array([-0.3, 0.9, -0.3, 0.9, -0.3, 0.9, -0.3, 0.9], dtype=np.float32)
        arrays["sens_T"] = np.broadcast_to(pat_t[None, None, :], (22, 12, n_yr)).copy()
        arrays["sens_H"] = np.broadcast_to(pat_h[None, None, :], (22, 12, n_yr)).copy()
        cal_table, coex = sd.build_calendar_table()
        tables = sd.build_split_tables("dev", arrays, cal_table, coex, draws=10, block_years=3, seed=42)
        for tbl_name, hdr in (("cell_metrics.csv", sd.CELL_METRICS_HEADER), ("band_summary.csv", sd.BAND_SUMMARY_HEADER)):
            v_idx = hdr.index("variant")
            st_s, st_a, sh_s, sh_a = (hdr.index(c) for c in ("sens_T_signed", "sens_T_abs", "sens_H_signed", "sens_H_abs"))
            for row in tables[tbl_name]:
                if row[v_idx] == "full":
                    self.assertAlmostEqual(float(row[st_s]), 0.0, places=6)
                    self.assertAlmostEqual(float(row[st_a]), 0.5, places=6)
                    self.assertAlmostEqual(float(row[sh_s]), 0.3, places=6)
                    self.assertAlmostEqual(float(row[sh_a]), 0.6, places=6)
                else:
                    self.assertEqual((row[st_s], row[st_a], row[sh_s], row[sh_a]), ("", "", "", ""))

    def test_nonfinite_rejection_no_clipping(self) -> None:
        np = _require_numpy()
        good_coeff = np.zeros((12, 10, 13), dtype=np.float64)
        good_init = np.ones((2, 10), dtype=np.float64)
        origin = np.array([0, 1], dtype=np.int64)

        bad_coeff = good_coeff.copy()
        bad_coeff[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            sd.build_variant_operators(bad_coeff)
        with self.assertRaises(ValueError):
            sd.compute_sensitivity(bad_coeff, good_init, origin, 0)

        bad_init = good_init.copy()
        bad_init[0, 1] = np.inf
        with self.assertRaises(ValueError):
            sd.build_variant_init(bad_init, "full")
        with self.assertRaises(ValueError):
            sd.compute_sensitivity(good_coeff, bad_init, origin, 0)

        # Explosive operator causes float64 overflow -> immediate ValueError (never clipped).
        explosive = np.zeros((12, 10, 13), dtype=np.float64)
        explosive[:, 0, 0] = 3000.0
        with self.assertRaises(ValueError):
            sd.compute_sensitivity(explosive, good_init, origin, 0)

        # Float32 overflow even when float64 is finite -> immediate ValueError.
        huge_init = np.zeros((2, 10), dtype=np.float64)
        huge_init[:, 0] = 1e39
        with self.assertRaises(ValueError):
            sd.compute_sensitivity(good_coeff, huge_init, origin, 0)


class TestMetricsBootstrapAndReference(unittest.TestCase):
    """NumPy tests for fast frequency-weight bootstrap equivalence, edge cases, and reference checks."""

    def test_frequency_weight_bootstrap_matches_naive_to_machine_precision(self) -> None:
        np = _require_numpy()
        rng = np.random.RandomState(303)
        n_cells, n_years, draws = 48, 23, 150
        truth = rng.normal(0.1, 1.0, size=(n_cells, n_years))
        pred = 0.7 * truth + rng.normal(0.0, 0.5, size=(n_cells, n_years))

        idx = sd.block_indices(n_years, block_years=3, draws=draws, seed=sd.BOOTSTRAP_SEED)
        w = sd.frequency_weights(idx, n_years)
        np.testing.assert_allclose(w.sum(axis=1), np.ones(draws), atol=1e-15, rtol=0.0)

        r_fast, rm_fast, nr_fast = sd.boot_metrics_weighted(pred, truth, w, chunk=40)

        # Naive explicit indexing reference: pred[:, idx], truth[:, idx].
        p_nav, t_nav = pred[:, idx], truth[:, idx]  # (n_cells, draws, n_years)
        pd_nav = p_nav - p_nav.mean(axis=-1, keepdims=True)
        td_nav = t_nav - t_nav.mean(axis=-1, keepdims=True)
        sp_nav = np.sqrt((pd_nav * pd_nav).mean(axis=-1))
        st_nav = np.sqrt((td_nav * td_nav).mean(axis=-1))
        r_nav = ((pd_nav * td_nav).mean(axis=-1) / (sp_nav * st_nav)).T
        rm_nav = np.sqrt(((p_nav - t_nav) ** 2).mean(axis=-1)).T
        nr_nav = (np.sqrt(((p_nav - t_nav) ** 2).mean(axis=-1)) / st_nav).T

        np.testing.assert_allclose(r_fast, r_nav, atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(rm_fast, rm_nav, atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(nr_fast, nr_nav, atol=1e-11, rtol=0.0)

        for fast_arr, nav_arr in ((r_fast, r_nav), (rm_fast, rm_nav), (nr_fast, nr_nav)):
            ci_fast = np.percentile(fast_arr.mean(axis=1), [2.5, 97.5])
            ci_nav = np.percentile(nav_arr.mean(axis=1), [2.5, 97.5])
            np.testing.assert_allclose(ci_fast, ci_nav, atol=1e-11, rtol=0.0)

    def test_zero_variance_prediction_and_truth(self) -> None:
        np = _require_numpy()
        rng = np.random.RandomState(404)
        truth = rng.normal(0.0, 1.0, size=(12, 16))
        const_pred = np.full_like(truth, 0.3)

        m = sd.cell_metrics(const_pred, truth)
        self.assertTrue(np.all(np.isnan(m["r"])))
        self.assertTrue(np.all(np.isfinite(m["rmse"])))
        self.assertTrue(np.all(np.isfinite(m["nrmse"])))

        idx = sd.block_indices(16, 3, 25, 42)
        w = sd.frequency_weights(idx, 16)
        r_b, rm_b, nr_b = sd.boot_metrics_weighted(const_pred, truth, w)
        self.assertTrue(np.all(np.isnan(r_b)))
        self.assertTrue(np.all(np.isfinite(rm_b)))
        self.assertTrue(np.all(np.isfinite(nr_b)))

        # Zero-variance truth must raise ValueError everywhere.
        bad_truth = truth.copy()
        bad_truth[3, :] = 1.25
        with self.assertRaises(ValueError):
            sd.cell_metrics(const_pred, bad_truth)
        with self.assertRaises(ValueError):
            sd.boot_metrics_weighted(const_pred, bad_truth, w)

        # Reject 1-year (shape[-1] < 2) and 0D inputs in cell_metrics and boot_metrics_weighted.
        with self.assertRaises(ValueError):
            sd.cell_metrics(np.ones((4, 1)), np.zeros((4, 1)))
        with self.assertRaises(ValueError):
            sd.cell_metrics(np.array(1.0), np.array(0.0))
        with self.assertRaises(ValueError):
            sd.boot_metrics_weighted(np.ones((4, 1)), np.zeros((4, 1)), np.ones((5, 1)))
        with self.assertRaises(ValueError):
            sd.boot_metrics_weighted(const_pred, truth, np.ones((5, 8)))

        # Verify numpy integer (numbers.Integral) formats cleanly as integer string in serialize_csv.
        csv_np = sd.serialize_csv(["k", "v"], [[np.int64(7), np.float32(1.5)]])
        self.assertEqual(csv_np.splitlines(), ["k,v", "7,1.5"])

    def test_reference_cross_check_pass_and_reject(self) -> None:
        np = _require_numpy()
        rng = np.random.RandomState(505)
        shape = (22, 12, 8)
        computed = {
            "truth": rng.normal(size=shape).astype(np.float32),
            "full": rng.normal(size=shape).astype(np.float32),
            "decoupled": rng.normal(size=shape).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                sd.verify_reference(ref_dir, "dev", computed)

            np.savez(
                ref_dir / "dev.npz",
                truth=computed["truth"],
                xro=computed["full"],
                decoupled=computed["decoupled"],
            )
            sd.verify_reference(ref_dir, "dev", computed)

            # Broadcast-compatible mismatched computed shape must raise ValueError explicitly.
            bad_comp = dict(computed, full=np.zeros((1, 1, 8), dtype=np.float32))
            with self.assertRaises(ValueError):
                sd.verify_reference(ref_dir, "dev", bad_comp)

            # Perturb each required key beyond tolerance -> ValueError.
            for ref_key, delta in (("truth", 2e-6), ("xro", 2e-5), ("decoupled", 2e-5)):
                payload = {
                    "truth": computed["truth"].copy(),
                    "xro": computed["full"].copy(),
                    "decoupled": computed["decoupled"].copy(),
                }
                payload[ref_key][0, 0, 0] += delta
                np.savez(ref_dir / "dev.npz", **payload)
                with self.assertRaises(ValueError, msg=f"Should reject {ref_key} drift"):
                    sd.verify_reference(ref_dir, "dev", computed)

            # Missing required key -> ValueError.
            for missing_key in ("truth", "xro", "decoupled"):
                payload = {
                    "truth": computed["truth"],
                    "xro": computed["full"],
                    "decoupled": computed["decoupled"],
                }
                del payload[missing_key]
                np.savez(ref_dir / "dev.npz", **payload)
                with self.assertRaises(ValueError, msg=f"Should reject missing {missing_key}"):
                    sd.verify_reference(ref_dir, "dev", computed)


class TestEndToEndSyntheticDiagnostics(unittest.TestCase):
    """NumPy + SciPy end-to-end synthetic run_diagnostics causality and schema tests."""

    def test_end_to_end_causality_outputs_and_no_overwrite(self) -> None:
        np = _require_numpy()
        _require_scipy()
        import models.recharge as mr
        from validation import audit_recharge as ar

        soda_n, soda_dev_stop, soda_eval_first = 48, 36, 39
        godas_n, godas_eval_first = 14, 2
        dev_months = 12 * soda_dev_stop + 24  # 456
        full_months = 12 * soda_n + 24        # 600

        soda_states = _make_coupled_series(np, full_months, seed=601)[None, :, :]
        soda_labels = _labels_from_states(np, soda_states, soda_n)
        godas_states = _make_coupled_series(np, 12 * godas_n + 24, seed=602)[None, :, :]
        godas_labels = _labels_from_states(np, godas_states, godas_n)

        # Causal violation check on hindcast_split directly (first=37 -> origin_min=446 < 456).
        dev_coeff_ref = mr.fit_operator(soda_states[0, :dev_months], variant="xro")
        with self.assertRaises(ValueError):
            sd.hindcast_split(dev_coeff_ref, soda_states, soda_labels, 37, soda_n, min_origin=dev_months)

        # Build matching synthetic reference NPZs via audit_recharge.
        dev_ref = ar.hindcast_window(
            ar.fit_four_operators(soda_states[0, :dev_months]),
            soda_states, soda_labels, soda_eval_first, soda_n, min_origin=dev_months,
        )
        godas_ref = ar.hindcast_window(
            ar.fit_four_operators(soda_states[0]),
            godas_states, godas_labels, godas_eval_first, godas_n,
        )

        events: List[str] = []

        def fake_loader(_data_dir: Path, source: str) -> Tuple[Any, Any, Any]:
            events.append(f"load:{source}")
            if source == "SODA":
                return None, soda_labels, soda_states
            if source == "GODAS":
                return None, godas_labels, godas_states
            raise ValueError(f"Unexpected source {source}")

        real_fit = mr.fit_operator

        def traced_fit(series: Any, variant: str = "xro") -> Any:
            events.append(f"fit:{int(np.asarray(series).shape[0])}:{variant}")
            return real_fit(series, variant=variant)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir = root / "ref-xro"
            ref_dir.mkdir()
            np.savez(ref_dir / "dev.npz", **{k: dev_ref[k] for k in ("truth", "xro", "decoupled")})
            np.savez(ref_dir / "godas.npz", **{k: godas_ref[k] for k in ("truth", "xro", "decoupled")})

            out_dir = root / "calendar-mech-v1"
            with mock.patch.object(mr, "fit_operator", side_effect=traced_fit):
                sd.run_diagnostics(
                    root, ref_dir, out_dir,
                    draws=60, seed=sd.BOOTSTRAP_SEED, block_years=3,
                    soda_dev_stop=soda_dev_stop, soda_eval_first=soda_eval_first,
                    godas_eval_first=godas_eval_first, load_source_fn=fake_loader,
                )

            # Strict causality order: load SODA -> fit dev -> fit full -> ONLY THEN load GODAS.
            self.assertEqual(events, ["load:SODA", "fit:456:xro", "fit:600:xro", "load:GODAS"])
            self.assertTrue(out_dir.is_dir())
            self.assertFalse(out_dir.with_name(out_dir.name + ".partial").exists())

            # Check both NPZs.
            for fname, n_yr in (("dev.npz", soda_n - soda_eval_first), ("godas.npz", godas_n - godas_eval_first)):
                with np.load(str(out_dir / fname), allow_pickle=False) as npz:
                    self.assertEqual(set(npz.files), set(sd.NPZ_KEYS))
                    for key in sd.NPZ_KEYS:
                        self.assertEqual(npz[key].shape, (22, 12, n_yr), msg=f"{fname}/{key}")
                        self.assertEqual(npz[key].dtype, np.float32, msg=f"{fname}/{key}")
                        self.assertTrue(np.all(np.isfinite(npz[key])), msg=f"{fname}/{key}")

            # Check all 4 CSVs: headers, row counts, LF endings, sens_* blank on non-full rows.
            expected_csvs = (
                ("cell_metrics.csv", sd.CELL_METRICS_HEADER, 2 * 22 * 12 * 7),
                ("band_summary.csv", sd.BAND_SUMMARY_HEADER, 2 * 6 * 25 * 7),
                ("spring_barrier.csv", sd.SPRING_BARRIER_HEADER, 2 * 7 * 9),
                ("band_pairs.csv", sd.BAND_PAIRS_HEADER, 2 * 6 * 6),
            )
            sens_cols = ("sens_T_signed", "sens_T_abs", "sens_H_signed", "sens_H_abs")
            for fname, exp_header, exp_count in expected_csvs:
                raw_bytes = (out_dir / fname).read_bytes()
                self.assertNotIn(b"\r", raw_bytes, msg=fname)
                with (out_dir / fname).open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.reader(fh)
                    header = tuple(next(reader))
                    body = list(reader)
                self.assertEqual(header, exp_header, msg=fname)
                self.assertEqual(len(body), exp_count, msg=fname)
                dict_rows = [dict(zip(header, r)) for r in body]
                if fname in ("cell_metrics.csv", "band_summary.csv"):
                    for row in dict_rows:
                        if row["variant"] == "full":
                            for sc in sens_cols:
                                self.assertTrue(math.isfinite(float(row[sc])), msg=f"{fname}/{sc}")
                            self.assertAlmostEqual(float(row["delta_r"]), 0.0, places=12)
                            self.assertAlmostEqual(float(row["delta_rmse"]), 0.0, places=12)
                            self.assertAlmostEqual(float(row["delta_nrmse"]), 0.0, places=12)
                        else:
                            for sc in sens_cols:
                                self.assertEqual(row[sc], "", msg=f"{fname}/{row['variant']}/{sc}")
                elif fname == "spring_barrier.csv":
                    rows_29 = [r for r in dict_rows if r["lead_scope"] == "2-9"]
                    self.assertEqual(len(rows_29), 14)
                    for r in rows_29:
                        self.assertEqual(int(r["n_leads"]), 8)
                        per_lead = [
                            x for x in dict_rows
                            if x["split"] == r["split"] and x["variant"] == r["variant"] and x["lead_scope"] != "2-9"
                        ]
                        self.assertEqual(len(per_lead), 8)
                        self.assertAlmostEqual(
                            float(r["diff_r"]),
                            sum(float(x["diff_r"]) for x in per_lead) / 8.0,
                            places=12,
                        )
                        if r["variant"] == "full":
                            self.assertAlmostEqual(float(r["vs_full_diff_r"]), 0.0, places=12)
                elif fname == "band_pairs.csv":
                    self.assertEqual({r["ref_variant"] for r in dict_rows}, {"full"})
                    self.assertEqual({r["variant"] for r in dict_rows}, set(sd.NON_FULL_VARIANTS))
                    for r in dict_rows:
                        self.assertLessEqual(float(r["delta_r_low"]), float(r["delta_r_high"]))
                        self.assertLessEqual(float(r["delta_rmse_low"]), float(r["delta_rmse_high"]))
                        self.assertLessEqual(float(r["delta_nrmse_low"]), float(r["delta_nrmse_high"]))

            # Refuses to overwrite existing --out.
            with self.assertRaises(FileExistsError):
                sd.run_diagnostics(
                    root, ref_dir, out_dir,
                    draws=20, seed=sd.BOOTSTRAP_SEED, block_years=3,
                    soda_dev_stop=soda_dev_stop, soda_eval_first=soda_eval_first,
                    godas_eval_first=godas_eval_first, load_source_fn=fake_loader,
                )


if __name__ == "__main__":
    unittest.main()
