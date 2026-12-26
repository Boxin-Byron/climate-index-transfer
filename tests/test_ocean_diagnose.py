"""Unit and end-to-end tests for ocean.diagnose using synthetic data only."""

import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    from ocean import diagnose
except ImportError:
    np = None  # type: ignore[assignment]
    diagnose = None  # type: ignore[assignment]


_SKIP_REASON = "numpy is required for ocean.diagnose tests"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _build_synthetic_run(
    root: Path,
    include_s: bool = False,
    write_selection: bool = True,
    static_required: Optional[bool] = None,
    seed_offset: int = 0,
    uppercase_sha: bool = False,
    base_eval_noise: float = 0.0,
) -> Dict[str, Any]:
    """Create a complete, valid synthetic run directory under root."""
    rng = np.random.default_rng(12345 + seed_offset)
    shape = (34, 12, 22)

    neural_models: Tuple[str, ...] = (
        ("A", "B", "C", "Hu", "S") if include_s else ("A", "B", "C", "Hu")
    )

    s0 = rng.normal(0.0, 1.0, size=shape).astype(np.float64)
    eps_h = rng.normal(0.0, 0.8, size=shape).astype(np.float64)
    h = 0.6 * s0 + eps_h
    eps_t = rng.normal(0.0, 0.7, size=shape).astype(np.float64)
    truth = 0.5 * s0 + 0.4 * eps_h + eps_t
    ham = 0.45 * truth + rng.normal(0.0, 0.5, size=shape).astype(np.float64)

    eval_dict: Dict[str, np.ndarray] = {
        "truth": truth.astype(np.float32),
        "Ham": ham.astype(np.float32),
    }

    phys_dir = root / "physical"
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    phys_data: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}

    for m_idx, model in enumerate(neural_models):
        m_dir = phys_dir / model
        m_dir.mkdir(parents=True, exist_ok=True)
        seed_bases: List[np.ndarray] = []
        phys_data[model] = {}

        for s_idx, seed in enumerate(diagnose.SEEDS):
            scale = 0.7 + 0.03 * m_idx
            base = (
                scale * truth
                + rng.normal(0.0, 0.35, size=shape)
            ).astype(np.float32)

            heat_delta = (0.12 + 0.02 * m_idx) + rng.normal(0.0, 0.02, size=shape)
            tilt_delta = (-0.08 + 0.01 * m_idx) + rng.normal(0.0, 0.02, size=shape)

            heat_plus = (base.astype(np.float64) + 0.5 * heat_delta).astype(np.float32)
            heat_minus = (base.astype(np.float64) - 0.5 * heat_delta).astype(np.float32)
            tilt_plus = (base.astype(np.float64) + 0.5 * tilt_delta).astype(np.float32)
            tilt_minus = (base.astype(np.float64) - 0.5 * tilt_delta).astype(np.float32)

            indian = (
                base.astype(np.float64) + rng.normal(0.0, 0.2, size=shape)
            ).astype(np.float32)
            atlantic = (
                base.astype(np.float64) + rng.normal(0.0, 0.15, size=shape)
            ).astype(np.float32)

            arrays = {
                "truth": truth.astype(np.float32),
                "base": base,
                "S0": s0.astype(np.float32),
                "H": h.astype(np.float32),
                "heat_plus": heat_plus,
                "heat_minus": heat_minus,
                "tilt_plus": tilt_plus,
                "tilt_minus": tilt_minus,
                "indian": indian,
                "atlantic": atlantic,
            }
            phys_data[model][seed] = arrays

            npz_path = m_dir / ("%d.npz" % seed)
            np.savez(npz_path, **arrays)
            digest = _sha256_file(npz_path)
            if uppercase_sha:
                digest = digest.upper()
            meta = {"model": model, "seed": seed, "sha256": digest}
            (m_dir / ("%d.json" % seed)).write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )

            eval_base = base.astype(np.float64)
            if base_eval_noise != 0.0 and m_idx == 0 and s_idx == 0:
                eval_base = eval_base.copy()
                eval_base[0, 0, 0] += base_eval_noise
            seed_bases.append(eval_base.astype(np.float32))

        eval_dict[model] = np.stack(seed_bases, axis=0)

    np.savez(eval_dir / "predictions.npz", **eval_dict)

    if write_selection:
        req_flag = include_s if static_required is None else static_required
        (root / "selection.json").write_text(
            json.dumps({"primary": "B", "static_required": req_flag}, indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "neural_models": neural_models,
        "all_models": neural_models + (diagnose.BENCHMARK_MODEL,),
        "truth": truth.astype(np.float32).astype(np.float64),
        "S0": s0.astype(np.float32).astype(np.float64),
        "H": h.astype(np.float32).astype(np.float64),
        "Ham": ham.astype(np.float32).astype(np.float64),
        "phys": phys_data,
    }


def _rewrite_seed_npz(npz_path: Path, arrays: Dict[str, Any]) -> None:
    """Overwrite a physical seed npz and update its companion json sha256."""
    np.savez(npz_path, **arrays)
    json_path = npz_path.with_suffix(".json")
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    meta["sha256"] = _sha256_file(npz_path)
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _read_csv_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def _ols_partial_corr_reference(
    h_vec: Any,
    y_vec: Any,
    s_vec: Any,
) -> float:
    """Reference partial correlation via pre-centered OLS residualization."""
    h64 = np.asarray(h_vec, dtype=np.float64)
    y64 = np.asarray(y_vec, dtype=np.float64)
    s64 = np.asarray(s_vec, dtype=np.float64)

    # Center twice before OLS: uncentered design [1, s0] with a huge constant
    # offset has condition number ~ mean(s0)^2 / std(s0) (~4e10 on col 3) and
    # loses precision in h - design @ beta_h across LAPACK/BLAS builds. The
    # first subtraction is exact for offset-dominated data by Sterbenz's Lemma;
    # the second removes the tiny float64 rounding residual of np.mean().
    hc = h64 - np.mean(h64)
    hc = hc - np.mean(hc)
    yc = y64 - np.mean(y64)
    yc = yc - np.mean(yc)
    sc = s64 - np.mean(s64)
    sc = sc - np.mean(sc)

    design = np.column_stack([np.ones_like(sc), sc])
    beta_h, _, _, _ = np.linalg.lstsq(design, hc, rcond=None)
    beta_y, _, _, _ = np.linalg.lstsq(design, yc, rcond=None)
    res_h = hc - design @ beta_h
    res_y = yc - design @ beta_y
    return float(np.corrcoef(res_h, res_y)[0, 1])


@unittest.skipIf(np is None or diagnose is None, _SKIP_REASON)
class TestPartialCorrelation(unittest.TestCase):
    """Verify weighted_partial_corr against OLS residualization and degenerate edge cases."""

    def test_confounding_sign_flip_matches_lstsq(self) -> None:
        rng = np.random.default_rng(101)
        n_years = 34
        s0 = rng.normal(0.0, 1.0, size=(n_years, 4))
        eps_h = rng.normal(0.0, 0.5, size=(n_years, 4))
        eps_y = rng.normal(0.0, 0.25, size=(n_years, 4))
        h = 2.0 * s0 + eps_h
        y = 2.0 * s0 - 0.9 * eps_h + eps_y

        # Add a large offset on column 3 to verify offset-cancellation protection.
        # Adding 1e6/5e5/2e5 truncates the O(1) input anomalies at ~1 ulp (<=1.2e-10)
        # before either routine runs; on the shared post-offset float64 arrays,
        # pre-centered weighted_partial_corr and double-centered OLS both avoid the
        # kappa ~ 4e10 uncentered [1, s0] conditioning error (~5.2e-12 drift seen
        # on NumPy 2.2/2.3) and agree within 12 decimal places.
        h[:, 3] += 1e6
        y[:, 3] -= 5e5
        s0[:, 3] += 2e5

        w = np.ones((1, n_years), dtype=np.float64)
        raw_r = diagnose.weighted_pearson_r(w, h, y)[0]
        part_r = diagnose.weighted_partial_corr(w, h, y, s0)[0]

        for col in range(4):
            self.assertGreater(raw_r[col], 0.5)
            self.assertLess(part_r[col], -0.5)
            ref = _ols_partial_corr_reference(h[:, col], y[:, col], s0[:, col])
            self.assertAlmostEqual(part_r[col], ref, places=12)

    def test_orthogonal_residuals_give_zero(self) -> None:
        rng = np.random.default_rng(202)
        n_years = 34
        # Build 3 mutually orthogonal zero-mean vectors via QR decomposition.
        q, _ = np.linalg.qr(rng.normal(size=(n_years, 4)))
        # Remove mean by projecting orthogonal to the ones vector.
        ones = np.ones((n_years, 1))
        basis, _ = np.linalg.qr(np.hstack([ones, q[:, :3]]))
        s0 = basis[:, 1:2] * 3.0
        eh = basis[:, 2:3] * 2.0
        ey = basis[:, 3:4] * 2.0

        h = 1.5 + 1.2 * s0 + eh
        y = -0.7 + 1.4 * s0 + ey

        w = np.ones((1, n_years), dtype=np.float64)
        raw_r = diagnose.weighted_pearson_r(w, h, y)[0, 0]
        part_r = diagnose.weighted_partial_corr(w, h, y, s0)[0, 0]
        self.assertGreater(raw_r, 0.5)
        self.assertAlmostEqual(part_r, 0.0, places=12)

    def test_constant_s0_reduces_to_pearson_r(self) -> None:
        rng = np.random.default_rng(303)
        n_years = 34
        h = rng.normal(0.0, 1.0, size=(n_years, 2))
        y = 0.6 * h + rng.normal(0.0, 0.7, size=(n_years, 2))
        s0 = np.column_stack([np.zeros(n_years), np.full(n_years, 4.25)])

        w = np.ones((1, n_years), dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            part_r = diagnose.weighted_partial_corr(w, h, y, s0)[0]
            pear_r = diagnose.weighted_pearson_r(w, h, y)[0]

        runtime_warnings = [x for x in caught if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(runtime_warnings, [])
        np.testing.assert_allclose(part_r, pear_r, rtol=0.0, atol=1e-12)

    def test_degenerate_and_collinear_cases_return_nan_without_warnings(self) -> None:
        rng = np.random.default_rng(404)
        n_years = 34
        s_var = rng.normal(0.0, 1.0, size=n_years)
        h_var = rng.normal(0.0, 1.0, size=n_years)
        y_var = rng.normal(0.0, 1.0, size=n_years)

        # Columns:
        # 0: constant H=0
        # 1: constant H=3.5
        # 2: constant Y=-2.0
        # 3: near-constant H (1e-12 noise)
        # 4: near-constant Y relative to large offset (1e6 + 1e-6 noise)
        # 5: exact linear Y = 1.2 - 3.4 * S0
        # 6: exact linear H = -0.5 + 2.1 * S0
        # 7: non-finite S0
        h_mat = np.column_stack([
            np.zeros(n_years),
            np.full(n_years, 3.5),
            h_var,
            1e-12 * h_var,
            h_var,
            h_var,
            -0.5 + 2.1 * s_var,
            h_var,
        ])
        y_mat = np.column_stack([
            y_var,
            y_var,
            np.full(n_years, -2.0),
            y_var,
            1e6 + 1e-6 * y_var,
            1.2 - 3.4 * s_var,
            y_var,
            y_var,
        ])
        s_nan = s_var.copy()
        s_nan[5] = np.nan
        s_mat = np.column_stack([
            s_var,
            s_var,
            s_var,
            s_var,
            s_var,
            s_var,
            s_var,
            s_nan,
        ])

        w = np.ones((1, n_years), dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            part_r = diagnose.weighted_partial_corr(w, h_mat, y_mat, s_mat)[0]
            pear_r = diagnose.weighted_pearson_r(
                w, h_mat[:, :5], y_mat[:, :5]
            )[0]

        runtime_warnings = [x for x in caught if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(runtime_warnings, [])
        self.assertTrue(np.all(np.isnan(part_r)), msg="Expected all NaN, got %r" % (part_r,))
        self.assertTrue(np.all(np.isnan(pear_r)), msg="Expected all NaN, got %r" % (pear_r,))

    def test_large_spike_zero_subset_cancellation_detected(self) -> None:
        rng = np.random.default_rng(505)
        n_years = 34
        base_h = rng.normal(0.0, 1.0, size=(n_years, 2))
        base_y = 0.65 * base_h + rng.normal(0.0, 0.7, size=(n_years, 2))
        base_s = rng.normal(0.0, 1.0, size=(n_years, 2))

        spike = np.zeros((n_years, 2), dtype=np.float64)
        spike[0, 0] = 100.0
        spike[0, 1] = 1e6

        # Build varied non-uniform integer multiplicity rows summing to 34:
        # rows 0..3 omit year 0 (sampling only the 0.0 entries of spike),
        # plus real circular block draws that omit year 0.
        manual_rows = np.zeros((4, n_years), dtype=np.float64)
        manual_rows[0, 1:34] = 1.0
        manual_rows[0, 1] = 2.0
        manual_rows[1, [2, 5, 11, 17, 23, 29]] = [7.0, 5.0, 6.0, 4.0, 8.0, 4.0]
        manual_rows[2, [1, 3, 4, 33]] = [10.0, 9.0, 8.0, 7.0]
        manual_rows[3, [15, 16, 17]] = [11.0, 12.0, 11.0]

        cb_idx = diagnose.circular_block_indices(
            n_draws=60, n_years=n_years, block_len=3, seed=20261226
        )
        cb_omit = cb_idx[~np.any(cb_idx == 0, axis=1)][:8]
        self.assertGreater(cb_omit.shape[0], 0)
        cb_weights = diagnose.multiplicity_matrix(cb_omit, n_years=n_years)
        w_omit = np.vstack([manual_rows, cb_weights])
        np.testing.assert_array_equal(w_omit.sum(axis=1), np.full(w_omit.shape[0], 34.0))
        np.testing.assert_array_equal(w_omit[:, 0], np.zeros(w_omit.shape[0]))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Spiked H -> NaN for both partial and Pearson r
            r_h_part = diagnose.weighted_partial_corr(w_omit, spike, base_y, base_s)
            r_h_pear = diagnose.weighted_pearson_r(w_omit, spike, base_y)
            # Spiked Y -> NaN for both partial and Pearson r
            r_y_part = diagnose.weighted_partial_corr(w_omit, base_h, spike, base_s)
            r_y_pear = diagnose.weighted_pearson_r(w_omit, base_h, spike)
            # Spiked S0 -> constant S0 on sampled subset => reduces to Pearson r(H, Y)
            r_s_part = diagnose.weighted_partial_corr(w_omit, base_h, base_y, spike)
            r_hy_pear = diagnose.weighted_pearson_r(w_omit, base_h, base_y)

        runtime_warnings = [x for x in caught if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(runtime_warnings, [])
        self.assertTrue(np.all(np.isnan(r_h_part)))
        self.assertTrue(np.all(np.isnan(r_h_pear)))
        self.assertTrue(np.all(np.isnan(r_y_part)))
        self.assertTrue(np.all(np.isnan(r_y_pear)))
        np.testing.assert_allclose(r_s_part, r_hy_pear, rtol=0.0, atol=1e-12)


@unittest.skipIf(np is None or diagnose is None, _SKIP_REASON)
class TestGainsAndAggregation(unittest.TestCase):
    """Verify gain signs, magnitudes, band aggregation, and strict NaN propagation."""

    def test_gain_signs_magnitudes_and_all_six_bands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out = Path(tmp) / "out"
            _build_synthetic_run(root, include_s=False, write_selection=True)

            # Set exact per-(year, season, lead) gains on model A across all 5 seeds:
            # heat_gain = +1.0 for leads 2..12 (idx 0..10), -2.0 for leads 13..23 (idx 11..21)
            # plus a zero-sum year modulation so averaging over years first cancels it.
            year_mod = np.linspace(-0.5, 0.5, 34)[:, None, None]
            lead_heat = np.where(np.arange(22) < 11, 1.0, -2.0)[None, None, :]
            season_tilt = np.linspace(-1.1, 1.1, 12)[None, :, None]
            lead_tilt = (np.arange(22) - 10.5)[None, None, :] * 0.1
            expected_heat_cube = np.broadcast_to(lead_heat + year_mod, (34, 12, 22))
            expected_tilt_cube = np.broadcast_to(season_tilt + lead_tilt, (34, 12, 22))

            for seed in diagnose.SEEDS:
                npz_path = root / "physical" / "A" / ("%d.npz" % seed)
                with np.load(npz_path, allow_pickle=False) as loaded:
                    arrays = {k: loaded[k] for k in loaded.files}
                base = arrays["base"].astype(np.float64)
                arrays["heat_plus"] = (base + 0.2 * expected_heat_cube).astype(np.float32)
                arrays["heat_minus"] = (base - 0.2 * expected_heat_cube).astype(np.float32)
                arrays["tilt_plus"] = (base + 0.2 * expected_tilt_cube).astype(np.float32)
                arrays["tilt_minus"] = (base - 0.2 * expected_tilt_cube).astype(np.float32)
                _rewrite_seed_npz(npz_path, arrays)

            diagnose.diagnose_run(root, out, n_draws=10, batch_size=5)

            _, band_rows = _read_csv_rows(out / "bands.csv")
            a_bands = {row["band"]: row for row in band_rows if row["model"] == "A"}

            # Compute exact expected heat/tilt gain per band from float32-quantized inputs
            heat_cell_expected = np.mean(expected_heat_cube, axis=0)
            tilt_cell_expected = np.mean(expected_tilt_cube, axis=0)

            for band_name, (lo_idx, hi_idx) in diagnose.BANDS:
                exp_h = float(np.mean(heat_cell_expected[:, lo_idx:hi_idx]))
                exp_t = float(np.mean(tilt_cell_expected[:, lo_idx:hi_idx]))
                self.assertAlmostEqual(
                    float(a_bands[band_name]["heat_gain"]), exp_h, places=5
                )
                self.assertAlmostEqual(
                    float(a_bands[band_name]["tilt_gain"]), exp_t, places=5
                )

            # Check signs explicitly: band 2-6 positive, band 13-23 negative for heat_gain
            self.assertAlmostEqual(float(a_bands["2-6"]["heat_gain"]), 1.0, places=5)
            self.assertAlmostEqual(float(a_bands["7-12"]["heat_gain"]), 1.0, places=5)
            self.assertAlmostEqual(float(a_bands["13-18"]["heat_gain"]), -2.0, places=5)
            self.assertAlmostEqual(float(a_bands["19-23"]["heat_gain"]), -2.0, places=5)
            self.assertAlmostEqual(float(a_bands["13-23"]["heat_gain"]), -2.0, places=5)
            self.assertAlmostEqual(float(a_bands["2-23"]["heat_gain"]), -0.5, places=5)

    def test_nan_cell_propagates_strictly_not_nanmean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out = Path(tmp) / "out"
            _build_synthetic_run(root, include_s=False, write_selection=True)

            # Make H constant in exactly one cell: season 0, lead index 0 (lead 2).
            for model in ("A", "B", "C", "Hu"):
                for seed in diagnose.SEEDS:
                    npz_path = root / "physical" / model / ("%d.npz" % seed)
                    with np.load(npz_path, allow_pickle=False) as loaded:
                        arrays = {k: loaded[k].copy() for k in loaded.files}
                    arrays["H"][:, 0, 0] = 1.0
                    _rewrite_seed_npz(npz_path, arrays)

            summary = diagnose.diagnose_run(root, out, n_draws=10, batch_size=5)

            _, leads_rows = _read_csv_rows(out / "leads.csv")
            a_leads = {int(r["lead"]): r for r in leads_rows if r["model"] == "A"}
            self.assertEqual(a_leads[2]["partial_obs"], "")
            self.assertEqual(a_leads[2]["partial_pred"], "")
            self.assertNotEqual(a_leads[3]["partial_obs"], "")

            _, band_rows = _read_csv_rows(out / "bands.csv")
            a_bands = {r["band"]: r for r in band_rows if r["model"] == "A"}
            self.assertEqual(a_bands["2-23"]["partial_obs"], "")
            self.assertEqual(a_bands["2-6"]["partial_obs"], "")
            self.assertNotEqual(a_bands["7-12"]["partial_obs"], "")
            self.assertEqual(summary["undefined_counts"]["cells"]["A"]["partial_obs"], 1)


@unittest.skipIf(np is None or diagnose is None, _SKIP_REASON)
class TestRegionalEffectsAndEnsembleFirst(unittest.TestCase):
    """Verify regional counterfactual signs and ensemble-first nonlinearity."""

    def test_regional_effect_signs_and_ensemble_first_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out = Path(tmp) / "out"
            _build_synthetic_run(root, include_s=False, write_selection=True)

            with np.load(root / "eval" / "predictions.npz", allow_pickle=False) as ev:
                eval_arrays = {k: ev[k].copy() for k in ev.files}
            truth = eval_arrays["truth"].astype(np.float64)

            rng = np.random.default_rng(777)
            cancel_pattern = rng.normal(0.0, 1.5, size=truth.shape)
            seed_multipliers = (-2.0, -1.0, 0.0, 1.0, 2.0)  # exact sum == 0

            # Model A: 5 seeds whose individual errors cancel on average!
            # Ensemble base == truth (r=1, rmse=0).
            # Ensemble indian == truth + 0.8 * noise (degraded: dr < 0, drmse > 0).
            # Ensemble atlantic == base (unchanged: dr == 0, drmse == 0).
            degrade_noise = rng.normal(0.0, 0.8, size=truth.shape)

            # Model B: base has moderate error; atlantic is closer to truth (improved: dr > 0, drmse < 0).
            base_b_err = rng.normal(0.0, 0.9, size=truth.shape)

            eval_a_seeds = []
            eval_b_seeds = []

            for s_idx, seed in enumerate(diagnose.SEEDS):
                mult = seed_multipliers[s_idx]

                # Update Model A
                npz_a = root / "physical" / "A" / ("%d.npz" % seed)
                with np.load(npz_a, allow_pickle=False) as loaded:
                    arr_a = {k: loaded[k].copy() for k in loaded.files}
                base_a = (truth + mult * cancel_pattern).astype(np.float64)
                arr_a["base"] = base_a
                arr_a["indian"] = base_a + degrade_noise
                arr_a["atlantic"] = base_a.copy()
                _rewrite_seed_npz(npz_a, arr_a)
                eval_a_seeds.append(base_a)

                # Update Model B
                npz_b = root / "physical" / "B" / ("%d.npz" % seed)
                with np.load(npz_b, allow_pickle=False) as loaded:
                    arr_b = {k: loaded[k].copy() for k in loaded.files}
                base_b = (truth + base_b_err + mult * cancel_pattern).astype(np.float64)
                arr_b["base"] = base_b
                arr_b["indian"] = base_b + degrade_noise
                arr_b["atlantic"] = (truth + 0.2 * base_b_err + mult * cancel_pattern).astype(np.float64)
                _rewrite_seed_npz(npz_b, arr_b)
                eval_b_seeds.append(base_b)

            eval_arrays["A"] = np.stack(eval_a_seeds, axis=0)
            eval_arrays["B"] = np.stack(eval_b_seeds, axis=0)
            np.savez(root / "eval" / "predictions.npz", **eval_arrays)

            diagnose.diagnose_run(root, out, n_draws=10, batch_size=5)

            _, band_rows = _read_csv_rows(out / "bands.csv")
            a_global = [r for r in band_rows if r["model"] == "A" and r["band"] == "2-23"][0]
            b_global = [r for r in band_rows if r["model"] == "B" and r["band"] == "2-23"][0]

            # Model A: degraded indian -> dr < 0, drmse > 0; unchanged atlantic -> 0.0
            self.assertLess(float(a_global["indian_dr"]), -0.1)
            self.assertGreater(float(a_global["indian_drmse"]), 0.5)
            self.assertAlmostEqual(float(a_global["atlantic_dr"]), 0.0, places=12)
            self.assertAlmostEqual(float(a_global["atlantic_drmse"]), 0.0, places=12)

            # Verify ensemble-first exactness on Model A:
            # base_ens == truth => rmse(base_ens, truth) == 0, so indian_drmse == mean(rmse(indian_ens, truth))
            # (whereas seed-first rmse would be >> 1.0 and give a totally different indian_drmse!)
            expected_indian_rmse = float(
                np.mean(np.sqrt(np.mean(degrade_noise * degrade_noise, axis=0)))
            )
            self.assertAlmostEqual(
                float(a_global["indian_drmse"]), expected_indian_rmse, places=12
            )

            # Model A r and rmse in seasons.csv confirm perfect ensemble-first skill
            _, season_rows = _read_csv_rows(out / "seasons.csv")
            a_s0 = [
                r for r in season_rows
                if r["model"] == "A" and r["band"] == "2-23" and r["season"] == "1"
            ][0]
            self.assertAlmostEqual(float(a_s0["r"]), 1.0, places=12)
            self.assertAlmostEqual(float(a_s0["rmse"]), 0.0, places=12)

            # Model B: improved atlantic -> dr > 0, drmse < 0
            self.assertGreater(float(b_global["atlantic_dr"]), 0.05)
            self.assertLess(float(b_global["atlantic_drmse"]), -0.3)


@unittest.skipIf(np is None or diagnose is None, _SKIP_REASON)
class TestBootstrap(unittest.TestCase):
    """Verify exact circular block indexing, brute-force equivalence, batch invariance, and undefined counts."""

    def test_circular_block_indices_and_multiplicity(self) -> None:
        n_draws = 200
        idx = diagnose.circular_block_indices(
            n_draws=n_draws, n_years=34, block_len=3, seed=20261226
        )
        self.assertEqual(idx.shape, (n_draws, 34))
        self.assertEqual(idx.dtype, np.int64)

        # Independently reproduce exact spec
        rng = np.random.default_rng(20261226)
        starts = rng.integers(0, 34, size=(n_draws, 12))
        expected = np.empty((n_draws, 34), dtype=np.int64)
        for d in range(n_draws):
            seq: List[int] = []
            for s in starts[d]:
                seq.extend([int(s % 34), int((s + 1) % 34), int((s + 2) % 34)])
            expected[d] = seq[:34]

        np.testing.assert_array_equal(idx, expected)

        # Verify circular wrap-around occurred in drawn starts (e.g. 32->32,33,0 or 33->33,0,1)
        wrap_hits = np.where((starts[:, :11] == 32) | (starts[:, :11] == 33))
        self.assertGreater(len(wrap_hits[0]), 0)
        d0 = int(wrap_hits[0][0])
        b0 = int(wrap_hits[1][0])
        s0 = int(starts[d0, b0])
        np.testing.assert_array_equal(
            idx[d0, b0 * 3 : b0 * 3 + 3],
            np.array([s0, (s0 + 1) % 34, (s0 + 2) % 34], dtype=np.int64),
        )

        # Verify multiplicity matrix row sums == 34 and exact counts
        w = diagnose.multiplicity_matrix(idx, n_years=34)
        self.assertEqual(w.shape, (n_draws, 34))
        self.assertEqual(w.dtype, np.float64)
        np.testing.assert_array_equal(w.sum(axis=1), np.full(n_draws, 34.0))
        for d in range(5):
            for y in range(34):
                self.assertEqual(w[d, y], float(np.sum(idx[d] == y)))

    def test_bootstrap_matches_bruteforce_and_is_batch_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out_b7 = Path(tmp) / "out_b7"
            out_b2 = Path(tmp) / "out_b2"
            fixture = _build_synthetic_run(root, include_s=False, write_selection=True)

            n_draws = 15
            diagnose.diagnose_run(root, out_b7, n_draws=n_draws, batch_size=7)
            diagnose.diagnose_run(root, out_b2, n_draws=n_draws, batch_size=2)

            _, rows_b7 = _read_csv_rows(out_b7 / "bands.csv")
            _, rows_b2 = _read_csv_rows(out_b2 / "bands.csv")

            # Batch-size invariance across all rows and columns
            self.assertEqual(len(rows_b7), len(rows_b2))
            for r7, r2 in zip(rows_b7, rows_b2):
                self.assertEqual(r7["model"], r2["model"])
                self.assertEqual(r7["band"], r2["band"])
                for key in r7:
                    if key in ("model", "band"):
                        continue
                    if r7[key] == "":
                        self.assertEqual(r2[key], "")
                    elif key.endswith("_undefined"):
                        self.assertEqual(r7[key], r2[key])
                    else:
                        self.assertAlmostEqual(float(r7[key]), float(r2[key]), places=12)

            # Brute-force recomputation for model A across all 6 bands and all 8 metrics
            indices = diagnose.circular_block_indices(
                n_draws=n_draws, n_years=34, block_len=3, seed=20261226
            )
            truth = fixture["truth"]
            h = fixture["H"]
            s0 = fixture["S0"]
            ens_a = {
                k: np.mean(
                    [fixture["phys"]["A"][seed][k].astype(np.float64) for seed in diagnose.SEEDS],
                    axis=0,
                )
                for k in diagnose.ENSEMBLE_KEYS
            }
            heat_samp = (ens_a["heat_plus"] - ens_a["heat_minus"]) / 0.4
            tilt_samp = (ens_a["tilt_plus"] - ens_a["tilt_minus"]) / 0.4

            bf: Dict[str, np.ndarray] = {
                m: np.empty((n_draws, len(diagnose.BANDS)), dtype=np.float64)
                for m in diagnose.METRIC_COLUMNS
            }

            for d in range(n_draws):
                sel = indices[d]
                p_obs_c = np.empty((12, 22), dtype=np.float64)
                p_pred_c = np.empty((12, 22), dtype=np.float64)
                hg_c = np.mean(heat_samp[sel], axis=0)
                tg_c = np.mean(tilt_samp[sel], axis=0)
                ind_dr_c = np.empty((12, 22), dtype=np.float64)
                ind_drmse_c = np.empty((12, 22), dtype=np.float64)
                atl_dr_c = np.empty((12, 22), dtype=np.float64)
                atl_drmse_c = np.empty((12, 22), dtype=np.float64)

                for s_i in range(12):
                    for l_i in range(22):
                        h_v = h[sel, s_i, l_i]
                        t_v = truth[sel, s_i, l_i]
                        s_v = s0[sel, s_i, l_i]
                        b_v = ens_a["base"][sel, s_i, l_i]
                        i_v = ens_a["indian"][sel, s_i, l_i]
                        a_v = ens_a["atlantic"][sel, s_i, l_i]

                        p_obs_c[s_i, l_i] = _ols_partial_corr_reference(h_v, t_v, s_v)
                        p_pred_c[s_i, l_i] = _ols_partial_corr_reference(h_v, b_v, s_v)

                        r_b = float(np.corrcoef(b_v, t_v)[0, 1])
                        rmse_b = float(np.sqrt(np.mean((b_v - t_v) ** 2)))
                        ind_dr_c[s_i, l_i] = float(np.corrcoef(i_v, t_v)[0, 1]) - r_b
                        ind_drmse_c[s_i, l_i] = float(np.sqrt(np.mean((i_v - t_v) ** 2))) - rmse_b
                        atl_dr_c[s_i, l_i] = float(np.corrcoef(a_v, t_v)[0, 1]) - r_b
                        atl_drmse_c[s_i, l_i] = float(np.sqrt(np.mean((a_v - t_v) ** 2))) - rmse_b

                cell_map = {
                    "partial_obs": p_obs_c,
                    "partial_pred": p_pred_c,
                    "heat_gain": hg_c,
                    "tilt_gain": tg_c,
                    "indian_dr": ind_dr_c,
                    "indian_drmse": ind_drmse_c,
                    "atlantic_dr": atl_dr_c,
                    "atlantic_drmse": atl_drmse_c,
                }
                for b_i, (_, (lo_i, hi_i)) in enumerate(diagnose.BANDS):
                    for m_name in diagnose.METRIC_COLUMNS:
                        bf[m_name][d, b_i] = float(np.mean(cell_map[m_name][:, lo_i:hi_i]))

            a_rows = {r["band"]: r for r in rows_b7 if r["model"] == "A"}
            for b_i, (band_name, _) in enumerate(diagnose.BANDS):
                row = a_rows[band_name]
                for m_name in diagnose.METRIC_COLUMNS:
                    lo_ref, hi_ref = np.percentile(bf[m_name][:, b_i], [2.5, 97.5])
                    self.assertAlmostEqual(
                        float(row["%s_lo" % m_name]), float(lo_ref), places=12
                    )
                    self.assertAlmostEqual(
                        float(row["%s_hi" % m_name]), float(hi_ref), places=12
                    )
                    self.assertEqual(int(row["%s_undefined" % m_name]), 0)

    def test_bootstrap_partial_and_all_undefined_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out = Path(tmp) / "out"
            _build_synthetic_run(root, include_s=False, write_selection=True)

            # Band 2-6 (lead idx 0): H is non-zero ONLY at year 0 -> some draws miss year 0 (partial undefined)
            # Band 19-23 (lead idx 17): H is constant 0.0 across ALL 34 years -> ALL draws undefined
            for model in ("A", "B", "C", "Hu"):
                for seed in diagnose.SEEDS:
                    npz_path = root / "physical" / model / ("%d.npz" % seed)
                    with np.load(npz_path, allow_pickle=False) as loaded:
                        arrays = {k: loaded[k].copy() for k in loaded.files}
                    arrays["H"][:, 0, 0] = 0.0
                    arrays["H"][0, 0, 0] = 1.0
                    arrays["H"][:, 0, 17] = 0.0
                    _rewrite_seed_npz(npz_path, arrays)

            n_draws = 60
            summary = diagnose.diagnose_run(root, out, n_draws=n_draws, batch_size=15)

            indices = diagnose.circular_block_indices(
                n_draws=n_draws, n_years=34, block_len=3, seed=20261226
            )
            # A draw misses year 0 iff 0 not in indices[d] (or hits year 0 in all 34 positions, impossible here)
            expected_partial_undef = int(np.sum(~np.any(indices == 0, axis=1)))
            self.assertGreater(expected_partial_undef, 0)
            self.assertLess(expected_partial_undef, n_draws)

            _, band_rows = _read_csv_rows(out / "bands.csv")
            a_bands = {r["band"]: r for r in band_rows if r["model"] == "A"}

            # Band 2-6: partial undefined -> CI computed from finite draws only
            self.assertEqual(
                int(a_bands["2-6"]["partial_obs_undefined"]), expected_partial_undef
            )
            self.assertNotEqual(a_bands["2-6"]["partial_obs_lo"], "")
            self.assertNotEqual(a_bands["2-6"]["partial_obs_hi"], "")
            self.assertLessEqual(
                float(a_bands["2-6"]["partial_obs_lo"]),
                float(a_bands["2-6"]["partial_obs_hi"]),
            )

            # Band 19-23 and 2-23: all draws undefined -> lo/hi blank ""
            for b_name in ("19-23", "13-23", "2-23"):
                self.assertEqual(int(a_bands[b_name]["partial_obs_undefined"]), n_draws)
                self.assertEqual(a_bands[b_name]["partial_obs_lo"], "")
                self.assertEqual(a_bands[b_name]["partial_obs_hi"], "")
                self.assertEqual(
                    summary["undefined_counts"]["bootstrap_bands"]["A"][b_name]["partial_obs"],
                    n_draws,
                )


@unittest.skipIf(np is None or diagnose is None, _SKIP_REASON)
class TestEndToEndCLI(unittest.TestCase):
    """Verify full CLI pipeline, CSV schemas, Ham blanks, seasonal AMJ vs DJF, and S conditional mode."""

    def test_cli_standard_models_and_seasonal_amj_vs_djf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run_std"
            _build_synthetic_run(root, include_s=False, write_selection=True, uppercase_sha=True)

            # Set known AMJ (idx 3) vs DJF (idx 11) variance ratios on Ham:
            # AMJ: Ham = 0.5 * truth (var_ratio = 0.25, sd_ratio = 0.5)
            # DJF: Ham = 1.5 * truth (var_ratio = 2.25, sd_ratio = 1.5)
            eval_path = root / "eval" / "predictions.npz"
            with np.load(eval_path, allow_pickle=False) as ev:
                eval_arrays = {k: ev[k].copy() for k in ev.files}
            truth = eval_arrays["truth"].astype(np.float64)
            ham = eval_arrays["Ham"].astype(np.float64)
            ham[:, 3, :] = 0.5 * truth[:, 3, :]
            ham[:, 11, :] = 1.5 * truth[:, 11, :]
            eval_arrays["Ham"] = ham
            np.savez(eval_path, **eval_arrays)

            # Omit --out to test default <root>/diagnostics
            rc = diagnose.main(["--root", str(root), "--draws", "12", "--batch-size", "5"])
            self.assertEqual(rc, 0)

            out = root / "diagnostics"
            for fname in ("cells.csv", "leads.csv", "bands.csv", "seasons.csv", "summary.json"):
                self.assertTrue((out / fname).is_file(), msg="Missing %s" % fname)

            # Verify cells.csv
            c_hdr, c_rows = _read_csv_rows(out / "cells.csv")
            self.assertEqual(
                c_hdr,
                [
                    "model", "season", "lead",
                    "partial_obs", "partial_pred", "heat_gain", "tilt_gain",
                    "indian_dr", "indian_drmse", "atlantic_dr", "atlantic_drmse",
                ],
            )
            self.assertEqual(len(c_rows), 5 * 12 * 22)
            models_in_cells = list(dict.fromkeys(r["model"] for r in c_rows))
            self.assertEqual(models_in_cells, ["A", "B", "C", "Hu", "Ham"])
            self.assertNotIn("truth", models_in_cells)
            self.assertEqual(sorted({int(r["season"]) for r in c_rows}), list(range(1, 13)))
            self.assertEqual(sorted({int(r["lead"]) for r in c_rows}), list(range(2, 24)))

            # Verify Ham blank intervention columns in cells.csv
            ham_cells = [r for r in c_rows if r["model"] == "Ham"]
            for col in diagnose.INTERVENTION_COLUMNS:
                self.assertTrue(all(r[col] == "" for r in ham_cells))
            self.assertTrue(all(r["partial_obs"] != "" for r in ham_cells))
            self.assertTrue(all(r["partial_pred"] != "" for r in ham_cells))

            # Verify leads.csv
            l_hdr, l_rows = _read_csv_rows(out / "leads.csv")
            self.assertEqual(
                l_hdr,
                [
                    "model", "lead",
                    "partial_obs", "partial_pred", "heat_gain", "tilt_gain",
                    "indian_dr", "indian_drmse", "atlantic_dr", "atlantic_drmse",
                ],
            )
            self.assertEqual(len(l_rows), 5 * 22)

            # Verify bands.csv
            b_hdr, b_rows = _read_csv_rows(out / "bands.csv")
            expected_bands_hdr = (
                ["model", "band"]
                + list(diagnose.METRIC_COLUMNS)
                + [x for m in diagnose.METRIC_COLUMNS for x in ("%s_lo" % m, "%s_hi" % m)]
                + ["%s_undefined" % m for m in diagnose.METRIC_COLUMNS]
            )
            self.assertEqual(b_hdr, expected_bands_hdr)
            self.assertEqual(len(b_rows), 5 * 6)
            band_order = [r["band"] for r in b_rows if r["model"] == "A"]
            self.assertEqual(band_order, ["2-23", "2-6", "7-12", "13-18", "19-23", "13-23"])

            # Verify Ham intervention point/lo/hi/undefined all blank in bands.csv
            ham_bands = [r for r in b_rows if r["model"] == "Ham"]
            for r in ham_bands:
                for col in diagnose.INTERVENTION_COLUMNS:
                    self.assertEqual(r[col], "")
                    self.assertEqual(r["%s_lo" % col], "")
                    self.assertEqual(r["%s_hi" % col], "")
                    self.assertEqual(r["%s_undefined" % col], "")
                self.assertNotEqual(r["partial_pred_lo"], "")
                self.assertEqual(r["partial_pred_undefined"], "0")

            # Verify seasons.csv
            s_hdr, s_rows = _read_csv_rows(out / "seasons.csv")
            self.assertEqual(
                s_hdr,
                [
                    "model", "band", "season", "season_name",
                    "partial_obs", "partial_pred", "heat_gain", "tilt_gain",
                    "indian_dr", "indian_drmse", "atlantic_dr", "atlantic_drmse",
                    "r", "rmse", "obs_sd", "pred_sd", "var_ratio", "sd_ratio", "nrmse",
                ],
            )
            self.assertEqual(len(s_rows), 5 * 6 * 12)

            # Verify summary.json strict finiteness, AMJ vs DJF, and zero filesystem paths
            raw_json = (out / "summary.json").read_text(encoding="utf-8")
            self.assertNotIn(str(root), raw_json)
            self.assertNotIn(str(out), raw_json)
            self.assertNotIn(tmp, raw_json)

            def _fail_const(tok: str) -> Any:
                raise AssertionError("Non-finite JSON constant: %s" % tok)

            summary = json.loads(raw_json, parse_constant=_fail_const)
            self.assertEqual(summary["models"], ["A", "B", "C", "Hu", "Ham"])
            self.assertEqual(summary["verification"]["sha256_verified_files"], 20)
            self.assertEqual(summary["bootstrap"]["n_draws"], 12)
            self.assertEqual(summary["bootstrap"]["seed"], 20261226)
            self.assertEqual(summary["bootstrap"]["block_length"], 3)
            self.assertIn("conditional_note", summary["bootstrap"])

            ham_amj_djf = summary["seasonal_amj_vs_djf"]["Ham"]["2-23"]
            self.assertAlmostEqual(ham_amj_djf["AMJ"]["var_ratio"], 0.25, places=12)
            self.assertAlmostEqual(ham_amj_djf["DJF"]["var_ratio"], 2.25, places=12)
            self.assertAlmostEqual(ham_amj_djf["amj_minus_djf"]["var_ratio"], -2.0, places=12)
            self.assertAlmostEqual(ham_amj_djf["AMJ"]["sd_ratio"], 0.5, places=12)
            self.assertAlmostEqual(ham_amj_djf["DJF"]["sd_ratio"], 1.5, places=12)
            self.assertIsNone(ham_amj_djf["AMJ"]["heat_gain"])

            # Verify nRMSE for Ham AMJ: pred = 0.5*truth => rmse = 0.5*rms(truth), nrmse = rmse/obs_sd
            amj_truth = truth[:, 3, :]
            expected_amj_nrmse = float(
                np.mean(
                    np.sqrt(np.mean((0.5 * amj_truth) ** 2, axis=0))
                    / np.std(amj_truth, axis=0, ddof=0)
                )
            )
            self.assertAlmostEqual(
                ham_amj_djf["AMJ"]["nrmse"], expected_amj_nrmse, places=12
            )

    def test_cli_with_conditional_s_and_without_selection_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: selection.json static_required=True
            root1 = Path(tmp) / "run_s"
            out1 = Path(tmp) / "out_s"
            _build_synthetic_run(root1, include_s=True, write_selection=True)
            rc1 = diagnose.main(
                ["--root", str(root1), "--out", str(out1), "--draws", "8", "--batch-size", "4"]
            )
            self.assertEqual(rc1, 0)
            summary1 = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary1["models"], ["A", "B", "C", "Hu", "S", "Ham"])
            self.assertEqual(summary1["verification"]["sha256_verified_files"], 25)
            _, c_rows = _read_csv_rows(out1 / "cells.csv")
            self.assertEqual(len(c_rows), 6 * 12 * 22)

            # Case 2: no selection.json, S present in both eval and physical
            root2 = Path(tmp) / "run_no_sel"
            out2 = Path(tmp) / "out_no_sel"
            _build_synthetic_run(root2, include_s=True, write_selection=False)
            summary2 = diagnose.diagnose_run(root2, out2, n_draws=8, batch_size=4)
            self.assertEqual(summary2["models"], ["A", "B", "C", "Hu", "S", "Ham"])


@unittest.skipIf(np is None or diagnose is None, _SKIP_REASON)
class TestValidationRejections(unittest.TestCase):
    """Verify strict pre-write rejection of invalid/corrupt artifacts and tolerance boundaries."""

    def _assert_rejected_no_output(
        self, root: Path, out: Path, exc_type: type = ValueError
    ) -> None:
        with self.assertRaises(exc_type):
            diagnose.diagnose_run(root, out, n_draws=6, batch_size=3)
        self.assertFalse(out.exists(), msg="Output directory must not be written on failure")

    def test_bad_sha256_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out = Path(tmp) / "out"
            _build_synthetic_run(root)
            meta_path = root / "physical" / "A" / "42.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["sha256"] = "0" * 64
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            self._assert_rejected_no_output(root, out, ValueError)

            # Trailing newline in sha256 must also fail
            meta["sha256"] = _sha256_file(root / "physical" / "A" / "42.npz") + "\n"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            self._assert_rejected_no_output(root, out, ValueError)

    def test_missing_seed_and_missing_json_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root1 = Path(tmp) / "run1"
            _build_synthetic_run(root1)
            (root1 / "physical" / "B" / "46.npz").unlink()
            self._assert_rejected_no_output(root1, Path(tmp) / "out1", FileNotFoundError)

            root2 = Path(tmp) / "run2"
            _build_synthetic_run(root2)
            (root2 / "physical" / "C" / "44.json").unlink()
            self._assert_rejected_no_output(root2, Path(tmp) / "out2", FileNotFoundError)

    def test_missing_key_wrong_shape_wrong_dtype_and_nan_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Missing key
            root1 = Path(tmp) / "r1"
            _build_synthetic_run(root1)
            p1 = root1 / "physical" / "A" / "42.npz"
            with np.load(p1, allow_pickle=False) as loaded:
                arrs = {k: loaded[k] for k in loaded.files if k != "atlantic"}
            _rewrite_seed_npz(p1, arrs)
            self._assert_rejected_no_output(root1, Path(tmp) / "o1", ValueError)

            # Wrong shape
            root2 = Path(tmp) / "r2"
            _build_synthetic_run(root2)
            p2 = root2 / "physical" / "A" / "42.npz"
            with np.load(p2, allow_pickle=False) as loaded:
                arrs = {k: loaded[k] for k in loaded.files}
            arrs["heat_plus"] = np.zeros((34, 12, 21), dtype=np.float32)
            _rewrite_seed_npz(p2, arrs)
            self._assert_rejected_no_output(root2, Path(tmp) / "o2", ValueError)

            # Wrong dtype (bool)
            root3 = Path(tmp) / "r3"
            _build_synthetic_run(root3)
            p3 = root3 / "physical" / "A" / "42.npz"
            with np.load(p3, allow_pickle=False) as loaded:
                arrs = {k: loaded[k] for k in loaded.files}
            arrs["indian"] = np.ones((34, 12, 22), dtype=bool)
            _rewrite_seed_npz(p3, arrs)
            self._assert_rejected_no_output(root3, Path(tmp) / "o3", ValueError)

            # NaN in physical input
            root4 = Path(tmp) / "r4"
            _build_synthetic_run(root4)
            p4 = root4 / "physical" / "Hu" / "45.npz"
            with np.load(p4, allow_pickle=False) as loaded:
                arrs = {k: loaded[k].copy() for k in loaded.files}
            arrs["tilt_minus"][3, 2, 1] = np.nan
            _rewrite_seed_npz(p4, arrs)
            self._assert_rejected_no_output(root4, Path(tmp) / "o4", ValueError)

    def test_inconsistent_h_s0_truth_rejected(self) -> None:
        for bad_key in ("H", "S0", "truth"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                _build_synthetic_run(root)
                p = root / "physical" / "C" / "43.npz"
                with np.load(p, allow_pickle=False) as loaded:
                    arrs = {k: loaded[k].copy() for k in loaded.files}
                arrs[bad_key][0, 0, 0] += np.float32(1e-4)
                _rewrite_seed_npz(p, arrs)
                self._assert_rejected_no_output(root, Path(tmp) / "out", ValueError)

    def test_base_vs_eval_tolerance_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 2e-4 > 1e-4 must fail
            root_bad = Path(tmp) / "bad"
            _build_synthetic_run(root_bad, base_eval_noise=2e-4)
            self._assert_rejected_no_output(root_bad, Path(tmp) / "out_bad", ValueError)

            # 5e-5 <= 1e-4 must pass and record max_eval_abs_diff
            root_ok = Path(tmp) / "ok"
            out_ok = Path(tmp) / "out_ok"
            _build_synthetic_run(root_ok, base_eval_noise=5e-5)
            summary = diagnose.diagnose_run(root_ok, out_ok, n_draws=6, batch_size=3)
            recorded = summary["verification"]["max_eval_abs_diff"]["A"]
            self.assertGreater(recorded, 4e-5)
            self.assertLessEqual(recorded, 1e-4)

    def test_static_s_and_metadata_mismatches_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # static_required=True but S missing
            root1 = Path(tmp) / "r1"
            _build_synthetic_run(root1, include_s=False, write_selection=True, static_required=True)
            self._assert_rejected_no_output(root1, Path(tmp) / "o1", ValueError)

            # static_required is int 1 instead of bool
            root2 = Path(tmp) / "r2"
            _build_synthetic_run(root2, include_s=True, write_selection=True)
            (root2 / "selection.json").write_text(
                json.dumps({"static_required": 1}), encoding="utf-8"
            )
            self._assert_rejected_no_output(root2, Path(tmp) / "o2", ValueError)

            # eval/physical mismatch on S when selection.json absent
            root3 = Path(tmp) / "r3"
            _build_synthetic_run(root3, include_s=False, write_selection=False)
            (root3 / "physical" / "S").mkdir(parents=True)
            self._assert_rejected_no_output(root3, Path(tmp) / "o3", ValueError)

            # metadata seed bool (True) rejected
            root4 = Path(tmp) / "r4"
            _build_synthetic_run(root4)
            m4 = root4 / "physical" / "A" / "42.json"
            meta = json.loads(m4.read_text(encoding="utf-8"))
            meta["seed"] = True
            m4.write_text(json.dumps(meta), encoding="utf-8")
            self._assert_rejected_no_output(root4, Path(tmp) / "o4", ValueError)

            # metadata model mismatch rejected
            root5 = Path(tmp) / "r5"
            _build_synthetic_run(root5)
            m5 = root5 / "physical" / "A" / "42.json"
            meta5 = json.loads(m5.read_text(encoding="utf-8"))
            meta5["model"] = "B"
            m5.write_text(json.dumps(meta5), encoding="utf-8")
            self._assert_rejected_no_output(root5, Path(tmp) / "o5", ValueError)

            # non-finite JSON constant in seed json rejected
            root6 = Path(tmp) / "r6"
            _build_synthetic_run(root6)
            m6 = root6 / "physical" / "A" / "42.json"
            sha = _sha256_file(root6 / "physical" / "A" / "42.npz")
            m6.write_text(
                '{"model": "A", "seed": 42, "sha256": "%s", "extra": NaN}\n' % sha,
                encoding="utf-8",
            )
            self._assert_rejected_no_output(root6, Path(tmp) / "o6", ValueError)

            # static_required=False with unexpected S present rejected
            root7 = Path(tmp) / "r7"
            _build_synthetic_run(
                root7, include_s=True, write_selection=True, static_required=False
            )
            self._assert_rejected_no_output(root7, Path(tmp) / "o7", ValueError)

    def test_ham_eval_validation_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Missing Ham key
            root1 = Path(tmp) / "r1"
            _build_synthetic_run(root1)
            ev1 = root1 / "eval" / "predictions.npz"
            with np.load(ev1, allow_pickle=False) as loaded:
                arrs = {k: loaded[k] for k in loaded.files if k != "Ham"}
            np.savez(ev1, **arrs)
            self._assert_rejected_no_output(root1, Path(tmp) / "o1", ValueError)

            # Malformed Ham shape
            root2 = Path(tmp) / "r2"
            _build_synthetic_run(root2)
            ev2 = root2 / "eval" / "predictions.npz"
            with np.load(ev2, allow_pickle=False) as loaded:
                arrs = {k: loaded[k] for k in loaded.files}
            arrs["Ham"] = np.zeros((34, 12, 21), dtype=np.float32)
            np.savez(ev2, **arrs)
            self._assert_rejected_no_output(root2, Path(tmp) / "o2", ValueError)

            # NaN inside Ham
            root3 = Path(tmp) / "r3"
            _build_synthetic_run(root3)
            ev3 = root3 / "eval" / "predictions.npz"
            with np.load(ev3, allow_pickle=False) as loaded:
                arrs = {k: loaded[k].copy() for k in loaded.files}
            arrs["Ham"][4, 5, 6] = np.nan
            np.savez(ev3, **arrs)
            self._assert_rejected_no_output(root3, Path(tmp) / "o3", ValueError)

    def test_cli_invalid_positive_int_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            for bad_args in (
                ["--root", str(root), "--draws", "0"],
                ["--root", str(root), "--batch-size", "0"],
                ["--root", str(root), "--draws", "-5"],
                ["--root", str(root), "--batch-size", "notanint"],
            ):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        diagnose.main(bad_args)
                self.assertEqual(cm.exception.code, 2)


@unittest.skipIf(np is None or diagnose is None, _SKIP_REASON)
class TestPerturbSchemaAlignment(unittest.TestCase):
    """Verify exact alignment with ocean.select, ocean.evaluate, and ocean.perturb outputs."""

    @staticmethod
    def _build_full_schema_run(root: Path, include_s: bool = False) -> Dict[str, Any]:
        fixture = _build_synthetic_run(root, include_s=include_s, write_selection=False)
        neural_models: Tuple[str, ...] = fixture["neural_models"]
        dummy_sha = "a" * 64

        chosen = {
            m: {
                "epoch": 8,
                "step": 72,
                "rmse": 0.65,
                "ensemble_r": 0.72,
                "ensemble_rmse": 0.61,
                "long_r": 0.58,
                "long_rmse": 0.74,
            }
            for m in neural_models
        }
        selection = {
            "primary": "B",
            "static_required": include_s,
            "models": list(neural_models),
            "seeds": list(diagnose.SEEDS),
            "epochs": [4, 8, 12],
            "steps": [0, 24, 72, 144, 240],
            "chosen": chosen,
            "static_gate": {
                "A": {"long_r": 0.55, "long_rmse": 0.76},
                "B": {"long_r": 0.58, "long_rmse": 0.74},
                "C": {"long_r": 0.56, "long_rmse": 0.75},
                "triggered": include_s,
            },
            "truth_sha256": dummy_sha,
            "digests": {
                "dev": {},
                "dev_summary_csv": dummy_sha,
                "code": {},
                "code_digest": dummy_sha,
                "data": {},
            },
        }
        sel_path = root / "selection.json"
        sel_path.write_text(
            json.dumps(selection, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        sel_sha = _sha256_file(sel_path)
        eval_sha = _sha256_file(root / "eval" / "predictions.npz")

        region_summary: Dict[str, Any] = {
            "n_samples": 408,
            "n_frames": 3,
            "n_groups": 8,
            "n_valid_cells": 1200,
            "gather_pairwise_cosine_mean": 0.12,
            "gather_pairwise_cosine_max_mean": 0.45,
            "write_pairwise_cosine_mean": 0.18,
            "gather_spatial_entropy_mean": 5.1,
            "gather_spatial_entropy_norm_mean": 0.72,
            "gather_effective_cells_ratio_mean": 0.14,
            "write_group_entropy_mean": 1.6,
            "write_group_entropy_norm_mean": 0.77,
            "write_coverage_entropy_mean": 1.9,
            "write_coverage_entropy_norm_mean": 0.91,
            "write_effective_groups_mean": 6.7,
            "gather_sample_to_mean_cosine_mean": 0.88,
            "gather_sum_max_abs_err": 1e-6,
            "write_sum_max_abs_err": 1e-6,
            "dry_max_abs": 0.0,
        }

        for model in neural_models:
            for seed in diagnose.SEEDS:
                npz_path = root / "physical" / model / ("%d.npz" % seed)
                json_path = root / "physical" / model / ("%d.json" % seed)
                npz_sha = _sha256_file(npz_path)
                meta = {
                    "model": model,
                    "seed": seed,
                    "epoch": 8,
                    "step": 72,
                    "shape": [34, 12, 22],
                    "keys": list(diagnose.REQUIRED_KEYS),
                    "sha256": npz_sha,
                    "max_abs_base_error": 0.0,
                    "digests": {
                        "freeze_json": dummy_sha,
                        "selection_json": sel_sha,
                        "eval_predictions_npz": eval_sha,
                        "refit_done_json": dummy_sha,
                        "refit_model_pt": dummy_sha,
                        "physical_npz": npz_sha,
                    },
                    "checks": {
                        "max_abs_base_error": 0.0,
                        "base_error_tol": 1e-4,
                        "max_abs_truth_error": 0.0,
                        "truth_error_tol": 1e-5,
                        "freeze_verified_entries": [
                            "selection.json",
                            "refit/%s/%d/model.pt" % (model, seed),
                            "refit/%s/%d/done.json" % (model, seed),
                        ],
                        "n_issues": 408,
                        "donor_year_shift": 17,
                        "donor_unique_pairs": 408,
                        "donor_boundary_origins": 22,
                        "donor_calendar_phase_exact": True,
                        "donor_no_self_pairs": True,
                        "monthly_diff_invariance_max_abs": {
                            "heat_plus": 0.0,
                            "heat_minus": 0.0,
                            "tilt_plus": 0.0,
                            "tilt_minus": 0.0,
                        },
                        "ssta_unchanged_in_heat_tilt": True,
                        "dry_unchanged_in_heat_tilt": True,
                        "threads": 4,
                        "batch_size": 64,
                    },
                    "masks": {
                        "S0": {"lat_range": [-5.0, 5.0], "lon_range": [190.0, 240.0]},
                        "H": {"lat_range": [-5.0, 5.0], "lon_range": [120.0, 280.0]},
                        "indian": {"lat_range": [-20.0, 20.0], "lon_range": [40.0, 110.0]},
                        "atlantic": {"lat_range": [-20.0, 20.0], "lon_range": [305.0, 345.0]},
                    },
                    "perturbations": {
                        "delta": 0.2,
                        "tilt_split_lon": 200.0,
                    },
                    "region_weights": region_summary if model in ("B", "S") else None,
                }
                json_path.write_text(
                    json.dumps(meta, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
        return fixture

    def test_full_perturb_schema_standard_and_conditional_s(self) -> None:
        for include_s, expected_models, expected_count in (
            (False, ["A", "B", "C", "Hu", "Ham"], 20),
            (True, ["A", "B", "C", "Hu", "S", "Ham"], 25),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                out = Path(tmp) / "out"
                self._build_full_schema_run(root, include_s=include_s)
                summary = diagnose.diagnose_run(root, out, n_draws=8, batch_size=4)
                self.assertEqual(summary["models"], expected_models)
                self.assertEqual(
                    summary["verification"]["sha256_verified_files"], expected_count
                )
                raw_json = (out / "summary.json").read_text(encoding="utf-8")
                self.assertNotIn(str(root), raw_json)
                self.assertNotIn(str(out), raw_json)
                self.assertNotIn(tmp, raw_json)

    def test_full_perturb_schema_rejections(self) -> None:
        cases = (
            ("shape", lambda m: m.__setitem__("shape", [34, 12, 21])),
            ("keys_missing", lambda m: m.__setitem__("keys", list(diagnose.REQUIRED_KEYS[:-1]))),
            ("digests_type", lambda m: m.__setitem__("digests", [])),
            ("digests_phys", lambda m: m["digests"].__setitem__("physical_npz", "0" * 64)),
            ("digests_eval", lambda m: m["digests"].__setitem__("eval_predictions_npz", "0" * 64)),
            ("digests_sel", lambda m: m["digests"].__setitem__("selection_json", "0" * 64)),
            ("shift_bad", lambda m: m["checks"].__setitem__("donor_year_shift", 16)),
            ("shift_bool", lambda m: m["checks"].__setitem__("donor_year_shift", True)),
            ("delta_bad", lambda m: m["perturbations"].__setitem__("delta", 0.25)),
            ("delta_bool", lambda m: m["perturbations"].__setitem__("delta", True)),
        )
        for name, mutate in cases:
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "run"
                    out = Path(tmp) / "out"
                    self._build_full_schema_run(root, include_s=False)
                    meta_path = root / "physical" / "A" / "42.json"
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    mutate(meta)
                    meta_path.write_text(json.dumps(meta), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        diagnose.diagnose_run(root, out, n_draws=6, batch_size=3)
                    self.assertFalse(out.exists())

        # Misordered optional 'seeds' in eval/predictions.npz must be rejected
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out = Path(tmp) / "out"
            self._build_full_schema_run(root, include_s=False)
            eval_path = root / "eval" / "predictions.npz"
            with np.load(eval_path, allow_pickle=False) as loaded:
                arrs = {k: loaded[k].copy() for k in loaded.files}
            arrs["seeds"] = np.array([46, 45, 44, 43, 42], dtype=np.int64)
            np.savez(eval_path, **arrs)
            new_eval_sha = _sha256_file(eval_path)
            for model in ("A", "B", "C", "Hu"):
                for seed in diagnose.SEEDS:
                    mp = root / "physical" / model / ("%d.json" % seed)
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                    meta["digests"]["eval_predictions_npz"] = new_eval_sha
                    mp.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                diagnose.diagnose_run(root, out, n_draws=6, batch_size=3)
            self.assertFalse(out.exists())

        # Mismatched 'models' and 'seeds' in selection.json must be rejected
        for sel_key, bad_val in (
            ("models", ["A", "B", "C"]),
            ("seeds", [42, 43, 44, 45, 47]),
        ):
            with self.subTest(selection_key=sel_key):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "run"
                    out = Path(tmp) / "out"
                    self._build_full_schema_run(root, include_s=False)
                    sel_path = root / "selection.json"
                    sel = json.loads(sel_path.read_text(encoding="utf-8"))
                    sel[sel_key] = bad_val
                    sel_path.write_text(json.dumps(sel), encoding="utf-8")
                    new_sel_sha = _sha256_file(sel_path)
                    for model in ("A", "B", "C", "Hu"):
                        for seed in diagnose.SEEDS:
                            mp = root / "physical" / model / ("%d.json" % seed)
                            meta = json.loads(mp.read_text(encoding="utf-8"))
                            meta["digests"]["selection_json"] = new_sel_sha
                            mp.write_text(json.dumps(meta), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        diagnose.diagnose_run(root, out, n_draws=6, batch_size=3)
                    self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
