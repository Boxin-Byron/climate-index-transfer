"""Unit tests for cross-fitted physical states and routing gate (models/routed_forecast.py)."""

import math
from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name == "numpy":
        raise unittest.SkipTest("numpy is not available") from exc
    raise

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise unittest.SkipTest("torch is not available") from exc
    raise

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.recharge import fit_operator, forecast, seasonal
from models.routed_forecast import (
    Gate,
    VALID_GATE_VARIANTS,
    _cut_operator,
    _fit_xro_masked,
    crossfit_states,
    frozen_states,
)


def _harmonic_basis(theta: np.ndarray) -> np.ndarray:
    """Evaluate [1, cos(t), sin(t), cos(2t), sin(2t)]."""
    phase = np.asarray(theta, dtype=np.float64)
    return np.column_stack(
        (
            np.ones_like(phase, dtype=np.float64),
            np.cos(phase),
            np.sin(phase),
            np.cos(2.0 * phase),
            np.sin(2.0 * phase),
        )
    )


def _make_ground_truth_beta(seed: int = 2025) -> np.ndarray:
    """Build a stable, full-rank 5-harmonic 10-state XRO ground-truth operator."""
    rng = np.random.default_rng(seed)
    beta = np.zeros((10, 13, 5), dtype=np.float64)

    freqs = (0.41, 1.19, 1.67, 2.23, 2.71)
    extra_damp = 0.09
    for k in range(5):
        w = freqs[k]
        d_exact = 12.0 * (1.0 - np.sqrt(1.0 - (w / 12.0) ** 2))
        i0 = 2 * k
        i1 = 2 * k + 1
        beta[i0, i0, 0] = -(d_exact + extra_damp)
        beta[i1, i1, 0] = -(d_exact + extra_damp)
        beta[i0, i1, 0] = w
        beta[i1, i0, 0] = -w
        mod = np.array([0.05, -0.04, 0.03, -0.02], dtype=np.float64) * (
            1.0 - 0.1 * k
        )
        beta[i0, i1, 1:] += mod
        beta[i1, i0, 1:] -= mod

    # Skew-symmetric inter-basin couplings (energy-preserving) so full and cut
    # differ clearly without destabilizing the trajectory
    beta[:, :10, :] += rng.uniform(-0.0006, 0.0006, size=(10, 10, 5))
    coupling = np.array(
        [0.08, -0.07, 0.06, -0.05, 0.05, -0.06, 0.05, -0.04], dtype=np.float64
    )
    beta[0, 2:10, 0] += coupling
    beta[2:10, 0, 0] -= coupling

    # Nonzero XRO nonlinear feedbacks
    beta[0, 10, :] = np.array(
        [0.005, -0.002, 0.0015, -0.001, 0.001], dtype=np.float64
    )
    beta[0, 11, :] = np.array(
        [-0.004, 0.0018, -0.0013, 0.001, -0.0008], dtype=np.float64
    )
    beta[5, 12, :] = np.array(
        [0.003, 0.0015, -0.0017, -0.0009, 0.0012], dtype=np.float64
    )
    return beta


def _eval_beta_at_calendar_months(beta: np.ndarray) -> np.ndarray:
    """Evaluate harmonic operator beta (10, 13, 5) at theta = 2*pi*m/12."""
    theta_eval = 2.0 * np.pi * np.arange(12, dtype=np.float64) / 12.0
    basis_eval = _harmonic_basis(theta_eval)
    return np.einsum("mh,ech->mec", basis_eval, beta)


def _simulate_exact_xro_series(
    beta: np.ndarray,
    n_time: int,
    noise_scale: float = 0.0,
    seed: int = 123,
) -> np.ndarray:
    """Generate a synthetic 10-state trajectory with midpoint seasonal phase."""
    rng = np.random.default_rng(seed)
    series = np.empty((n_time, 10), dtype=np.float64)
    series[0] = np.array(
        [0.85, -0.35, 0.70, 0.55, -0.65, 0.60, 0.75, -0.45, -0.50, 0.80],
        dtype=np.float64,
    )
    for t in range(n_time - 1):
        m_t = float(t % 12)
        theta_t = 2.0 * np.pi * (m_t + 0.5) / 12.0
        b = np.array(
            [
                1.0,
                np.cos(theta_t),
                np.sin(theta_t),
                np.cos(2.0 * theta_t),
                np.sin(2.0 * theta_t),
            ],
            dtype=np.float64,
        )
        op_t = np.tensordot(beta, b, axes=([2], [0]))
        xt = series[t]
        feat = np.empty(13, dtype=np.float64)
        feat[:10] = xt
        feat[10] = xt[0] * xt[0]
        feat[11] = xt[0] * xt[1]
        feat[12] = xt[5] * xt[5]
        step = xt + (op_t @ feat) / 12.0
        if noise_scale > 0.0:
            step = step + rng.normal(scale=noise_scale, size=10)
        series[t + 1] = step
    return series


def _make_gate_inputs(
    batch_size: int = 5,
    seed: int = 17,
    dtype: torch.dtype = torch.float32,
):
    """Create synthetic CPU tensors for Gate.forward."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    ocean = torch.randn((batch_size, 22), generator=gen, dtype=dtype)
    physical = torch.randn((batch_size, 22, 2), generator=gen, dtype=dtype)
    origin = torch.randint(
        0, 240, (batch_size,), generator=gen, dtype=torch.int64
    )
    states = torch.randn((batch_size, 3, 10), generator=gen, dtype=dtype)
    return ocean, physical, origin, states


def _randomize_fc2(gate: Gate, seed: int = 77) -> None:
    """Populate fc2 weights and bias with non-zero values for sensitivity tests."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    with torch.no_grad():
        gate.fc2.weight.copy_(
            torch.randn(
                gate.fc2.weight.shape, generator=gen, dtype=gate.fc2.weight.dtype
            )
            * 0.5
        )
        gate.fc2.bias.copy_(
            torch.randn(
                gate.fc2.bias.shape, generator=gen, dtype=gate.fc2.bias.dtype
            )
            * 0.5
        )


class TestFrozenAndCutStates(unittest.TestCase):
    """Exact equivalence of unmasked fit / frozen_states and cut operator properties."""

    def test_unmasked_fit_and_frozen_states_match_recharge_exactly(self) -> None:
        beta = _make_ground_truth_beta(seed=10)
        series = _simulate_exact_xro_series(beta, n_time=247, noise_scale=0.04, seed=11)

        coeff_ref = fit_operator(series, variant="xro")
        coeff_unmasked = _fit_xro_masked(series, np.arange(series.shape[0] - 1, dtype=np.intp))
        np.testing.assert_array_equal(coeff_unmasked, coeff_ref)

        coeff_cut_ref = coeff_ref.copy()
        coeff_cut_ref[:, :2, 2:10] = 0.0
        coeff_cut_ref[:, 2:10, :2] = 0.0
        np.testing.assert_array_equal(_cut_operator(coeff_ref), coeff_cut_ref)

        # Verify preserved blocks and zeroed blocks on coeff_cut
        np.testing.assert_array_equal(coeff_cut_ref[:, :2, 2:10], np.zeros((12, 2, 8)))
        np.testing.assert_array_equal(coeff_cut_ref[:, 2:10, :2], np.zeros((12, 8, 2)))
        np.testing.assert_array_equal(coeff_cut_ref[:, :2, :2], coeff_ref[:, :2, :2])
        np.testing.assert_array_equal(coeff_cut_ref[:, 0, 10:12], coeff_ref[:, 0, 10:12])
        np.testing.assert_array_equal(coeff_cut_ref[:, 2:10, 2:10], coeff_ref[:, 2:10, 2:10])
        np.testing.assert_array_equal(coeff_cut_ref[:, 5, 12], coeff_ref[:, 5, 12])

        rng = np.random.default_rng(12)
        initial = rng.uniform(-0.8, 0.8, size=(6, 10)).astype(np.float32)
        origins = np.array([1500, 11, -5, 0, 23, 7], dtype=np.int64)

        out = frozen_states(series, initial, origins)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (6, 22, 2))
        self.assertTrue(np.all(np.isfinite(out)))

        expected_full = seasonal(forecast(coeff_ref, initial, origins))
        expected_cut = seasonal(forecast(coeff_cut_ref, initial, origins))
        np.testing.assert_array_equal(out[:, :, 0], expected_full)
        np.testing.assert_array_equal(out[:, :, 1], expected_cut)
        self.assertGreater(float(np.max(np.abs(out[:, :, 0] - out[:, :, 1]))), 1e-3)

    def test_cut_independent_of_extra_modes_and_retains_nonlinear_terms(self) -> None:
        beta = _make_ground_truth_beta(seed=13)
        series = _simulate_exact_xro_series(beta, n_time=247, noise_scale=0.0, seed=14)
        origins = np.array([0, 4, 8, 11], dtype=np.int64)

        init_a = np.zeros((4, 10), dtype=np.float64)
        init_a[:, :2] = np.array(
            [[1.2, -0.6], [-0.9, 0.8], [0.7, 0.9], [-1.1, -0.5]], dtype=np.float64
        )
        init_b = init_a.copy()
        init_b[:, 2:] = np.array(
            [
                [0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.8, -0.7],
                [-0.7, 0.6, -0.5, 0.8, -0.9, 0.4, -0.6, 0.5],
                [0.5, 0.6, -0.7, 0.8, -0.5, 0.6, -0.8, 0.7],
                [-0.8, -0.7, 0.6, -0.5, 0.9, -0.6, 0.7, -0.8],
            ],
            dtype=np.float64,
        )

        out_a = frozen_states(series, init_a, origins)
        out_b = frozen_states(series, init_b, origins)

        # Cut forecast (col 1) is strictly independent of states 2..9, while full (col 0) changes
        np.testing.assert_array_equal(out_a[:, :, 1], out_b[:, :, 1])
        self.assertGreater(float(np.max(np.abs(out_a[:, :, 0] - out_b[:, :, 0]))), 1e-2)

        # Cut forecast retains T^2 and T*H nonlinearities (breaks odd antisymmetry)
        out_neg = frozen_states(series, -init_a, origins)
        self.assertGreater(
            float(np.max(np.abs(out_a[:, :, 1] + out_neg[:, :, 1]))), 1e-4
        )

        # Removing T^2 and T*H from coeff_cut strictly changes the cut forecast
        coeff_cut = _cut_operator(fit_operator(series, variant="xro"))
        coeff_cut_lin = coeff_cut.copy()
        coeff_cut_lin[:, 0, 10:12] = 0.0
        cut_lin_seas = seasonal(forecast(coeff_cut_lin, init_a, origins))
        self.assertGreater(
            float(np.max(np.abs(out_a[:, :, 1] - cut_lin_seas))), 1e-4
        )

    def test_frozen_states_empty_batch_and_validation(self) -> None:
        beta = _make_ground_truth_beta(seed=15)
        series = _simulate_exact_xro_series(beta, n_time=180, noise_scale=0.03, seed=16)

        empty = frozen_states(
            series,
            np.empty((0, 10), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )
        self.assertEqual(empty.dtype, np.float32)
        self.assertEqual(empty.shape, (0, 22, 2))

        # Validation still runs on series / initial / origins even when n == 0
        with self.assertRaises(ValueError):
            frozen_states(
                series[:30],
                np.empty((0, 10), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        with self.assertRaises(ValueError):
            frozen_states(
                series,
                np.empty((0, 9), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        with self.assertRaises(ValueError):
            frozen_states(
                series,
                np.empty((0, 10), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            frozen_states(
                series,
                np.zeros((2, 10), dtype=np.float32),
                np.array([0], dtype=np.int64),
            )


class TestCrossfitStates(unittest.TestCase):
    """Cross-fold leakage, exact gap boundaries, folding, and recovery tests."""

    def test_exact_synthetic_recovery_every_fold_no_gap_bridging_phase_preserved(self) -> None:
        beta = _make_ground_truth_beta(seed=20)
        expected_coeff = _eval_beta_at_calendar_months(beta)
        n_time = 263  # non-multiple of 12
        series = _simulate_exact_xro_series(beta, n_time=n_time, noise_scale=0.0, seed=21)

        # Pick 67 contiguous origins and 5 folds -> block sizes [14, 14, 13, 13, 13]
        # Neither gap width nor excluded transition count is a multiple of 12.
        origins = np.arange(30, 97, dtype=np.int64)
        out = crossfit_states(series, origins, folds=5)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (origins.size, 22, 2))
        self.assertTrue(np.all(np.isfinite(out)))

        expected_cut = _cut_operator(expected_coeff)
        ref_full = seasonal(forecast(expected_coeff, series[origins], origins))
        ref_cut = seasonal(forecast(expected_cut, series[origins], origins))
        np.testing.assert_allclose(out[:, :, 0], ref_full, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out[:, :, 1], ref_cut, rtol=1e-5, atol=1e-5)

        # Verify each fold's masked fit independently recovers expected_coeff tightly
        all_t = np.arange(n_time - 1, dtype=np.intp)
        for block in np.array_split(origins, 5):
            lo = int(block[0]) - 2
            hi = int(block[-1]) + 24
            allowed_t = all_t[(all_t + 1 < lo) | (all_t > hi)]
            fitted = _fit_xro_masked(series, allowed_t)
            np.testing.assert_allclose(fitted, expected_coeff, rtol=1e-8, atol=1e-9)

    def test_no_temporal_leakage_from_excluded_interval(self) -> None:
        beta = _make_ground_truth_beta(seed=22)
        series = _simulate_exact_xro_series(beta, n_time=240, noise_scale=0.05, seed=23)
        origins = np.arange(10, 75, dtype=np.int64)  # 65 origins, 5 folds of 13
        folds = 5

        base = crossfit_states(series, origins, folds=folds)
        blocks = np.array_split(origins, folds)
        target_block = blocks[2]  # origins 36..48
        block_slice = slice(26, 39)
        lo = int(target_block[0]) - 2  # 34
        hi = int(target_block[-1]) + 24  # 72

        rng = np.random.default_rng(24)

        # (a) Perturb earlier excluded months [lo, block_start - 1] and future
        #     excluded months [block_end + 1, hi] -> entire target block unchanged.
        pert_outside_block = series.copy()
        pert_outside_block[lo : int(target_block[0])] += rng.uniform(
            -0.5, 0.5, size=(int(target_block[0]) - lo, 10)
        )
        pert_outside_block[int(target_block[-1]) + 1 : hi + 1] += rng.uniform(
            -0.5, 0.5, size=(hi - int(target_block[-1]), 10)
        )
        out_a = crossfit_states(pert_outside_block, origins, folds=folds)
        np.testing.assert_array_equal(out_a[block_slice], base[block_slice])

        # (b) Pick interior origin o in target_block and perturb ALL of [lo, hi]
        #     except series[o] itself (covering [lo, o-1] AND future [o+1, hi]).
        local_idx = 5
        o = int(target_block[local_idx])
        global_pos = 26 + local_idx
        pert_around_o = series.copy()
        for k in range(lo, hi + 1):
            if k != o:
                pert_around_o[k] = pert_around_o[k] + rng.uniform(-0.4, 0.4, size=10)
        out_b = crossfit_states(pert_around_o, origins, folds=folds)
        np.testing.assert_array_equal(out_b[global_pos], base[global_pos])

    def test_exact_boundary_inclusion_and_exclusion(self) -> None:
        beta = _make_ground_truth_beta(seed=25)
        series = _simulate_exact_xro_series(beta, n_time=240, noise_scale=0.05, seed=26)
        origins = np.arange(20, 80, dtype=np.int64)  # 60 origins, 5 folds of 12
        folds = 5

        base = crossfit_states(series, origins, folds=folds)
        target_block = np.array_split(origins, folds)[2]  # 44..55
        block_slice = slice(24, 36)
        lo = int(target_block[0]) - 2  # 42
        hi = int(target_block[-1]) + 24  # 79

        delta = np.array(
            [0.6, -0.5, 0.4, -0.6, 0.5, -0.4, 0.3, -0.5, 0.4, -0.3],
            dtype=np.float64,
        )

        # Perturbing lo only touches (lo-1)->lo and lo->(lo+1): both EXCLUDED
        s_lo = series.copy()
        s_lo[lo] += delta
        np.testing.assert_array_equal(
            crossfit_states(s_lo, origins, folds=folds)[block_slice],
            base[block_slice],
        )

        # Perturbing hi only touches (hi-1)->hi and hi->(hi+1): both EXCLUDED
        s_hi = series.copy()
        s_hi[hi] += delta
        np.testing.assert_array_equal(
            crossfit_states(s_hi, origins, folds=folds)[block_slice],
            base[block_slice],
        )

        # Perturbing lo-1 touches (lo-2)->(lo-1): INCLUDED -> target block MUST change
        s_lo_minus_1 = series.copy()
        s_lo_minus_1[lo - 1] += delta
        out_lo_minus_1 = crossfit_states(s_lo_minus_1, origins, folds=folds)[block_slice]
        self.assertGreater(
            float(np.max(np.abs(out_lo_minus_1 - base[block_slice]))), 1e-5
        )

        # Perturbing hi+1 touches (hi+1)->(hi+2): INCLUDED -> target block MUST change
        s_hi_plus_1 = series.copy()
        s_hi_plus_1[hi + 1] += delta
        out_hi_plus_1 = crossfit_states(s_hi_plus_1, origins, folds=folds)[block_slice]
        self.assertGreater(
            float(np.max(np.abs(out_hi_plus_1 - base[block_slice]))), 1e-5
        )

    def test_non_divisible_folds_empty_blocks_and_manual_match(self) -> None:
        beta = _make_ground_truth_beta(seed=27)
        series = _simulate_exact_xro_series(beta, n_time=912, noise_scale=0.05, seed=28)

        # Non-divisible length: 23 origins, 5 folds -> [5, 5, 5, 4, 4]
        origins = np.arange(2, 25, dtype=np.int64)
        out = crossfit_states(series, origins, folds=5)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (23, 22, 2))

        all_t = np.arange(series.shape[0] - 1, dtype=np.intp)
        manual_chunks = []
        for block in np.array_split(origins, 5):
            lo = int(block[0]) - 2
            hi = int(block[-1]) + 24
            allowed_t = all_t[(all_t + 1 < lo) | (all_t > hi)]
            c_full = _fit_xro_masked(series, allowed_t)
            c_cut = _cut_operator(c_full)
            f_seas = seasonal(forecast(c_full, series[block], block))
            c_seas = seasonal(forecast(c_cut, series[block], block))
            manual_chunks.append(np.stack((f_seas, c_seas), axis=-1))
        expected = np.concatenate(manual_chunks, axis=0)
        np.testing.assert_array_equal(out, expected)

        # folds > len(origins) produces empty blocks in np.array_split, which must be skipped
        short_origins = np.arange(10, 13, dtype=np.int64)  # 3 origins, 5 folds
        out_short = crossfit_states(series, short_origins, folds=5)
        self.assertEqual(out_short.shape, (3, 22, 2))
        self.assertEqual(out_short.dtype, np.float32)

        # Origins reaching exact boundary [2, T - 2]
        edge_origins = np.arange(2, series.shape[0] - 1, dtype=np.int64)
        out_edge = crossfit_states(series, edge_origins, folds=10)
        self.assertEqual(out_edge.shape, (edge_origins.size, 22, 2))
        self.assertTrue(np.all(np.isfinite(out_edge)))

    def test_crossfit_and_frozen_no_mutation_and_validation_errors(self) -> None:
        beta = _make_ground_truth_beta(seed=29)
        series = _simulate_exact_xro_series(beta, n_time=200, noise_scale=0.04, seed=30)
        origins = np.arange(10, 30, dtype=np.int64)
        initial = series[origins].astype(np.float32)

        series_copy = series.copy()
        origins_copy = origins.copy()
        initial_copy = initial.copy()

        np.random.seed(777)
        expected_np = np.random.random()
        torch.manual_seed(777)
        expected_torch = torch.rand(1).item()

        np.random.seed(777)
        torch.manual_seed(777)
        _ = crossfit_states(series, origins, folds=4)
        _ = frozen_states(series, initial, origins)
        self.assertEqual(np.random.random(), expected_np)
        self.assertEqual(torch.rand(1).item(), expected_torch)

        np.testing.assert_array_equal(series, series_copy)
        np.testing.assert_array_equal(origins, origins_copy)
        np.testing.assert_array_equal(initial, initial_copy)

        # Invalid series
        with self.assertRaises(ValueError):
            crossfit_states(series[:, :9], origins, folds=4)
        with self.assertRaises(ValueError):
            crossfit_states(series[:, 0], origins, folds=4)
        with self.assertRaises(ValueError):
            crossfit_states(series[:3], np.array([2], dtype=np.int64), folds=1)
        bad_series = series.copy()
        bad_series[5, 0] = np.nan
        with self.assertRaises(ValueError):
            crossfit_states(bad_series, origins, folds=4)

        # Invalid origins
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([], dtype=np.int64), folds=4)
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([1, 2, 3], dtype=np.int64), folds=2)
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([197, 198, 199], dtype=np.int64), folds=2)
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([10, 12, 13], dtype=np.int64), folds=2)
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([12, 11, 10], dtype=np.int64), folds=2)
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([10, 10, 11], dtype=np.int64), folds=2)
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([10.0, 11.0], dtype=np.float64), folds=2)
        with self.assertRaises(ValueError):
            crossfit_states(series, np.array([True, True], dtype=np.bool_), folds=2)
        with self.assertRaises(ValueError):
            crossfit_states(series, origins[:, np.newaxis], folds=4)

        # Invalid folds
        for bad_folds in (0, -2, True, False, 2.5, "4"):
            with self.assertRaises(ValueError):
                crossfit_states(series, origins, folds=bad_folds)  # type: ignore[arg-type]

        # Insufficient remaining transitions after gap exclusion -> rank deficiency / ValueError
        with self.assertRaises(ValueError):
            crossfit_states(series[:80], np.arange(2, 79, dtype=np.int64), folds=1)


class TestGate(unittest.TestCase):
    """Comprehensive tests for Gate across all 6 variants."""

    def test_variant_validation_state_dict_and_identical_init(self) -> None:
        for bad_variant in ("invalid", "", "DUAL", "full", None, 123):
            with self.assertRaises(ValueError):
                Gate(bad_variant)  # type: ignore[arg-type]

        expected_keys = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
        ref_state = None
        for variant in VALID_GATE_VARIANTS:
            torch.manual_seed(1234)
            gate = Gate(variant)
            sd = gate.state_dict()
            self.assertEqual(list(sd.keys()), expected_keys)
            self.assertEqual(tuple(sd["fc1.weight"].shape), (12, 13))
            self.assertEqual(tuple(sd["fc1.bias"].shape), (12,))
            self.assertEqual(tuple(sd["fc2.weight"].shape), (4, 12))
            self.assertEqual(tuple(sd["fc2.bias"].shape), (4,))
            self.assertTrue(torch.equal(sd["fc2.weight"], torch.zeros(4, 12)))
            self.assertTrue(
                torch.equal(sd["fc2.bias"], torch.tensor([2.0, 0.0, 0.0, 0.0]))
            )
            if ref_state is None:
                ref_state = {k: v.clone() for k, v in sd.items()}
            else:
                for k in expected_keys:
                    self.assertTrue(torch.equal(sd[k], ref_state[k]))

        # __init__ must not re-seed torch RNG or mutate numpy RNG
        np.random.seed(999)
        expected_np = np.random.random()
        np.random.seed(999)
        g1 = Gate("dual")
        g2 = Gate("dual")
        self.assertEqual(np.random.random(), expected_np)
        self.assertFalse(torch.equal(g1.fc1.weight, g2.fc1.weight))

    def test_initial_output_exact_weights_and_fc1_independence(self) -> None:
        ocean, physical, origin, states = _make_gate_inputs(batch_size=4, seed=41)
        e2 = math.exp(2.0)
        expected_init_w = {
            "static": [e2 / (e2 + 3.0), 1.0 / (e2 + 3.0), 1.0 / (e2 + 3.0), 1.0 / (e2 + 3.0)],
            "calendar": [e2 / (e2 + 3.0), 1.0 / (e2 + 3.0), 1.0 / (e2 + 3.0), 1.0 / (e2 + 3.0)],
            "dual": [e2 / (e2 + 3.0), 1.0 / (e2 + 3.0), 1.0 / (e2 + 3.0), 1.0 / (e2 + 3.0)],
            "full_only": [e2 / (e2 + 2.0), 1.0 / (e2 + 2.0), 0.0, 1.0 / (e2 + 2.0)],
            "cut_only": [e2 / (e2 + 2.0), 0.0, 1.0 / (e2 + 2.0), 1.0 / (e2 + 2.0)],
            "shrink": [e2 / (e2 + 1.0), 0.0, 0.0, 1.0 / (e2 + 1.0)],
        }

        for variant in VALID_GATE_VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(101)
                gate_a = Gate(variant)
                torch.manual_seed(202)
                gate_b = Gate(variant)

                yhat_a, w_a = gate_a(ocean, physical, origin, states)
                yhat_b, w_b = gate_b(ocean, physical, origin, states)

                self.assertEqual(yhat_a.shape, (4, 22))
                self.assertEqual(w_a.shape, (4, 22, 4))
                self.assertEqual(yhat_a.dtype, torch.float32)
                self.assertEqual(w_a.dtype, torch.float32)

                # Independent of fc1 random weights at initialization
                self.assertTrue(torch.equal(w_a, w_b))
                self.assertTrue(torch.equal(yhat_a, yhat_b))

                exp_w = torch.tensor(expected_init_w[variant], dtype=torch.float32)
                exp_w_full = exp_w.view(1, 1, 4).expand(4, 22, 4)
                np.testing.assert_allclose(
                    w_a.detach().numpy(), exp_w_full.numpy(), rtol=1e-6, atol=1e-6
                )
                self.assertTrue(bool(torch.all(w_a >= 0.0)))
                np.testing.assert_allclose(
                    w_a.sum(dim=-1).detach().numpy(),
                    np.ones((4, 22), dtype=np.float32),
                    rtol=1e-6,
                    atol=1e-6,
                )

                exp_yhat = (
                    exp_w[0] * ocean
                    + exp_w[1] * physical[:, :, 0]
                    + exp_w[2] * physical[:, :, 1]
                )
                np.testing.assert_allclose(
                    yhat_a.detach().numpy(), exp_yhat.numpy(), rtol=1e-6, atol=1e-6
                )

    def test_no_dropout_no_forward_rng_mutation_and_masking(self) -> None:
        ocean, physical, origin, states = _make_gate_inputs(batch_size=5, seed=42)
        for variant in VALID_GATE_VARIANTS:
            with self.subTest(variant=variant):
                gate = Gate(variant)
                _randomize_fc2(gate, seed=55)

                torch_state_before = torch.get_rng_state()
                np.random.seed(314)
                expected_np = np.random.random()

                np.random.seed(314)
                gate.train()
                yhat_train, w_train = gate(ocean, physical, origin, states)
                gate.eval()
                yhat_eval, w_eval = gate(ocean, physical, origin, states)

                self.assertTrue(torch.equal(torch.get_rng_state(), torch_state_before))
                self.assertEqual(np.random.random(), expected_np)
                self.assertTrue(torch.equal(yhat_train, yhat_eval))
                self.assertTrue(torch.equal(w_train, w_eval))

                self.assertTrue(bool(torch.all(w_eval >= 0.0)))
                np.testing.assert_allclose(
                    w_eval.sum(dim=-1).detach().numpy(),
                    np.ones((5, 22), dtype=np.float32),
                    rtol=1e-6,
                    atol=1e-6,
                )
                if variant == "full_only":
                    self.assertTrue(torch.equal(w_eval[:, :, 2], torch.zeros(5, 22)))
                elif variant == "cut_only":
                    self.assertTrue(torch.equal(w_eval[:, :, 1], torch.zeros(5, 22)))
                elif variant == "shrink":
                    self.assertTrue(torch.equal(w_eval[:, :, 1:3], torch.zeros(5, 22, 2)))
                else:
                    self.assertTrue(bool(torch.all(w_eval > 0.0)))

    def test_feature_zeroing_manual_features_and_state_sensitivity(self) -> None:
        ocean, physical, origin, states = _make_gate_inputs(batch_size=4, seed=43)

        # static: ignores origin and states (even NaN with requires_grad=True), constant across (b, l)
        g_static = Gate("static")
        _randomize_fc2(g_static, seed=60)
        states_nan = torch.full_like(states, float("nan"), requires_grad=True)
        origin_alt = origin + 5
        _, w_s1 = g_static(ocean, physical, origin, states)
        yhat_s2, w_s2 = g_static(ocean, physical, origin_alt, states_nan)
        self.assertTrue(torch.equal(w_s1, w_s2))
        self.assertTrue(torch.equal(w_s1, w_s1[0:1, 0:1, :].expand_as(w_s1)))
        yhat_s2.sum().backward()
        self.assertIsNone(states_nan.grad)

        # calendar: ignores states (even NaN with requires_grad=True), sensitive to origin & lead
        g_cal = Gate("calendar")
        _randomize_fc2(g_cal, seed=61)
        states_nan_c = torch.full_like(states, float("nan"), requires_grad=True)
        _, w_c1 = g_cal(ocean, physical, origin, states)
        yhat_c2, w_c2 = g_cal(ocean, physical, origin, states_nan_c)
        self.assertTrue(torch.equal(w_c1, w_c2))
        yhat_c2.sum().backward()
        self.assertIsNone(states_nan_c.grad)
        _, w_c_diff_orig = g_cal(ocean, physical, origin + 3, states)
        self.assertGreater(float(torch.max(torch.abs(w_c1 - w_c_diff_orig))), 1e-4)
        self.assertGreater(float(torch.max(torch.abs(w_c1[:, 0, :] - w_c1[:, -1, :]))), 1e-4)

        # dual: exact manual 13-feature match + sensitivity ONLY to T, H, dT, dH
        g_dual = Gate("dual")
        _randomize_fc2(g_dual, seed=62)
        _, w_dual = g_dual(ocean, physical, origin, states)

        # Independent manual feature check
        leads = torch.arange(2, 24, dtype=torch.int64)
        manual_feat = torch.empty((4, 22, 13), dtype=torch.float32)
        for b in range(4):
            m_o = int(origin[b].item()) % 12
            th_o = 2.0 * math.pi * m_o / 12.0
            t_last = states[b, 2, 0].item()
            h_last = states[b, 2, 1].item()
            dt = t_last - states[b, 0, 0].item()
            dh = h_last - states[b, 0, 1].item()
            for l_idx in range(22):
                lead = int(leads[l_idx].item())
                m_t = (int(origin[b].item()) + lead) % 12
                th_t = 2.0 * math.pi * m_t / 12.0
                manual_feat[b, l_idx] = torch.tensor(
                    [
                        (lead - 12.5) / 10.5,
                        math.sin(th_o),
                        math.cos(th_o),
                        math.sin(2.0 * th_o),
                        math.cos(2.0 * th_o),
                        math.sin(th_t),
                        math.cos(th_t),
                        math.sin(2.0 * th_t),
                        math.cos(2.0 * th_t),
                        t_last,
                        h_last,
                        dt,
                        dh,
                    ],
                    dtype=torch.float32,
                )
        manual_w = torch.softmax(
            g_dual.fc2(g_dual.act(g_dual.fc1(manual_feat))), dim=-1
        )
        np.testing.assert_allclose(
            w_dual.detach().numpy(), manual_w.detach().numpy(), rtol=1e-6, atol=1e-6
        )

        # Middle frame and states 2..9 (even NaN) must not affect dual
        states_junk = states.clone()
        states_junk[:, 1, :] = float("nan")
        states_junk[:, :, 2:] = float("nan")
        _, w_junk = g_dual(ocean, physical, origin, states_junk)
        self.assertTrue(torch.equal(w_dual, w_junk))

        # Each of T_last, H_last, T_first (dT), H_first (dH) must affect weights
        for frame_idx, state_idx in ((2, 0), (2, 1), (0, 0), (0, 1)):
            s_pert = states.clone()
            s_pert[:, frame_idx, state_idx] += 1.5
            _, w_pert = g_dual(ocean, physical, origin, s_pert)
            self.assertGreater(float(torch.max(torch.abs(w_pert - w_dual))), 1e-4)

    def test_disabled_branch_zero_leakage_forward_and_backward(self) -> None:
        ocean, physical_clean, origin, states = _make_gate_inputs(batch_size=4, seed=44)
        poison = torch.tensor(
            [[float("nan"), float("inf"), float("-inf"), 1e30]],
            dtype=torch.float32,
        ).repeat(4, 6)[:, :22]

        # full_only: poison cut (col 1)
        g_full = Gate("full_only")
        _randomize_fc2(g_full, seed=70)
        yhat_ref_full, _ = g_full(ocean, physical_clean, origin, states)

        phys_f_poison = physical_clean.clone()
        phys_f_poison[:, :, 1] = poison
        phys_f_poison.requires_grad_(True)
        ocean_f = ocean.clone().requires_grad_(True)
        yhat_f, _ = g_full(ocean_f, phys_f_poison, origin, states)
        self.assertTrue(bool(torch.all(torch.isfinite(yhat_f))))
        self.assertTrue(torch.equal(yhat_f.detach(), yhat_ref_full.detach()))
        yhat_f.sum().backward()
        self.assertTrue(bool(torch.all(torch.isfinite(ocean_f.grad))))
        self.assertTrue(bool(torch.all(torch.isfinite(phys_f_poison.grad[:, :, 0]))))
        self.assertTrue(
            torch.equal(phys_f_poison.grad[:, :, 1], torch.zeros(4, 22))
        )

        # Also check separate stacked leaf tensors for full_only
        g_full.zero_grad()
        p0 = physical_clean[:, :, 0].clone().requires_grad_(True)
        p1 = poison.clone().requires_grad_(True)
        yhat_f2, _ = g_full(ocean, torch.stack((p0, p1), dim=-1), origin, states)
        yhat_f2.sum().backward()
        self.assertTrue(bool(torch.all(torch.isfinite(p0.grad))))
        self.assertTrue(torch.equal(p1.grad, torch.zeros(4, 22)))

        # cut_only: poison full (col 0)
        g_cut = Gate("cut_only")
        _randomize_fc2(g_cut, seed=71)
        yhat_ref_cut, _ = g_cut(ocean, physical_clean, origin, states)

        phys_c_poison = physical_clean.clone()
        phys_c_poison[:, :, 0] = poison
        phys_c_poison.requires_grad_(True)
        yhat_c, _ = g_cut(ocean, phys_c_poison, origin, states)
        self.assertTrue(bool(torch.all(torch.isfinite(yhat_c))))
        self.assertTrue(torch.equal(yhat_c.detach(), yhat_ref_cut.detach()))
        yhat_c.sum().backward()
        self.assertTrue(
            torch.equal(phys_c_poison.grad[:, :, 0], torch.zeros(4, 22))
        )
        self.assertTrue(bool(torch.all(torch.isfinite(phys_c_poison.grad[:, :, 1]))))

        # shrink: poison BOTH full and cut
        g_shrink = Gate("shrink")
        _randomize_fc2(g_shrink, seed=72)
        yhat_ref_shrink, _ = g_shrink(ocean, physical_clean, origin, states)

        phys_s_poison = torch.stack((poison, poison), dim=-1).requires_grad_(True)
        yhat_s, _ = g_shrink(ocean, phys_s_poison, origin, states)
        self.assertTrue(bool(torch.all(torch.isfinite(yhat_s))))
        self.assertTrue(torch.equal(yhat_s.detach(), yhat_ref_shrink.detach()))
        yhat_s.sum().backward()
        self.assertIsNone(phys_s_poison.grad)

    def test_exact_12_month_periodicity(self) -> None:
        ocean, physical, _, states = _make_gate_inputs(batch_size=5, seed=45)
        origin = torch.tensor([0, 3, 7, 11, 25], dtype=torch.int64)
        for variant in VALID_GATE_VARIANTS:
            with self.subTest(variant=variant):
                gate = Gate(variant)
                _randomize_fc2(gate, seed=75)
                yhat_0, w_0 = gate(ocean, physical, origin, states)
                for shift in (12, 120, -12, -36):
                    yhat_s, w_s = gate(ocean, physical, origin + shift, states)
                    self.assertTrue(torch.equal(w_0, w_s))
                    self.assertTrue(torch.equal(yhat_0, yhat_s))

    def test_gradient_flow_and_zero_grad_on_masked_heads(self) -> None:
        ocean_base, physical, origin, states = _make_gate_inputs(batch_size=5, seed=46)
        masked_rows = {
            "static": (),
            "calendar": (),
            "dual": (),
            "full_only": (2,),
            "cut_only": (1,),
            "shrink": (1, 2),
        }
        for variant in VALID_GATE_VARIANTS:
            with self.subTest(variant=variant):
                gate = Gate(variant)
                _randomize_fc2(gate, seed=80)
                ocean = ocean_base.clone().requires_grad_(True)

                yhat, weights = gate(ocean, physical, origin, states)
                loss = (yhat ** 2).mean()
                loss.backward()

                self.assertIsNotNone(ocean.grad)
                self.assertTrue(bool(torch.all(torch.isfinite(ocean.grad))))
                self.assertGreater(float(ocean.grad.abs().max()), 1e-6)

                for name, param in gate.named_parameters():
                    self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
                    self.assertTrue(bool(torch.all(torch.isfinite(param.grad))))

                self.assertGreater(float(gate.fc1.bias.grad.abs().max()), 1e-6)
                if variant == "static":
                    self.assertTrue(
                        torch.equal(gate.fc1.weight.grad, torch.zeros_like(gate.fc1.weight))
                    )
                else:
                    self.assertGreater(float(gate.fc1.weight.grad.abs().max()), 1e-6)

                for row in range(4):
                    if row in masked_rows[variant]:
                        self.assertTrue(
                            torch.equal(
                                gate.fc2.weight.grad[row], torch.zeros(12)
                            )
                        )
                        self.assertEqual(float(gate.fc2.bias.grad[row].item()), 0.0)
                    else:
                        self.assertGreater(
                            float(gate.fc2.weight.grad[row].abs().max()), 1e-6
                        )

                # Backward directly through weights must also stay finite
                gate.zero_grad()
                _, w2 = gate(ocean_base, physical, origin, states)
                (w2 * torch.tensor([1.0, 2.0, 3.0, 4.0])).sum().backward()
                for param in gate.parameters():
                    self.assertTrue(bool(torch.all(torch.isfinite(param.grad))))

    def test_empty_batch_double_dtype_and_validation_errors(self) -> None:
        # Empty batch across all variants
        empty_ocean = torch.empty((0, 22), dtype=torch.float32)
        empty_phys = torch.empty((0, 22, 2), dtype=torch.float32)
        empty_orig = torch.empty((0,), dtype=torch.int64)
        empty_states = torch.empty((0, 3, 10), dtype=torch.float32)
        for variant in VALID_GATE_VARIANTS:
            gate = Gate(variant)
            yhat, weights = gate(empty_ocean, empty_phys, empty_orig, empty_states)
            self.assertEqual(yhat.shape, (0, 22))
            self.assertEqual(weights.shape, (0, 22, 4))
            self.assertEqual(yhat.dtype, torch.float32)
            self.assertEqual(weights.dtype, torch.float32)

        # Float64 support
        ocean64, phys64, orig64, states64 = _make_gate_inputs(
            batch_size=3, seed=47, dtype=torch.float64
        )
        g64 = Gate("dual").double()
        yhat64, w64 = g64(ocean64, phys64, orig64, states64)
        self.assertEqual(yhat64.dtype, torch.float64)
        self.assertEqual(w64.dtype, torch.float64)

        # Validation errors
        gate = Gate("dual")
        ocean, physical, origin, states = _make_gate_inputs(batch_size=3, seed=48)

        # origin must strictly be torch.int64
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin.to(torch.int32), states)
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin.to(torch.float32), states)
        with self.assertRaises(ValueError):
            gate(ocean, physical, torch.tensor([True, False, True]), states)
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin.numpy(), states)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin.unsqueeze(1), states)

        # Bad ocean / physical / states shapes and dtypes
        with self.assertRaises(ValueError):
            gate(ocean[:, :21], physical, origin, states)
        with self.assertRaises(ValueError):
            gate(ocean.to(torch.int64), physical, origin, states)
        with self.assertRaises(ValueError):
            gate(ocean, physical[:, :, :1], origin, states)
        with self.assertRaises(ValueError):
            gate(ocean, physical.to(torch.int64), origin, states)
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin, states[:, :2, :])
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin, states[:, :, :9])
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin, states.to(torch.int64))

        # Batch size mismatches
        with self.assertRaises(ValueError):
            gate(ocean[:2], physical, origin, states)
        with self.assertRaises(ValueError):
            gate(ocean, physical[:2], origin, states)
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin[:2], states)
        with self.assertRaises(ValueError):
            gate(ocean, physical, origin, states[:2])


if __name__ == "__main__":
    unittest.main()
