"""Unit tests for the deterministic 10-state XRO model (models/recharge.py)."""

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name == "numpy":
        raise unittest.SkipTest("numpy is not available") from exc
    raise

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.recharge import fit_operator, forecast, seasonal


def _harmonic_basis(theta: np.ndarray) -> np.ndarray:
    """Evaluate [1, cos(t), sin(t), cos(2t), sin(2t)] for test fixtures."""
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


def _make_ground_truth_beta(variant: str, seed: int = 2024) -> np.ndarray:
    """Build a stable, full-rank 5-harmonic ground-truth operator beta (10, 13, 5)."""
    rng = np.random.default_rng(seed)
    beta = np.zeros((10, 13, 5), dtype=np.float64)

    # Distinct angular frequencies strictly inside (0, pi) so linear modes,
    # quadratic harmonics (2*w0, 2*w2), and annual/semiannual sidebands are
    # spectrally disjoint and yield a well-conditioned design matrix.
    freqs = (0.41, 1.19, 1.67, 2.23, 2.71)
    extra_damp = 0.06
    n_pairs = 1 if variant == "ro" else 5

    for k in range(n_pairs):
        w = freqs[k]
        d_exact = 12.0 * (1.0 - np.sqrt(1.0 - (w / 12.0) ** 2))
        i0 = 2 * k
        i1 = 2 * k + 1
        beta[i0, i0, 0] = -(d_exact + extra_damp)
        beta[i1, i1, 0] = -(d_exact + extra_damp)
        beta[i0, i1, 0] = w
        beta[i1, i0, 0] = -w

        # Skew-symmetric annual + semiannual modulation (large enough to make
        # the half-month midpoint phase shift unmistakable).
        mod = np.array([0.05, -0.04, 0.03, -0.02], dtype=np.float64) * (
            1.0 - 0.1 * k
        )
        beta[i0, i1, 1:] += mod
        beta[i1, i0, 1:] -= mod

    if variant == "ro":
        beta[:2, :2, :] += rng.uniform(-0.0006, 0.0006, size=(2, 2, 5))
    else:
        beta[:, :10, :] += rng.uniform(-0.0006, 0.0006, size=(10, 10, 5))

    if variant in ("xro", "ro"):
        beta[0, 10, :] = np.array(
            [0.0025, -0.0018, 0.0014, -0.0011, 0.0009], dtype=np.float64
        )
        beta[0, 11, :] = np.array(
            [-0.0022, 0.0016, -0.0013, 0.0010, -0.0008], dtype=np.float64
        )
    if variant == "xro":
        beta[5, 12, :] = np.array(
            [0.0020, 0.0015, -0.0017, -0.0009, 0.0012], dtype=np.float64
        )

    return beta


def _eval_beta_at_calendar_months(beta: np.ndarray) -> np.ndarray:
    """Evaluate harmonic operator beta (10, 13, 5) at theta = 2*pi*m/12."""
    theta_eval = 2.0 * np.pi * np.arange(12, dtype=np.float64) / 12.0
    basis_eval = _harmonic_basis(theta_eval)
    return np.einsum("mh,ech->mec", basis_eval, beta)


def _simulate_exact_forward_difference(
    beta: np.ndarray,
    n_time: int,
    variant: str,
    seed: int = 99,
) -> np.ndarray:
    """Generate an exact forward-difference trajectory matching midpoint phase."""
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
        series[t + 1] = xt + (op_t @ feat) / 12.0
        if variant == "ro":
            series[t + 1, 2:] = rng.normal(scale=1.5, size=8)

    return series


def _make_damped_nonlinear_coeff(seed: int = 7) -> np.ndarray:
    """Create a realistic damped 10-state seasonal nonlinear operator."""
    rng = np.random.default_rng(seed)
    coeff = np.zeros((12, 10, 13), dtype=np.float64)
    theta = 2.0 * np.pi * np.arange(12, dtype=np.float64) / 12.0

    # Weak inter-basin couplings
    base_coupling = rng.uniform(-0.08, 0.08, size=(10, 10))
    for m in range(12):
        coeff[m, :, :10] = base_coupling * (1.0 + 0.15 * np.cos(theta[m]))

    # Strong diagonal damping across all 10 states
    diag_rates = np.array(
        [-1.4, -1.0, -1.8, -1.6, -1.5, -2.0, -1.7, -1.5, -1.8, -1.6],
        dtype=np.float64,
    )
    for s in range(10):
        coeff[:, s, s] = diag_rates[s] + 0.2 * np.cos(theta + 0.3 * s)

    # Recharge-oscillator coupling between T and H
    coeff[:, 0, 1] = 1.6 + 0.25 * np.sin(theta)
    coeff[:, 1, 0] = -1.6 + 0.20 * np.cos(theta)

    # Modest nonlinear feedbacks in allowed positions
    coeff[:, 0, 10] = 0.08 * np.cos(theta)
    coeff[:, 0, 11] = -0.06 * np.sin(theta)
    coeff[:, 5, 12] = 0.05 * np.cos(2.0 * theta)
    return coeff


class TestRechargeConstantValues(unittest.TestCase):
    """Constant-state invariance checks."""

    def test_zero_coeff_preserves_initial_state(self) -> None:
        coeff = np.zeros((12, 10, 13), dtype=np.float64)
        # Dyadic initial states allow exact equality verification
        initial_exact = np.array(
            [
                [0.5, -1.25, 0.0, 2.0, -0.75, 1.5, -0.25, 0.125, -3.5, 4.0],
                [-2.0, 0.5, 1.0, -0.5, 0.25, -1.0, 0.75, -0.5, 1.25, -0.125],
            ],
            dtype=np.float64,
        )
        origin = np.array([0, 7], dtype=np.int64)

        traj = forecast(coeff, initial_exact, origin)
        self.assertEqual(traj.dtype, np.float64)
        self.assertEqual(traj.shape, (2, 24, 10))
        expected_traj = np.broadcast_to(initial_exact[:, np.newaxis, :], (2, 24, 10))
        np.testing.assert_array_equal(traj, expected_traj)

        seas = seasonal(traj)
        self.assertEqual(seas.dtype, np.float32)
        self.assertEqual(seas.shape, (2, 22))
        expected_seas = np.broadcast_to(
            initial_exact[:, :1].astype(np.float32), (2, 22)
        )
        np.testing.assert_array_equal(seas, expected_seas)

        # Arbitrary random initial states
        rng = np.random.default_rng(101)
        initial_rand = rng.normal(scale=1.5, size=(5, 10))
        origin_rand = np.array([0, 3, 6, 9, 11], dtype=np.int64)
        traj_rand = forecast(coeff, initial_rand, origin_rand)
        np.testing.assert_allclose(
            traj_rand,
            np.broadcast_to(initial_rand[:, np.newaxis, :], (5, 24, 10)),
            rtol=1e-14,
            atol=1e-15,
        )
        seas_rand = seasonal(traj_rand)
        self.assertEqual(seas_rand.dtype, np.float32)
        np.testing.assert_allclose(
            seas_rand,
            np.broadcast_to(initial_rand[:, :1].astype(np.float32), (5, 22)),
            rtol=1e-6,
            atol=1e-7,
        )

    def test_zero_initial_state_stays_zero(self) -> None:
        rng = np.random.default_rng(102)
        coeff = rng.normal(scale=0.5, size=(12, 10, 13))
        initial = np.zeros((4, 10), dtype=np.float64)
        origin = np.array([0, 4, 8, 11], dtype=np.int64)

        traj = forecast(coeff, initial, origin)
        self.assertEqual(traj.dtype, np.float64)
        np.testing.assert_array_equal(traj, np.zeros((4, 24, 10), dtype=np.float64))

        seas = seasonal(traj)
        self.assertEqual(seas.dtype, np.float32)
        np.testing.assert_array_equal(seas, np.zeros((4, 22), dtype=np.float32))


class TestRechargeAnalyticalDecay(unittest.TestCase):
    """Analytical exponential decay and sub-monthly Euler carry checks."""

    def test_exact_euler_closed_form_and_continuous_limit(self) -> None:
        rates = np.array(
            [1.2, 0.8, 0.5, 1.5, 0.3, 2.0, 0.6, 1.1, 0.9, 1.4],
            dtype=np.float64,
        )
        coeff = np.zeros((12, 10, 13), dtype=np.float64)
        for s in range(10):
            coeff[:, s, s] = -rates[s]

        initial = np.array(
            [
                [2.0, -1.5, 1.0, 0.5, -0.8, 1.2, -0.4, 0.9, -1.1, 0.7],
                [-1.3, 0.6, -0.9, 1.4, 0.3, -0.7, 1.1, -0.2, 0.8, -1.6],
            ],
            dtype=np.float64,
        )
        origin = np.array([0, 11], dtype=np.int64)
        traj = forecast(coeff, initial, origin)

        # Exact closed-form 10-substep explicit Euler monthly mean with end-state carry
        r = 1.0 - rates / 120.0  # shape (10,)
        substep_powers = r[np.newaxis, :] ** np.arange(1, 11, dtype=np.float64)[:, np.newaxis]
        mean_factor = np.mean(substep_powers, axis=0)  # shape (10,)
        leads = np.arange(24, dtype=np.float64)[:, np.newaxis]  # (24, 1)
        carry_factor = (r[np.newaxis, :] ** (10.0 * leads)) * mean_factor[np.newaxis, :]
        expected_euler = initial[:, np.newaxis, :] * carry_factor[np.newaxis, :, :]

        np.testing.assert_allclose(traj, expected_euler, rtol=1e-13, atol=1e-14)

        # Explicitly verify that end-state carry differs materially from mean carry
        wrong_mean_carry = (mean_factor[np.newaxis, :] ** (leads + 1.0))
        wrong_traj = initial[:, np.newaxis, :] * wrong_mean_carry[np.newaxis, :, :]
        self.assertGreater(np.max(np.abs(traj[:, -1, 0] - wrong_traj[:, -1, 0])), 0.1)

        # Continuous monthly-averaged analytical exponential decay
        t0 = leads / 12.0
        t1 = (leads + 1.0) / 12.0
        cont_factor = (12.0 / rates[np.newaxis, :]) * (
            np.exp(-rates[np.newaxis, :] * t0) - np.exp(-rates[np.newaxis, :] * t1)
        )
        expected_cont = initial[:, np.newaxis, :] * cont_factor[np.newaxis, :, :]
        np.testing.assert_allclose(traj, expected_cont, rtol=0.05, atol=0.02)
        # Tighter O(dt) bound on Nino3.4 (a = 1.2)
        np.testing.assert_allclose(
            traj[:, :, 0], expected_cont[:, :, 0], rtol=0.02, atol=0.015
        )

        # Seasonal 3-month rolling mean at L2..L23 in float32
        seas = seasonal(traj)
        self.assertEqual(seas.dtype, np.float32)
        self.assertEqual(seas.shape, (2, 22))
        expected_seas = (
            (
                expected_euler[:, :-2, 0]
                + expected_euler[:, 1:-1, 0]
                + expected_euler[:, 2:, 0]
            )
            / 3.0
        ).astype(np.float32)
        np.testing.assert_allclose(seas, expected_seas, rtol=1e-6, atol=1e-6)


class TestRechargeCrossYearIndexing(unittest.TestCase):
    """Cross-year calendar indexing, pulse timing, and batch grouping checks."""

    def test_december_and_multiyear_origins_match_and_wrap(self) -> None:
        coeff = _make_damped_nonlinear_coeff(seed=31)
        x0 = np.array(
            [0.9, -0.4, 0.3, -0.2, 0.5, -0.6, 0.2, -0.1, 0.4, -0.3],
            dtype=np.float64,
        )
        initial = np.tile(x0, (4, 1))
        origin = np.array([11, 23, 1211, 11 + 12 * 500], dtype=np.int64)

        traj = forecast(coeff, initial, origin)
        for i in range(1, 4):
            np.testing.assert_allclose(traj[i], traj[0], rtol=1e-14, atol=1e-14)

        # Independent reference integration stepping Dec(11)->Jan(0)->Feb(1)->...
        x = x0.copy()
        ref = np.empty((24, 10), dtype=np.float64)
        for lead_idx in range(24):
            m = (11 + lead_idx) % 12
            month_sum = np.zeros(10, dtype=np.float64)
            for _ in range(10):
                feat = np.empty(13, dtype=np.float64)
                feat[:10] = x
                feat[10] = x[0] * x[0]
                feat[11] = x[0] * x[1]
                feat[12] = x[5] * x[5]
                x = x + (coeff[m] @ feat) / 120.0
                month_sum += x
            ref[lead_idx] = month_sum / 10.0

        np.testing.assert_allclose(traj[0], ref, rtol=1e-14, atol=1e-14)

    def test_month_localized_pulse_operator_timing(self) -> None:
        # Nonzero operator ONLY in January (calendar month m = 0)
        coeff = np.zeros((12, 10, 13), dtype=np.float64)
        a = 1.2
        coeff[0, 0, 0] = -a
        r = 1.0 - a / 120.0
        r10 = r ** 10
        pulse_mean = float(np.mean(r ** np.arange(1, 11, dtype=np.float64)))

        origins = np.array([0, 1, 10, 11, 23], dtype=np.int64)
        initial = np.zeros((origins.size, 10), dtype=np.float64)
        initial[:, 0] = 1.0

        traj = forecast(coeff, initial, origins)

        for b_idx, orig in enumerate(origins):
            m0 = int(orig % 12)
            state = 1.0
            expected = np.empty(24, dtype=np.float64)
            for lead_idx in range(24):
                if (m0 + lead_idx) % 12 == 0:
                    expected[lead_idx] = state * pulse_mean
                    state = state * r10
                else:
                    expected[lead_idx] = state
            np.testing.assert_allclose(
                traj[b_idx, :, 0], expected, rtol=1e-13, atol=1e-14
            )
            np.testing.assert_array_equal(
                traj[b_idx, :, 1:], np.zeros((24, 9), dtype=np.float64)
            )

    def test_mixed_origin_batch_matches_single_sample_and_empty_batch(self) -> None:
        coeff = _make_damped_nonlinear_coeff(seed=32)
        rng = np.random.default_rng(33)
        origins = np.array(
            [11, 0, 25, 11, 5, 36, 12, 7, 19, 2, 14, 9, 3, 4, 6, 8, 10],
            dtype=np.int64,
        )
        initial = rng.uniform(-0.8, 0.8, size=(origins.size, 10))

        batch_traj = forecast(coeff, initial, origins)
        self.assertEqual(batch_traj.shape, (origins.size, 24, 10))
        self.assertEqual(batch_traj.dtype, np.float64)

        for i in range(origins.size):
            single = forecast(coeff, initial[i : i + 1], origins[i : i + 1])
            np.testing.assert_allclose(
                batch_traj[i], single[0], rtol=1e-13, atol=1e-14
            )

        # Empty batch handling
        empty_init = np.empty((0, 10), dtype=np.float64)
        empty_orig = np.empty((0,), dtype=np.int64)
        empty_traj = forecast(coeff, empty_init, empty_orig)
        self.assertEqual(empty_traj.shape, (0, 24, 10))
        self.assertEqual(empty_traj.dtype, np.float64)

        empty_seas = seasonal(empty_traj)
        self.assertEqual(empty_seas.shape, (0, 22))
        self.assertEqual(empty_seas.dtype, np.float32)


class TestRechargeFitReconstruction(unittest.TestCase):
    """Exact operator recovery, phase convention, and no-wrap checks."""

    def test_exact_reconstruction_all_variants_and_non_multiple_of_12(self) -> None:
        n_time = 247  # 20 years + 7 months (non-multiple of 12)
        for variant in ("xro", "linear", "ro"):
            with self.subTest(variant=variant):
                beta_true = _make_ground_truth_beta(variant=variant, seed=2024)
                expected_coeff = _eval_beta_at_calendar_months(beta_true)
                series = _simulate_exact_forward_difference(
                    beta_true, n_time=n_time, variant=variant, seed=99
                )

                # Confirm large gap between final and initial state so any
                # erroneous wrap-around would severely corrupt the fit.
                self.assertGreater(
                    float(np.linalg.norm(series[-1, :2] - series[0, :2])), 0.4
                )

                fitted = fit_operator(series, variant=variant)
                self.assertEqual(fitted.dtype, np.float64)
                self.assertEqual(fitted.shape, (12, 10, 13))
                np.testing.assert_allclose(
                    fitted, expected_coeff, rtol=1e-9, atol=1e-10
                )

                # Confirm that evaluating at the midpoint training phase instead
                # of calendar-month phase would NOT match the fitted operator.
                theta_mid = (
                    2.0 * np.pi * (np.arange(12, dtype=np.float64) + 0.5) / 12.0
                )
                mid_coeff = np.einsum(
                    "mh,ech->mec", _harmonic_basis(theta_mid), beta_true
                )
                self.assertGreater(float(np.max(np.abs(fitted - mid_coeff))), 1e-2)


class TestRechargeRestrictionsAndRank(unittest.TestCase):
    """Nonlinear sparsity restrictions and rank-deficiency enforcement."""

    def test_nonlinear_and_variant_sparsity_restrictions(self) -> None:
        beta_xro = _make_ground_truth_beta(variant="xro", seed=50)
        series = _simulate_exact_forward_difference(
            beta_xro, n_time=247, variant="xro", seed=51
        )

        coeff_xro = fit_operator(series, variant="xro")
        np.testing.assert_array_equal(
            coeff_xro[:, 1:, 10], np.zeros((12, 9), dtype=np.float64)
        )
        np.testing.assert_array_equal(
            coeff_xro[:, 1:, 11], np.zeros((12, 9), dtype=np.float64)
        )
        non_iod_rows = [0, 1, 2, 3, 4, 6, 7, 8, 9]
        np.testing.assert_array_equal(
            coeff_xro[:, non_iod_rows, 12], np.zeros((12, 9), dtype=np.float64)
        )
        self.assertGreater(float(np.max(np.abs(coeff_xro[:, 0, 10]))), 1e-3)
        self.assertGreater(float(np.max(np.abs(coeff_xro[:, 0, 11]))), 1e-3)
        self.assertGreater(float(np.max(np.abs(coeff_xro[:, 5, 12]))), 1e-3)

        coeff_lin = fit_operator(series, variant="linear")
        np.testing.assert_array_equal(
            coeff_lin[:, :, 10:], np.zeros((12, 10, 3), dtype=np.float64)
        )

        coeff_ro = fit_operator(series, variant="ro")
        np.testing.assert_array_equal(
            coeff_ro[:, 0, 2:10], np.zeros((12, 8), dtype=np.float64)
        )
        np.testing.assert_array_equal(
            coeff_ro[:, 0, 12], np.zeros((12,), dtype=np.float64)
        )
        np.testing.assert_array_equal(
            coeff_ro[:, 1, 2:], np.zeros((12, 11), dtype=np.float64)
        )
        np.testing.assert_array_equal(
            coeff_ro[:, 2:, :], np.zeros((12, 8, 13), dtype=np.float64)
        )

    def test_rank_deficiency_raises_value_error(self) -> None:
        beta_xro = _make_ground_truth_beta(variant="xro", seed=60)
        series = _simulate_exact_forward_difference(
            beta_xro, n_time=247, variant="xro", seed=61
        )

        # Insufficient time steps (n_steps < n_params)
        with self.assertRaises(ValueError):
            fit_operator(series[:60], variant="xro")  # 59 < 60
        with self.assertRaises(ValueError):
            fit_operator(series[:50], variant="linear")  # 49 < 50
        with self.assertRaises(ValueError):
            fit_operator(series[:20], variant="ro")  # 19 < 20

        # Zero column in xro and linear
        s_zero = series.copy()
        s_zero[:, 3] = 0.0
        with self.assertRaises(ValueError):
            fit_operator(s_zero, variant="xro")
        with self.assertRaises(ValueError):
            fit_operator(s_zero, variant="linear")

        # Duplicate / collinear columns in xro and linear
        s_dup = series.copy()
        s_dup[:, 4] = 2.0 * s_dup[:, 2]
        with self.assertRaises(ValueError):
            fit_operator(s_dup, variant="xro")
        with self.assertRaises(ValueError):
            fit_operator(s_dup, variant="linear")

        # Collinear T and H or zero T in ro
        s_ro_collinear = series.copy()
        s_ro_collinear[:, 1] = 3.0 * s_ro_collinear[:, 0]
        with self.assertRaises(ValueError):
            fit_operator(s_ro_collinear, variant="ro")

        s_ro_zero = series.copy()
        s_ro_zero[:, 0] = 0.0
        with self.assertRaises(ValueError):
            fit_operator(s_ro_zero, variant="ro")


class TestRechargeNoExternalInfluence(unittest.TestCase):
    """RO mode isolation and immutability / no side-effect checks."""

    def test_ro_fit_and_forecast_ignore_extra_modes(self) -> None:
        beta_ro = _make_ground_truth_beta(variant="ro", seed=70)
        series_base = _simulate_exact_forward_difference(
            beta_ro, n_time=247, variant="ro", seed=71
        )

        coeff_base = fit_operator(series_base, variant="ro")

        # Extra modes all zero (must NOT cause rank deficiency for ro)
        series_zero_extra = series_base.copy()
        series_zero_extra[:, 2:] = 0.0
        coeff_zero_extra = fit_operator(series_zero_extra, variant="ro")
        np.testing.assert_array_equal(coeff_base, coeff_zero_extra)

        # Extra modes huge finite values (must NOT overflow IOD^2 or targets for ro)
        rng = np.random.default_rng(72)
        series_huge_extra = series_base.copy()
        series_huge_extra[:, 2:] = rng.uniform(-1e307, 1e307, size=(247, 8))
        coeff_huge_extra = fit_operator(series_huge_extra, variant="ro")
        np.testing.assert_array_equal(coeff_base, coeff_huge_extra)

        # Forecast under RO: perturbing initial[:, 2:] must not affect states 0..1
        init_a = np.zeros((4, 10), dtype=np.float64)
        init_a[:, :2] = np.array(
            [[0.8, -0.3], [-0.6, 0.5], [0.4, 0.7], [-0.9, -0.2]],
            dtype=np.float64,
        )
        init_b = init_a.copy()
        init_b[:, 2:] = np.array(
            [
                [10.0, -25.0, 3.0, 1e200, -5.0, 12.0, -8.0, 4.0],
                [-1e200, 7.0, -9.0, 2.0, 15.0, -3.0, 6.0, -11.0],
                [5.0, 5.0, 5.0, -1e200, 5.0, 5.0, 5.0, 5.0],
                [-2.0, 4.0, -6.0, 8.0, -10.0, 12.0, -14.0, 16.0],
            ],
            dtype=np.float64,
        )
        origins = np.array([0, 4, 8, 11], dtype=np.int64)

        traj_a = forecast(coeff_base, init_a, origins)
        traj_b = forecast(coeff_base, init_b, origins)

        np.testing.assert_array_equal(traj_a[:, :, :2], traj_b[:, :, :2])
        np.testing.assert_allclose(
            traj_b[:, :, 2:],
            np.broadcast_to(init_b[:, np.newaxis, 2:], (4, 24, 8)),
            rtol=1e-14,
            atol=1e-14,
        )
        np.testing.assert_array_equal(seasonal(traj_a), seasonal(traj_b))

    def test_no_input_mutation_and_no_global_rng_mutation(self) -> None:
        beta_xro = _make_ground_truth_beta(variant="xro", seed=80)
        series = _simulate_exact_forward_difference(
            beta_xro, n_time=247, variant="xro", seed=81
        )
        series_copy = series.copy()

        initial = np.linspace(-0.5, 0.5, 30, dtype=np.float64).reshape(3, 10)
        initial_copy = initial.copy()
        origin = np.array([0, 5, 11], dtype=np.int64)
        origin_copy = origin.copy()

        np.random.seed(4242)
        expected_next = np.random.random()

        np.random.seed(4242)
        coeff = fit_operator(series, variant="xro")
        coeff_copy = coeff.copy()
        traj = forecast(coeff, initial, origin)
        traj_copy = traj.copy()
        _ = seasonal(traj)
        actual_next = np.random.random()

        np.testing.assert_array_equal(series, series_copy)
        np.testing.assert_array_equal(coeff, coeff_copy)
        np.testing.assert_array_equal(initial, initial_copy)
        np.testing.assert_array_equal(origin, origin_copy)
        np.testing.assert_array_equal(traj, traj_copy)
        self.assertEqual(actual_next, expected_next)


class TestRechargeDriftChecks(unittest.TestCase):
    """Zero-state drift, linear antisymmetry, and bounded nonlinear evolution."""

    def test_zero_initial_zero_drift_under_fitted_operators(self) -> None:
        beta_xro = _make_ground_truth_beta(variant="xro", seed=90)
        series = _simulate_exact_forward_difference(
            beta_xro, n_time=247, variant="xro", seed=91
        )
        initial_zero = np.zeros((12, 10), dtype=np.float64)
        origins = np.arange(12, dtype=np.int64)

        for variant in ("xro", "linear", "ro"):
            coeff = fit_operator(series, variant=variant)
            traj = forecast(coeff, initial_zero, origins)
            np.testing.assert_array_equal(
                traj, np.zeros((12, 24, 10), dtype=np.float64)
            )

    def test_linear_paired_initial_states_zero_mean_drift(self) -> None:
        beta_lin = _make_ground_truth_beta(variant="linear", seed=92)
        series = _simulate_exact_forward_difference(
            beta_lin, n_time=247, variant="linear", seed=93
        )
        coeff_lin = fit_operator(series, variant="linear")

        rng = np.random.default_rng(94)
        x_pos = rng.uniform(-0.8, 0.8, size=(12, 10))
        x_neg = -x_pos
        origins = np.arange(12, dtype=np.int64)

        traj_pos = forecast(coeff_lin, x_pos, origins)
        traj_neg = forecast(coeff_lin, x_neg, origins)

        np.testing.assert_allclose(
            traj_pos + traj_neg,
            np.zeros((12, 24, 10), dtype=np.float64),
            rtol=0.0,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            seasonal(traj_pos) + seasonal(traj_neg),
            np.zeros((12, 22), dtype=np.float32),
            rtol=0.0,
            atol=1e-6,
        )

    def test_damped_nonlinear_xro_bounded_without_runaway_drift(self) -> None:
        coeff = _make_damped_nonlinear_coeff(seed=95)
        rng = np.random.default_rng(96)
        initial = rng.uniform(-0.8, 0.8, size=(12, 10))
        origins = np.arange(12, dtype=np.int64)

        traj = forecast(coeff, initial, origins)
        self.assertTrue(np.all(np.isfinite(traj)))
        self.assertLess(float(np.max(np.abs(traj))), 3.0)

        rms_init = float(np.sqrt(np.mean(initial ** 2)))
        rms_late = float(np.sqrt(np.mean(traj[:, 18:, :] ** 2)))
        self.assertLess(rms_late, 0.5 * rms_init)


class TestRechargeValidationAndErrors(unittest.TestCase):
    """Input validation, overflow detection, and explicit error handling."""

    def test_fit_operator_validation_errors(self) -> None:
        beta_xro = _make_ground_truth_beta(variant="xro", seed=110)
        valid_series = _simulate_exact_forward_difference(
            beta_xro, n_time=100, variant="xro", seed=111
        )

        # Invalid variants
        for bad_variant in ("invalid", "XRO", "", None, 123):
            with self.assertRaises(ValueError):
                fit_operator(valid_series, variant=bad_variant)  # type: ignore[arg-type]

        # Invalid shapes
        with self.assertRaises(ValueError):
            fit_operator(valid_series[:, 0])  # 1D
        with self.assertRaises(ValueError):
            fit_operator(valid_series[:, :, np.newaxis])  # 3D
        with self.assertRaises(ValueError):
            fit_operator(valid_series[:, :9])  # wrong state count
        with self.assertRaises(ValueError):
            fit_operator(np.zeros((1, 10), dtype=np.float64))  # ntime < 2
        with self.assertRaises(ValueError):
            fit_operator(np.zeros((0, 10), dtype=np.float64))  # ntime < 2

        # Disallowed dtypes
        with self.assertRaises(ValueError):
            fit_operator(np.ones((100, 10), dtype=np.bool_))
        with self.assertRaises(ValueError):
            fit_operator(valid_series.astype(np.complex128))
        with self.assertRaises(ValueError):
            fit_operator(valid_series.astype(object))

        # Non-finite values (including in unused col 5 for variant="ro")
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_s = valid_series.copy()
            bad_s[10, 5] = bad_val
            with self.assertRaises(ValueError):
                fit_operator(bad_s, variant="xro")
            with self.assertRaises(ValueError):
                fit_operator(bad_s, variant="ro")

    def test_forecast_validation_and_explosion_errors(self) -> None:
        coeff = np.zeros((12, 10, 13), dtype=np.float64)
        initial = np.zeros((3, 10), dtype=np.float64)
        origin = np.array([0, 5, 11], dtype=np.int64)

        # Invalid coeff shape / dtype / finiteness
        with self.assertRaises(ValueError):
            forecast(np.zeros((11, 10, 13)), initial, origin)
        with self.assertRaises(ValueError):
            forecast(np.zeros((12, 10, 12)), initial, origin)
        with self.assertRaises(ValueError):
            forecast(np.zeros((12, 10), dtype=np.float64), initial, origin)
        with self.assertRaises(ValueError):
            forecast(np.zeros((12, 10, 13), dtype=np.bool_), initial, origin)
        with self.assertRaises(ValueError):
            forecast(np.zeros((12, 10, 13), dtype=np.complex128), initial, origin)
        bad_coeff = coeff.copy()
        bad_coeff[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            forecast(bad_coeff, initial, origin)

        # Invalid initial shape / dtype / finiteness
        with self.assertRaises(ValueError):
            forecast(coeff, np.zeros((10,)), origin)
        with self.assertRaises(ValueError):
            forecast(coeff, np.zeros((3, 9)), origin)
        with self.assertRaises(ValueError):
            forecast(coeff, np.zeros((3, 10), dtype=np.bool_), origin)
        with self.assertRaises(ValueError):
            forecast(coeff, np.zeros((3, 10), dtype=np.complex128), origin)
        bad_init = initial.copy()
        bad_init[1, 2] = np.inf
        with self.assertRaises(ValueError):
            forecast(coeff, bad_init, origin)

        # Invalid origin shape / dtype
        with self.assertRaises(ValueError):
            forecast(coeff, initial, np.array([0.0, 5.0, 11.0], dtype=np.float64))
        with self.assertRaises(ValueError):
            forecast(coeff, initial, np.array([0.0, 5.0, 11.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            forecast(coeff, initial, np.array([True, False, True], dtype=np.bool_))
        with self.assertRaises(ValueError):
            forecast(coeff, initial, np.array([0, 5], dtype=np.int64))
        with self.assertRaises(ValueError):
            forecast(coeff, initial, np.array([[0], [5], [11]], dtype=np.int64))

        # Explosive linear operator raises ValueError without dropping samples
        explosive_lin = np.zeros((12, 10, 13), dtype=np.float64)
        explosive_lin[:, 0, 0] = 5000.0
        mixed_init = np.zeros((2, 10), dtype=np.float64)
        mixed_init[1, 0] = 1.0  # sample 0 stays 0, sample 1 explodes
        with self.assertRaises(ValueError):
            forecast(explosive_lin, mixed_init, np.array([0, 0], dtype=np.int64))

        # Explosive nonlinear operator raises ValueError
        explosive_nl = np.zeros((12, 10, 13), dtype=np.float64)
        explosive_nl[:, 0, 10] = 1e4
        nl_init = np.zeros((2, 10), dtype=np.float64)
        nl_init[1, 0] = 10.0
        with self.assertRaises(ValueError):
            forecast(explosive_nl, nl_init, np.array([0, 6], dtype=np.int64))

    def test_seasonal_validation_and_overflow_errors(self) -> None:
        valid_traj = np.zeros((2, 24, 10), dtype=np.float64)

        # Invalid shapes
        with self.assertRaises(ValueError):
            seasonal(np.zeros((2, 24), dtype=np.float64))
        with self.assertRaises(ValueError):
            seasonal(np.zeros((2, 23, 10), dtype=np.float64))
        with self.assertRaises(ValueError):
            seasonal(np.zeros((2, 24, 9), dtype=np.float64))

        # Disallowed dtypes
        with self.assertRaises(ValueError):
            seasonal(np.zeros((2, 24, 10), dtype=np.bool_))
        with self.assertRaises(ValueError):
            seasonal(valid_traj.astype(np.complex128))
        with self.assertRaises(ValueError):
            seasonal(valid_traj.astype(object))

        # Non-finite values in Nino3.4 and non-Nino3.4 columns
        bad_t0 = valid_traj.copy()
        bad_t0[0, 5, 0] = np.nan
        with self.assertRaises(ValueError):
            seasonal(bad_t0)

        bad_t3 = valid_traj.copy()
        bad_t3[1, 10, 3] = np.inf
        with self.assertRaises(ValueError):
            seasonal(bad_t3)

        # Float32 overflow from finite float64 trajectory
        overflow_f32 = valid_traj.copy()
        overflow_f32[0, :, 0] = 1e40
        with self.assertRaises(ValueError):
            seasonal(overflow_f32)

        # Float64 sum overflow from finite float64 trajectory
        overflow_f64 = valid_traj.copy()
        overflow_f64[0, :, 0] = 1e308
        with self.assertRaises(ValueError):
            seasonal(overflow_f64)


if __name__ == "__main__":
    unittest.main()
