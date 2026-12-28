"""Synthetic checks of development-only error accounting."""

import importlib.util
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np
    from validation import cell_dev_errors as audit
else:
    audit = None


@unittest.skipIf(audit is None, "NumPy is absent")
class DevelopmentErrors(unittest.TestCase):
    def test_shift_scale_and_exact_rmse_change(self):
        y = np.broadcast_to(np.arange(-11.0, 12)[:, None, None], (23, 3, 2))
        st = audit.metrics(y, y)
        changed = audit.metrics(2 * y - 1.75, y)
        np.testing.assert_allclose(changed["bias2"], 1.75**2)
        np.testing.assert_allclose(changed["amplitude"], np.var(y))
        np.testing.assert_allclose(changed["unexplained"], 0, atol=1e-12)
        costs = audit.delta(st, changed)
        np.testing.assert_allclose(
            costs["bias2_cost"] + costs["amplitude_cost"], np.sqrt(1.75**2 + np.var(y))
        )
        self.assertEqual(float(np.abs(audit.delta(st, st)["bias2_cost"]).sum()), 0.0)

    def test_negative_or_undefined_correlation(self):
        y = np.arange(-11.0, 12.0)[:, None, None]
        self.assertAlmostEqual(float(audit.metrics(-y, y)["amplitude"].item()), float(4 * np.var(y)))
        z = audit.metrics(y * 0, y)
        self.assertTrue(np.isnan(z["r"]).all())
        np.testing.assert_allclose(z["unexplained"], np.var(y))
        self.assertTrue(np.isnan(audit.metrics(y, y * 0)["ratio"]).all())
        self.assertTrue(np.isnan(audit.metrics(y, y * 0 + 0.1)["ratio"]).all())

    def test_costs_before_cell_average(self):
        rng = np.random.default_rng(81)
        y = rng.normal(size=(23, 12, 22))
        x = rng.normal(size=y.shape) + y
        z = rng.normal(size=y.shape) + 0.1 * y
        a = audit.metrics(x, y)
        b = audit.metrics(z, y)
        costs = audit.delta(a, b)
        self.assertAlmostEqual(
            sum(costs[k + "_cost"].mean() for k in audit.TERMS),
            float(b["rmse"].mean() - a["rmse"].mean()),
            places=12,
        )

    def test_individuals_and_agreement(self):
        rng = np.random.default_rng(76)
        y = rng.normal(size=(23, 3, 2))
        x = y[None] + rng.normal(size=(5, *y.shape))
        stats = audit.member_stats(x, y)
        pairs = [(x[i] - x[j]) ** 2 for i in range(5) for j in range(i)]
        np.testing.assert_allclose(stats["seed_pair_rms"], np.sqrt(np.mean(pairs, axis=(0, 1))))
        z = audit.contrast(x, x + 2, y)
        np.testing.assert_allclose(z["forecast_corr"], 1)
        np.testing.assert_allclose(z["error_corr"], 1)
        np.testing.assert_allclose(z["paired_seed_rms"], 2)
        np.testing.assert_allclose(z["bias_diff"], -2)

    def test_loo_and_circular_blocks_preserve_perfect_pair(self):
        rng = np.random.default_rng(19)
        y = rng.normal(size=(23, 2, 3))
        x = y[None] + rng.normal(size=(5, *y.shape))
        inputs = {(m, p, s): (x, None, None) for m in "ABC" for p, s in audit.SNAPSHOTS}
        rows = audit.resample(inputs, y, 37)
        self.assertEqual(len(rows), 6)
        for r in rows:
            for key in ("r_lo", "r_hi", "rmse_lo", "rmse_hi", "r_loo_min", "rmse_loo_max"):
                self.assertAlmostEqual(r[key], 0)
        self.assertNotIn("nan", audit.encode([dict(a=np.nan)]).decode())


if __name__ == "__main__":
    unittest.main()
