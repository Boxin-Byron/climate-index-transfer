"""History, projection, scale diagnostics and isolation of held data."""

import importlib.util
from types import SimpleNamespace
import unittest

if all(importlib.util.find_spec(k) for k in ("torch", "numpy", "scipy")):
    import numpy as np
    from ocean_state import probe
else:
    probe = None


@unittest.skipIf(probe is None, "Training dependencies required")
class Physics(unittest.TestCase):
    def test_causal_support(self):
        series = np.random.default_rng(3).normal(size=(2, 1716, 3))
        origins = probe.calendar(23, 1)
        self.assertEqual(origins[0], 134)
        c, p, v, b = probe.coordinates(series, origins)
        np.testing.assert_allclose(b[:, 0], series[:, :120].mean(1))
        np.testing.assert_allclose(p[:, 0], series[:, 120:123].mean(1))
        np.testing.assert_allclose(c[:, 0], series[:, 132:135].mean(1))
        np.testing.assert_allclose(v[:, 0], series[:, 134] - series[:, 132])
        series[:, 135:] += 500
        for actual, expected in zip(probe.coordinates(series, origins), (c, p, v, b)):
            np.testing.assert_array_equal(actual[:, 0], expected[:, 0])
        with self.assertRaises(ValueError):
            probe.calendar(23, 1, (10, 99))

    def test_projection(self):
        rng = np.random.default_rng(111)
        source = SimpleNamespace(
            lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5), wet=rng.random((1, 2, 24, 72)) > 0.1
        )
        w = probe.basis(source, 0)
        np.testing.assert_allclose(w.sum((1, 2)), [1, 1, 0], atol=1e-12)
        self.assertTrue((w[1:, ~source.wet[0, 1]] == 0).all())
        unit = probe.perturb.build_perturbation_patterns(source.lat, source.lon, source.wet[0, 1])[
            "tilt_unit"
        ]
        self.assertAlmostEqual(float((w[2] * (0.25 - 0.4 * unit)).sum()), -0.4)

    def test_holdout_and_diagnostic_terms(self):
        rng = np.random.default_rng(134)
        c, p, v = rng.normal(size=(3, 18, 88, 3))
        x = probe.features(c, p, v)
        np.testing.assert_array_equal(x[..., 10], c[..., 1] * p[..., 2])
        y = c[..., 0] + x[..., 9]
        ids = np.arange(len(x)) % 3 == 1
        f = probe.fit(x, y, ids)
        y[ids] -= 30.0
        np.testing.assert_array_equal(f, probe.fit(x, y, ids))
        self.assertLess(float(np.std(f - y[ids])), 0.05)
        x[..., 2] = 3
        self.assertTrue(np.isfinite(probe.fit(x, y, ids)).all())
