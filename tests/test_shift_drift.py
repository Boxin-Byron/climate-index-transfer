"""Matched calendar, wet support and five-factor arithmetic."""

import importlib.util
from types import SimpleNamespace
import unittest

if all(importlib.util.find_spec(k) for k in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_shift import drift
else:
    drift = None


@unittest.skipIf(drift is None, "Numeric dependencies required")
class Drift(unittest.TestCase):
    def test_mean_contrast_and_distribution(self):
        rng = np.random.default_rng(7345)
        wet = rng.random((1, 2, 24, 72)) > 0.16
        soda = SimpleNamespace(lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5), wet=wet)
        a = rng.normal(size=(4, 3, 2, 24, 72)).astype(np.float32)
        b = rng.normal(size=(7, 3, 2, 24, 72)).astype(np.float32) + 0.7
        e, f, z = drift.profile.masks(soda.lat, soda.lon)
        parts = drift.parts(a, b, soda)
        self.assertTrue((parts[:2, ..., ~e] == 0).all())
        self.assertTrue((parts[2, ..., ~f] == 0).all())
        self.assertTrue((parts[3, ..., ~z] == 0).all())
        self.assertTrue((parts[:, :, ~wet[0]] == 0).all())
        combos = list(drift.hybrids(a, b, soda))
        self.assertEqual(len(combos), 16)
        np.testing.assert_array_equal(combos[0][:4], a * wet[0])
        np.testing.assert_array_equal(combos[-1][4:], b * wet[0])
        for x in combos:
            np.testing.assert_allclose(x[:4].mean(0, dtype=float), x[4:].mean(0, dtype=float), atol=3e-7)
        np.testing.assert_allclose(
            combos[1] - combos[0], np.broadcast_to(parts[0], combos[0].shape), atol=6e-7
        )

    def test_known_main_effects_and_interactions(self):
        bits = np.array([[(k >> j) & 1 for k in range(32)] for j in range(5)], dtype=float)
        v = np.arange(5.0) @ bits + 6 * bits[1] * bits[4] - 3 * bits[0] * bits[2] * bits[3]
        np.testing.assert_allclose(drift.decompose(v[:, None])[:, 0], [-1, 4, 1, 2, 7])
        truth = np.zeros((88, 12, 22))
        truth[50:65] = 1
        data = np.empty((16, 103))
        data[:, :50] = v[:16, None]
        data[:, 50:65] = v[16:, None]
        data[:, 65:80] = v[:16, None]
        data[:, 80:] = v[16:, None]
        p = np.broadcast_to(data[..., None, None], (3, 5, 16, 103, 12, 22))
        rows = drift.tables(dict(pred=p, truth=truth))
        self.assertEqual(len(rows), 546)
        self.assertAlmostEqual(rows[0]["bias_change"], 12)
        self.assertAlmostEqual(rows[-1]["bias_change"], 14)
        self.assertAlmostEqual(rows[-1]["variability"], 7)
        self.assertAlmostEqual(rows[1]["mean_abs"], 1)
