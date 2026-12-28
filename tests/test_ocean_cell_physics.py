"""A known linear response plus strict checks of calendar and temperature contrasts."""

import importlib.util
from types import SimpleNamespace
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np
    from ocean_cell import physics as p
else:
    p = None


@unittest.skipIf(p is None, "NumPy is not installed")
class ThermalTests(unittest.TestCase):
    @staticmethod
    def ocean():
        lat = np.arange(-55, 65, 5, dtype=float)
        lon = np.arange(0, 360, 5, dtype=float)
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        wet[0, 1, 11, 25:34] = False
        return SimpleNamespace(lat=lat, lon=lon, wet=wet)

    def test_projection_and_domain(self):
        archive = self.ocean()
        mask, patterns = p.spatial(archive)
        rng = np.random.default_rng(66)
        x = rng.normal(size=(34, 3, 2, 24, 72)).astype(np.float32)
        base = p.indices(x, mask, patterns)
        for kind, increased in (("heat", "H"), ("tilt", "Z")):
            for d in (-0.2, 0.2):
                y = p.perturb.apply_t300_perturbation(x, patterns[kind + "_unit"], d)
                np.testing.assert_array_equal(y[:, :, 0], x[:, :, 0])
                np.testing.assert_array_equal(
                    y[:, :, 1][:, :, ~mask["h_wet"]], x[:, :, 1][:, :, ~mask["h_wet"]]
                )
                dT = y[:, :, 1] - x[:, :, 1]
                np.testing.assert_allclose(dT[:, 0], dT[:, 2], rtol=0, atol=5e-7)
                result = p.indices(y, mask, patterns)
                for key in ("S", "H", "Z"):
                    np.testing.assert_allclose(
                        result[key] - base[key], d if key == increased else 0, rtol=0, atol=5e-8
                    )
        west = mask["h_wet"] & (archive.lon[None, :] < 200)
        east = mask["h_wet"] & ~west
        self.assertTrue((patterns["tilt_unit"][west] > 0).all())
        self.assertTrue((patterns["tilt_unit"][east] < 0).all())

    def test_gains_and_multiple_regression_are_distinct(self):
        rng = np.random.default_rng(3)
        s, h, z = rng.normal(size=(3, 34))
        obs = 2 * s - h + 3 * z
        forecast = obs + 1
        samples = np.tile(forecast, (5, 1))
        shifts = dict(
            heat_plus=samples + 0.4,
            heat_minus=samples - 0.4,
            tilt_plus=samples - 0.1,
            tilt_minus=samples + 0.1,
        )
        r = p.describe(s, h, z, obs, forecast, shifts)
        np.testing.assert_allclose([r[k] for k in p.SLOPES], [2, -1, 3], atol=1e-11)
        self.assertEqual(r["paired"], 1)
        for k, exp in (
            ("heat_gain", 2),
            ("tilt_gain", -0.5),
            ("heat_unanimous", 1),
            ("tilt_unanimous", 1),
            ("bias_warm", 1),
            ("bias_cold", 1),
            ("tilt_cold", -0.5),
        ):
            self.assertAlmostEqual(r[k], exp)
        shifts["heat_plus"][0] = samples[0] - 0.8
        self.assertEqual(p.describe(s, h, z, obs, forecast, shifts)["heat_unanimous"], 0)

    def test_degenerate_controls_and_regime_limits(self):
        s = np.zeros(34)
        s[:3] = 0.5
        s[-2:] = -0.5
        r = p.describe(s, s, s, s, s, None)
        self.assertEqual((r["n_warm"], r["n_cold"], r["paired"]), (3, 2, 0))
        self.assertTrue(all(np.isnan(r[k]) for k in p.VALUES))
        s[-3] = -0.5
        self.assertEqual(p.describe(s, s, s, s, s, None)["paired"], 1)
        with self.assertRaises(ValueError):
            p.describe(s, s, s, s, s, {})

    def test_hierarchy_and_reference_absence(self):
        rng = np.random.default_rng(4)
        shape = (34, 12, 22)
        t = np.broadcast_to(rng.normal(size=(34, 12, 1)), shape)
        a = {name: np.broadcast_to(t, (5,) + shape).copy() for name in ("A", "B", "C", "Hu")}
        a.update(truth=t, Ham=t)
        raw = {k: rng.normal(size=shape) for k in ("S", "H", "Z")}
        raw["S"][:5] = 1.0
        raw["S"][-5:] = -1.0
        raw["S"][:, 0, 0] = 0
        for m in ("A", "B", "C"):
            for pattern in p.PATTERNS:
                raw[m + "_" + pattern + "_plus"] = a[m] + 0.2
                raw[m + "_" + pattern + "_minus"] = a[m] - 0.2
        cells, means = p.analyze(a, raw)
        self.assertEqual(len(cells), 1584)
        self.assertEqual(len(means), 6 * (22 + len(p.report.BANDS)))
        for row in [r for r in means if r["group"] == "2-23"]:
            self.assertEqual(row["n_cells"], 264)
            self.assertEqual(row["paired_cells"], 263)
            if row["model"] in ("Ham", "Hu", "observed"):
                self.assertTrue(np.isnan(row["heat_gain"]))
                self.assertEqual(row["tilt_warm_cells"], 0)
            else:
                self.assertAlmostEqual(row["heat_gain"], 1)
                self.assertEqual(row["tilt_warm_cells"], 263)
        with self.assertRaises(ValueError):
            p.summarize(cells[1:] + cells[-1:])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed")
    def test_variants_leave_original_and_label_untouched(self):
        import torch
        from ocean_cell.training import CellData

        x = torch.zeros(2, 3, 2, 24, 72)
        wet = torch.ones((2, 2, 24, 72), dtype=torch.bool)
        cell = CellData(x, wet, torch.tensor([1.0, 2.0]), None, None, None)
        _, pat = p.spatial(self.ocean())
        variants = p.variants(cell, pat)
        self.assertEqual(set(variants), set(p.FIELDS))
        self.assertEqual(float(x.abs().max()), 0.0)
        for item in variants.values():
            self.assertIs(item.wet, cell.wet)
            self.assertIs(item.y, cell.y)
            self.assertGreater(float(item.x.abs().max()), 0.0)
            self.assertEqual(float(item.x[:, :, 0].abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
