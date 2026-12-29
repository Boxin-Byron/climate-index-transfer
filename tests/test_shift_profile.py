"""Check spatial and temporal coordinates on synthetic fields."""

import importlib.util
from types import SimpleNamespace
import unittest

if all(importlib.util.find_spec(p) for p in ("numpy", "scipy", "torch")):
    import numpy as np
    from ocean_shift import profile as p
else:
    p = None


@unittest.skipIf(p is None, "Numeric dependencies required")
class Profile(unittest.TestCase):
    def test_support_and_unduplicated_groups(self):
        wet = np.ones((1, 2, 24, 72), bool)
        wet[0, 0, 11, 24] = False
        a = SimpleNamespace(
            name="SODA",
            lat=np.arange(-55, 65, 5),
            lon=np.arange(0, 360, 5),
            fields=np.ones((1, 1224, 2, 24, 72), np.float32),
            wet=wet,
            labels=np.arange(1200.0).reshape(1, 100, 12) + 26,
        )
        a.fields += np.arange(1224, dtype=np.float32)[None, :, None, None, None]
        a.fields[0, :, 0, 11, 24] = 0
        s, f, t = p.summarize(a)
        self.assertEqual((len(s), len(f), len(t)), (2, 7920, 108))
        self.assertEqual(s[0]["dry_to_active"], 0)
        row = next(v for v in f if v["season"] == 10 and v["lead"] == 7 and v["region"] == "nino34")
        self.assertEqual((row["month"], row["n"]), (4, 50))
        self.assertAlmostEqual(row["change"], 2)
        self.assertAlmostEqual(row["mean"], row["target_mean"] - 8)
        self.assertTrue(all(v["rmse"] < 1e-10 for v in t if v["shift"] == 0))
        self.assertEqual({v["n"] for v in t[-9:]}, {22})
        self.assertEqual({v["n"] for v in t[-12:-9]}, {23})
        self.assertAlmostEqual(row["latest_mean"], row["mean"] + 1)
        a.fields[:] = 1
        a.fields[:, :, :, :, 24:40] = 3
        z = p.proxies(a)
        np.testing.assert_allclose(z[:, 4], 2, atol=1e-12)
        self.assertTrue((np.stack(p.masks(a.lat, a.lon)).sum(0) == 1).all())
