"""Closed-form two-factor contrasts and simultaneous paired intervals."""

import importlib.util
import unittest

if all(importlib.util.find_spec(k) for k in ("torch", "scipy", "numpy")):
    import numpy as np
    from ocean_shift import scores
else:
    scores = None


@unittest.skipIf(scores is None, "Numeric dependencies required")
class ScoreTests(unittest.TestCase):
    def test_factorial_and_coverage(self):
        truth = np.broadcast_to(np.sin(np.arange(88))[:, None, None], (88, 12, 22))
        z = (
            truth
            + np.array([0.9, 0.8, 0.7, 0.5])[:, None, None, None, None]
            + np.arange(-2, 3)[:, None, None, None] * 0.01
        )
        a = dict(
            truth=truth, forecast=np.broadcast_to(z, (3, 4, 5, 88, 12, 22)), persistence=truth[-23:] * 0.6
        )
        tables = scores.tables(a, 13)
        self.assertEqual(
            {k: len(v) for k, v in tables.items()},
            dict(cells=3696, axes=476, bands=98, comparisons=189, factorial=63, robustness=9),
        )
        primary = [x for x in tables["comparisons"] if np.isfinite(x["family_lo"])]
        self.assertEqual(len(primary), 3)
        for r in primary:
            self.assertEqual((r["band"], r["rmse_cell_wins"]), ("13-23", 132))
            for key in ("leave_one_min", "leave_one_max", "family_lo", "family_hi", "delta_rmse"):
                self.assertAlmostEqual(r[key], -0.4)
        for r in tables["robustness"]:
            self.assertAlmostEqual(r["family_hi"], -0.4)
            self.assertAlmostEqual(r["delta_bias2"], 0.5**2 - 0.9**2)
            self.assertAlmostEqual(r["delta_centered"], 0)
            self.assertAlmostEqual(r["delta_gap_ms"], 0)
            self.assertAlmostEqual(r["gap_ms_hi"], 0)
        for r in tables["factorial"]:
            self.assertAlmostEqual(
                r["delta_rmse"], dict(separate=-0.15, perturb=-0.25, interaction=-0.1)[r["effect"]]
            )
            self.assertAlmostEqual(r["delta_centered"], 0.0)
        with self.assertRaises(ValueError):
            scores.tables(dict(a, forecast=a["forecast"][:, :, :4]), 5)
