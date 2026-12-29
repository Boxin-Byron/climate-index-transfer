"""Reference values for epoch, source split and transfer diagnostics."""

import importlib.util
import unittest

if all(importlib.util.find_spec(s) for s in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_shift import mechanism as g
else:
    g = None


@unittest.skipIf(g is None, "Numeric dependencies required")
class Mechanism(unittest.TestCase):
    def test_transfer_components_and_calendar(self):
        y = np.broadcast_to(np.arange(88.0)[:, None, None], (88, 12, 22))
        e = np.zeros_like(y)
        e[65:] = 1
        p = y + e
        z = 0.25 * e
        exchanged = p[50:].copy()
        exchanged[:15] += 0.4
        exchanged[15:] -= 0.2
        exchanged = np.stack([exchanged, 0.5 * (exchanged + p[50:]), p[50:]])
        meta = dict(model="A", arm="SP")
        r = list(g.transitions(meta, y, p, z, p - z, np.zeros((12, 22)), exchanged))
        self.assertEqual(len(r), 234)
        for row in r:
            if row["transition"] == "early-middle":
                self.assertTrue(np.isnan(row["exterior"]))
            else:
                self.assertAlmostEqual(row["level"], 0.25)
                self.assertAlmostEqual(row["bias_change_ms"], 1.0)
                self.assertAlmostEqual(row["exterior"], 0.3)
                self.assertAlmostEqual(row["flank_shift"], 0.15)
                self.assertAlmostEqual(row["outside_abs"], 0.0)
        with self.assertRaises(ValueError):
            list(g.transitions(meta, y, p, z, p - z + 1, np.zeros((12, 22)), exchanged))

    def test_each_member_scored_on_its_own_years(self):
        y = np.broadcast_to(np.arange(139.0)[None, :, None, None], (21, 139, 12, 6))
        x = np.stack([y + np.arange(21)[:, None, None, None], y + 1])
        out = list(g.source_generalization(dict(model="B", arm="P"), y, x))
        self.assertEqual(len(out), 28)
        self.assertEqual(out[-1]["n_members"], 3)
        self.assertEqual(out[-1]["n_cells"], 72)
        self.assertAlmostEqual(out[13]["rmse"], 13.0)
        self.assertAlmostEqual(out[13]["bias2"], (6**2 + 13**2 + 20**2) / 3.0)
        self.assertAlmostEqual(out[-1]["centered"], 0.0)
        self.assertAlmostEqual(out[-1]["rmse"], 1.0)
