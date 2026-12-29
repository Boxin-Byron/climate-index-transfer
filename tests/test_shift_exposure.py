"""Training inputs are paired across architectures and summarized in temperature units."""

import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path

if all(importlib.util.find_spec(k) for k in ("torch", "numpy", "scipy")):
    import numpy as np
    from ocean_shift import exposure as q
else:
    q = None


@unittest.skipIf(q is None, "Numeric dependencies required")
class Exposure(unittest.TestCase):
    def test_pool_energy_before_square_root(self):
        x = np.ones((4, 2, 3))
        x[:, :, 0] = 0.0
        rows = q.rows(
            "main", [(2, np.full(4, 500), 3 * x), (7, np.full(4, 800), 4 * x), (13, np.full(4, 900), 5 * x)]
        )
        self.assertEqual(rows[-1]["active"], 2200)
        self.assertEqual(rows[-1]["sst_equator"], 0.0)
        self.assertAlmostEqual(rows[-1]["t300_flanks"], np.sqrt(50 / 3))

    def test_draw_mismatch(self):
        z = dict(input_rms=np.zeros((4, 2, 3)), active=np.ones(4))
        keys = {"main/" + q.base.key(m, 2, 1, 42): m for m in "ABC"}
        with patch.object(q.ex, "receipt", side_effect=[(dict(draws=m), None, z) for m in "ABC"]):
            with self.assertRaisesRegex(ValueError, "Different perturbations"):
                next(q.samples(Path("run"), "main", "design", keys))
