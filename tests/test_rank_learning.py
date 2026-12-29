"""Paired learning diagnostics preserve years, seeds, lead bands and the original schedule."""

import importlib.util
import unittest

if all(importlib.util.find_spec(m) for m in ("torch", "numpy", "scipy")):
    import numpy as np
    from ocean_rank.learning import summarize
else:
    summarize = None


@unittest.skipIf(summarize is None, "Numeric dependencies required")
class Learning(unittest.TestCase):
    def test_locked_not_minimized(self):
        y = np.arange(65, dtype=float)[:, None, None] * np.ones((1, 12, 22))
        x = np.broadcast_to(y, (5, 2, *y.shape)).copy()
        x += np.arange(-2, 3)[:, None, None, None, None]
        x[:, 0, :50] += 1
        x[:, 1, 50:, :, :5] -= 4
        x[:, 0, 50:, :, 11:] += 3
        loss = np.broadcast_to(np.arange(1.0, 5.0)[None, :, None, None], (5, 4, 12, 22))
        rows = list(summarize("B", 4, y, x, loss))
        self.assertEqual([r["locked"] for r in rows], [0, 1, 1, 0, 1, 0])
        self.assertEqual([r["n_cells"] for r in rows], [60, 60, 72, 72, 132, 132])
        for key, expected in (
            ("cmip_mse", [1, 4] * 3),
            ("early_rmse", [1, 0] * 3),
            ("late_rmse", [0, 4, 0, 0, 3, 0]),
            ("late_bias", [0, -4, 0, 0, 3, 0]),
            ("late_r", [1] * 6),
            ("early_sd_ratio", [1] * 6),
        ):
            np.testing.assert_allclose([r[key] for r in rows], expected)
        x[0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            list(summarize("A", 2, y, x, loss))
