"""Independent synthetic identities for temperature response accounting."""

import importlib.util
import unittest

if all(importlib.util.find_spec(s) for s in ("torch", "numpy", "scipy")):
    import numpy as np
    import torch
    from ocean_rank import offsets as o
else:
    o = None


@unittest.skipIf(o is None, "Numeric dependencies required")
class Offsets(unittest.TestCase):
    def test_two_fields_and_static_masks(self):
        o.train.original.configure()
        mask = torch.ones((1, 2, 24, 72), dtype=torch.bool)
        mask[0, 0, 5, 0] = False
        geom = o.grid.compile_grid(mask)
        x = torch.randn(88, 3, 2, 24, 72)
        saved = x.clone()
        for m, w in zip("ABC", o.ev.WIDTHS):
            net = o.ev.expanded(o.cells.CellKey(m, 7, 10, 42), w).eval()
            with self.assertRaises(ValueError):
                o.response(net.train(), x, geom)
            out = o.response(net.eval(), x, geom)
            g = geom.take(torch.zeros(1, dtype=torch.long))
            with torch.no_grad():
                for k in range(4):
                    data = saved[-1:].clone()
                    for i in range(2):
                        if not k & (1 << i):
                            data[:, :, i] = 0
                    self.assertAlmostEqual(float(out[k, -1]), float(net(data, g).item()), places=5)
        self.assertTrue(torch.equal(saved, x))
        self.assertTrue(torch.equal(geom.wet, mask))

    def test_nonadditivity_and_cell_first_cost(self):
        y = np.ones((88, 12, 22))
        full = np.zeros((3, 3, 5, 4, 88, 12, 22))
        null = full[:, :, :, 0]
        null[:] = np.arange(5)[None, None, :, None, None, None]
        # Interaction of 2 contributes one to each temperature input.
        full[:, :, :, 1] = null + 3
        full[:, :, :, 2] = null - 2
        full[:, :, :, 3] = null + 3
        full[1, :, :, 1, :, :, ::2] += 1
        full[1, :, :, 3, :, :, ::2] += 1
        full[1, :, :, 1, :, :, 1::2] -= 1
        full[1, :, :, 3, :, :, 1::2] -= 1
        full[2, :, :, 2, 65:] += 1
        full[2, :, :, 3, 65:] += 1
        data = dict(pred=full, intercept=np.zeros((3, 3, 5, 12, 22)), truth=y)
        with self.assertRaisesRegex(ValueError, "Missing responses"):
            o.tables(dict(data, pred=full[:, :, :4]))
        rows = o.tables(data)
        self.assertEqual(len(rows), 1404)
        for r in rows:
            self.assertAlmostEqual(r["null"], 2.0)
            self.assertAlmostEqual(r["interaction"], 2.0)
            self.assertAlmostEqual(r["bias"], r["full"] - r["truth"])
            if r["month"] == 0 and r["band"] == "2-23":
                self.assertAlmostEqual(r["sst"], 4.0)
                self.assertAlmostEqual(r["sst_cost"], float(r["width"] == 4))
                self.assertAlmostEqual(r["t300_cost"], 9.0 if r["width"] == 8 and r["years"] == 23 else 0.0)
        full[0, 0, 0, 0, 0, 0, 0] += 1e-3
        with self.assertRaisesRegex(ValueError, "Invalid responses"):
            o.tables(data)
