"""Frozen spatial contrasts, low-variance safeguards and leave-one refitting."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(k) for k in ("torch", "numpy", "scipy")):
    import numpy as np
    import torch
    from ocean_rank import west
else:
    west = None


@unittest.skipIf(west is None, "Numeric dependencies required")
class WesternContrast(unittest.TestCase):
    def test_calibration_does_not_count_as_spatial_gain(self):
        rng = np.random.default_rng(721)
        x = rng.normal(size=(70, 3))
        x[:, 2] = x[:, 2] * 1e-8 + 4
        y = x[:, 0] + 0.4
        beta, diag = west.solve(x, y)
        self.assertEqual(diag[:2], (3, 3))
        self.assertTrue((beta[:, 3] == 0).all())
        self.assertTrue(np.allclose(beta, np.tile([0.4, 1.0, 0.0, 0.0], (4, 1)), atol=1e-12))
        x[:, 2] = rng.normal(size=70)
        beta, diag = west.solve(x, y - 2 * x[:, 2])
        self.assertEqual(diag[:2], (3, 4))
        for i in (1, 3):
            np.testing.assert_allclose(beta[i], [0.4, 1, 0, -2], atol=1e-11)
        x[:, 2] = x[:, 1]
        beta, diag = west.solve(x, y)
        self.assertEqual(diag[:2], (3, 3))
        self.assertLess(diag[-2], 1e-12)

    def test_null_geometry_and_readout(self):
        west.train.original.configure()
        rng = np.random.default_rng(345)
        wet = rng.random((1, 2, 24, 72)) > 0.22
        soda = SimpleNamespace(wet=wet, lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5))
        g = west.grid.compile_grid(torch.from_numpy(wet))
        pooling = west.weights(soda, g)
        self.assertAlmostEqual(pooling[0].sum(), 1)
        self.assertLess(abs(pooling[1].sum()), 1e-6)
        self.assertGreater(np.linalg.norm(pooling[1]), 0)
        n = 23
        x = torch.randn(n, 3, 2, 24, 72)
        sample = west.cells.CellData(x, None, torch.randn(n), np.zeros(n, dtype=np.int64), None, None)
        batch = g.take(torch.zeros(n, dtype=torch.long))
        with torch.no_grad():
            for m, w in zip("ABC", west.ev.WIDTHS):
                net = west.ev.expanded(west.cells.CellKey(m, 22, 2, 46), w).eval()
                f = net(x, batch)
                features = net.features(*net.branches(x, batch), batch)[:, :w]
                expected = features @ net.readout.weight[0, :w]
                signals = west.signals(net, sample, g, pooling)
                np.testing.assert_allclose(signals[:, 0], f.numpy(), atol=1e-6)
                np.testing.assert_allclose(signals[:, 1], expected.numpy(), atol=1e-6)
                self.assertGreater(signals[:, 2].std(), 0)
        with patch.object(west.probes, "patterns", return_value={"west": np.ones((24, 72))}):
            with self.assertRaisesRegex(ValueError, "overlap"):
                west.weights(soda, g)

    def test_frozen_fit_and_held_out_units(self):
        rng = np.random.default_rng(14)

        def sample(n):
            x = rng.normal(size=(5, n, 3))
            y = x.mean(0) @ np.asarray([2.0, 0.1, -0.4]) + 0.3
            return dict(
                x=np.broadcast_to(x[..., None, None], (3, 3, 5, n, 3, 12, 22)),
                truth=np.broadcast_to(y[:, None, None], (n, 12, 22)),
            )

        a, b = sample(70), sample(23)
        a["beta"], _ = west.fit(a["x"], a["truth"])
        rows, diagnostics = west.tables(a, b, draws=6)
        self.assertEqual((len(rows), len(diagnostics)), (180, 36))
        primary = [r for r in rows if np.isfinite(r["family_hi"])]
        self.assertEqual(len(primary), 9)
        for r in primary:
            self.assertTrue(r["variant"] == "plus" and r["reference"] == "basic" and r["band"] == "13-23")
            self.assertLess(r["rmse"], 1e-10)
            self.assertGreater(r["ref_rmse"], 0.01)
            self.assertLess(r["family_hi"], 0.0)
        self.assertTrue(all(row["rank_gain_cells"] == row["n_cells"] for row in diagnostics))
        self.assertGreater(np.max(abs(a["beta"][0, 0, 1] - a["beta"][0, 0, 0])), 0.001)
        with TemporaryDirectory() as d:
            p = Path(d)
            doc = dict(version=1, inputs={}, sources={}, fit=west.archive(p, "fit", a))
            fit_sha = west.base.seal(p, "west_fit", doc)
            with self.assertRaisesRegex(ValueError, "west_fit_review"):
                west.signed_fit(p, {}, {})
            west.base.seal(
                p,
                "west_fit_review",
                dict(
                    version=1,
                    west_fit=fit_sha,
                    code=west.geo.hashes(west.CHECKERS),
                    max_abs=1e-8,
                    max_beta_scaled=1e-7,
                    max_fitted=1.01e-5,
                ),
            )
            with self.assertRaisesRegex(ValueError, "independently verified"):
                west.signed_fit(p, {}, {})
