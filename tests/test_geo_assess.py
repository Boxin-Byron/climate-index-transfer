"""End-to-end synthetic checks of both frozen modes and the channel interventions."""

import importlib.util
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(m) for m in ("torch", "numpy", "scipy")):
    import numpy as np
    import torch
    from ocean.data import Archive
    from ocean_geo import assess as s, attribution as a, train as t, grid, contract as c
else:
    s = None


@unittest.skipIf(s is None, "SciPy, NumPy and Torch required")
class Probes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.configure()

    def test_conditional_prediction_is_training_only(self):
        rng = np.random.default_rng(1207)
        x = rng.normal(size=(70, 3, 2, 4))
        y = x + 3 + rng.normal(size=x.shape) * 0.25
        v = rng.normal(size=(23, 3, 2, 4))
        u = v + 4
        x[:, :, -1] = 8
        residual, ss = a.projected_residual(x, y, v, u)
        expected = []
        for block in range(2):
            X, Y = x[:, :, block].reshape(70, -1), y[:, :, block].reshape(70, -1)
            V = v[:, :, block].reshape(23, -1)
            mu = X.mean(0)
            sd = X.std(0)
            Z = (X - mu) / np.where(sd > 1e-6, sd, 1)
            Z2 = np.divide(V - mu, sd, out=np.zeros_like(V), where=sd > 1e-6)
            W = np.linalg.lstsq(
                np.vstack((Z, np.sqrt(0.1 * 70) * np.eye(12))),
                np.vstack((Y - Y.mean(0), np.zeros((12, 12)))),
                rcond=None,
            )[0]
            expected.append(Y.mean(0) + Z2 @ W)
        pred = np.stack(expected, axis=1).reshape(23, 2, 3, 4).transpose(0, 2, 1, 3)
        np.testing.assert_allclose(residual, u - pred, atol=1e-10)
        np.testing.assert_allclose(ss, [np.square(u - pred).sum(), np.square(u - y.mean(0)).sum()])
        shifted, _ = a.projected_residual(x, y, v, u + 5)
        np.testing.assert_allclose(shifted, residual + 5)

    def test_path_and_period_indices(self):
        local = torch.arange(23 * 3 * 2 * 4, dtype=torch.float32).reshape(23, 3, 2, 4)
        second = 10 * local
        resid = (local.double() * 0.25, second.double() * 0.75)
        for path in a.PATHS:
            for shift in a.SHIFTS:
                actual = a.shifted(local, second, resid, path, shift)
                q = int(path.startswith("second"))
                for i, source in enumerate((local, second)):
                    expected = source.clone()
                    if q == i:
                        sel = (
                            slice(2)
                            if path.endswith("physical")
                            else (slice(2, 4) if path.endswith("learned") else slice(None))
                        )
                        for year in range(23):
                            prior = (year - shift) % 23
                            if path.endswith("conditional"):
                                expected[year] += resid[i][prior] - resid[i][year]
                            else:
                                expected[year, ..., sel] = source[prior, ..., sel]
                    torch.testing.assert_close(actual[i], expected)

    def test_two_physical_directions(self):
        shape = (1, 2, 24, 72)
        wet = np.zeros(shape, bool)
        wet[:, :, 10:13, 24:57] = True
        wet[0, 1, 10, 25:37] = False
        source = Archive("SODA", None, None, wet, np.arange(-55, 65, 5), np.arange(0, 360, 5))
        patterns, w = a.thermal_patterns(source)
        self.assertAlmostEqual(w.sum(), 1.0)
        x = torch.full((3, 3, 2, 24, 72), 0.375)
        values = a.thermal_inputs(x, patterns)
        W = np.cos(np.deg2rad(source.lat))[:, None] * wet[0, 1]
        W /= W.sum()
        np.testing.assert_allclose(
            [(v[0, 0, 1].numpy() - 0.375) * W for v in values][0], W * 0.2, atol=1e-8
        )
        for v in values:
            self.assertTrue(torch.equal(v[:, :, 0], x[:, :, 0]))
        y = values[2][0, 0, 1].numpy() - 0.375
        self.assertAlmostEqual(float((y * W).sum()), 0.0, places=6)
        self.assertAlmostEqual(float((y * y * W).sum()), 0.04, places=6)

    def test_signed_head_and_full_measurement(self):
        rng = np.random.default_rng(240)
        wet = np.ones((1, 2, 24, 72), bool)
        wet[0, 0, 6, 4] = False
        x = rng.normal(size=(1, 1224, 2, 24, 72)).astype("float32")
        y = rng.normal(size=(1, 100, 12)).astype("float32")
        data = Archive("SODA", x, y, wet, np.arange(-55, 65, 5), np.arange(0, 360, 5))
        g = grid.compile_grid(torch.from_numpy(wet))
        for name, mode in (("A", "ridge"), ("B", "source")):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                key = t.cell.CellKey(name, 23, 12, 42)
                token = c.identifier(key)
                directory = c.cell(root, "develop", key)
                directory.mkdir(parents=True)
                net = t.fresh(key)
                t.cell.save_state(directory / "pre01.pt", net)
                meta = {"protocol": "a" * 64, "selection": "b" * 64}
                original = dict(
                    id=token,
                    origin="c" * 64,
                    pre_epoch=1,
                    mode=mode,
                    pre_sha256=c.base.digest(directory / "pre01.pt"),
                )
                selection = dict(
                    development={token: original["origin"]},
                    chosen={name: {"13-23": dict(pre_epoch=1, mode=mode)}},
                )
                with patch.object(s, "original_entry", return_value=original):
                    with self.assertRaises(ValueError):
                        s.fit_one(root, key, selection, meta, data, g)
                    s.fit_one(root, key, selection, meta, c.inner_source(data), g)
                head, adj, entry = s.read_head(root, key, meta, original)
                if mode == "source":
                    self.assertTrue(np.array_equal(head["fit_pred"], head["source"]))
                else:
                    self.assertAlmostEqual(
                        adj.theta[-1], (head["truth"] - head["source"]).mean() / 2, places=10
                    )
                frozen = dict(heads={token: entry})
                a0 = (root, key, selection, meta, frozen, "d" * 64, data, g, a.thermal_patterns(data))
                self.assertTrue(s.assess_one(*a0))
                self.assertFalse(s.assess_one(*a0, resume=True))
                out, rh = s.read_result(root, key, "d" * 64, entry)
                self.assertEqual(out["interventions"].shape, (8, 4, 23))
                self.assertTrue(np.isfinite(out["interventions"]).all())
                self.assertTrue(np.array_equal(out["truth"], y[0, 77:100, 11]))
                with self.assertRaises(ValueError):
                    s.read_result(root, key, "e" * 64, entry)
                (s.results_dir(root, key) / "predictions.npz").write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    s.read_result(root, key, "d" * 64, entry, rh)


if __name__ == "__main__":
    unittest.main()
