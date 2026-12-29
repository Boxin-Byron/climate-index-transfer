"""Check algebra and full-shape public estimators without any climate data."""

import importlib.util
from types import SimpleNamespace
import unittest

if all(importlib.util.find_spec(n) for n in ("numpy", "torch", "scipy")):
    import numpy as np
    import torch
    from ocean_geo.grid import compile_grid
    from ocean_shift import coupling as core
    from validation import check_shift_coupling as review, replay_shift_coupling as replay
    from validation.check_geo_scores import check_table
else:
    core = None


@unittest.skipIf(core is None, "Numeric dependencies required")
class Coupled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        core.rank.original.configure()

    def test_temperature_identities(self):
        rng = np.random.default_rng(512)
        data = SimpleNamespace(
            wet=rng.random((1, 2, 24, 72)) > 0.2, lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5)
        )
        g = compile_grid(torch.from_numpy(data.wet))
        x = torch.from_numpy(rng.normal(size=(88, 3, 2, 24, 72)).astype(np.float32))
        fields = core.split(x, g.take(torch.zeros(len(x), dtype=torch.long)))
        clean, d, m, mt, t = fields
        q = core.predict.exchange(clean, data)[0]
        patterns = core.attribution.thermal_patterns(data)[0]
        prepared = ((d, mt, t, clean, q - m[50:], core.corners((clean[65:], mt[65:]), patterns)), g, None)
        original = replay.components(x.numpy(), data)
        for ours, check in zip((m, d, clean - mt, t), original):
            np.testing.assert_allclose(ours.numpy(), check, atol=7e-7)
        net = core.ex.instantiate(core.cells.CellKey("B", 7, 12, 43)).eval()
        actual = core.evaluate(net, prepared)
        reference = replay.coupled(net, original, g)
        np.testing.assert_allclose(actual["k"], reference, atol=1e-5)
        np.testing.assert_allclose(
            actual["exchange"], replay.coupled(net, replay.components(q.numpy(), data), g), atol=1e-5
        )
        raw_corners = replay.corner_inputs(
            clean[65:].numpy(), original[2][65:], data, (patterns["heat"], patterns["tilt"])
        )
        for i, a in enumerate(raw_corners):
            for j, v in enumerate(a):
                np.testing.assert_allclose(
                    actual["corners"][i, j], replay.replay.predict(net, v, g, False), atol=1e-5
                )

    def test_limiting_cases(self):
        g = compile_grid(torch.ones((1, 2, 24, 72), dtype=torch.bool))
        grid = g.take(torch.zeros(3, dtype=torch.long))
        net = core.ex.instantiate(core.cells.CellKey("C", 13, 4, 44)).eval()

        def f(x):
            return core.predict.batch(net, x, g, False)

        x = torch.randn((3, 3, 2, 24, 72), generator=torch.Generator().manual_seed(90))
        clean, d, m, mt, t = core.split(x, grid)
        u = clean - mt
        for z, expected in ((d, f(d)), (mt, f(mt)), (u + m, f(u) + f(m) - f(m * 0))):
            _, zd, _, zmt, zt = core.split(z, grid)
            np.testing.assert_allclose(f(zd) + f(zmt) - f(zt), expected, atol=1e-5, rtol=0)

    def test_full_estimators_and_anchors(self):
        rng = np.random.default_rng(823)

        def same(x):
            return np.broadcast_to(x, (3, 4, 5, *x.shape))

        y = np.broadcast_to(rng.normal(size=(88, 12, 1)), (88, 12, 22))
        old = same(y + rng.normal(size=y.shape))
        k = same(0.8 * y + rng.normal(size=y.shape))
        offset = same(rng.normal(size=(38, 12, 22)))
        member = rng.normal(size=(21, 139, 12, 6))
        main = dict(
            truth=y,
            fit_truth=np.broadcast_to(rng.normal(size=(70, 12, 1)) + 0.4, (70, 12, 22)),
            forecast=old,
            rest=old,
            level=np.zeros_like(old),
            null=np.zeros_like(old[:, :, :, 0]),
            exchange=np.repeat((old[:, :, :, 50:] + offset)[:, :, :, None], 3, axis=3),
            member_truth=member,
            member_pred=same(np.stack((0.7 * member, 1.4 * member))),
        )
        probe = dict(
            joint=old,
            k=k,
            exchange=k[:, :, :, 50:] + offset,
            corners=same(rng.normal(size=(2, 4, 23, 12, 22))),
            held=same(1.12 * member[list(core.ex.HELD)]),
        )
        core.check(main, probe)
        rows = core.stats.tables(main, probe, 31)
        expected = review.tables(main, probe, 31)
        self.assertEqual(core.stats.COUNTS, review.ROWS)
        for name, items in rows.items():
            check_table(core.csv.csv_bytes(items), expected[name], name)
        probe["exchange"][1, 1, 3, 2, 2, 3] += 0.1
        with self.assertRaises(ValueError):
            core.check(main, probe)
