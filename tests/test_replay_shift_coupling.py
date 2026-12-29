from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation import replay_shift_coupling as replay

try:
    import numpy as np
except ImportError:
    np = None


class CoverageTests(unittest.TestCase):
    def test_frozen_models_and_held_coverage(self):
        self.assertEqual(len(replay.old.JOBS) * len(replay.ARMS) * len(replay.fit.MODELS), 15840)
        held = sum(job[2] in replay.fit.PROBE for job in replay.old.JOBS)
        self.assertEqual(held * len(replay.ARMS) * len(replay.fit.MODELS), 4320)
        self.assertEqual(replay.STATES, 20160)
        self.assertEqual(replay.SHAPES["held"], (3, 4, 5, 3, 139, 12, 6))


@unittest.skipIf(np is None, "NumPy required")
class CouplingTests(unittest.TestCase):
    def setUp(self):
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        wet[0, 0, 11, 25] = False
        wet[0, 1, 13, 41] = False
        self.source = SimpleNamespace(wet=wet, lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5))

    def test_stationary_exterior_decomposition(self):
        x = np.random.default_rng(2).normal(size=(8, 3, 2, 24, 72)).astype(np.float32)
        m, d, u, t = replay.components(x, self.source)
        clean = np.where(self.source.wet[0], x, 0)
        lat, lon = self.source.lat[:, None], self.source.lon[None, :]
        eq = (abs(lat) <= 5) & (lon >= 120) & (lon <= 280)
        exterior = self.source.wet[0] & ~eq
        np.testing.assert_allclose(m + d, clean, atol=3e-7)
        np.testing.assert_allclose(t + u, d, atol=3e-7)
        np.testing.assert_array_equal(u[..., ~exterior], 0.0)
        np.testing.assert_array_equal(u[:, 0], u[:, 2])
        np.testing.assert_allclose(t.mean(axis=1)[..., exterior], 0.0, atol=2e-7)
        # The first row outside E has full weight, including the nearby sideband.
        i, j = list(self.source.lat).index(10), list(self.source.lon).index(200)
        np.testing.assert_allclose(u[:, 0, :, i, j], clean[:, :, :, i, j].mean(axis=1), atol=2e-7)

    def test_coupling_identity_and_nonlinear_formula(self):
        x = np.random.default_rng(3).normal(size=(3, 3, 2, 24, 72)).astype(np.float32)
        fields = replay.components(x, self.source)
        m, d, u, t = fields

        def base(values):
            return np.sum(values.astype(float) ** 2, axis=(1, 2, 3, 4)) + 4.0

        def predict(_net, values, _geom, separate, members=None):
            self.assertFalse(separate)
            return base(values)

        with patch.object(replay.replay, "predict", predict):
            expected = base(d) + base(m + t) - base(t)
            np.testing.assert_array_equal(replay.coupled(None, fields, None), expected)
            np.testing.assert_allclose(
                replay.coupled(None, (m, d, u * 0, d), None), base(m + d), atol=1e-10
            )
            np.testing.assert_allclose(replay.coupled(None, (m * 0, d, u, t), None), base(d), atol=1e-10)

    def test_four_corners_preserve_masks_and_sign_order(self):
        x = np.random.default_rng(5).normal(size=(5, 3, 2, 24, 72)).astype(np.float32)
        _, _, u, _ = replay.components(x, self.source)
        patterns = replay.old.geographic_proxies(self.source)[1]
        worlds = replay.corner_inputs(x, u, self.source, patterns)
        self.assertEqual(worlds.shape, (2, 4, 5, 3, 2, 24, 72))
        for i, base in enumerate((x, x - u)):
            for j, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                np.testing.assert_array_equal(worlds[i, j, :, :, 0], base[:, :, 0])
                np.testing.assert_array_equal(
                    worlds[i, j, :, :, 1] - base[:, :, 1],
                    (base[:, :, 1] + (0.2 * (a * patterns[0] + b * patterns[1])).astype(np.float32))
                    - base[:, :, 1],
                )

    def test_held_calendar_and_each_member_wet_mask(self):
        fields = np.broadcast_to(
            np.arange(21, dtype=np.float32)[:, None, None, None, None], (21, 1716, 2, 24, 72)
        )
        labels = np.broadcast_to(np.arange(21, dtype=np.float64)[:, None, None], (21, 141, 12))
        wet = np.ones((21, 2, 24, 72), dtype=bool)
        wet[replay.fit.HELD[1], 0, 11, 40] = False
        cmip = SimpleNamespace(
            fields=fields, labels=labels, wet=wet, lat=self.source.lat, lon=self.source.lon
        )
        held = replay.held_source(cmip)
        components, truth = replay.held_inputs(held, 23, 12)
        np.testing.assert_array_equal(truth[:, 0], replay.fit.HELD)
        self.assertEqual(len(components), 3)
        for m, (level, rest, _, _) in enumerate(components):
            expected = np.where(wet[replay.fit.HELD[m]], replay.fit.HELD[m], 0.0)
            np.testing.assert_allclose(level[0, 0] + rest[0, 0], expected, atol=1e-5)

    def test_selected_checkpoint_matches_old_independent_evidence(self):
        task = ("B", 2, 1, 42)
        tag = replay.raw.identity(task)
        evidence = {"main/" + tag: dict(pred="pred", states=[[f"sha{i}", f"state{i}"] for i in range(8)])}
        evidence["members/" + tag] = evidence["main/" + tag]
        later = ("B", 7, 1, 42)
        evidence["members/" + replay.raw.identity(later)] = evidence["main/" + tag]
        ctx = SimpleNamespace(root=Path("."), reference=Path("."), context=object(), evidence=evidence)
        files = {
            (arm, ep): (Path(f"{arm}{ep}.pt"), f"sha{i * 2 + j}")
            for i, arm in enumerate(replay.ARMS)
            for j, ep in enumerate(replay.fit.PRE)
        }
        initial = {arm: "init" for arm in replay.ARMS}
        with (
            patch.object(replay.replay, "read_forecast", return_value=({"pred": "pred"}, {})),
            patch.object(replay.replay, "weight_files", return_value=(files, initial, None)),
            patch.object(replay.fit, "initial_network", return_value=object()),
            patch.object(replay.rank_inner, "initial_digest", return_value="init"),
            patch.object(replay.rank_inner, "checkpoint", side_effect=lambda n, p, h: "state" + h[3:]),
        ):
            _, _, states = replay.load_selected(ctx, "main", task)
            self.assertEqual([s[0].name for s in states], [arm + "4.pt" for arm in replay.ARMS])
            _, _, states = replay.load_selected(ctx, "members", task)
            self.assertEqual([s[0].name for s in states], [arm + "4.pt" for arm in replay.ARMS])
            _, _, states = replay.load_selected(ctx, "members", later)
            self.assertEqual([s[0].name for s in states], [arm + "1.pt" for arm in replay.ARMS])
            evidence["main/" + tag]["states"][1][1] = "bad"
            with self.assertRaises(ValueError):
                replay.load_selected(ctx, "main", task)

    def test_separated_arm_static_exchange_identity_is_checked(self):
        native = np.arange(88, dtype=np.float64)
        shifted = native[50:] + 0.1
        truth, fitted = np.zeros(88), np.zeros(70)
        saved = dict(
            truth=truth,
            fit_truth=fitted,
            forecast=np.tile(native, (4, 1)),
            rest=np.tile(native, (4, 1)),
            level=np.full((4, 88), 2.0),
            null=np.full(4, 2.0),
            exchange=np.tile(shifted, (4, 3, 1)),
        )
        d = SimpleNamespace(soda_geom=None)
        corners = np.zeros((2, 4, 23))
        task = ("B", 2, 1, 42)
        with (
            patch.object(replay, "load_selected", return_value=([None] * 4, saved, [])),
            patch.object(
                replay.replay, "predict", side_effect=lambda n, x, g, s: np.arange(len(x), dtype=float)
            ),
            patch.object(replay, "coupled", side_effect=lambda n, f, g: native if f == "base" else shifted),
        ):
            saved["rest"][1, 0] += 5e-6
            _, _, error = replay.replay_main(d, task, truth, truth, fitted, "base", "shifted", corners)
            self.assertAlmostEqual(error, 5e-6)
            saved["rest"][1, 0] += 2e-5
            with self.assertRaises(ValueError):
                replay.replay_main(d, task, truth, truth, fitted, "base", "shifted", corners)
            saved["rest"][1, 0] = native[0]
            saved["exchange"][3, 0, 0] += 2e-5
            with self.assertRaises(ValueError):
                replay.replay_main(d, task, truth, truth, fitted, "base", "shifted", corners)

    def test_real_network_zero_exterior_identity(self):
        try:
            import torch
            from ocean_geo.grid import compile_grid
        except ImportError:
            self.skipTest("PyTorch required")
        replay.old.configure_environment()
        replay.raw.configure_threads()
        geom = compile_grid(torch.from_numpy(self.source.wet))
        net = replay.fit.initial_network(("A", 13, 1, 42))
        x = np.random.default_rng(6).normal(size=(3, 3, 2, 24, 72)).astype(np.float32)
        lat, lon = self.source.lat[:, None], self.source.lon[None, :]
        core = (abs(lat) <= 5) & (lon >= 120) & (lon <= 280)
        x[..., ~core] = 0
        fields = replay.components(x, self.source)
        self.assertFalse(fields[2].any())
        ordinary = replay.replay.predict(net, x, geom, False)
        coupled = replay.coupled(net, fields, geom)
        np.testing.assert_allclose(coupled, ordinary, rtol=0.0, atol=replay.TOL)


if __name__ == "__main__":
    unittest.main()
