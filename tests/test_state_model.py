"""Synthetic checks of the six-coordinate projection and conditioned R4 residual."""

from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_cell.training import CellKey
    from ocean_geo.grid import compile_grid
    from ocean_rank.model import expanded
    from ocean_state import probe
    from ocean_state.model import Residual, decompose


@unittest.skipIf(torch is None, "NumPy or PyTorch not installed")
class TestStateModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        generator = torch.Generator().manual_seed(458)
        self.x = torch.randn(3, 3, 2, 24, 72, generator=generator)
        self.background = torch.randn(3, 2, 24, 72, generator=generator)
        self.wet = torch.rand(3, 2, 24, 72, generator=generator) > 0.2
        self.wet[0, 1, 10:13, 24:31] = False
        self.wet[1, 1, 10:13, 50:57] = False
        self.g = compile_grid(self.wet)

    def reference(self, wet):
        source = SimpleNamespace(lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5), wet=wet.numpy())
        weights = np.stack([probe.basis(source, i) for i in range(len(wet))])
        patterns = np.zeros((len(wet), 3, 2, 24, 72))
        patterns[:, 0, 0] = weights[:, 0] > 0
        patterns[:, 1, 1] = weights[:, 1] > 0
        for i in range(len(wet)):
            patterns[i, 2, 1] = probe.perturb.build_perturbation_patterns(
                source.lat, source.lon, source.wet[i, 1]
            )["tilt_unit"]
        return weights, torch.from_numpy(patterns)

    def test_probe_coordinates_projection_reconstruction_and_dry_mask(self):
        x = self.x.masked_fill(~self.wet[:, None], float("nan"))
        background = self.background.masked_fill(~self.wet, float("nan"))
        clean = x.masked_fill(~self.wet[:, None], 0.0).double()
        clean_background = background.masked_fill(~self.wet, 0.0).double()
        weights, patterns = self.reference(self.wet)
        monthly = np.stack(
            [
                np.einsum("bthw,bhw->bt", clean[:, :, channel].numpy(), weights[:, i])
                for i, channel in enumerate((0, 1, 1))
            ],
            axis=-1,
        )
        reference_coords = np.concatenate((monthly.mean(1), monthly[:, 2] - monthly[:, 0]), axis=1)
        coords, raw, relative = decompose(x, background, self.g)
        self.assertEqual(coords.dtype, torch.float64)
        np.testing.assert_allclose(coords.numpy(), reference_coords, atol=1e-13, rtol=1e-13)
        temporal = coords[:, None, :3] + torch.tensor([-0.5, 0, 0.5])[None, :, None] * coords[:, None, 3:]
        physical = torch.einsum("btk,bkchw->btchw", temporal, patterns)
        torch.testing.assert_close(raw.double() + physical, clean, atol=3e-7, rtol=1e-7)
        bg_coords = torch.from_numpy(
            np.stack(
                [
                    np.einsum("bhw,bhw->b", clean_background[:, channel].numpy(), weights[:, i])
                    for i, channel in enumerate((0, 1, 1))
                ],
                axis=-1,
            )
        )
        bg_residual = clean_background - torch.einsum("bk,bkchw->bchw", bg_coords, patterns)
        torch.testing.assert_close(
            relative.double() + bg_residual[:, None], raw.double(), atol=5e-7, rtol=1e-7
        )

        for result in (raw, relative):
            self.assertEqual(result.dtype, torch.float32)
            self.assertTrue(result.isfinite().all())
            self.assertEqual(result.masked_select(~self.wet[:, None]).count_nonzero(), 0)
            residual_coords, again, _ = decompose(result, torch.zeros_like(background), self.g)
            torch.testing.assert_close(residual_coords, torch.zeros_like(coords), atol=8e-8, rtol=0)
            torch.testing.assert_close(again, result, atol=2e-7, rtol=1e-6)
        order = torch.tensor([2, 0, 1])
        for actual, expected in zip(
            decompose(x[order], background[order], self.g.take(order)), (coords, raw, relative)
        ):
            torch.testing.assert_close(actual, expected[order], atol=0, rtol=0)

    def test_curvature_and_static_physical_background(self):
        _, patterns = self.reference(self.wet)
        curvature = torch.tensor([0.25, -0.5, 0.25])
        x = (patterns.sum(dim=1)[:, None] * curvature[None, :, None, None, None]).float()
        pure_background = torch.einsum(
            "bk,bkchw->bchw", torch.tensor([[0.1, 0.2, -0.3]]).double().expand(3, -1), patterns
        ).float()
        coords, raw, relative = decompose(x, pure_background, self.g)
        torch.testing.assert_close(coords, torch.zeros_like(coords), atol=1e-8, rtol=0)
        torch.testing.assert_close(raw, x, atol=1e-8, rtol=0)
        torch.testing.assert_close(relative, raw, atol=6e-8, rtol=0)
        self.assertGreater(float(raw.abs().max()), 0.3)

    def test_missing_support_and_invalid_wet_values(self):
        for region, channel in ((2, 0), (0, 1), (1, 1)):
            wet = self.wet.clone()
            wet[0, channel] &= ~self.g.region_membership[region]
            with self.subTest(region=region), self.assertRaisesRegex(ValueError, "support"):
                decompose(self.x, self.background, compile_grid(wet))
        bad = self.x.masked_fill(self.wet[:, None], float("nan"))
        with self.assertRaisesRegex(ValueError, "finite"):
            decompose(bad, self.background, self.g)

    def test_r4_initialization_and_zero_residual(self):
        coords, raw, _ = decompose(self.x, self.background, self.g)
        for name, size in zip("ABC", (3121, 2929, 3105)):
            key = CellKey(name, 13, 3, 42)
            ref = expanded(key, 4).state_dict()
            for coupled in (False, True):
                with self.subTest(name=name, coupled=coupled), torch.no_grad():
                    net = Residual(key, coupled).eval()
                    self.assertEqual(sum(p.numel() for p in net.parameters()), size + 5 * coupled)
                    self.assertEqual("gate" in net.state_dict(), coupled)
                    self.assertEqual(ref.keys(), net.net.state_dict().keys())
                    for param, value in net.net.state_dict().items():
                        expected = torch.zeros_like(value) if param.startswith("readout.") else ref[param]
                        torch.testing.assert_close(value, expected, atol=0, rtol=0)
                    for value in (*net.components(raw, coords, self.g), net(raw, coords, self.g)):
                        self.assertEqual(value.dtype, torch.float32)
                        self.assertEqual(value.shape, (len(raw),))
                        self.assertEqual(value.count_nonzero(), 0)

    def test_heat_tilt_tendency_four_corner_and_static_tilt_null(self):
        wet = torch.ones(4, 2, 24, 72, dtype=torch.bool)
        g = compile_grid(wet)
        _, patterns = self.reference(wet)
        heat = torch.tensor([0.4, 0.4, -0.4, -0.4])
        tilt = torch.tensor([0.3, -0.3, 0.3, -0.3])
        heat_field = patterns[:, 1, None] * heat[:, None, None, None, None]
        tilt_static = patterns[:, 2, None] * tilt[:, None, None, None, None]
        tilt_dynamic = tilt_static * torch.tensor([-0.5, 0, 0.5])[None, :, None, None, None]
        base = Residual(CellKey("A", 13, 3, 42), True).eval()
        with torch.no_grad():
            base.gate[0] = 1.7
            zero = torch.zeros_like(wet, dtype=torch.float32)
            dynamic_coords, dynamic, _ = decompose((heat_field + tilt_dynamic).float(), zero, g)
            static_coords, static, _ = decompose(
                (heat_field + tilt_static).expand(-1, 3, -1, -1, -1).float(), zero, g
            )
            result = base(dynamic, dynamic_coords, g)
            expected = 1.7 * heat.tanh() * tilt
            torch.testing.assert_close(result, expected, atol=1e-7, rtol=1e-6)
            contrast = result[0] - result[1] - result[2] + result[3]
            torch.testing.assert_close(contrast, 4 * 1.7 * torch.tensor(0.4).tanh() * 0.3)
            self.assertEqual(base(static, static_coords, g).count_nonzero(), 0)

    def test_nonzero_spatial_gate_and_base_readout(self):
        coords, raw, _ = decompose(self.x, self.background, self.g)
        for name in "ABC":
            with self.subTest(name=name), torch.no_grad():
                key = CellKey(name, 13, 3, 42)
                net = Residual(key, True).eval()
                net.gate.copy_(torch.tensor([0.3, 0.5, -0.2, 0.7, 0.4]))
                net.net.readout.bias.fill_(0.1)
                net.net.readout.weight.fill_(0.2)
                z = net.net.features(*net.net.branches(raw, self.g), self.g)
                heat = coords[:, 1].float().tanh()
                expected = (
                    net.net.readout(z).squeeze(-1),
                    heat * 0.3 * coords[:, 5].float(),
                    heat * ((z[:, :4] - z[:, 4:8]) @ net.gate[1:]),
                )
                self.assertGreater(float(expected[2].abs().max()), 1e-6)
                for actual, value in zip(net.components(raw, coords, self.g), expected):
                    torch.testing.assert_close(actual, value, atol=0, rtol=0)
                torch.testing.assert_close(net(raw, coords, self.g), sum(expected), atol=0, rtol=0)

    def test_zero_initialized_gate_receives_gradients(self):
        coords, raw, _ = decompose(self.x, self.background, self.g)
        net = Residual(CellKey("A", 13, 3, 42), True).eval()
        (net(raw, coords, self.g) - torch.tensor([-1.0, 0.5, 2.0])).square().mean().backward()
        self.assertTrue(net.gate.grad.isfinite().all())
        self.assertEqual(net.gate.grad.count_nonzero(), 5)
        self.assertGreater(float(net.net.readout.weight.grad.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
