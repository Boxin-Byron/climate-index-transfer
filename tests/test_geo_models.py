"""Synthetic checks for the matched-budget geographic models (no archive data)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_geo.grid import compile_grid
    from ocean_geo import models


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestGeoModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.old_threads)

    def _sample(self):
        generator = torch.Generator().manual_seed(4027)
        x = torch.randn(2, 3, 2, 24, 72, generator=generator)
        wet = torch.rand(2, 2, 24, 72, generator=generator) > 0.2
        wet[:, 0, :, :8] = False
        wet[:, 1, :, 8:16] = False
        return x, wet, compile_grid(wet).take(torch.arange(2))

    def test_parameter_budget_gradients_and_matched_initialization(self):
        x, wet, g = self._sample()
        shared = None
        for name, budget in zip("ABC", (3057, 2865, 3041)):
            with self.subTest(name=name):
                torch.manual_seed(18)
                net = models.build(name).train()
                self.assertEqual(sum(p.numel() for p in net.parameters()), budget)
                common = {
                    key: value.clone()
                    for key, value in net.state_dict().items()
                    if not key.startswith("second.")
                }
                if shared is None:
                    shared = common
                else:
                    self.assertEqual(shared.keys(), common.keys())
                    for key in shared:
                        torch.testing.assert_close(shared[key], common[key], rtol=0, atol=0)
                query = x.clone().requires_grad_()
                result = net(query, g)
                self.assertEqual(result.shape, (2,))
                result.square().mean().backward()
                for key, parameter in net.named_parameters():
                    self.assertIsNotNone(parameter.grad, key)
                    self.assertTrue(parameter.grad.isfinite().all(), key)
                    self.assertGreater(parameter.grad.abs().max().item(), 0.0, key)
                self.assertTrue(query.grad.isfinite().all())
                self.assertTrue((query.grad.masked_select(~wet[:, None]) == 0).all())

    def test_dry_values_and_empty_common_support(self):
        x, wet, _ = self._sample()
        wet[1] = False
        wet[1, 0, :, :36] = True
        wet[1, 1, :, 36:] = True
        g = compile_grid(wet)
        replaced = x.masked_fill(~wet[:, None], float("nan"))
        for name in "ABC":
            with self.subTest(name=name):
                net = models.build(name).eval()
                with torch.no_grad():
                    local, second = net.branches(replaced, g)
                    canonical = net(x, g)
                    result = net(replaced, g)
                    features = net.features(local, second, g)
                self.assertEqual(local.shape, (2, 3, 302, 4))
                self.assertEqual(second.shape, (2, 3, 302, 4))
                self.assertEqual(features.shape, (2, 16))
                self.assertTrue(result.isfinite().all())
                torch.testing.assert_close(canonical, result, rtol=0, atol=0)
                self.assertEqual(local[1].count_nonzero(), 0)
                self.assertEqual(second[1].count_nonzero(), 0)
                self.assertEqual(features[1].count_nonzero(), 0)
                torch.testing.assert_close(result[1], net.readout.bias[0])

    def test_fixed_channels_preserve_signed_constants_for_each_wet_mask(self):
        _, wet, g = self._sample()
        values = torch.tensor([[2.0, -3.0], [-0.5, 4.0], [1.0, -2.0]])
        x = values[None, :, :, None, None].expand(2, -1, -1, 24, 72).clone()
        for name in "ABC":
            with self.subTest(name=name), torch.no_grad():
                net = models.build(name).eval()
                local, second = net.branches(x, g)
                expected = values[None, :, None, :] * g.block_valid[:, None, :, None]
                for branch in local, second:
                    torch.testing.assert_close(branch[..., :2], expected, atol=2e-6, rtol=2e-6)
                    self.assertTrue(branch.isfinite().all())
                if name == "A":
                    torch.testing.assert_close(
                        second[..., 2:], torch.zeros_like(second[..., 2:]), rtol=0, atol=2e-6
                    )
                # The masks also apply before pooling and separately to the two
                # temperature channels versus the jointly learned channels.
                raw = net.second(x.masked_fill(~wet[:, None], 0.0), g)
                self.assertTrue((raw[:, :, :2].masked_select(~wet[:, None]) == 0).all())
                self.assertTrue((raw[:, :, 2:].masked_select(~g.common[:, None, None]) == 0).all())

    def test_fourier_matches_explicit_independent_signed_mode_construction(self):
        x, wet, g = self._sample()
        x = x.masked_fill(~wet[:, None], 0.0)
        branch = models.FourierBranch()
        weight = torch.view_as_complex(branch.weight.detach())
        axis = torch.view_as_complex(branch.axis.detach())
        support = wet[:, None] * g.area
        mean = (x * support).sum((-2, -1), keepdim=True) / support.sum((-2, -1), keepdim=True)
        centered = (x - mean) * wet[:, None]
        spectrum = torch.fft.rfft2(torch.nn.functional.pad(centered, (0, 0, 4, 4)), norm="ortho")
        fixed_freq = torch.zeros_like(spectrum)
        mixed_freq = torch.zeros_like(spectrum)
        for lat in range(-3, 4):
            for lon in range(6):
                coeff = spectrum[..., lat, lon]
                fixed_freq[..., lat, lon] = coeff
                if lon > 0:
                    matrix = weight[lat + 3, lon - 1]
                elif lat > 0:
                    matrix = axis[lat - 1]
                elif lat < 0:
                    matrix = axis[-lat - 1].conj()
                else:
                    continue
                mixed_freq[..., lat, lon] = coeff @ matrix
        self.assertEqual(mixed_freq[..., 0, 0].count_nonzero(), 0)
        for lat in (1, 2, 3):
            torch.testing.assert_close(mixed_freq[..., lat, 0], mixed_freq[..., -lat, 0].conj())
        fixed = torch.fft.irfft2(fixed_freq, s=(32, 72), norm="ortho")[..., 4:-4, :]
        mixed = torch.fft.irfft2(mixed_freq, s=(32, 72), norm="ortho")[..., 4:-4, :]
        fixed_mean = (fixed * support).sum((-2, -1), keepdim=True) / support.sum((-2, -1), keepdim=True)
        expected_fixed = (fixed - fixed_mean + mean) * wet[:, None]
        expected_mixed = mixed * g.common[:, None, None]
        actual = branch(x, g)
        torch.testing.assert_close(actual[:, :, :2], expected_fixed, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual[:, :, 2:], expected_mixed, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(g.wet_mean(actual[:, :, :2]), mean, rtol=2e-5, atol=2e-6)

    def test_opposite_phase_and_trends_are_visible_before_readout(self):
        g = compile_grid(torch.ones(1, 2, 24, 72, dtype=torch.bool))
        longitude = torch.arange(72, dtype=torch.float32) * (2 * torch.pi / 72)
        field = torch.stack((longitude.sin(), longitude.cos())).expand(24, -1, -1).transpose(0, 1)
        increasing = field[None, None] * torch.tensor([-1.0, 0.0, 1.0])[None, :, None, None, None]
        decreasing = field[None, None] * torch.tensor([3.0, 2.0, 1.0])[None, :, None, None, None]
        for name in "ABC":
            with self.subTest(name=name), torch.no_grad():
                net = models.build(name).eval()
                local, second = net.branches(increasing, g)
                negative_local, negative_second = net.branches(-increasing, g)
                for original, opposite in ((local, negative_local), (second, negative_second)):
                    self.assertGreater(original[:, -1, :, :2].abs().max().item(), 0.1)
                    torch.testing.assert_close(original[..., :2], -opposite[..., :2], rtol=1e-5, atol=1e-6)
                reverse_local, reverse_second = net.branches(decreasing, g)
                fused = torch.cat((local, second), dim=-1)
                temporal = net.temporal(local, second)
                other = net.temporal(reverse_local, reverse_second)
                last, early_change, late_change = temporal.split(8, dim=-1)
                torch.testing.assert_close(last, fused[:, -1])
                torch.testing.assert_close(last - late_change, fused[:, 1], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(
                    last - late_change - early_change, fused[:, 0], rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(last, other[..., :8], rtol=0, atol=0)
                self.assertGreater((temporal[..., 8:] - other[..., 8:]).abs().max().item(), 0.1)
                if name == "B":
                    altered = increasing.clone()
                    altered[:, 1] += 5 * torch.randn_like(altered[:, 1])
                    moved = net.branches(altered, g)[1]
                    torch.testing.assert_close(moved[:, [0, 2]], second[:, [0, 2]])
                    self.assertGreater((moved[:, 1] - second[:, 1]).abs().max().item(), 1e-4)

    def test_narrow_opposite_pulses_have_distinct_spatial_resolutions(self):
        g = compile_grid(torch.ones(1, 2, 24, 72, dtype=torch.bool))
        x = torch.zeros(1, 3, 2, 24, 72)
        x[:, :, 0, 11, 30] = 1.0
        x[:, :, 0, 11, 31] = -1.0
        with torch.no_grad():
            local = models.LocalBranch()(x, g)[0, 0, 0]
            broadened = models.LocalBranch(dilation=2)(x, g)[0, 0, 0]
            spectral = models.FourierBranch()(x, g)[0, 0, 0]
            regional = models.RegionBranch()(x, g)[0, 0, 0]
        torch.testing.assert_close(local[11, 29:33], torch.tensor([1 / 3, 0.0, 0.0, -1 / 3]))
        torch.testing.assert_close(broadened[11, 28:34], torch.tensor([1 / 5, 0.0, 0.0, 0.0, 0.0, -1 / 5]))
        # A still carries a small long-wave response. B pools the two opposing
        # pulses inside one region to zero, with no raw-location bypass.
        self.assertGreater(spectral.abs().max().item(), 1e-6)
        self.assertLess(spectral.abs().max().item(), broadened.abs().max().item())
        self.assertEqual(regional.count_nonzero(), 0)

    def test_convolution_longitude_wrap_and_latitude_nonwrap(self):
        for dilation in (1, 2):
            with self.subTest(dilation=dilation), torch.no_grad():
                conv = models.ZonalConv(1, 1, dilation)
                conv.conv.weight.zero_()
                conv.conv.weight[0, 0, 1, 0] = 1.0
                conv.conv.weight[0, 0, 0, 1] = 1.0
                x = torch.zeros(1, 1, 24, 72)
                x[0, 0, 10, 72 - dilation] = 2.0
                x[0, 0, 23, 12] = 5.0
                result = conv(x)
                self.assertEqual(result[0, 0, 10, 0].item(), 2.0)
                self.assertEqual(result[0, 0, 0, 12].item(), 0.0)

    def test_common_wet_edge_restricts_attention_without_raw_bypass(self):
        wet = torch.zeros(1, 2, 24, 72, dtype=torch.bool)
        wet[:, :, 0, 0] = True
        wet[:, :, 0, 7] = True
        separated = compile_grid(wet)
        wet[:, :, 0, 3:5] = True
        joined = compile_grid(wet)
        indices = separated.block_index.reshape(24, 72)
        first, second = indices[0, 0], indices[0, 7]
        tokens = torch.zeros(1, 302, 24)
        modified = tokens.clone()
        modified[0, second, 0] = 2.0
        attention = models.NeighborAttention().eval()
        with torch.no_grad():
            for parameter in attention.parameters():
                parameter.zero_()
            attention.attention_norm.weight.fill_(1)
            attention.value.weight[0, 0] = 1
            attention.out.weight[0, 0] = 1
            self.assertEqual(
                (attention(modified, separated) - attention(tokens, separated))[0, first].count_nonzero(), 0
            )
            self.assertGreater(
                (attention(modified, joined) - attention(tokens, joined))[0, first, 0].item(), 0.1
            )

        x, _, g = self._sample()
        for name in "ABC":
            with self.subTest(name=name), torch.no_grad():
                net = models.build(name).eval()
                local, second = net.branches(x, g)
                expected = net.readout(net.features(local, second, g)).squeeze(-1)
                torch.testing.assert_close(expected, net(x, g), rtol=0, atol=0)
                zeros = torch.zeros_like(local)
                with patch.object(net, "branches", return_value=(zeros, zeros)):
                    torch.testing.assert_close(net(x, g), net(-10 * x, g), rtol=0, atol=0)
                features = net.features(local, second, g)
                self.assertGreater((features - net.features(local, zeros, g)).abs().max().item(), 1e-5)
                self.assertGreater((features - net.features(zeros, second, g)).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
