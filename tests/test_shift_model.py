"""Synthetic verification of the paired R4 heat-state separation."""

import copy
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_cell.training import CellKey
    from ocean_geo.grid import compile_grid
    from ocean_rank.model import expanded
    from ocean_shift.model import predict, split


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestShiftModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def sample(self):
        gen = torch.Generator().manual_seed(1721)
        x = torch.randn(3, 3, 2, 24, 72, generator=gen)
        wet = torch.rand(3, 2, 24, 72, generator=gen) > 0.2
        wet[0, 0, 10:13, 24:32] = False
        wet[1, 1, 10:13, 50:57] = False
        return x, wet, compile_grid(wet)

    def geometry(self):
        lat = torch.arange(-55, 65, 5, dtype=torch.float64)[:, None]
        lon = torch.arange(0, 360, 5)[None, :]
        equator = (lat.abs() <= 5) & (lon >= 120) & (lon <= 280)
        area = lat.deg2rad().cos().expand(24, 72)
        return equator, area

    def network(self, name):
        return expanded(CellKey(name, 13, 12, 42), 4)

    def reference(self, net, d, m, g, rng):
        values = []
        for field in (d, m, torch.zeros_like(d)):
            torch.set_rng_state(rng)
            values.append(net(field, g))
        return values[0] + (values[1] - values[2])

    def test_wet_area_means_reconstruction_and_year_independence(self):
        x, wet, g = self.sample()
        x = x.masked_fill(~wet[:, None], float("nan"))
        d, m = split(x, g)
        clean = x.masked_fill(~wet[:, None], 0.0)
        eq, area = self.geometry()
        torch.testing.assert_close(d + m, clean, atol=2e-7, rtol=1e-6)
        torch.testing.assert_close(d[..., ~eq], clean[..., ~eq], atol=0, rtol=0)
        self.assertEqual(m[..., ~eq].count_nonzero(), 0)
        for b in range(len(x)):
            for v in range(2):
                active = eq & wet[b, v]
                self.assertGreater(active.count_nonzero(), 0)
                for t in range(3):
                    expected = (x[b, t, v, active].double() * area[active]).sum() / area[active].sum()
                    torch.testing.assert_close(
                        m[b, t, v, active], expected.float().expand_as(m[b, t, v, active])
                    )
                    center = (d[b, t, v, active].double() * area[active]).sum() / area[active].sum()
                    self.assertLess(abs(float(center)), 2e-8)
        for output in (d, m):
            self.assertTrue(output.isfinite().all())
            self.assertEqual(output.masked_select(~wet[:, None]).count_nonzero(), 0)

        # A year/batch permutation may never mix the members or monthly climatologies.
        order = torch.tensor([2, 0, 1])
        mixed = split(x[order], g.take(order))
        torch.testing.assert_close(mixed[0], d[order], atol=0, rtol=0)
        torch.testing.assert_close(mixed[1], m[order], atol=0, rtol=0)

    def test_heat_and_zero_mean_tilt_isolate_paths(self):
        x, wet, g = self.sample()
        eq, area = self.geometry()
        d, m = split(x, g)
        support = (wet[:, None] & eq).expand_as(x)
        heat = torch.tensor([[0.2, -0.1], [0.1, 0.2], [-0.1, 0.3]])[None, :, :, None, None]
        uniform = support * heat
        d1, m1 = split(x + uniform, g)
        torch.testing.assert_close(d1, d, atol=3e-7, rtol=1e-6)
        torch.testing.assert_close(m1 - m, uniform, atol=3e-7, rtol=1e-6)

        west = torch.where(torch.arange(72)[None, :] < 40, 1.0, -1.0)
        t300_support = wet[:, 1] & eq
        weights = t300_support * area
        center = (weights * west).sum((-2, -1), keepdim=True) / weights.sum((-2, -1), keepdim=True)
        tilt = torch.zeros_like(x)
        tilt[:, :, 1] = ((west - center) * t300_support * 0.2).float()[:, None]
        d2, m2 = split(x + tilt, g)
        torch.testing.assert_close(d2 - d, tilt, atol=3e-7, rtol=1e-6)
        torch.testing.assert_close(m2, m, atol=3e-8, rtol=1e-6)

    def test_mean_path_keeps_two_ordered_month_differences(self):
        eq, _ = self.geometry()
        g = compile_grid(torch.ones(2, 2, 24, 72, dtype=torch.bool))
        series = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 3.0]])[:, :, None, None, None]
        x = series.expand(2, 3, 2, 24, 72) * eq
        d, m = split(x, g)
        self.assertEqual(d.count_nonzero(), 0)
        for name in "ABC":
            with self.subTest(name=name), torch.no_grad():
                net = self.network(name)
                tokens = net.temporal(*net.branches(m, g))
                torch.testing.assert_close(tokens[0, :, :8], tokens[1, :, :8], atol=0, rtol=0)
                self.assertGreater((tokens[0, :, 8:16] - tokens[1, :, 8:16]).abs().max(), 0.1)
                self.assertGreater((tokens[0, :, 16:] - tokens[1, :, 16:]).abs().max(), 0.1)

    def test_empty_wet_support_and_zero_branch(self):
        x, wet, _ = self.sample()
        eq, _ = self.geometry()
        wet[0] &= ~eq
        wet[1, 0] = False
        wet[2] = False
        g = compile_grid(wet)
        x = x.masked_fill(~wet[:, None], float("nan"))
        d, m = split(x, g)
        self.assertEqual(m[0].count_nonzero(), 0)
        self.assertEqual(m[1, :, 0].count_nonzero(), 0)
        self.assertEqual(d[2].count_nonzero(), 0)
        for name in "ABC":
            with self.subTest(name=name), torch.no_grad():
                net = self.network(name).eval()
                net.attention.attention_norm.bias.fill_(0.2)
                net.attention.feedforward_norm.bias.fill_(0.3)
                zeros = net.branches(torch.zeros_like(x), g)
                self.assertTrue(all(z.count_nonzero() == 0 for z in zeros))
                r = predict(net, x, g, True)
                self.assertTrue(r.isfinite().all())
                torch.testing.assert_close(r[0], net(x, g)[0], atol=0, rtol=0)
                torch.testing.assert_close(r[1:], net.readout.bias.expand(2), atol=0, rtol=0)

    def test_r4_state_full_forward_and_rng(self):
        x, _, g = self.sample()
        d, m = split(x, g)
        for name, budget in zip("ABC", (3121, 2929, 3105)):
            with self.subTest(name=name):
                net = self.network(name)
                again = self.network(name)
                self.assertEqual(sum(p.numel() for p in net.parameters()), budget)
                self.assertEqual(net.state_dict().keys(), again.state_dict().keys())
                for key, actual in net.state_dict().items():
                    torch.testing.assert_close(actual, again.state_dict()[key], atol=0, rtol=0)
                with torch.no_grad():
                    # Learnable norm offsets can give F(0) a nontrivial response.
                    net.attention.attention_norm.bias.copy_(torch.linspace(-0.2, 0.4, 24))
                    net.attention.feedforward_norm.bias.copy_(torch.linspace(0.4, -0.3, 24))
                    for training in (False, True):
                        net.train(training)
                        torch.manual_seed(1967)
                        rng = torch.get_rng_state()
                        plain = net(x, g)
                        after = torch.get_rng_state()
                        torch.set_rng_state(rng)
                        torch.testing.assert_close(predict(net, x, g, False), plain, atol=0, rtol=0)
                        self.assertTrue(torch.equal(torch.get_rng_state(), after))
                        expected = self.reference(net, d, m, g, rng)
                        self.assertTrue(torch.equal(torch.get_rng_state(), after))
                        torch.set_rng_state(rng)
                        with patch.object(net, "branches", wraps=net.branches) as branches:
                            result = predict(net, x, g, True)
                        torch.testing.assert_close(result, expected, atol=0, rtol=0)
                        self.assertTrue(torch.equal(torch.get_rng_state(), after))
                        self.assertEqual(branches.call_count, 2)
                        torch.testing.assert_close(branches.call_args_list[0].args[0], m, atol=0, rtol=0)
                        torch.testing.assert_close(branches.call_args_list[1].args[0], d, atol=0, rtol=0)

    def test_gradients_match_full_three_path_reference(self):
        x, wet, g = self.sample()
        for name in "ABC":
            with self.subTest(name=name):
                net = self.network(name).train()
                with torch.no_grad():
                    net.attention.attention_norm.bias.fill_(0.3)
                    net.attention.feedforward_norm.bias.fill_(0.2)
                ref = copy.deepcopy(net)
                input_a = x.clone().requires_grad_()
                input_b = x.clone().requires_grad_()
                torch.manual_seed(294)
                initial = torch.get_rng_state()
                predict(net, input_a, g, True).square().mean().backward()
                d, m = split(input_b, g)
                self.reference(ref, d, m, g, initial).square().mean().backward()
                for (key, a), (_, b) in zip(net.named_parameters(), ref.named_parameters()):
                    self.assertIsNotNone(a.grad, key)
                    self.assertTrue(a.grad.isfinite().all(), key)
                    torch.testing.assert_close(a.grad, b.grad, atol=3e-7, rtol=2e-5)
                self.assertGreater(net.readout.weight.grad.abs().max(), 0.0)
                self.assertTrue(input_a.grad.isfinite().all())
                self.assertEqual(input_a.grad.masked_select(~wet[:, None]).count_nonzero(), 0)
                self.assertGreater(input_a.grad.abs().max(), 0.0)
                torch.testing.assert_close(input_a.grad, input_b.grad, atol=3e-7, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
