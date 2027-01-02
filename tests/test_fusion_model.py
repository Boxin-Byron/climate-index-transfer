"""Synthetic tests of the fixed Phase 1 model; no archive data required."""

import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_fusion.model import build, equal_max_pool, k_reference
    from models.lead_controls import Ham30Forecaster


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestFusionModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @staticmethod
    def sample(batch=1, dtype=torch.float32 if torch is not None else None):
        gen = torch.Generator().manual_seed(87)
        x = torch.randn(batch, 3, 2, 24, 72, generator=gen, dtype=dtype)
        wet = torch.rand(batch, 2, 24, 72, generator=gen) > 0.1
        return x, wet

    @staticmethod
    def dynamic(net):
        """Open the initially neutral weights to exercise dynamic paths."""
        gen = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for p in (net.query.weight, net.key.weight, net.ff2.weight):
                p.normal_(std=0.08, generator=gen)

    def test_common_initialization_free_coordinates_and_gradients(self):
        x, wet = self.sample()
        rng = torch.random.get_rng_state()
        u = build("U", 42).eval()
        torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
        state = u.state_dict()
        expected = {"U": 171783, "T": 171783, "CNN": 117511,
                    "local": 171783, "static": 171895, "cut": 171783}
        for name, count in expected.items():
            with self.subTest(name=name):
                net = build(name, 42).eval()
                self.assertEqual(net.free_coordinates, count)
                for key, tensor in net.state_dict().items():
                    if key in state:
                        torch.testing.assert_close(tensor, state[key], rtol=0, atol=0)
                pred = net(x, wet)
                self.assertEqual(tuple(pred.shape), (1,))
                self.assertTrue(bool(torch.isfinite(pred).all()))
                pred.square().sum().backward()
                for parameter in net.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                if name != "CNN":
                    identity = torch.eye(32).expand(2, -1, -1)
                    torch.testing.assert_close(net.basis @ net.basis.transpose(-2, -1), identity)
                    a = net.attention_weights(x, wet)
                    b = torch.eye(3) / 2 + torch.ones(3, 3) / 6
                    torch.testing.assert_close(a, b.expand_as(a))
        self.assertFalse(torch.equal(build("U", 43).joint.weight, u.joint.weight))
        torch.testing.assert_close(u(x, wet), build("cut", 42).eval()(x, wet),
                                   rtol=0, atol=0)
        self.assertEqual(float(u.ff2.weight.detach().abs().max()), 0)
        self.assertTrue(bool((u.spectral_multiplier().real > 0).all()))

    def test_exact_ham_recovery_in_its_original_lon_lat_coordinates(self):
        x, wet = self.sample(2)
        ham = Ham30Forecaster().eval()
        cnn = build("CNN", 42).eval()
        u = build("U", 42).eval()
        with torch.no_grad():
            for target in (u, cnn):
                for dest, src in ((target.conv2, ham.net[3]), (target.conv3, ham.net[6])):
                    dest.weight.copy_(src.weight.transpose(-1, -2))
                    dest.bias.copy_(src.bias)
                target.position.weight.copy_(
                    ham.net[9].weight.reshape(30, 30, 18, 6).transpose(-1, -2).reshape(30, 3240)
                )
                target.position.bias.copy_(ham.net[9].bias)
                target.head.load_state_dict(ham.net[11].state_dict())
            cnn.first.weight.copy_(ham.net[0].weight.transpose(-1, -2))
            cnn.first.bias.copy_(ham.net[0].bias)
            # At constant B, R reads the separate original months; O is orthogonal.
            k = cnn.first.weight.reshape(30, 2, 3, 32).transpose(1, 2)
            k = torch.einsum("otvi,vji->otvj", k, u.basis).reshape(30, 3, 64)
            r = u.joint.weight.reshape(30, 3, 80)
            r.zero_()
            r[..., :64].copy_(k)
            u.joint.bias.copy_(cnn.first.bias)
        ref = ham(torch.where(wet[:, None], x, 0.0))
        torch.testing.assert_close(cnn(x, wet), ref, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(u(x, wet), ref, rtol=1e-5, atol=2e-6)

    def test_spectrum_real_endpoint_shift_and_diagonal(self):
        u = build("U", 42)
        k = torch.arange(37)
        with torch.no_grad():
            response = (1 + 64 * (math.pi * k[None, :] / 72).sin().square() +
                        16 * (math.pi * torch.arange(24)[:, None] / 48).sin().square()).rsqrt()
            torch.testing.assert_close(u.spectral_multiplier().real, response.expand(16, -1, -1))
            self.assertEqual(float(u.spectral_multiplier().imag.abs().max()), 0)
            phase = -2 * math.pi * k / 72
            u.spectral[..., 0] = 1
            u.spectral[..., 36] = -1
            u.spectral[..., 1:36] = math.sqrt(2) * phase[1:36].cos()
            u.spectral[..., 37:] = math.sqrt(2) * phase[1:36].sin()
        field = torch.randn(1, 3, 16, 24, 72)
        torch.testing.assert_close(u._spectrum(field), field.roll(1, dims=-1), atol=3e-6, rtol=2e-5)
        self.assertEqual(tuple(u.spectral_freq_weight().shape), (24, 72))
        torch.testing.assert_close(u.spectral_freq_weight()[:, 1:36], u.spectral_freq_weight()[:, 37:])
        u = build("U", 42)
        field.zero_()
        field[0, 0, 0, 8, 7] = 1
        actual = u._spectrum(field)
        same_site = u._spectrum(field, same_site=True)
        torch.testing.assert_close(actual[0, 0, 0, 8, 7], same_site[0, 0, 0, 8, 7])

    def test_tangent_reference_and_parameter_mixed_derivatives(self):
        x, wet = self.sample(dtype=torch.float64)
        u = build("U", 42).double().eval()
        self.dynamic(u)
        t = build("T", 42).double().eval()
        t.load_state_dict(u.state_dict())
        reference, tangent = k_reference(u._masked(x, wet))
        torch.testing.assert_close(reference + tangent, u._masked(x, wet), atol=1e-14, rtol=1e-14)
        # Reverse-over-reverse computation independent of T's forward-mode implementation.
        z = reference.detach().requires_grad_()
        base = u(z, wet)
        d_dx, = torch.autograd.grad(base.sum(), z, create_graph=True)
        expected = base + (d_dx * tangent).sum(dim=(1, 2, 3, 4))
        actual = t(x, wet)
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-8)
        expected.backward()
        actual.backward()
        for (name, first), (_, second) in zip(u.named_parameters(), t.named_parameters()):
            with self.subTest(parameter=name):
                torch.testing.assert_close(first.grad, second.grad, rtol=2e-7, atol=2e-7)
        # Vary complete K at fixed reference and verify joint affinity.
        with torch.no_grad():
            low = t(reference - 2 * tangent, wet)
            middle = t(reference, wet)
            high = t(reference + 2 * tangent, wet)
            torch.testing.assert_close((low + high) / 2, middle, rtol=1e-8, atol=1e-8)

    def test_equal_pool_linearization_and_paired_dropout(self):
        x = torch.tensor([[[[2.0, 2.0], [0.0, 2.0]]]], requires_grad=True)
        d = torch.tensor([[[[1.0, 2.0], [100.0, 6.0]]]], requires_grad=True)
        v, tangent = torch.func.jvp(equal_max_pool, (x,), (d,))
        self.assertEqual(float(v), 2.0)
        self.assertEqual(float(tangent), 3.0)
        tangent.sum().backward()
        torch.testing.assert_close(d.grad, torch.tensor([[[[1/3, 1/3], [0.0, 1/3]]]]))
        x, wet = self.sample()
        # Identical H frames have exactly zero K. Match masks between networks.
        x[:, :, 1] = x[:, :1, 1]
        u = build("U", 42).train()
        t = build("T", 42).train()
        cut = build("cut", 42).train()
        torch.manual_seed(801)
        first = u(x, wet)
        torch.manual_seed(801)
        torch.testing.assert_close(t(x, wet), first, rtol=0, atol=0)
        torch.manual_seed(801)
        torch.testing.assert_close(cut(x, wet), first, rtol=0, atol=0)
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError, "forward-mode AD"):
                t(x, wet)

    def test_masked_inputs_and_exact_frozen_west_path(self):
        x, wet = self.sample()
        u = build("U", 42).eval()
        self.dynamic(u)
        cut = build("cut", 42).eval()
        cut.load_state_dict(u.state_dict())
        with torch.no_grad():
            clean = u(x, wet)
            poison = torch.where(wet[:, None], x, torch.nan)
            torch.testing.assert_close(u(poison, wet), clean, rtol=0, atol=0)
            frozen = u(x, wet, diagnostic="cut")
            torch.testing.assert_close(cut(x, wet), frozen, rtol=0, atol=0)

            z = u._masked(x, wet)
            local, spectral = u._features(z)
            tokens = u._tokens(local, spectral)
            values = u._values(tokens)
            weights = u._attention(tokens)
            full = weights @ values
            z_perp = u._west_input(z, wet, "cut")
            perturbed_local, perturbed_spectral = u._features(z_perp)
            receive = (u.receive & wet[:, 0])
            torch.testing.assert_close(local.permute(0, 3, 4, 1, 2)[receive],
                                       perturbed_local.permute(0, 3, 4, 1, 2)[receive],
                                       rtol=0, atol=0)
            alt = u._attention(u._tokens(perturbed_local, perturbed_spectral))
            self.assertGreater(float((weights - alt).abs().max()), 0.0)
            expected = alt @ values[..., :4]
            mixed = u._path_mixing(z, wet, values, weights, "cut", None, None)
            torch.testing.assert_close(mixed[~receive], full[~receive], rtol=0, atol=0)
            torch.testing.assert_close(mixed[..., 4:], full[..., 4:], rtol=0, atol=0)
            torch.testing.assert_close(mixed[..., :4][receive], expected[receive])
            slope, curve = u.pathway_terms(x, wet)
            torch.testing.assert_close(mixed[..., :4], full[..., :4] + slope + curve,
                                       rtol=0, atol=0)
            torch.testing.assert_close(u(x, wet, diagnostic="mean_attention",
                                          static_attention=weights[0]), clean, rtol=0, atol=0)
            torch.testing.assert_close(u(x, wet, diagnostic="west_swap", west_x=x),
                                       clean, rtol=0, atol=0)
            torch.testing.assert_close(u(x, wet, diagnostic="surface_swap", surface_x=x),
                                       clean, rtol=0, atol=0)
            for diagnostic in ("same_site", "same_site_scores", "west_mean", "west_shape", "west_edge"):
                self.assertTrue(bool(torch.isfinite(u(x, wet, diagnostic=diagnostic)).all()))
            x[:, :, 0] = x[:, :1, 0]
            torch.testing.assert_close(u(x, wet, diagnostic="cut"), u(x, wet), rtol=0, atol=0)

    def test_calibration_and_static_geographical_scores(self):
        x, wet = self.sample()
        u = build("U", 42)
        self.assertEqual(tuple(u.calibration_features(x, wet, "lift").shape), (1, 3, 14, 24, 72))
        l, g = u.calibration_features(x, wet, "spectrum")
        self.assertEqual(tuple(l.shape), (1, 3, 64, 24, 72))
        self.assertEqual(tuple(g.shape), (1, 3, 16, 24, 72))
        self.assertEqual(tuple(u.calibration_features(x, wet, "joint").shape), (1, 30, 24, 72))
        static = build("static", 42)
        torch.testing.assert_close(static.static_basis.square().mean(dim=(0, 1)), torch.ones(221))
        with torch.no_grad():
            static.geo_scores[0, 0, 0, 0] = 0.5
            a = static.attention_weights(x, wet)
            b = static.attention_weights(x * 2, wet)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertTrue(bool((a[..., 0, 0, 0] > 2 / 3).all()))


if __name__ == "__main__":
    unittest.main()
