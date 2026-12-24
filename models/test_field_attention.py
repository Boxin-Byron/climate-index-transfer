"""Synthetic tests only. Run with unittest discovery under models/."""
import unittest

import torch

if __package__:
    from .field_attention import FieldAttention
else:
    from field_attention import FieldAttention


class FieldAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, state)
        torch.manual_seed(27)

    def paired_models(self, months):
        full = FieldAttention(months)
        control = FieldAttention(months, interaction=False)
        control.load_state_dict(full.state_dict(), strict=True)
        return full, control

    def test_shapes_gradients_and_matched_active_parameters(self):
        for months in (3, 6, 12):
            for model in self.paired_models(months):
                with self.subTest(months=months, interaction=model.interaction):
                    self.assertEqual(sum(p.numel() for p in model.parameters()), 56946 + 16 * months)
                    x = torch.randn(4, months, 2, 24, 72, requires_grad=True)
                    pred = model(x, torch.tensor([0, 3, 6, 11]))
                    self.assertEqual(pred.shape, (4,))
                    self.assertTrue(torch.isfinite(pred).all())
                    (pred - torch.randn_like(pred)).square().mean().backward()
                    for name, param in model.named_parameters():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                        self.assertGreater(param.grad.abs().sum().item(), 0, name)
                    self.assertTrue(torch.isfinite(x.grad).all())
                    self.assertTrue((x.grad.abs().sum((0, 3, 4)) > 0).all())

    @torch.no_grad()
    def test_zero_marginal_change_is_visible_only_to_full_model(self):
        # Opposite pulses in two regions, offset in time. Every monthly global
        # mean and every grid point's time mean remain *exactly* the same.
        for months in (3, 6, 12):
            full, control = self.paired_models(months)
            x = torch.zeros(2, months, 2, 24, 72)
            x[:, 0, 0, 8:12, 18:24] = 2
            x[:, 0, 0, 8:12, 48:54] = -2
            x[:, -1] = -x[:, 0]
            x[1] = x[1].flip(0)
            self.assertEqual(x.mean(dim=1).abs().sum().item(), 0)
            self.assertEqual(x.mean(dim=(3, 4)).abs().sum().item(), 0)
            month = torch.tensor([4, 4])
            a, b = control(x, month)
            torch.testing.assert_close(a, b, rtol=0, atol=1e-7)
            a, b = full(x, month)
            self.assertGreater(abs(float(a - b)), 1e-6)

    @torch.no_grad()
    def test_temporal_and_spatial_order_and_calendar(self):
        x = torch.randn(3, 3, 2, 24, 72)
        # Give the global temporal branch a distinct history in the control.
        x[:, 0, 1] += 1
        month = torch.tensor([0, 6, 11])
        for model in self.paired_models(3):
            base = model(x, month)
            for altered in (model(x.flip(1), month), model(x.roll(12, dims=-1), month),
                            model(x, (month + 6) % 12)):
                self.assertGreater((base - altered).abs().max().item(), 1e-5)
            torch.testing.assert_close(model(x[:1], month[:1]), base[:1], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(model(x.flip(0), month.flip(0)), base.flip(0))

    @torch.no_grad()
    def test_control_has_no_cross_term_between_marginals(self):
        # Stronger than invariance to local swaps: the control must also have
        # no nonlinear coupling between the two retained marginal fields.
        model = FieldAttention(3, interaction=False).double()
        spatial = torch.randn(3, 1, 2, 24, 72, dtype=torch.float64)
        spatial -= spatial.mean(dim=(-2, -1), keepdim=True)
        trajectory = torch.randn(3, 3, 2, 1, 1, dtype=torch.float64)
        trajectory -= trajectory.mean(dim=1, keepdim=True)
        month = torch.tensor([3, 5, 10])
        both = spatial + trajectory
        total = model(both, month) + model(torch.zeros_like(both), month)
        separate = model(spatial.expand_as(both), month) + model(trajectory.expand_as(both), month)
        torch.testing.assert_close(total, separate, rtol=0, atol=1e-12)

    def test_invalid_month_or_input_shape(self):
        with self.assertRaises(ValueError):
            FieldAttention(5)
        model = FieldAttention()
        x = torch.zeros(1, 3, 2, 24, 72)
        for bad in (torch.tensor([12]), torch.tensor([-1]), torch.tensor([1.0]), torch.tensor([1, 2])):
            with self.assertRaises((IndexError, RuntimeError, ValueError)):
                model(x, bad)
        with self.assertRaises(ValueError):
            model(x.transpose(-1, -2), torch.tensor([1]))


if __name__ == "__main__":
    unittest.main()
