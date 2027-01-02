"""Synthetic tests of source initialization and the two optimization paths."""

import copy
import json
import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_fusion import optimization as opt
    from ocean_fusion.model import build

    class CalibrationNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = 'U'
            self.lift = torch.nn.Linear(64, 14, bias=False)
            self.spectral = torch.nn.Parameter(torch.full((16, 24, 72), 2.0))
            self.joint = torch.nn.Linear(240, 30)
            self.calls = {stage: [] for stage in ('lift', 'spectrum', 'joint')}
            with torch.no_grad():
                self.lift.weight.fill_(1)
                self.spectral[1].zero_()
                self.joint.weight.fill_(1)

        def calibration_features(self, x, wet, stage):
            self.calls[stage].append(len(x))
            base = x[:, :, :1, :1, :1]
            if stage == 'lift':
                return base.expand(-1, -1, 14, -1, -1) * self.lift.weight[0, 0]
            if stage == 'spectrum':
                local = base.expand(-1, -1, 64, -1, -1)
                mixed = base * self.spectral[:, 0, 0][None, None, :, None, None]
                # Later passes must see already calibrated earlier weights.
                return local, mixed * self.lift.weight[0, 0]
            joint = base[:, 0] * self.spectral[0, 0, 0] * self.joint.weight[0, 0]
            return joint.expand(-1, 30, -1, -1)

    class ToyEpochNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = 'CNN'
            self.first = torch.nn.Linear(2, 30)
            self.position = torch.nn.Linear(3240, 30)
            self.head = torch.nn.Linear(30, 1)

        def forward(self, x, wet):
            hidden = torch.tanh(self.first(x[:, 0, :, 0, 0]))
            hidden = torch.nn.functional.dropout(hidden, 0.2, self.training)
            return self.head(hidden).squeeze(-1)


@unittest.skipIf(torch is None, 'PyTorch is unavailable')
class FusionOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_source_member_batches(self):
        for count, per_member, low, high in ((18, 109, 21, 22), (21, 139, 31, 32)):
            members = torch.arange(count).repeat(per_member)
            epoch = opt.batches(members, True, 42)
            same = opt.batches(members, True, 42)
            other = opt.batches(members, True, 43)
            self.assertEqual(len(epoch), 92)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(epoch, same)))
            self.assertFalse(torch.equal(epoch[0], other[0]))
            self.assertTrue(torch.equal(torch.cat(epoch).sort().values, torch.arange(len(members))))
            self.assertEqual(min(map(len, epoch)), low)
            self.assertEqual(max(map(len, epoch)), high)
            for index in epoch:
                self.assertEqual(len(members[index].unique()), count)
                self.assertTrue((members[index].bincount() <= 2).all())
        with self.assertRaises(ValueError):
            opt.batches(torch.arange(1962), True, 42)

    def test_transfer_batches_and_member_loss(self):
        for n in (50, 70, 98):
            epoch = opt.batches(torch.zeros(n, dtype=torch.long), False, 42)
            self.assertEqual(len(epoch), 3)
            self.assertLessEqual(max(map(len, epoch)) - min(map(len, epoch)), 1)
            self.assertTrue(torch.equal(torch.cat(epoch).sort().values, torch.arange(n)))
        prediction = torch.tensor([0.0, 2.0, 3.0], requires_grad=True)
        loss = opt.member_mse(prediction, torch.zeros(3), torch.tensor([1, 1, 2]))
        self.assertAlmostEqual(loss.item(), 5.5)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([0.0, 1.0, 3.0]))

    def test_calibration_streams_all_windows_in_stage_order(self):
        n = 18 * 109
        samples = torch.full((n,), 0.25)
        samples[-1] = 8.0
        x = samples.reshape(-1, 1, 1, 1, 1).expand(n, 3, 2, 24, 72)
        wet = torch.ones(1, 2, 24, 72, dtype=torch.bool).expand(n, -1, -1, -1)
        net = CalibrationNet()
        reference = (samples.double().square().mean().sqrt()).item()
        receipt = opt.calibrate(net, x, wet, batch_size=31)
        json.dumps(receipt, allow_nan=False)
        self.assertTrue(net.training)
        self.assertEqual(receipt['n_samples'], n)
        self.assertAlmostEqual(receipt['lift']['rms'], reference, places=7)
        lift = min(2., 0.5 / reference)
        self.assertAlmostEqual(receipt['lift']['factor'], lift, places=7)
        self.assertAlmostEqual(receipt['spectrum']['rms'][0], reference * 2 * lift, places=6)
        self.assertAlmostEqual(receipt['spectrum']['factors'][0], 0.5)
        self.assertEqual(receipt['spectrum']['zero_channels'], [1])
        self.assertEqual(receipt['spectrum']['factors'][1], 1.0)
        self.assertAlmostEqual(receipt['joint']['rms'], reference, places=7)
        for sizes in net.calls.values():
            self.assertEqual(sum(sizes), n)
            self.assertLessEqual(max(sizes), 31)
        with self.assertRaises(ValueError):
            opt.calibrate(net, x[:-1], wet[:-1])

    def test_real_model_paired_calibration(self):
        generator = torch.Generator().manual_seed(19)
        x = torch.randn(2, 3, 2, 24, 72, generator=generator)
        wet = torch.ones(2, 2, 24, 72, dtype=torch.bool)
        u, t = build('U', 42), build('T', 42)
        first = opt._calibrate(u, x, wet, 1)
        second = opt._calibrate(t, x, wet, 1)
        self.assertEqual(first, second)
        for name, parameter in u.named_parameters():
            torch.testing.assert_close(parameter, dict(t.named_parameters())[name], rtol=0, atol=0)

    def test_tangent_update_and_head_learning_rates(self):
        net = build('U', 42)
        with torch.no_grad():
            net.basis.copy_(torch.eye(32).expand(2, -1, -1))
        optimizer = opt.make_optimizer(net, source=False)
        start = net.basis.detach().clone()
        ambient = torch.eye(32).repeat(2, 1, 1) * 10
        ambient[:, 0, 1] = 0.7
        net.basis.grad = ambient @ start
        head_start = net.head.bias.detach().clone()
        net.head.bias.grad = torch.full_like(net.head.bias, 0.2)
        info = optimizer.step(diagnostics=True)
        expected_norm = math.sqrt(2 * (0.7 / math.sqrt(2)) ** 2 + 0.2 ** 2)
        self.assertAlmostEqual(info['gradient_norm'], expected_norm, places=5)
        # One orthonormal antisymmetric coordinate in each of two bases.
        self.assertAlmostEqual(info['basis_rotation_norm'], math.sqrt(2) * 7.5e-5, places=6)
        omega = torch.zeros(2, 32, 32, dtype=torch.float64)
        omega[:, 0, 1] = -7.5e-5 / math.sqrt(2)
        omega[:, 1, 0] = -omega[:, 0, 1]
        torch.testing.assert_close(net.basis, (torch.linalg.matrix_exp(omega) @ start.double()).float(),
                                   rtol=0, atol=2e-6)
        torch.testing.assert_close(net.basis @ net.basis.transpose(-2, -1),
                                   torch.eye(32).expand(2, -1, -1), rtol=0, atol=2e-6)
        torch.testing.assert_close(net.head.bias, head_start - 3e-4, rtol=0, atol=1e-7)

    def test_source_decay_respects_graph_spectrum_and_bias(self):
        net = build('U', 42)
        with torch.no_grad():
            net.position.weight.fill_(1)
            net.position.weight[0, :108].copy_(torch.tensor([1.0, -1.0]).repeat(54))
            net.spectral.fill_(1)
            net.head.bias.fill_(2)
            net.head.weight.fill_(1)
        optimizer = opt.make_optimizer(net, source=True)
        optimizer.step()
        base = 2 ** (-1 / (16 * 92))
        factor = 2 ** (-0.5 / (4 * 92))
        self.assertAlmostEqual(net.head.bias.item(), 2.0)
        self.assertAlmostEqual(net.head.weight[0, 0].item(), base, places=6)
        self.assertAlmostEqual(net.spectral[0, 0, 0].item(), base, places=6)
        self.assertAlmostEqual(net.spectral[0, 0, 36].item(), base * factor, places=6)
        self.assertAlmostEqual(net.spectral[0, 0, 1].item(), net.spectral[0, 0, 37].item())
        torch.testing.assert_close(net.position.weight[1], torch.full((3240,), base),
                                   rtol=0, atol=3e-7)
        torch.testing.assert_close(net.position.weight[0, :108],
                                   torch.tensor([1.0, -1.0]).repeat(54) * base * factor,
                                   rtol=0, atol=3e-7)

    def test_epoch_pairing_callbacks_and_transfer_mode(self):
        n = 18 * 109
        samples = torch.randn(n, 1, 2, 1, 1, generator=torch.Generator().manual_seed(12))
        x = samples.expand(n, 3, 2, 24, 72)
        wet = torch.ones(1, 2, 24, 72, dtype=torch.bool).expand(n, -1, -1, -1)
        y = samples[:, 0, 0, 0, 0]
        members = torch.arange(18).repeat_interleave(109)
        first = ToyEpochNet()
        second = copy.deepcopy(first)
        steps = []
        a = opt.train_epoch(first, opt.make_optimizer(first, True), x, wet, y, members,
                            True, 17, max_batches=46, diagnostics=True,
                            callback=lambda step, net: steps.append(step))
        b = opt.train_epoch(second, opt.make_optimizer(second, True), x, wet, y, members,
                            True, 17, max_batches=46, diagnostics=True)
        self.assertEqual(steps, [23, 46])
        self.assertEqual(a['steps'], 46)
        self.assertEqual(a, b)
        self.assertLessEqual(max(row['clipped_gradient_norm'] for row in a['diagnostics']), 1.000001)
        self.assertTrue(first.training)
        result = opt.train_epoch(first, opt.make_optimizer(first, False), x[:50], wet[:50],
                                 y[:50], members[:50], False, 17)
        self.assertEqual(result['steps'], 3)
        self.assertFalse(first.training)


if __name__ == '__main__':
    unittest.main()
