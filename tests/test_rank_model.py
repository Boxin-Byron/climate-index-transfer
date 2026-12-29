"""Synthetic tests of matched initialization and the geographic readout bottleneck."""

import math
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_cell.training import CellKey
    from ocean_geo.grid import compile_grid
    from ocean_geo.train import fresh
    from ocean_rank.model import expanded, matrix, pooled, truncate


@unittest.skipIf(torch is None, "NumPy or PyTorch not installed")
class TestRankModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        generator = torch.Generator().manual_seed(3214)
        self.x = torch.randn(3, 3, 2, 24, 72, generator=generator)
        wet = torch.rand(3, 2, 24, 72, generator=generator) > 0.1
        self.grid = compile_grid(wet)

    def test_nested_matched_initialization_capacity_and_prediction(self):
        for name, budget in zip("ABC", (3057, 2865, 3041)):
            with self.subTest(name=name), torch.no_grad():
                key = CellKey(name, 13, 3, 42)
                base = fresh(key).eval()
                base_rng = torch.get_rng_state()
                base_result = base(self.x, self.grid)
                states = base.state_dict()
                generator = torch.Generator().manual_seed(key.random_seed("rank", "extend"))
                bound = 1 / math.sqrt(24)
                extra = torch.empty(6, 24).uniform_(-bound, bound, generator=generator)
                for rank in (2, 4, 8):
                    net = expanded(key, rank).eval()
                    self.assertTrue(torch.equal(torch.get_rng_state(), base_rng))
                    self.assertEqual(sum(p.numel() for p in net.parameters()), budget + 32 * (rank - 2))
                    new = net.state_dict()
                    self.assertEqual(states.keys(), new.keys())
                    for name_, value in states.items():
                        if name_ not in ("location_projection.weight", "readout.weight"):
                            self.assertTrue(torch.equal(new[name_], value), name_)
                    self.assertTrue(
                        torch.equal(
                            net.location_projection.weight[:2], states["location_projection.weight"]
                        )
                    )
                    self.assertTrue(torch.equal(net.location_projection.weight[2:], extra[: rank - 2]))
                    actual = net.readout.weight.reshape(8, rank)
                    self.assertTrue(torch.equal(actual[:, :2], states["readout.weight"].reshape(8, 2)))
                    self.assertEqual(actual[:, 2:].count_nonzero().item(), 0)
                    torch.testing.assert_close(net(self.x, self.grid), base_result, rtol=1e-6, atol=1e-6)
                    np.testing.assert_allclose(matrix(net), matrix(base), atol=1e-15, rtol=1e-14)

    def test_extra_directions_receive_gradients(self):
        for name in "ABC":
            for rank in (4, 8):
                with self.subTest(name=name, rank=rank):
                    net = expanded(CellKey(name, 13, 3, 42), rank)
                    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0)
                    target = torch.tensor([-1.0, 0.0, 1.0])
                    extra = net.location_projection.weight[2:].detach().clone()
                    for step in range(2):
                        opt.zero_grad(set_to_none=True)
                        loss = (net(self.x, self.grid) - target).square().mean()
                        loss.backward()
                        for parameter in net.parameters():
                            self.assertIsNotNone(parameter.grad)
                            self.assertTrue(parameter.grad.isfinite().all().item())
                        gradient = net.location_projection.weight.grad[2:]
                        if step == 0:
                            head_gradient = net.readout.weight.grad.reshape(8, rank)[:, 2:]
                            self.assertTrue((head_gradient.abs().sum(0) > 0).all().item())
                            self.assertEqual(gradient.count_nonzero().item(), 0)
                        else:
                            self.assertTrue((gradient.abs().sum(1) > 0).all().item())
                        opt.step()
                    self.assertTrue(
                        ((net.location_projection.weight[2:] - extra).abs().sum(1) > 0).all().item()
                    )

    def test_effective_matrix_pooling_and_exact_truncation(self):
        for rank in (2, 4, 8):
            with self.subTest(rank=rank), torch.no_grad():
                net = expanded(CellKey("A", 13, 3, 42), rank).eval()
                net.location_projection.weight.zero_()
                net.location_projection.weight[:, :rank].copy_(torch.eye(rank))
                coefficients = net.readout.weight.reshape(8, rank)
                coefficients.zero_()
                for i in range(rank):
                    coefficients[i, i] = i + 1

                w = matrix(net)
                expected = np.zeros((8, 24))
                expected[:rank, :rank] = np.diag(np.arange(1, rank + 1))
                np.testing.assert_array_equal(w, expected)
                w2, singular = truncate(net)
                self.assertEqual(w2.dtype, np.float64)
                self.assertEqual(singular.dtype, np.float64)
                np.testing.assert_array_equal(singular, np.r_[np.arange(rank, 0, -1), np.zeros(8 - rank)])
                expected[: rank - 2] = 0
                np.testing.assert_allclose(w2, expected, atol=1e-14, rtol=1e-14)
                self.assertAlmostEqual(np.linalg.norm(w - w2), np.linalg.norm(singular[2:]), places=12)

                pair = net.branches(self.x, self.grid)
                region = pooled(net, pair, self.grid)
                self.assertEqual(region.shape, (3, 8, 24))
                actual = net(self.x, self.grid).numpy()
                effective = np.einsum("brc,rc->b", region.double().numpy(), w) + net.readout.bias.item()
                np.testing.assert_allclose(actual, effective, atol=3e-6, rtol=2e-6)

    def test_region_balanced_post_attention_perturbation_is_invisible_at_any_rank(self):
        g = compile_grid(torch.ones(1, 2, 24, 72, dtype=torch.bool))
        ids = g.block_index.reshape(24, 72)
        west, east = ids[11, 26], ids[11, 27]  # 130E/135E equator, both in the first region only
        self.assertNotEqual(west.item(), east.item())
        area_w = g.region_block_area[0, :, west]
        area_e = g.region_block_area[0, :, east]
        self.assertEqual(area_w.count_nonzero().item(), 1)
        self.assertGreater(area_w[0].item(), 0.0)
        torch.testing.assert_close(area_w, area_e, atol=0, rtol=0)

        for rank in (2, 4, 8):
            with self.subTest(rank=rank), torch.no_grad():
                net = expanded(CellKey("A", 13, 3, 42), rank).eval()
                net.readout.weight.reshape(8, rank)[0].fill_(1.0)
                pair = net.branches(self.x[:1], g)
                tokens = net.attention(net.temporal(*pair) * g.block_valid.unsqueeze(-1), g)
                direction = torch.from_numpy(matrix(net)[0]).float()
                balanced = torch.zeros_like(tokens)
                balanced[:, west] = direction
                balanced[:, east] = -direction
                unbalanced = balanced.clone()
                unbalanced[:, east] = 0
                self.assertGreater(balanced.abs().max().item(), 0.01)
                torch.testing.assert_close(g.readout(balanced), torch.zeros(1, 8, 24), atol=1e-8, rtol=0)

                def readout(states):
                    return net.readout(g.readout(net.location_projection(states)).flatten(1))

                normal = readout(tokens)
                torch.testing.assert_close(readout(tokens + balanced), normal, atol=1e-6, rtol=0)
                self.assertGreater((readout(tokens + unbalanced) - normal).abs().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
