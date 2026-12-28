"""Synthetic geometry, wet-mask and area-weighted aggregation checks."""

from __future__ import annotations

import math
import unittest

try:
    import torch
    from ocean_geo.grid import N_BLOCKS, N_REGIONS, compile_grid
except ImportError:  # pragma: no cover - CI without PyTorch
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class TestGeoGrid(unittest.TestCase):
    def setUp(self) -> None:
        self.wet = torch.ones(1, 2, 24, 72, dtype=torch.bool)

    def test_native_layout_area_and_region_boundaries(self) -> None:
        grid = compile_grid(self.wet)
        ids = grid.block_index.view(24, 72)
        self.assertEqual(int(ids.unique().numel()), N_BLOCKS)
        self.assertEqual(
            [int(ids[row].unique().numel()) for row in range(24)], [18] * 9 + [46] * 5 + [18] * 10
        )
        for row in range(9, 14):
            self.assertEqual(int(ids[row, 24:57].unique().numel()), 33)
            self.assertEqual(int(ids[row, :24].unique().numel()), 8)
            self.assertEqual(int(ids[row, 57:].unique().numel()), 5)
        self.assertAlmostEqual(
            float(grid.block_area.sum()),
            72 * sum(math.cos(math.radians(lat)) for lat in range(-55, 65, 5)),
            places=3,
        )
        self.assertAlmostEqual(
            float(grid.block_area[0, ids[0, 0]]),
            4 * sum(math.cos(math.radians(lat)) for lat in range(-55, -25, 5)),
            places=5,
        )
        self.assertEqual(grid.position.shape, (302, 24))
        center = torch.tensor([-42.5, 7.5]).deg2rad()
        torch.testing.assert_close(
            grid.position[0, :4], torch.stack((center.sin(), center.cos()), -1).flatten()
        )

        regions = grid.region_membership
        self.assertEqual(regions.shape, (N_REGIONS, 24, 72))
        overlap = regions.sum(dim=0)
        self.assertTrue(torch.equal(overlap, 1 + regions[2].long()))
        self.assertTrue(regions[0, 11, 38] and regions[2, 11, 38])  # 190E
        self.assertTrue(regions[1, 11, 40] and regions[2, 11, 40])  # 200E
        self.assertTrue(regions[2, 11, 48] and not regions[2, 11, 49])  # 240E
        self.assertTrue(regions[3, 7, 24] and regions[4, 15, 56])  # +/-20
        self.assertTrue(regions[5, 7, 8] and regions[6, 15, 69])  # Indian and Atlantic bounds
        self.assertTrue(regions[7, 11, 0] and regions[7, 0, 40])
        torch.testing.assert_close(
            grid.region_block_area.sum(dim=1), grid.block_area + grid.region_block_area[:, 2]
        )
        self.assertTrue(grid.block_valid.all())

    def test_neighbor_edges_require_joint_wet_cells(self) -> None:
        wet = torch.zeros(4, 2, 24, 72, dtype=torch.bool)
        # Member 0 has two blocks wet, but the native boundary is dry or
        # variable-specific. Member 1 adds the missing common wet cells.
        wet[:2, :, 0, [2, 5]] = True
        wet[:2, 0, 0, 3] = True
        wet[:2, 1, 0, 4] = True
        wet[1, :, 0, [3, 4]] = True
        # Periodic longitude, no wrap in latitude, and no diagonal-only edge.
        wet[2, :, 11, [0, 71]] = True
        wet[3, :, 0, 0] = True
        wet[3, :, 23, 0] = True
        wet[3, :, 11, 24] = True
        wet[3, :, 12, 25] = True
        grid = compile_grid(wet)
        ids = grid.block_index.view(24, 72)

        def connected(member: int, a: torch.Tensor, b: torch.Tensor) -> bool:
            return bool(((grid.neighbor_index[a] == b) & grid.neighbor_active[member, a]).any())

        a, b = ids[0, 2], ids[0, 5]
        self.assertTrue(grid.block_valid[0, a] and grid.block_valid[0, b])
        self.assertFalse(connected(0, a, b))
        self.assertTrue(connected(1, a, b) and connected(1, b, a))
        self.assertTrue(connected(2, ids[11, 0], ids[11, 71]))
        self.assertFalse(connected(3, ids[0, 0], ids[23, 0]))
        self.assertFalse(connected(3, ids[11, 24], ids[12, 25]))
        self.assertTrue(torch.equal(grid.neighbor_active[..., 0], grid.block_valid))
        self.assertFalse(grid.neighbor_active[~grid.block_valid].any())
        self.assertTrue(
            torch.equal(grid.take(torch.tensor([2, 0, 2])).neighbor_active, grid.neighbor_active[[2, 0, 2]])
        )
        self.assertIs(grid.take(torch.tensor([0])).neighbor_index, grid.neighbor_index)

    def test_fixed_means_ignore_dry_fill_and_keep_sign(self) -> None:
        wet = self.wet.repeat(4, 1, 1, 1)
        wet[1, 0, 0:3, :9] = False
        wet[1, 1, 15:, :45] = False
        wet[2, 1] = False
        wet[3] = False
        grid = compile_grid(wet)
        x = torch.tensor([2.0, -3.0]).view(1, 1, 2, 1, 1).expand(4, 3, 2, 24, 72).clone()
        x.masked_fill_(~wet[:, None], float("nan"))
        expected = x.masked_fill(~wet[:, None], 0.0)
        torch.testing.assert_close(grid.zonal_mean(x, 3), expected)
        torch.testing.assert_close(grid.zonal_mean(x, 5), expected)
        torch.testing.assert_close(grid.region_broadcast(grid.region_mean(x)), expected)
        mean_expected = torch.tensor([2.0, -3.0]).view(1, 1, 2, 1, 1).expand(4, 3, 2, 1, 1).clone()
        mean_expected[2, :, 1] = 0.0
        mean_expected[3] = 0.0
        torch.testing.assert_close(grid.wet_mean(x), mean_expected)
        self.assertFalse(grid.block_valid[2:].any())
        self.assertFalse(grid.region_valid[2:].any())
        self.assertFalse(grid.neighbor_active[2:].any())
        learn = grid.region_broadcast(grid.region_mean(x), mixed=True)
        self.assertTrue(torch.equal(learn[2:], torch.zeros_like(learn[2:])))

        pulse = torch.zeros(1, 1, 2, 24, 72)
        pulse[0, 0, 0, 11, 71] = 3.0
        smooth = compile_grid(self.wet).zonal_mean(pulse, 3)
        self.assertEqual(float(smooth[0, 0, 0, 11, 0]), 1.0)
        self.assertEqual(float(smooth[0, 0, 0, 12, 71]), 0.0)
        self.assertEqual(float(smooth[0, 0, 1].sum()), 0.0)

    def test_region_overlap_and_common_coordinate_support(self) -> None:
        grid = compile_grid(self.wet)
        values = torch.arange(1.0, 9.0).view(1, 1, 8, 1).expand(1, 1, 8, 2)
        output = grid.region_broadcast(values)
        self.assertEqual(float(output[0, 0, 0, 11, 38]), 2.0)  # western + Niño3.4
        self.assertEqual(float(output[0, 0, 0, 11, 40]), 2.5)  # eastern + Niño3.4
        self.assertEqual(float(output[0, 0, 0, 11, 0]), 8.0)

        wet = torch.zeros_like(self.wet)
        wet[0, 0, 10, 38] = True  # west + Niño3.4, but only variable 0
        wet[0, :, 12, 40] = True  # east + Niño3.4, both variables
        grid = compile_grid(wet)
        self.assertFalse(grid.region_valid[0, 0])
        self.assertTrue(grid.region_valid[0, 1] and grid.region_valid[0, 2])
        angle = math.radians(200.0)
        expected = torch.tensor([5.0 / 60.0, math.sin(angle), math.cos(angle)])
        torch.testing.assert_close(grid.region_position[0, 2], expected)
        self.assertEqual(float(grid.region_broadcast(values)[0, 0, 0, 10, 38]), 2.0)
        mixed = grid.region_broadcast(values, mixed=True)
        self.assertEqual(float(mixed[0, 0, 0, 10, 38]), 0.0)
        self.assertEqual(float(mixed[0, 0, 0, 12, 40]), 2.5)

    def test_sparse_pool_weights_gradient_and_readout(self) -> None:
        wet = torch.zeros_like(self.wet)
        wet[0, :, 0, 0] = True
        wet[0, 0, 5, 0] = True
        wet[0, 1, 3, 0] = True
        grid = compile_grid(wet)
        x = torch.zeros(1, 3, 4, 24, 72, requires_grad=True)
        with torch.no_grad():
            x[0, :, :, 0, 0] = 1.0
            x[0, :, :, 5, 0] = 2.0
            x[0, :, :, 3, 0] = 3.0
        indices = grid.block_index.view(24, 72)
        block = indices[0, 0]
        areas = [math.cos(math.radians(lat)) for lat in (-55, -30, -40)]
        a, b, c = areas
        result = grid.pool(x)
        target = torch.tensor([(a + 2 * b) / (a + b), (a + 3 * c) / (a + c), 1.0, 1.0])
        torch.testing.assert_close(result[0, :, block], target.expand(3, 4))
        self.assertEqual(int(grid.block_valid.sum()), 1)
        self.assertEqual(float(result.detach()[0, :, ~grid.block_valid[0]].abs().sum()), 0.0)
        torch.testing.assert_close(grid.pool(torch.cat((x, x), dim=2)), torch.cat((result, result), dim=-1))
        result.sum().backward()
        self.assertAlmostEqual(float(x.grad[0, 0, 0, 0, 0]), a / (a + b), places=5)
        self.assertAlmostEqual(float(x.grad[0, 0, 0, 5, 0]), b / (a + b), places=5)
        self.assertEqual(float(x.grad[0, :, 0, 3, 0].abs().sum()), 0.0)
        self.assertEqual(float(x.grad[0, :, 2, 5, 0].abs().sum()), 0.0)
        self.assertEqual(float(x.grad[0, 0, 2, 0, 0]), 1.0)
        torch.testing.assert_close(grid.readout(result[:, 0])[0, 7], target)
        self.assertEqual(float(grid.readout(result.detach()[:, 0])[0, :7].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
