import unittest

try:
    import numpy as np
    import torch
    from ocean_cell.training import CellKey
    from ocean_shift import perturb
except ImportError:
    np = torch = CellKey = perturb = None


@unittest.skipIf(perturb is None, "NumPy or PyTorch unavailable")
class PerturbTest(unittest.TestCase):
    def setUp(self):
        self.member = np.repeat(np.array([2, 8], dtype=np.int64), 139)
        values = torch.arange(278, dtype=torch.float32)[:, None, None, None, None]
        channels = torch.tensor([1.0, 2.0])[None, None, :, None, None]
        months = torch.arange(3, dtype=torch.float32)[None, :, None, None, None]
        self.x = (values * channels + months).expand(-1, -1, -1, 24, 72).clone()
        self.wet = torch.ones((278, 2, 24, 72), dtype=torch.bool)
        self.wet[:, :, 0, 0] = False
        self.x[:, :, :, 0, 0] = 0
        self.key = CellKey("A", 13, 1, 42)

    def test_templates_and_taper(self):
        bank = perturb.templates(self.x, self.member, self.wet)
        self.assertEqual(tuple(bank.shape), (2, 9, 2, 24, 72))
        self.assertEqual(bank.dtype, torch.float32)
        self.assertAlmostEqual(bank[0, 0, 0, 11, 20].item(), 8.5)
        self.assertEqual(bank[0, 0, 0, 11, 24].item(), 0)
        self.assertAlmostEqual(bank[0, 0, 0, 11, 23].item(), 4.25)
        self.assertEqual(bank[0, 0, 0, 0, 0].item(), 0)
        self.assertAlmostEqual(bank[1, 0, 0, 11, 20].item(), 147.5)

    def test_regions_and_taper_geometry(self):
        t = perturb.taper()
        g = perturb.groups()
        self.assertEqual((t.shape, t.dtype), ((24, 72), np.dtype("float64")))
        self.assertEqual((g.shape, g.dtype), ((3, 24, 72), np.dtype("bool")))
        self.assertTrue(np.all(g.sum(axis=0) == 1))
        self.assertTrue(np.all(t[g[0]] == 0))
        at = lambda lat, lon: t[(lat + 55) // 5, lon // 5]
        for lat in (-10, 10):
            self.assertEqual(at(lat, 180), 0.5)
        for lat in (-20, -15, 15, 20):
            self.assertEqual(at(lat, 180), 1)
        for lat, lon in ((10, 115), (-10, 285)):
            self.assertEqual(at(lat, lon), 0.5)
        self.assertEqual(at(0, 110), 1)
        self.assertEqual(at(0, 290), 1)
        self.assertTrue(g[1, (10 + 55) // 5, 180 // 5])
        self.assertTrue(g[2, 55 // 5, 115 // 5])

    def test_plan_pairing_support_and_calendar(self):
        p = perturb.plan(self.key, 1, self.member)
        np.testing.assert_array_equal(p, perturb.plan(CellKey("C", 13, 1, 42), 1, self.member))
        self.assertTrue(np.any(p[:, 0] == -1) and np.any(p[:, 0] >= 0))
        self.assertFalse(np.array_equal(p, perturb.plan(self.key, 2, self.member)))
        for sample, (a, b) in enumerate(p):
            if a < 0:
                self.assertEqual(b, -1)
                continue
            year = sample % 139
            block = perturb.BLOCK_OF[year]
            self.assertNotEqual(a, b)
            self.assertGreater(abs(int(a) - int(block)), 1)
            self.assertGreater(abs(int(b) - int(block)), 1)
            for donor in np.concatenate((perturb.BLOCKS[a], perturb.BLOCKS[b])):
                for lead in range(2, 24):
                    receiving_input = set(range(12 * year - lead - 1, 12 * year - lead + 2))
                    target = set(range(12 * year, 12 * year + 3))
                    donor_input = set(range(12 * donor - lead - 1, 12 * donor - lead + 2))
                    self.assertTrue(donor_input.isdisjoint(receiving_input | target))

    def test_apply_invariant_and_batches(self):
        bank = perturb.templates(self.x, self.member, self.wet)
        p = perturb.plan(self.key, 1, self.member)
        all_idx = torch.arange(len(self.x))
        output = perturb.apply(self.x, bank, p, all_idx)
        idle = torch.from_numpy(np.flatnonzero(p[:, 0] < 0))
        self.assertTrue(torch.equal(output[idle], self.x[idle]))
        delta = output - self.x
        self.assertTrue(
            torch.equal(
                output[..., torch.from_numpy(perturb.groups()[0])],
                self.x[..., torch.from_numpy(perturb.groups()[0])],
            )
        )
        self.assertTrue(torch.equal(delta[:, 0], delta[:, 1]))
        self.assertTrue(torch.equal(delta[:, 1], delta[:, 2]))
        self.assertTrue(torch.equal(delta[:, :, :, 11, 24], torch.zeros_like(delta[:, :, :, 11, 24])))
        self.assertTrue(torch.equal(delta[:, :, :, 0, 0], torch.zeros_like(delta[:, :, :, 0, 0])))
        np.testing.assert_array_equal(
            perturb.apply(self.x, bank, p, all_idx[::5]).numpy(), output[::5].numpy()
        )
        j = int(np.flatnonzero(p[:, 0] >= 0)[0])
        m = j // 139
        a, b = p[j]
        torch.testing.assert_close(delta[j, 0], bank[m, a] - bank[m, b])
        j = int(np.flatnonzero(p[139:, 0] >= 0)[0]) + 139
        a, b = p[j]
        torch.testing.assert_close(delta[j, 0], bank[1, a] - bank[1, b])

    def test_invalid_segments_and_plan(self):
        bad = self.member.copy()
        bad[1] = 8
        with self.assertRaises(ValueError):
            perturb.plan(self.key, 1, bad)
        p = perturb.plan(self.key, 1, self.member)
        p[0] = (0, 1)
        bank = perturb.templates(self.x, self.member, self.wet)
        with self.assertRaises(ValueError):
            perturb.apply(self.x, bank, p, torch.arange(2))

    def test_nonzero_dry_inputs_are_unchanged(self):
        self.x[:, :, :, 0, 0] = 7
        bank = perturb.templates(self.x, self.member, self.wet)
        p = perturb.plan(self.key, 1, self.member)
        output = perturb.apply(self.x, bank, p, torch.arange(len(self.x)))
        self.assertTrue(torch.equal(output[:, :, :, 0, 0], self.x[:, :, :, 0, 0]))


if __name__ == "__main__":
    unittest.main()
