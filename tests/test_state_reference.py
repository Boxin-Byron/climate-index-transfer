import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
    from ocean_geo.grid import compile_grid
    from validation import state_reference as ref
except ImportError:
    ref = None


@unittest.skipIf(ref is None, "NumPy/PyTorch unavailable")
class StateReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.lat = np.arange(-55, 65, 5)
        self.lon = np.arange(0, 360, 5)
        self.wet = np.ones((2, 2, 24, 72), dtype=bool)
        self.wet[0, 0, 11, 38] = False
        self.wet[1, 1, 10, 24] = False
        self.source = SimpleNamespace(lat=self.lat, lon=self.lon, wet=self.wet)

    def test_basis_and_affine_removal_keep_three_frame_curvature(self):
        x = np.zeros((2, 3, 2, 24, 72), dtype=np.float32)
        background = np.zeros((2, 2, 24, 72), dtype=np.float32)
        monthly = np.array([[1, 2, -1], [4, 5, 0], [3, 8, 5]])
        reconstructed = []
        for m in range(2):
            patterns, weights = ref.basis(self.source, m)
            np.testing.assert_allclose(
                weights.reshape(3, -1) @ patterns.reshape(3, -1).T, np.eye(3), atol=1e-12
            )
            self.assertTrue(np.all(patterns[:, ~self.wet[m]] == 0))
            s = (abs(self.lat[:, None]) <= 5) & (self.lon[None, :] >= 190) & (self.lon[None, :] <= 240)
            self.assertTrue(np.array_equal(patterns[0, 0] != 0, s & self.wet[m, 0]))
            self.assertTrue(np.all(patterns[2, 1, :, :40] >= 0))
            self.assertTrue(np.all(patterns[2, 1, :, 40:] <= 0))
            x[m] = np.einsum("tk,kchw->tchw", monthly, patterns).astype(np.float32)
            background[m] = np.einsum("k,kchw->chw", [4, -3, 2], patterns).astype(np.float32)
            x[m, :, 0, 0, 0] = [1, 2, 6]
            background[m, 0, 0, 0] = 8
            x[m, :, ~self.wet[m]] = 99
            center, delta = monthly.mean(axis=0), monthly[-1] - monthly[0]
            residual = monthly - center - np.array([-0.5, 0, 0.5])[:, None] * delta
            residual = np.einsum("tk,kchw->tchw", residual, patterns)
            residual[:, 0, 0, 0] = [1, 2, 6]
            reconstructed.append(residual)
        coords, raw, relative = ref.project(x, background, self.source, np.array([0, 1]))
        expected = np.r_[monthly.mean(axis=0), monthly[-1] - monthly[0]]
        np.testing.assert_allclose(coords, np.tile(expected, (2, 1)), atol=2e-7)
        np.testing.assert_allclose(raw, reconstructed, atol=4e-7)
        np.testing.assert_allclose(
            relative[..., 0, 0], raw[..., 0, 0] - background[:, None, :, 0, 0], atol=4e-7
        )
        raw[..., 0, 0] = relative[..., 0, 0]
        np.testing.assert_allclose(relative, raw, atol=5e-7)
        self.assertEqual((coords.dtype, raw.dtype, relative.dtype), (np.float64, np.float32, np.float32))

    def test_calendar_member_order_and_history(self):
        months = np.arange(160, dtype=np.float32)
        values = np.broadcast_to(months[None, :, None, None, None], (2, 160, 2, 24, 72)).copy()
        values[1] += 500
        labels = np.arange(2 * 20 * 12, dtype=np.float32).reshape(2, 20, 12)
        self.source.fields, self.source.labels = values, labels
        data = ref.fields(self.source, [1, 0], (11, 13), 23, 1)
        np.testing.assert_array_equal(data.member, [1, 1, 0, 0])
        np.testing.assert_array_equal(data.truth, labels[[1, 1, 0, 0], [11, 12, 11, 12], 0])
        np.testing.assert_array_equal(
            data.x[:, :, 0, 0, 0], [[632, 633, 634], [644, 645, 646], [132, 133, 134], [144, 145, 146]]
        )
        for k, (member, first) in enumerate(zip(data.member, (0, 12, 0, 12))):
            expected = values[member, first : first + 120].mean(axis=0, dtype=np.float64).astype(np.float32)
            np.testing.assert_array_equal(data.background[k], expected)
        self.assertEqual(data.background.dtype, np.float32)
        self.assertEqual(data.truth.dtype, np.float64)
        with self.assertRaises(ValueError):
            ref.fields(self.source, [0], (10, 11), 23, 1)
        with self.assertRaises(ValueError):
            ref.fields(self.source, [0], (10, 11), 2, 12)

    def test_ridge_original_units_and_degenerate_columns(self):
        x = np.zeros((4, 6), dtype=np.float64)
        x[:, 0] = [-1, -1, 1, 1]
        x[:, 1] = [1, 5, 1, 5]
        x[:, 2] = 3
        x[:, 3] = np.array([-1, 1, -1, 1]) * 1e-9
        y = 10 + 2 * x[:, 0] - 3 * x[:, 1]
        coef = ref.ridge(x, y)
        np.testing.assert_allclose(coef[1:3], np.array([2, -3]) / 1.01)
        self.assertAlmostEqual(coef[0], y.mean() - 3 * coef[2])
        np.testing.assert_array_equal(coef[3:], 0)
        np.testing.assert_array_equal(ref.ridge(np.zeros_like(x), y)[1:], 0)

    def test_rank_initialization_receipt_and_checkpoint(self):
        task = ("B", 13, 12, 42)
        original = ref.initial(task, "R")
        for arm in ref.ARMS[1:]:
            net = ref.initial(task, arm)
            self.assertEqual(bool(hasattr(net, "gate")), arm.endswith("G"))
            for name, tensor in original.state_dict().items():
                actual = net.net.state_dict()[name]
                if name.startswith("readout."):
                    self.assertTrue(bool((actual == 0).all()))
                else:
                    self.assertTrue(torch.equal(tensor, actual))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            net = ref.initial(task, "UG")
            with torch.no_grad():
                net.gate.copy_(torch.arange(5, dtype=torch.float32))
            torch.save(net.state_dict(), path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded, state = ref.load(task, "UG", path, digest)
            self.assertEqual(state, ref.rank_inner.initial_digest(net))
            self.assertTrue(torch.equal(net.gate, loaded.gate))
            with self.assertRaises(ValueError):
                ref.load(task, "UG", path, "0" * 64)
            with self.assertRaises(ValueError):
                ref.load(task, "U", path, digest)

    def test_forward_components_match_rank_feature_readout(self):
        task = ("B", 13, 12, 42)
        geom = compile_grid(torch.from_numpy(self.wet))
        rng = np.random.default_rng(7)
        x = rng.normal(size=(3, 3, 2, 24, 72)).astype(np.float32)
        coords = rng.normal(size=(3, 6))
        member = np.array([1, 0, 1], dtype=np.int64)
        g = geom.take(torch.from_numpy(member))
        values = torch.from_numpy(x)
        original = ref.initial(task, "R")
        with torch.no_grad():
            expected = original(values, g).numpy()
        result = ref.forward(original, "R", x, coords, geom, member)
        np.testing.assert_allclose(result[0], expected, atol=1e-7)
        np.testing.assert_array_equal(result[1:], 0)
        net = ref.initial(task, "UG")
        with torch.no_grad():
            net.net.readout.weight.fill_(0.1)
            net.net.readout.bias.fill_(0.25)
            net.gate.copy_(torch.tensor([0.5, 1, -1, 2, 0.25]))
            z = net.net.features(*net.net.branches(values, g), g)
            heat = torch.tanh(torch.from_numpy(coords[:, 1].astype(np.float32)))
            expected = torch.stack(
                (
                    net.net.readout(z)[:, 0],
                    heat * 0.5 * torch.from_numpy(coords[:, 5].astype(np.float32)),
                    heat * ((z[:, :4] - z[:, 4:8]) @ net.gate[1:]),
                )
            ).numpy()
        actual = ref.forward(net, "UG", x, coords, geom, member)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        zero = ref.forward(ref.initial(task, "U"), "U", x, coords, geom, member)
        np.testing.assert_array_equal(zero, 0)


if __name__ == "__main__":
    unittest.main()
