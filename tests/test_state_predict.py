"""Test frozen branches, paired offsets, physical directions and the receipt checks."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

if all(importlib.util.find_spec(k) for k in ("torch", "scipy", "numpy")):
    import numpy as np
    import torch
    from ocean_state import predict as p
    from validation import state_reference as replay
else:
    p = None


@unittest.skipIf(p is None, "Model dependencies required")
class Prediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p.tr.old.configure()
        rng = np.random.default_rng(573845)
        soda = SimpleNamespace(
            lat=np.arange(-55, 65, 5),
            lon=np.arange(0, 360, 5),
            fields=rng.normal(size=(1, 1224, 2, 24, 72)).astype("f4"),
            wet=rng.uniform(size=(1, 2, 24, 72)) > 0.16,
            labels=rng.standard_normal((1, 100, 12), dtype=np.float32),
        )
        geom = p.grid.compile_grid(torch.from_numpy(soda.wet))
        cls.normal = p.join([p.samples.extract(soda, geom, (0,), span, 23, 1) for span in p.samples.SODA])
        cls.variants = p.interventions(cls.normal, geom, p.attribution.thermal_patterns(soda)[0])
        cls.g = geom
        cls.soda = soda

    def test_only_expected_work_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p.geo, "LEADS", (2,)),
            patch.object(p.geo, "SEASONS", (1,)),
        ):
            root = Path(tmp)
            d = root / "outputs" / "L02"
            (d / "S01").mkdir(parents=True)
            (d / ".S01.lock").touch()
            (d / ".S01.work.failed.7").mkdir()
            p.check_tree(root)
            (d / ".S01.work").mkdir()
            with self.assertRaises(ValueError):
                p.check_tree(root)

    def test_realized_heat_coordinates(self):
        q = self.variants.coords
        origin = self.normal.coords[56:]
        corners = q[:184].reshape(2, 4, 23, 6) - origin
        expected = torch.zeros_like(corners)
        expected[:, :, :, 1] = torch.tensor([0.2, 0.2, -0.2, -0.2])[:, None]
        for i, pos in enumerate((2, 5)):
            expected[i, :, :, pos] = torch.tensor([0.2, -0.2, 0.2, -0.2])[:, None]
        torch.testing.assert_close(corners, expected, rtol=0, atol=2e-7)
        torch.testing.assert_close(
            self.variants.relative[-38:], self.normal.relative[41:], rtol=0, atol=1e-6
        )
        self.assertGreater(
            float((self.variants.relative[-76:-38] - self.normal.relative[41:]).square().mean()), 0.0001
        )

    def test_replay_nonzero_gate(self):
        for m in "ABC":
            key = p.cells.CellKey(m, 23, 1, 42)
            with torch.no_grad():
                net = p.tr.create(key, "VG").eval()
                net.gate.uniform_(-0.4, 0.4)
                net.net.readout.weight.uniform_(-0.25, 0.25)
            samp = self.variants
            actual = p.predict(net, "VG", samp, self.g)
            check = replay.forward(
                net, "VG", samp.relative.numpy(), samp.coords.numpy(), self.g, samp.member.numpy()
            )
            np.testing.assert_allclose(actual, check, rtol=0, atol=1e-5)
            corner = p.contrast(actual[:, :184].sum(0).reshape(2, 4, 23))
            h = self.normal.coords[56:, 1].numpy()
            np.testing.assert_allclose(corner[0], 0, atol=1e-5)
            np.testing.assert_allclose(
                corner[1],
                float(net.gate[0].detach()) * 0.4 * (np.tanh(h + 0.2) - np.tanh(h - 0.2)),
                atol=1e-5,
            )

    def test_mock_cell_with_six_probe_leads(self):
        rng = np.random.default_rng(1071)
        cy = np.arange(528, dtype=float)
        sy = np.arange(2415, dtype=float)
        others = {
            "inner": SimpleNamespace(y=torch.from_numpy(cy), size=528),
            "members": SimpleNamespace(y=torch.from_numpy(sy), size=2415),
        }
        ctx = SimpleNamespace(
            soda=self.soda, sg=self.g, cg=None, patterns=p.attribution.thermal_patterns(self.soda)
        )

        def fake_loads(ctx, group, key, cache):
            cache[group] = (np.zeros(7), np.array([0.0, 1.0]))
            for arm in p.tr.arms(group):
                for i, ep in enumerate((1, 4)):
                    yield arm, i, ep, SimpleNamespace(gate=torch.zeros(5))

        def fake_predict(net, arm, x, g):
            return np.zeros((3, len(x) if g is not None else x.size))

        def fake_anchor(x, theta):
            return torch.zeros(len(x.y))

        with (
            patch.object(p, "extract_inputs", return_value=(self.normal, self.variants, others)),
            patch.object(p, "loads", fake_loads),
            patch.object(p, "predict", fake_predict),
            patch.object(p.samples, "anchor", fake_anchor),
        ):
            a = p.calculate(ctx, (23, 1))
        self.assertEqual(a["src"].shape, p.EXTRA["src"])
        np.testing.assert_array_equal(a["cal_y"].ravel(), cy)
        np.testing.assert_array_equal(a["src_y"].ravel(), sy)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            d = p.directory(root, (23, 1))
            d.mkdir(parents=True)
            p.storage._atomic_save_npz(d / "pred.npz", a)
            p.base.publish(
                d / "done.json",
                p.base.encode(
                    dict(version=1, id="L23/S01", control={}, pred=p.base.digest(d / "pred.npz"))
                ),
            )
            p.read_result(root, {}, (23, 1))
            with self.assertRaises(ValueError):
                p.read_result(root, {"changed": 1}, (23, 1))
        a["exchange"][0, 3, 1, 1, 0] = 0.1
        with self.assertRaises(ValueError):
            p.verify(a, 23)
        a["exchange"] *= 0
        a["thermal"][2, 2, 0, 1, 2, 0] = 0.1
        with self.assertRaises(ValueError):
            p.verify(a, 23)
