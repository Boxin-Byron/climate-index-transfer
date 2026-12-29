"""Check the new fixed evaluation against independent input and prediction paths."""

import importlib.util
import unittest
from types import SimpleNamespace
from pathlib import Path
import tempfile

if all(importlib.util.find_spec(k) for k in ("torch", "scipy", "numpy")):
    import numpy as np
    import torch
    from ocean_shift import predict as p
    from validation import replay_shift_forecasts as proof
else:
    p = None


@unittest.skipIf(p is None, "Numeric dependencies required")
class Forecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p.rank.original.configure()

    def test_three_periods_and_frozen_interventions(self):
        rng = np.random.default_rng(513)
        wet = rng.random((1, 2, 24, 72)) > 0.15
        fields = rng.standard_normal((1, 1224, 2, 24, 72), dtype=np.float32)
        labels = rng.standard_normal((1, 100, 12), dtype=np.float32)
        data = SimpleNamespace(
            fields=fields, labels=labels, wet=wet, lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5)
        )
        g = p.grid.compile_grid(torch.from_numpy(wet))
        key = p.cells.CellKey("A", 23, 12, 42)
        known, x, d, h, temp, shift = p.main_inputs(data, g, key, p.attribution.thermal_patterns(data))
        np.testing.assert_array_equal(known["truth"], labels[0, np.r_[2:52, 57:72, 77:100], 11])
        np.testing.assert_array_equal(shift.numpy(), proof.exchange(x.numpy(), data))
        np.testing.assert_allclose((h + d).numpy(), x.numpy() * wet[0], atol=1e-6)
        for sample in shift:
            np.testing.assert_array_equal(sample[:, :, :, 10:13, 24:57], x[50:, :, :, 10:13, 24:57])
        torch.testing.assert_close(shift[1] + shift[2] - x[50:], shift[0], atol=1e-6, rtol=1e-6)
        for arm in ("S", "P"):
            net = p.ex.instantiate(key).eval()
            with torch.no_grad():
                net.attention.attention_norm.bias.uniform_(-0.1, 0.1)
            actual = p.diagnostics(net, "S" in arm, g, x, d, h, temp, shift)
            independent = proof.diagnostics(
                net, arm, x.numpy(), g, data, proof.old.geographic_proxies(data)
            )
            for name in independent:
                np.testing.assert_allclose(actual[name], independent[name], rtol=0, atol=1e-5)
            np.testing.assert_allclose(
                actual["forecast"], proof.predict(net, x.numpy(), g, "S" in arm), rtol=0, atol=1e-5
            )
            if arm == "S":
                rolled = torch.roll(h[65:], 5, 0) + d[65:]
                np.testing.assert_allclose(
                    actual["permutation"][0, 0], p.batch(net, rolled, g, True), rtol=0, atol=1e-5
                )

    def test_immutable_predictions_and_reference(self):
        a = {k: np.zeros(s) for k, s in p.SHAPES["main"].items()}
        key = p.cells.CellKey("B", 3, 2, 43)
        inner = dict(truth=np.zeros(65), forecast=np.zeros((2, 65)))
        outer = dict(
            truth=np.zeros(23),
            forecast=np.zeros((3, 23)),
            thermal=np.zeros((3, 6, 23)),
            persistence=np.zeros(23),
        )
        p.check_control(a, inner, outer, 4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            d = p.forecast_path(root, "main", key)
            d.mkdir(parents=True)
            tag = p.geo.identifier(key)
            index = {"main/" + tag: "6" * 64}
            p.storage._atomic_save_npz(d / "pred.npz", a)
            rec = dict(
                id=tag,
                group="main",
                control={},
                fit=index["main/" + tag],
                pred=p.base.digest(d / "pred.npz"),
            )
            p.base.publish(d / "done.json", p.base.encode(rec))
            _, rh = p.read_result(root, "main", key, {}, index)
            (d / "pred.npz").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                p.read_result(root, "main", key, {}, index, rh)
        outer["thermal"][1, 1, 2] = 1.0e-3
        with self.assertRaisesRegex(ValueError, "same R4"):
            p.check_control(a, inner, outer, 4)
