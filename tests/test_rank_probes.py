"""Synthetic checks of frozen rank probes; no archive access."""

import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_cell.training import CellData, CellKey
    from ocean_geo.grid import compile_grid
    from ocean_rank.model import expanded
    from ocean_rank.probes import measure, patterns


def check_rank_probes():
    torch.set_num_threads(1)
    wet = np.ones((1, 2, 24, 72), dtype=bool)
    soda = SimpleNamespace(lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5), wet=wet)
    p = patterns(soda)
    geom = compile_grid(torch.from_numpy(wet))
    rng = np.random.default_rng(32)

    def cell(n):
        x = torch.from_numpy(rng.normal(size=(n, 3, 2, 24, 72)).astype(np.float32))
        return CellData(
            x,
            torch.from_numpy(np.repeat(wet, n, axis=0)),
            torch.zeros(n),
            np.zeros(n, dtype=np.int64),
            np.arange(n),
            np.arange(n),
        )

    fit, val = cell(70), cell(23)
    for rank in (2, 4, 8):
        net = expanded(CellKey("B", 13, 1, 42), rank).eval()
        if rank > 2:
            with torch.no_grad():
                net.readout.weight.view(8, rank)[:, 2:].fill_(0.07)
        out = measure(net, fit, val, geom, p)
        for name, shape in {
            "forecast": (23,),
            "truncated": (23,),
            "singular": (8,),
            "interventions": (8, 4, 23),
            "projection_ss": (2, 2),
            "thermal": (6, 23),
            "thermal_cut": (6, 23),
            "checks": (3,),
        }.items():
            assert out[name].shape == shape and out[name].dtype == np.float64
            assert np.isfinite(out[name]).all()
        assert out["checks"].max() < 1e-5
        if rank == 2:
            np.testing.assert_allclose(out["forecast"], out["truncated"], atol=1e-5)


@unittest.skipIf(torch is None, "NumPy or PyTorch not installed")
class TestRankProbes(unittest.TestCase):
    def test_probes(self):
        old_threads = torch.get_num_threads()
        try:
            check_rank_probes()
        finally:
            torch.set_num_threads(old_threads)
