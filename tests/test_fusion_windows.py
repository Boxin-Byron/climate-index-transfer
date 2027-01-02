"""Calendar, archive boundaries and the paired pilot without climate files."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import scipy
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from ocean.data import Archive, EXPECTED_LAT, EXPECTED_LON, SOURCES
    from ocean_cell.training import CellData
    from ocean_fusion import pilot, windows
    from ocean_fusion.model import build


def synthetic(name):
    spec = SOURCES[name]
    n = spec.rows * 12 + 24
    # Broadcast synthetic month and member IDs, without storing a climate archive.
    ids = 10000 * np.arange(spec.members)[:, None, None] + np.arange(n)[None, :, None]
    tagged = (ids + np.array([0, 0.25])).astype("float32")
    fields = np.broadcast_to(tagged[..., None, None], (*tagged.shape, 24, 72))
    labels = tagged[:, 24:, 0].reshape(spec.members, spec.rows, 12)
    wet = np.ones((spec.members, 2, 24, 72), dtype=bool)
    return Archive(name, fields, labels, wet, EXPECTED_LAT, EXPECTED_LON)


@unittest.skipIf(torch is None, "Needs PyTorch, NumPy and SciPy")
class Windows(unittest.TestCase):
    def test_djf_and_all_seasons(self):
        self.assertEqual(windows.check_windows(), dict(source=34, inner_fit=34, outer_fit=34))
        for season in range(1, 13):
            for lead in range(2, 24):
                cell = windows.Cell(lead, season, 42)
                observed, forecast = cell.months(2)
                self.assertEqual(forecast[0], 48 + season - 1)
                self.assertEqual(forecast[1] - observed[-1], lead)
                self.assertLess(max(observed), min(forecast))
        x, y = pilot.PILOT.months(2)
        self.assertEqual(windows.calendar("SODA", x), ["1875-04", "1875-05", "1875-06"])
        self.assertEqual(windows.calendar("SODA", y), ["1875-12", "1876-01", "1876-02"])
        self.assertNotEqual(pilot.PILOT.rng("init"), windows.Cell(7, 1, 42).rng("init"))

    def test_boundary_labels_and_channel_order(self):
        for name, fold in (("CMIP5", "held_late"), ("SODA", "inner_fit"), ("SODA", "outer_check")):
            a = synthetic(name)
            for lead, season in ((2, 12), (7, 12), (23, 1)):
                data = windows.examples(a, fold, windows.Cell(lead, season, 42))
                values = data.x[:, :, 0, 0, 0]
                self.assertTrue(torch.equal(data.x[:, :, 1, 0, 0], values + 0.25))
                self.assertTrue(torch.equal(data.y, values[:, -1] + lead - 1))
        with self.assertRaises(ValueError):
            windows.examples(synthetic("SODA"), "source", pilot.PILOT)

    def test_rms_weights_members_not_ocean_area(self):
        # Exactly one exception to the common scale, with far fewer wet points.
        indices = torch.tensor(windows.TRAIN).repeat_interleave(109)
        x = torch.ones(len(indices), 3, 2, 1, 2)
        wet = torch.ones(len(indices), 2, 1, 2, dtype=torch.bool)
        x[:, :, 1] *= 2
        x[:109, :, 0, :, 0] = 3
        x[:109, :, 0, :, 1] = 0
        wet[:109, 0, :, 1] = False
        data = CellData(x, wet, None, indices, np.tile(np.arange(2, 111), 18), None)
        scale = windows.source_rms(data)
        torch.testing.assert_close(scale, torch.tensor([((17 + 9) / 18) ** .5, 2.0]))
        self.assertEqual(windows.normalized(data, scale).x[-1, 0, 1, 0, 0].item(), 1)
        indices[0] = 6
        with self.assertRaises(ValueError):
            windows.source_rms(data)

    def test_paired_pilot_contract(self):
        net = build("U", 42)
        data = CellData(torch.randn(4, 3, 2, 24, 72), torch.ones(4, 2, 24, 72, dtype=torch.bool),
                        None, None, None, None)
        self.assertLess(pilot.identities(net, data)["attention_shift"], 1e-6)
        with tempfile.TemporaryDirectory() as td:
            restored = pilot.checkpoint(net, Path(td) / "weights.pt")
            self.assertEqual(pilot.signature(net), pilot.signature(restored))
        with self.assertRaises(ValueError):
            pilot.max_error(torch.tensor(float("nan")), torch.tensor(0.), "not finite")
        with self.assertRaises(ValueError):
            pilot.update_report({"steps": 92, "diagnostics": []}, 92)
        self.assertIn("ocean_fusion/model.py", pilot.sources())
