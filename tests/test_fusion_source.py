"""Fixed source cohort, evidence boundaries and immutable trajectories."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from ocean_cell import contract as c
    from ocean_fusion import source as s
    from ocean_fusion.model import build


@unittest.skipIf(torch is None, "Needs PyTorch, NumPy and SciPy")
class Source(unittest.TestCase):
    def test_full_grid_and_partitions(self):
        tasks = s.groups()
        self.assertEqual(len(set(tasks)), 240)
        self.assertEqual(sum(len(s.arms(t.lead)) for t in tasks), 1320)
        first = s.groups([12])
        self.assertEqual(set(first) | set(s.groups(range(1, 12))), set(tasks))
        self.assertEqual(len(first), 20)
        for part in range(4):
            self.assertEqual(set(t.lead for t in first[part::4]), {4, 10, 16, 22})
            self.assertEqual(set(t.seed for t in first[part::4]), set(range(42, 47)))
        for invalid in ([12, 12], [0], []):
            with self.assertRaises(ValueError):
                s.groups(invalid)
        with self.assertRaises(ValueError):
            s.key(s.Cell(4, 12, 42), "cut")
        with self.assertRaises(ValueError):
            s.key(s.Cell(7, 12, 42), "U")

    def test_no_partial_selection_or_unaccepted_pilot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ph = c.seal(root, "protocol", s.definition())
            with self.assertRaises(ValueError):
                s.load_protocol(root, "a" * 64)
            with self.assertRaises(ValueError):
                s.choose(root, ph)
            self.assertFalse((root / "selection.json").exists())
            for status in ("review", "failed"):
                c.seal(root / status, "audit", {"status": status})
                with self.assertRaises(ValueError):
                    s.prepare(root / "new", root / "unused", root, root / status)
                self.assertFalse((root / "new").exists())

    def test_trajectory_storage_and_tamper(self):
        from types import SimpleNamespace
        cell = s.Cell(4, 1, 43)
        net = build("CNN", cell.rng("init"))
        fit = SimpleNamespace(x=torch.zeros(4, 3, 2, 24, 72),
                              wet=torch.ones(4, 2, 24, 72, dtype=torch.bool),
                              y=torch.zeros(1962), member=None)
        late = SimpleNamespace(y=torch.ones(450))
        visits = []

        def epoch(model, opt, x, wet, y, group, is_source, seed, callback):
            visits.append(seed)
            if callback is not None:
                callback(23, model)
                callback(46, model)
            return {"steps": 92, "loss": 1.0}

        def evaluate(net, data, size):
            return np.zeros(len(data.y)), 1.0 if data is late else 0.0

        with tempfile.TemporaryDirectory() as d, patch.object(s, "train_epoch", epoch), \
                patch.object(s, "predict", evaluate):
            work = Path(d)
            s.fit_arm(work, "CNN", cell, fit, late, torch.ones(2), net.state_dict(), {}, "abc")
            record, _, arrays = s.receipt(work, "abc", cell, "CNN")
            self.assertEqual(record["updates"], 2944)
            self.assertEqual(tuple(arrays["late"].shape), (8, 18, 25))
            self.assertEqual(len(set(visits)), 32)
            self.assertEqual(visits[0], cell.rng("source", 1))
            with self.assertRaises(ValueError):
                s.receipt(work, "abc", s.Cell(4, 1, 44), "CNN")
            with (work / "state-16.pt").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                s.receipt(work, "abc", cell, "CNN")
