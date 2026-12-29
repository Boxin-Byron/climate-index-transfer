"""Member isolation, actual optimizer updates, and immutable paired training records."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(s) for s in ("torch", "scipy", "numpy")):
    import numpy as np
    import torch
    from ocean_shift import experiment as ex
else:
    ex = None


@unittest.skipIf(ex is None, "Numeric dependencies required")
class Experiment(unittest.TestCase):
    def test_no_controls_after_freezing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ex.base.seal(root, "selection", {})
            with self.assertRaisesRegex(ValueError, "immutable"):
                ex.calibration(root, None, None, None, 0)

    @classmethod
    def setUpClass(cls):
        ex.old.configure()

    def test_groups_and_balanced_probes(self):
        self.assertEqual(len(set(ex.runs("main"))), 3960)
        self.assertEqual(len(set(ex.runs("members"))), 1080)
        for group, total in (("main", 990), ("members", 270)):
            for j in range(4):
                jobs = ex.old.jobs(j, 4)
                self.assertEqual(sum(group == "main" or l in ex.PROBE for _, _, l in jobs) * 3, total)

        members = np.repeat(np.arange(21), 139)
        ids = np.arange(2919)
        sample = ex.cells.CellData(
            torch.from_numpy(members),
            torch.from_numpy(members),
            torch.from_numpy(ids),
            members,
            np.tile(np.arange(2, 141), 21),
            ids + 2,
        )
        with patch.object(ex.cells, "extract_cell", return_value=sample):
            z = ex.source_sample(None, None, "members")
        self.assertEqual(len(z), 2502)
        self.assertFalse(np.isin(z.member, ex.HELD).any())
        np.testing.assert_array_equal(z.member, z.x.numpy())
        np.testing.assert_array_equal(z.y.numpy() + 2, z.origin)
        self.assertEqual(ex.metadata("members", ex.cells.CellKey("A", 2, 3, 42), "example")["updates"], 316)

    def test_joint_training_and_state_checks(self):
        key = ex.cells.CellKey("B", 13, 12, 42)
        ids = np.zeros(139, dtype=np.int64)
        g = ex.grid.compile_grid(torch.ones((1, 2, 24, 72), dtype=torch.bool))
        rng = np.random.default_rng(1234)
        sample = ex.cells.CellData(
            torch.from_numpy(rng.standard_normal((139, 3, 2, 24, 72), dtype=np.float32)),
            g.wet.expand(139, -1, -1, -1),
            torch.from_numpy(rng.standard_normal(139, dtype=np.float32)),
            ids,
            np.arange(2, 141),
            np.arange(139) * 12,
        )
        bank, draws = ex.prepare(sample, key)
        original = sample.x.clone()
        with tempfile.TemporaryDirectory() as d, patch.object(ex, "n_examples", return_value=139):
            root = Path(d)
            folder = ex.path_for(root, "members", key)
            folder.mkdir(parents=True)
            ex.train_cell(folder, "members", key, "3" * 64, sample, g, bank, draws)
            rec, h, data = ex.receipt(root, "members", key, "3" * 64)
            self.assertTrue(torch.equal(sample.x, original))
            self.assertFalse(data["input_rms"][:, :, 0].any())
            self.assertGreater(float(data["input_rms"][:, :, 1:].min()), 0)
            self.assertGreater(float(data["initial_rms"][0]), 0)
            self.assertEqual(rec["initial"], ex.rank.signature(ex.instantiate(key)))
            self.assertEqual(len(set(rec["files"].values())), 9)
            # An isolated original epoch must produce the identical R checkpoint.
            prior = ex.instantiate(key)
            opt = torch.optim.AdamW(prior.parameters(), lr=0.003, weight_decay=0.01)
            ex.old.epoch_step(prior, opt, sample, g, key, 1)
            restored = ex.prediction_state(ex.instantiate(key), folder / "R1.pt", rec["files"]["R1.pt"])
            self.assertEqual(ex.rank.signature(restored), ex.rank.signature(prior))
            with self.assertRaises(ValueError):
                ex.receipt(root, "members", key, "1" * 64, h)
            (folder / "SP4.pt").write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                ex.receipt(root, "members", key, "3" * 64, h)
