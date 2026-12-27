"""Synthetic checks for the locked SODA selection stability summary."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import memory_selection_stability as stability

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy unavailable")
class StabilityTests(unittest.TestCase):
    def test_year_reduction_and_tie_order(self):
        truth = np.zeros((23, 12, 22), dtype=np.float64)
        pred = np.zeros((5, 23, 12, 22), dtype=np.float64)
        pred[:, 0] = 2.0
        # RMSE must reduce over years before taking the mean of grid cells.
        self.assertAlmostEqual(
            stability._metric(pred, truth, tuple(range(23)), tuple(range(5))), np.sqrt(4.0 / 23.0)
        )
        settings = list(stability.settings())
        cubes = {}
        for key in settings:
            value = np.full((5, 23, 12, 22), 1.5, dtype=np.float32)
            cubes[key] = (value, truth.astype(np.float32))
        full = ("D0", 2, "full", 0)
        head = ("D0", 2, "head", 0)
        varying = ("D1", 2, "full", 0)
        cubes[full] = (np.ones((5, 23, 12, 22), dtype=np.float32), truth.astype(np.float32))
        cubes[head] = (np.ones((5, 23, 12, 22), dtype=np.float32), truth.astype(np.float32))
        values = np.full((5, 23, 12, 22), 0.8, dtype=np.float32)
        values[:, :3] = 2.0
        cubes[varying] = (values, truth.astype(np.float32))

        rows = stability.summarize(cubes)
        by_key = {(r["model"], r["epoch"], r["mode"], r["step"]): r for r in rows}
        self.assertEqual(len(rows), 160)
        self.assertEqual(len(stability.FIELDS), 19)
        self.assertEqual(by_key[head]["full_rank"], 1)
        self.assertEqual(by_key[full]["full_rank"], 2)
        self.assertGreater(by_key[varying]["full_rmse"], 1.0)
        self.assertEqual(by_key[varying]["drop3_rank_min"], 1)
        self.assertEqual(by_key[varying]["drop3_wins"], 3)
        self.assertEqual(by_key[varying]["drop3_rank_max"], 3)
        self.assertEqual(by_key[varying]["dropseed_rank_min"], 3)
        self.assertEqual(by_key[varying]["dropseed_rank_max"], 3)
        self.assertGreater(by_key[varying]["drop3_gap_max"], 0.0)
        self.assertEqual(by_key[head]["drop3_wins"], 18)

    def test_rejects_mislabelled_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "output must be"):
                stability._output_path(root, root / "wrong.csv")
            target = root / "selection_stability.csv"
            target.write_text("held", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "refusing"):
                stability._output_path(root, target)
            target.unlink()
            link = root / "selection_stability.csv"
            try:
                link.symlink_to(root / "missing.csv")
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            with self.assertRaisesRegex(ValueError, "refusing"):
                stability._output_path(root, link)

    def test_run_rejects_selection_mismatch_without_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            previous = Path(temp) / "old"
            root.mkdir()
            previous.mkdir()
            out = root / "selection_stability.csv"
            locked = {
                "primary": "D0",
                "runs": {"D0": {"model": "D0", "epoch": 2, "mode": "full", "step": 0}},
            }
            rows = [{"model": "D0", "epoch": 4, "mode": "head", "step": 24, "primary": True}]
            with (
                patch.object(stability.replay_memory, "selection_audit", return_value=(locked, 0.0)),
                patch.object(stability, "_load_cubes", return_value={}),
                patch.object(stability, "summarize", return_value=rows),
            ):
                with self.assertRaisesRegex(ValueError, "differs from locked choice"):
                    stability.run(root, previous, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
