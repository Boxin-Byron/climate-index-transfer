"""CPU-only checks of the paired, signed training workflow."""

import importlib.util
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

if all(importlib.util.find_spec(m) for m in ("torch", "numpy", "scipy")):
    import torch
    import numpy as np
    from ocean.data import Archive
    from ocean_rank import train as r
else:
    r = None


@unittest.skipIf(r is None, "Torch, NumPy and SciPy required")
class RankTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r.original.configure()

    def test_unchanged_schedule_and_independent_batches(self):
        jobs = [j for i in range(4) for j in r.original.jobs(i, 4)]
        self.assertEqual(len(jobs), 1320)
        self.assertEqual(len(set(jobs)), 1320)
        for name, count in zip("ABC", (0, 300, 300)):
            self.assertEqual(
                sum(r.target_epoch(r.cells.CellKey(name, l, s, z)) == 4 for z, s, l in jobs), count
            )

    def test_anchors_and_sealed_state(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ph = "e" * 64
            for j in (0, 1):
                for m in "ABC":
                    folder = root / "checks" / str(j) / m
                    folder.mkdir(parents=True)
                    hashes = {}
                    for file in ("pre01.pt", "pre04.pt"):
                        (folder / file).write_bytes(file.encode())
                        hashes[file] = r.b.digest(folder / file)
                    rec = dict(
                        protocol=ph, id=r.b.key(m, 13, 12, 42), steps=368, epochs=[1, 4], states=hashes
                    )
                    r.b.seal(root, f"check_{j}_{m}", rec)
            r.checks(root, ph)
            (folder / "pre04.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                r.checks(root, ph)

    def test_seeded_epoch_updates_repeat(self):
        key = r.cells.CellKey("B", 17, 12, 42)
        g = r.grid.compile_grid(torch.ones((1, 2, 24, 72), dtype=torch.bool))
        batch = r.cells.CellData(
            torch.randn(7, 3, 2, 24, 72),
            None,
            torch.arange(7.0) / 7,
            np.zeros(7, dtype=np.int64),
            None,
            None,
        )
        for width in (4, 8):
            trained = []
            for i in range(2):
                with tempfile.TemporaryDirectory() as tmp:
                    net = r.expanded(key, width)
                    old = r.signature(net)
                    hist, n = r.run_epochs(net, batch, g, key, Path(tmp))
                    self.assertEqual((n, len(hist)), (4, 4))
                    self.assertNotEqual(old, r.signature(net))
                    self.assertEqual({q.name for q in Path(tmp).iterdir()}, {"pre01.pt", "pre04.pt"})
                    trained.append(r.signature(net))
            self.assertEqual(*trained)

    def test_cell_receipts_recovery_and_no_postselection_training(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(1, 888, 2, 24, 72)).astype(np.float32)
        soda = Archive(
            "SODA",
            x,
            rng.normal(size=(1, 72, 12)).astype(np.float32),
            np.ones((1, 2, 24, 72), bool),
            np.arange(-55, 65, 5),
            np.arange(0, 360, 5),
        )
        key = r.cells.CellKey("A", 13, 12, 42)
        g = r.grid.compile_grid(torch.from_numpy(soda.wet))

        class Fixture:
            x = torch.zeros((1, 3, 2, 24, 72)).expand(2919, -1, -1, -1, -1)
            member = np.zeros(2919, dtype=np.int64)

            def __len__(self):
                return 2919

        def fake(net, sample, geom, seed, d):
            for epoch in r.geo.PRE:
                r.cells.save_state(d / f"pre{epoch:02d}.pt", net)
            return np.ones(4), 368

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(r, "protocol", return_value="f" * 64),
            patch.object(r, "run_epochs", side_effect=fake),
        ):
            root = Path(tmp)
            args = (root, "f" * 64, 4, key, Fixture(), g, soda, g)
            r.fit(*args, False)
            rec, h, z = r.read_fit(*args[:4])
            self.assertEqual(rec["params"], 3121)
            np.testing.assert_array_equal(
                z["truth"], np.r_[soda.labels[0, 2:52, 11], soda.labels[0, 57:72, 11]]
            )
            r.fit(*args, True)
            self.assertEqual(r.read_fit(*args[:4])[1], h)
            path = r.folder(root, 4, key)
            (path / "pre04.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                r.read_fit(*args[:4])
            r.fit(*args, True)
            self.assertEqual(len(list(path.parent.glob(".42.failed.*"))), 1)
            (root / "selection.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                r.fit(*args, True)


if __name__ == "__main__":
    unittest.main()
