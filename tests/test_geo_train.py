"""Synthetic isolation, transfer and recovery checks for the geographic models."""

from __future__ import annotations

import importlib.util
import itertools
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ocean_geo import contract as c

AVAILABLE = all(importlib.util.find_spec(n) is not None for n in ("numpy", "torch", "scipy"))
if AVAILABLE:
    import numpy as np
    import torch
    from ocean.data import Archive
    from ocean_geo import train as t
    from ocean_cell.training import CellKey, CellData


class Calendar(unittest.TestCase):
    def test_intervening_months(self):
        def interval(months):
            start, stop = months
            return (24 + start * 12 - 24, 24 + (stop - 1) * 12 + 11 + 2)

        for span in ("inner", "outer"):
            last = interval(c.SPLITS[span + "_fit"])[1]
            first = interval(c.SPLITS[span + "_val"])[0]
            self.assertEqual(first - last - 1, 34)
        self.assertEqual(c.SPLITS["inner_val"][1], c.SPLITS["outer_fit"][1])

    def test_counts_and_groups(self):
        self.assertEqual(len(list(c.base.tasks())), 3960)
        self.assertEqual([l for i, j in c.BANDS for l in range(i, j + 1)], list(range(2, 24)))
        self.assertEqual(len(set(c.CORE)), len(c.CORE))


@unittest.skipUnless(AVAILABLE, "NumPy, SciPy and Torch required")
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.configure()

    def test_exact_partitions_and_invalid_jobs(self):
        for count in (1, 3, 4, 7, 16):
            actual = [q for i in range(count) for q in t.jobs(i, count)]
            self.assertEqual(len(actual), 1320)
            self.assertEqual(set(actual), set(itertools.product(c.SEEDS, c.SEASONS, c.LEADS)))
        for args in ((-1, 1), (1, 1), (2, 0), (0, 1321)):
            with self.assertRaises(ValueError):
                t.jobs(*args)

    def test_strict_prefix(self):
        fields = np.zeros((1, 1224, 2, 24, 72), np.float32)
        fields[:, 888:] = np.nan
        y = np.zeros((1, 100, 12), np.float32)
        y[:, 72:] = np.nan
        soda = Archive("SODA", fields, y, np.ones((1, 2, 24, 72), bool), np.arange(24), np.arange(72))
        a = c.inner_source(soda)
        self.assertTrue(np.isfinite(a.fields).all() and np.isfinite(a.labels).all())
        self.assertFalse(np.shares_memory(soda.labels, a.labels) or np.shares_memory(soda.fields, a.fields))
        for l in (2, 23):
            for s in (1, 12):
                part = t.cell.extract_cell(a, (57, 72), CellKey("B", l, s, 42))
                self.assertEqual(len(part), 15)

    def test_anchor_constant_and_no_intercept_leakage(self):
        rng = np.random.default_rng(84)
        x = rng.normal(size=(50, 16))
        x[:, 12:] = 4.0
        f = rng.normal(size=50)
        y = f - 1.5
        correction = t.fit_correction(x, f, y)
        np.testing.assert_allclose(correction.theta[-1], -0.75, atol=1e-12)
        np.testing.assert_allclose(correction.theta[:-1], 0, atol=1e-12)
        np.testing.assert_allclose(correction.apply(f, x), f - 0.75, atol=1e-10)

    def test_ridge_by_augmented_rows(self):
        rng = np.random.default_rng(3)
        for n in (50, 70):
            x = rng.normal(size=(n, 16)) * np.arange(1, 17)
            y = rng.normal(size=n)
            f = rng.normal(size=n)
            z = np.c_[(x - x.mean(0)) / x.std(0), np.ones(n)]
            k = np.linalg.lstsq(np.r_[z, np.sqrt(n) * np.eye(17)], np.r_[y - f, np.zeros(17)], rcond=None)[
                0
            ]
            corr = t.fit_correction(x, f, y)
            np.testing.assert_allclose(k, corr.theta, atol=1e-12)
            np.testing.assert_allclose(corr.apply(f, x), f + z @ k, atol=1e-12)

    def test_reproducible_seeds_and_source_states(self):
        rng = np.random.default_rng(42)
        grid = t.grid.compile_grid(torch.ones((1, 2, 24, 72), dtype=torch.bool))
        data = CellData(
            torch.from_numpy(rng.normal(size=(8, 3, 2, 24, 72)).astype("float32")),
            None,
            torch.arange(8) * 0.2,
            np.zeros(8, dtype=np.int64),
            None,
            None,
        )
        key = CellKey("C", 23, 12, 42)
        starts = t.fresh(key).state_dict()
        paired = t.fresh(CellKey("A", 23, 12, 42)).state_dict()
        other = t.fresh(CellKey("C", 23, 11, 42)).state_dict()
        self.assertTrue(
            all(torch.equal(v, paired[n]) for n, v in starts.items() if not n.startswith("second."))
        )
        self.assertFalse(torch.equal(starts["readout.weight"], other["readout.weight"]))
        stored = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                losses, n = t.source_training(data, grid, key, folder)
                self.assertEqual(n, 4)
                self.assertTrue(np.isfinite(losses).all())
                self.assertEqual({q.name for q in folder.iterdir()}, {"pre01.pt", "pre04.pt"})
                z = t.cell.load_state(folder / "pre04.pt")
                self.assertFalse(torch.equal(z["readout.weight"], starts["readout.weight"]))
                stored.append(z)
        self.assertTrue(all(torch.equal(z, stored[1][name]) for name, z in stored[0].items()))

    def test_inner_receipt_tampering_and_resume(self):
        key = CellKey("A", 2, 1, 42)
        ph = "a" * 64
        arrays = dict(
            truth=np.ones(65),
            base=np.zeros((2, 65)),
            features=np.zeros((2, 65, 16)),
            center=np.zeros((2, 16)),
            scale=np.zeros((2, 16)),
            fit_pred=np.zeros((2, 2, 50)),
            pred=np.zeros((2, 2, 15)),
            theta=np.zeros((2, 17)),
        )
        arrays["theta"][:, 16] = 0.5
        arrays["fit_pred"][:, 1] = arrays["pred"][:, 1] = 0.5

        def save(_data, _grid, _key, folder):
            for k in c.INNER_NAMES[:2]:
                (folder / k).write_bytes(k.encode())
            return np.ones(4), 368

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(t.cell, "extract_cell", return_value=range(2919)),
            patch.object(t, "source_training", side_effect=save),
            patch.object(t, "inner_features", return_value=arrays),
            patch.object(c, "protocol", return_value=({}, ph)),
        ):
            root = Path(d)
            args = (root, ph, None, None, None, None, key)
            self.assertTrue(t.train_one(*args))
            self.assertFalse(t.train_one(*args, resume=True))
            path = c.cell(root, "develop", key)
            h = c.base.digest(path / "done.json")
            with self.assertRaises(FileExistsError):
                t.train_one(*args)
            (path / "pre01.pt").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                c.inner_receipt(root, key, ph, h)
            self.assertTrue(t.train_one(*args, resume=True))
            self.assertEqual(len(list(path.parent.glob(".42.failed.*"))), 1)
            (root / "selection.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                t.train_one(*args)


if __name__ == "__main__":
    unittest.main()
