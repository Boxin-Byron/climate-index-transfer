"""Audit the causal data boundary, the shared state start and a real optimization step."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch
import unittest

if all(importlib.util.find_spec(v) for v in ("numpy", "torch", "scipy")):
    import torch
    import numpy as np
    from ocean_geo.grid import compile_grid
    from ocean_state import training as tr
    from validation import state_reference as independent
else:
    tr = None


@unittest.skipIf(tr is None, "Requires the modeling environment")
class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tr.old.configure()
        rng = np.random.default_rng(92)
        source = SimpleNamespace(
            lat=np.arange(-55, 65, 5),
            lon=np.arange(0, 360, 5),
            fields=rng.normal(size=(3, 228, 2, 24, 72)).astype(np.float32),
            wet=rng.uniform(size=(3, 2, 24, 72)) > 0.15,
            labels=rng.standard_normal((3, 17, 12), dtype=np.float32),
        )
        cls.src = source
        cls.g = compile_grid(torch.from_numpy(source.wet))

    def test_early_history_and_independent_projection(self):
        args = (self.src, (2, 0), (11, 17), 23, 1)
        z = tr.samples.extract(args[0], self.g, *args[1:])
        independent_z = independent.fields(*args)
        for k in ("member", "x", "background", "raw", "relative", "coords"):
            np.testing.assert_allclose(getattr(z, k).numpy(), getattr(independent_z, k), atol=1e-6, rtol=0)
        np.testing.assert_array_equal(z.y.numpy(), independent_z.truth)
        beta = tr.samples.ridge(z)
        np.testing.assert_allclose(
            beta, independent.ridge(independent_z.coords, independent_z.truth), atol=1e-9
        )
        changed = SimpleNamespace(**vars(self.src))
        changed.fields = self.src.fields.copy()
        changed.fields[1] = np.nan
        changed.fields[:, 135:] += 100.0
        a = tr.samples.extract(changed, self.g, (2, 0), (11, 12), 23, 1)
        for name in ("x", "coords", "raw", "relative", "background"):
            torch.testing.assert_close(getattr(z, name)[::6], getattr(a, name), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            tr.samples.extract(self.src, self.g, (2, 0), (10, 12), 2, 12)

    def test_optimization_and_receipt(self):
        key = tr.cells.CellKey("A", 13, 12, 42)
        with patch.dict(tr.samples.RUNS, main=((0, 1, 2), (11, 17))), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = tr.training_set(self.src, self.g, "main", key)
            obs, p, stats = pack
            h = "b" * 64
            d = tr.path(root, "main", key)
            d.mkdir(parents=True)
            tr.train_one(d, "main", key, h, pack, self.g)
            receipt, sha, z = tr.receipt(root, "main", key, h)
            self.assertEqual(z["loss"].shape, (5, 4))
            task = (key.model, key.lead, key.season, key.seed)
            for arm in tr.ARMS:
                first = independent.initial(task, arm)
                self.assertEqual(tr.rank.signature(first), receipt["initial"][arm])
                file = arm + "1.pt"
                net, _ = independent.load(task, arm, d / file, receipt["files"][file])
                x = tr.samples.inputs(obs, arm)
                q = independent.forward(net, arm, x.numpy(), obs.coords.numpy(), self.g, obs.member.numpy())
                self.assertEqual(q.shape, (3, len(obs)))
                self.assertTrue(np.isfinite(q).all())
                if arm == "R":
                    # Loading the same initial R4 into the established geographic optimizer must match.
                    replay = tr.create(key, arm)
                    opt = torch.optim.AdamW(replay.parameters(), lr=0.003, weight_decay=0.01)
                    legacy = tr.cells.CellData(obs.x, None, obs.y, obs.member.numpy(), None, None)
                    mse, count = tr.old.epoch_step(replay, opt, legacy, self.g, key, 1)
                    self.assertEqual(count, 1)
                    self.assertEqual(mse, z["loss"][0, 0])
                    self.assertEqual(tr.rank.signature(replay), tr.rank.signature(net))
            with (d / "U4.pt").open("ab") as fd:
                fd.write(b"x")
            with self.assertRaises(ValueError):
                tr.receipt(root, "main", key, h, sha)

    def test_budget(self):
        self.assertEqual(sum(len(list(tr.tasks(g))) for g in tr.GROUPS), 9000)
        self.assertEqual(sum(len(tr.arms(g)) * len(list(tr.tasks(g))) for g in tr.GROUPS), 29160)
        self.assertEqual(set(tr.samples.INNER) ^ set(tr.samples.CAL), set(tr.probe.TRAIN))
        self.assertFalse(set(tr.probe.HOLD) & set(tr.probe.TRAIN))
        hist = tr.probe.calendar(23, 1, tr.samples.LATE).min() - 134
        last = 24 + 12 * (tr.probe.EARLY[1] - 1) + 13
        self.assertEqual(int(hist - last - 1), 22)
