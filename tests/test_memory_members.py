"""Synthetic old-trainer replay, resume and ensemble freeze checks."""

from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
    from torch import nn
except ImportError:  # optional dependencies
    np = torch = nn = None

from ocean import train as ot
from scripts import memory_members as mm


if torch is not None:
    class _Net(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.variant = 1. if model == "B" else -1.
            self.drop = nn.Dropout(0.25)
            self.output = nn.Linear(4, 22)
            self.register_buffer("zero", torch.tensor(-0.))

        def forward(self, x, month, wet):
            features = torch.stack((x[:, 0, 0, 0, 0], x[:, 1, 1, 1, 1],
                                    x[:, 2, 0, 2, 2], month * 0.1), dim=1)
            return self.output(self.drop(features * self.variant))


def _builder(model, months=3):
    assert months == 3
    return _Net(model)


class _Data:
    """Tiny archives and issue tables that exercise real shuffled tail batches."""
    def __init__(self):
        self.archives = {}
        self.loaded = []
        self.batches = []
        self.splits = []
        for i, name in enumerate(("CMIP5", "SODA")):
            rng = np.random.default_rng(i + 71)
            self.archives[name] = SimpleNamespace(
                name=name, fields=rng.normal(size=(1, 1, 2, 24, 72)).astype(np.float32),
                labels=rng.normal(size=(1, 2, 12)).astype(np.float32),
                wet=np.ones((1, 2, 24, 72), dtype=bool),
                lat=np.arange(24, dtype=np.float32), lon=np.arange(72, dtype=np.float32))

    def load_archive(self, data, name):
        if name not in self.archives:
            raise AssertionError(f"Unexpected archive read: {name}")
        self.loaded.append(name)
        return self.archives[name]

    def make_issues(self, archive, first, stop, months=3):
        assert months == 3
        self.splits.append((archive.name, first, stop))
        counts = {("CMIP5", 2, 141): 35, ("SODA", 2, 72): 33,
                  ("SODA", 77, 100): 11, ("SODA", 2, 100): 39}
        n = counts[(archive.name, first, stop)]
        y = np.sin(np.arange(n * 22, dtype=np.float32).reshape(n, 22) / 31.)
        return SimpleNamespace(origin=np.arange(n), first=first, stop=stop, y=y)

    def batch(self, archive, issues, idx):
        self.batches.append((archive.name, issues.first, issues.stop, idx.copy()))
        n = len(idx)
        x = np.broadcast_to(archive.fields[0, 0], (n, 3, 2, 24, 72)).copy()
        x[:, 0, 0, 0, 0] = idx * 0.03
        wet = np.broadcast_to(archive.wet[0], (n, 2, 24, 72)).copy()
        valid = np.ones((n, 22), dtype=bool)
        valid[:, ::7] = False
        return x, idx % 12, wet, issues.y[idx], valid

    def cube(self, issues, values):
        # Required by the original development runner for this synthetic old fixture.
        return np.full((issues.stop - issues.first, 12, 22), values.mean(), dtype=np.float32)


def _old_fixture(root):
    """Run the unmodified old trainer on synthetic data, then retain selected files only."""
    dm = _Data()
    legacy, combined = ot.code_source_digests()
    prior = {"models": ["A", "B", "C", "Hu"], "primary": "B", "static_required": False,
             "seeds": list(mm.ORIGINAL_SEEDS)}
    choices = {model: {"epoch": 4, "step": 72, "rmse": 0.5} for model in prior["models"]}
    data = None
    dev_receipts = {}
    # Shorten the synthetic fixture's *unselected* old work. Epoch 4 is reached by
    # the actual original development runner; the refit uses its full 72 updates.
    fast = ot.TrainConfig(pre_epochs=4, pre_checkpoints=(4,), ft_steps=(0,))
    for model in mm.MODELS:
        for seed in mm.ORIGINAL_SEEDS:
            done = ot.run_develop(model, seed, root, root, threads=1, config=fast,
                                  data_module=dm, model_builder=_builder)
            directory = root / "dev" / model / str(seed)
            done["config"] = ot.TrainConfig().to_dict()
            ot._atomic_write_json(directory / "done.json", done)
            for name in ("done.json", "pre04.pt", "dev.npz"):
                path = directory / name
                dev_receipts[path.relative_to(root).as_posix()] = ot.sha256_file(path)
            data = done["data_digest"]
    selection = dict(prior, chosen=choices,
                     digests={"code": legacy, "code_digest": combined, "data": data, "dev": dev_receipts})
    ot._atomic_write_json(root / "selection.json", selection)
    selection_sha = ot.sha256_file(root / "selection.json")
    refs = {}
    for model in mm.MODELS:
        refs[model] = {}
        for seed in mm.ORIGINAL_SEEDS:
            done = ot.run_refit(model, seed, root, root, threads=1, data_module=dm, model_builder=_builder)
            done_path = root / "refit" / model / str(seed) / "done.json"
            model_path = done_path.parent / "model.pt"
            refs[model][str(seed)] = {
                "epoch": done["epoch"], "step": done["step"],
                "model_path": model_path.relative_to(root).as_posix(), "model_sha256": done["sha256"],
                "done_path": done_path.relative_to(root).as_posix(), "done_sha256": ot.sha256_file(done_path),
                "selection_sha256": selection_sha, "dev_done_sha256": done["dev_done_sha256"],
                "dev_npz_sha256": done["dev_npz_sha256"], "pre_sha256": done["pre_sha256"],
            }
            # No historical forecasts are present during any new fit or freeze.
            (root / "dev" / model / str(seed) / "dev.npz").unlink()
    ot._atomic_write_json(root / "freeze.json", dict(prior, version=1, chosen=choices, refit=refs,
                                                   code=legacy, selection={"path": "selection.json",
                                                                           "sha256": selection_sha}))


@unittest.skipUnless(np is not None and torch is not None, "requires NumPy and torch")
class MemoryMembersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        cls.old = cls.base / "old"
        with redirect_stdout(io.StringIO()):
            _old_fixture(cls.old)
        cls.old_snapshot = cls._snapshot(cls.old)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @staticmethod
    def _snapshot(root):
        return {p.relative_to(root).as_posix(): ot.sha256_file(p)
                for p in root.rglob("*") if p.is_file()}

    def tearDown(self):
        self.assertEqual(self._snapshot(self.old), self.old_snapshot)

    def fit(self, root, model, seed, **options):
        with redirect_stdout(io.StringIO()):
            return mm.fit(root, self.old, root, model, seed, threads=1,
                          data_module=options.pop("data_module", _Data()),
                          model_builder=options.pop("model_builder", _builder), **options)

    def test_seed42_matches_original_trainers_with_tail_batches(self):
        root = self.base / "control"
        for model in mm.MODELS:
            dm = _Data()
            done = self.fit(root, model, 42, data_module=dm)
            self.assertEqual(dm.loaded, ["CMIP5", "SODA"])
            self.assertEqual(dm.splits, [("CMIP5", 2, 141), ("SODA", 2, 100),
                                         ("SODA", 2, 72), ("SODA", 77, 100)])
            sizes = [len(batch) for name, _, _, batch in dm.batches if name == "CMIP5"]
            self.assertEqual(sizes, [32, 3] * 4)
            soda = [len(batch) for name, _, _, batch in dm.batches if name == "SODA"]
            self.assertEqual(soda, [32, 7] * 36)
            self.assertEqual(done["epoch"], 4)
            self.assertEqual(done["step"], 72)
            directory = root / "members" / "fit" / model / "42"
            mm._assert_bitwise_equal(directory / "pre04.pt", self.old / "dev" / model / "42" / "pre04.pt")
            mm._assert_bitwise_equal(directory / "model.pt", self.old / "refit" / model / "42" / "model.pt")
            before = self._snapshot(directory)
            with self.assertRaisesRegex(ValueError, "cannot be overwritten"):
                self.fit(root, model, 42, resume=True)
            self.assertEqual(before, self._snapshot(directory))

    def test_replay_rejects_pretraining_and_refit_mismatches(self):
        def wrong_pre_builder(model, months=3):
            net = _builder(model, months)
            with torch.no_grad():
                net.output.bias[0] += 1.
            return net

        calls = []
        def wrong_refit_builder(model, months=3):
            net = _builder(model, months)
            calls.append(model)
            if len(calls) == 2:
                net.drop.p = 0.7
            return net

        for label, builder in (("pre", wrong_pre_builder), ("refit", wrong_refit_builder)):
            root = self.base / f"wrong-{label}"
            with self.assertRaisesRegex(ValueError, "BITWISE MISMATCH"):
                self.fit(root, "B", 42, model_builder=builder)
            directory = root / "members" / "fit" / "B" / "42"
            self.assertFalse((directory / "done.json").exists())
            self.assertTrue((directory / "failed.json").is_file())
            self.assertTrue((directory / "pre04.pt").is_file())
            self.assertEqual((directory / "model.pt").exists(), label == "refit")

    def test_bitwise_check_distinguishes_signed_zero(self):
        a, b = self.base / "plus.pt", self.base / "minus.pt"
        torch.save({"x": torch.tensor(0.)}, a)
        torch.save({"x": torch.tensor(-0.)}, b)
        with self.assertRaisesRegex(ValueError, "BITWISE MISMATCH"):
            mm._assert_bitwise_equal(a, b)

    def test_resume_matches_uninterrupted_and_preserves_failure(self):
        root, clean = self.base / "interrupted", self.base / "uninterrupted"
        with self.assertRaises(ot.ResumeStop):
            self.fit(root, "C", 47, stop_after_epoch=2)
        out = root / "members" / "fit" / "C" / "47"
        self.assertTrue((out / "resume-02.json").is_file())
        self.assertFalse((out / "done.json").exists())
        # Simulate a write interrupted between weight checkpoint and its receipt.
        orphan = out / "resume-03.pt"
        orphan.write_bytes(b"incomplete")
        self.fit(root, "C", 47, resume=True)
        self.fit(clean, "C", 47)
        other = clean / "members" / "fit" / "C" / "47"
        self.assertTrue((out / "failed.json").is_file())
        self.assertEqual(next(out.glob("interrupted-*/resume-03.pt")).read_bytes(), b"incomplete")
        for filename in ("pre04.pt", "model.pt"):
            mm._assert_bitwise_equal(out / filename, other / filename)

    def test_data_digest_and_resume_tampering_rejected(self):
        root = self.base / "changed-data"
        dm = _Data()
        dm.archives["SODA"].fields[0, 0, 0, 0, 0] += 1.
        with self.assertRaisesRegex(ValueError, "Current CMIP5/SODA data fingerprints"):
            self.fit(root, "B", 48, data_module=dm)
        root = self.base / "bad-resume"
        with self.assertRaises(ot.ResumeStop):
            self.fit(root, "B", 48, stop_after_epoch=1)
        directory = root / "members" / "fit" / "B" / "48"
        with (directory / "resume-01.pt").open("ab") as fh:
            fh.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.fit(root, "B", 48, resume=True)
        self.assertFalse((directory / "done.json").exists())

    def test_freeze_requires_all_members_and_excludes_replayed_seed(self):
        root = self.base / "freezing"
        for model in mm.MODELS:
            done = self.fit(root, model, 42)
            model_dir = root / "members" / "fit" / model
            control = model_dir / "42"
            # Alternate serialization of the same tensors gives a distinct file SHA.
            weights = mm._state(control / "model.pt")
            torch.save(weights, control / "model.pt")
            done["model_sha256"] = ot.sha256_file(control / "model.pt")
            ot._atomic_write_json(control / "done.json", done)
            for seed in range(47, 82):
                if model == "C" and seed == 81:
                    continue
                self._fake_completed_fit(model_dir, seed, control, done)
        with self.assertRaisesRegex(ValueError, "fit seed list"):
            mm.freeze(root, self.old)
        self.assertFalse((root / "members" / "freeze.json").exists())
        self._fake_completed_fit(model_dir, 81, control, done)
        manifest = mm.freeze(root, self.old)
        self.assertEqual(manifest["seeds"], list(range(42, 82)))
        self.assertEqual(manifest["models"], ["B", "C"])
        for model in mm.MODELS:
            self.assertEqual(len(manifest["weights"][model]), 40)
            old42 = ot.sha256_file(self.old / "refit" / model / "42" / "model.pt")
            self.assertEqual(manifest["weights"][model]["42"], old42)
            self.assertNotEqual(manifest["replay42"][model]["model_sha256"], old42)
            for seed in mm.ORIGINAL_SEEDS:
                self.assertEqual(manifest["weights"][model][str(seed)],
                                 ot.sha256_file(self.old / "refit" / model / str(seed) / "model.pt"))
        before = self._snapshot(root)
        self.assertEqual(manifest, mm.verify_freeze(root, self.old))
        self.assertEqual(before, self._snapshot(root))
        with self.assertRaisesRegex(ValueError, "Freeze already exists"):
            mm.freeze(root, self.old)
        # A damaged selected old weight or newly fitted weight must invalidate the frozen receipt.
        old_copy = self.base / "copied-old"
        shutil.copytree(self.old, old_copy)
        with (old_copy / "refit" / "B" / "43" / "model.pt").open("ab") as fh:
            fh.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            mm.verify_freeze(root, old_copy)
        with (root / "members" / "fit" / "C" / "81" / "model.pt").open("ab") as fh:
            fh.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            mm.verify_freeze(root, self.old)

    @staticmethod
    def _fake_completed_fit(model_dir, seed, control, done):
        """Synthetic receipt fixture; the freeze test targets membership and file integrity."""
        directory = model_dir / str(seed)
        directory.mkdir()
        record = deepcopy(done)
        record["seed"] = seed
        shutil.copyfile(control / "pre04.pt", directory / "pre04.pt")
        weights = mm._state(control / "model.pt")
        weights["output.bias"][0] += seed
        torch.save(weights, directory / "model.pt")
        record["model_sha256"] = ot.sha256_file(directory / "model.pt")
        ot._atomic_write_json(directory / "done.json", record)


if __name__ == "__main__":
    unittest.main()
