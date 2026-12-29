import hashlib
import importlib.util
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

from validation import check_shift_fit as review


NUMERIC = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch", "scipy"))
if NUMERIC:
    import numpy as np
    import torch


class FitContractTests(unittest.TestCase):
    def test_registered_grid(self):
        self.assertEqual(len(review.index_keys()), 5040)
        self.assertEqual(
            sum(len(review.ARMS[g]) * len(review.PRE) * len(tuple(review.tasks(g))) for g in review.ARMS),
            32400,
        )

    def test_control_failure_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            design = "d" * 64
            checks = []
            for copy in (0, 1):
                directory = root / "checks" / str(copy)
                files = {}
                for model in review.MODELS:
                    (directory / model).mkdir(parents=True)
                    for epoch in review.PRE:
                        relative = f"{model}/pre{epoch:02d}.pt"
                        payload = relative.encode()
                        (directory / relative).write_bytes(payload)
                        files[relative] = hashlib.sha256(payload).hexdigest()
                (directory / ".A.failed.123456").mkdir()
                checks.append(
                    review.old.write_seal(root, f"check_{copy}", dict(design=design, files=files))
                )
            self.assertEqual(review.control_seals(root, design), checks)
            (root / "checks" / "1" / "unexpected").mkdir()
            with self.assertRaises(ValueError):
                review.control_seals(root, design)


@unittest.skipUnless(NUMERIC, "NumPy, SciPy and Torch required")
class ShiftFitReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        review.old.configure_environment()
        review.raw.configure_threads()

    def test_fold_and_calendar(self):
        self.assertEqual(len(review.index_keys()), 5040)
        full, reduced = review.member_ids("main"), review.member_ids("members")
        self.assertEqual(len(full), 21)
        self.assertEqual(set(full) - set(reduced), {6, 13, 20})
        for lead in review.LEADS:
            for season in review.SEASONS:
                months = review.calendar(lead, season)
                self.assertEqual(months.shape, (139, 3))
                self.assertTrue(np.all(months[:, -1] % 12 == (season - lead) % 12))
        data = np.arange(21, dtype=np.float32)[:, None] * 2000 + np.arange(1716, dtype=np.float32)
        archive = SimpleNamespace(
            fields=np.broadcast_to(data[..., None, None, None], (21, 1716, 2, 24, 72)),
            labels=np.broadcast_to(np.arange(21, dtype=np.float32)[:, None, None], (21, 141, 12)),
            wet=np.ones((21, 2, 24, 72), bool),
        )
        x, _ = review.source_cells(archive, "members", 23, 1)
        self.assertEqual(x.shape, (18, 139, 3, 2, 24, 72))
        np.testing.assert_array_equal(
            x[..., 0, 0, 0], data[np.array(reduced)[:, None, None], review.calendar(23, 1)]
        )
        for group, steps in (("main", 92), ("members", 79)):
            members = review.member_ids(group)
            order = review.batch_order(("A", 13, 12, 42), members, 1)
            self.assertEqual(len(order), steps)
            self.assertEqual(len(torch.unique(torch.cat(order))), len(members) * 139)

    def test_independent_draw_replay(self):
        from ocean_cell.training import CellKey
        from ocean_shift import perturb

        task = ("B", 13, 12, 42)
        members = (1, 7, 17)
        draws = review.plans(task, members)
        expected = np.stack(
            [perturb.plan(CellKey(*task), ep, np.repeat(members, 139)) for ep in range(1, 5)]
        )
        np.testing.assert_array_equal(draws.reshape(4, -1, 2), expected)
        np.testing.assert_array_equal(review.plans(task, (7,))[:, 0], draws[:, 1])
        np.testing.assert_array_equal(review.plans(("C", *task[1:]), members), draws)
        for i, part in enumerate(review.blocks()):
            selected = draws[:, :, part]
            self.assertTrue(np.all((selected == -1) | (abs(selected - i) > 1)))

    def test_independent_perturbation_statistics(self):
        from ocean_cell.training import CellData, CellKey
        from ocean_shift import experiment, perturb

        task = ("A", 2, 1, 42)
        members = (3, 12)
        rng = np.random.default_rng(311)
        x = rng.normal(size=(2, 139, 3, 2, 24, 72)).astype(np.float32)
        wet = rng.random((2, 2, 24, 72)) > 0.1
        bank = review.templates(x, wet, review.calendar(2, 1))
        draws = review.plans(task, members)
        rms, active = review.input_statistics(x, wet, bank, draws)
        values = torch.from_numpy(x.reshape(-1, 3, 2, 24, 72))
        masks = torch.from_numpy(np.repeat(wet, 139, axis=0))
        original = perturb.templates(values, np.repeat(members, 139), masks)
        np.testing.assert_allclose(bank, original.numpy(), atol=1e-8, rtol=0)
        eq, flanks, outside = review.regions()
        np.testing.assert_array_equal(np.stack((eq, flanks, outside)), perturb.groups())
        self.assertEqual([int(mask.sum()) for mask in (eq, flanks, outside)], [99, 198, 1431])
        self.assertTrue(np.all(bank[..., eq] == 0))
        # Unit-temperature blocks make the taper coefficient directly observable.
        unit = review.templates(
            np.broadcast_to(np.float32(1), x.shape), np.ones_like(wet), review.calendar(2, 1)
        )
        for latitude in (-20, -15, -10, -5, 0, 5, 10, 15, 20):
            row = (latitude + 55) // 5
            coefficient = min(max((abs(latitude) - 5) / 10, 0), 1)
            self.assertTrue(np.all(unit[..., row, 24:57] == coefficient))
        self.assertEqual(rms.shape, (4, 2, 3))
        self.assertTrue(np.all(rms[..., 0] == 0))
        self.assertTrue(np.all(rms[..., 1:] > 0))
        sample = CellData(
            values,
            masks,
            torch.zeros(len(values)),
            np.repeat(members, 139),
            np.tile(np.arange(2, 141), len(members)),
            np.tile(review.calendar(2, 1)[:, -1], len(members)),
        )
        spatial_masks = [torch.from_numpy(mask.ravel()) for mask in (eq, flanks, outside)]
        for epoch in range(4):
            draw = perturb.plan(CellKey(*task), epoch + 1, np.repeat(members, 139))
            changed, measured = experiment.perturbation(sample, original, draw)
            self.assertTrue(
                torch.equal(
                    changed.x.flatten(-2)[..., spatial_masks[0]], values.flatten(-2)[..., spatial_masks[0]]
                )
            )
            delta = (changed.x[:, 0] - values[:, 0]).flatten(2)
            expected = np.stack(
                [
                    ((delta[..., mask].double() ** 2).sum((0, 2)) / masks.flatten(2)[..., mask].sum((0, 2)))
                    .sqrt()
                    .numpy()
                    for mask in spatial_masks
                ],
                axis=1,
            )
            np.testing.assert_allclose(rms[epoch], expected, atol=1e-8, rtol=0)
            np.testing.assert_allclose(rms[epoch], measured, atol=1e-8, rtol=0)
            self.assertEqual(active[epoch], (draw[:, 0] >= 0).sum())

    def test_initial_weights_and_separation(self):
        from ocean_cell.training import CellKey
        from ocean_geo.grid import compile_grid
        from ocean_rank.model import expanded
        from ocean_shift import model

        torch.manual_seed(17)
        x = torch.randn(3, 3, 2, 24, 72)
        g = compile_grid(torch.rand(3, 2, 24, 72) > 0.15)
        for name in review.MODELS:
            task = name, 13, 12, 42
            net = review.initial_network(task)
            original = expanded(CellKey(*task), 4).eval()
            self.assertEqual(
                review.rank_inner.initial_digest(net), review.rank_inner.initial_digest(original)
            )
            with torch.no_grad():
                for separate in (False, True):
                    expected = model.predict(original, x, g, separate).numpy()
                    np.testing.assert_allclose(
                        review.forward(net, x, g, separate), expected, atol=1e-6, rtol=0
                    )

    def test_receipt_and_statistics_tamper(self):
        task = ("A", 2, 1, 42)
        tag = review.raw.identity(task)
        group = "main"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / group / "dev" / tag
            folder.mkdir(parents=True)
            fake = io.BytesIO()
            rms = np.ones((4, 2, 3))
            rms[..., 0] = 0
            np.savez(
                fake,
                train_mse=np.ones((3, 4)),
                input_rms=rms,
                active=np.ones(4),
                initial_rms=np.ones(1),
            )
            files = {
                "summary.npz": fake.getvalue(),
                **{f"{a}{e}.pt": b"weights" for a in review.ARMS[group] for e in review.PRE},
            }
            for name, content in files.items():
                (folder / name).write_bytes(content)
            design = "d" * 64
            receipt = dict(
                version=1,
                design=design,
                id=tag,
                group=group,
                arms=list(review.ARMS[group]),
                params=3121,
                samples=2919,
                updates=368,
                initial="a" * 64,
                draws="b" * 64,
                files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
            )
            content = json.dumps(receipt).encode()
            (folder / "done.json").write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()
            self.assertEqual(review.read_fit(root, group, task, design, sha)[1], receipt)
            with self.assertRaises(ValueError):
                review.read_fit(root, group, task, "c" * 64, sha)
            rms[..., 0] = 1e-12
            fake = io.BytesIO()
            np.savez(
                fake, train_mse=np.ones((3, 4)), input_rms=rms, active=np.ones(4), initial_rms=np.ones(1)
            )
            (folder / "summary.npz").write_bytes(fake.getvalue())
            receipt["files"]["summary.npz"] = hashlib.sha256(fake.getvalue()).hexdigest()
            content = json.dumps(receipt).encode()
            (folder / "done.json").write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()
            with self.assertRaisesRegex(ValueError, "equatorial RMS"):
                review.read_fit(root, group, task, design, sha)
            (folder / "summary.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                review.read_fit(root, group, task, design, sha)


if __name__ == "__main__":
    unittest.main()
