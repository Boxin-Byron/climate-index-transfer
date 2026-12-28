"""Independent cell training, transfer and resume tests using synthetic archives."""

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    from scipy.io import netcdf_file
except ImportError:
    np = torch = None

from ocean_cell import training as t
from ocean_cell import contract as c


if torch is not None:
    from ocean.data import Archive

    class ToyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Linear(2, 4)
            self.dropout = torch.nn.Dropout(p=0.2)
            self.head = torch.nn.Linear(4, 1)

        def forward(self, x, wet):
            result = self.body(x[:, -1, :, 0, 0])
            return self.head(self.dropout(torch.tanh(result)))[:, 0]


def archive(name, members, rows, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.5, (members, 12 * rows + 24, 2, 24, 72)).astype(np.float32)
    y = rng.normal(0, 0.5, (members, rows, 12)).astype(np.float32)
    wet = np.ones((members, 2, 24, 72), dtype=bool)
    return Archive(name, x, y, wet, np.arange(24, dtype=np.float32), np.arange(72, dtype=np.float32))


def build(_):
    return ToyNet()


def readout(net):
    return net.head.parameters()


@unittest.skipIf(torch is None, "Synthetic training requires NumPy, SciPy and Torch")
class CellTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.configure_cpu(1)
        torch.use_deterministic_algorithms(True)

    def test_temporal_indexing_and_label_isolation(self):
        data = archive("CMIP5", 2, 5, 19)
        key = t.CellKey("A", 23, 1, 42)
        cell = t.extract_cell(data, (2, 5), key)
        np.testing.assert_array_equal(cell.member, [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(cell.row, [2, 3, 4, 2, 3, 4])
        np.testing.assert_array_equal(cell.origin, [26, 38, 50, 26, 38, 50])
        for i, (member, row, origin) in enumerate(zip(cell.member, cell.row, cell.origin)):
            np.testing.assert_array_equal(cell.x[i].numpy(), data.fields[member, origin - 2 : origin + 1])
            self.assertEqual(cell.y[i].item(), data.labels[member, row, 0].item())
        adjacent = t.extract_cell(data, (2, 5), t.CellKey("A", 23, 2, 42))
        np.testing.assert_array_equal(adjacent.origin, cell.origin + 1)
        data.labels[:, :, 1] += 10
        isolated = t.extract_cell(data, (2, 5), key)
        np.testing.assert_array_equal(isolated.y.numpy(), cell.y.numpy())
        shortest = t.extract_cell(data, (2, 5), t.CellKey("C", 2, 12, 42))
        np.testing.assert_array_equal(shortest.origin, [58, 70, 82, 58, 70, 82])

    def test_paired_seeds_and_balanced_batches(self):
        first = t.CellKey("A", 4, 2, 43)
        paired = t.CellKey("C", 4, 2, 43)
        adjacent = t.CellKey("A", 4, 3, 43)
        other_seed = t.CellKey("A", 4, 2, 44)
        seed = first.random_seed("transfer", 1, "order")
        self.assertEqual(seed, paired.random_seed("transfer", 1, "order"))
        self.assertNotEqual(seed, adjacent.random_seed("transfer", 1, "order"))
        self.assertNotEqual(seed, other_seed.random_seed("transfer", 1, "order"))
        batches = t.batch_indices(70, 32, seed)
        self.assertEqual([len(b) for b in batches], [24, 23, 23])
        np.testing.assert_array_equal(torch.cat(batches).sort().values.numpy(), np.arange(70))
        repeat = t.batch_indices(70, 32, seed)
        self.assertTrue(torch.equal(torch.cat(batches), torch.cat(repeat)))
        a, b, d = (t.fresh_model(key, build) for key in (first, paired, adjacent))
        self.assertTrue(torch.equal(a.head.weight, b.head.weight))
        self.assertFalse(torch.equal(a.head.weight, d.head.weight))

    def test_prediction_shape_and_finite_checks(self):
        source = archive("SODA", 1, 4, 9)
        cell = t.extract_cell(source, (2, 4), t.CellKey("B", 6, 3, 42))
        net = build("B")
        with patch.object(net, "forward", return_value=torch.ones((2, 1))):
            with self.assertRaisesRegex(ValueError, "scalar prediction"):
                t.predict(net, cell, 4)
        with patch.object(net, "forward", return_value=torch.full((2,), float("nan"))):
            with self.assertRaises(FloatingPointError):
                t.predict(net, cell, 4)
        source.labels[0, 2, 2] = np.nan
        with self.assertRaises(ValueError):
            t.extract_cell(source, (2, 4), t.CellKey("B", 6, 3, 42))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.key = t.CellKey("A", 5, 3, 42)
        self.sha = "a" * 64
        self.cfg = dict(
            pre_epochs=[1, 2],
            ft_epochs=[0, 1, 2],
            batch_pre=4,
            batch_ft=3,
            lr_pre=0.001,
            lr_head=0.0003,
            lr_body=0.000075,
            weight_decay=0.01,
            clip=1.0,
        )
        splits = dict(CMIP5=[2, 6], fit=[2, 5], validation=[6, 29], refit=[2, 29])
        self.doc = dict(config=self.cfg, threads=1, params={"A": c.param_count(build("A"))}, splits=splits)
        self.cmip = archive("CMIP5", 2, 6, 3)
        self.soda = archive("SODA", 1, 29, 4)
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, bounds in (
            ("CMIP5_RANGE", (2, 6)),
            ("SODA_FIT_RANGE", (2, 5)),
            ("SODA_VAL_RANGE", (6, 29)),
            ("SODA_REFIT_RANGE", (2, 29)),
        ):
            stack.enter_context(patch.object(t, name, bounds))
        stack.enter_context(patch.object(c, "read_protocol", return_value=(self.doc, self.sha)))

    def develop(self, root, soda=None, resume=False, builder=build):
        if soda is None:
            soda = self.soda
        return t.train_development_cell(
            root,
            self.doc,
            self.sha,
            self.key,
            self.cmip,
            soda,
            resume=resume,
            builder=builder,
            readout_parameters=readout,
        )

    def path(self, root, stage="develop"):
        return c.cell_dir(root, stage, self.key.model, self.key.lead, self.key.season, self.key.seed)

    def test_validation_labels_do_not_change_training(self):
        clean, changed = self.root / "clean", self.root / "changed"
        self.develop(clean)
        corrupted_labels = copy.deepcopy(self.soda)
        corrupted_labels.labels[:, 6:29, self.key.season - 1] += 10.0
        corrupted_labels.labels[:, :, self.key.season] -= 10.0
        self.develop(changed, corrupted_labels)
        with (
            np.load(self.path(clean) / "dev.npz") as original,
            np.load(self.path(changed) / "dev.npz") as perturbed,
        ):
            self.assertEqual(set(original.files), {"pred", "truth", "fit_rmse", "val_rmse", "cmip_mse"})
            self.assertEqual(original["pred"].shape, (2, 3, 23))
            for k in ("pred", "fit_rmse", "cmip_mse"):
                np.testing.assert_array_equal(original[k], perturbed[k])
            self.assertFalse(np.array_equal(original["truth"], perturbed["truth"]))
            self.assertFalse(np.array_equal(original["val_rmse"], perturbed["val_rmse"]))
            np.testing.assert_allclose(
                original["val_rmse"], np.sqrt(np.mean((original["pred"] - original["truth"]) ** 2, axis=2))
            )
        for epoch in self.cfg["pre_epochs"]:
            first = t.load_state(self.path(clean) / f"pre{epoch:02d}.pt")
            second = t.load_state(self.path(changed) / f"pre{epoch:02d}.pt")
            self.assertTrue(all(torch.equal(first[k], second[k]) for k in first))

    def test_resume_skips_valid_and_rebuilds_damaged_cells(self):
        done = self.develop(self.root)
        path = self.path(self.root)
        receipt = (path / "done.json").read_bytes()

        def should_not_build(_):
            self.fail("A verified completed cell was retrained")

        self.assertEqual(done, self.develop(self.root, resume=True, builder=should_not_build))
        self.assertEqual(receipt, (path / "done.json").read_bytes())
        with self.assertRaises(FileExistsError):
            self.develop(self.root)
        raw = (path / "dev.npz").read_bytes()
        (path / "dev.npz").write_bytes(b"damaged")
        resumed = self.develop(self.root, resume=True)
        self.assertEqual(done["artifacts"], resumed["artifacts"])
        self.assertEqual(raw, (path / "dev.npz").read_bytes())
        failed = list(path.parent.glob(".42.failed.*"))
        self.assertEqual(len(failed), 1)
        self.assertEqual((failed[0] / "dev.npz").read_bytes(), b"damaged")

    def test_failed_attempt_is_preserved(self):
        def broken(_):
            raise RuntimeError("synthetic interruption")

        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            self.develop(self.root, builder=broken)
        path = self.path(self.root)
        working = path.with_name(".42.work")
        self.assertFalse(path.exists())
        self.assertTrue((working / "failure.json").is_file())
        with self.assertRaises(FileExistsError):
            self.develop(self.root)
        self.develop(self.root, resume=True)
        self.assertTrue((path / "done.json").is_file())
        self.assertEqual(len(list(path.parent.glob(".*.failed.*"))), 1)

    def test_active_cell_cannot_be_recovered_by_another_worker(self):
        path = self.path(self.root)
        with t._prepare_cell(path, True, lambda: None, self.root, "develop") as (work, _):
            with self.assertRaisesRegex(RuntimeError, "holds the cell lock"):
                self.develop(self.root, resume=True)
            self.assertTrue(work.is_dir())
        self.develop(self.root, resume=True)

    def test_signed_selection_protects_development_artifacts(self):
        self.develop(self.root)
        path = self.path(self.root)
        (self.root / "selection.json").write_text("{}")
        selection = {"development": {c.key("A", 5, 3, 42): c.digest(path / "done.json")}}
        with patch.object(c, "read_selection", return_value=(selection, "b" * 64)):
            self.develop(self.root, resume=True)
            receipt_path = path / "done.json"
            original_bytes = receipt_path.read_bytes()
            receipt = json.loads(original_bytes)
            receipt["elapsed_sec"] += 1
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "immutable"):
                self.develop(self.root, resume=True)
            receipt_path.write_bytes(original_bytes)
            (path / "dev.npz").write_bytes(b"damaged after selection")
            with self.assertRaisesRegex(ValueError, "immutable"):
                self.develop(self.root, resume=True)
            self.assertEqual((path / "dev.npz").read_bytes(), b"damaged after selection")

    def test_refit_restarts_selected_pre_on_full_soda(self):
        dev = self.develop(self.root)
        dev_path = self.path(self.root)
        selected = {"pre_epoch": 2, "ft_epoch": 1}
        selection = {
            "chosen": {"A": selected},
            "development": {c.key("A", 5, 3, 42): c.digest(dev_path / "done.json")},
        }
        sel_sha = "b" * 64
        with patch.object(c, "read_selection", return_value=(selection, sel_sha)):
            done = t.train_refit_cell(
                self.root,
                self.doc,
                self.sha,
                selection,
                sel_sha,
                self.key,
                self.soda,
                builder=build,
                readout_parameters=readout,
            )
        self.assertEqual(done["pre_sha256"], dev["artifacts"]["pre02.pt"])
        self.assertEqual(done["ft_epoch"], selected["ft_epoch"])
        saved = t.load_state(self.path(self.root, "refit") / "model.pt")
        expected = t.fresh_model(self.key, build, t.load_state(dev_path / "pre02.pt"))
        optimizer = t.transfer_optimizer(expected, readout, self.cfg)
        full = t.extract_cell(self.soda, (2, 29), self.key)
        t.train_epoch(
            expected, optimizer, full, self.key, "transfer", 1, self.cfg["batch_ft"], self.cfg["clip"]
        )
        self.assertTrue(all(torch.equal(saved[k], v) for k, v in expected.state_dict().items()))

        path = self.path(self.root, "refit")
        for seal in ("freeze.json", "freeze.sha256"):
            marker = self.root / seal
            marker.write_text("partial or completed freeze")
            with self.assertRaisesRegex(ValueError, "Refit is closed"):
                t.train_refit_cell(
                    self.root,
                    self.doc,
                    self.sha,
                    selection,
                    sel_sha,
                    self.key,
                    self.soda,
                    resume=True,
                    builder=build,
                    readout_parameters=readout,
                )
            marker.unlink()

        model_path = path / "model.pt"
        model_path.write_bytes(b"damaged after freeze")
        (self.root / "freeze.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Refit is closed"):
            t.train_refit_cell(
                self.root,
                self.doc,
                self.sha,
                selection,
                sel_sha,
                self.key,
                self.soda,
                resume=True,
                builder=build,
                readout_parameters=readout,
            )
        self.assertEqual(model_path.read_bytes(), b"damaged after freeze")
        missing = t.CellKey("A", 5, 4, 42)
        with self.assertRaisesRegex(ValueError, "Refit is closed"):
            t.train_refit_cell(
                self.root,
                self.doc,
                self.sha,
                selection,
                sel_sha,
                missing,
                self.soda,
                resume=True,
                builder=build,
                readout_parameters=readout,
            )
        self.assertFalse(c.cell_dir(self.root, "refit", "A", 5, 4, 42).parent.exists())


if __name__ == "__main__":
    unittest.main()
