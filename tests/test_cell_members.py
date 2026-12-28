"""Synthetic tests of the locked 40-member supplement and exact seed-42 replay."""

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ocean_cell import contract as c, training as t
from scripts import cell_members as m

try:
    import numpy as np
    import torch
    from ocean.data import Archive
except ImportError:
    np = torch = None


if torch is not None:

    class ToyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Linear(2, 4)
            self.dropout = torch.nn.Dropout(0.2)
            self.head = torch.nn.Linear(4, 1)

        def forward(self, x, wet):
            return self.head(self.dropout(torch.tanh(self.body(x[:, -1, :, 0, 0]))))[:, 0]


def build(_):
    return ToyNet()


def readout(net):
    return net.head.parameters()


def source(name, members, rows, seed):
    rng = np.random.default_rng(seed)
    fields = rng.normal(size=(members, rows * 12 + 24, 2, 24, 72)).astype(np.float32)
    labels = rng.normal(size=(members, rows, 12)).astype(np.float32)
    wet = np.ones((members, 2, 24, 72), dtype=bool)
    return Archive(
        name, fields, labels, wet, np.arange(24, dtype=np.float32), np.arange(72, dtype=np.float32)
    )


class ScopeTests(unittest.TestCase):
    def test_member_universe_and_paired_random_seed(self):
        self.assertEqual(len(m.JOBS), 773)
        self.assertEqual(len(list(m.keys("A"))), 9240)
        self.assertEqual(len(list(m.keys("A", replay=True))), 36)
        with self.assertRaises(ValueError):
            m.MemberKey("A", 3, 1, 42)
        with self.assertRaises(ValueError):
            m.MemberKey("A", 2, 1, 46)
        key = m.MemberKey("A", 2, 1, 42)
        self.assertEqual(
            key.random_seed("pretrain", 2, "order"),
            t.CellKey("A", 2, 1, 42).random_seed("pretrain", 2, "order"),
        )
        self.assertNotEqual(
            key.random_seed("initialization"), m.MemberKey("A", 2, 1, 47).random_seed("initialization")
        )

    def test_sibling_only(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "original"
            root.mkdir()
            self.assertEqual(m.roots(root, base / "extra"), (root.resolve(), (base / "extra").resolve()))
            for out in (root, root / "extra", base / "elsewhere" / "extra"):
                with self.assertRaisesRegex(ValueError, "sibling"):
                    m.roots(root, out)

    def test_active_job_rejects_duplicate_job_and_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            with m.gate(out, (2, 47)):
                with self.assertRaisesRegex(RuntimeError, "holds"):
                    with m.gate(out, (2, 47)):
                        self.fail("duplicate job acquired lock")
                with self.assertRaisesRegex(RuntimeError, "holds"):
                    with m.gate(out):
                        self.fail("freeze acquired active training lock")
                with m.gate(out, (2, 48)):
                    pass
            with m.gate(out):
                pass


@unittest.skipIf(torch is None, "Synthetic training requires NumPy, SciPy and PyTorch")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.cpu(1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root, self.out = base / "original", base / "extra"
        self.root.mkdir()
        self.out.mkdir()
        self.psha, self.ssha = "a" * 64, "b" * 64
        self.cfg = dict(
            pre_epochs=[1, 2],
            ft_epochs=[0, 1],
            batch_pre=4,
            batch_ft=3,
            lr_pre=0.001,
            lr_head=0.0003,
            lr_body=0.000075,
            weight_decay=0.01,
            clip=1.0,
        )
        self.doc = dict(
            config=self.cfg,
            threads=1,
            params={"A": c.param_count(build("A"))},
            splits=dict(CMIP5=[2, 6], fit=[2, 5], validation=[5, 8], refit=[2, 8]),
        )
        self.cmip, self.soda = source("CMIP5", 2, 6, 4), source("SODA", 1, 8, 5)
        self.info = dict(
            primary="A",
            chosen=dict(pre_epoch=2, ft_epoch=1),
            params=self.doc["params"]["A"],
            protocol_sha256=self.psha,
            selection_sha256=self.ssha,
            threads=1,
            original_refits={},
        )
        self.sel = dict(chosen={"A": self.info["chosen"]}, development={})
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, bounds in (
            ("CMIP5_RANGE", (2, 6)),
            ("SODA_FIT_RANGE", (2, 5)),
            ("SODA_VAL_RANGE", (5, 8)),
            ("SODA_REFIT_RANGE", (2, 8)),
        ):
            stack.enter_context(patch.object(t, name, bounds))
        stack.enter_context(patch.object(c, "read_protocol", return_value=(self.doc, self.psha)))
        stack.enter_context(patch.object(c, "read_selection", return_value=(self.sel, self.ssha)))
        stack.enter_context(
            patch.object(
                m,
                "metadata",
                side_effect=lambda root: (
                    {k: v for k, v in self.info.items() if k != "original_refits"},
                    self.doc,
                    self.sel,
                ),
            )
        )
        stack.enter_context(patch("ocean_cell.models.build", side_effect=build))
        stack.enter_context(patch("ocean_cell.models.readout_parameters", side_effect=readout))

    def original(self):
        key = t.CellKey("A", 2, 1, 42)
        task = (key.model, key.lead, key.season, key.seed)
        t.train_development_cell(
            self.root,
            self.doc,
            self.psha,
            key,
            self.cmip,
            self.soda,
            builder=build,
            readout_parameters=readout,
        )
        path = c.cell_dir(self.root, "develop", *task)
        identity = c.key(*task)
        self.sel["development"][identity] = c.digest(path / "done.json")
        t.train_refit_cell(
            self.root,
            self.doc,
            self.psha,
            self.sel,
            self.ssha,
            key,
            self.soda,
            builder=build,
            readout_parameters=readout,
        )
        self.info["original_refits"][identity] = m.original_record(
            self.root, self.doc, self.sel, self.info, task
        )

    def train_one(self, key, resume=False):
        lock_sha = c.seal(self.out, "lock", self.info)
        return m.train_cell(
            self.root,
            self.out,
            self.info,
            lock_sha,
            self.doc,
            self.sel,
            key,
            self.cmip,
            self.soda,
            resume=resume,
        )

    def test_seed42_reproduces_production_pre_and_refit_bitwise(self):
        self.original()
        key = m.MemberKey("A", 2, 1, 42)
        self.train_one(key)
        record, _ = c.read_record(m.directory(self.out, key) / "done.json")
        expected = self.info["original_refits"][key.identity]
        for stage, name, digest in (
            ("develop", "pre02.pt", expected["pre_sha256"]),
            ("refit", "model.pt", expected["model_sha256"]),
        ):
            original = c.cell_dir(self.root, stage, "A", 2, 1, 42) / name
            replay = m.directory(self.out, key) / name
            self.assertEqual(m.state_bytes(t.load_state(original)), m.state_bytes(t.load_state(replay)))
            self.assertEqual(record["replay"][name]["original_sha256"], digest)
            self.assertEqual(record["replay"][name]["state_sha256"], record["state_sha256"][name])
        self.assertEqual(
            m.original_record(self.root, self.doc, self.sel, self.info, ("A", 2, 1, 42)), expected
        )

    def test_exact_comparison_distinguishes_signed_zero(self):
        positive = {"value": torch.tensor([0.0])}
        negative = {"value": torch.tensor([-0.0])}
        self.assertTrue(torch.equal(positive["value"], negative["value"]))
        self.assertNotEqual(m.state_bytes(positive), m.state_bytes(negative))
        self.assertNotEqual(m.state_signature(positive), m.state_signature(negative))

    def test_extra_seed_resumes_and_quarantines_damage(self):
        key = m.MemberKey("A", 2, 1, 47)
        before = self.train_one(key)
        path = m.directory(self.out, key)
        record, _ = c.read_record(path / "done.json")
        self.assertIsNone(record["replay"])
        self.assertEqual(record["pre_epoch"], 2)
        self.assertEqual(record["ft_epoch"], 1)
        with patch.object(t, "fresh_model", side_effect=AssertionError("Retrained completed cell")):
            self.assertEqual(self.train_one(key, resume=True), before)
        (path / "model.pt").write_bytes(b"damaged")
        after = self.train_one(key, resume=True)
        self.assertEqual(before["model_state_sha256"], after["model_state_sha256"])
        self.assertEqual(before["pre_sha256"], after["pre_sha256"])
        archived = list(path.parent.glob(".47.failed.*"))
        self.assertEqual(len(archived), 1)
        self.assertEqual((archived[0] / "model.pt").read_bytes(), b"damaged")

    def test_failed_replay_has_evidence_and_is_not_published(self):
        self.original()
        key = m.MemberKey("A", 2, 1, 42)
        real_epoch = t.train_epoch

        def changed(net, *args, **kwargs):
            result = real_epoch(net, *args, **kwargs)
            with torch.no_grad():
                net.head.bias.add_(1)
            return result

        with patch.object(t, "train_epoch", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Replay mismatch"):
                self.train_one(key)
        path = m.directory(self.out, key)
        self.assertFalse(path.exists())
        error, _ = c.read_record(path.with_name(".42.work") / "failure.json")
        self.assertIn("Replay mismatch", error["message"])
        self.train_one(key, resume=True)
        self.assertTrue(path.is_dir())
        self.assertEqual(len(list(path.parent.glob(".42.work.failed.*"))), 1)

    def test_zero_transfer_and_freeze_protect_weights(self):
        self.info["chosen"]["ft_epoch"] = 0
        key = m.MemberKey("A", 2, 1, 47)
        receipt = self.train_one(key)
        self.assertEqual(receipt["pre_state_sha256"], receipt["model_state_sha256"])
        path = m.directory(self.out, key)
        model = path / "model.pt"
        model.write_bytes(b"damage after freeze")
        (self.out / "freeze.json").write_text("{}", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "closed"):
            self.train_one(key, resume=True)
        self.assertEqual(model.read_bytes(), b"damage after freeze")

    def test_workers_open_only_training_archives_and_cover_twelve_seasons(self):
        with (
            patch.object(m, "read_lock", return_value=(self.info, "c" * 64, self.doc, self.sel)),
            patch.object(
                t,
                "load_verified_archive",
                side_effect=lambda data, doc, name: {"CMIP5": self.cmip, "SODA": self.soda}[name],
            ) as load,
            patch.object(m, "train_cell") as train,
        ):
            m.train(self.root, self.out, Path("unused"), 2, 47)
        self.assertEqual([call.args[2] for call in load.call_args_list], ["SODA", "CMIP5"])
        self.assertEqual([call.args[6].season for call in train.call_args_list], list(c.SEASONS))
        self.assertTrue(all(call.args[6].seed == 47 for call in train.call_args_list))

    def test_many_workers_share_verified_archives_without_sharing_cell_state(self):
        work = [(2, 47), (13, 42), (23, 81)]
        with (
            patch.object(m, "read_lock", return_value=(self.info, "c" * 64, self.doc, self.sel)),
            patch.object(
                t,
                "load_verified_archive",
                side_effect=lambda data, doc, name: {"CMIP5": self.cmip, "SODA": self.soda}[name],
            ) as load,
            patch.object(m, "train_cell") as train,
        ):
            m.train_many(self.root, self.out, Path("unused"), work, resume=True)
        self.assertEqual([call.args[2] for call in load.call_args_list], ["SODA", "CMIP5"])
        self.assertEqual(
            [(call.args[6].lead, call.args[6].season, call.args[6].seed) for call in train.call_args_list],
            [(lead, season, seed) for lead, seed in work for season in c.SEASONS],
        )
        self.assertTrue(all(call.kwargs["resume"] for call in train.call_args_list))
        self.assertTrue(
            all(
                not getattr(source, name).flags.writeable
                for source in (self.cmip, self.soda)
                for name in ("fields", "labels", "wet", "lat", "lon")
            )
        )
        with self.assertRaisesRegex(ValueError, "distinct"):
            m.train_many(self.root, self.out, Path("unused"), [work[0], work[0]])

    def test_freeze_refuses_damage_and_predict_copies_the_original_member_prefix(self):
        from ocean import data as ocean_data

        with ExitStack() as stack:
            for module, name, value in (
                (c, "MODELS", ("A",)),
                (c, "LEADS", (2,)),
                (c, "SEASONS", (1,)),
                (c, "SEEDS", (42,)),
                (m, "SEEDS", (42, 47)),
                (m, "EXTRA", (47,)),
                (m, "REPLAY_LEADS", (2,)),
                (m, "JOBS", ((2, 47), (2, 42))),
                (m.e, "CUBE", (3, 1, 1)),
                (m.e, "BOUNDS", (2, 5)),
            ):
                stack.enter_context(patch.object(module, name, value))
            self.original()
            self.sel["dev_summary_sha256"] = "c" * 64
            main_code = {"ocean_cell/training.py": "d" * 64}
            self.info["code_sha256"] = {**main_code, "scripts/cell_members.py": "e" * 64}
            extra, replay = m.MemberKey("A", 2, 1, 47), m.MemberKey("A", 2, 1, 42)
            self.train_one(extra)
            lock_sha = c.read_seal(self.out, "lock")[1]
            stack.enter_context(
                patch.object(m, "read_lock", return_value=(self.info, lock_sha, self.doc, self.sel))
            )
            with (
                patch.object(
                    ocean_data, "load_archive", side_effect=AssertionError("Historical archive opened")
                ),
                patch.object(m.e, "verify_godas_sources", side_effect=AssertionError("History accessed")),
            ):
                with self.assertRaises(ValueError):
                    m.freeze(self.root, self.out)
                self.train_one(replay)
                freeze_sha = m.freeze(self.root, self.out)
            frozen, digest = c.read_seal(self.out, "freeze")
            self.assertEqual(freeze_sha, digest)
            self.assertEqual(frozen["counts"], {"extra_cells": 1, "replay_cells": 1})
            self.assertEqual(set(frozen["cells"]), {extra.identity})
            self.assertEqual(set(frozen["replay"]), {replay.identity})

            model = m.directory(self.out, extra) / "model.pt"
            valid = model.read_bytes()
            model.write_bytes(b"damaged")
            with patch.object(
                ocean_data, "load_archive", side_effect=AssertionError("Historical archive opened")
            ):
                with self.assertRaisesRegex(ValueError, "changed"):
                    m.predict(self.root, self.out, Path("unused"))
            model.write_bytes(valid)

            anchor = self.root.parent / "audit.json"
            baseline = dict(artifact_digests={"predictions_sha256": "f" * 64}, models=["A", "Hu"])
            c.publish(anchor, c.encode(baseline))
            baseline["audit_sha256"] = c.digest(anchor)
            stack.enter_context(patch.object(m.e, "ANCHOR", str(anchor)))
            stack.enter_context(patch.object(m.e, "code_digests", return_value=main_code))
            original_refits = {
                identity: {k: rec[k] for k in ("done_sha256", "model_sha256")}
                for identity, rec in self.info["original_refits"].items()
            }
            main = dict(
                version=1,
                protocol_sha256=self.psha,
                selection_sha256=self.ssha,
                dev_summary_sha256=self.sel["dev_summary_sha256"],
                primary="A",
                chosen=self.sel["chosen"],
                models=["A"],
                leads=[2],
                seasons=[1],
                seeds=[42],
                threads=1,
                counts={"refit_models": 1},
                baseline=baseline,
                code_sha256=main_code,
                refit=original_refits,
            )
            main_sha = c.seal(self.root, "freeze", main)
            godas = source("GODAS", 1, 5, 9)
            truth = godas.labels[0, 2:5, 0].reshape(3, 1, 1)
            original = {
                "A": np.arange(3, dtype=np.float32).reshape(1, 3, 1, 1),
                "truth": truth,
                "Ham": truth + 1,
                "Hu": truth[None] + 2,
            }
            eval_dir = self.root / "eval"
            eval_dir.mkdir()
            np.savez_compressed(eval_dir / "predictions.npz", **original)
            source_hashes = {"synthetic": "godas witness"}
            summary = dict(
                version=1,
                primary="A",
                freeze_sha256=main_sha,
                protocol_sha256=self.psha,
                selection_sha256=self.ssha,
                code_sha256=main_code,
                threads=1,
                batch_size=m.e.BATCH_SIZE,
                baseline_audit_sha256=baseline["audit_sha256"],
                baseline_predictions_sha256="f" * 64,
                predictions_sha256=c.digest(eval_dir / "predictions.npz"),
                godas_source_hashes=source_hashes,
                godas_data_sha256=m.archive_digest(godas)["sha256"],
                ham_data_sha256=m._hash_ndarray_zero_copy(original["Ham"]),
                shapes={name: list(value.shape) for name, value in original.items()},
            )
            c.publish(eval_dir / "summary.json", c.encode(summary))
            with (
                patch.object(ocean_data, "load_archive", return_value=godas),
                patch.object(m.e, "verify_godas_sources", return_value=source_hashes),
                patch.object(m.e, "check_truth", return_value=truth),
            ):
                predicted = m.predict(self.root, self.out, Path("unused"))
            with np.load(self.out / "predictions.npz", allow_pickle=False) as result:
                self.assertEqual(set(result.files), {"pred", "Ham", "Hu", "truth"})
                np.testing.assert_array_equal(result["pred"][:1], original["A"])
                for name in ("Ham", "Hu", "truth"):
                    np.testing.assert_array_equal(result[name], original[name])
                net = build("A")
                net.load_state_dict(t.load_state(model))
                cell = t.extract_cell(godas, (2, 5), extra)
                expected, _ = t.predict(net, cell, m.e.BATCH_SIZE)
                np.testing.assert_array_equal(result["pred"][1, :, 0, 0], expected)
            self.assertEqual(predicted["predictions_sha256"], c.digest(self.out / "predictions.npz"))
            self.assertEqual(predicted["original_predictions_sha256"], summary["predictions_sha256"])


if __name__ == "__main__":
    unittest.main()
