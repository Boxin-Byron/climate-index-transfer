"""Synthetic fifth-round review tests with no real data or results."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation import replay_rank_inner as replay


NUMERIC = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch"))
if NUMERIC:
    import numpy as np
    import torch


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return filehash(path)


class Contract(unittest.TestCase):
    def test_fixed_schedule_and_index(self):
        self.assertEqual(len(replay.MODELS), 7920)
        self.assertEqual(len(replay.JOBS), 264)
        chosen = replay.schedule()
        self.assertEqual(
            chosen["A"], {band: dict(pre_epoch=1, mode="source") for band in ("2-6", "7-12", "13-23")}
        )
        for model in ("B", "C"):
            self.assertEqual(
                chosen[model],
                {
                    band: dict(pre_epoch=4 if band == "2-6" else 1, mode="source")
                    for band in ("2-6", "7-12", "13-23")
                },
            )
        replay.index_check({"x": "a" * 64, "y": "b" * 64}, {"x", "y"})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay.index_check({"x": "a" * 64, "y": "a" * 64}, {"x", "y"})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            replay.index_check({"x": "a" * 64}, {"x", "y"})


@unittest.skipUnless(NUMERIC, "NumPy and Torch required")
class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replay.raw.configure_threads()

    def setUp(self):
        cmip = np.arange(1716, dtype=np.float32)[None, :, None, None, None] / 1000
        cmip = cmip + np.arange(21, dtype=np.float32)[:, None, None, None, None] / 100
        self.cmip = SimpleNamespace(
            fields=np.broadcast_to(cmip, (21, 1716, 2, 24, 72)),
            labels=np.zeros((21, 141, 12), np.float32),
            wet=np.ones((21, 2, 24, 72), bool),
        )
        soda = np.arange(888, dtype=np.float32)[None, :, None, None, None] / 1000
        self.soda = SimpleNamespace(
            fields=np.broadcast_to(soda, (1, 888, 2, 24, 72)),
            labels=np.arange(72 * 12, dtype=np.float32).reshape(1, 72, 12) / 100,
            wet=np.ones((1, 2, 24, 72), bool),
        )

    def test_initial_state_stream_and_member_local_batch(self):
        from ocean_cell.training import CellKey, batch_indices
        from ocean_rank.model import expanded
        from ocean_rank.train import signature

        for name in "ABC":
            task = (name, 23, 12, 45)
            key = CellKey(*task)
            nets = replay.initial_networks(task)
            self.assertTrue(
                torch.equal(nets[4].location_projection.weight[2:], nets[8].location_projection.weight[2:4])
            )
            for rank, net in nets.items():
                self.assertEqual(replay.initial_digest(net), signature(expanded(key, rank)))
            x, members = replay.initial_batch(self.cmip, task)
            indices = batch_indices(2919, 32, key.random_seed("geo", "order", 1))[0].numpy()
            member, row = np.divmod(indices, 139)
            months = 24 + 12 * (row + 2) + 11 - 23 + np.arange(-1, 2)[:, None]
            # Broadcasting the coordinates explicitly preserves each sample's member.
            expected = self.cmip.fields[member[None], months, 0, 0, 0].T
            np.testing.assert_array_equal(members.numpy(), member)
            np.testing.assert_array_equal(x[:, :, 0, 0, 0].numpy(), expected)

    def test_source_authentication_exposes_only_inner_prefix(self):
        full = SimpleNamespace(
            fields=np.broadcast_to(
                np.arange(1224, dtype=np.float32)[None, :, None, None, None], (1, 1224, 2, 24, 72)
            ),
            labels=np.arange(100 * 12, dtype=np.float32).reshape(1, 100, 12),
            wet=self.soda.wet,
        )
        truth = np.concatenate((full.labels[0, 2:52], full.labels[0, 57:72]))
        protocol = dict(raw={}, archives={"CMIP5": {"name": "CMIP5"}, "SODA": {"name": "SODA"}})
        ref = dict(truth_sha256=hashlib.sha256(truth.astype("<f4").tobytes()).hexdigest())
        with (
            patch.object(replay.raw, "verify_sources", return_value={}),
            patch.object(replay.inner, "load_source", side_effect=(self.cmip, full)),
            patch.object(replay.raw, "archive_fingerprint", side_effect=lambda x, name: {"name": name}),
        ):
            _, source = replay.sources(Path("synthetic"), protocol, ref, Path("synthetic"))
        self.assertEqual(source.fields.shape, (1, 888, 2, 24, 72))
        self.assertEqual(source.labels.shape, (1, 72, 12))
        self.assertFalse(np.shares_memory(source.fields, full.fields))
        self.assertFalse(np.shares_memory(source.labels, full.labels))
        self.assertFalse(source.fields.flags.writeable)
        self.assertEqual(source.fields.max(), 887)

    def old_cell(self, previous, task, truth, states=False):
        from ocean_geo.models import build

        tag = replay.raw.identity(task)
        folder = previous / "dev" / tag
        folder.mkdir(parents=True)
        arrays = {name: np.zeros(shape, np.float64) for name, shape in replay.inner.SHAPES.items()}
        arrays["truth"] = truth
        np.savez(folder / "inner.npz", **arrays)
        for i, name in enumerate(("pre01.pt", "pre04.pt")):
            if states:
                net = build(task[0])
                with torch.no_grad():
                    net.readout.bias.add_(i)
                torch.save(net.state_dict(), folder / name)
            else:
                (folder / name).write_bytes(name.encode())
        artifacts = {name: filehash(folder / name) for name in replay.inner.FILES}
        rec = dict(
            id=tag,
            stage="develop",
            protocol=replay.BASELINE["protocol"],
            params=replay.inner.PARAMS[task[0]],
            n_pre=2919,
            n_fit=50,
            n_val=15,
            updates=368,
            elapsed=0.1,
            artifacts=artifacts,
        )
        return folder, record(folder / "done.json", rec)

    def test_six_calibrations_and_authenticated_tensor_comparison(self):
        from ocean_cell import contract as base

        with tempfile.TemporaryDirectory() as tmp:
            root, previous = (Path(tmp) / name for name in ("run", "base"))
            ref = {"development": {}}
            ph = "a" * 64
            for model in replay.inner.MODELS:
                task = (model, 13, 12, 42)
                tag = replay.raw.identity(task)
                old, sha = self.old_cell(previous, task, np.zeros(65, np.float64), states=True)
                ref["development"][tag] = sha
                for group in (0, 1):
                    folder = root / "checks" / str(group) / model
                    folder.mkdir(parents=True)
                    receipts = {}
                    for name in ("pre01.pt", "pre04.pt"):
                        (folder / name).write_bytes((old / name).read_bytes())
                        receipts[name] = filehash(folder / name)
                    base.seal(
                        root,
                        f"check_{group}_{model}",
                        dict(id=tag, protocol=ph, steps=368, epochs=[1, 4], states=receipts),
                    )
            replay.calibrations(root, previous, ph, ref)
            folder = root / "checks" / "1" / "C"
            state = torch.load(folder / "pre01.pt", weights_only=True)
            state["readout.bias"] += 0.1
            torch.save(state, folder / "pre01.pt")
            # Even a freshly self-consistent seal cannot hide a tensor mismatch.
            (root / "check_1_C.json").unlink()
            (root / "check_1_C.sha256").unlink()
            base.seal(
                root,
                "check_1_C",
                dict(
                    id="C/L13/S12/42",
                    protocol=ph,
                    steps=368,
                    epochs=[1, 4],
                    states={name: filehash(folder / name) for name in ("pre01.pt", "pre04.pt")},
                ),
            )
            with self.assertRaisesRegex(ValueError, "calibration tensors"):
                replay.calibrations(root, previous, ph, ref)

    def test_replay_one_matched_cell_and_detect_tampering(self):
        from ocean_cell.training import CellKey
        from ocean_geo.grid import compile_grid
        from ocean_geo.train import fresh
        from ocean_rank.model import expanded
        from ocean_rank.train import signature

        task = ("A", 23, 12, 42)
        tag, key = replay.raw.identity(task), CellKey(*task)
        x, y = replay.inner.cell_inputs(self.soda, task[1], task[2])
        first, members = replay.initial_batch(self.cmip, task)
        cg = compile_grid(torch.from_numpy(self.cmip.wet)).take(members)
        sg = compile_grid(torch.from_numpy(self.soda.wet))
        with tempfile.TemporaryDirectory() as tmp:
            root, previous = (Path(tmp) / name for name in ("run", "base"))
            _, old_sha = self.old_cell(previous, task, y)
            ref = {"development": {tag: old_sha}}
            ph, selection = "a" * 64, {"development": {}}
            for rank in replay.RANKS:
                folder = root / f"r{rank}" / "dev" / tag
                folder.mkdir(parents=True)
                net = expanded(key, rank).eval()
                initial = signature(net)
                with torch.no_grad():
                    error = float((net(first, cg) - fresh(key).eval()(first, cg)).abs().max())
                    output = []
                    for epoch in replay.inner.PRE:
                        net.readout.bias.add_(0.01 * epoch)
                        torch.save(net.state_dict(), folder / f"pre{epoch:02d}.pt")
                        output.append(
                            torch.cat(
                                [
                                    net(torch.from_numpy(z), sg.take(torch.zeros(len(z), dtype=torch.long)))
                                    for z in (x[:50], x[50:])
                                ]
                            ).numpy()
                        )
                np.savez(
                    folder / "inner.npz",
                    truth=y.astype(np.float32),
                    forecast=np.stack(output),
                    epoch_mse=np.ones(4),
                )
                rec = dict(
                    id=tag,
                    rank=rank,
                    protocol=ph,
                    updates=368,
                    params=replay.inner.PARAMS["A"] + 32 * (rank - 2),
                    initial=initial,
                    initial_error=error,
                    artifacts={name: filehash(folder / name) for name in replay.inner.FILES},
                )
                selection["development"][f"r{rank}/{tag}"] = record(folder / "done.json", rec)

            context = (
                root,
                previous,
                ph,
                selection,
                ref,
                self.cmip,
                self.soda,
                compile_grid(torch.from_numpy(self.cmip.wet)),
                sg,
            )
            with (
                patch.object(replay, "_CTX", context),
                patch.object(replay.inner, "MODELS", ("A",)),
                patch.object(replay.inner, "SEEDS", (42,)),
            ):
                error, rows = replay.replay_job(task[1:3])
                self.assertLessEqual(error, 1e-4)
                self.assertEqual(len(rows), 2)
                self.assertEqual(sum(len(v) for _, v in rows), 4)
                # Last-created R8 receipt has otherwise valid, re-signed metadata.
                rec["initial"] = "c" * 64
                selection["development"][f"r{rank}/{tag}"] = record(folder / "done.json", rec)
                with self.assertRaisesRegex(ValueError, "initial state differs"):
                    replay.replay_job(task[1:3])
                rec["initial"] = initial
                with np.load(folder / "inner.npz", allow_pickle=False) as z:
                    arrays = {name: z[name] for name in z.files}
                arrays["forecast"][0, 0] += 0.01
                np.savez(folder / "inner.npz", **arrays)
                rec["artifacts"]["inner.npz"] = filehash(folder / "inner.npz")
                selection["development"][f"r{rank}/{tag}"] = record(folder / "done.json", rec)
                with self.assertRaisesRegex(ValueError, "inner rank forecast differs"):
                    replay.replay_job(task[1:3])


if __name__ == "__main__":
    unittest.main()
