"""Synthetic independent tests of the locked-primary member supplement audit."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from validation import replay_cell as cells
from validation import replay_cell_members as member

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


class MemberTaskTests(unittest.TestCase):
    def test_frozen_seed_and_replay_universe(self):
        new = list(member.tasks("B"))
        replay = list(member.tasks("B", True))
        self.assertEqual(len(new), 9240)
        self.assertEqual(len(replay), 36)
        self.assertEqual(len(set(new + replay)), 9276)
        self.assertEqual({t[0] for t in new + replay}, {"B"})
        self.assertEqual({t[1] for t in replay}, {2, 13, 23})
        self.assertEqual({t[3] for t in new}, set(range(47, 82)))
        self.assertEqual({t[3] for t in replay}, {42})
        self.assertEqual(member.ALL_SEEDS, tuple(range(42, 82)))

    def test_lock_code_keeps_both_supplement_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            manifest = {}
            for name in member.CODE:
                path = repo / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
                manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            cells.checked_code(manifest, member.CODE, repo)
            self.assertEqual(member.SUPPLEMENT_CODE, {"scripts/cell_members.py", "scripts/cell_batch.py"})
            self.assertEqual(
                member.CODE - member.SUPPLEMENT_CODE,
                cells.CORE | {"ocean_cell/select.py", "ocean_cell/evaluate.py", "ocean/evaluate.py"},
            )
            del manifest["scripts/cell_batch.py"]
            with self.assertRaisesRegex(ValueError, "unexpected source list"):
                cells.checked_code(manifest, member.CODE, repo)

    def test_malformed_sibling_and_incomplete_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root, out, data = (parent / name for name in ("root", "out", "data"))
            for p in (root, out, data):
                p.mkdir()
            self.assertEqual(
                member.disjoint_siblings(root, out, data), (root.resolve(), out.resolve(), data.resolve())
            )
            with self.assertRaisesRegex(ValueError, "sibling"):
                member.disjoint_siblings(root, root, data)
            lock = dict(primary="A", chosen={"pre_epoch": 1, "ft_epoch": 0}, original_refits={})
            frozen = dict(
                version=1,
                lock_sha256="a" * 64,
                primary="A",
                chosen=lock["chosen"],
                seeds=list(member.ALL_SEEDS),
                counts={"extra_cells": 9240, "replay_cells": 36},
                cells={},
                replay={},
            )
            with mock.patch.object(cells, "read_seal", return_value=(frozen, "b" * 64)):
                with self.assertRaisesRegex(ValueError, "freeze identities differ"):
                    member.supplement_freeze(root, out, lock, "a" * 64)

    def test_supplement_freeze_rejects_original_canonical_tensor_collision(self):
        old = cells.identity(("C", 2, 1, 42))
        new = cells.identity(("C", 2, 1, 47))
        lock = dict(
            primary="C",
            chosen={"pre_epoch": 1, "ft_epoch": 0},
            original_refits={old: dict(pre_sha256="old-pre-file", model_sha256="old-refit-file")},
        )
        frozen = dict(
            version=1,
            lock_sha256="1" * 64,
            primary="C",
            chosen=lock["chosen"],
            seeds=[42, 47],
            counts={"extra_cells": 1, "replay_cells": 1},
            cells={new: dict(pre_sha256="new-pre-file", model_sha256="new-refit-file")},
            replay={old: {}},
        )
        with (
            mock.patch.object(cells, "LEADS", (2,)),
            mock.patch.object(cells, "SEASONS", (1,)),
            mock.patch.object(cells, "SEEDS", (42,)),
            mock.patch.object(member, "EXTRA_SEEDS", (47,)),
            mock.patch.object(member, "REPLAY_LEADS", (2,)),
            mock.patch.object(member, "ALL_SEEDS", (42, 47)),
            mock.patch.object(member, "ADDED_COUNT", 1),
            mock.patch.object(member, "REPLAY_COUNT", 1),
            mock.patch.object(cells, "read_seal", return_value=(frozen, "2" * 64)),
            mock.patch.object(member, "check_tree"),
            mock.patch.object(
                member, "original_primary_states", return_value={old: ("old-pre", "old-refit")}
            ),
            mock.patch.object(member, "extra_receipt") as receipt,
        ):
            # Each collision uses fresh file bytes, which alone cannot detect it.
            receipt.side_effect = [("old-pre", "new-refit")]
            with self.assertRaisesRegex(ValueError, "original or supplemental tensor state"):
                member.supplement_freeze(Path("root"), Path("out"), lock, "1" * 64)
            receipt.side_effect = [("new-pre", "old-refit")]
            with self.assertRaisesRegex(ValueError, "original or supplemental tensor state"):
                member.supplement_freeze(Path("root"), Path("out"), lock, "1" * 64)
            receipt.side_effect = [("new-pre", "new-refit"), ("old-pre", "old-refit")]
            self.assertEqual(
                member.supplement_freeze(Path("root"), Path("out"), lock, "1" * 64), (frozen, "2" * 64)
            )


@unittest.skipUnless(np is not None, "NumPy required")
class MemberPredictionTests(unittest.TestCase):
    def test_original_members_and_references_are_pointwise_fixed(self):
        shape = (34, 12, 22)
        original = {
            "A": np.zeros((5,) + shape, dtype=np.float32),
            "Hu": np.ones((5,) + shape, dtype=np.float32),
            "Ham": np.full(shape, 2, dtype=np.float32),
            "truth": np.full(shape, 3, dtype=np.float32),
        }
        added = {
            "pred": np.zeros((40,) + shape, dtype=np.float32),
            "Hu": original["Hu"].copy(),
            "Ham": original["Ham"].copy(),
            "truth": original["truth"].copy(),
        }
        added["pred"][5:] = 8
        member.same_predictions(original, added, "A")
        added["pred"][4, 13, 7, 3] = 1e-7
        with self.assertRaisesRegex(ValueError, "original five"):
            member.same_predictions(original, added, "A")
        added["pred"][4, 13, 7, 3] = 0
        added["Hu"][2, 1, 1, 1] += 1
        with self.assertRaisesRegex(ValueError, "reference"):
            member.same_predictions(original, added, "A")

    def test_replay_rejects_pointwise_error_and_checks_seed_positions(self):
        seeds = (47, 81)
        pred = np.zeros((40, 34, 12, 22), dtype=np.float32)
        fake = SimpleNamespace(fields=SimpleNamespace(shape=(1, 456, 2, 24, 72)))
        entry = {}
        for seed in seeds:
            for lead in cells.LEADS:
                for season in cells.SEASONS:
                    pred[seed - 42, :, season - 1, lead - 2] = seed * 1000 + lead * 20 + season
                    entry[cells.identity(("B", lead, season, seed))] = {"model_sha256": "a" * 64}

        def load_network(path, sha, name):
            seed, season, lead = path.parts[-2], path.parts[-3][1:], path.parts[-4][1:]
            return int(seed) * 1000 + int(lead) * 20 + int(season)

        frozen = dict(primary="B", cells=entry)
        with (
            mock.patch.object(member, "EXTRA_SEEDS", seeds),
            mock.patch.object(member, "ADDED_COUNT", 528),
            mock.patch.object(cells, "cell_input", return_value=(None, None)),
            mock.patch.object(cells, "load_network", side_effect=load_network),
            mock.patch.object(cells, "predict_network", side_effect=lambda m, x, wet: np.full(34, m)),
        ):
            self.assertEqual(
                member.replay_forecasts(Path("synthetic"), fake, frozen, {"pred": pred}), (528, 429, 0.0)
            )
            pred[81 - 42, 33, 11, 21] += 1
            with self.assertRaisesRegex(ValueError, "prediction differs"):
                member.replay_forecasts(Path("synthetic"), fake, frozen, {"pred": pred})


@unittest.skipUnless(np is not None and torch is not None, "NumPy and PyTorch required")
class MemberTensorTests(unittest.TestCase):
    def test_signature_is_bitwise_and_matches_serialization_contract(self):
        a = torch.nn.Linear(2, 1, bias=False)
        b = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            a.weight.copy_(torch.tensor([[-0.0, 2.0]]))
            b.weight.copy_(a.weight)
        dtype_shape = b'[\n  "torch.float32",\n  [\n    1,\n    2\n  ]\n]\n'
        digest = hashlib.sha256(
            dtype_shape + np.array([[-0.0, 2.0]], dtype=np.float32).tobytes()
        ).hexdigest()
        expected = hashlib.sha256(("{" + '\n  "weight": "' + digest + '"\n}\n').encode()).hexdigest()
        self.assertEqual(member.tensor_signatures(a), (expected, {"weight": digest}))
        member.same_state(a, b)
        with torch.no_grad():
            b.weight[0, 0] = 0.0
        self.assertNotEqual(member.tensor_signatures(a), member.tensor_signatures(b))
        with self.assertRaisesRegex(ValueError, "tensor bytes differ"):
            member.same_state(a, b)

    def test_original_primary_selected_checkpoint_and_refit_are_all_loaded(self):
        weights = []
        for value in range(4):
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(value)
            weights.append(model)
        first, second = (cells.identity(("C", 2, 1, seed)) for seed in (42, 43))
        lock = dict(
            primary="C",
            chosen=dict(pre_epoch=4, ft_epoch=1),
            original_refits={
                first: dict(pre_sha256="first-pre", model_sha256="first-refit"),
                second: dict(pre_sha256="second-pre", model_sha256="second-refit"),
            },
        )
        root = Path("root")
        with (
            mock.patch.object(cells, "LEADS", (2,)),
            mock.patch.object(cells, "SEASONS", (1,)),
            mock.patch.object(cells, "SEEDS", (42, 43)),
            mock.patch.object(cells, "load_network", side_effect=weights) as loader,
        ):
            result = member.original_primary_states(root, lock)
            self.assertEqual(result[first], tuple(member.tensor_signatures(m)[0] for m in weights[:2]))
            self.assertEqual(result[second], tuple(member.tensor_signatures(m)[0] for m in weights[2:]))
            self.assertEqual(
                loader.call_args_list,
                [
                    mock.call(root / "dev" / first / "pre04.pt", "first-pre", "C"),
                    mock.call(root / "refit" / first / "model.pt", "first-refit", "C"),
                    mock.call(root / "dev" / second / "pre04.pt", "second-pre", "C"),
                    mock.call(root / "refit" / second / "model.pt", "second-refit", "C"),
                ],
            )
            loader.side_effect = [weights[0], weights[1], weights[0], weights[3]]
            with self.assertRaisesRegex(ValueError, "duplicate original primary tensor state"):
                member.original_primary_states(root, lock)

    def test_replayed_pre_and_refit_must_match_their_original_tensor_states(self):
        from ocean_cell.models import build

        cells.configure_threads()
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root, out = parent / "root", parent / "out"
            task = ("C", 2, 1, 42)
            name = cells.identity(task)
            directory = out / "replay" / name
            pre_path = root / "dev" / name / "pre01.pt"
            model_path = root / "refit" / name / "model.pt"
            for path in (directory, pre_path.parent, model_path.parent):
                path.mkdir(parents=True, exist_ok=True)
            pre, refit = build("C"), build("C")
            torch.save(pre.state_dict(), pre_path)
            torch.save(refit.state_dict(), model_path)
            torch.save(pre.state_dict(), directory / "pre01.pt")
            torch.save(refit.state_dict(), directory / "model.pt")
            sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            original = dict(pre_sha256=sha(pre_path), model_sha256=sha(model_path))
            lock = dict(
                primary="C",
                chosen=dict(pre_epoch=1, ft_epoch=1),
                params=cells.PARAMS["C"],
                protocol_sha256="1" * 64,
                selection_sha256="2" * 64,
                original_refits={name: original},
            )
            lock_sha = "3" * 64

            def publish_receipt(current_refit):
                pre_hash, pre_tensors = member.tensor_signatures(pre)
                model_hash, model_tensors = member.tensor_signatures(current_refit)
                entry = dict(
                    pre_sha256=sha(directory / "pre01.pt"),
                    model_sha256=sha(directory / "model.pt"),
                    pre_state_sha256=pre_hash,
                    model_state_sha256=model_hash,
                )
                record = dict(
                    version=1,
                    stage="replay",
                    model="C",
                    lead=2,
                    season=1,
                    seed=42,
                    lock_sha256=lock_sha,
                    protocol_sha256=lock["protocol_sha256"],
                    selection_sha256=lock["selection_sha256"],
                    params=lock["params"],
                    threads=1,
                    elapsed_sec=1.0,
                    **lock["chosen"],
                    artifacts={"pre01.pt": entry["pre_sha256"], "model.pt": entry["model_sha256"]},
                    state_sha256={"pre01.pt": pre_hash, "model.pt": model_hash},
                    replay={
                        "pre01.pt": dict(
                            original_sha256=original["pre_sha256"],
                            state_sha256=pre_hash,
                            tensors=pre_tensors,
                        ),
                        "model.pt": dict(
                            original_sha256=original["model_sha256"],
                            state_sha256=model_hash,
                            tensors=model_tensors,
                        ),
                    },
                )
                done = directory / "done.json"
                done.write_text(json.dumps(record), encoding="utf-8")
                entry["done_sha256"] = sha(done)
                return entry

            entry = publish_receipt(refit)
            states = member.extra_receipt(root, out, lock, lock_sha, task, entry, True)
            self.assertEqual(states, (entry["pre_state_sha256"], entry["model_state_sha256"]))
            with torch.no_grad():
                next(refit.parameters()).add_(1.0)
            torch.save(refit.state_dict(), directory / "model.pt")
            forged = publish_receipt(refit)
            with self.assertRaisesRegex(ValueError, "tensor bytes differ"):
                member.extra_receipt(root, out, lock, lock_sha, task, forged, True)


if __name__ == "__main__":
    unittest.main()
