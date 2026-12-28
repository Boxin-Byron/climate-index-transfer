"""Synthetic tests for the independent cell verifier; no experiment data required."""

import hashlib
import json
from pathlib import Path
import platform
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from validation import replay_cell as replay

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


def put_json(path, value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


class ReplayCellOrderingTests(unittest.TestCase):
    def test_global_selection_within_architecture_and_ties(self):
        scores = {
            (name, pre, ft): {"ensemble_rmse": 8.0}
            for name in replay.MODELS
            for pre in replay.PRE
            for ft in replay.FT
        }
        scores["A", 2, 3]["ensemble_rmse"] = 1.0
        scores["B", 1, 6]["ensemble_rmse"] = 1.0
        scores["C", 1, 6]["ensemble_rmse"] = 1.0
        scores["A", 4, 0]["ensemble_rmse"] = 1.0
        chosen, primary = replay.schedules(scores)
        self.assertEqual(chosen["A"], {"pre_epoch": 2, "ft_epoch": 3})
        self.assertEqual(chosen["B"], {"pre_epoch": 1, "ft_epoch": 6})
        self.assertEqual(primary, "B")
        self.assertEqual(len(set(map(replay.identity, replay.TASKS))), 3960)

    def test_seal_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "selection.json"
            sha = put_json(path, {"version": 1})
            (root / "selection.sha256").write_text(sha + "\n", encoding="ascii")
            self.assertEqual(replay.read_seal(root, "selection")[1], sha)
            path.write_text('{"version":2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                replay.read_seal(root, "selection")


@unittest.skipUnless(np is not None, "NumPy required")
class ReplayCellNumericTests(unittest.TestCase):
    def test_calendar_cross_year_and_member_local_windows(self):
        np.testing.assert_array_equal(replay.cell_months(2, 4, 12, 2, 456), [[56, 57, 58], [68, 69, 70]])
        months = replay.cell_months(2, 3, 1, 23, 456)
        np.testing.assert_array_equal(months, [[24, 25, 26]])
        with self.assertRaisesRegex(ValueError, "member timeline"):
            replay.cell_months(2, 3, 1, 2, 25)
        all_origins = set()
        for season in replay.SEASONS:
            for lead in replay.LEADS:
                all_origins.update(replay.cell_months(2, 36, season, lead, 456)[:, -1])
        self.assertEqual(all_origins, set(range(26, 455)))

    def test_calendar_input_fields_and_truth(self):
        field = np.broadcast_to(
            np.arange(456, dtype=np.float32)[None, :, None, None, None], (1, 456, 2, 24, 72)
        )
        wet = np.ones((1, 2, 24, 72), dtype=np.bool_)
        a = SimpleNamespace(fields=field, wet=wet)
        x, mask = replay.cell_input(a, 2, 4, 12, 2)
        np.testing.assert_array_equal(x[:, :, 0, 0, 0], [[56, 57, 58], [68, 69, 70]])
        self.assertTrue(mask.all())
        soda_fields = np.broadcast_to(np.zeros(1, dtype=np.float32), (1, 1224, 2, 24, 72))
        labels = np.arange(1200, dtype=np.float32).reshape(1, 100, 12)
        soda = SimpleNamespace(fields=soda_fields, labels=labels)
        np.testing.assert_array_equal(replay.development_truth(soda), labels[0, 77:100])

    def test_constant_cells_and_member_first_ordering(self):
        # Members straddle truth with cancelling errors; average forecasts first.
        truth = np.broadcast_to(np.arange(23, dtype=np.float64)[:, None, None], (23, 12, 22)).copy()
        truth[:, 0, 0] = 0.1
        ensemble = truth.transpose(1, 2, 0)
        offsets = np.array([-2, -1, 0, 1, 2], dtype=np.float64)
        pred = np.broadcast_to(
            ensemble[None, None, None] + offsets[None, None, :, None, None, None], (6, 6, 5, 12, 22, 23)
        ).copy()
        # Leave the first cell exactly constant across years for all members.
        fit = np.ones((6, 6, 5, 12, 22))
        val = np.sqrt(np.mean((pred - ensemble) ** 2, axis=-1))
        rows = replay.development_summary(pred, fit, val, truth)
        first = rows[(1, 0)]
        self.assertAlmostEqual(first["ensemble_rmse"], 0.0, places=12)
        self.assertAlmostEqual(first["mean_seed_val_rmse"], 1.2)
        self.assertAlmostEqual(first["member_mse"], 2.0)
        self.assertAlmostEqual(first["spread_mse"], 2.0)
        self.assertEqual(first["ensemble_r"], "")
        self.assertEqual(first["ensemble_sd_ratio"], "")
        self.assertAlmostEqual(first["r_8_19"], 1.0)
        self.assertEqual(first["fit_down_val_up_from_zero"], 0)

    def test_development_receipt_and_label_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            task = ("A", 2, 1, 42)
            truth = np.arange(276, dtype=np.float64).reshape(23, 12)
            target = truth[:, 0]
            for filename in replay.PRE_FILES:
                (path / filename).write_bytes(filename.encode())
            err = np.full((6, 6), 1.0)
            np.savez(
                path / "dev.npz",
                pred=np.broadcast_to(target + 1, (6, 6, 23)),
                truth=target,
                fit_rmse=err,
                val_rmse=err,
                cmip_mse=np.ones(16),
            )
            artifacts = {
                name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                for name in replay.PRE_FILES | {"dev.npz"}
            }
            done = dict(
                model="A",
                lead=2,
                season=1,
                seed=42,
                stage="develop",
                protocol_sha256="a" * 64,
                params=replay.PARAMS["A"],
                threads=1,
                elapsed_sec=3.0,
                artifacts=artifacts,
            )
            sha = put_json(path / "done.json", done)
            _, observed = replay.development_job(path, task, "a" * 64, sha, truth)
            np.testing.assert_array_equal(observed["val_rmse"], err)
            with self.assertRaisesRegex(ValueError, "truth mismatch"):
                replay.development_job(path, task, "a" * 64, sha, truth + 1)
            (path / "pre01.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                replay.development_job(path, task, "a" * 64, sha, truth)


@unittest.skipUnless(np is not None and torch is not None, "NumPy and PyTorch required")
class ReplayCellProtocolTests(unittest.TestCase):
    def test_development_protocol_never_accesses_godas(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            repo, data, root = (parent / name for name in ("repo", "data", "run"))
            for directory in (repo, data, root):
                directory.mkdir()
            for name in replay.CORE:
                p = repo / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(name.encode())
            manifest, index, received = [], [], {}
            for archive, files in replay.RAW.items():
                for name in files:
                    content = name.encode()
                    sha = hashlib.sha256(content).hexdigest()
                    md5 = hashlib.md5(content).hexdigest()
                    manifest.append(dict(key=name, size=len(content), checksum="md5:" + md5))
                    index.append(f"{sha}  {name}\n")
                    if archive != "GODAS":
                        (data / name).write_bytes(content)
                        received[name] = dict(
                            size=len(content),
                            sha256=sha,
                            md5=md5,
                            size_ok=True,
                            sha256_ok=True,
                            md5_ok=True,
                        )
            put_json(repo / "docs" / "zenodo-4646653.json", {"files": manifest})
            (data / "verified.sha256").write_text("".join(index), encoding="utf-8")
            fingerprints = {name: {"name": name, "sha256": "a" * 64} for name in ("CMIP5", "SODA")}
            doc = dict(
                version=1,
                models=list(replay.MODELS),
                leads=list(replay.LEADS),
                seasons=list(replay.SEASONS),
                seeds=list(replay.SEEDS),
                months=3,
                threads=1,
                splits=replay.SPLITS,
                config=replay.CONFIG,
                params=replay.PARAMS,
                runtime=dict(
                    python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)
                ),
                archives=fingerprints,
                data_files=received,
                code_sha256={k: hashlib.sha256((repo / k).read_bytes()).hexdigest() for k in replay.CORE},
            )
            sha = put_json(root / "protocol.json", doc)
            (root / "protocol.sha256").write_text(sha + "\n", encoding="ascii")
            loader = mock.Mock(
                side_effect=lambda d, n: n if n in fingerprints else self.fail("unexpected archive")
            )
            with mock.patch.object(replay, "archive_fingerprint", side_effect=lambda a, n: fingerprints[n]):
                checked, check_sha, soda = replay.protocol_audit(root, data, repo, loader)
            self.assertEqual(checked, doc)
            self.assertEqual(check_sha, sha)
            self.assertEqual(soda, "SODA")
            self.assertEqual(loader.call_args_list, [mock.call(data, "CMIP5"), mock.call(data, "SODA")])

    def test_strict_weight_state_and_replay(self):
        from ocean_cell.models import build

        replay.configure_threads()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            model = build("C").eval()
            state = model.state_dict()
            torch.save(state, path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            net = replay.load_network(path, sha, "C")
            self.assertEqual(replay.state_hash(net), replay.state_hash(model))
            x = np.zeros((34, 3, 2, 24, 72), dtype=np.float32)
            wet = np.ones((34, 2, 24, 72), dtype=np.bool_)
            actual = replay.predict_network(net, x, wet)
            with torch.no_grad():
                expected = model(torch.from_numpy(x), torch.from_numpy(wet)).numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
            first = next(iter(state))
            state[first] = state[first].double()
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "digest differs"):
                replay.load_network(path, sha, "C")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "state tensor differs"):
                replay.load_network(path, sha, "C")


if __name__ == "__main__":
    unittest.main()
