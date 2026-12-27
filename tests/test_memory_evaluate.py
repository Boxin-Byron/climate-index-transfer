"""Synthetic freeze and evaluation custody tests."""
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None

if np is not None:
    from ocean_memory import evaluate as e
    from ocean_memory import select as s
    from ocean import train
    from ocean import select as legacy
    from test_memory_select import make_fixture, write_json


@unittest.skipIf(np is None or torch is None, "NumPy or PyTorch unavailable")
class EvaluateTests(unittest.TestCase):
    def setUp(self):
        train.configure_cpu(1)

    @staticmethod
    def adapter():
        def build(name, months):
            return torch.nn.Linear(1, 1)

        def transfer(model, mode):
            model.weight.requires_grad_(mode == "full")
            model.bias.requires_grad_(True)

        return SimpleNamespace(build=build, set_transfer=transfer)

    def fixture(self, base, with_hindcast=False):
        weights = io.BytesIO()
        torch.save(torch.nn.Linear(1, 1).state_dict(), weights)
        root, previous, repo = make_fixture(base, weights.getvalue())
        if with_hindcast:
            path = previous / "eval" / "predictions.npz"
            path.parent.mkdir()
            truth = np.zeros(e.CUBE, dtype=np.float32)
            old = np.zeros((5,) + e.CUBE, dtype=np.float32)
            np.savez(path, A=old, B=old, C=old, Hu=old, truth=truth, Ham=truth)
            audit_path = previous / "metadata" / "audit.json"
            audit = s.strict_json(audit_path)
            audit["models"] = ["A", "B", "C", "Hu"]
            audit["artifact_digests"]["predictions_sha256"] = s.digest(path)
            write_json(audit_path, audit)
        selection = s.select_run(root, previous, repo)
        for label, entry in selection["runs"].items():
            model, epoch, mode = entry["model"], entry["epoch"], entry["mode"]
            for seed in s.SEEDS:
                directory = root / "refit" / label / str(seed)
                directory.mkdir(parents=True)
                model_path = directory / "model.pt"
                model_path.write_bytes(weights.getvalue())
                dev = selection["dev_artifacts"][model][str(seed)]
                dev_done = s.strict_json(root / "dev" / model / str(seed) / "done.json")
                archive_info = selection["data_digest"]["archives"]["SODA"]
                data_sha = archive_info["sha256"]
                digest = hashlib.sha256(f"archive:SODA:{data_sha}\nissues:soda_refit:1197\n".encode())
                write_json(directory / "done.json", {
                    **entry, "stage": "refit", "label": label, "seed": seed,
                    "selection_sha256": s.digest(root / "selection.json"),
                    "dev_summary_sha256": selection["dev_summary_sha256"],
                    "dev_done_sha256": dev["done_sha256"], "dev_npz_sha256": dev["dev_sha256"],
                    "pre_sha256": dev["pre_sha256"][str(epoch)], "model_sha256": s.digest(model_path),
                    "code_sha256": dev_done["code_sha256"], "code_digest": dev_done["code_digest"],
                    "data_sha256": {"SODA": data_sha},
                    "data_digest": {"archives": {"SODA": archive_info},
                                    "issue_counts": {"soda_refit": 1197}, "sha256": digest.hexdigest()},
                    "params": 2, "trainable": 2 if mode == "full" else 1,
                    "elapsed_sec": 0.5, "threads": 1, "config": dev_done["config"],
                })
        return root, previous, repo

    def test_predict_all_deployments_and_old_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, previous, repo = self.fixture(Path(tmp), with_hindcast=True)
            synthetic = e.ocean_data.Archive(
                name="GODAS", fields=np.zeros((1, 456, 2, 24, 72), dtype=np.float32),
                labels=np.zeros((1, 36, 12), dtype=np.float32),
                wet=np.ones((1, 2, 24, 72), dtype=bool),
                lat=np.arange(24), lon=np.arange(72),
            )
            truth = np.zeros(e.CUBE, dtype=np.float32)
            with patch.object(e, "model_adapter", return_value=self.adapter()), \
                 patch.object(e, "verify_godas_sources", return_value={}), \
                 patch.object(e.ocean_data, "load_archive", return_value=synthetic), \
                 patch.object(e.train, "evaluate_cube", return_value=truth) as forward:
                e.freeze_run(root, previous, repo)
                summary = e.predict_run(root, previous, Path(tmp), threads=1, repo=repo)
                self.assertEqual(forward.call_count, 60)
                expected = {"truth", "Ham", "B", "C", "Hu", *s.EVAL_LABELS}
                with np.load(root / "eval" / "predictions.npz", allow_pickle=False) as data:
                    self.assertEqual(set(data.files), expected)
                    self.assertEqual(data["D0"].shape, (5,) + e.CUBE)
                self.assertEqual(summary["replay"]["BR"]["max_abs"], 0.0)
                self.assertEqual(summary["predictions_sha256"], s.digest(root / "eval" / "predictions.npz"))
                with self.assertRaises(ValueError):
                    e.predict_run(root, previous, Path(tmp), threads=1, repo=repo)

    def test_freeze_precedes_old_forecasts_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, previous, repo = self.fixture(Path(tmp))
            self.assertFalse((previous / "eval").exists())
            with patch.object(e, "model_adapter", return_value=self.adapter()), \
                 patch.object(e, "load_previous_predictions", side_effect=AssertionError("opened old forecasts")), \
                 patch.object(e.ocean_data, "load_archive", side_effect=AssertionError("opened raw data")):
                frozen = e.freeze_run(root, previous, repo)
                self.assertEqual(len(frozen["refit"]), 12)
                self.assertEqual(frozen, e.verify_freeze(root, previous, repo))
                with self.assertRaises(ValueError):
                    e.freeze_run(root, previous, repo)
                path = root / "refit" / "BR" / "42" / "done.json"
                done = s.strict_json(path)
                done["dev_npz_sha256"] = "0" * 64
                write_json(path, done)
                with self.assertRaisesRegex(ValueError, "Refit receipt"):
                    e.verify_freeze(root, previous, repo)
                with self.assertRaisesRegex(ValueError, "Refit receipt"):
                    e.predict_run(root, previous, Path(tmp), threads=1, repo=repo)

    def test_exact_weight_shapes_and_locked_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            model = torch.nn.Linear(1, 1)
            state = model.state_dict()
            with patch.object(e, "model_adapter", return_value=self.adapter()):
                torch.save(state, path)
                restored = e.checked_model(path, "D0", "head")
                self.assertFalse(restored.weight.requires_grad)
                self.assertTrue(restored.bias.requires_grad)
                state["weight"] = torch.tensor([[float("nan")]])
                torch.save(state, path)
                with self.assertRaises(ValueError):
                    e.checked_model(path, "D0", "head")

    def test_previous_archive_digest_and_replay_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            previous = Path(tmp)
            path = previous / "eval" / "predictions.npz"
            path.parent.mkdir()
            old = np.zeros((5,) + e.CUBE, dtype=np.float32)
            truth = np.zeros(e.CUBE, dtype=np.float32)
            np.savez(path, A=old, B=old, C=old, Hu=old, truth=truth, Ham=truth)
            audit_path = previous / "metadata" / "audit.json"
            audit = {"seeds": list(s.SEEDS), "models": ["A", "B", "C", "Hu"],
                     "artifact_digests": {"predictions_sha256": s.digest(path)}}
            write_json(audit_path, audit)
            frozen = {"previous_audit_sha256": s.digest(audit_path)}
            arrays, _ = e.load_previous_predictions(previous, frozen)
            self.assertEqual(set(arrays), {"B", "C", "Hu", "truth", "Ham"})
            arrays["BR"], arrays["CR"] = old.copy(), old.copy()
            arrays["BR"][4, 33, 11, 21] = 9e-5
            self.assertLess(e.replay_errors(arrays)["BR"]["max_abs"], s.REPLAY_TOL)
            arrays["CR"][4, 33, 11, 21] = 2e-4
            with self.assertRaisesRegex(ValueError, "Historical replay failed"):
                e.replay_errors(arrays)
            np.savez(path, A=old + 1, B=old, C=old, Hu=old, truth=truth, Ham=truth)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                e.load_previous_predictions(previous, frozen)


if __name__ == "__main__":
    unittest.main()
