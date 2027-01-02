"""Synthetic-only tests for the independent source-screen receipt and replay audit."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import scipy
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from ocean_cell.contract import digest, seal
    from ocean_cell.training import batch_indices
    from ocean_fusion.model import build
    from ocean_fusion.optimization import _calibrate
    from ocean_fusion.source import definition
    from ocean_fusion.windows import Cell
    from validation import fusion_screen as audit


@unittest.skipIf(torch is None, "Needs PyTorch, NumPy and SciPy")
class FusionScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_independent_original_rows_and_labels(self):
        stamps = np.arange(3)[:, None] * 100 + np.arange(60)[None, :] + 1
        field = np.broadcast_to(stamps[:, :, None, None, None], (3, 60, 2, 24, 72)).copy()
        field[:, :, 1] *= 2
        field[:, :, :, 0, 0] = 0
        field = field.astype(np.float32)
        inputs = [np.concatenate([field[m, np.arange(3)[:, None] * 12 + np.arange(36), c]
                                  for m in range(3)]) for c in range(2)]
        labels = np.arange(3 * 3 * 12, dtype=np.float32).reshape(3, 3, 12)
        archive = SimpleNamespace(fields=field, wet=np.any(field[:, :12] != 0, axis=1), labels=labels)
        for lead, season in ((4, 12), (10, 1), (16, 12), (22, 1)):
            months, target = audit.row_months(lead, season)
            self.assertEqual(months[-1] + lead - 1, target)
            x, wet, y, scale = audit.read_fold(inputs, labels.reshape(-1, 12, 1, 1), archive,
                                               lead, season, (1, 3), (0, 2), 3)
            expected = np.stack((stamps[0, 12 + months], stamps[0, 24 + months],
                                 stamps[2, 12 + months], stamps[2, 24 + months]))
            np.testing.assert_array_equal(x[:, :, 0, 1, 1], expected)
            np.testing.assert_array_equal(y, labels[[0, 2], 1:3, season - 1])
            np.testing.assert_allclose(scale, np.sqrt(np.mean(expected ** 2)) * np.array([1, 2]))
            self.assertFalse(wet[:, :, 0, 0].any())
        inputs[0][1, 2, 0, 0] = 3
        with self.assertRaisesRegex(audit.AuditError, "dry-cell"):
            audit.read_fold(inputs, labels.reshape(-1, 12), archive, 22, 2, (1, 3), (0, 2), 3)

    def test_complete_scope_locked_probe_and_protocol(self):
        self.assertEqual(sum(len(audit.arms(lead)) * 5 for lead in audit.LEADS), 110)
        for lead in audit.LEADS:
            for season in audit.SEASONS:
                for seed in audit.SEEDS:
                    self.assertEqual(audit.init_seed(lead, season, seed), Cell(lead, season, seed).rng("init"))
                    for i in range(8):
                        fold, sample = audit.sample_probe(lead, season, seed, i)
                        count = 18 * (audit.FOLDS[fold][1] - audit.FOLDS[fold][0])
                        batch = torch.arange(count)[sample]
                        self.assertTrue(any(torch.equal(batch, candidate) for candidate in batch_indices(count, 16)))
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            doc = definition()
            doc.update(audit="a" * 64, archives={"CMIP5": {}})
            ph = seal(root, "protocol", doc)
            self.assertEqual(audit.protocol(root, ph), doc)
            with self.assertRaisesRegex(audit.AuditError, "protocol"):
                audit.protocol(root, "b" * 64)

    def test_initial_state_receipt_and_each_checkpoint_replay(self):
        lead, season, seed, kind = 4, 12, 42, "CNN"
        calibration = {"n_samples": 1962, "joint": {"rms": .25, "factor": 2., "zero": False}}
        model = build(kind, Cell(lead, season, seed).rng("init")).eval()
        with torch.no_grad():
            model.first.weight.mul_(2.)
        layout = model.state_dict()
        self.assertEqual(audit.state_signature(layout), audit.state_signature(
            audit.expected_initial(kind, lead, season, seed, calibration)))
        x = torch.zeros(1, 3, 2, 24, 72)
        wet = torch.ones(1, 2, 24, 72, dtype=torch.bool)
        scale = np.ones(2, dtype=np.float32)
        data = {}
        for fold, size in (("fit", 109), ("late", 25)):
            n = 18 * size
            data[fold] = x.expand(n, -1, -1, -1, -1), wet.expand(n, -1, -1, -1), np.zeros((18, size))
        with tempfile.TemporaryDirectory() as where:
            folder = Path(where)
            torch.save(layout, folder / "initial.pt")
            arrays = dict(fit_truth=data["fit"][2], truth=data["late"][2], optimization_loss=np.zeros(32),
                          probe=np.zeros((2, 4)), fit=np.zeros((8, 18, 109)), late=np.zeros((8, 18, 25)))
            for i, epoch in enumerate(audit.EPOCHS):
                with torch.no_grad():
                    model.head.bias.fill_(i + 1)
                torch.save(model.state_dict(), folder / f"state-{epoch:02d}.pt")
                arrays["fit"][i] = arrays["late"][i] = i + 1
            np.savez(folder / "trajectory.npz", **arrays)
            doc = dict(id="L04/S12/42/CNN", protocol="a" * 64, scale=scale.tolist(), epochs=list(audit.EPOCHS),
                       updates=32 * 92, initialization=audit.state_signature(torch.load(
                           folder / "initial.pt", weights_only=True)), calibration=calibration,
                       history=[dict(epoch=e, fit_mse=(i + 1.) ** 2, late_mse=(i + 1.) ** 2, wall_seconds=i + 1.)
                                for i, e in enumerate(audit.EPOCHS)], elapsed=9., peak_mib=1.,
                       artifacts={p.name: digest(p) for p in folder.iterdir()})
            seal(folder, "done", doc)
            _, _, maximum, scale_error, initial_error = audit.audit_arm(folder, "a" * 64, lead, season, seed, kind, data, scale)
            self.assertEqual((maximum, scale_error, initial_error), (0., 0., 0.))
            with self.assertRaisesRegex(audit.AuditError, "RMS"):
                audit.audit_arm(folder, "a" * 64, lead, season, seed, kind, data, scale * 2)
            doc["history"][1]["fit_mse"] += 1.
            (folder / "done.json").unlink()
            (folder / "done.sha256").unlink()
            seal(folder, "done", doc)
            with self.assertRaisesRegex(audit.AuditError, "Recorded objective"):
                audit.audit_arm(folder, "a" * 64, lead, season, seed, kind, data, scale)
            doc["history"][1]["fit_mse"] -= 1.
            (folder / "done.json").unlink()
            (folder / "done.sha256").unlink()
            seal(folder, "done", doc)
            # A freshly re-sealed but semantically wrong checkpoint must fail the replay.
            with torch.no_grad():
                model.head.bias.fill_(20.)
            torch.save(model.state_dict(), folder / "state-32.pt")
            doc["artifacts"]["state-32.pt"] = digest(folder / "state-32.pt")
            with self.assertRaisesRegex(ValueError, "Artifact digest mismatch"):
                audit.audit_arm(folder, "a" * 64, lead, season, seed, kind, data, scale)
            (folder / "done.json").unlink()
            (folder / "done.sha256").unlink()
            seal(folder, "done", doc)
            with self.assertRaisesRegex(audit.AuditError, "forecast replay"):
                audit.audit_arm(folder, "a" * 64, lead, season, seed, kind, data, scale)

    def test_all_calibrated_initial_layouts(self):
        lead, season, seed = 16, 12, 44
        x = torch.randn(2, 3, 2, 24, 72, generator=torch.Generator().manual_seed(123))
        wet = torch.ones(2, 2, 24, 72, dtype=torch.bool)
        for kind in ("U", "local", "static", "CNN"):
            model = build(kind, Cell(lead, season, seed).rng("init"))
            calibration = _calibrate(model, x, wet, 2)
            calibration["n_samples"] = 1962
            variants = ("U", "T", "cut") if kind == "U" else (kind,)
            for variant in variants:
                state = audit.expected_initial(variant, lead, season, seed, calibration)
                self.assertEqual(audit.state_signature(state), audit.state_signature(model.state_dict()))


if __name__ == "__main__":
    unittest.main()
