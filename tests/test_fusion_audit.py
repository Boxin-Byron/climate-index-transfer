"""Synthetic-only tests of the independent fitting-pilot auditor."""

import copy
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import scipy
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from ocean_cell.contract import digest, seal
    from ocean_fusion.model import build
    from ocean_fusion.optimization import _calibrate
    from ocean_fusion.pilot import identities
    from ocean_fusion.windows import Cell
    from validation import fusion_pilot as audit


@unittest.skipIf(torch is None, "Needs PyTorch, NumPy and SciPy")
class FusionAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_raw_months_masks_and_labels(self):
        stamps = 100 * np.arange(7)[:, None] + np.arange(36)[None, :]
        s = np.broadcast_to(stamps[:, :, None, None], (7, 36, 24, 72)).copy()
        h = s * 2
        s[:, :, 0, :2] = 0
        h[:, :, -1, :3] = 0
        labels = np.arange(7 * 12).reshape(7, 12, 1, 1)
        x, wet, energy = audit.fit_rows((s, h), labels, offset=3, stop=4)
        np.testing.assert_array_equal(x[:, :, 0, 1, 1], stamps[5:7, 27:30])
        np.testing.assert_array_equal(x[:, :, 1, 1, 1], 2 * stamps[5:7, 27:30])
        np.testing.assert_array_equal(energy, [np.mean(stamps[5:7, 27:30] ** 2),
                                               4 * np.mean(stamps[5:7, 27:30] ** 2)])
        self.assertEqual(int(wet[0, 0].sum()), 24 * 72 - 2)
        self.assertEqual(int(wet[0, 1].sum()), 24 * 72 - 3)
        self.assertEqual(audit.dates(1871, 2), [["1875-04", "1875-05", "1875-06"],
                                               ["1875-12", "1876-01", "1876-02"]])
        s[5, 27, 0, 0] = 1
        with self.assertRaisesRegex(audit.AuditError, "dry cells"):
            audit.fit_rows((s, h), labels, 3, 4)

    def test_batch_schedule_and_initial_pairing(self):
        for phase in audit.STAGES:
            self.assertEqual(audit.seed_for(phase, 1), Cell(7, 12, 42).rng(phase, 1))
        self.assertEqual(audit.checked_batches("source"), {"21": 62, "22": 30})
        self.assertEqual(audit.checked_batches("transfer"), {"16": 1, "17": 2})
        a = {"weight": torch.tensor([0., 1.])}
        self.assertTrue(audit.paired_state(a, a)["exact_tensor_equality"])
        b = {"weight": a["weight"] + 1e-6}
        near = audit.paired_state(a, b)
        self.assertFalse(near["exact_tensor_equality"])
        self.assertGreater(near["max_abs_tensor_difference"], 0)
        self.assertNotEqual(audit.state_signature(a), audit.state_signature(b))
        with self.assertRaisesRegex(audit.AuditError, "beyond tolerance"):
            audit.paired_state(a, {"weight": a["weight"] + 1e-3})

    def test_signed_artifacts_and_optimizer_records(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            for name in audit.ARTIFACTS:
                (folder / name).write_bytes(name.encode())
            code, archives = {"model": "code"}, {"source": "data"}
            receipt = dict(kind="U", cell=audit.CELL, version=1, selection_eligible=False,
                           free_coordinates=171783, threads=4, code=code, archives=archives,
                           files={name: digest(folder / name) for name in audit.ARTIFACTS},
                           runtime={"python": "3.9.0", "numpy": "1.0", "torch": "2.0"},
                           stages={"source": {}, "transfer": {}}, checks={"initial": {}, "source": {}, "transfer": {}},
                           gap_months=dict.fromkeys(("source", "inner_fit", "outer_fit"), 34),
                           seconds_total=2, calibration_seconds=1, calibration_cpu_seconds=1,
                           peak_mib=100)
            seal(folder, "pilot", receipt)
            self.assertEqual(audit.checked_receipt(folder, "U", code, archives), receipt)
            (folder / "source.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(audit.AuditError, "digest"):
                audit.checked_receipt(folder, "U", code, archives)
        clip = 1 / (math.sqrt(2) + 1e-6)
        blocks = {name: dict(gradient_norm=0.5, clipped_gradient_norm=0.5 * clip, update_norm=.01)
                  for name in audit.BLOCKS}
        diagnostics = [dict(step=i, loss=float(i), gradient_norm=math.sqrt(2),
                            clipped_gradient_norm=math.sqrt(2) * clip, basis_rotation_norm=.01,
                            blocks=blocks) for i in (1, 2, 3)]
        updates = dict(steps=3, loss=2, diagnostics=diagnostics)
        peaks = {name: dict(gradient_norm=.5, update_norm=.01) for name in audit.BLOCKS}
        stage = dict(examples=50, steps=3, seconds=1, cpu_seconds=2,
                     batch_seed=audit.seed_for("transfer", 1), block_peaks=peaks)
        self.assertEqual(audit.stage_receipt(updates, stage, "transfer"), peaks)
        tampered = copy.deepcopy(updates)
        tampered["diagnostics"][0]["gradient_norm"] = 5
        with self.assertRaisesRegex(audit.AuditError, "Global gradient norm"):
            audit.stage_receipt(tampered, stage, "transfer")
        tampered = copy.deepcopy(updates)
        tampered["diagnostics"][0]["clipped_gradient_norm"] *= .5
        for block in tampered["diagnostics"][0]["blocks"].values():
            block["clipped_gradient_norm"] *= .5
        with self.assertRaisesRegex(audit.AuditError, "clipping multiplier"):
            audit.stage_receipt(tampered, stage, "transfer")

    def test_independent_model_replays_and_calibration(self):
        rng = torch.Generator().manual_seed(912)
        wet = torch.rand(4, 2, 24, 72, generator=rng) > .1
        x = torch.where(wet[:, None], torch.randn(4, 3, 2, 24, 72, generator=rng), 0)
        u = build("U", audit.seed_for("init"))
        receipt = _calibrate(u, x, wet, 2)
        receipt["n_samples"] = 1962  # exercise the production calibration formula on synthetic inputs
        self.assertLess(audit.initialized_model("U", receipt, u.state_dict()), 1e-6)
        self.assertLess(audit.replay_calibration(u.state_dict(), receipt, x, wet), audit.TOL)
        with torch.no_grad():
            u.query.weight.normal_(std=.08, generator=rng)
            u.key.weight.normal_(std=.08, generator=rng)
        u.eval()
        for kind in ("U", "T"):
            doc = identities(u, SimpleNamespace(x=x, wet=wet))
            result = audit.replay_state(kind, u.state_dict(), x, wet, [0, 3], doc)
            self.assertLess(result["formal_replay_max_abs"], audit.TOL)
            self.assertGreater(result["same_site_output_change_rms"], 0)
            self.assertGreater(result["initial_attention_output_change_rms"], 0)


if __name__ == "__main__":
    unittest.main()
