"""Check paired inference on synthetic ensembles with known error and perturbations."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(k) for k in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_rank import report as r
else:
    r = None


@unittest.skipIf(r is None, "Numeric dependencies required")
class RankReport(unittest.TestCase):
    def test_known_spectrum_and_paired_differences(self):
        rng = np.random.default_rng(5)
        y = np.broadcast_to(rng.normal(size=(23, 12, 1)), (23, 12, 22))
        seeds = np.arange(-2, 3)[None, None, :, None, None, None] * 0.01
        bias = np.array([0.5, 0.3, 0.2])[:, None, None, None, None, None]
        full = np.broadcast_to(y + bias + seeds, (3, 3, 5, *y.shape))
        cut = np.broadcast_to(full[0], full.shape)
        spectrum = np.array(
            [[4, 3, 0, 0, 0, 0, 0, 0], [4, 3, 1, 1, 0, 0, 0, 0], [4, 3, 1, 1, 1, 1, 1, 1]], float
        )
        perturb = np.array([0.2, -0.2, -0.1, 0.1, 0.3, -0.3])[:, None, None, None]
        inputs = dict(
            truth=y,
            fit_truth=np.broadcast_to(rng.normal(size=(70, 12, 1)), (70, 12, 22)),
            persistence=rng.normal(size=y.shape),
            forecast=full,
            truncated=cut,
            singular=np.broadcast_to(spectrum[:, None, None, :, None, None], (3, 3, 5, 8, 12, 22)),
            thermal=full[:, :, :, None] + perturb,
            thermal_cut=cut[:, :, :, None] + perturb * 0.5,
            projection_ss=np.ones((3, 3, 5, 2, 2, 12, 22)),
            interventions=np.broadcast_to(full[:, :, :, None, None] + 0.11, (3, 3, 5, 8, 4, *y.shape)),
        )
        tables = r.calculate(inputs, draws=9)
        self.assertEqual(
            {k: len(v) for k, v in tables.items()},
            dict(
                cells=4488,
                axes=578,
                bands=119,
                comparisons=231,
                thermal=783,
                projection=72,
                extremes=72,
                directions=63,
                branch_effects=288,
                branch_shifts=1152,
            ),
        )
        for rows in tables.values():
            self.assertTrue(r.old.csv_bytes(rows))
        primary = [v for v in tables["comparisons"] if np.isfinite(v["family_lo"])]
        self.assertEqual(len(primary), 6)
        self.assertEqual({v["band"] for v in primary}, {"13-23"})
        for v in primary:
            d = -0.2 if v["model"].endswith("4") else -0.3
            for field in ("delta_rmse", "family_lo", "family_hi", "leave_one_min", "leave_one_max"):
                self.assertAlmostEqual(v[field], d)
            self.assertAlmostEqual(v["change_rms"], -d)
            self.assertEqual(v["rmse_cell_wins"], 132)
        for v in tables["thermal"]:
            self.assertAlmostEqual(v["gain"], {"heat": 1, "tilt": -0.5, "west": 1.5}[v["pattern"]])
            self.assertAlmostEqual(v["cut_rms_gain"], abs(v["gain"]) / 2)
        for v in tables["directions"]:
            if v["width"] == 4:
                for field, value in dict(
                    tail_fraction=2 / 27,
                    change_rms=0.2,
                    increment_mean=-0.2,
                    alignment=0.2,
                    increment_ms=0.04,
                    delta_mse=-0.16,
                    delta_centered_mse=0,
                    delta_bias2=-0.16,
                ).items():
                    self.assertAlmostEqual(v[field], value)
        self.assertTrue(all(abs(v["delta_rmse"] - 0.11) < 1e-12 for v in tables["branch_effects"]))

    def test_changed_replay_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            index = {str(i): f"{i:064x}" for i in range(3960)}
            lock = SimpleNamespace(control=dict(protocol="p", selection="s", inner_review="i"), heads=index)
            oh = r.base.seal(root, "forecasts", dict(version=1, control=lock.control, outer=index))
            checks = r.geo.hashes(r.CHECKER_CODE)
            r.base.seal(
                root,
                "outer_review",
                dict(
                    version=1,
                    forecasts=oh,
                    checker=checks[r.CHECKER],
                    checker_code=checks,
                    cells=3960,
                    states=11880,
                    max_abs=1e-8,
                    max_projection_rel=0.0,
                    max_checks=[0.0, 1.1e-6, 0.0],
                ),
            )
            with (
                patch.object(r.ev, "frozen", return_value=lock),
                self.assertRaisesRegex(ValueError, "independent"),
            ):
                r.verified(root, root)
