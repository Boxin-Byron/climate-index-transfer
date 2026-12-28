"""Aggregate-only development diagnostics with synthetic archives."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(k) for k in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_geo import report as r
else:
    r = None


@unittest.skipIf(r is None, "NumPy, SciPy and PyTorch required")
class DevelopmentReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = r.initialize()
        rng = np.random.default_rng(138)
        x["fit_truth"][:] = rng.normal(size=(70, 12, 1))
        x["truth"][:] = rng.normal(size=(23, 12, 1))
        x["persistence"][:] = rng.normal(size=(23, 12, 22))
        for key in ("previous", "forecast", "source", "fit_pred"):
            y = x["fit_truth"] if key == "fit_pred" else x["truth"]
            x[key][:] = 0.4 * y + rng.normal(size=x[key].shape) * 0.5
        for j, gain in enumerate((1.2, -0.3)):
            for k, d in enumerate((1, -1)):
                x["thermal"][:, :, 2 * j + k] = x["forecast"] + d * 0.2 * gain
        x["interventions"][:] = (
            x["forecast"][:, :, None, None] + rng.normal(size=x["interventions"].shape) * 0.3
        )
        x["projection_ss"][:, :, :, 0] = 3.0
        x["projection_ss"][:, :, :, 1] = 4.0
        cls.arrays = x

    def test_counts_and_heat_signs(self):
        tables = r.calculate(self.arrays, draws=4)
        self.assertEqual(
            {k: len(v) for k, v in tables.items()},
            dict(
                cells=2904,
                axes=374,
                bands=77,
                comparisons=105,
                branch_effects=96,
                branch_shifts=384,
                branch_cells=6336,
                thermal=156,
                projection=24,
                agreement=24,
                extremes=48,
            ),
        )
        for name, rows in tables.items():
            encoded = r.csv_bytes(rows)
            self.assertEqual(len(encoded.splitlines()), len(rows) + 1, name)
            self.assertNotIn(b",nan", encoded)
        for row in tables["thermal"]:
            expected = 1.2 if row["pattern"] == "heat" else -0.3
            self.assertAlmostEqual(row["gain"], expected)
            self.assertEqual(row["unanimous_cells"], row["n_cells"])
            self.assertEqual(row["positive_cells"], row["n_cells"] if expected > 0 else 0)
        for row in tables["projection"]:
            self.assertAlmostEqual(row["relative_skill"], 0.25)

    def test_thresholds_from_fitting_only(self):
        x = dict(self.arrays)
        x["fit_truth"] = np.zeros_like(x["fit_truth"])
        x["fit_truth"][:35] = -1.0
        x["fit_truth"][35:] = 1.0
        x["truth"] = np.zeros_like(x["truth"])
        x["truth"][:3, 0] = 1.5
        x["truth"][4, 1] = 2.5
        x["truth"][5, 2] = -2.0
        x["forecast"] = np.broadcast_to(0.5 * x["truth"], x["forecast"].shape)
        x["previous"] = x["forecast"]
        rows = r.extremes(x)
        for row in rows:
            self.assertAlmostEqual(row["amplitude_ratio"], 0.5)
            self.assertEqual(row["n_target_windows"], 4 if row["state"] == "warm" else 1)
            self.assertAlmostEqual(row["observed_amplitude"], 2.0)
        x["fit_truth"][:, 0, :] = 0.1
        self.assertTrue(
            all(row["n_undefined_seasons"] == 1 and row["n_target_windows"] == 1 for row in r.extremes(x))
        )
        x["truth"][:] = 0.0
        self.assertTrue(all(np.isnan(z["amplitude_ratio"]) and z["n_cells"] == 0 for z in r.extremes(x)))

    def test_signed_old_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ph = "a" * 64
            orig = dict(
                splits={"fit": [2, 72], "validation": [77, 100]},
                config={"pre_epochs": [1, 2], "ft_epochs": [0, 1]},
            )
            choice = dict(primary="C", chosen={q: dict(pre_epoch=1, ft_epoch=0) for q in "ABC"})
            with patch.object(r.base, "read_protocol", return_value=(orig, ph)):
                with patch.object(r.base, "read_selection", return_value=(choice, r.REFERENCE)):
                    r.reference(folder)
                    choice["primary"] = "A"
                    with self.assertRaises(ValueError):
                        r.reference(folder)
                with patch.object(r.base, "read_selection", return_value=(choice, "c" * 64)):
                    with self.assertRaises(ValueError):
                        r.reference(folder)

    def test_aggregate_uniqueness_and_inputs(self):
        rows = r.agreement(self.arrays)
        self.assertEqual(len(rows), 24)
        with self.assertRaises(ValueError):
            r.csv_bytes([dict(k=7), dict(y=8)])
        with self.assertRaises(ValueError):
            r.csv_bytes([])

    def test_review_checks_match_independent_field_names(self):
        from validation import replay_geo_outer as oracle

        meta = dict(selection="a" * 64, protocol="b" * 64, inner_review="c" * 64)
        freeze = "f" * 64
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            closing = dict(
                version=1,
                freeze=freeze,
                control=meta,
                paths=list(r.p.PATHS),
                shifts=list(r.p.SHIFTS),
                thermal=list(r.p.THERMAL),
                projection_ridge=0.1,
                heat=0.2,
                outer={r.base.key(*t): "1" * 64 for t in r.base.tasks()},
            )
            outer_hash = r.base.seal(root, "forecasts", closing)
            parts = {f"p{i}": r.base.seal(root / "review", f"p{i}", dict(identifier=i)) for i in range(4)}
            review = dict(
                version=1,
                protocol_sha256=meta["protocol"],
                selection_sha256=meta["selection"],
                inner_review_sha256=meta["inner_review"],
                freeze_sha256=freeze,
                forecasts_sha256=outer_hash,
                checker_sha256=r.base.digest(r.base.REPO / r.CHECKER),
                checker_code=r.c.hashes(oracle.CHECKER_CODE),
                parts=4,
                part_sha256=parts,
                cells=3960,
                states=3960,
                fit_predictions=277200,
                source_predictions=91080,
                forecasts=91080,
                persistence=91080,
                projection_ss=15840,
                intervention_predictions=2914560,
                thermal_predictions=364320,
                max_abs_by_field=dict.fromkeys(oracle.FIELDS, 0.0),
                max_abs=0.0,
                max_projection_rel=0.0,
            )
            h = r.base.seal(root, "outer_review", review)
            self.assertEqual(r.verify_review(root, meta, freeze)[2], h)
            (root / "review" / "p1.sha256").write_text("e" * 64, encoding="ascii")
            with self.assertRaises(ValueError):
                r.verify_review(root, meta, freeze)


if __name__ == "__main__":
    unittest.main()
