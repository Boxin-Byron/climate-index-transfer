"""Synthetic checks for the frozen ensemble decomposition."""

import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from scripts import memory_spread as spread


@unittest.skipIf(np is None, "NumPy is not installed")
class SpreadTests(unittest.TestCase):
    def test_enumerated_subsets_and_cancellation(self):
        truth = np.arange(4.0, dtype=np.float64).reshape(4, 1, 1)
        offsets = np.array([-2.0, -1.0, 1.0, 2.0, 3.0])[:, None, None, None]
        pred = truth[None] + offsets
        mask = np.ones((1, 1), dtype=bool)
        result = spread.decompose(pred, truth, mask)
        self.assertAlmostEqual(result["mean_member_mse"], result["ensemble_mse"] + result["spread_mse"])
        for k in (1, 5):
            actual = np.mean(
                [
                    np.mean((pred[list(indices)].mean(axis=0) - truth) ** 2)
                    for indices in itertools.combinations(range(5), k)
                ]
            )
            self.assertAlmostEqual(actual, result["expected_mse_k%d" % k])
        cancel = spread.decompose(pred[[0, 3]], truth, mask)
        self.assertAlmostEqual(cancel["ensemble_mse"], 0.0)
        self.assertAlmostEqual(cancel["spread_mse"], 4.0)
        self.assertAlmostEqual(cancel["mean_bias"], 0.0)
        self.assertTrue(np.isnan(result["expected_mse_k10"]))

    def test_interior_subset_enumeration(self):
        rng = np.random.default_rng(17)
        truth = rng.normal(size=(8, 2, 3))
        pred = rng.normal(size=(7, 8, 2, 3))
        mask = np.ones((2, 3), bool)
        row = spread.decompose(pred, truth, mask)
        enumerated = np.mean(
            [
                np.mean((pred[list(indices)].mean(axis=0) - truth) ** 2)
                for indices in itertools.combinations(range(7), 5)
            ]
        )
        self.assertAlmostEqual(row["expected_mse_k5"], enumerated)
        self.assertAlmostEqual(row["mean_member_mse"], row["ensemble_mse"] + row["spread_mse"])

    def test_ratios_and_undefined(self):
        truth = np.array([0.0, 1.0, 2.0])[:, None, None]
        pred = np.stack([truth * 0.5 + 1, truth * 0.5 - 1])
        row = spread.decompose(pred, truth, np.ones((1, 1), bool))
        self.assertAlmostEqual(row["sd_ratio"], 0.5)
        self.assertAlmostEqual(row["r"], 1.0)
        self.assertAlmostEqual(row["mean_bias"], -0.5)
        constant = np.ones((3, 1, 1))
        row = spread.decompose(constant[None], constant, np.ones((1, 1), bool))
        self.assertTrue(np.isnan(row["r"]))
        self.assertEqual(row["n_r_undefined"], 1)
        self.assertEqual(row["n_sd_ratio_undefined"], 1)
        self.assertEqual(row["expected_mse_k1"], 0.0)
        for years in (3, 23, 34):
            constant = np.full((years, 1, 1), 0.1)
            row = spread.decompose(constant[None], constant, np.ones((1, 1), bool))
            self.assertEqual(row["pred_sd"], 0.0)
            self.assertEqual(row["obs_sd"], 0.0)
            self.assertEqual(row["n_r_undefined"], 1)
            self.assertEqual(row["n_sd_ratio_undefined"], 1)
            varying = np.arange(years, dtype=float)[:, None, None]
            row = spread.decompose(constant[None], varying, np.ones((1, 1), bool))
            self.assertEqual(row["n_r_undefined"], 1)

    def test_invalid_and_mismatch(self):
        pred = np.ones((5, 3, 2, 2))
        truth = np.ones((3, 2, 2))
        mask = np.ones((2, 2), bool)
        for p, t, m in (
            (pred[:, :-1], truth, mask),
            (pred, truth, ~mask),
            (pred * np.nan, truth, mask),
            (pred, truth, mask.astype(int)),
        ):
            with self.assertRaises(ValueError):
                spread.decompose(p, t, m)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            root.mkdir()
            output = root / "development_spread.csv"
            output.write_text("keep")
            with self.assertRaises(ValueError):
                spread.run(root, Path(tmp) / "old", "development", output)
            self.assertEqual(output.read_text(), "keep")
            with self.assertRaises(ValueError):
                spread.run(root, Path(tmp), "members", root / "member_spread.csv")
            with self.assertRaises(ValueError):
                spread.run(root, Path(tmp) / "old", "invalid", root / "member_spread.csv")
            with self.assertRaises(ValueError):
                spread.run(root, root, "members", root / "members_spread.csv")

    def test_calendar(self):
        bands = dict(spread.masks())
        self.assertEqual([int(bands[k].sum()) for k in bands], [264, 144, 132, 36])
        for s in range(1, 13):
            for lead in range(2, 24):
                origin = (s - lead) % 12 + 1
                self.assertEqual(
                    bool(bands["JAS_8-19"][s - 1, lead - 2]), 8 <= lead <= 19 and 7 <= origin <= 9
                )

    def test_historical_mismatch_rejected(self):
        cube = (34, 12, 22)
        current = {
            "B": np.zeros((40,) + cube),
            "C": np.zeros((40,) + cube),
            "Ham": np.zeros(cube),
            "truth": np.zeros(cube),
        }
        old = {
            "B": np.zeros((5,) + cube),
            "C": np.zeros((5,) + cube),
            "Ham": np.zeros(cube),
            "truth": np.zeros(cube),
        }
        old["B"][0, 0, 0, 0] = 1
        shapes = {k: list(v.shape) for k, v in current.items()}
        with (
            patch.object(
                spread.member_audit,
                "verify_manifests",
                return_value=({}, {"shapes": shapes, "predictions_sha256": "sha"}),
            ),
            patch.object(spread, "signed_arrays", side_effect=[current, old]),
            patch.object(
                spread.audit,
                "json_file",
                return_value={"models": ["B", "C"], "artifact_digests": {"predictions_sha256": "sha"}},
            ),
        ):
            with self.assertRaises(ValueError):
                list(spread.members(Path("run"), Path("old")))


if __name__ == "__main__":
    unittest.main()
