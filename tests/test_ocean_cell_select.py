"""Verify that the early stop follows ensemble skill rather than the best seed."""

import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from ocean_cell import contract as c
    from ocean_cell import select as s


@unittest.skipIf(np is None, "NumPy unavailable")
class Selection(unittest.TestCase):
    def test_ensemble_first_and_equal_cell_weights(self):
        obs = np.broadcast_to(np.arange(23, dtype=float)[:, None, None], (23, 12, 22)).copy()
        means = obs.copy()
        means[..., :6] += 2
        members = np.stack([means + 1, means - 1])
        q = s.member_statistics(members, obs)
        self.assertAlmostEqual(q["ensemble_rmse"], 6 / 22 * 2)
        self.assertAlmostEqual(q["mean_seed_val_rmse"], (6 * 2 + 16) / 22)
        self.assertAlmostEqual(q["ensemble_r"], 1)
        self.assertAlmostEqual(q["spread_mse"], 1)
        self.assertAlmostEqual(q["ensemble_mse"] + q["spread_mse"], q["member_mse"])
        self.assertEqual(q["rmse_8_19"], 0)
        members[..., -1] = 0.1
        q = s.member_statistics(members, obs)
        self.assertEqual(q["ensemble_r"], "")
        self.assertEqual(q["r_13_23"], "")
        self.assertAlmostEqual(q["r_8_19"], 1)
        obs[..., :] = 0.1
        self.assertEqual(s.member_statistics(members, obs)["ensemble_sd_ratio"], "")

    def test_rank_by_ensemble_with_exact_ties(self):
        rows = [
            dict(
                model=m,
                pre_epoch=p,
                ft_epoch=e,
                selected=0,
                primary=0,
                ensemble_rmse=r,
                mean_seed_val_rmse=10 - r,
            )
            for m, p, e, r in [
                ("A", 1, 1, 0.2),
                ("A", 2, 0, 0.2),
                ("B", 4, 0, 0.1),
                ("C", 2, 6, 0.1),
                ("C", 2, 0, 0.1),
            ]
        ]
        picked, primary = s.choose(rows, ["A", "B", "C"])
        self.assertEqual(primary, "C")
        self.assertEqual(picked["A"], dict(pre_epoch=1, ft_epoch=1))
        self.assertEqual(picked["C"], dict(pre_epoch=2, ft_epoch=0))
        self.assertEqual(sum(row["selected"] for row in rows), 3)
        self.assertEqual(sum(row["primary"] for row in rows), 1)
        rows[-1]["ensemble_rmse"] = np.nan
        with self.assertRaises(ValueError):
            s.choose(rows, ["A", "B", "C"])

    def test_training_validation_reversal_and_axis_lengths(self):
        cfg = {"pre_epochs": [1, 2], "ft_epochs": [0, 1, 3]}
        y = np.zeros((23, 12, 22))
        x = np.ones((5, 2, 3) + y.shape)
        fit = np.ones((5, 2, 3, 12, 22))
        curve = np.ones((5, 2, 12, 22))
        curve[:, 1] = 0.4
        fit[:, :, 1:] = 0.9
        fit[:, :, 2] = 0.8
        x[:3, :, 1:] = 2
        x[:3, :, 2] = 1.5
        rows, curves = s.summarize("C", x, fit, y, curve, cfg)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[1]["fit_down_val_up"], 3 * 264)
        self.assertEqual(rows[2]["fit_down_val_up"], 0)
        self.assertEqual(rows[2]["fit_down_val_up_from_zero"], 3 * 264)
        self.assertAlmostEqual(curves[1]["mean_cmip_mse"], 0.4)
        with self.assertRaises(ValueError):
            s.summarize("C", x[:-1], fit, y, curve, cfg)

    def test_coverage_rejects_incomplete_and_active_work(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = dict(models=["A"], leads=[2], seasons=[1], seeds=[42])
            d = root / "dev/A/L02/S01"
            d.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                s.coverage(root, doc)
            (d / "42").mkdir()
            (d / ".42.lock").touch()
            (d / ".42.work.failed.102").mkdir()
            s.coverage(root, doc)
            (d / ".42.work").mkdir()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                s.coverage(root, doc)

    def test_full_grid_in_memory_rejects_one_mismatched_target_and_duplicate_weight(self):
        doc = c.definition()
        doc["config"] = {"pre_epochs": [1], "ft_epochs": [0, 1]}
        doc["seeds"] = [42]
        y = np.arange(23, dtype=float)

        def sha(path):
            return sha256(path.as_posix().encode()).hexdigest()

        def check(root, doc, h, m, l, k, seed, expected_sha=None):
            ck = c.cell_dir(root, "develop", m, l, k, seed)
            return dict(artifacts={"pre01.pt": sha(ck / "pre01.pt"), "dev.npz": sha(ck / "dev.npz")})

        def arrays(path, *args):
            bias = 0 if "C" in path.parts else 1
            return dict(
                pred=np.stack([y + 2, y + bias])[None],
                truth=y,
                fit_rmse=np.array([[2.0, 1.0]]),
                cmip_mse=np.ones(1),
            )

        with (
            patch.object(s, "coverage"),
            patch.object(c, "digest", side_effect=sha),
            patch.object(c, "check_dev", side_effect=check),
            patch.object(c, "dev_arrays", side_effect=arrays),
        ):
            sel, table, curve = s.compute_selection(Path("dummy"), doc, "a" * 64)
            self.assertEqual(sel["primary"], "C")
            self.assertEqual(len(sel["development"]), 792)
            self.assertEqual(sel["chosen"]["C"], dict(pre_epoch=1, ft_epoch=1))
            self.assertEqual(len(list(csv.DictReader(table.decode().splitlines()))), 6)
            self.assertEqual(len(curve.decode().splitlines()), 4)

            def mismatch(path, *args):
                obj = arrays(path)
                if "L03" in path.parts:
                    obj["truth"] = y + 1
                return obj

            with (
                patch.object(c, "dev_arrays", side_effect=mismatch),
                self.assertRaisesRegex(ValueError, "target differs"),
            ):
                s.compute_selection(Path("dummy"), doc, "a" * 64)
            with (
                patch.object(
                    c, "check_dev", return_value={"artifacts": {"pre01.pt": "a" * 64, "dev.npz": "b" * 64}}
                ),
                self.assertRaisesRegex(ValueError, "Duplicate"),
            ):
                s.compute_selection(Path("dummy"), doc, "a" * 64)


if __name__ == "__main__":
    unittest.main()
