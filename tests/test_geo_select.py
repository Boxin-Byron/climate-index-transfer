"""Synthetic checks of inner-only selection, paired bootstrap and immutable receipts."""

import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from ocean_geo import select as s


@unittest.skipIf(np is None, "NumPy unavailable")
class Selection(unittest.TestCase):
    def test_ensemble_first_equal_cell_metric_and_fit(self):
        y = np.tile(np.arange(15.0)[:, None], (1, 2))
        y_fit = np.tile(np.arange(50.0)[:, None], (1, 2))
        offsets = np.arange(-2.0, 3.0)[:, None, None]
        pred = y + np.array([0.0, 4.0]) + offsets
        fit = y_fit + np.array([0.0, 2.0]) + offsets
        metrics, error = s.member_statistics(pred, fit, y, y_fit)
        self.assertAlmostEqual(metrics["rmse"], 2.0)
        self.assertAlmostEqual(metrics["mean_seed_rmse"], 2.6)
        self.assertAlmostEqual(metrics["mean_fit_rmse"], 1.0)
        self.assertAlmostEqual(metrics["r"], 1.0)
        self.assertAlmostEqual(metrics["bias"], 2.0)
        self.assertAlmostEqual(metrics["sd_ratio"], 1.0)
        self.assertEqual(metrics["n_cells"], 2)
        np.testing.assert_array_equal(error, np.tile([0.0, 16.0], (15, 1)))
        pred[:, :, 0] = 0.1
        self.assertEqual(s.member_statistics(pred, fit, y, y_fit)[0]["r"], "")

    def test_block_draws_are_circular_synchronous_and_cellwise(self):
        indices = s.bootstrap_indices()
        starts = np.random.default_rng(20261228).integers(0, 15, size=(10000, 5))
        np.testing.assert_array_equal(indices, ((starts[..., None] + np.arange(3)) % 15).reshape(10000, 15))
        self.assertTrue(np.any((indices[:, :-1] == 14) & (indices[:, 1:] == 0)))
        weights = s.bootstrap_weights(indices[:20])
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)
        squared = np.arange(45.0).reshape(15, 3) ** 2
        expected = np.sqrt(squared[indices[:20]].mean(axis=1)).mean(axis=1)
        np.testing.assert_allclose(s.bootstrap_rmse(squared, weights), expected, rtol=0, atol=1e-12)

    def test_preference_and_paired_se(self):
        rows = [
            dict(pre_epoch=pre, mode=mode, rmse=rmse)
            for pre, mode, rmse in (
                (1, "source", 0.9),
                (1, "ridge", 0.8),
                (4, "source", 0.82),
                (4, "ridge", 0.81),
            )
        ]
        common = np.repeat([0.4, 1.2], 10)
        contrast = np.tile([-0.04, 0.04], 10)
        draws = [common + 0.1, common, common + contrast, common + contrast]
        self.assertEqual(s.choose_band(rows, draws), dict(pre_epoch=4, mode="source"))
        self.assertEqual([r["minimum"] for r in rows], [0, 1, 0, 0])
        self.assertEqual([r["eligible"] for r in rows], [0, 1, 1, 1])
        self.assertAlmostEqual(rows[2]["paired_se"], np.std(contrast, ddof=1))
        for row in rows:
            row["rmse"] = 1.0
        self.assertEqual(s.choose_band(rows, [common] * 4), dict(pre_epoch=1, mode="source"))
        self.assertEqual(sum(r["selected"] for r in rows), 1)

    def test_coverage_rejects_incomplete_extra_and_active_cells(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "dev/A/L02/S01"
            path.mkdir(parents=True)
            with patch.multiple(s.c, MODELS=("A",), LEADS=(2,), SEASONS=(1,), SEEDS=(42,)):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    s.coverage(root)
                (path / "42").mkdir()
                (path / ".42.lock").touch()
                (path / ".42.work.failed.123").mkdir()
                s.coverage(root)
                (path / ".42.work").mkdir()
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    s.coverage(root)
                (path / ".42.work").rmdir()
                (path / "43").mkdir()
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    s.coverage(root)

    def test_load_truth_uses_verified_truncated_source(self):
        labels = np.arange(72 * 12).reshape(1, 72, 12)
        archive = object()
        protocol = {"archives": {"SODA": {}}}
        with patch.object(s, "load_verified_archive", return_value=archive) as verify:
            with patch.object(s.c, "inner_source", return_value=SimpleNamespace(labels=labels)) as truncate:
                y = s.load_inner_truth(Path("synthetic"), protocol)
        verify.assert_called_once_with(Path("synthetic"), protocol, "SODA")
        truncate.assert_called_once_with(archive)
        np.testing.assert_array_equal(y, np.r_[labels[0, 2:52], labels[0, 57:72]].astype("<f4"))

    def test_complete_selection_recovery_and_tamper(self):
        truth = np.arange(65 * 12, dtype="<f4").reshape(65, 12)
        ph = "a" * 64

        def receipt(root, key, signature):
            y = truth[:, key.season - 1].astype(np.float64)
            forecast = y + np.array([[2.0, 1.0], [1.0, 0.0]])[:, :, None]
            ident = s.base.key(key.model, key.lead, key.season, key.seed)
            h = sha256(ident.encode()).hexdigest()
            record = dict(
                artifacts={f"pre{p:02d}.pt": sha256(f"{ident}/{p}".encode()).hexdigest() for p in s.c.PRE}
            )
            return (
                record,
                h,
                dict(
                    truth=y, fit_pred=forecast[..., :50], pred=forecast[..., 50:], epoch_mse=np.arange(4.0)
                ),
            )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(s, "coverage"), patch.object(s.c, "inner_receipt", side_effect=receipt):
                doc, table, curve = s.compute_selection(root, ph, truth)
            self.assertEqual(len(doc["development"]), 3960)
            self.assertEqual(len(doc["chosen"]), 3)
            for bands in doc["chosen"].values():
                self.assertEqual(
                    bands, {s.band_name(b): {"pre_epoch": 4, "mode": "ridge"} for b in s.c.BANDS}
                )
            self.assertEqual(len(list(csv.DictReader(table.decode().splitlines()))), 36)
            self.assertEqual(len(list(csv.DictReader(curve.decode().splitlines()))), 12)

            # Reproduce interruption between the two selection seal files.
            s.base.publish(root / "inner.csv", table)
            s.base.publish(root / "learning.csv", curve)
            s.base.publish(root / "selection.json", s.base.encode(doc))
            with patch.object(s.c, "protocol", return_value=({}, ph)):
                with patch.object(s, "load_inner_truth", return_value=truth):
                    with patch.object(s, "compute_selection", return_value=(doc, table, curve)):
                        picked, digest = s.run(root, Path("synthetic"))
                        self.assertEqual((picked, digest), s.read_selection(root, ph))
                        self.assertEqual((picked, digest), s.run(root, Path("synthetic")))
                        (root / "inner.csv").write_bytes(table + b"\n")
                        with self.assertRaises(ValueError):
                            s.read_selection(root, ph)
                        with self.assertRaisesRegex(ValueError, "Conflicting"):
                            s.run(root, Path("synthetic"))

            def wrong_truth(root, key, signature):
                record, h, a = receipt(root, key, signature)
                a["truth"][0] += 1
                return record, h, a

            with patch.object(s, "coverage"), patch.object(s.c, "inner_receipt", side_effect=wrong_truth):
                with self.assertRaisesRegex(ValueError, "Incorrect inner target"):
                    s.compute_selection(root, ph, truth)

            def duplicate(root, key, signature):
                record, h, a = receipt(root, key, signature)
                record["artifacts"]["pre01.pt"] = "b" * 64
                return record, h, a

            with patch.object(s, "coverage"), patch.object(s.c, "inner_receipt", side_effect=duplicate):
                with self.assertRaisesRegex(ValueError, "Duplicate cell checkpoint"):
                    s.compute_selection(root, ph, truth)


if __name__ == "__main__":
    unittest.main()
