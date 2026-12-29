"""Synthetic checks for analog windows, source selection and signed archive validation."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(name) for name in ("numpy", "torch", "scipy")):
    import numpy as np

    from validation import check_shift_analogs as check
else:
    check = None


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class AnalogWindowsTest(unittest.TestCase):
    def test_signed_archive_rejects_wrong_fields_or_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "analogs.npz"
            data = np.zeros(check.SHAPES["forecast"], dtype=np.float64)
            np.savez(archive, forecast=data)
            table = root / "analogs.csv"
            table.write_bytes(b"test\n")
            signed_score = "a" * 64
            code = {name: "b" * 64 for name in check.SOURCE_FILES}
            doc = dict(
                version=1,
                score_review=signed_score,
                code=code,
                archive=check.audit.hash_file(archive),
                files={table.name: check.audit.hash_file(table)},
                rows=check.ROWS,
                states=check.STATES,
            )
            check.old.write_seal(root, "analogs", doc)
            with patch.object(check.replay, "hashes", return_value=code):
                self.assertTrue(np.array_equal(check.read_analogs(root, signed_score)[1], data))
                with self.assertRaisesRegex(ValueError, "binding differs"):
                    check.read_analogs(root, "c" * 64)
                np.savez(archive, forecast=data, extra=data)
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    check.read_analogs(root, signed_score)

    def test_equal_weight_grid_rms_retains_sign_cancellation(self):
        truth = np.arange(43.0)[:, None, None] * np.ones((1, 12, 3))
        sign = np.tile([-1, 1], 6)[None, :, None]
        forecast = truth + 3 * truth * sign
        delta = check.period_changes(forecast, truth, slice(0, 15), slice(20, 43))
        np.testing.assert_allclose(delta, (24, 24, 0, 72))
        delta = check.period_changes(forecast[:38], truth[:38], slice(0, 15), slice(15, 38))
        np.testing.assert_allclose(delta, (19, 19, 0, 57))

    def test_window_quantiles_epoch_holdout_leads_and_row_order(self):
        years = np.arange(139.0)[None, :, None, None]
        members = 1 + np.arange(21.0)[:, None, None, None]
        leads = 1 + np.arange(6.0)[None, None, None, :]
        signs = np.tile([-1, 1], 6)[None, None, :, None]
        truth = np.broadcast_to(2 * years, (21, 139, 12, 6))
        pred = truth + years**2 * members * leads * signs
        epochs = np.stack((pred, pred * 100))
        member_pred = np.broadcast_to(epochs, (3, 4, 5, *epochs.shape))
        soda_truth = np.broadcast_to(np.arange(88.0)[:, None, None], (88, 12, 22))
        soda = np.broadcast_to(soda_truth[50:, :, :3] * 2, check.SHAPES["forecast"])
        rows = check.rows(dict(member_truth=truth, member_pred=member_pred, truth=soda_truth), soda)
        self.assertEqual(len(rows), 144)
        self.assertEqual(
            [(r["member"], r["metric"]) for r in rows[:12]],
            [(m, metric) for m in (7, 14, 21) for metric in check.METRICS],
        )
        self.assertEqual((rows[-1]["model"], rows[-1]["arm"], rows[-1]["member"]), ("C", "SP", 21))
        factor = np.sqrt((4**2 + 5**2 + 6**2) / 3)
        # The squared-year change is 48 times the start plus a fixed, nonwrapped offset.
        start0 = np.mean(np.arange(20, 43.0) ** 2) - np.mean(np.arange(15.0) ** 2)
        for j, member in enumerate((7, 14, 21)):
            row = rows[4 * j + 3]
            self.assertEqual(row["n_windows"], 97)
            expected = member * factor * (start0 + 48 * np.array([0, 4.8, 48, 91.2, 96]))
            np.testing.assert_allclose(
                [row[k] for k in ("minimum", "q05", "median", "q95", "maximum")], expected
            )
            self.assertAlmostEqual(row["soda"], 19.0)
        self.assertAlmostEqual(rows[0]["minimum"], 48.0)
        self.assertAlmostEqual(rows[1]["soda"], 19.0)
        self.assertAlmostEqual(rows[2]["maximum"], 0.0)


if __name__ == "__main__":
    unittest.main()
