import csv
import io
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    from validation import check_state_probe as check
except ImportError:
    check = None


@unittest.skipIf(check is None, "NumPy unavailable")
class StateProbeReviewTest(unittest.TestCase):
    def test_channel_wet_support_and_normalized_redistribution(self):
        lat = np.array([-10, -5, 0, 5, 10])
        lon = np.array([100, 120, 195, 200, 240, 280, 300])
        fields = np.zeros((21, 2, 2, len(lat), len(lon)))
        wet = np.ones((21, 2, len(lat), len(lon)), dtype=bool)
        fields[:, :, 0] = 5
        fields[:, :, 1] = 1 + 2 * (lon < 200)
        wet[0, 0, 2, 2] = False
        wet[0, 1, 1, 1] = False
        fields[0, :, 0, 2, 2] = 900
        fields[0, :, 1, 1, 1] = 900
        fields[6, :, :, :, :] = 1000
        source = SimpleNamespace(lat=lat, lon=lon, fields=fields, wet=wet)
        series = check.regional_series(source)
        np.testing.assert_allclose(series[..., 0], 5)
        area = 2 * np.cos(np.deg2rad(5)) + 1
        fraction = (2 * area - np.cos(np.deg2rad(5))) / (5 * area - np.cos(np.deg2rad(5)))
        np.testing.assert_allclose(series[0, :, 1], 1 + 2 * fraction)
        np.testing.assert_allclose(series[0, :, 2], 2 * np.sqrt(fraction * (1 - fraction)))
        np.testing.assert_allclose(series[1:, :, 1], 1.8)
        np.testing.assert_allclose(series[1:, :, 2], 2 * np.sqrt(0.4 * 0.6))
        self.assertEqual(len(check.MEMBERS), 18)
        self.assertEqual(set(range(21)) - set(check.MEMBERS), {6, 13, 20})

    def test_history_window_and_causal_features(self):
        months = np.arange(1250, dtype=float)
        member = np.stack((months, 2 * months, months**2), axis=1)
        series = np.stack((member, member + 100), axis=0)
        raw = check.feature_sets(series, 23, 1, False)
        relative = check.feature_sets(series, 23, 1, True)
        # First prediction sample has o=134; the three windows end at 134,122,119.
        c = member[132:135].mean(axis=0)
        v = member[134] - member[132]
        p = member[120:123].mean(axis=0)
        baseline = member[:120].mean(axis=0)
        np.testing.assert_allclose(raw[0][0, 0], np.r_[c, v])
        np.testing.assert_allclose(raw[1][0, 0], np.r_[c, v, p])
        c, p = c - baseline, p - baseline
        interactions = [c[1] * c[2], c[1] * p[2], p[1] * c[2], p[1] * p[2]]
        np.testing.assert_allclose(relative[2][0, 0], np.r_[c, v, p, interactions])
        np.testing.assert_allclose(relative[2][0, 0], relative[2][1, 0])
        series[0, 135:] = -1e10
        after = check.feature_sets(series, 23, 1, True)
        for old, new in zip(relative, after):
            np.testing.assert_allclose(old[0, 0], new[0, 0])

    def test_projection_avoids_excluded_members_and_late_months(self):
        fields = np.zeros((21, 1214, 2, 1, 4), dtype=np.float32)
        fields[:, :1212, 0] = 3
        fields[:, 1212:] = np.nan
        fields[[6, 13, 20]] = np.nan
        source = SimpleNamespace(
            lat=np.array([0]),
            lon=np.array([120, 195, 200, 240]),
            fields=fields,
            wet=np.ones((21, 2, 1, 4), dtype=bool),
        )
        series = check.regional_series(source)
        self.assertEqual(series.shape, (18, 1212, 3))
        np.testing.assert_allclose(series[..., 0], 3)
        self.assertTrue(np.isfinite(series).all())

    def test_fold_uses_only_training_member_targets_and_scale(self):
        held = np.arange(18) % 3 == 0
        x = np.zeros((18, 2, 3))
        x[..., 0] = [-1, 1]
        x[..., 1] = 3
        x[..., 2] = [-1e-9, 1e-9]
        y = 10 + 2 * x[..., 0]
        x[held, :, 0] = [-4, 4]
        x[held, :, 1:] = 1000
        y[held] = 1e10
        result = check.predict_fold(x, y, held)
        np.testing.assert_allclose(result, np.tile([10 - 8 / 1.01, 10 + 8 / 1.01], (6, 1)))
        y[held] = -1e10
        np.testing.assert_allclose(check.predict_fold(x, y, held), result)
        only_constant = np.ones((18, 2, 1))
        np.testing.assert_allclose(check.predict_fold(only_constant, y, held), 10)

    def test_scoring_and_review_table(self):
        years = np.arange(88, dtype=float) - 43.5
        truth = np.broadcast_to(years[None, :, None, None], check.TRUTH_SHAPE)
        forecast = np.broadcast_to(3 + 2 * truth, check.FORECAST_SHAPE)
        rows = check.table(truth, forecast)
        row = rows[0]
        self.assertEqual(
            (row["reference"], row["model"], row["fold"], row["band"]), ("raw", "basic", 0, "2-6")
        )
        self.assertEqual((row["n_members"], row["n_cells"]), (6, 60))
        self.assertAlmostEqual(row["r"], 1)
        self.assertAlmostEqual(row["sd_ratio"], 2)
        self.assertAlmostEqual(row["bias2"], 9)
        self.assertAlmostEqual(row["amplitude"], years.var())
        self.assertAlmostEqual(row["mse"], 9 + years.var())
        self.assertAlmostEqual(row["rmse"], np.sqrt(9 + years.var()))
        self.assertEqual((rows[-1]["n_members"], rows[-1]["n_cells"]), (18, 264))
        self.assertEqual(len(rows), 96)
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
        check.compare_table(stream.getvalue().encode(), rows)
        bad = [dict(r) for r in rows]
        bad[0]["amplitude"] += 5e-9
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(bad)
        with self.assertRaises(ValueError):
            check.compare_table(stream.getvalue().encode(), rows)

    def test_undefined_correlation_is_rejected(self):
        truth = np.arange(88, dtype=float)[None, :, None, None]
        with self.assertRaises(ValueError):
            check.scores(np.zeros_like(truth), truth)

    def test_prediction_reread_requires_exact_targets_and_tight_forecast_error(self):
        truth, forecast = np.array([2.0]), np.array([1.0])
        check.compare_predictions((truth, forecast + 5e-9), (truth, forecast))
        with self.assertRaises(ValueError):
            check.compare_predictions((truth + 1e-12, forecast), (truth, forecast))
        with self.assertRaises(ValueError):
            check.compare_predictions((truth, forecast + 2e-8), (truth, forecast))


if __name__ == "__main__":
    unittest.main()
