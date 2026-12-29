import csv
import io
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    from validation import check_shift_profile as check
except ImportError:
    np = check = None


@unittest.skipIf(check is None, "NumPy/SciPy unavailable")
class ProfileReviewTest(unittest.TestCase):
    def setUp(self):
        lat = np.arange(-55, 65, 5, dtype=np.float32)
        lon = np.arange(0, 360, 5, dtype=np.float32)
        fields = np.zeros((2, 60, 2, len(lat), len(lon)), dtype=np.float32)
        for member in range(2):
            for month in range(60):
                fields[member, month] = month + 1 + member
        labels = np.tile(np.arange(1, 13, dtype=np.float32), (2, 3, 1))
        wet = np.ones((2, 2, len(lat), len(lon)), dtype=bool)
        self.source = SimpleNamespace(
            name="synthetic", fields=fields, labels=labels, wet=wet, lat=lat, lon=lon
        )

    def test_support_counts_per_member_and_time(self):
        s = self.source
        s.wet[0, 0, 0, 0] = False
        s.fields[0, 13, 0, 0, 1] = 0
        row = check.support(s)[0]
        self.assertEqual(row["wet_cells"], 2 * 24 * 72 - 1)
        self.assertEqual(row["dry_to_active"], 1)
        self.assertEqual(row["wet_with_zero"], 1)
        self.assertAlmostEqual(row["zero_fraction"], 1 / (row["wet_cells"] * 60))
        self.assertEqual(row["max_abs"], 61)

    def test_calendar_regional_and_alignment(self):
        s = self.source
        series = check.regional_series(s, 0)
        np.testing.assert_allclose(series[0, 0], np.arange(1, 61), atol=1e-12)
        np.testing.assert_allclose(series[4], 0, atol=1e-12)
        rows = check.fields_rows(s, "test", 1, 2, 0, series)
        first = rows[0]
        self.assertEqual((first["lead"], first["season"], first["month"], first["n"]), (2, 1, 12, 2))
        self.assertAlmostEqual(first["mean"], 35.5)
        self.assertAlmostEqual(first["change"], 2)
        self.assertAlmostEqual(first["latest_mean"], 36.5)
        self.assertAlmostEqual(first["latest_sd"], 0.5)
        self.assertEqual(first["r"], "")
        aligned = check.alignment_rows(s, "test", 1, 2, series[3])
        self.assertEqual([r["shift"] for r in aligned[:3]], [-1, 0, 1])
        self.assertAlmostEqual(aligned[1]["proxy_mean"], 38.5)
        self.assertAlmostEqual(aligned[1]["bias"], 37.5)
        self.assertEqual(aligned[1]["r"], "")

    def test_shift_common_end_support(self):
        s = self.source
        series = check.regional_series(s, 0)[3]
        rows = check.alignment_rows(s, "test", 1, 3, series)
        for season in range(1, 13):
            counts = [r["n"] for r in rows if r["season"] == season]
            self.assertEqual(counts, [4, 4, 4] if season <= 9 else [2, 2, 2])

    def test_constant_correlation_is_undefined(self):
        self.assertEqual(check.corr(np.full(23, 0.1), np.arange(23)), "")

    def test_comparison_rejects_tampering(self):
        rows = [dict(name="sample", value=1.0)]
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerow(rows[0])
        check.check_table(stream.getvalue().encode(), rows, "test")
        with self.assertRaises(ValueError):
            check.check_table(stream.getvalue().replace("1.0", "2.0").encode(), rows, "test")

    def test_spatial_gradient_and_channel_masks(self):
        s = self.source
        east = s.lon >= 200
        s.fields[:, :, 0, :, east] += 4
        s.wet[:, 1, 11, 40] = False
        s.fields[:, :, 1, 11, 40] = 1000
        series0 = check.regional_series(s, 0)
        series1 = check.regional_series(s, 1)
        np.testing.assert_allclose(series0[4], -4, atol=1e-12)
        np.testing.assert_allclose(series1[0, 0], np.arange(1, 61), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
