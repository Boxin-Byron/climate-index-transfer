"""Synthetic checks. Run python -B test_indices.py; no files or network needed."""
import unittest

import numpy as np

from build_labels import stitch
from climate_indices import BOXES, area_mean, area_weights, climate_indices, seasonal_labels


class SphericalBoxes(unittest.TestCase):
    def setUp(self):
        self.lat = np.arange(-55, 61, 5)
        self.lon = np.arange(0, 360, 5)
        self.wet = np.ones((24, 72), dtype=bool)
        self.zero = np.zeros((3, 24, 72))

    def test_integrated_area_and_cell_counts(self):
        for key, count in zip(("NINO34", "ATL3", "TNA", "DMI_W", "DMI_E"), (33, 15, 45, 25, 15)):
            south, north, west, east = BOXES[key]
            w = area_weights(self.lat, self.lon, BOXES[key])
            self.assertEqual(np.count_nonzero(w), count)
            sr = np.radians(east - west) * (np.sin(np.radians(north)) - np.sin(np.radians(south)))
            self.assertAlmostEqual(w.sum(), sr, places=13)

    def test_partial_cells_crossing_greenwich(self):
        w = area_weights(self.lat, self.lon, BOXES["ATL3"])
        # The zero meridian and 20W centres each contribute a half cell.
        self.assertAlmostEqual(w[:, 0].sum() / w.sum(), 0.125)
        self.assertAlmostEqual(w[:, 68].sum() / w.sum(), 0.125)
        self.assertEqual(w[:, 1].sum(), 0)
        equatorial_fraction = np.sin(np.radians(2.5)) / np.sin(np.radians(3))
        self.assertAlmostEqual(w[11, :].sum() / w.sum(), equatorial_fraction)
        np.testing.assert_allclose(w, area_weights(self.lat, self.lon, (-3, 3, 340, 360)))

    def test_dateline_and_area_of_sphere(self):
        lat = np.arange(-89, 90, 2)
        lon = np.arange(-179, 180, 2)
        self.assertAlmostEqual(area_weights(lat, lon, (-90, 90, -180, 180)).sum(), 4 * np.pi)
        w = area_weights(lat, lon, (-5, 5, 170, -170))
        self.assertAlmostEqual(w[:, :5].sum(), w[:, -5:].sum())
        self.assertAlmostEqual(w[:, 5:-5].sum(), 0)

    def test_flipped_grid_and_longitude_change(self):
        x = np.random.default_rng(42).normal(size=self.zero.shape)
        ref = climate_indices(x, self.lat, self.lon, ocean_mask=self.wet)
        lon = (self.lon + 180) % 360 - 180
        order = np.argsort(lon)[::-1]
        test = climate_indices(x[:, ::-1, :][:, :, order], self.lat[::-1], lon[order],
                               ocean_mask=self.wet[::-1, :][:, order])
        for name in ref:
            np.testing.assert_allclose(test[name], ref[name], atol=1e-12)

    def test_sign_and_static_ocean_support(self):
        x = self.zero.copy()
        west = area_weights(self.lat, self.lon, BOXES["DMI_W"]) > 0
        east = area_weights(self.lat, self.lon, BOXES["DMI_E"]) > 0
        x[:, west], x[:, east] = 2.5, 0.75
        self.wet[11, 22] = False
        x[:, 11, 22] = np.nan
        result = climate_indices(x, self.lat, self.lon, ocean_mask=self.wet)
        np.testing.assert_allclose(result["DMI"], [1.75] * 3)
        np.testing.assert_array_equal(result["TNA"], 0)

    def test_missing_expected_ocean_is_not_renormalized(self):
        x = np.ma.array(self.zero.copy())
        x[1, 11, 0] = np.ma.masked
        x[2, 11, 68] = np.nan
        self.assertEqual(np.ma.count_masked(x), 1)
        y = area_mean(x, self.lat, self.lon, BOXES["ATL3"], ocean_mask=self.wet)
        np.testing.assert_allclose(y, [0, np.nan, np.nan], equal_nan=True)

    def test_rejects_partial_or_ambiguous_inputs(self):
        with self.assertRaises(ValueError):
            area_weights(self.lat, self.lon[1:], BOXES["ATL3"])
        with self.assertRaises(ValueError):
            area_weights(self.lat[11:], self.lon, BOXES["NINO34"])
        with self.assertRaises(ValueError):
            area_weights(self.lat, np.arange(0, 361, 5), BOXES["NINO34"])
        with self.assertRaises(ValueError):
            area_weights(self.lat, np.delete(self.lon, 5), BOXES["NINO34"])
        with self.assertRaises(ValueError):
            climate_indices(self.zero, self.lat, self.lon, ocean_mask=~self.wet)
        with self.assertRaises(ValueError):
            climate_indices(self.zero, self.lat, self.lon, ocean_mask=self.wet.astype(float))


class TimeAxis(unittest.TestCase):
    def test_stitch_and_cross_year_labels(self):
        months = np.arange(60, dtype=float)
        windows = np.stack([months[j:j + 36] for j in (0, 12, 24)])[:, :, None, None]
        np.testing.assert_array_equal(stitch(windows).ravel(), months)
        y = seasonal_labels(months)
        self.assertEqual(y.shape, (3, 12))
        self.assertEqual(y[0, 0], 25)
        self.assertEqual(y[0, 10], 35)
        self.assertEqual(y[0, 11], 36)
        self.assertEqual(y[1, 0], 37)
        self.assertEqual(y[-1, 9], 58)
        self.assertTrue(np.isnan(y[-1, 10:]).all())
        windows[2, 0, 0, 0] = -1
        with self.assertRaises(ValueError):
            stitch(windows)

    def test_no_fabricated_final_seasons_or_gap_filling(self):
        monthly = np.ones(36)
        monthly[31] = np.nan
        y = seasonal_labels(monthly)
        np.testing.assert_array_equal(np.where(np.isnan(y[0]))[0], [5, 6, 7, 10, 11])
        with self.assertRaises(ValueError):
            seasonal_labels(np.ones(37))


if __name__ == "__main__":
    unittest.main()
