import csv
import io
from types import SimpleNamespace
import unittest

from validation import replay_shift_omissions as replay

try:
    import numpy as np
except ImportError:
    np = None


class CoverageTests(unittest.TestCase):
    def test_registered_count(self):
        self.assertEqual(len(replay.JOBS), 132)
        self.assertEqual(len(replay.JOBS) * len(replay.MODELS) * len(replay.SEEDS), replay.STATES)
        self.assertEqual(replay.SHAPES["coalitions"], (36, 3, 5, 32, 12, 11))


@unittest.skipIf(np is None, "NumPy required")
class OmissionTests(unittest.TestCase):
    def test_cases_cover_order_and_extreme_ties(self):
        middle, late = np.zeros((15, 12)), np.zeros((23, 12))
        middle[7:10] = np.arange(1, 13)
        late[0:3] = late[20:23] = -2
        selected = replay.cases(middle, late)
        self.assertEqual(len(selected), 36)
        for case, (a, b) in enumerate(selected):
            omitted_a, omitted_b = set(range(15)) - set(a), set(range(23)) - set(b)
            if case == 0:
                self.assertFalse(omitted_a or omitted_b)
            elif case <= 13:
                self.assertEqual(omitted_a, set(range(case - 1, case + 2)))
                self.assertFalse(omitted_b)
            elif case <= 34:
                self.assertFalse(omitted_a)
                self.assertEqual(omitted_b, set(range(case - 14, case - 11)))
            else:
                self.assertEqual(omitted_a, {7, 8, 9})
                self.assertEqual(omitted_b, {0, 1, 2})

    def test_retained_maps_recomputed_and_partitioned(self):
        lat, lon = np.arange(-55, 65, 5), np.arange(0, 360, 5)
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        wet[0, 0, 11, 25] = False
        source = SimpleNamespace(wet=wet, lat=lat, lon=lon)
        a = np.zeros((15, 3, 2, 24, 72), dtype=np.float32)
        b = np.zeros((23, *a.shape[1:]), dtype=np.float32)
        a[:3] = 5
        b[:] = 2
        full = replay.scenarios(a, b, source)
        cut = replay.scenarios(a[3:], b, source)
        self.assertEqual(cut.shape, (16, 35, 3, 2, 24, 72))
        np.testing.assert_array_equal(cut[0, :12], np.where(wet[0], a[3:], 0))
        np.testing.assert_array_equal(cut[15, 12:], np.where(wet[0], b, 0))
        self.assertEqual(full[15, 3, 0, 0, 0, 0], 1.0)
        self.assertEqual(cut[15, 0, 0, 0, 0, 0], 2.0)
        np.testing.assert_array_equal(cut[..., ~wet[0]], 0.0)
        i, j = list(lat).index(10), list(lon).index(200)
        self.assertEqual(cut[4, 0, 0, 0, i, j], 2.0)
        self.assertEqual(cut[8, 0, 0, 0, i, j], 0.0)

    def test_endpoints_are_checked_then_replaced(self):
        signed_a, signed_b = np.array([1.0, 3.0]), np.array([2.0, 5.0, 8.0])
        values = np.arange(16 * 5, dtype=np.float64).reshape(16, 5)
        values[0, :2], values[15, 2:] = signed_a + 1e-6, signed_b - 1e-6
        result, error = replay.coalition_means(values, signed_a, signed_b)
        self.assertAlmostEqual(error, 1e-6)
        self.assertEqual(result[0], signed_a.mean())
        self.assertEqual(result[31], signed_b.mean())
        self.assertEqual(result[3], values[3, :2].mean())
        self.assertEqual(result[19], values[3, 2:].mean())
        values[15, 2] += 1e-3
        with self.assertRaises(ValueError):
            replay.coalition_means(values, signed_a, signed_b)

    def test_flat_predictions_preserve_coalition_order(self):
        try:
            import torch
            from ocean_geo.grid import compile_grid
        except ImportError:
            self.skipTest("PyTorch required")
        replay.old.configure_environment()
        replay.raw.configure_threads()
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        geom = compile_grid(torch.from_numpy(wet))
        net = replay.rank_inner.initial_networks(("A", 13, 1, 42))[4]
        fields = np.random.default_rng(7).normal(size=(16, 2, 3, 2, 24, 72)).astype(np.float32)
        result = replay.predictions(net, fields, geom)
        g = replay.old.masks_for(geom, 2, {})
        expected = np.stack([replay.rank_inner.forward(net, torch.from_numpy(x), g) for x in fields])
        np.testing.assert_allclose(result, expected, rtol=0.0, atol=replay.TOL)

    def test_five_factor_tables_and_csv_tamper(self):
        truth = np.zeros((88, 12, 22), dtype=np.float64)
        truth[50:65] = 1
        truth[65:] = 3
        selected = replay.cases(truth[50:65, :, 0], truth[65:, :, 0])
        data = np.zeros(replay.SHAPES["coalitions"], dtype=np.float64)
        for code in range(32):
            data[:, :, :, code] = sum(i + 1 for i in range(5) if code & (1 << i))
        rows = replay.tables(data, truth, selected)
        self.assertEqual(len(rows), 108)
        self.assertEqual(
            rows[0],
            dict(
                case=0,
                model="A",
                n_middle=15,
                n_late=23,
                forecast_change=15.0,
                target_change=2.0,
                bias_change=13.0,
                mean=1.0,
                pattern=2.0,
                flanks=3.0,
                outside=4.0,
                variability=5.0,
            ),
        )
        self.assertEqual(rows[-1]["n_middle"], 12)
        self.assertEqual(rows[-1]["n_late"], 20)
        payload = io.StringIO()
        writer = csv.DictWriter(payload, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        replay.check_table(payload.getvalue().encode(), rows)
        rows[0]["flanks"] += 2e-9
        with self.assertRaises(ValueError):
            replay.check_table(payload.getvalue().encode(), rows)


if __name__ == "__main__":
    unittest.main()
