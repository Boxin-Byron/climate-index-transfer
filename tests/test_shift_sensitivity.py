"""Cross-check the supplemental estimators with deliberately nonstationary inputs."""

import importlib.util
import unittest

if all(importlib.util.find_spec(m) for m in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_shift import analogs, omissions, uncertainty, report
    from validation import check_shift_analogs as same_net
    from validation import check_shift_uncertainty as resample
    from validation import replay_shift_omissions as omit
    from validation.check_geo_scores import check_table
else:
    np = None


@unittest.skipIf(np is None, "Numeric dependencies required")
class Sensitivity(unittest.TestCase):
    def test_omitted_years_and_attribution(self):
        rng = np.random.default_rng(1708)
        y = np.broadcast_to(rng.normal(size=(88, 12, 1)), (88, 12, 22))
        v = rng.normal(size=omissions.SHAPE)
        t = y[50:, :, 0]
        choices = list(omissions.cases(t))
        self.assertEqual(len(choices), 36)
        self.assertEqual(len({(tuple(a), tuple(b)) for a, b in choices}), 36)
        self.assertEqual([len(a) + len(b) for a, b in choices], [38] + [35] * 34 + [32])
        fixed = list(omissions.cases(t * 0))[-1]
        np.testing.assert_array_equal(fixed[0], np.arange(3, 15))
        np.testing.assert_array_equal(fixed[1], np.arange(18, 38))
        rows = list(omissions.tables(v, t))
        expect = omit.tables(v, y, omit.cases(t[:15], t[15:]))
        omit.check_table(report.csv.csv_bytes(rows), expect)
        self.assertEqual(len(rows), 108)

    def test_pilot_endpoints(self):
        a = np.zeros((16, 35))
        p = np.arange(35, dtype=float)
        a[0, :12], a[-1, 12:] = p[:12] + 1e-6, p[12:]
        q = omissions.endpoints(a, p, 12)
        self.assertEqual(q[0], p[:12].mean())
        self.assertEqual(q[-1], p[12:].mean())
        a[0, 1] += 1e-3
        with self.assertRaises(ValueError):
            omissions.endpoints(a, p, 12)

    def test_paired_draws_across_full_grid(self):
        rng = np.random.default_rng(98)
        y = np.broadcast_to(rng.normal(size=(88, 12, 1)), (88, 12, 22))
        x = rng.normal(size=(3, 4, 5, 88, 12, 22))
        raw = rng.normal(size=(3, 5, 16, 103, 12, 22))
        raw[:, :, 0, 65:80] = x[:, 0, :, 50:65]
        raw[:, :, -1, 80:] = x[:, 0, :, 65:]
        main = dict(truth=y, forecast=x)
        archive = dict(truth=y, pred=raw)
        rows = uncertainty.tables(main, archive, 37)
        self.assertEqual(len(rows), 225)
        check_table(report.csv.csv_bytes(rows), resample.tables(main, archive, 37), "uncertainty")
        for row in rows:
            if row["metric"] == "vs_R" and row["arm"] == "R":
                self.assertEqual(row["lo"], row["hi"])
                self.assertEqual(row["value"], 0)
        raw[2, 1, 0, 65:] += 1.0
        with self.assertRaises(ValueError):
            uncertainty.tables(main, archive, 7)

    def test_same_network_windows(self):
        rng = np.random.default_rng(39)
        ar = dict(
            truth=rng.normal(size=(88, 12, 22)),
            member_truth=rng.normal(size=(21, 139, 12, 6)),
            member_pred=rng.normal(size=(3, 4, 5, 2, 21, 139, 12, 6)),
        )
        p = rng.normal(size=(3, 4, 5, 38, 12, 3))
        rows = list(analogs.tables(ar, p))
        self.assertEqual(len(rows), 144)
        check_table(report.csv.csv_bytes(rows), same_net.rows(ar, p), "analogs")
        np.testing.assert_allclose(analogs.differences(np.arange(139.0), True), np.full((97, 1), 24.0))
        self.assertEqual(len(analogs.differences(np.arange(38.0), False)), 1)
        with self.assertRaises(ValueError):
            analogs.differences(np.arange(138.0), True)
