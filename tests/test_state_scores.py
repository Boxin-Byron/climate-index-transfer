"""Check the source-only scale, the mismatched-time trap, and the entire evaluation grid."""

import importlib.util
import unittest

if all(importlib.util.find_spec(k) for k in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_state import report, scores
    from validation import check_geo_scores as geo
    from validation import check_state_scores as audit
else:
    report = None


def synthetic():
    rng = np.random.default_rng(1907)
    a = report.allocate()
    for k, v in a.items():
        if k in ("src", "components", "cal"):
            # Keep the aggregate test independent of available RAM.
            a[k] = np.broadcast_to(rng.normal(size=(*v.shape[:-2], 1, v.shape[-1])), v.shape)
        else:
            v[:] = rng.normal(size=v.shape)
    for k in ("truth", "fit_truth", "cal_y", "src_y"):
        a[k][:] = a[k][..., :1]
    a["fit_truth"] += 0.38
    a["cal_p"][:] = 0.0
    # The five-seed mean has exact interior and clipped optima at chosen positions.
    d = a["cal_y"][0, :, 0, 0]
    c = a["cal"].copy()
    c[0, :, :, 0, :, 0, 0] = 2 * d
    c[0, :, :, 1:, :, 0, 0] = 0
    c[1, :, :, 0, :, 0, 0] = -d
    c[1, :, :, 1:, :, 0, 0] = 0
    c[2, :, :, 0, :, 0, 0] = 0.4 * d
    c[2, :, :, 1:, :, 0, 0] = 0
    a["cal"] = c
    a["reference"][1] = 1.0
    a["p"][:] = 0.6 * a["truth"] + 0.4 * a["p"]
    return a


@unittest.skipIf(report is None, "Numeric dependencies required")
class StateScores(unittest.TestCase):
    def test_tiny_residual_falls_back(self):
        y = np.ones((6, 88, 1, 1))
        n = np.full((1, 5, 1, *y.shape), 1e-8)
        w, _, den, before, joint, mse = scores.reliability(n, y, y * 0)
        self.assertTrue((den < 1e-12).all() and (joint < before).all())
        self.assertFalse(w.any())
        np.testing.assert_allclose(mse, np.broadcast_to(before, mse.shape))

    def test_locked_epoch_and_neural_only_shrinkage(self):
        x = np.stack([np.zeros(22), np.ones(22)])
        self.assertEqual(scores.take_epoch(x, "A").sum(), 0)
        self.assertEqual(scores.take_epoch(x, "C").sum(), 5)
        a = synthetic()
        weights = scores.reliability(a["cal"], a["cal_y"], a["cal_p"])[0]
        np.testing.assert_allclose(
            weights[:, :, 0, 0], np.array([[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]]), atol=1e-12
        )
        _, sel = scores.build(a, weights)
        for key in ("B_W", "B_Wcut"):
            np.testing.assert_array_equal(sel[key][:, 0, 0], a["p"][:, 0, 0])
        np.testing.assert_allclose(sel["C_W"][:, 0, 0], sel["C_VG"][:, 0, 0])
        before = weights.copy()
        a["truth"] += 90.0
        a["src_y"] -= 17.0
        changed = scores.reliability(a["cal"], a["cal_y"], a["cal_p"])[0]
        np.testing.assert_array_equal(before, changed)

    def test_all_reports_with_independent_estimator(self):
        a = synthetic()
        tables = report.calculate(a, draws=31)
        independent = audit.calculate(a, draws=31)
        self.assertEqual(set(tables), set(independent))
        self.assertEqual(report.SIZES, audit.ROWS)
        self.assertEqual(set(report.SOURCES), set(audit.SOURCE_FILES))
        for k, rows in tables.items():
            with self.subTest(name=k):
                payload = report.csv.csv_bytes(rows)
                geo.check_table(payload, independent[k], k)
                self.assertLess(len(payload), 2 * 1024 * 1024)
        families = [r for r in tables["comparisons"] if np.isfinite(r["family_lo"])]
        self.assertEqual(
            {(r["model"], r["reference"], r["band"]) for r in families},
            {(m + "_W", m + "_R", "13-23") for m in "ABC"},
        )
