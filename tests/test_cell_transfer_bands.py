"""Synthetic unit tests for paired development lead-band effects."""

import importlib.util
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np
    from validation import cell_transfer_bands as audit
else:
    audit = None


@unittest.skipIf(audit is None, "NumPy is absent")
class TransferBands(unittest.TestCase):
    def test_circular_indices(self):
        indices = audit.circular_indices(23, 32)
        np.testing.assert_array_equal(indices, audit.circular_indices(23, 32))
        self.assertEqual(indices.shape, (32, 23))
        self.assertTrue(((indices >= 0) & (indices < 23)).all())
        for start in range(0, 23, 3):
            block = indices[:, start : start + 3]
            np.testing.assert_array_equal(block, (block[:, :1] + np.arange(block.shape[1])) % 23)

    def test_known_deltas_and_short_minus_long(self):
        y = np.broadcast_to(np.arange(23.0)[:, None, None], (23, 12, 22))
        base = y[None] + np.arange(1.0, 6.0)[:, None, None, None]
        first = np.r_[np.full(5, 0.25), np.full(6, -0.5), np.full(11, 0.4)]
        later = np.r_[np.full(5, 0.5), np.full(6, 0.2), np.full(11, -0.3)]
        deep_start = np.full(22, 0.1)
        changes = {(1, 0): np.zeros(22), (1, 12): first, (4, 0): deep_start, (4, 24): later}
        settings = {(m, *key): (base + shift, None, None) for m in "ABC" for key, shift in changes.items()}
        rows = audit.effects(settings, y, draws=19)
        self.assertEqual(len(rows), 45)
        self.assertEqual(
            len(
                {
                    (r["model"], r["pre_epoch"], r["ft_epoch"], r["ref_pre"], r["ref_ft"], r["band"])
                    for r in rows
                }
            ),
            45,
        )
        for r in rows:
            a = changes[(r["pre_epoch"], r["ft_epoch"])]
            b = changes[(r["ref_pre"], r["ref_ft"])]
            d = a - b
            expected = {
                "2-6": d[:5].mean(),
                "7-12": d[5:11].mean(),
                "13-23": d[11:].mean(),
                "2-23": d.mean(),
                "short-long": d[:5].mean() - d[11:].mean(),
            }[r["band"]]
            for k in ("delta_rmse", "rmse_lo", "rmse_hi", "rmse_loo_min", "rmse_loo_max"):
                self.assertAlmostEqual(r[k], expected, places=12, msg=k)
            for k in ("delta_r", "r_lo", "r_hi", "r_loo_min", "r_loo_max"):
                self.assertAlmostEqual(r[k], 0, places=12, msg=k)
            for k in ("r_undefined", "r_loo_undefined", "rmse_undefined", "rmse_loo_undefined"):
                self.assertEqual(r[k], 0)

    def test_snapshot_against_independent_cell_formulas(self):
        rng = np.random.default_rng(14)
        y = rng.normal(size=(23, 12, 22))
        members = y[None] + rng.normal(size=(5, *y.shape))
        indices = audit.circular_indices(23, 4)
        point, sampled, loo = audit.snapshot_scores(members, y, indices, batch=3)

        def expected(f, t):
            r = np.empty((12, 22))
            for s, l in np.ndindex(r.shape):
                r[s, l] = np.corrcoef(f[:, s, l], t[:, s, l])[0, 1]
            e = np.sqrt(np.mean((f - t) ** 2, axis=0))
            result = []
            for v in (r, e):
                short, mid, long = v[:, :5].mean(), v[:, 5:11].mean(), v[:, 11:].mean()
                result.append([short, mid, long, v.mean(), short - long])
            return result

        forecast = members.mean(axis=0)
        np.testing.assert_allclose(point, expected(forecast, y), atol=1e-12, rtol=0)
        for i, idx in enumerate(indices):
            np.testing.assert_allclose(sampled[i], expected(forecast[idx], y[idx]), atol=1e-12, rtol=0)
        for i in range(5):
            np.testing.assert_allclose(
                loo[i], expected(np.delete(members, i, axis=0).mean(axis=0), y), atol=1e-12, rtol=0
            )

    def test_undefined_correlation_propagates_and_is_counted(self):
        y = np.broadcast_to(np.arange(23.0)[:, None, None], (23, 12, 22))
        x = y.copy()
        x[:, 0, 0] = 0.1
        scores = audit.band_scores(x, y)
        np.testing.assert_array_equal(np.isnan(scores[0]), [True, False, False, True, True])
        self.assertTrue(np.isfinite(scores[1]).all())
        self.assertEqual(audit.interval(np.array([np.nan, 2, 2])), (2, 2, 1))
        self.assertEqual(audit.loo_range(np.array([np.nan, -1, 2])), (-1, 2, 1))
        lo, hi, undefined = audit.interval(np.array([np.nan]))
        self.assertTrue(np.isnan(lo) and np.isnan(hi))
        self.assertEqual(undefined, 1)


if __name__ == "__main__":
    unittest.main()
