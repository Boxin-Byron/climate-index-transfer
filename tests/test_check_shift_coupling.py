"""Synthetic tests of frozen coupling statistics, pairing and event support."""

import importlib.util
import unittest


NUMERIC = importlib.util.find_spec("numpy") is not None
if NUMERIC:
    import numpy as np
    from validation import check_shift_coupling as review
    from validation import check_shift_scores as scores


@unittest.skipUnless(NUMERIC, "NumPy required")
class Coupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(962)
        cls.truth = np.broadcast_to(rng.normal(size=(88, 12, 1)), (88, 12, 22))
        cls.old = cls.truth + rng.normal(size=(88, 12, 22))
        cls.k = cls.old - rng.normal(size=(88, 12, 22)) + 0.5
        cls.add = cls.old + rng.normal(size=(88, 12, 22))
        cls.joint = cls.k + rng.normal(size=(88, 12, 22))
        cls.old_exchange = cls.old[50:] + rng.normal(size=(38, 12, 22))
        cls.k_exchange = cls.k[50:] + rng.normal(size=(38, 12, 22))
        cls.corners = rng.normal(size=(2, 4, 23, 12, 22))
        cls.fitted = np.broadcast_to(0.8 + 0.2 * rng.normal(size=(70, 12, 1)), (70, 12, 22))
        cls.member_truth = rng.normal(size=(21, 139, 12, 6))
        cls.member_old = np.stack((cls.member_truth * 0.7, cls.member_truth * 1.7))
        cls.member_k = cls.member_truth[list(review.HELD)] * 1.2

        def grid(x):
            return np.broadcast_to(x, (3, 4, 5, *x.shape))

        main = dict(
            truth=cls.truth,
            fit_truth=cls.fitted,
            forecast=grid(cls.old),
            rest=grid(cls.add),
            level=grid(np.ones((88, 12, 22))),
            null=grid(np.ones((12, 22))),
            exchange=grid(np.stack((cls.old_exchange,) * 3)),
            member_pred=grid(cls.member_old),
            member_truth=cls.member_truth,
        )
        probe = {
            name: grid(value)
            for name, value in dict(
                joint=cls.joint, k=cls.k, exchange=cls.k_exchange, corners=cls.corners, held=cls.member_k
            ).items()
        }
        cls.draws = 17
        cls.rows = review.tables(main, probe, cls.draws)

    def test_skill_fields_and_centered_identity(self):
        self.assertEqual({key: len(rows) for key, rows in self.rows.items()}, review.ROWS)
        row = self.rows["coupling_skill"][0]
        self.assertEqual(
            tuple(row),
            (
                "model",
                "arm",
                "period",
                "band",
                "old_rmse",
                "k_rmse",
                "delta_r",
                "delta_bias2",
                "delta_centered",
                "delta_sd_ratio",
                "adjustment_var",
                "twice_cov",
            ),
        )
        sl = (slice(0, 50), slice(None), slice(0, 5))
        eo, ek = (x[sl] - self.truth[sl] for x in (self.old, self.k))
        self.assertAlmostEqual(row["old_rmse"], np.sqrt((eo**2).mean(axis=0)).mean())
        self.assertAlmostEqual(row["k_rmse"], np.sqrt((ek**2).mean(axis=0)).mean())
        self.assertAlmostEqual(row["delta_bias2"], (ek.mean(0) ** 2 - eo.mean(0) ** 2).mean())
        self.assertAlmostEqual(row["delta_centered"], (ek.var(0) - eo.var(0)).mean())
        self.assertAlmostEqual(row["adjustment_var"], (eo - ek).var(0).mean())
        self.assertAlmostEqual(row["twice_cov"], row["adjustment_var"] - row["delta_centered"])

    def test_member_epoch_and_held_only(self):
        rows = self.rows["coupling_members"]
        for model in ("A", "B", "C"):
            for lead in (2, 7):
                row = next(r for r in rows if (r["model"], r["arm"], r["lead"]) == (model, "R", lead))
                column = review.PROBE.index(lead)
                y = self.member_truth[list(review.HELD), ..., column]
                old_factor = 1.7 if model != "A" and lead == 2 else 0.7
                expected = np.sqrt((((old_factor - 1) * y) ** 2).mean(axis=1))
                self.assertAlmostEqual(row["old_rmse"], expected.mean())
                self.assertAlmostEqual(row["k_rmse"], np.sqrt(((0.2 * y) ** 2).mean(axis=1)).mean())

    def test_signed_drift_exchange_and_synchronized_rmse(self):
        row = self.rows["coupling_drift"][2]
        self.assertEqual((row["model"], row["arm"], row["band"]), ("A", "R", "13-23"))
        sl = (slice(None), slice(11, 22))

        def shift(x):
            return x[65:].mean(0) - x[50:65].mean(0)

        for name, x in (
            ("add", self.add),
            ("inner", self.k - self.add),
            ("outer", self.joint - self.k),
            ("joint", self.joint),
            ("k", self.k),
        ):
            self.assertAlmostEqual(row[name + "_change"], shift(x)[sl].mean())
        for name, x, swapped in (("old", self.old, self.old_exchange), ("k", self.k, self.k_exchange)):
            d = swapped - x[50:]
            expect = np.abs((d[:15].mean(0) - d[15:].mean(0)) / 2)[sl].mean()
            self.assertAlmostEqual(row[name + "_response_abs"], expect)
            self.assertAlmostEqual(row[name + "_gap_ms"], ((shift(x) - shift(self.truth)) ** 2)[sl].mean())
        oe, ke = (x[65:, :, 11:] - self.truth[65:, :, 11:] for x in (self.old, self.k))

        def delta(ids):
            return (np.sqrt((ke[ids] ** 2).mean(axis=0)) - np.sqrt((oe[ids] ** 2).mean(axis=0))).mean()

        samples = [delta(ids) for ids in scores.block_indices(self.draws, 3)]
        self.assertAlmostEqual(row["delta_rmse"], delta(np.arange(23)))
        np.testing.assert_allclose([row["lo"], row["hi"]], np.quantile(samples, (0.025, 0.975)))

    def test_mixed_response_and_season_balanced_extremes(self):
        row = self.rows["coupling_physics"][3]
        for i, name in enumerate(("joint", "k")):
            q = np.einsum("c,ctsl->tsl", [1, -1, -1, 1], self.corners[i]) / 0.16
            self.assertAlmostEqual(row[name + "_mixed"], q.mean())
            self.assertAlmostEqual(row[name + "_abs"], abs(q).mean())
        for state, sign in (("warm", 1), ("cold", -1)):
            for name, x in (("old", self.old), ("k", self.k)):
                by_season = []
                for s in range(12):
                    center, sd = self.fitted[:, s, 0].mean(), self.fitted[:, s, 0].std()
                    selected = sign * (self.truth[65:, s, 0] - center) >= 1.5 * sd
                    self.assertGreater(center, 0.5)
                    if selected.any():
                        by_season.append(sign * (x[65:, s][selected].mean() - center))
                self.assertTrue(by_season)
                self.assertAlmostEqual(row[state + "_" + name], np.mean(by_season))


if __name__ == "__main__":
    unittest.main()
