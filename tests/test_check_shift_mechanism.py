"""Synthetic transfer, mechanism and member-holdout audit tests."""

import importlib.util
import unittest

if all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "torch")):
    import numpy as np
    from ocean_shift import mechanism as published
    from validation import check_shift_mechanism as check
else:
    check = None


def fixture():
    truth = np.broadcast_to(np.arange(88)[:, None, None] - 76.0, (88, 12, 22))
    season = np.arange(12)[:, None]
    response = truth.copy()
    response[:50] += 1
    response[50:65] += 2 + season
    response[65:] += 4 + season
    # The bias disappears only after averaging the five initializations.
    prediction = response + np.arange(-2, 3)[:, None, None, None]
    forecast = np.broadcast_to(prediction, (3, 4, 5, 88, 12, 22))
    inner = np.broadcast_to(
        np.stack((prediction[:, :65], prediction[:, :65] + 1), axis=1), (3, 4, 5, 2, 65, 12, 22)
    )
    level = np.broadcast_to(2 + truth * 0.25, forecast.shape).copy()
    rest = level.copy()
    level[:, [1, 3]] = 2 + 0.25 * forecast[:, [1, 3]]
    rest[:, [1, 3]] = 0.75 * forecast[:, [1, 3]]
    null = np.broadcast_to(2.0, (3, 4, 5, 12, 22))
    sign = np.where(season % 2 == 0, 1, -1)
    exchanges = [
        np.concatenate((prediction[:, 50:65] + middle, prediction[:, 65:] + late), axis=1)
        for middle, late in ((3, -5), (2 * sign, -4 * sign), (-3, 1))
    ]
    exchange = np.broadcast_to(np.stack(exchanges, axis=1), (3, 4, 5, 3, 38, 12, 22))
    offsets = np.array([[1, -1, 3, -3], [2, -2, 4, -4]])[None, :, :, None, None, None]
    permutation = np.broadcast_to(prediction[:, None, None, 65:] + offsets, (3, 4, 5, 2, 4, 23, 12, 22))
    heat = np.array([-1, 1, 1, 1, 3]) * 0.4
    tilt = np.full(5, -0.8)
    temperature = np.stack((heat, np.zeros(5), tilt, np.zeros(5)), axis=1)
    thermal = np.broadcast_to(temperature[:, :, None, None, None], (3, 4, 5, 4, 23, 12, 22))
    fit_truth = np.broadcast_to((2 * (np.arange(70) % 2) - 1.0)[:, None, None], (70, 12, 22))
    member_truth = np.broadcast_to(np.arange(139)[None, :, None, None] * 0.25, (21, 139, 12, 6))
    member = member_truth + np.arange(21)[:, None, None, None]
    member_pred = np.broadcast_to(np.stack((member, member + 2)), (3, 4, 5, 2, 21, 139, 12, 6))
    return dict(
        truth=truth,
        fit_truth=fit_truth,
        forecast=forecast,
        inner=inner,
        level=level,
        rest=rest,
        null=null,
        exchange=exchange,
        permutation=permutation,
        thermal=thermal,
        member_truth=member_truth,
        member_pred=member_pred,
    )


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class ShiftMechanismReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays = fixture()
        cls.draws = 13
        cls.result = check.tables(cls.arrays, draws=cls.draws)

    def row(self, table, **keys):
        return next(r for r in self.result[table] if all(r[key] == value for key, value in keys.items()))

    def test_point_scores_follow_year_and_member_axes(self):
        early = self.row("transfer", model="A", arm="R", period="1875-1924", band="2-23")
        self.assertEqual(early["n_cells"], 12 * 22)
        self.assertAlmostEqual(early["rmse"], 1)
        self.assertAlmostEqual(early["r"], 1)
        self.assertAlmostEqual(early["centered"], 0)
        self.assertAlmostEqual(early["forecast_mean"] - early["target_mean"], 1)
        learning = self.row("learning", model="B", arm="R", period="1875-1924", band="2-6", epoch=4)
        self.assertEqual(learning["locked"], 1)
        self.assertAlmostEqual(learning["rmse"], 2)
        held = self.row("members", model="A", arm="R", epoch=1, lead=0, subset="held")
        self.assertEqual((held["n_members"], held["n_cells"]), (3, 72))
        self.assertAlmostEqual(held["rmse"], np.mean([6, 13, 20]))
        self.assertAlmostEqual(held["bias2"], np.mean(np.square([6, 13, 20])))
        self.assertAlmostEqual(held["sd_ratio"], 1)
        self.assertAlmostEqual(held["centered"], 0)

    def test_transition_grid_and_interaction(self):
        row = self.row("transition", model="A", arm="R", transition="early-middle", band="2-6", month=0)
        self.assertEqual(row["n_cells"], 60)
        self.assertAlmostEqual(row["target_change"], 32.5)
        self.assertAlmostEqual(row["bias_change"], 6.5)
        self.assertAlmostEqual(row["bias_change_ms"], np.mean(np.arange(1, 13) ** 2))
        self.assertAlmostEqual(row["forecast_change"], 39)
        self.assertAlmostEqual(row["level"], 19.5)
        self.assertAlmostEqual(row["rest"], 19.5)
        self.assertAlmostEqual(row["interaction_change"], 0.5 * 32.5 + 6.5)
        for field in (
            "exterior",
            "exterior_abs",
            "flank_shift",
            "flank_abs",
            "outside_shift",
            "outside_abs",
        ):
            self.assertTrue(np.isnan(row[field]))
        january = self.row("transition", model="A", arm="S", transition="early-middle", band="2-6", month=1)
        self.assertEqual(january["n_cells"], 5)
        self.assertAlmostEqual(january["bias_change"], np.mean([2, 3, 4, 5, 6]))
        self.assertAlmostEqual(january["interaction_change"], 0)
        later = self.row("transition", model="A", arm="R", transition="middle-late", band="2-23", month=0)
        self.assertAlmostEqual(later["exterior"], 4)
        self.assertAlmostEqual(later["exterior_abs"], 4)
        self.assertAlmostEqual(later["flank_shift"], 0)
        self.assertAlmostEqual(later["flank_abs"], 3)
        self.assertAlmostEqual(later["outside_shift"], -2)
        self.assertAlmostEqual(later["outside_abs"], 2)

    def test_reliance_scores_each_shift_before_averaging(self):
        row = self.row("reliance", model="A", arm="R", component="level", band="2-6")
        self.assertAlmostEqual(row["change_rms"], 2)
        # Four signed shifts cancel in ensemble mean, but RMS response is positive.
        rng = np.random.default_rng(2026)
        truth = rng.standard_normal((23, 12, 22))
        normal = truth + rng.standard_normal(truth.shape) / 2
        shifted = normal + rng.standard_normal((4, *truth.shape))
        draws = check.geo.bootstrap_indices(5)
        expected = []
        for draw in draws:
            baseline = np.sqrt(np.mean((normal[draw] - truth[draw]) ** 2, axis=0))
            changes = [np.sqrt(np.mean((x[draw] - truth[draw]) ** 2, axis=0)) - baseline for x in shifted]
            expected.append(np.mean(changes, axis=0)[:, :5].mean())
        actual = check.resampled_rmse(normal, shifted, truth, draws)
        np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-10, atol=1e-12)

    def test_thermal_response_and_zero_variance(self):
        heat = self.row("thermal", arm="R", model="A", pattern="heat", scope="lead", group="2")
        self.assertAlmostEqual(heat["gain"], 1)
        self.assertEqual((heat["positive_cells"], heat["unanimous_cells"]), (12, 0))
        tilt = self.row("thermal", arm="R", model="A", pattern="tilt", scope="lead", group="2")
        self.assertAlmostEqual(tilt["gain"], -2)
        self.assertEqual((tilt["positive_cells"], tilt["unanimous_cells"]), (0, 12))
        scores = check.scores(np.ones((5, 1)), np.full((5, 1), 0.1))
        self.assertTrue(np.isnan(scores["r"][0]))
        self.assertTrue(np.isnan(scores["sd_ratio"][0]))

    def test_all_published_rows_field_by_field(self):
        result = published.tables(self.arrays, draws=self.draws)
        self.assertEqual({k: len(v) for k, v in self.result.items()}, check.ROWS)
        for table, expected in self.result.items():
            with self.subTest(table=table):
                check.geo.check_table(published.old.csv_bytes(result[table]), expected, table)
