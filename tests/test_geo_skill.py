"""Independent small-draw replay of geographic skill, comparisons and undefined scores."""

import itertools
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from ocean_geo import skill


def fixture():
    rng = np.random.default_rng(403)
    truth = rng.normal(size=(23, 12, 22))
    fit_truth = rng.normal(size=(70, 12, 22))
    # A range of error amplitudes across cells makes pooled and equal-cell
    # RMSE measurably different.
    noise_scale = np.linspace(0.1, 1.3, 22)
    base_forecasts = np.stack((1.2 * truth + 0.1, 0.8 * truth - 0.2, -truth))
    forecast = base_forecasts[:, None] + 0.6 * noise_scale * rng.normal(size=(3, 5, 23, 12, 22))
    previous = base_forecasts[:, None] + 0.8 * noise_scale * rng.normal(size=(3, 5, 23, 12, 22))
    source = base_forecasts[:, None] + 1.2 * noise_scale * rng.normal(size=(3, 5, 23, 12, 22))
    fit_pred = fit_truth + rng.normal(size=(3, 5, 70, 12, 22))
    persistence = 0.7 * truth + rng.normal(size=truth.shape)
    return dict(
        truth=truth,
        persistence=persistence,
        forecast=forecast,
        previous=previous,
        source=source,
        fit_pred=fit_pred,
        fit_truth=fit_truth,
    )


def direct_scores(x, y):
    xc, yc = x - x[0], y - y[0]
    xc, yc = xc - xc.mean(axis=0), yc - yc.mean(axis=0)
    den = np.sqrt((xc**2).mean(axis=0) * (yc**2).mean(axis=0))
    r = np.divide((xc * yc).mean(axis=0), den, out=np.full_like(den, np.nan), where=den > 0)
    return r, np.sqrt(((x - y) ** 2).mean(axis=0))


def indexed(rows, **keys):
    return next(row for row in rows if all(row[k] == v for k, v in keys.items()))


@unittest.skipIf(np is None, "NumPy unavailable")
class Skill(unittest.TestCase):
    def test_complete_rows_and_equal_cell_metrics(self):
        arrays = fixture()
        snapshot = {name: value.copy() for name, value in arrays.items()}
        tables = skill.tables(arrays, draws=7)
        self.assertEqual(
            {name: len(rows) for name, rows in tables.items()},
            dict(cells=2904, axes=374, bands=77, comparisons=105),
        )
        for name, value in arrays.items():
            np.testing.assert_array_equal(value, snapshot[name])
        self.assertEqual(
            {row["model"] for row in tables["cells"]},
            {
                "A",
                "B",
                "C",
                "A_source",
                "B_source",
                "C_source",
                "A_previous",
                "B_previous",
                "C_previous",
                "persistence",
                "zero",
            },
        )

        y = arrays["truth"][:, :, 6:18]
        members = arrays["forecast"][0, :, :, :, 6:18]
        fit = arrays["fit_pred"][0, :, :, :, 6:18]
        fit_y = arrays["fit_truth"][:, :, 6:18]
        ensemble = members.mean(axis=0)
        r, rmse = direct_scores(ensemble, y)
        row = indexed(tables["bands"], model="A", band="8-19")
        self.assertEqual(row["n_cells"], 144)
        self.assertAlmostEqual(row["rmse"], rmse.mean())
        self.assertAlmostEqual(row["r"], r.mean())
        self.assertNotAlmostEqual(row["rmse"], np.sqrt(((ensemble - y) ** 2).mean()))
        self.assertAlmostEqual(row["mse"], row["bias2"] + row["amplitude"] + row["unexplained"])
        self.assertAlmostEqual(row["fit_rmse"], direct_scores(fit.mean(axis=0), fit_y)[1].mean())
        seed_rmse = np.sqrt(((members - y) ** 2).mean(axis=1)).mean()
        self.assertAlmostEqual(row["mean_seed_rmse"], seed_rmse)
        self.assertAlmostEqual(row["ensemble_gain"], seed_rmse - rmse.mean())
        corr = [
            direct_scores(members[i] - y, members[j] - y)[0].mean()
            for i, j in itertools.combinations(range(5), 2)
        ]
        self.assertAlmostEqual(row["seed_error_corr"], np.mean(corr))

        cell = indexed(tables["cells"], model="A", season=4, lead=8)
        xj, yj = ensemble[:, 3, 0], y[:, 3, 0]
        rj = np.corrcoef(xj, yj)[0, 1]
        self.assertEqual(cell["n_cells"], 1)
        self.assertAlmostEqual(cell["bias2"], (xj - yj).mean() ** 2)
        self.assertAlmostEqual(cell["amplitude"], (xj.std() - rj * yj.std()) ** 2)
        self.assertAlmostEqual(cell["unexplained"], yj.std() ** 2 * (1 - rj**2))
        lead = indexed(tables["axes"], model="A", axis="lead", value=8)
        self.assertAlmostEqual(lead["rmse"], rmse[:, 0].mean())
        self.assertEqual(lead["n_cells"], 12)
        season = indexed(tables["axes"], model="A", axis="season", value=4)
        self.assertEqual(season["n_cells"], 22)

    def test_paired_block_replay_and_strict_wins(self):
        arrays = fixture()
        n = 29
        rows = skill.tables(arrays, draws=n)["comparisons"]
        starts = np.random.default_rng(20261228).integers(0, 23, size=(n, 8))
        indices = np.array(
            [[(s + offset) % 23 for s in draw for offset in range(3)][:23] for draw in starts]
        )
        comparisons = (
            ("A", "A_previous", arrays["previous"][0].mean(axis=0)),
            ("A", "B", arrays["forecast"][1].mean(axis=0)),
            ("A", "persistence", arrays["persistence"]),
        )
        for name, reference, full_b in comparisons:
            for band in ("2-6", "13-18", "2-23"):
                first, last = map(int, band.split("-"))
                span = slice(first - 2, last - 1)
                y = arrays["truth"][..., span]
                a = arrays["forecast"][0].mean(axis=0)[..., span]
                b = full_b[..., span]
                ar, ae = direct_scores(a, y)
                br, be = direct_scores(b, y)
                row = indexed(rows, model=name, reference=reference, band=band)
                self.assertAlmostEqual(row["delta_r"], ar.mean() - br.mean())
                self.assertAlmostEqual(row["delta_rmse"], ae.mean() - be.mean())
                self.assertEqual(row["r_cell_wins"], int((ar > br).sum()))
                self.assertEqual(row["rmse_cell_wins"], int((ae < be).sum()))
                self.assertEqual(row["cell_wins"], int(((ar > br) & (ae < be)).sum()))
                for axis, label in ((0, "lead"), (1, "season")):
                    wins = (ar.mean(axis=axis) > br.mean(axis=axis)) & (
                        ae.mean(axis=axis) < be.mean(axis=axis)
                    )
                    self.assertEqual(row[label + "_wins"], int(wins.sum()))
                    self.assertEqual(row[label + "_total"], wins.size)
                differences = []
                for idx in indices:
                    ra, ea = direct_scores(a[idx], y[idx])
                    rb, eb = direct_scores(b[idx], y[idx])
                    differences.append((ra.mean() - rb.mean(), ea.mean() - eb.mean()))
                lo, hi = np.percentile(differences, [2.5, 97.5], axis=0)
                np.testing.assert_allclose(
                    [row["delta_r_lo"], row["delta_rmse_lo"]], lo, atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(
                    [row["delta_r_hi"], row["delta_rmse_hi"]], hi, atol=1e-12, rtol=0
                )
                self.assertEqual(row["n_boot"], n)
                self.assertEqual(row["n_undefined_r_draws"], 0)

    def test_constant_and_partly_undefined_draws(self):
        arrays = fixture()
        # This cell is constant on draws which omit year 22.
        arrays["truth"][:, 0, 0] = 2.0
        arrays["truth"][-1, 0, 0] = 3.0
        draws = 47
        starts = np.random.default_rng(20261228).integers(0, 23, size=(draws, 8))
        indices = ((starts[..., None] + np.arange(3)) % 23).reshape(draws, -1)[:, :23]
        missing = int((indices != 22).all(axis=1).sum())
        self.assertGreater(missing, 0)
        self.assertLess(missing, draws)
        tables = skill.tables(arrays, draws=draws)
        row = indexed(tables["comparisons"], model="A", reference="A_previous", band="2-6")
        self.assertEqual(row["n_undefined_r_draws"], missing)
        self.assertTrue(np.isfinite(row["delta_r_lo"]))
        zero = indexed(tables["bands"], model="zero", band="2-6")
        self.assertTrue(np.isnan(zero["r"]))
        self.assertEqual(zero["n_undefined_r"], 60)
        self.assertEqual(zero["sd_ratio"], 0.0)
        self.assertAlmostEqual(zero["amplitude"], 0.0)
        self.assertAlmostEqual(zero["mse"], zero["bias2"] + zero["unexplained"])
        ref = indexed(tables["comparisons"], model="A", reference="zero", band="2-6")
        self.assertEqual(ref["n_undefined_r_draws"], draws)
        self.assertTrue(np.isnan(ref["delta_r"]))
        self.assertTrue(np.isnan(ref["delta_r_hi"]))
        self.assertEqual(ref["cell_wins"], 0)
        self.assertEqual(ref["r_cell_wins"], 0)
        self.assertTrue(np.isfinite(ref["delta_rmse_hi"]))

    def test_shape_and_draw_validation(self):
        arrays = fixture()
        with self.assertRaisesRegex(ValueError, "bootstrap draw"):
            skill.tables(arrays, draws=0)
        arrays["forecast"] = arrays["forecast"][:, :4]
        with self.assertRaisesRegex(ValueError, "forecast"):
            skill.tables(arrays, draws=1)


if __name__ == "__main__":
    unittest.main()
