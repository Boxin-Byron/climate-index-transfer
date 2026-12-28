"""Synthetic checks of branch-cell reduction and paired year-resampling."""

import csv
import io
import itertools
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from ocean_geo import branch_stats as s


@unittest.skipIf(np is None, "NumPy unavailable")
class BranchStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23)
        truth = rng.normal(size=(23, 12, 22))
        forecast = truth + rng.normal(size=(3, 5, 23, 12, 22))
        changed = forecast[:, :, None, None] + rng.normal(size=(3, 5, 8, 4, 23, 12, 22))
        # Opposite signed shifts: the intervened ensemble mean would hide real changes.
        for shift, amount in enumerate((2.0, -2.0, 3.0, -3.0)):
            changed[0, :, 0, shift] = forecast[0] + amount * (1 + truth)
        # Correlation undefined only in certain resamples of one shifted cell.
        changed[0, :, 0, 1, :, 0, 0] = 0.1
        changed[0, :, 0, 1, -1, 0, 0] = 0.7
        # A different cell has an undefined normal correlation in every draw.
        forecast[1, :, :, 3, 5] = 0.1
        cls.arrays = dict(truth=truth, forecast=forecast, interventions=changed)
        cls.draws = 43
        cls.result = s.tables(cls.arrays, draws=cls.draws)

    def test_axes_and_rows(self):
        try:
            from ocean_geo import attribution
            from ocean_geo import contract
        except ModuleNotFoundError as exc:
            if exc.name not in ("torch", "scipy", "xarray", "netCDF4"):
                raise
            self.skipTest(f"Optional dependency unavailable: {exc.name}")
        self.assertEqual(s.PATHS, attribution.PATHS)
        self.assertEqual(s.SHIFTS, attribution.SHIFTS)
        self.assertEqual(s.MODELS, tuple(contract.MODELS))
        self.assertEqual(s.SEEDS, tuple(contract.SEEDS))
        self.assertEqual(s.LEADS, tuple(contract.LEADS))
        self.assertEqual(s.SEASONS, tuple(contract.SEASONS))
        self.assertEqual(s.BANDS[:3], tuple(contract.BANDS))

    def test_table_coverage_and_size(self):
        effects = self.result["branch_effects"]
        shifts = self.result["branch_shifts"]
        cells = self.result["branch_cells"]
        bands = ("2-6", "7-12", "13-23", "2-23")
        models_paths = (s.MODELS, s.PATHS)
        self.assertEqual(
            [(r["model"], r["path"], r["band"]) for r in effects],
            list(itertools.product(*models_paths, bands)),
        )
        self.assertEqual(
            [(r["model"], r["path"], r["band"], r["shift"]) for r in shifts],
            list(itertools.product(*models_paths, bands, s.SHIFTS)),
        )
        self.assertEqual(
            [(r["model"], r["path"], r["season"], r["lead"]) for r in cells],
            list(itertools.product(*models_paths, range(1, 13), range(2, 24))),
        )
        self.assertEqual(len(cells), 6336)
        self.assertEqual(sum(np.isfinite(r["delta_rmse_bonferroni_lo"]) for r in effects), 24)
        self.assertTrue(all(r["n_undefined_rmse_draws"] == 0 for r in effects))
        self.assertTrue(all(r["n_undefined_change_rms_draws"] == 0 for r in effects))
        for row in effects:
            self.assertEqual(row["n_boot"], self.draws)
            self.assertEqual(
                row["n_cells"], 12 * (int(row["band"].split("-")[1]) - int(row["band"].split("-")[0]) + 1)
            )
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
        self.assertLess(len(stream.getvalue().encode()), 2 * 1024 * 1024)

    @staticmethod
    def rmse(x, y):
        return np.sqrt(np.mean((x - y) ** 2, axis=0))

    @staticmethod
    def correlation(x, y):
        # Explicit resampled series are centered directly instead of using moments.
        xc, yc = x - x.mean(0), y - y.mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (xc * yc).sum(0) / np.sqrt((xc * xc).sum(0) * (yc * yc).sum(0))
        return np.where((np.ptp(x, axis=0) > 0) & (np.ptp(y, axis=0) > 0), r, np.nan)

    def slow_score(self, normal, changed, truth):
        base_e = self.rmse(normal, truth)
        base_r = self.correlation(normal, truth)
        rows = []
        for perturbed in changed:
            rows.append(
                np.stack(
                    (
                        self.rmse(perturbed, normal),
                        self.rmse(perturbed, truth) - base_e,
                        self.correlation(perturbed, truth) - base_r,
                        base_e,
                        base_r,
                    )
                )
            )
        return np.array(rows)

    def test_explicit_year_resampling_and_leave_one_seed(self):
        truth = self.arrays["truth"]
        members = self.arrays["forecast"][0]
        changed_members = self.arrays["interventions"][0, :, 0]
        normal, changed = members.mean(0), changed_members.mean(0)
        points = self.slow_score(normal, changed, truth)
        starts = np.random.default_rng(20261228).integers(0, 23, (self.draws, 8))
        indices = ((starts[..., None] + np.arange(3)) % 23).reshape(self.draws, 24)[:, :23]
        np.testing.assert_array_equal(s.bootstrap_indices(self.draws), indices)
        scores = np.array(
            [self.slow_score(normal[idx], changed[:, idx], truth[idx]).mean(0) for idx in indices]
        )

        for band, lo, hi in (("2-6", 2, 6), ("7-12", 7, 12), ("13-23", 13, 23), ("2-23", 2, 23)):
            sl = slice(lo - 2, hi - 1)
            e = next(
                r
                for r in self.result["branch_effects"]
                if (r["model"], r["path"], r["band"]) == ("A", "local", band)
            )
            for si, shift in enumerate(s.SHIFTS):
                row = next(
                    r
                    for r in self.result["branch_shifts"]
                    if (r["model"], r["path"], r["band"], r["shift"]) == ("A", "local", band, shift)
                )
                for name, value in zip(s.METRICS, points[si, :, :, sl].mean(axis=(1, 2))):
                    self.assertAlmostEqual(row[name], value, places=12)
            for name, value in zip(s.METRICS, points[:, :, :, sl].mean(axis=(0, 2, 3))):
                self.assertAlmostEqual(e[name], value, places=12)
            by_draw = scores[..., sl].mean(axis=(2, 3))
            np.testing.assert_allclose(
                [e["change_rms_lo"], e["change_rms_hi"]],
                np.percentile(by_draw[:, 0], [2.5, 97.5]),
                atol=1e-12,
                rtol=0,
            )
            for name, col in (("rmse", 1), ("r", 2)):
                values = by_draw[:, col]
                defined = np.isfinite(values)
                self.assertEqual(e[f"n_undefined_{name}_draws"], int((~defined).sum()))
                bounds = np.percentile(values[defined], [2.5, 97.5])
                np.testing.assert_allclose(
                    [e[f"delta_{name}_lo"], e[f"delta_{name}_hi"]], bounds, atol=1e-12, rtol=0
                )
            corrected = np.percentile(by_draw[:, 1], [100 * 0.025 / 24, 100 * (1 - 0.025 / 24)])
            np.testing.assert_allclose(
                [e["delta_rmse_bonferroni_lo"], e["delta_rmse_bonferroni_hi"]],
                corrected,
                atol=1e-12,
                rtol=0,
            )
            omitted = []
            for i in range(5):
                keep = np.arange(5) != i
                a, b = members[keep].mean(0), changed_members[keep].mean(0)
                omitted.append(self.slow_score(a, b, truth)[:, 1, :, sl].mean())
            self.assertAlmostEqual(e["delta_rmse_leave_one_min"], min(omitted), places=12)
            self.assertAlmostEqual(e["delta_rmse_leave_one_max"], max(omitted), places=12)
            self.assertGreater(e["change_rms"], 0.5)
        for season, lead in ((1, 2), (4, 7), (12, 23)):
            cell = next(
                r
                for r in self.result["branch_cells"]
                if (r["model"], r["path"], r["season"], r["lead"]) == ("A", "local", season, lead)
            )
            for name, value in zip(s.METRICS, points[:, :, season - 1, lead - 2].mean(axis=0)):
                self.assertAlmostEqual(cell[name], value, places=12)

    def test_no_partial_cell_mean_when_r_is_undefined(self):
        for row in self.result["branch_effects"]:
            if row["model"] == "B" and row["band"] in ("7-12", "2-23"):
                self.assertEqual(row["n_undefined_r_cells"], 1)
                self.assertEqual(row["n_undefined_r_draws"], self.draws)
                for field in ("normal_r", "delta_r", "delta_r_lo", "delta_r_hi"):
                    self.assertTrue(np.isnan(row[field]))
                self.assertTrue(np.isfinite(row["delta_rmse"]))
        a = next(
            r
            for r in self.result["branch_effects"]
            if (r["model"], r["path"], r["band"]) == ("A", "local", "2-6")
        )
        self.assertEqual(a["n_undefined_r_cells"], 0)
        self.assertGreater(a["n_undefined_r_draws"], 0)
        self.assertLess(a["n_undefined_r_draws"], self.draws)

    def test_reject_invalid_shapes_values_and_draw_count(self):
        with self.assertRaisesRegex(ValueError, "truth"):
            s.tables(dict(self.arrays, truth=np.empty((22, 12, 22))), draws=1)
        bad = self.arrays["truth"].copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "truth"):
            s.tables(dict(self.arrays, truth=bad), draws=1)
        with self.assertRaisesRegex(ValueError, "positive"):
            s.tables(self.arrays, draws=0)


if __name__ == "__main__":
    unittest.main()
