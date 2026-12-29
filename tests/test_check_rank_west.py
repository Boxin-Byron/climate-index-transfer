"""Synthetic-only validation of fitted coefficients and the western paired score tables."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

if all(importlib.util.find_spec(name) for name in ("numpy", "torch", "scipy")):
    from validation import check_rank_west as check
    from ocean_geo.report import csv_bytes
    from ocean_rank import west
    import numpy as np
else:
    check = None


def fixture(split, rng):
    shapes = check.shapes(split)
    n = shapes["truth"][0]
    x = rng.normal(size=shapes["x"])
    y = rng.normal(size=(n, 12, 1))
    if split == "fit":
        y[:, 2] = 0.125
    truth = np.repeat(y, 22, axis=2)
    x[:, :, :, :, 0] += truth * 0.5
    x[:, :, :, :, 2] += truth * 0.2
    # A degenerate design and a column dropped in training but varying in validation.
    x[..., 1, 0, 0] = 2 * x[..., 0, 0, 0] + 3
    if split == "fit":
        x[..., 2, 1, 0] = 0.5
        # The registered cutoff retains this near-collinear direction.
        x[..., 1, 4, 1] = x[..., 0, 4, 1] + 1e-8 * x[..., 1, 4, 1]
    return dict(x=x, truth=truth)


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class WesternReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(78)
        cls.fit, cls.val = fixture("fit", rng), fixture("val", rng)
        cls.fit["beta"], cls.published_design = west.fit(cls.fit["x"], cls.fit["truth"])
        cls.draws = 37
        cls.independent = check.calculate(cls.fit, cls.val, cls.draws)
        rows, design = west.tables(cls.fit, cls.val, cls.draws)
        cls.published = dict(west=rows, west_design=design)

    def test_coefficients_and_every_table(self):
        self.assertEqual({name: len(rows) for name, rows in self.independent.items()}, check.TABLES)
        for name, rows in self.published.items():
            with self.subTest(table=name):
                check.geo.check_table(csv_bytes(rows), self.independent[name], name)
        family = [row for row in self.independent["west"] if np.isfinite(row["family_lo"])]
        self.assertEqual(len(family), 9)
        self.assertTrue(
            all((r["variant"], r["reference"], r["band"]) == ("plus", "basic", "13-23") for r in family)
        )
        self.assertTrue(any(np.isfinite(row["delta_r_lo"]) for row in self.independent["west"]))
        truth = self.val["truth"].copy()
        truth[:, 2] = 0.125
        fitted, forecast = (
            check.predictions(data["x"][0, 0], self.fit["beta"][0, 0]) for data in (self.fit, self.val)
        )
        rows = check.score_rows(
            2, "A", fitted, forecast, self.fit["truth"], truth, check.geo.bootstrap_indices(self.draws)
        )
        self.assertTrue(all(np.isnan(row["r"]) and np.isnan(row["delta_r_lo"]) for row in rows))

    def test_degenerate_columns_and_leave_one_refit(self):
        members = self.fit["x"][0, 0]
        beta, stats = check.fit_model(members, self.fit["truth"])
        self.assertEqual(stats["rank_basic"][0, 0], 2)
        self.assertEqual(stats["rank_plus"][0, 0], 3)
        self.assertEqual(stats["rank_basic"][4, 1], 3)
        self.assertGreater(stats["condition_basic"][4, 1], 1e7)
        self.assertGreater(np.max(np.abs(beta[..., 4, 1])), 1e4)
        np.testing.assert_array_equal(beta[:, :, 3, 1, 0], np.zeros((6, 4)))
        self.assertGreater(np.max(np.abs(beta[0] - beta[1])), 1e-4)
        scaled, fitted = check.check_beta(self.fit, check.fit_coefficients(self.fit)[0])
        self.assertLess(scaled, 1e-6)
        self.assertLess(fitted, 1e-5)
        corrupt = dict(self.fit, beta=self.fit["beta"].copy())
        corrupt["beta"][0, 0, 1, 1, 3, 2, 2] += 0.01
        with self.assertRaisesRegex(ValueError, "coefficients differ"):
            check.check_beta(corrupt, check.fit_coefficients(self.fit)[0])
        rows = [dict(row) for row in self.published["west"]]
        rows[0]["leave_one_max"] += 0.1
        with self.assertRaisesRegex(ValueError, "leave_one_max"):
            check.geo.check_table(csv_bytes(rows), self.independent["west"], "west")

    def test_signed_fit_before_score_and_mutation_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fit_path = root / "west_fit.npz"
            np.savez(fit_path, **self.fit)
            code = check.code_hashes()
            sources = {name: check.audit.hash_file(check.REPO / name) for name in check.SOURCES}
            inputs = {
                name: "a" * 64
                for name in ("protocol", "selection", "inner_review", "forecasts", "outer_review")
            }
            doc = dict(version=1, inputs=inputs, sources=sources, fit=check.audit.hash_file(fit_path))
            fit_sha = check.rank.old.write_seal(root, "west_fit", doc)
            self.assertEqual(check.read_fit(root, inputs)[1], fit_sha)
            with self.assertRaises((ValueError, OSError)):
                check.read_fit_review(root, fit_sha, code)
            review = dict(
                version=1,
                west_fit=fit_sha,
                code=code,
                max_abs=1e-6,
                max_beta_scaled=1e-10,
                max_fitted=1e-10,
            )
            review_sha = check.rank.old.write_seal(root, "west_fit_review", review)
            self.assertEqual(check.read_fit_review(root, fit_sha, code), review_sha)
            with self.assertRaisesRegex(ValueError, "binding differs"):
                check.read_fit_review(root, "f" * 64, code)
            val_path = root / "west_val.npz"
            np.savez(val_path, **self.val)
            for name, rows in self.published.items():
                (root / (name + ".csv")).write_bytes(csv_bytes(rows))
            score = dict(
                version=1,
                west_fit=fit_sha,
                west_fit_review=review_sha,
                val=check.audit.hash_file(val_path),
                table=check.audit.hash_file(root / "west.csv"),
                design=check.audit.hash_file(root / "west_design.csv"),
            )
            check.rank.old.write_seal(root, "west", score)
            self.assertEqual(check.read_score(root, fit_sha, review_sha)[0], score)
            with self.assertRaisesRegex(ValueError, "already started"):
                check.run_fit(root, root, root, 1)
            with (root / "west.csv").open("ab") as f:
                f.write(b"\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                check.read_score(root, fit_sha, review_sha)


if __name__ == "__main__":
    unittest.main()
