"""Synthetic-only cross-checks for fifth-round statistics and signed report validation."""

import hashlib
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

if all(importlib.util.find_spec(name) for name in ("numpy", "torch", "scipy")):
    from validation import check_rank_scores as check
    from ocean_geo.report import csv_bytes
    from ocean_rank import report
    import numpy as np
else:
    check = None


def fixture():
    rng = np.random.default_rng(328)
    truth = rng.normal(size=(23, 12, 1))
    truth[0, :, 0] = np.linspace(-4, 4, 12)
    truth[-1, :, 0] = np.linspace(4, -4, 12)
    truth[:, 1] = 0.1
    fit = rng.normal(size=(70, 12, 1))
    fit[:, 2] = 0.15
    arrays = {k: rng.normal(size=shape) for k, shape in check.SHAPES.items()}
    arrays["truth"] = np.repeat(truth, 22, axis=2)
    arrays["fit_truth"] = np.repeat(fit, 22, axis=2)
    y = arrays["truth"]
    arrays["forecast"] = y + arrays["forecast"] * 0.5
    arrays["forecast"][0, 0, :, :, 0, 0] = 0.2
    arrays["truncated"] = arrays["forecast"] + arrays["truncated"] * 0.5
    arrays["truncated"][0] = arrays["forecast"][0] + 1e-7
    arrays["persistence"] += y
    arrays["interventions"] *= 0.2
    arrays["interventions"] += arrays["forecast"][:, :, :, None, None]
    # Opposite changes have zero mean increment but a positive change magnitude.
    arrays["interventions"][2, 0, :, 0, 0] = arrays["forecast"][2, 0] + 0.5
    arrays["interventions"][2, 0, :, 0, 1] = arrays["forecast"][2, 0] - 0.5
    arrays["thermal_cut"][0] = arrays["thermal"][0] + 1e-7
    arrays["projection_ss"] = np.abs(arrays["projection_ss"])
    arrays["projection_ss"][0, 0, 0, 0, 1, 0, 0] = 0
    arrays["singular"] = np.flip(np.sort(np.abs(arrays["singular"]), axis=3), axis=3)
    for i, width in enumerate(check.WIDTHS):
        arrays["singular"][i, :, :, width:] = 0
    arrays["checks"].fill(0)
    return arrays


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class RankScoreReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.draws = 43
        cls.arrays = fixture()
        cls.independent = check.calculate(cls.arrays, cls.draws)
        cls.published = report.calculate(cls.arrays, cls.draws)

    def test_every_table_and_field_against_direct_resampling(self):
        self.assertEqual({key: len(rows) for key, rows in self.independent.items()}, check.ROWS)
        self.assertEqual(set(self.published), set(self.independent))
        for name, rows in self.published.items():
            with self.subTest(table=name):
                check.geo.check_table(csv_bytes(rows), self.independent[name], name)
        comparisons = self.independent["comparisons"]
        family = [r for r in comparisons if np.isfinite(r["family_lo"])]
        self.assertEqual(len(family), 6)
        self.assertEqual({r["model"] for r in family}, {m + w for m in "ABC" for w in "48"})
        self.assertTrue(all(r["band"] == "13-23" and r["reference"] == r["model"][0] + "2" for r in family))
        self.assertTrue(all(r["n_boot"] == self.draws for r in comparisons))
        self.assertTrue(
            all(r["n_undefined_r_draws"] == self.draws for r in comparisons if r["reference"] == "zero")
        )
        for row in self.independent["directions"]:
            self.assertAlmostEqual(row["delta_mse"], row["increment_ms"] - row["alignment"], places=12)
            self.assertAlmostEqual(
                row["delta_mse"], row["delta_bias2"] + row["delta_centered_mse"], places=12
            )
            if row["width"] == 2:
                self.assertEqual(row["tail_fraction"], 0)

    def test_wrong_table_and_invalid_archive_rejected(self):
        for table, field in (
            ("comparisons", "leave_one_min"),
            ("directions", "tail_fraction"),
            ("thermal", "cut_gain"),
        ):
            rows = [dict(r) for r in self.published[table]]
            rows[0][field] += 0.1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                check.geo.check_table(csv_bytes(rows), self.independent[table], table)
        bad = dict(self.arrays, singular=self.arrays["singular"].copy())
        bad["singular"][0, :, :, 2] = bad["singular"][0, :, :, 1]
        with self.assertRaisesRegex(ValueError, "registered rank"):
            check.validate_arrays(bad)
        bad = dict(self.arrays, truncated=self.arrays["truncated"].copy())
        bad["truncated"][0, 0, 0, 0, 0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "rank-two truncation"):
            check.validate_arrays(bad)

    def test_report_seal_and_outer_review_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scores = root / "scores"
            scores.mkdir()
            files = {}
            for name, rows in self.published.items():
                blob = csv_bytes(rows)
                filename = name + ".csv"
                (scores / filename).write_bytes(blob)
                files[filename] = hashlib.sha256(blob).hexdigest()
            contents = dict(
                version=1,
                inputs={},
                rows=check.ROWS,
                files=files,
                sources={name: check.audit.hash_file(check.REPO / name) for name in check.SOURCE_FILES},
            )
            check.old.write_seal(root, "report", contents)
            self.assertEqual(check.read_report(root)[0], contents)
            target = scores / "directions.csv"
            target.write_bytes(target.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                check.read_report(root)
            ctx = SimpleNamespace(
                binding={
                    "forecasts": "a" * 64,
                    "checker_code": {"validation/replay_rank_outer.py": "b" * 64},
                }
            )
            doc = dict(
                version=1,
                forecasts="a" * 64,
                checker="b" * 64,
                checker_code=ctx.binding["checker_code"],
                cells=3960,
                states=11880,
                max_abs=1e-5,
                max_projection_rel=1e-7,
                max_checks=[0.0, 1e-7, 0.0],
            )
            check.old.write_seal(root, "outer_review", doc)
            self.assertEqual(check.checked_review(root, ctx)[0], doc)
            ctx.binding["forecasts"] = "c" * 64
            with self.assertRaisesRegex(ValueError, "binding differs"):
                check.checked_review(root, ctx)


if __name__ == "__main__":
    unittest.main()
