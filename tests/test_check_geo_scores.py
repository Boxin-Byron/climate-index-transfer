"""Synthetic all-table comparison with direct bootstrap and signed-table rejection."""

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

if all(importlib.util.find_spec(name) for name in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_geo import report
    from validation import check_geo_scores as check
else:
    check = None


def fixture():
    rng = np.random.default_rng(527)
    y = rng.normal(size=(23, 12, 1))
    y[0, :, 0] = np.linspace(-4, 4, 12)
    y[-1, :, 0] = np.linspace(4, -4, 12)
    y[:, 1] = 0.1
    truth = np.repeat(y, 22, axis=2)
    fit = rng.normal(size=(70, 12, 1))
    fit[:, 2] = 0.15
    fit_truth = np.repeat(fit, 22, axis=2)
    strength = np.linspace(0.2, 1.4, 22)
    forecast = truth + 0.6 * strength * rng.normal(size=check.SHAPES["forecast"])
    previous = truth + 0.9 * strength * rng.normal(size=check.SHAPES["previous"])
    source = truth + rng.normal(size=check.SHAPES["source"])
    forecast[0, :, :, 0, 0] = 0.1
    intervention = forecast[:, :, None, None] + 0.3 * rng.normal(size=check.SHAPES["interventions"])
    # One path's +5 and -5 shifts have opposite changes; they must be scored first.
    intervention[1, :, 0, 0] = forecast[1] + 0.5
    intervention[1, :, 0, 1] = forecast[1] - 0.5
    # One path/shift is constant unless the final year is resampled.
    intervention[2, :, 1, 2, :, 4, 7] = 0.1
    intervention[2, :, 1, 2, -1, 4, 7] = 1.7
    thermal = rng.normal(size=check.SHAPES["thermal"])
    projection = np.abs(rng.normal(size=check.SHAPES["projection_ss"]))
    projection[0, 0, 0, 1, 3, 8] = 0
    return dict(
        truth=truth,
        fit_truth=fit_truth,
        forecast=forecast,
        previous=previous,
        source=source,
        fit_pred=fit_truth + rng.normal(size=check.SHAPES["fit_pred"]),
        persistence=truth + rng.normal(size=check.SHAPES["persistence"]),
        interventions=intervention,
        thermal=thermal,
        projection_ss=projection,
    )


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class GeographicScoreReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.draws = 43
        cls.arrays = fixture()
        cls.independent = check.calculate(cls.arrays, draws=cls.draws)
        cls.published = report.calculate(cls.arrays, draws=cls.draws)

    def test_every_table_and_field_directly_resampled(self):
        self.assertEqual({k: len(v) for k, v in self.independent.items()}, check.ROWS)
        for name, rows in self.published.items():
            with self.subTest(table=name):
                check.check_table(report.csv_bytes(rows), self.independent[name], name)
        comparisons = self.independent["comparisons"]
        self.assertEqual(len(comparisons), 105)
        self.assertTrue(all(row["n_boot"] == self.draws for row in comparisons))
        self.assertTrue(
            all(
                row["n_undefined_r_draws"] == self.draws
                for row in comparisons
                if row["reference"] == "zero"
            )
        )
        effects = self.independent["branch_effects"]
        self.assertEqual(sum(np.isfinite(row["delta_rmse_bonferroni_lo"]) for row in effects), 24)
        self.assertTrue(all(row["n_boot"] == self.draws for row in effects))
        self.assertTrue(all(row["n_undefined_seasons"] == 1 for row in self.independent["extremes"]))

    def test_wrong_table_values_and_coverage_fail(self):
        rows = self.published["comparisons"]
        wrong = [dict(row) for row in rows]
        wrong[0]["delta_rmse_lo"] += 0.1
        with self.assertRaisesRegex(ValueError, "delta_rmse_lo"):
            check.check_table(report.csv_bytes(wrong), self.independent["comparisons"], "comparisons")
        wrong = [dict(row) for row in self.published["branch_shifts"]]
        wrong[0]["shift"] = -5
        with self.assertRaisesRegex(ValueError, "shift"):
            check.check_table(report.csv_bytes(wrong), self.independent["branch_shifts"], "branch_shifts")
        wrong = self.published["extremes"][:-1]
        with self.assertRaisesRegex(ValueError, "row count"):
            check.check_table(report.csv_bytes(wrong), self.independent["extremes"], "extremes")

    def test_report_seal_sources_and_all_output_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scores = root / "scores"
            scores.mkdir()
            files = {}
            for name, rows in self.published.items():
                payload = report.csv_bytes(rows)
                filename = name + ".csv"
                (scores / filename).write_bytes(payload)
                files[filename] = hashlib.sha256(payload).hexdigest()
            contents = dict(
                version=1,
                inputs={},
                rows=check.ROWS,
                files=files,
                sources={
                    name: hashlib.sha256((check.REPO / name).read_bytes()).hexdigest()
                    for name in check.SOURCE_FILES
                },
            )
            blob = json.dumps(contents).encode()
            (root / "report.json").write_bytes(blob)
            (root / "report.sha256").write_text(hashlib.sha256(blob).hexdigest() + "\n", encoding="ascii")
            self.assertEqual(check.read_report(root)[0], contents)
            target = scores / "extremes.csv"
            target.write_bytes(target.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                check.read_report(root)


if __name__ == "__main__":
    unittest.main()
