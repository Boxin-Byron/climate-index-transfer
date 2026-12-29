"""Synthetic independent four-arm scoring and report tamper checks."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if all(importlib.util.find_spec(name) for name in ("numpy", "torch", "scipy")):
    from validation import check_shift_scores as check
    from ocean_geo.report import csv_bytes
    from ocean_shift import scores
    import numpy as np
else:
    check = None


def fixture():
    rng = np.random.default_rng(95673)
    truth = rng.normal(size=(88, 12, 1))
    truth[:, 1] = 0.1
    truth = np.repeat(truth, 22, axis=2)
    pred = truth + rng.normal(scale=0.6, size=check.SHAPES["forecast"])
    pred[:, 1] += 0.1
    pred[:, 2] -= 0.3
    pred[:, 3] += 0.5
    pred[0, 1, :, :, 0, 0] = 0.2
    return dict(truth=truth, forecast=pred, persistence=truth[65:] + rng.normal(size=(23, 12, 22)))


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class ShiftDevelopmentScoresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.draws = 73
        cls.arrays = fixture()
        cls.independent = check.tables(cls.arrays, cls.draws)
        cls.published = scores.tables(cls.arrays, cls.draws)

    def test_all_six_tables_match_production_by_cell_and_field(self):
        self.assertEqual(set(self.independent), set(self.published))
        for name, rows in self.published.items():
            with self.subTest(name=name):
                self.assertEqual(len(rows), check.ROWS[name])
                check.geo.check_table(csv_bytes(rows), self.independent[name], name)

    def test_synchronized_bootstrap_and_primary_family(self):
        for block in (2, 3, 5):
            idx = check.block_indices(self.draws, block)
            self.assertEqual(idx.shape, (self.draws, 23))
            self.assertTrue(np.all((idx >= 0) & (idx < 23)))
            blocks = idx[:, : 23 // block * block].reshape(self.draws, -1, block)
            self.assertTrue(np.all(np.diff(blocks, axis=2) % 23 == 1))
        self.assertTrue(
            np.array_equal(check.block_indices(self.draws, 3), check.geo.bootstrap_indices(self.draws))
        )
        comparisons = self.independent["comparisons"]
        self.assertEqual(sum(np.isfinite(row["family_lo"]) for row in comparisons), 3)
        primary = next(
            r
            for r in comparisons
            if r["model"] == "B_SP" and r["reference"] == "B_R" and r["band"] == "13-23"
        )
        nominal = next(r for r in self.independent["robustness"] if r["model"] == "B" and r["block"] == 3)
        for a, b in (
            ("delta_rmse", "delta_rmse"),
            ("delta_rmse_lo", "lo"),
            ("delta_rmse_hi", "hi"),
            ("family_lo", "family_lo"),
            ("family_hi", "family_hi"),
        ):
            self.assertAlmostEqual(primary[a], nominal[b])
        self.assertTrue(
            all(r["n_undefined_r_draws"] == self.draws for r in comparisons if r["reference"] == "zero")
        )

    def test_robustness_resamples_bias_centered_error_and_period_gap(self):
        row = self.independent["robustness"][2]
        self.assertEqual((row["model"], row["block"]), ("A", 5))
        error = self.arrays["forecast"][0].mean(axis=1) - self.arrays["truth"]
        late, middle = error[[3, 0], 65:, :, 11:], error[[3, 0], 50:65, :, 11:]
        late_ids = check.block_indices(self.draws, 5)
        middle_ids = check.block_indices(self.draws, 5, 15, 20261230)

        def expected(l, m):
            b = l.mean(axis=1)
            fields = (b**2, ((l - b[:, None]) ** 2).mean(axis=1), (b - m.mean(axis=1)) ** 2)
            return np.array([(v[0] - v[1]).mean() for v in fields])

        points = expected(late, middle)
        samples = [expected(late[:, l], middle[:, m]) for l, m in zip(late_ids, middle_ids)]
        for i, name in enumerate(("bias2", "centered", "gap_ms")):
            self.assertAlmostEqual(row["delta_" + name], points[i])
            lo, hi = np.quantile(np.asarray(samples)[:, i], (0.025, 0.975))
            self.assertAlmostEqual(row[name + "_lo"], lo)
            self.assertAlmostEqual(row[name + "_hi"], hi)

    def test_wrong_contrast_and_order_rejected(self):
        rows = [dict(r) for r in self.published["factorial"]]
        rows[0]["delta_centered"] += 0.07
        with self.assertRaisesRegex(ValueError, "delta_centered"):
            check.geo.check_table(csv_bytes(rows), self.independent["factorial"], "factorial")
        rows = list(self.published["robustness"])
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, "block"):
            check.geo.check_table(csv_bytes(rows), self.independent["robustness"], "robustness")

    def test_report_seals_and_source_list(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "scores"
            directory.mkdir()
            payload = b"test\n1\n"
            digest = hashlib.sha256(payload).hexdigest()
            names = {name + ".csv" for name in check.ROWS}
            for name in names:
                (directory / name).write_bytes(payload)
            report = dict(
                version=1,
                inputs={},
                rows=check.ROWS,
                sources={name: check.audit.hash_file(check.REPO / name) for name in check.SOURCE_FILES},
                files={name: digest for name in names},
            )

            def seal():
                content = json.dumps(report).encode("utf-8")
                (root / "report.json").write_bytes(content)
                (root / "report.sha256").write_text(
                    hashlib.sha256(content).hexdigest() + "\n", encoding="ascii"
                )

            seal()
            self.assertEqual(check.read_report(root)[0], report)
            target = directory / "factorial.csv"
            target.write_bytes(payload + b"2\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                check.read_report(root)
            target.write_bytes(payload)
            del report["sources"]["ocean_shift/repeat.py"]
            seal()
            with self.assertRaisesRegex(ValueError, "source list"):
                check.read_report(root)


if __name__ == "__main__":
    unittest.main()
