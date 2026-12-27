import csv
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from validation import replay_memory_members as replay


@unittest.skipIf(np is None, "NumPy is unavailable")
class ReplayMembersTest(unittest.TestCase):
    def test_calendar_cross_year(self):
        bands = replay.masks()
        self.assertEqual(int(bands["8-19"].sum()), 144)
        self.assertEqual(int(bands["JAS_8-19"].sum()), 36)
        # JFM target in year y at lead 17 originates in September of year y-2.
        self.assertTrue(bands["JAS_8-19"][0, 15])
        self.assertFalse(bands["JAS_8-19"][0, 14])

    def test_bootstrap_identity_and_known_difference(self):
        truth = np.broadcast_to(np.arange(34.0)[:, None, None], replay.SHAPE).copy()
        rng = np.random.default_rng(20261226)
        indices = ((rng.integers(0, 34, (50, 12))[:, :, None] + np.arange(3)) % 34).reshape(50, 36)[:, :34]
        mask = {"all": np.ones((12, 22), bool)}
        result = replay.bootstrap(truth + 2, truth + 1, truth, mask, indices, batch=7)["all"]
        np.testing.assert_allclose(result[0][0], [0, 0], atol=1e-14)
        np.testing.assert_allclose(result[1][0], [1, 1], atol=1e-14)
        same = replay.bootstrap(truth, truth, truth, mask, indices, batch=3)["all"]
        np.testing.assert_allclose(same[0][0], [0, 0], atol=1e-14)
        np.testing.assert_allclose(same[1][0], [0, 0], atol=1e-14)
        constant = replay.bootstrap(np.ones_like(truth), truth, truth, mask, indices)["all"]
        self.assertEqual(constant[0][1], 50)
        self.assertTrue(np.isnan(constant[0][0]).all())

    def test_lead_wins_are_counted_per_lead(self):
        truth = np.broadcast_to(np.arange(34.0)[:, None, None], replay.SHAPE).copy()
        forecast = truth.copy()
        forecast[:, :, 11:] *= -1
        ham = truth + 0.5 * np.roll(truth, 1, axis=0)
        members = np.broadcast_to(forecast, (40,) + replay.SHAPE).copy()
        tables = replay.expected_tables({"B": members, "C": members, "Ham": ham, "truth": truth}, n_boot=2)
        comparison = next(
            row
            for row in tables["comparisons"]
            if row["model"] == "B40" and row["reference"] == "Ham" and row["band"] == "2-23"
        )
        self.assertEqual(comparison["lead_wins"], 11)
        self.assertEqual(comparison["lead_total"], 22)
        self.assertEqual(comparison["cell_wins"], 132)

    def test_complete_tables_and_tamper(self):
        truth = np.broadcast_to(np.arange(34.0)[:, None, None], replay.SHAPE).copy()
        members = np.stack([truth + i / 100 for i in range(40)])
        arrays = {"B": members, "C": members + 1, "Ham": truth, "truth": truth}
        tables = replay.expected_tables(arrays, n_boot=4)
        self.assertEqual(
            {k: len(v) for k, v in tables.items()},
            {"groups": 160, "signs": 40, "sizes": 200, "leads": 66, "comparisons": 40},
        )
        groups = [r for r in tables["groups"] if r["band"] == "2-23" and r["pair"] == "B-Ham"]
        self.assertEqual(
            [(r["seed_start"], r["seed_end"]) for r in groups], [(i, i + 4) for i in range(42, 82, 5)]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in tables.items():
                with (root / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    for row in rows:
                        writer.writerow(
                            {
                                k: "" if isinstance(v, float) and not np.isfinite(v) else v
                                for k, v in row.items()
                            }
                        )
            replay.check_tables(root, tables)
            path = root / "groups.csv"
            with path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = list(reader)
            for field, value in (("seed_start", "44"), ("group", "99"), ("delta_rmse", "9.9")):
                original = rows[0][field]
                rows[0][field] = value
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    replay.check_tables(root, tables)
                rows[0][field] = original


if __name__ == "__main__":
    unittest.main()
