"""Validate both the signed input contributions and their plotting order."""

import csv
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results" / "ocean_shift"


class PublicDrift(unittest.TestCase):
    def test_both_transitions(self):
        with (ROOT / "drift.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 546)
        for v in rows:
            terms = ["mean", "pattern", "flanks", "outside", "variability"]
            self.assertAlmostEqual(sum(float(v[k]) for k in terms), float(v["forecast_change"]))
            self.assertAlmostEqual(
                float(v["after"]) - float(v["before"]) - float(v["target_change"]), float(v["bias_change"])
            )
            for term in terms:
                self.assertGreaterEqual(float(v[term + "_abs"]) + 1e-12, abs(float(v[term])))

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") and importlib.util.find_spec("numpy"),
        "Plot dependencies required",
    )
    def test_order_and_coverage(self):
        from scripts import plot_shift_drift as p

        rows = p.read_table(ROOT / "drift.csv", ("transition", "model", "band", "month"))
        panels = p.matrices(rows)
        self.assertEqual(panels.shape, (2, 9, 7))
        self.assertEqual(panels[1, 6, 2], float(rows["middle-late", "A", "13-23", "0"]["flanks"]))
        rows["early-middle", "C", "7-12", "0"]["mean"] = "10"
        with self.assertRaises(ValueError):
            p.matrices(rows)
