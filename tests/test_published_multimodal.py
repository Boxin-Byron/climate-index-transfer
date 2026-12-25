"""Independent checks on the small public tables. No weather fields or model weights."""

import csv
from pathlib import Path
from statistics import fmean
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results" / "nino34" / "multimodal"
SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()
BASES = {"raw", "monthly_ocean"}
MAIN = {("joint", "ocean"), ("both", "joint")}


def indexed(name, fields, count):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping = {tuple(row[field] for field in fields.split()): row for row in rows}
    if len(rows) != count or len(mapping) != count:
        raise ValueError(f"Unexpected rows or duplicate keys in {name}")
    return mapping


class PublicSourceResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = indexed("metrics.csv", "variant step season", 1001)
        cls.paired = indexed("paired.csv", "a b season block_years", 1170)

    def test_equal_season_weighting(self):
        methods = {(v, s) for v, s, k in self.metrics}
        self.assertEqual(len(methods), 77)
        self.assertEqual({v for v, s in methods if s == "0"}, BASES)
        self.assertEqual(len({v for v, s in methods if s == "60"}), 25)
        for v, s in methods:
            self.assertIn(s, {"0"} if v in BASES else {"20", "60", "120"})
            annual = self.metrics[v, s, "ALL"]
            self.assertEqual(int(annual["windows"]), 216)
            self.assertEqual(int(annual["members"]), 3 if v in BASES else 9)
            for k in SEASONS:
                cell = self.metrics[v, s, k]
                self.assertEqual(int(cell["n_years"]), 18)
                self.assertEqual(int(cell["windows"]), 18)
            for metric in ("r", "rmse", "mae", "bias", "sd_ratio"):
                expected = fmean(float(self.metrics[v, s, k][metric]) for k in SEASONS)
                self.assertAlmostEqual(float(annual[metric]), expected, delta=1e-9)

    def test_comparison_direction_and_block_lengths(self):
        pairs = {(a, b) for a, b, _, _ in self.paired}
        self.assertEqual(len(pairs), 30)
        self.assertLessEqual(MAIN, pairs)
        for a, b in pairs:
            for season in SEASONS + ["ALL"]:
                a_row = self.metrics[a, "0" if a in BASES else "60", season]
                b_row = self.metrics[b, "0" if b in BASES else "60", season]
                for block in ("2", "3", "5"):
                    row = self.paired[a, b, season, block]
                    for metric in ("rmse", "r"):
                        expected = float(a_row[metric]) - float(b_row[metric])
                        self.assertAlmostEqual(float(row["delta_" + metric]), expected, delta=1e-9)
                        self.assertLessEqual(
                            float(row[metric + "_low"]), float(row[metric + "_high"])
                        )
                    self.assertLessEqual(float(row["loo_min"]), float(row["excl_2015"]) + 1e-9)
                    self.assertLessEqual(float(row["excl_2015"]), float(row["loo_max"]) + 1e-9)

    def test_no_inflation_of_member_counts(self):
        rows = indexed("stability.csv", "variant step group_type group_id season", 762)
        for (variant, step, group, _, season), row in rows.items():
            self.assertIn(season, {"DJF", "ALL"})
            self.assertEqual(int(row["n_years"]), 18)
            self.assertEqual(step, "0" if variant in BASES else "60")
            self.assertIn(group, ("member", "ocean_seed", "adapter_seed"))
            self.assertEqual(int(row["members"]), 1 if group == "member" else 3)
            if variant in BASES:
                self.assertEqual(group, "member")
        for v in {k[0] for k in self.metrics}:
            n = sum(a == v and t == "member" and season == "ALL" for a, _, t, _, season in rows)
            self.assertEqual(n, 3 if v in BASES else 9)
