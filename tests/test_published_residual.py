"""Compare the seasonal residual sensitivity study with its frozen counterparts."""

import csv
from pathlib import Path
from statistics import fmean
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results" / "nino34"
SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()


def load(folder, name, keys, n):
    with (ROOT / folder / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {tuple(row[field] for field in keys.split()): row for row in rows}
    if len(by_key) != n or len(rows) != n:
        raise ValueError(f"Unexpected row or key count in {name}")
    return by_key


class PublishedResiduals(unittest.TestCase):
    def test_common_calendar_connects_the_three_score_tables(self):
        rows = load("seasonal_residual", "matched", "method season", 221)
        comparisons = load("seasonal_residual", "matched_pairs", "a b season", 18)
        atm = load("grid_atmosphere", "leads", "lead experiment", 216)
        methods = {key[0] for key in rows}
        self.assertEqual(len(methods), 17)
        for method in methods:
            self.assertEqual(rows[method, "ALL"]["valid_windows"], "208")
            for k, season in enumerate(SEASONS):
                n = int(rows[method, season]["valid_windows"])
                self.assertEqual(n, 17 if k < 8 else 18)
            avg = fmean(float(rows[method, season]["rmse"]) for season in SEASONS)
            self.assertAlmostEqual(avg, float(rows[method, "ALL"]["rmse"]), delta=1e-10)
            if method.startswith("B"):
                self.assertAlmostEqual(avg, float(atm["7", method]["rmse"]), delta=1e-8)
        for season in SEASONS + ["ALL"]:
            for key in ("r", "rmse", "mae", "bias"):
                self.assertAlmostEqual(
                    float(rows["residual_raw", season][key]),
                    float(rows["B0_raw", season][key]),
                    delta=1e-7,
                )
        for (a, b, season), row in comparisons.items():
            diff = float(rows[a, season]["rmse"]) - float(rows[b, season]["rmse"])
            self.assertAlmostEqual(diff, float(row["delta_rmse"]), delta=1e-10)

    def test_same_starting_forecasts_and_comparisons(self):
        old = load("multimodal", "metrics", "variant step season", 1001)
        metrics = load("seasonal_residual", "metrics", "variant step season", 208)
        pairs = load("seasonal_residual", "paired", "a b season", 104)
        changes = load("seasonal_residual", "interaction", "a b season", 39)
        for season in SEASONS + ["ALL"]:
            start = old["monthly_ocean", "0", season]
            fixed = metrics["raw", "0", season]
            for key in ("rmse", "r", "mae", "bias", "sd_ratio"):
                self.assertAlmostEqual(float(fixed[key]), float(start[key]), delta=1e-7)
            for a, b in (("joint", "ocean"), ("both", "joint"), ("both", "ocean")):
                row = changes[a, b, season]
                original = float(old[a, "60", season]["rmse"]) - float(old[b, "60", season]["rmse"])
                updated = float(pairs[a, b, season]["delta_rmse"])
                self.assertAlmostEqual(float(row["pooled_delta_rmse"]), original, delta=1e-8)
                self.assertAlmostEqual(float(row["residual_delta_rmse"]), updated, delta=1e-8)
                self.assertAlmostEqual(float(row["delta_rmse"]), updated - original, delta=1e-8)
                self.assertLessEqual(float(row["rmse_low"]), float(row["rmse_high"]))
        for (a, b, season), row in pairs.items():
            left = metrics[a, "60", season]
            right = metrics[b, "0" if b == "raw" else "60", season]
            self.assertEqual(int(row["block_years"]), 3)
            for key in ("r", "rmse"):
                self.assertAlmostEqual(
                    float(row["delta_" + key]), float(left[key]) - float(right[key]), delta=1e-8
                )
                if season == "ALL":
                    mean = fmean(float(pairs[a, b, k]["delta_" + key]) for k in SEASONS)
                    self.assertAlmostEqual(float(row["delta_" + key]), mean, delta=1e-8)
