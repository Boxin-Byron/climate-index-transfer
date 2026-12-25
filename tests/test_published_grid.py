"""Cross-check all published Niño3.4 tables without importing any training code."""

import csv
from itertools import product
import json
from pathlib import Path
from statistics import fmean
import unittest


ROOT = Path(__file__).resolve().parents[1] / "results" / "nino34"
LEADS = range(1, 24)
MONTHS = range(1, 13)
TWOS = "JF FM MA AM MJ JJ JA AS SO ON ND DJ".split()
THREES = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()
METHODS = ("post", "ham", "pre", "scratch", "persistence")
AUX = (
    "B0_raw",
    "B0_cal",
    "B1_soi",
    "B2_slp",
    "B12_pressure",
    "B3_olr_boxes",
    "B3_olr_index",
    "B4_joint",
    "B4_joint_negctrl",
)
BANDS = ("2-6", "7-12", "13-18", "19-23", "2-23")


def read(path, keys, count):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[k] for k in keys.split()): r for r in rows}
    if len(result) != count or len(rows) != count:
        raise ValueError(f"Missing or duplicate keys in {path}")
    return result


def members(band, season):
    start, end = map(int, band.split("-"))
    months = MONTHS if season == "ALL" else [THREES.index(season) + 1]
    return [(str(lag), str(month)) for lag in range(start, end + 1) for month in months]


class PublishedGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocean = read("grid/cells.csv", "lead month method", 1656)
        cls.atm = read("grid_atmosphere/cells.csv", "lead month experiment", 2484)

    def test_calendar_seeds_and_archived_cnn(self):
        ham = json.loads((ROOT.parent / "Ham_scores.json").read_text(encoding="utf-8"))
        seeds = read("grid/seeds.csv", "lead month method seed", 2484)
        paired = read("grid/paired_cells.csv", "lead month", 276)
        for lead, month in product(LEADS, MONTHS):
            key = str(lead), str(month)
            label = (TWOS if lead == 1 else THREES)[month - 1]
            for method in METHODS + ("zero",):
                cell = self.ocean[key + (method,)]
                self.assertEqual((cell["n"], cell["season"]), ("34", label))
                self.assertEqual(cell["target_months"], "2" if lead == 1 else "3")
            for method, seed in product(("pre", "post", "scratch"), ("42", "43", "44")):
                self.assertEqual(seeds[key + (method, seed)]["season"], label)
            cnn = self.ocean[key + ("ham",)]
            self.assertAlmostEqual(
                float(cnn["r"]), ham["per_season"][lead - 1][month - 1], delta=1e-10
            )
            for field in ("r", "rmse"):
                diff = float(self.ocean[key + ("post",)][field]) - float(cnn[field])
                self.assertAlmostEqual(diff, float(paired[key]["delta_" + field]), delta=1e-10)

    def test_leads_average_seasons(self):
        leads = read("grid/leads.csv", "lead method", 138)
        pairs = read("grid/paired.csv", "lead a b block_years", 276)
        for lead in map(str, LEADS):
            for method, field in product(METHODS, ("r", "rmse")):
                avg = fmean(float(self.ocean[lead, str(month), method][field]) for month in MONTHS)
                self.assertAlmostEqual(avg, float(leads[lead, method][field]), delta=1e-10)
                if method != "post":
                    diff = float(leads[lead, "post"][field]) - avg
                    for length in ("2", "3", "5"):
                        row = pairs[lead, "post", method, length]
                        self.assertAlmostEqual(diff, float(row["delta_" + field]), delta=1e-10)

    def test_target_season_bands(self):
        scored = read("grid_bands/seasons.csv", "band season method", 325)
        pairs = read("grid_bands/season_pairs.csv", "band season a b", 130)
        for band, season in product(BANDS, THREES + ["ALL"]):
            slots = members(band, season)
            for method, metric in product(METHODS, ("r", "rmse")):
                avg = fmean(float(self.ocean[lead, month, method][metric]) for lead, month in slots)
                row = scored[band, season, method]
                self.assertEqual(int(row["cells"]), len(slots))
                self.assertAlmostEqual(avg, float(row[metric]), delta=1e-10)
                if method in ("ham", "pre"):
                    pair = pairs[band, season, "post", method]
                    diff = float(scored[band, season, "post"][metric]) - avg
                    self.assertAlmostEqual(diff, float(pair["delta_" + metric]), delta=1e-10)
                    width = pair[metric + "_sim_half_width"]
                    self.assertEqual(width == "", season == "ALL")
                    if width:
                        for side, sign in (("low", -1), ("high", 1)):
                            endpoint = float(pair[metric + "_sim_" + side])
                            self.assertAlmostEqual(
                                endpoint, diff + sign * float(width), delta=1e-10
                            )

    def test_lead_thresholds_and_zero_reference(self):
        leads = read("grid/leads.csv", "lead method", 138)
        for method, last in (("post", 11), ("ham", 17)):
            above = [k for k in range(2, 24) if float(leads[str(k), method]["r"]) >= 0.5]
            self.assertEqual(above, list(range(2, last + 1)))
        zero = float(leads["2", "zero"]["rmse"])
        for k in range(2, 24):
            self.assertEqual(leads[str(k), "zero"]["r"], "")
            self.assertAlmostEqual(float(leads[str(k), "zero"]["rmse"]), zero, delta=1e-12)
            self.assertEqual(float(leads[str(k), "post"]["rmse"]) > zero, k >= 19)
        winter = [float(self.ocean[str(k), "12", "post"]["r"]) for k in range(12, 17)]
        self.assertEqual([r >= 0.5 for r in winter], [True, False, False, True, True])

    def test_mse_decomposition_and_seasonal_contrasts(self):
        parts = {}
        for lead, month in product(map(str, LEADS), map(str, MONTHS)):
            zero = self.ocean[lead, month, "zero"]
            variance = float(zero["rmse"]) ** 2 - float(zero["bias"]) ** 2
            self.assertGreater(variance, 0.0)
            for method in METHODS:
                row = self.ocean[lead, month, method]
                corr = float(row["r"])
                terms = (
                    float(row["bias"]) ** 2,
                    variance * (float(row["sd_ratio"]) - corr) ** 2,
                    variance * (1 - corr**2),
                )
                self.assertAlmostEqual(sum(terms), float(row["rmse"]) ** 2, delta=1e-10)
                parts[lead, month, method] = terms
        # Rows in the report are means of MSE differences, not squared mean RMSEs.
        for months, expected in (
            ([12], (0.01147, -0.09731, -0.06042)),
            ([4], (0.01568, 0.09369, 0.06621)),
            (MONTHS, (0.00675, -0.04939, 0.05121)),
        ):
            for i, value in enumerate(expected):
                delta = fmean(
                    parts["7", str(month), "post"][i] - parts["7", str(month), "ham"][i]
                    for month in months
                )
                self.assertAlmostEqual(delta, value, delta=5.1e-6)

    def test_predictor_sample_sizes_follow_the_missing_months(self):
        groups = read("grid_bands/season_atmosphere.csv", "band season experiment", 585)
        leads = read("grid_atmosphere/leads.csv", "lead experiment", 216)
        gap = set(range(12 * 2009 + 5, 12 * 2009 + 11))
        for lead, month in product(map(str, LEADS), map(str, MONTHS)):
            expected = 0
            for year in range(2000, 2018):
                end = 12 * year + int(month) - 1 - max(1, int(lead) - 1)
                expected += gap.isdisjoint(range(end - 3, end))
            counts = {self.atm[lead, month, e]["n"] for e in AUX}
            self.assertEqual(counts, {str(expected)})
            for exp in AUX:
                row = self.atm[lead, month, exp]
                for ref, col in (("B0_raw", "delta_raw"), ("B0_cal", "delta_cal")):
                    delta = float(row["rmse"]) - float(self.atm[lead, month, ref]["rmse"])
                    self.assertAlmostEqual(delta, float(row[col]), delta=1.6e-8)
        for label in list(map(str, LEADS)) + ["2-23"]:
            slots = members(label if label == "2-23" else f"{label}-{label}", "ALL")
            for exp in AUX:
                self.check_atm_group(slots, exp, leads[label, exp])
        for band, season, exp in product(BANDS, THREES + ["ALL"], AUX):
            slots = members(band, season)
            row = groups[band, season, exp]
            n = sum(int(self.atm[lead, month, exp]["n"]) for lead, month in slots)
            self.assertEqual(int(row["valid_cell_years"]), n)
            self.check_atm_group(slots, exp, row)

    def check_atm_group(self, slots, exp, row):
        self.assertEqual(int(row["cells"]), len(slots))
        for field in ("rmse", "delta_raw", "delta_cal"):
            avg = fmean(float(self.atm[lead, month, exp][field]) for lead, month in slots)
            self.assertAlmostEqual(avg, float(row[field]), delta=1.1e-8)

    def test_identical_winter_ocean_baseline(self):
        gate = read("fno_fusion/metrics.csv", "experiment", 6)["G1_raw",]
        raw = read("fno_winter/metrics.csv", "member experiment", 36)["ens3_mean", "B0_raw"]
        for field in ("n_test", "eval_start", "eval_end", "r", "rmse", "mae", "bias", "std_ratio"):
            self.assertEqual(gate[field], raw[field])
