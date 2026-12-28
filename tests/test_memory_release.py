"""Cross-check the public Phase 1.2 tables without weights, fields or dependencies."""

import csv
import json
import unittest
from pathlib import Path
from statistics import mean


BASE = Path(__file__).resolve().parents[1] / "results" / "ocean_memory"
CANDIDATES = ("D0", "D1", "D2", "D3")


def table(path, keys):
    with (BASE / path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    index = {tuple(row[k] for k in keys.split()): row for row in rows}
    if not rows or len(index) != len(rows):
        raise ValueError(f"Empty table or duplicate keys in {path}")
    return index


def average(cells, field):
    return mean(float(c[field]) for c in cells)


def beats(a, b):
    return float(a["r"]) > float(b["r"]) and float(a["rmse"]) < float(b["rmse"])


class PublicMemoryStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = json.loads((BASE / "scores/gate.json").read_text(encoding="utf-8"))
        cls.primary = cls.gate["primary"]
        cls.bands = table("scores/bands.csv", "model band")

    def test_development_choice(self):
        rows = table("dev_summary.csv", "model epoch mode step")
        eligible = [row for row in rows.values() if row["model"] in CANDIDATES]
        self.assertEqual((len(rows), len(eligible)), (195, 160))
        winner = min(
            eligible,
            key=lambda row: (
                float(row["mean_seed_val_rmse_all"]),
                int(row["epoch"]),
                int(row["step"]),
                row["mode"] != "head",
                row["model"],
            ),
        )
        self.assertEqual([row for row in rows.values() if row["primary"] == "True"], [winner])
        self.assertEqual(winner["model"], self.primary)
        for model in CANDIDATES:
            trial = rows[model, winner["epoch"], winner["mode"], winner["step"]]
            self.assertEqual(trial["deployments"], model)
        alt = rows[
            self.primary, winner["epoch"], "full" if winner["mode"] == "head" else "head", winner["step"]
        ]
        self.assertEqual(alt["deployments"], "Dalt")

    def test_gate_from_cells(self):
        cells = table("scores/cells.csv", "model season lead")
        seasons = table("scores/seasons.csv", "model season")
        leads = table("scores/leads.csv", "model lead")
        self.assertEqual(len(cells), 16 * 264)
        months = [str(i) for i in range(1, 13)]
        offsets = [str(i) for i in range(2, 24)]
        for model in (self.primary, "Ham", "Hu"):
            for s in months:
                for l in offsets:
                    row = cells[model, s, l]
                    self.assertEqual(int(row["origin_month"]), (int(s) - int(l)) % 12 + 1)
                    mse = sum(float(row[k]) for k in ("mse_bias2", "mse_reg", "mse_uncorr"))
                    self.assertAlmostEqual(mse, float(row["rmse"]) ** 2, places=10)
            for key in ("r", "rmse"):
                for s in months:
                    avg = average([cells[model, s, l] for l in offsets], key)
                    self.assertAlmostEqual(avg, float(seasons[model, s][key]), places=10)
                for l in offsets:
                    avg = average([cells[model, s, l] for s in months], key)
                    self.assertAlmostEqual(avg, float(leads[model, l][key]), places=10)
                avg = average([cells[model, s, l] for s in months for l in offsets], key)
                self.assertAlmostEqual(avg, float(self.bands[model, "2-23"][key]), places=10)
        passed = []
        for rival in ("Ham", "Hu"):
            m = self.primary
            n_cells = sum(beats(cells[m, s, l], cells[rival, s, l]) for l in offsets for s in months)
            n_leads = sum(beats(leads[m, l], leads[rival, l]) for l in offsets)
            n_seasons = sum(beats(seasons[m, s], seasons[rival, s]) for s in months)
            summary = self.gate["primary_vs_" + rival.lower()]
            self.assertEqual(
                (n_cells, n_leads, n_seasons),
                (summary["cell_wins"], summary["lead_wins"], summary["season_wins"]),
            )
            full = beats(self.bands[m, "2-23"], self.bands[rival, "2-23"])
            passed.append(full and n_cells >= 212 and n_leads >= 20 and n_seasons >= 11)
            self.assertEqual(passed[-1], summary["coverage_met"])
        self.assertEqual(all(passed), self.gate["coverage_met"])
        self.assertFalse(self.gate["advance_authorized"])

    def test_thermal_and_residual_terms(self):
        response = table("response/pairs.csv", "label band component")
        pairs = table("signals/pairs.csv", "model band")
        for model in CANDIDATES + ("Dalt",):
            for band in self.gate["bands"]:
                for key, label in (
                    ("high_h_minus_low_h", "all_forecast"),
                    ("cold_minus_warm", "cold_minus_warm_forecast"),
                ):
                    parts = ("linear_state", "spatial", "interaction", "network")
                    total = sum(float(response[model, band, c][key]) for c in parts)
                    self.assertAlmostEqual(total, float(pairs[model, band][label]), delta=2e-5)
        directions = table("directions/directions.csv", "contrast band quarter direction metric")
        for a, b in (("B", "Ham"), ("C", "B"), (self.primary, "B")):
            for band in ("8-19", "13-23"):
                obs = float(self.bands[a, band]["r"]) - float(self.bands[b, band]["r"])
                parts = [("state", "r_state"), ("joint", "r_contribution"), ("joint", "r_remaining")]
                total = sum(float(directions[a + "-" + b, band, "ALL", d, k]["value"]) for d, k in parts)
                self.assertAlmostEqual(total, obs, places=8)

    def test_same_cells_in_the_two_warm_cold_analyses(self):
        pairs = table("signals/pairs.csv", "model band")
        sensitivities = table("asymmetry.csv", "quantity scale state")
        self.assertEqual(len(sensitivities), 66)
        ids = {(name, scale) for name, scale, state in sensitivities}
        for name, scale in ids:
            rows = [sensitivities[name, scale, s] for s in ("cold", "warm", "cold_minus_warm")]
            for q in rows:
                self.assertEqual(q["point_common_cells"], pairs[self.primary, "13-23"]["common_cells"])
                self.assertEqual(int(q["boot_n_valid"]) + int(q["boot_no_common_cells"]), 10000)
            a, b, c = [float(q["point"]) for q in rows]
            self.assertAlmostEqual(a - b, c, places=10)
        for m in ("Ham", "B", "C", self.primary):
            value = float(sensitivities[m, "raw", "cold_minus_warm"]["point"])
            self.assertAlmostEqual(value, float(pairs[m, "13-23"]["cold_minus_warm_forecast"]), places=10)

    def test_single_model_and_ensemble_errors(self):
        spread = table("development_spread.csv", "model mode step band")
        settings = table("dev_summary.csv", "model epoch mode step")
        self.assertEqual(len(spread), 240)
        for (m, mode, step, band), z in spread.items():
            residual = float(z["mean_member_mse"]) - float(z["ensemble_mse"])
            self.assertAlmostEqual(residual, float(z["spread_mse"]), places=11)
            if band == "2-23":
                trial = settings[m, "4", mode, step]
                self.assertAlmostEqual(
                    float(z["mean_member_rmse"]), float(trial["mean_seed_val_rmse_all"]), places=9
                )
                self.assertAlmostEqual(
                    float(z["ensemble_rmse"]), float(trial["ensemble_val_rmse_all"]), places=9
                )
        members = table("member_spread.csv", "model n_members band")
        self.assertEqual(len(members), 16)
        for (m, n, band), row in members.items():
            v = float(row["spread_mse"])
            self.assertAlmostEqual(float(row["ensemble_mse"]) + v, float(row["mean_member_mse"]), places=11)
            for k in (1, 5, 10, 20, 40):
                value = row[f"expected_mse_k{k}"]
                if k > int(n):
                    self.assertEqual(value, "")
                    continue
                expected = float(row["ensemble_mse"]) + (int(n) - k) / (k * (int(n) - 1)) * v
                self.assertAlmostEqual(float(value), expected, places=11)

    def test_routing_stopping_rule(self):
        directory = "../ocean_routing/scores/"
        summary = json.loads((BASE / directory / "summary.json").read_text(encoding="utf-8"))
        records = table(directory + "bands.csv", "model mode step neutral band")
        cells = table(directory + "cells.csv", "model season lead")
        self.assertEqual((len(records), len(cells)), (184, 1056))
        eligible = []
        for band in ("2-23", "8-19", "13-23", "JAS_8-19"):
            low, high = map(int, band.split("_")[-1].split("-"))
            rows = {}
            for m in ("C", "E0", "E1", "E2"):
                stats = records[m, "full", "72", "0", band]
                group = [
                    v
                    for (name, s, l), v in cells.items()
                    if name == m
                    and low <= int(l) <= high
                    and (not band.startswith("JAS") or 7 <= (int(s) - int(l)) % 12 + 1 <= 9)
                ]
                self.assertEqual(len(group), int(stats["n_cells"]))
                rows[m] = {k: average(group, k) for k in ("r", "rmse")}
                for k in rows[m]:
                    self.assertAlmostEqual(rows[m][k], float(stats[k]), places=9)
            if not band.startswith("JAS"):
                eligible.append(beats(rows["E2"], rows["C"]))
        self.assertEqual(all(eligible), summary["primary"]["historical_review_basis"])

    def test_benchmark_counts_from_member_cells(self):
        ensemble = table("member_context/cells.csv", "model season lead")
        refs = table("scores/cells.csv", "model season lead")
        comparisons = table("member_context/comparisons.csv", "model reference band")
        self.assertEqual((len(ensemble), len(comparisons)), (528, 32))

        def aggregate(group):
            return {k: average(group, k) for k in ("r", "rmse")}

        for (m, ref, b), q in comparisons.items():
            lo, hi = map(int, b.split("-"))
            offsets = [str(i) for i in range(lo, hi + 1)]
            months = [str(i) for i in range(1, 13)]

            def compare(months, offsets):
                a = aggregate([ensemble[m, s, l] for l in offsets for s in months])
                z = aggregate([refs[ref, s, l] for l in offsets for s in months])
                return a, z

            wins = sum(beats(ensemble[m, s, l], refs[ref, s, l]) for l in offsets for s in months)
            self.assertEqual(int(q["cell_wins"]), wins)
            self.assertEqual(int(q["lead_wins"]), sum(beats(*compare(months, [l])) for l in offsets))
            self.assertEqual(int(q["season_wins"]), sum(beats(*compare([s], offsets)) for s in months))
            first, second = compare(months, offsets)
            for k in ("r", "rmse"):
                self.assertAlmostEqual(first[k] - second[k], float(q["delta_" + k]), places=10)
        leads = table("member_scores/leads.csv", "model lead")
        seasons = table("scores/seasons.csv", "model season")
        # Rebuild the reported marginal results from cells independently of
        # both lead curves. These are descriptive checks, outside the gate.
        months = [str(i) for i in range(1, 13)]
        offsets = [str(i) for i in range(2, 24)]
        for lead in offsets:
            ham = average([refs["Ham", s, lead] for s in months], "rmse")
            c40 = average([ensemble["C40", s, lead] for s in months], "rmse")
            self.assertAlmostEqual(ham, float(leads["Ham", lead]["rmse"]), places=10)
            self.assertAlmostEqual(c40, float(leads["C40", lead]["rmse"]), places=10)
            self.assertLess(c40, ham)
        for season in months:
            ham = average([refs["Ham", season, t] for t in offsets], "rmse")
            c40 = average([ensemble["C40", season, t] for t in offsets], "rmse")
            self.assertAlmostEqual(ham, float(seasons["Ham", season]["rmse"]), places=10)
            self.assertLess(c40, ham)
        improved = sum(
            float(ensemble["C40", s, t]["rmse"]) < float(refs["Ham", s, t]["rmse"])
            for s in months for t in offsets
        )
        self.assertEqual(improved, 204)

    def test_member_mse_terms_are_additive(self):
        cells = table("member_context/cells.csv", "model season lead")
        refs = table("scores/cells.csv", "model season lead")
        spread = table("member_spread.csv", "model n_members band")
        for (model, n, band), summary in spread.items():
            if n != "40" or band.startswith("JAS"):
                continue
            low, high = map(int, band.split("-"))
            squared = []
            for (name, season, lead), row in cells.items():
                if name != model + "40" or not low <= int(lead) <= high:
                    continue
                variance = float(refs["Ham", season, lead]["obs_sd"]) ** 2
                corr = float(row["r"])
                bias2 = float(row["bias"]) ** 2
                amplitude = variance * (float(row["sd_ratio"]) - corr) ** 2
                unexplained = variance * (1 - corr**2)
                mse = bias2 + amplitude + unexplained
                self.assertAlmostEqual(mse, float(row["rmse"]) ** 2, places=10)
                squared.append(mse)
            self.assertEqual(len(squared), int(summary["n_cells"]))
            self.assertAlmostEqual(mean(squared), float(summary["ensemble_mse"]), places=10)

    def test_ensemble_comparisons(self):
        leads = table("member_scores/leads.csv", "model lead")
        groups = table("member_scores/groups.csv", "pair band group")
        comparisons = table("member_scores/comparisons.csv", "model reference band")
        for a, b in (("B40", "Ham"), ("C40", "B40")):
            for band in self.gate["bands"]:
                low, high = map(int, band.split("-"))
                offsets = [str(i) for i in range(low, high + 1)]
                stats = comparisons[a, b, band]
                wins = sum(beats(leads[a, i], leads[b, i]) for i in offsets)
                self.assertEqual(wins, int(stats["lead_wins"]))
                x, y = a[0], b.removesuffix("40")
                group = groups[x + "-" + y, band, "1"]
                self.assertEqual((group["seed_start"], group["seed_end"]), ("42", "46"))
                for key in ("r", "rmse"):
                    estimate = mean(float(leads[a, l][key]) - float(leads[b, l][key]) for l in offsets)
                    self.assertAlmostEqual(estimate, float(stats["delta_" + key]), places=9)
                    original = float(self.bands[x, band][key]) - float(self.bands[y, band][key])
                    self.assertAlmostEqual(original, float(group["delta_" + key]), places=9)


if __name__ == "__main__":
    unittest.main()
