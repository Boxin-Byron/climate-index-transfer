"""Reproduce the public development comparisons using just the released tables."""

import csv
import itertools
import math
from pathlib import Path
from statistics import fmean
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results" / "ocean_geo"
BANDS = ("2-6", "7-12", "13-23", "2-23")
PATHS = (
    "local",
    "second",
    "local_physical",
    "local_learned",
    "second_physical",
    "second_learned",
    "local_conditional",
    "second_conditional",
)
LEADS = range(2, 24)
SEASONS = range(1, 13)


def table(file, *keys):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    result = {tuple(z[k] for k in keys): z for z in source}
    if len(source) != len(result):
        raise ValueError("Duplicate key in " + file)
    return result


def number(v):
    return float(v) if v != "" else math.nan


def between(band):
    a, b = map(int, band.split("-"))
    return range(a, b + 1)


def group(cells, m, leads, seasons):
    records = [cells[m, str(s), str(l)] for s, l in itertools.product(seasons, leads)]
    return tuple(fmean(number(z[k]) for z in records) for k in ("r", "rmse"))


def wins(u, v):
    return u[0] > v[0] and u[1] < v[1]


class PublicDevelopment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = table("scores/cells.csv", "model", "season", "lead")
        cls.axes = table("scores/axes.csv", "model", "axis", "value")
        cls.bands = table("scores/bands.csv", "model", "band")
        cls.comparisons = table("scores/comparisons.csv", "model", "reference", "band")

    def match(self, a, b):
        if math.isnan(a):
            self.assertTrue(math.isnan(b))
        else:
            self.assertAlmostEqual(a, b, places=9)

    def test_schedule_one_paired_standard_error(self):
        grid = table("inner.csv", "model", "band", "pre_epoch", "mode")
        self.assertEqual(len(grid), 36)
        for m, b in itertools.product("ABC", BANDS[:3]):
            items = [grid[m, b, p, mode] for p, mode in itertools.product(("1", "4"), ("source", "ridge"))]

            def preference(q):
                return q["mode"] != "source", int(q["pre_epoch"])

            best = min(items, key=lambda q: (float(q["rmse"]), preference(q)))
            eligible = []
            for z in items:
                self.assertEqual(int(z["n_cells"]), len(between(b)) * 12)
                self.assertEqual(int(z["minimum"]), int(z is best))
                change = float(z["rmse"]) - float(best["rmse"])
                self.match(change, float(z["delta_rmse"]))
                ok = change <= float(z["paired_se"]) + 1e-12
                self.assertEqual(int(z["eligible"]), int(ok))
                if ok:
                    eligible.append(z)
            choice = min(eligible, key=preference)
            self.assertEqual([r for r in items if r["selected"] == "1"], [choice])
            if choice["mode"] == "source":
                for l, s in itertools.product(between(b), SEASONS):
                    for k in ("r", "rmse"):
                        self.match(
                            number(self.cells[m, str(s), str(l)][k]),
                            number(self.cells[m + "_source", str(s), str(l)][k]),
                        )

    def test_cell_averaging_and_anchor(self):
        self.assertEqual((len(self.cells), len(self.axes), len(self.bands)), (2904, 374, 77))
        for row in self.cells.values():
            mse = sum(number(row[k]) for k in ("bias2", "amplitude", "unexplained"))
            self.match(number(row["rmse"]) ** 2, mse)
            self.match(number(row["mse"]), mse)
        for (m, b), z in self.bands.items():
            leads = between(b)
            self.assertEqual(int(z["n_cells"]), 12 * len(leads))
            for value, k in zip(group(self.cells, m, leads, SEASONS), ("r", "rmse")):
                self.match(value, number(z[k]))
            if m in "ABC":
                self.match(float(z["mean_seed_rmse"]) - float(z["rmse"]), float(z["ensemble_gain"]))
        for (m, axis, v), z in self.axes.items():
            sl = ([int(v)], SEASONS) if axis == "lead" else (LEADS, [int(v)])
            for value, k in zip(group(self.cells, m, *sl), ("r", "rmse")):
                self.match(value, number(z[k]))
        old = table("../ocean_cell/dev_summary.csv", "model", "pre_epoch", "ft_epoch")
        for m in "ABC":
            for k in ("r", "rmse"):
                self.match(
                    float(old[m, "1", "0"]["ensemble_" + k]), float(self.bands[m + "_previous", "2-23"][k])
                )

    def test_paired_coverage(self):
        self.assertEqual(len(self.comparisons), 105)
        for (m, o, b), row in self.comparisons.items():
            leads = between(b)
            self.assertEqual(int(row["n_boot"]), 10000)
            for k in ("r", "rmse"):
                self.match(
                    number(self.bands[m, b][k]) - number(self.bands[o, b][k]), number(row["delta_" + k])
                )
                direction = 1 if k == "r" else -1
                single = sum(
                    direction
                    * (number(self.cells[m, str(s), str(l)][k]) - number(self.cells[o, str(s), str(l)][k]))
                    > 0
                    for l, s in itertools.product(leads, SEASONS)
                )
                self.assertEqual(int(row[k + "_cell_wins"]), single)
            groups = {
                "cell": [([l], [s]) for l, s in itertools.product(leads, SEASONS)],
                "lead": [([l], SEASONS) for l in leads],
                "season": [(leads, [s]) for s in SEASONS],
            }
            for name, entries in groups.items():
                w = sum(wins(group(self.cells, m, *q), group(self.cells, o, *q)) for q in entries)
                self.assertEqual((w, len(entries)), (int(row[name + "_wins"]), int(row[name + "_total"])))

    def test_shift_cells_and_confidence(self):
        shifts = table("scores/branch_shifts.csv", "model", "path", "band", "shift")
        effects = table("scores/branch_effects.csv", "model", "path", "band")
        cells = table("scores/branch_cells.csv", "model", "path", "season", "lead")
        self.assertEqual((len(shifts), len(effects), len(cells)), (384, 96, 6336))
        for m, k, b in itertools.product("ABC", PATHS, BANDS):
            row = effects[m, k, b]
            raw = [cells[m, k, str(s), str(l)] for s, l in itertools.product(SEASONS, between(b))]
            moved = [shifts[m, k, b, str(lag)] for lag in (5, -5, 11, -11)]
            self.assertEqual(int(row["n_cells"]), len(raw))
            for field in ("normal_rmse", "normal_r", "delta_rmse", "delta_r", "change_rms"):
                for records in (raw, moved):
                    self.match(number(row[field]), fmean(number(q[field]) for q in records))
            self.match(number(row["normal_rmse"]), number(self.bands[m, b]["rmse"]))
            self.match(number(row["normal_r"]), number(self.bands[m, b]["r"]))
            self.assertEqual(int(row["n_boot"]), 10000)
            for measure in ("delta_rmse", "change_rms", "delta_r"):
                missing = int(row["n_undefined_" + measure.removeprefix("delta_") + "_draws"])
                self.assertTrue(0 <= missing <= 10000)
                if missing < 10000:
                    self.assertLessEqual(float(row[measure + "_lo"]), float(row[measure + "_hi"]))
                else:
                    self.assertEqual(row[measure + "_lo"] + row[measure + "_hi"], "")
            self.assertTrue(all(abs(float(q["delta_rmse"])) <= float(q["change_rms"]) + 1e-10 for q in raw))
            self.assertLessEqual(float(row["delta_rmse_lo"]), float(row["delta_rmse_hi"]))
            if k in PATHS[:2]:
                self.assertLessEqual(float(row["delta_rmse_bonferroni_lo"]), float(row["delta_rmse_lo"]))
                self.assertGreaterEqual(float(row["delta_rmse_bonferroni_hi"]), float(row["delta_rmse_hi"]))
            else:
                self.assertEqual(row["delta_rmse_bonferroni_lo"] + row["delta_rmse_bonferroni_hi"], "")

    def test_heat_and_extreme_scope(self):
        heat = table("scores/thermal.csv", "model", "pattern", "scope", "group")
        events = table("scores/extremes.csv", "model", "band", "state")
        self.assertEqual((len(heat), len(events)), (156, 48))
        for m, pattern, b in itertools.product("ABC", ("heat", "tilt"), BANDS):
            totals = heat[m, pattern, "band", b]
            subset = [heat[m, pattern, "lead", str(k)] for k in between(b)]
            for k in ("gain", "mean_abs_gain", "rms_gain"):
                self.match(float(totals[k]), fmean(float(q[k]) for q in subset))
            for k in ("positive_cells", "n_cells", "unanimous_cells"):
                self.assertEqual(int(totals[k]), sum(int(z[k]) for z in subset))
        for (model, b, state), r in events.items():
            self.assertEqual(int(r["n_cells"]), int(r["seasons_present"]) * len(between(b)))
            if r["observed_amplitude"]:
                self.match(
                    float(r["forecast_amplitude"]) / float(r["observed_amplitude"]),
                    float(r["amplitude_ratio"]),
                )
            self.assertEqual(r["n_target_windows"], events["A", "2-23", state]["n_target_windows"])


if __name__ == "__main__":
    unittest.main()
