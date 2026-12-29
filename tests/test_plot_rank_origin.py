"""Check exploratory month summaries against the independent calendar and public forecast grid."""

import csv
import importlib.util
from pathlib import Path
from statistics import fmean, median
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results" / "ocean_rank"


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class CalendarRelease(unittest.TestCase):
    def test_all_periods_and_outer_cells(self):
        ends = {
            (r["season"], r["lead"]): int(r["first_input_end"][-2:])
            for r in read(ROOT.parent / "ocean_cell" / "data_audit" / "calendar.csv")
            if r["split"] == "SODA_validation"
        }
        self.assertEqual(len(ends), 264)
        cells = {(r["model"], r["season"], r["lead"]): r for r in read(ROOT / "scores" / "cells.csv")}
        rows = read(ROOT / "origin.csv")
        by = {(r["period"], r["model"], r["width"], r["band"], int(r["month"])): r for r in rows}
        self.assertEqual((len(rows), len(by)), (864, 864))
        for (period, m, w, b, month), row in by.items():
            begin, end = map(int, b.split("-"))
            n = end - begin + 1
            self.assertEqual(int(row["years"]), {"1875-1924": 50, "1930-1944": 15, "1950-1972": 23}[period])
            self.assertTrue(float(row["lo"]) <= float(row["hi"]))
            self.assertAlmostEqual(
                float(row["delta_mse"]), float(row["delta_bias2"]) + float(row["delta_centered"])
            )
            if period != "1950-1972":
                continue
            use = [(s, l) for (s, l), t in ends.items() if t == month and begin <= int(l) <= end]
            self.assertEqual(len(use), n)
            if n == 12:
                self.assertEqual(len({s for s, _ in use}), 12)

            def differences(field):
                return [
                    float(cells[m + w, s, l][field]) - float(cells[m + "2", s, l][field]) for s, l in use
                ]

            delta = differences("rmse")
            self.assertAlmostEqual(median(delta), float(row["median_delta"]))
            self.assertAlmostEqual((sum(delta) - max(delta)) / (n - 1), float(row["leave_lead_min"]))
            self.assertAlmostEqual((sum(delta) - min(delta)) / (n - 1), float(row["leave_lead_max"]))
            self.assertEqual(sum(v < 0 for v in delta), int(row["rmse_wins"]))
            for field in ("rmse", "r", "mse", "bias2"):
                self.assertAlmostEqual(fmean(differences(field)), float(row["delta_" + field]))

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") and importlib.util.find_spec("numpy"), "Matplotlib required"
    )
    def test_plot_calendar(self):
        from scripts import plot_rank_origin as chart

        rows = chart.read_table(ROOT / "origin.csv", ("period", "model", "width", "band", "month"))
        grid = chart.read_table(ROOT / "scores" / "cells.csv", ("model", "season", "lead"))
        fig = chart.figure(rows, grid)
        try:
            self.assertEqual(chart.cube(rows).shape, (3, 6, 12))
            self.assertAlmostEqual(
                fig.axes[-1].lines[1].get_ydata()[5], float(grid["A4", "10", "7"]["bias"])
            )
            self.assertAlmostEqual(
                fig.axes[-1].lines[3].get_ydata()[7], float(grid["C4", "12", "9"]["bias"])
            )
        finally:
            chart.plt.close(fig)
