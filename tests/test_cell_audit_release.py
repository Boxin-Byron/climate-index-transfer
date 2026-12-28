"""Independently reconstruct released development figures from aggregate CSV only."""

import csv
import itertools
from pathlib import Path
from statistics import fmean
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results" / "ocean_cell"


def index(path, *keys):
    with (ROOT / path).open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    table = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(table):
        raise ValueError("Duplicate aggregate key")
    return table


def mean(rows, field):
    return fmean(float(r[field]) for r in rows)


def group(rows, model, pre, ft, lo, hi):
    sub = [
        r
        for r in rows
        if r["model"] == model
        and r["pre_epoch"] == pre
        and r["ft_epoch"] == ft
        and lo <= int(r["lead"]) <= hi
    ]
    if len(sub) != 12 * (hi - lo + 1):
        raise ValueError("Missing cell")
    return sub


class DevelopmentRelease(unittest.TestCase):
    def test_development_coverage(self):
        selection = index("dev_summary.csv", "model", "pre_epoch", "ft_epoch")
        settings = index("error_audit/settings.csv", "model", "pre_epoch", "ft_epoch", "band")
        self.assertEqual(len(selection), 108)
        self.assertEqual(len(settings), 432)
        for key, row in selection.items():
            stat = settings[key + ("2-23",)]
            self.assertEqual((int(row["n_cells"]), int(row["n_seeds"])), (264, 5))
            for k, v in (
                ("rmse", "ensemble_rmse"),
                ("r", "ensemble_r"),
                ("ratio", "ensemble_sd_ratio"),
                ("bias", "ensemble_bias"),
                ("mse", "ensemble_mse"),
                ("spread_mse", "spread_mse"),
            ):
                self.assertAlmostEqual(float(stat[k]), float(row[v]), places=10)
            self.assertAlmostEqual(
                float(row["member_mse"]), float(row["ensemble_mse"]) + float(row["spread_mse"]), places=10
            )

        def ordering(r):
            return float(r["ensemble_rmse"]), int(r["pre_epoch"]), int(r["ft_epoch"]), r["model"]

        self.assertEqual(
            [r for r in selection.values() if int(r["primary"]) == 1],
            [min(selection.values(), key=ordering)],
        )

    def test_transfer_changes(self):
        cells = index("error_audit/cells.csv", "model", "pre_epoch", "ft_epoch", "lead", "season")
        self.assertEqual(len(cells), 3960)
        for key, r in cells.items():
            base = cells[key[0], "1", "0", key[3], key[4]]
            self.assertAlmostEqual(
                float(r["rmse"]) - float(base["rmse"]), float(r["delta_rmse"]), places=10
            )
            self.assertAlmostEqual(
                sum(float(r[k + "_cost"]) for k in ("bias2", "amplitude", "unexplained")),
                float(r["delta_rmse"]),
                places=10,
            )
        effects = index(
            "transfer_audit/effects.csv", "model", "pre_epoch", "ft_epoch", "ref_pre", "ref_ft", "band"
        )
        self.assertEqual(len(effects), 45)
        for key, row in effects.items():
            name, p, t, q, u, band = key
            self.assertEqual((int(row["draws"]), int(row["block_years"])), (10000, 3))
            for k in ("r", "rmse"):
                if band == "short-long":
                    difference = float(effects[key[:-1] + ("2-6",)]["delta_" + k]) - float(
                        effects[key[:-1] + ("13-23",)]["delta_" + k]
                    )
                else:
                    lo, hi = map(int, band.split("-"))
                    before = group(cells.values(), name, q, u, lo, hi)
                    after = group(cells.values(), name, p, t, lo, hi)
                    difference = mean(after, k) - mean(before, k)
                self.assertAlmostEqual(float(row["delta_" + k]), difference, places=10)
                self.assertLessEqual(float(row[k + "_lo"]), float(row[k + "_hi"]))

    def test_calendar_alignment(self):
        calendars = index("data_audit/calendar.csv", "split", "season", "lead")
        offsets = index("data_audit/alignment.csv", "split", "season", "shift_months")
        self.assertEqual(len(calendars), 792)
        self.assertEqual(len(offsets), 252)
        for (split, season, lead), row in calendars.items():
            self.assertEqual(int(row["passed"]), 1)
            self.assertEqual(int(row["end_input_to_target_center_months"]), int(lead))
        for split in ("CMIP5_train", "SODA_fit", "SODA_validation"):
            for s in range(1, 13):
                series = [offsets[split, str(s), str(i)] for i in range(-3, 4)]
                self.assertEqual(len({r["n"] for r in series}), 1)
                self.assertEqual(max(series, key=lambda r: float(r["correlation"]))["shift_months"], "0")
                self.assertEqual(min(series, key=lambda r: float(r["rmse"]))["shift_months"], "0")

    def test_four_paths(self):
        rows = index("branch_audit/cells.csv", "model", "pre_epoch", "lead", "season", "path")
        bands = index("branch_audit/bands.csv", "model", "pre_epoch", "band", "path")
        settings = index("error_audit/settings.csv", "model", "pre_epoch", "ft_epoch", "band")
        self.assertEqual(len(rows), 6336)
        self.assertEqual(len(bands), 168)
        # Check the observed ranking in this release. It is not a requirement
        # that any future architecture exhibit the same ordering.
        paths = ("patch_raw", "fusion_raw", "fusion_local", "fusion_special")
        for m, p, l, s in itertools.product("ABC", ("1", "4"), range(2, 24), range(1, 13)):
            all_paths = [rows[m, p, str(l), str(s), path] for path in paths]
            displacement = [float(v["forecast_change_rms"]) for v in all_paths]
            self.assertGreater(displacement[0], max(displacement[1:]))
            for row, change in zip(all_paths, displacement):
                self.assertLessEqual(abs(float(row["delta_rmse"])), change + 1e-9)
        for (m, p, band, path), r in bands.items():
            lo, hi = map(int, band.split("-"))
            sub = [
                a
                for (name, period, l, _, channel), a in rows.items()
                if m == name and p == period and channel == path and lo <= int(l) <= hi
            ]
            self.assertEqual(len(sub), 12 * (hi - lo + 1))
            for k in (
                "baseline_rmse",
                "baseline_r",
                "forecast_change_rms",
                "delta_r",
                "delta_rmse",
                "delta_sd_ratio",
            ):
                self.assertAlmostEqual(mean(sub, k), float(r[k]), places=10)
            key = m, p, "0", band
            if key in settings:
                for k in ("rmse", "r"):
                    self.assertAlmostEqual(float(r["baseline_" + k]), float(settings[key][k]), places=5)
            self.assertTrue(all(float(a["forecast_change_rms"]) >= 0 for a in sub))
            self.assertLessEqual(abs(float(r["delta_rmse"])), float(r["forecast_change_rms"]) + 1e-9)


if __name__ == "__main__":
    unittest.main()
