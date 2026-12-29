"""Recompute the public comparisons directly from the released aggregate tables."""

import itertools
import importlib.util
import math
from statistics import fmean
import unittest

if __package__:
    from . import test_geo_release as geo
else:
    import test_geo_release as geo


def table(name, *keys):
    return geo.table("../ocean_rank/" + name + ".csv", *keys)


class RankRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = table("scores/cells", "model", "season", "lead")
        cls.bands = table("scores/bands", "model", "band")
        cls.pairs = table("scores/comparisons", "model", "reference", "band")

    def match(self, a, b):
        a, b = geo.number(a), geo.number(b)
        if math.isnan(a):
            self.assertTrue(math.isnan(b))
        else:
            self.assertAlmostEqual(a, b, places=9)

    def test_reference_and_schedule(self):
        rows = table("learning", "model", "width", "band", "epoch")
        inner = geo.table("inner.csv", "model", "band", "pre_epoch", "mode")
        self.assertEqual(len(rows), 54)
        for (m, w, b, e), row in rows.items():
            old = inner[m, b, e, "source"]
            self.assertEqual(row["locked"], old["selected"])
            if w == "2":
                self.match(row["late_rmse"], old["rmse"])
                self.match(row["early_rmse"], old["mean_fit_rmse"])
                self.match(row["late_r"], old["r"])
        before = geo.table("scores/cells.csv", "model", "season", "lead")
        self.assertEqual(len(self.cells), 4488)
        for m in ("A", "B", "C", "persistence", "zero"):
            for l, s in itertools.product(geo.LEADS, geo.SEASONS):
                prior = before[m, str(s), str(l)]
                cell = self.cells[m + "2" if m in "ABC" else m, str(s), str(l)]
                for field in ("rmse", "r", "bias", "sd_ratio"):
                    self.match(cell[field], prior[field])

    def test_skill_and_coverage(self):
        self.assertEqual((len(self.bands), len(self.pairs)), (119, 231))
        family = set()
        for (m, b), v in self.bands.items():
            x = geo.group(self.cells, m, geo.between(b), geo.SEASONS)
            for field, value in zip(("r", "rmse"), x):
                self.match(v[field], value)
            self.match(v["mse"], sum(float(v[k]) for k in ("bias2", "amplitude", "unexplained")))
        for (m, ref, b), p in self.pairs.items():
            self.assertEqual(p["n_boot"], "10000")
            for k in ("r", "rmse"):
                self.match(
                    geo.number(self.bands[m, b][k]) - geo.number(self.bands[ref, b][k]), p["delta_" + k]
                )
            leads = geo.between(b)
            groups = dict(
                cell=[([l], [s]) for l, s in itertools.product(leads, geo.SEASONS)],
                lead=[([l], geo.SEASONS) for l in leads],
                season=[(leads, [s]) for s in geo.SEASONS],
            )
            for key, entries in groups.items():
                wins = sum(
                    geo.wins(geo.group(self.cells, m, *args), geo.group(self.cells, ref, *args))
                    for args in entries
                )
                self.assertEqual((wins, len(entries)), (int(p[key + "_wins"]), int(p[key + "_total"])))
            if p["family_lo"] or p["family_hi"]:
                family.add((m, ref, b))
                self.assertLessEqual(float(p["family_lo"]), float(p["delta_rmse_lo"]))
                self.assertGreaterEqual(float(p["family_hi"]), float(p["delta_rmse_hi"]))
        self.assertEqual(family, {(m + w, m + "2", "13-23") for m, w in itertools.product("ABC", "48")})

    def test_offset_means_and_per_cell_costs(self):
        rows = table("offsets", "period", "model", "width", "band", "month")
        origin = table("origin", "period", "model", "width", "band", "month")
        self.assertEqual(len(rows), 1404)
        for (p, m, w, b, month), row in rows.items():
            self.match(row["full"], sum(float(row[k]) for k in ("null", "sst", "t300")))
            self.match(row["bias"], float(row["full"]) - float(row["truth"]))
            self.match(
                row["delta_bias2"], sum(float(row[k]) for k in ("null_cost", "sst_cost", "t300_cost"))
            )
            self.match(row["delta_bias2"], float(row["bias2"]) - float(rows[p, m, "2", b, month]["bias2"]))
            self.assertGreaterEqual(
                float(row["mean_abs_interaction"]) + 1e-12, abs(float(row["interaction"]))
            )
            if month != "0" and w != "2":
                self.match(row["delta_bias2"], origin[p, m, w, b, month]["delta_bias2"])
            if month == "0":
                for k in ("bias", "bias2", "sst", "t300", "delta_bias2"):
                    self.match(row[k], fmean(float(rows[p, m, w, b, str(q)][k]) for q in range(1, 13)))
                if p == "1950-1972" and b in ("2-23", "13-23"):
                    for k in ("bias", "bias2"):
                        self.match(row[k], self.bands[m + w, b][k])

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") and importlib.util.find_spec("numpy"),
        "Matplotlib and NumPy required",
    )
    def test_mean_change_figure(self):
        from scripts import plot_rank_offsets as plot

        rows = table("offsets", "period", "model", "width", "band", "month")
        fig = plot.figure(rows)
        try:
            left, right = fig.axes
            for i, m in enumerate("ABC"):
                for p, period in enumerate(plot.PERIODS):
                    self.match(
                        left.containers[i + 1][p].get_height(), rows[period, m, "4", "13-23", "0"]["full"]
                    )
                for j, w in enumerate("248"):
                    values = [rows[period, m, w, "13-23", "0"] for period in plot.PERIODS[1:]]
                    self.match(
                        sum(x[3 * i + j].get_width() for x in right.containers),
                        float(values[1]["full"]) - float(values[0]["full"]),
                    )
        finally:
            plot.plt.close(fig)
        rows["1950-1972", "B", "4", "13-23", "0"]["t300"] = "2"
        with self.assertRaises(ValueError):
            plot.figure(rows)

    def test_extra_directions(self):
        rows = table("scores/directions", "width", "model", "band")
        self.assertEqual(len(rows), 63)
        for (w, m, b), v in rows.items():
            self.match(v["delta_mse"], float(v["increment_ms"]) - float(v["alignment"]))
            self.match(v["delta_mse"], float(v["delta_bias2"]) + float(v["delta_centered_mse"]))
            self.assertTrue(0 <= float(v["tail_fraction"]) <= 1)
            if w == "2":
                self.assertLess(float(v["change_rms"]), 1e-5)
                self.assertLess(float(v["tail_fraction"]), 1e-12)
            else:
                self.match(v["change_rms"], self.pairs[m + w + "cut", m + w, b]["change_rms"])
                self.match(
                    v["delta_mse"],
                    float(self.bands[m + w, b]["mse"]) - float(self.bands[m + w + "cut", b]["mse"]),
                )

    def test_branches_and_within_region_probe(self):
        shifts = table("scores/branch_shifts", "width", "model", "path", "band", "shift")
        effects = table("scores/branch_effects", "width", "model", "path", "band")
        self.assertEqual((len(shifts), len(effects)), (1152, 288))
        for key, v in effects.items():
            w, m, path, b = key
            self.match(v["normal_rmse"], self.bands[m + w, b]["rmse"])
            for field in ("delta_rmse", "delta_r", "change_rms"):
                self.match(
                    v[field], fmean(geo.number(shifts[(*key, t)][field]) for t in ("5", "-5", "11", "-11"))
                )
        west = table("west", "width", "model", "variant", "reference", "band")
        design = table("west_design", "width", "model", "band")
        self.assertEqual((len(west), len(design)), (180, 36))
        family = set()
        for (w, m, a, ref, b), v in west.items():
            self.match(v["delta_rmse"], float(v["rmse"]) - float(v["ref_rmse"]))
            self.match(v["delta_r"], geo.number(v["r"]) - geo.number(v["ref_r"]))
            if ref == "raw":
                self.match(v["ref_rmse"], self.bands[m + w, b]["rmse"])
            if ref in ("basic", "bias"):
                self.assertLessEqual(float(v["fit_rmse"]), float(v["fit_ref_rmse"]) + 1e-9)
            if v["family_lo"] or v["family_hi"]:
                family.add((w, m, a, ref, b))
                self.assertLessEqual(float(v["family_lo"]), float(v["delta_rmse_lo"]))
                self.assertGreaterEqual(float(v["family_hi"]), float(v["delta_rmse_hi"]))
        self.assertEqual(
            family, {(w, m, "plus", "basic", "13-23") for m, w in itertools.product("ABC", "248")}
        )
        for v in design.values():
            self.assertLessEqual(float(v["z_residual_sd"]), float(v["z_sd"]) + 1e-12)
            self.assertLessEqual(int(v["rank_gain_cells"]), int(v["n_cells"]))
