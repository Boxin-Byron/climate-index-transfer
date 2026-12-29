"""Check the public transfer estimates against each other and the original R4."""

import itertools
import unittest
from statistics import fmean

if __package__:
    from . import test_rank_release as previous
else:
    import test_rank_release as previous

geo = previous.geo


def table(name, *keys):
    return geo.table("../ocean_shift/" + name + ".csv", *keys)


class ShiftRelease(unittest.TestCase):
    match = previous.RankRelease.match

    def test_paired_inputs(self):
        rows = table("exposure", "group", "band", "epoch")
        self.assertEqual(len(rows), 32)
        for (group, b, _), r in rows.items():
            leads = geo.LEADS if group == "main" else (2, 7, 10, 13, 18, 23)
            n = sum(l in geo.between(b) for l in leads) * 12 * 5
            self.assertEqual(int(r["tasks"]), n)
            self.assertEqual(int(r["samples"]), n * 139 * (21 if group == "main" else 18))
            self.match(r["fraction"], int(r["active"]) / int(r["samples"]))
            for v in ("sst", "t300"):
                self.assertEqual(float(r[v + "_equator"]), 0)
                self.assertGreater(float(r[v + "_flanks"]), 0)

    def test_locked_baseline_and_paired_comparisons(self):
        cells = table("scores/cells", "model", "season", "lead")
        old = previous.table("scores/cells", "model", "season", "lead")
        bands = table("scores/bands", "model", "band")
        pairs = table("scores/comparisons", "model", "reference", "band")
        self.assertEqual((len(cells), len(bands), len(pairs)), (3696, 98, 189))
        for (m, s, l), v in cells.items():
            if m.endswith("_R") or m in ("zero", "persistence"):
                base = old[m.replace("_R", "4"), s, l]
                for k in ("rmse", "r", "bias", "sd_ratio"):
                    self.match(v[k], base[k])
            self.match(float(v["rmse"]) ** 2, float(v["mse"]))
        for (m, b), r in bands.items():
            for x, k in zip(geo.group(cells, m, geo.between(b), geo.SEASONS), ("r", "rmse")):
                self.match(x, r[k])
        family = set()
        for (m, ref, b), r in pairs.items():
            self.assertEqual(r["n_boot"], "10000")
            for k in ("r", "rmse"):
                self.match(geo.number(bands[m, b][k]) - geo.number(bands[ref, b][k]), r["delta_" + k])
            if r["family_lo"] or r["family_hi"]:
                family.add((m, ref, b))
                self.assertLessEqual(float(r["family_lo"]), float(r["delta_rmse_lo"]))
                self.assertGreaterEqual(float(r["family_hi"]), float(r["delta_rmse_hi"]))
                count = sum(
                    geo.wins(geo.group(cells, m, [l], [s]), geo.group(cells, ref, [l], [s]))
                    for l, s in itertools.product(geo.between(b), geo.SEASONS)
                )
                self.assertEqual(count, int(r["cell_wins"]))
        self.assertEqual(family, {(m + "_SP", m + "_R", "13-23") for m in "ABC"})

    def test_period_decomposition(self):
        fields = "forecast_change target_change bias_change".split()
        drift = table("drift", "transition", "model", "band", "month")
        tr = table("scores/transition", "model", "arm", "transition", "band", "month")
        periods = table("scores/transfer", "model", "arm", "period", "band")
        self.assertEqual((len(drift), len(tr), len(periods)), (546, 2808, 324))
        for (t, m, b, month), row in drift.items():
            self.match(
                row["forecast_change"],
                sum(float(row[k]) for k in ("mean", "pattern", "flanks", "outside", "variability")),
            )
            for k in fields:
                self.assertAlmostEqual(float(row[k]), float(tr[m, "R", t, b, month][k]), delta=1e-5)
        for (m, a, t, b, month), r in tr.items():
            self.match(r["forecast_change"], float(r["level"]) + float(r["rest"]))
            if "S" in a:
                self.assertLessEqual(abs(float(r["interaction_change"])), 2e-5)
            if month == "0":
                t0, t1 = ("1875-1924", "1930-1944") if t == "early-middle" else ("1930-1944", "1950-1972")
                for k, v in zip(fields, ("forecast_mean", "target_mean", "bias")):
                    self.match(r[k], float(periods[m, a, t1, b][v]) - float(periods[m, a, t0, b][v]))
                for k in (*fields, "bias_change_ms"):
                    self.match(r[k], fmean(float(tr[m, a, t, b, str(i)][k]) for i in range(1, 13)))

    def test_gates_and_held_members(self):
        periods = table("scores/transfer", "model", "arm", "period", "band")
        tr = table("scores/transition", "model", "arm", "transition", "band", "month")
        checks = table("scores/robustness", "model", "block")
        for (m, _), r in checks.items():
            for k in ("rmse", "centered", "bias2"):
                self.match(
                    r["delta_" + k],
                    float(periods[m, "SP", "1950-1972", "13-23"][k])
                    - float(periods[m, "R", "1950-1972", "13-23"][k]),
                )
            self.match(
                r["delta_gap_ms"],
                float(tr[m, "SP", "middle-late", "13-23", "0"]["bias_change_ms"])
                - float(tr[m, "R", "middle-late", "13-23", "0"]["bias_change_ms"]),
            )
        members = table("scores/members", "model", "arm", "epoch", "lead", "subset")
        self.assertEqual((len(checks), len(members)), (9, 336))
        for (m, a, e, l, subset), v in members.items():
            self.assertEqual(int(v["n_members"]), {"train": 18, "held": 3}[subset])
            if l == "0":
                for k in ("rmse", "r", "bias2", "centered"):
                    self.match(
                        v[k],
                        fmean(
                            float(members[m, a, e, i, subset][k])
                            for i in ("2", "7", "10", "13", "18", "23")
                        ),
                    )
