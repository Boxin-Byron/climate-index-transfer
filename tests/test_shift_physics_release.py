"""Reconstruct the period diagnostics and verify plotted quantities from public CSVs."""

import importlib.util
import itertools
from statistics import fmean
import unittest

if __package__:
    from .test_shift_release import table
else:
    from test_shift_release import table


class PhysicsRelease(unittest.TestCase):
    def test_deletion_controls(self):
        rows = table("omissions", "case", "model")
        pilot = table("drift", "transition", "model", "band", "month")
        self.assertEqual(len(rows), 108)
        for case, m in itertools.product(range(36), "ABC"):
            r = rows[str(case), m]
            self.assertEqual(int(r["n_middle"]), 12 if 1 <= case <= 13 or case == 35 else 15)
            self.assertEqual(int(r["n_late"]), 20 if case >= 14 else 23)
            fields = ("mean", "pattern", "flanks", "outside", "variability")
            self.assertAlmostEqual(sum(float(r[k]) for k in fields), float(r["forecast_change"]), places=9)
            self.assertAlmostEqual(
                float(r["bias_change"]), float(r["forecast_change"]) - float(r["target_change"]), places=9
            )
            if case == 0:
                for k in (*fields, "bias_change"):
                    self.assertAlmostEqual(
                        float(r[k]), float(pilot["middle-late", m, "13-23", "0"][k]), delta=1e-5
                    )
            else:
                self.assertLess(float(r["mean"]), 0)
                for k in ("forecast_change", "bias_change", "pattern", "flanks", "outside"):
                    self.assertGreater(float(r[k]), 0)
            if case == 35:
                # Endpoints combine across periods. The recalculated maps do not.
                for k in ("forecast_change", "target_change", "bias_change"):
                    self.assertAlmostEqual(
                        float(r[k]),
                        float(rows["11", m][k]) + float(rows["34", m][k]) - float(rows["0", m][k]),
                        places=9,
                    )

    def test_paired_sampling_and_domains(self):
        u = table("uncertainty", "model", "arm", "block", "metric")
        w = table("analogs", "model", "arm", "member", "metric")
        tr = table("scores/transition", "model", "arm", "transition", "band", "month")
        self.assertEqual((len(u), len(w)), (225, 144))
        pilot = table("drift", "transition", "model", "band", "month")
        for m, b in itertools.product("ABC", ("2", "3", "5")):
            total = 0.0
            for k in ("mean", "pattern", "flanks", "outside", "variability"):
                value = float(u[m, "R", b, k]["value"])
                self.assertAlmostEqual(value, float(pilot["middle-late", m, "13-23", "0"][k]), places=9)
                total += value
            self.assertAlmostEqual(total, float(u[m, "R", b, "forecast"]["value"]), delta=1e-5)
        for (m, a, b, k), r in u.items():
            v = tr[m, a, "middle-late", "13-23", "0"]
            self.assertAlmostEqual(float(r["value"]), float(u[m, a, "3", k]["value"]), places=9)
            self.assertLessEqual(float(r["lo"]), float(r["hi"]))
            if k in ("forecast", "target", "bias"):
                self.assertAlmostEqual(float(r["value"]), float(v[k + "_change"]), places=9)
            elif k == "rms_bias":
                self.assertAlmostEqual(float(r["value"]) ** 2, float(v["bias_change_ms"]), places=9)
            elif k == "vs_R":
                ref = tr[m, "R", "middle-late", "13-23", "0"]
                self.assertAlmostEqual(
                    float(r["value"]), float(v["bias_change"]) - float(ref["bias_change"]), places=9
                )
        for (m, a, member, k), r in w.items():
            self.assertEqual(r["n_windows"], "97")
            q = [float(r[key]) for key in ("minimum", "q05", "median", "q95", "maximum")]
            self.assertEqual(q, sorted(q))
            self.assertEqual(w[m, a, "7", k]["soda"], r["soda"])
            if k == "bias":
                self.assertAlmostEqual(
                    float(r["soda"]),
                    float(w[m, a, member, "forecast"]["soda"]) - float(w[m, a, member, "target"]["soda"]),
                    places=9,
                )

    def test_frozen_interactions(self):
        identity = ("model", "arm", "band")
        comparisons = table("coupling_skill", "model", "arm", "period", "band")
        held = table("coupling_members", "model", "arm", "lead")
        drift = table("coupling_drift", *identity)
        mixed = table("coupling_physics", *identity)
        observed = table("scores/transition", "model", "arm", "transition", "band", "month")
        events = table("scores/extremes", *identity, "state")
        members = table("scores/members", "model", "arm", "epoch", "lead", "subset")
        self.assertEqual(tuple(map(len, (comparisons, held, drift, mixed))), (144, 84, 48, 48))
        for row in comparisons.values():
            self.assertAlmostEqual(
                float(row["delta_centered"]),
                float(row["adjustment_var"]) - float(row["twice_cov"]),
                places=9,
            )
        for (m, a, l), r in held.items():
            e = "4" if m in "BC" and l == "2" else "1"
            if l != "0":
                self.assertAlmostEqual(
                    float(r["old_rmse"]), float(members[m, a, e, l, "held"]["rmse"]), places=9
                )
            else:
                for k in ("old_rmse", "k_rmse", "delta_r", "delta_centered"):
                    self.assertAlmostEqual(
                        float(r[k]),
                        fmean(float(held[m, a, v][k]) for v in ("2", "7", "10", "13", "18", "23")),
                        places=9,
                    )
        for key, v in drift.items():
            m, a, b = key

            def x(name):
                return float(v[name])

            self.assertAlmostEqual(x("joint_change"), x("k_change") + x("outer_change"), places=9)
            self.assertAlmostEqual(x("k_change"), x("add_change") + x("inner_change"), places=9)
            archived = observed[m, a, "middle-late", b, "0"]
            self.assertAlmostEqual(
                x("add_change" if "S" in a else "joint_change"),
                float(archived["forecast_change"]),
                delta=1e-5,
            )
            self.assertAlmostEqual(x("old_gap_ms"), float(archived["bias_change_ms"]), places=9)
            self.assertAlmostEqual(x("old_response_abs"), float(archived["exterior_abs"]), places=9)
            if "S" in a:
                self.assertAlmostEqual(x("old_response_abs"), x("k_response_abs"), delta=1e-5)
            c = comparisons[m, a, "1950-1972", b]
            self.assertAlmostEqual(x("delta_rmse"), float(c["k_rmse"]) - float(c["old_rmse"]), places=9)
            if a in ("R", "P") and b == "13-23":
                self.assertGreater(x("k_response_abs"), x("old_response_abs"))
                self.assertGreater(float(c["delta_centered"]), 0)
            if a in ("S", "SP") and b == "7-12":
                self.assertGreater(float(c["delta_r"]), 0)
                self.assertGreater(float(c["delta_centered"]), 0)
            for state in ("warm", "cold"):
                self.assertAlmostEqual(
                    float(mixed[key][state + "_old"]),
                    float(events[(*key, state)]["forecast_amplitude"]),
                    places=9,
                )

    @unittest.skipUnless(
        importlib.util.find_spec("numpy") and importlib.util.find_spec("matplotlib"), "Matplotlib required"
    )
    def test_figures(self):
        from scripts import plot_shift_physics as charts

        thermal = table("scores/thermal", "model", "arm", "pattern", "scope", "group")
        rows = table("omissions", "case", "model")
        t = charts.thermal(thermal)
        o = charts.omissions(rows)
        try:
            for j, m in enumerate("ABC"):
                for i, arm in enumerate(("R", "S", "P", "SP")):
                    for level, k in enumerate(("heat", "tilt")):
                        actual = t.axes[j + 3 * level].lines[1 + i].get_ydata()
                        self.assertEqual(
                            list(actual),
                            [float(thermal[m, arm, k, "lead", str(l)]["gain"]) for l in range(2, 24)],
                        )
                segments = o.axes[j].collections[0].get_segments()
                self.assertEqual(len(segments), len(charts.METRICS))
                for k, line in zip(charts.METRICS, segments):
                    points = [float(rows[str(n), m][k]) for n in range(1, 35)]
                    self.assertEqual(list(line[:, 0]), [min(points), max(points)])
                for col, case in zip(o.axes[j].collections[-2:], ("0", "35")):
                    self.assertEqual(
                        list(col.get_offsets()[:, 0]), [float(rows[case, m][k]) for k in charts.METRICS]
                    )
        finally:
            charts.plt.close(t)
            charts.plt.close(o)
