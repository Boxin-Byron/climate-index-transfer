"""Cross-check released pilot tables independently of the training and evaluation code."""
import csv
import math
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


def table(name, folder="pilot"):
    with (ROOT / folder / (name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Pilot(unittest.TestCase):
    def setUp(self):
        rows = table("metrics")
        self.stats = {(v["target"], v["method"]):v for v in rows}
        self.assertEqual(len(self.stats), 35)
        self.assertEqual(len(rows), len(self.stats))

    def test_seasons(self):
        rows = table("by_season")
        self.assertEqual(len(rows), 420)
        for (target,method), r in self.stats.items():
            arr = [q for q in rows if (q["target"],q["method"])==(target,method)]
            self.assertEqual([x["season"] for x in arr],"JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split())
            n = 34 if target=="archive" else 33
            self.assertEqual((int(r["first_year"]),int(r["last_year"])), (1984,1983+n))
            self.assertTrue(all(int(x["years"])==n for x in arr))
            for k in ["r","rmse_C","bias_C","sd_ratio","mae_C"]:
                if k=="r" and method=="zero":
                    self.assertTrue(all(x[k]=="" for x in [r,*arr]))
                    continue
                self.assertAlmostEqual(float(r[k]),statistics.fmean(float(x[k]) for x in arr),places=7)
            self.assertGreaterEqual(float(r["rmse_C"]),float(r["mae_C"]))

    def test_confidence_and_pairing(self):
        rows = table("paired")
        self.assertEqual(len(rows),54)
        self.assertEqual(len({(x["target"],x["a"],x["b"],x["block_years"]) for x in rows}),54)
        for r in rows:
            self.assertIn(int(r["block_years"]),[2,3,5])
            for key,prefix in [("r","r"),("rmse_C","rmse")]:
                diff = float(self.stats[r["target"],r["a"]][key])-float(self.stats[r["target"],r["b"]][key])
                self.assertAlmostEqual(diff,float(r["delta_"+key]),places=7)
                self.assertLess(float(r[prefix+"_low"]),float(r[prefix+"_high"]))

    def test_seeds_and_events(self):
        rows = table("by_seed")
        keys = {(v["target"],v["temporal"],v["stage"],int(v["seed"])) for v in rows}
        expected = {(t,m,s,k) for t in ["archive","NINO34","TNA","ATL3","DMI"]
                    for m in (["lstm","mlp"] if t=="archive" else ["lstm"])
                    for s in ["CMIP5","SODA","SODA_only"] for k in [42,43,44]}
        self.assertEqual(keys,expected)
        self.assertEqual(len(rows),len(keys))
        for row in table("winter"):
            self.assertAlmostEqual(float(row["predicted_C"])-float(row["observed_C"]),float(row["error_C"]),places=7)
        self.assertEqual(len(table("label_check")),5)

    def test_validation_picks(self):
        grid = table("development","control")
        self.assertEqual(len(grid),28)
        for selected in table("selected","control"):
            candidates = [r for r in grid if r["initialization"]==selected["initialization"]]
            best = min(candidates, key=lambda row:(float(row["rmse_C"]),int(row["epochs"]),float(row["lr"])))
            self.assertEqual(selected,best)
        test = {r["initialization"]:r for r in table("test","control")}
        for row in table("control_ci","control"):
            self.assertAlmostEqual(float(row["drmse"]),float(test["pretrained"]["rmse_C"])-float(test["random"]["rmse_C"]),places=7)
            self.assertTrue(math.isfinite(float(row["dr"])))


if __name__=="__main__":
    unittest.main()
