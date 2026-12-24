"""Offline regression checks for the published 7-month Niño3.4 hindcasts.

Use only the Python standard library and the small JSON/CSV archive. No model
weights, raw fields, network access or imports from the training code are needed.
"""
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean
import struct
import unittest


ROOT = Path(__file__).resolve().parents[1] / "results" / "lead07_ensemble"
SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()
YEARS = list(range(1984, 2018))
CONFIGS = list(product((30, 50), (30, 50), (42, 43, 44)))
FIELDS = ("pre_r", "pre_rmse", "post_r", "post_rmse")
AUTHOR = ("author_r", "author_rmse")


def scores(truth, pred):
    """Pearson correlation and RMSE, independently evaluated on paired years."""
    if len(pred) != len(truth) or not truth:
        raise ValueError("Expected nonempty paired annual series")
    mx, my = fmean(truth), fmean(pred)
    x, y = [v - mx for v in truth], [v - my for v in pred]
    norm = math.sqrt(math.fsum(t*t for t in x) * math.fsum(t*t for t in y))
    r = math.fsum(a*b for a, b in zip(x, y)) / norm if norm else None
    return r, math.sqrt(fmean((a-b)**2 for a, b in zip(truth, pred)))


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Lead07Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {}
        for season in SEASONS:
            cls.runs[season] = {}
            for c, h, seed in CONFIGS:
                path = ROOT / season / f"C{c}H{h}_seed{seed}.json"
                cls.runs[season][c, h, seed] = json.loads(path.read_text(encoding="utf-8"))

    def check_metrics(self, row, expected):
        for column, value in expected.items():
            self.assertIsNotNone(value, f"Undefined {column} for {row['season']}")
            self.assertAlmostEqual(float(row[column]), value, delta=1e-10,
                                   msg=f"{row['season']} {column}")

    def test_membership_and_annual_pairing(self):
        self.assertEqual(len(list(ROOT.glob("*/*.json"))), 144)
        digest = sha256()
        for season, runs in self.runs.items():
            truth = runs[CONFIGS[0]]["truth"]
            for (c, h, seed), record in runs.items():
                with self.subTest(season=season, c=c, h=h, seed=seed):
                    self.assertEqual(tuple(record[k] for k in ("season", "lead", "c", "h", "seed")),
                                     (season, 7, c, h, seed))
                    self.assertEqual(record["years"], YEARS)
                    self.assertEqual(record["truth"], truth)
                    for field in ("truth", "CMIP5", "SODA"):
                        values = record[field]
                        self.assertEqual(len(values), len(YEARS), field)
                        self.assertTrue(all(type(v) in (float, int) and math.isfinite(v)
                                            for v in values), field)
            self.assertEqual(len({(tuple(r["CMIP5"]), tuple(r["SODA"]))
                                  for r in runs.values()}), 12, season)
            # Pin the 408 ordered observations, even if all members and CSVs drift together.
            for year, value in zip(YEARS, truth):
                digest.update(struct.pack(">3sHd", season.encode("ascii"), year, value))
        self.assertEqual(digest.hexdigest(),
                         "93f995f411d07da3f29593c33b2e0188a92d9f168d6ee79646050fe85aaccdb4")

    def test_per_member_metrics_and_signed_deltas(self):
        rows = read_csv("members.csv")
        self.assertEqual(len(rows), 144)
        for row, (season, cfg) in zip(rows, product(SEASONS, CONFIGS)):
            c, h, seed = cfg
            with self.subTest(season=season, cfg=cfg):
                self.assertEqual((row["season"], row["width"], int(row["seed"])),
                                 (season, f"C{c}H{h}", seed))
                member = self.runs[season][cfg]
                r0, e0 = scores(member["truth"], member["CMIP5"])
                r1, e1 = scores(member["truth"], member["SODA"])
                self.check_metrics(row, dict(pre_r=r0, post_r=r1, delta_r=r1-r0,
                                             pre_rmse_C=e0, post_rmse_C=e1, delta_rmse_C=e1-e0))

    def test_average_predictions_before_scoring(self):
        rows = read_csv("summary.csv")
        self.assertEqual([r["season"] for r in rows], SEASONS + ["season_mean"])
        self.assertTrue(all(int(r["members"]) == 12 for r in rows))
        seasonal = []
        for row in rows[:-1]:
            members = list(self.runs[row["season"]].values())
            truth = members[0]["truth"]
            values = []
            for stage in ("CMIP5", "SODA"):
                yearly = [fmean(year) for year in zip(*(r[stage] for r in members))]
                values.extend(scores(truth, yearly))
            self.check_metrics(row, dict(zip(FIELDS, values)))
            seasonal.append(values)
        means = [fmean(v) for v in zip(*seasonal)]
        self.check_metrics(rows[-1], dict(zip(FIELDS, means)))
        # Published checkpoints guard against a simultaneous rewrite of inputs and summaries.
        self.check_metrics(rows[-1], dict(pre_r=0.7271626424035461, pre_rmse=0.6055783019598261,
                                          post_r=0.730909266386003, post_rmse=0.624129052198195))

    def test_author_columns_are_internally_consistent(self):
        # The author's annual predictions are not in these 144 JSON documents.
        rows = read_csv("summary.csv")
        for row in rows:
            self.assertTrue(-1 <= float(row["author_r"]) <= 1)
            self.assertTrue(0 <= float(row["author_rmse"]) < math.inf)
        self.check_metrics(rows[-1], {col: fmean(float(r[col]) for r in rows[:-1])
                                      for col in AUTHOR})
        self.check_metrics(rows[-1], dict(author_r=0.7380513661767187,
                                          author_rmse=0.6177124344325376))

    def test_zero_anomaly_reference(self):
        errors = []
        for runs in self.runs.values():
            r, rmse = scores(runs[CONFIGS[0]]["truth"], [0.0] * len(YEARS))
            self.assertIsNone(r)
            errors.append(rmse)
        self.assertAlmostEqual(fmean(errors), 0.8861150074616962, delta=1e-10)


if __name__ == "__main__":
    unittest.main()
