"""Floating-point ties, directional conditions and the locked primary comparison."""

from collections import defaultdict
from unittest.mock import patch
import unittest

from scripts import state_decision as gate


class StateDecision(unittest.TestCase):
    def test_benefit_cannot_hide_other_failures(self):
        tables = {}
        tables["bands"] = defaultdict(lambda: dict(r=0.2, rmse=0.8, mse=0.65, bias2=0.1, amplitude=0.02))
        tables["comparisons"] = defaultdict(
            lambda: dict(n_boot=10000, cell_total=132, family_hi=-0.01, delta_rmse=-0.05)
        )
        tables["drift"] = defaultdict(lambda: dict(gap_ms=0.15))
        tables["members"] = defaultdict(lambda: dict(r=0.3, rmse=0.7, centered=0.3))
        tables["extremes"] = defaultdict(lambda: dict(observed=1.4, forecast=0.4))
        for m in "ABC":
            for b in ("7-12", "13-23"):
                for arm in ("W", "VG"):
                    tables["bands"][m + "_" + arm, b].update(
                        r=0.31, rmse=0.7, mse=0.5, bias2=0.06, amplitude=0.015
                    )
            tables["drift"][m, "W", "middle-late", "13-23"].update(gap_ms=0.09)
            for state in ("warm", "cold"):
                tables["extremes"][m, "W", "13-23", state].update(forecast=0.7)
        with patch.object(gate, "read", side_effect=lambda root, name, *keys: tables[name]):
            first = gate.evaluate(None)
            self.assertTrue(all(s["all_met"] and s["interaction_supported"] for s in first.values()))
            tables["comparisons"]["A_W", "A_R", "13-23"]["family_hi"] = 0
            tables["members"]["B", "W", "locked", "future", "0"]["rmse"] = 0.71
            tables["bands"]["C_VG", "7-12"]["r"] = 0.2
            after = gate.evaluate(None)
            self.assertFalse(after["A"]["criteria"]["paired_rmse"])
            self.assertFalse(after["B"]["all_met"])
            self.assertAlmostEqual(after["B"]["diagnostics"]["source_W_minus_VG"]["future"]["rmse"], 0.01)
            self.assertFalse(after["C"]["interaction_supported"])
            self.assertTrue(after["C"]["all_met"])
            tables["extremes"]["B", "W", "13-23", "cold"]["forecast"] = float("nan")
            with self.assertRaises(ValueError):
                gate.evaluate(None)
