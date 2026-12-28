import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import matplotlib
except ImportError:
    np = matplotlib = None


@unittest.skipIf(np is None or matplotlib is None, "NumPy or Matplotlib is unavailable")
class MemberContextPlotTests(unittest.TestCase):
    def setUp(self):
        from scripts import plot_member_context as plot

        self.plot = plot
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "run"
        self.root.mkdir()
        for name in ("member_context", "scores", "member_scores"):
            (self.root / name).mkdir()
        self._write(
            "member_context/cells.csv",
            ("model", "lead", "season", "r", "rmse"),
            (
                {
                    "model": model,
                    "lead": lead,
                    "season": season,
                    "r": 0.1 * (model == "B40") + 0.001 * lead + 0.0001 * season,
                    "rmse": 1.0 + 0.01 * lead + 0.001 * season - 0.02 * (model == "B40"),
                }
                for model in ("B40", "C40")
                for lead in range(2, 24)
                for season in range(1, 13)
            ),
        )
        self._write(
            "scores/cells.csv",
            ("model", "lead", "season", "r", "rmse"),
            (
                {
                    "model": "Ham",
                    "lead": lead,
                    "season": season,
                    "r": 0.002 * lead + 0.0002 * season,
                    "rmse": 0.9 + 0.005 * lead + 0.0005 * season,
                }
                for lead in range(2, 24)
                for season in range(1, 13)
            ),
        )
        self._write(
            "member_scores/leads.csv",
            ("model", "lead", "r", "rmse"),
            (
                {
                    "model": model,
                    "lead": lead,
                    "r": ((0.1 if model == "B40" else 0.0) + 0.001 * lead + 0.00065)
                    if model != "Ham"
                    else 0.002 * lead + 0.0013,
                    "rmse": (1.0 + 0.01 * lead + 0.0065 - 0.02 * (model == "B40"))
                    if model != "Ham"
                    else 0.9 + 0.005 * lead + 0.00325,
                }
                for model in ("B40", "C40", "Ham")
                for lead in range(2, 24)
            ),
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, relative, fields, rows):
        with (self.root / relative).open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_differences_and_heatmaps(self):
        line, dr, de, dots = self.plot.read_inputs(self.root)
        self.assertAlmostEqual(line["B40"]["r"][0], 0.1 + 0.001 * 2 + 0.00065 - (0.002 * 2 + 0.0013))
        self.assertAlmostEqual(line["C40"]["rmse"][0], 1 + 0.01 * 2 + 0.0065 - (0.9 + 0.005 * 2 + 0.00325))
        self.assertAlmostEqual(dr["B40"][0, 0], 0.1 + 0.002 + 0.0001 - 0.004 - 0.0002)
        self.assertAlmostEqual(de["B40"][0, 0], 1 + 0.02 + 0.001 - 0.02 - (0.9 + 0.01 + 0.0005))
        self.assertEqual(dots["B40"].shape, (12, 22))
        np.testing.assert_array_equal(dots["B40"], de["B40"] < 0)

    def test_missing_cell_and_duplicate_rejected(self):
        p = self.root / "member_context/cells.csv"
        with p.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self._write("member_context/cells.csv", rows[0].keys(), rows[:-1])
        with self.assertRaises(ValueError):
            self.plot.read_inputs(self.root)
        self._write("member_context/cells.csv", rows[0].keys(), rows + [rows[0]])
        with self.assertRaises(ValueError):
            self.plot.read_inputs(self.root)

    def test_nonfinite_and_misaligned_leads_rejected(self):
        p = self.root / "scores/cells.csv"
        with p.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows[0]["r"] = "nan"
        self._write("scores/cells.csv", rows[0].keys(), rows)
        with self.assertRaises(ValueError):
            self.plot.read_inputs(self.root)
        rows[0]["r"] = "0.0045"
        self._write("scores/cells.csv", rows[0].keys(), rows)
        p = self.root / "member_scores/leads.csv"
        with p.open(encoding="utf-8", newline="") as fh:
            lead_rows = list(csv.DictReader(fh))
        lead_rows[0]["r"] = "0.7"
        self._write("member_scores/leads.csv", lead_rows[0].keys(), lead_rows)
        with self.assertRaises(ValueError):
            self.plot.read_inputs(self.root)

    def test_render_is_repeatable_and_refuses_overwrite(self):
        out1, out2 = self.root / "figures1", self.root / "figures2"
        self.plot.run(self.root, out1)
        self.plot.run(self.root, out2)
        self.assertEqual((out1 / "context.png").read_bytes(), (out2 / "context.png").read_bytes())
        self.assertEqual((out1 / "context.svg").read_bytes(), (out2 / "context.svg").read_bytes())
        self.assertEqual(
            hashlib.sha256((out1 / "context.svg").read_bytes()).digest(),
            hashlib.sha256((out2 / "context.svg").read_bytes()).digest(),
        )
        with self.assertRaises(FileExistsError):
            self.plot.run(self.root, out1)


if __name__ == "__main__":
    unittest.main()
