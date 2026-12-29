"""Synthetic score tables for publication figures."""

import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

if importlib.util.find_spec("matplotlib") and importlib.util.find_spec("numpy"):
    from scripts import plot_rank as plot
else:
    plot = None


def example(root):
    from math import sin

    (root / "scores").mkdir()
    axes, cells, pairs, west, effects = [], [], [], [], []
    for j, m in enumerate(plot.MODELS):
        for w in plot.WIDTHS:
            a = int(w) / 10.0
            for l in range(2, 24):
                base = l / 40.0
                axes.append((m + w, "lead", l, 0.9 - base + 0.02 * a, base + 0.012 * a * sin(l + j)))
                for s in range(1, 13):
                    cells.append((m + w, s, l, base + 0.1 * a * sin(l + s + j)))
            west.append((w, m, "plus", "basic", "13-23", 0.003 * j, -0.009, 0.01))
            if w != "2":
                pairs.append((m + w, m + "2", "13-23", 0.01 * a, -0.01, 0.015, -0.025, 0.03))
                pairs.append((m + w + "cut", m + w, "13-23", 0.001 * a, -0.001, 0.002, "", ""))
            for i, b in enumerate(plot.BANDS):
                for path in ("local", "second"):
                    v = (0.15, 0.03, 0.02)[i] * (1 - 0.1 * a)
                    effects.append((w, m, path, b, v, v - 0.04, v + 0.04))
    for name, header, rows in (
        ("axes", "model axis value r rmse", axes),
        ("cells", "model season lead rmse", cells),
        (
            "comparisons",
            "model reference band delta_rmse delta_rmse_lo delta_rmse_hi family_lo family_hi",
            pairs,
        ),
        ("west", "width model variant reference band delta_rmse family_lo family_hi", west),
        (
            "branch_effects",
            "width model path band delta_rmse delta_rmse_bonferroni_lo delta_rmse_bonferroni_hi",
            effects,
        ),
    ):
        with ((root if name == "west" else root / "scores") / (name + ".csv")).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header.split())
            writer.writerows(rows)


@unittest.skipIf(plot is None, "Matplotlib required")
class RankPlot(unittest.TestCase):
    def test_data_coverage_and_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            example(root)
            out = root / "figures"
            plot.run(root, out)
            self.assertEqual(
                {p.name for p in out.iterdir()},
                {
                    f"{name}.{ext}"
                    for name in ("paired", "leads", "seasons", "branches")
                    for ext in ("png", "svg")
                },
            )
            self.assertTrue((out / "leads.png").read_bytes().startswith(b"\x89PNG"))
            with self.assertRaises(FileExistsError):
                plot.run(root, out)
            records = plot.read_table(root / "scores" / "cells.csv", ("model", "season", "lead"))
            fig = plot.grid(records)
            try:
                self.assertAlmostEqual(
                    float(fig.axes[0].images[0].get_array()[0, 0]), 0.02 * plot.np.sin(3)
                )
                self.assertAlmostEqual(
                    float(fig.axes[5].images[0].get_array()[-1, -1]), 0.06 * plot.np.sin(37)
                )
            finally:
                plot.plt.close(fig)
            with self.assertRaises(ValueError):
                plot.values({"r": "nan"}, "r")
