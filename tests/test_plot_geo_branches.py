"""Check geographical branch charts without reading a forecast archive."""

import importlib.util
from pathlib import Path
import csv
import tempfile
import unittest

if all(importlib.util.find_spec(k) for k in ("numpy", "matplotlib")):
    from scripts import plot_geo_branches as p
else:
    p = None


def example():
    inner = {}
    bands = {}
    for i, m in enumerate(p.MODELS):
        for j, b in enumerate(p.BANDS):
            for k, path in enumerate(p.CHANNELS):
                v = (2 + i) / (2 + k) * 0.15 - j * 0.025
                bands[m, path, b] = dict(
                    model=m,
                    path=path,
                    band=b,
                    delta_rmse=str(v),
                    delta_rmse_lo=str(v - 0.02),
                    delta_rmse_hi=str(v + 0.02),
                    delta_rmse_bonferroni_lo=str(v - 0.03),
                    delta_rmse_bonferroni_hi=str(v + 0.03),
                )
            if j < 3:
                for e in ("1", "4"):
                    for t in ("source", "ridge"):
                        inner[m, b, e, t] = dict(
                            model=m,
                            band=b,
                            pre_epoch=e,
                            mode=t,
                            selected=str(int(e == "1" and t == "source")),
                            eligible="1",
                            rmse=str(0.5 + i * 0.01 + j * 0.05 + 0.02 * (e == "4") - 0.01 * (t == "ridge")),
                            mean_fit_rmse=str(0.42 + i * 0.03 + 0.01 * j),
                        )
    return inner, bands


@unittest.skipIf(p is None, "Plotting libraries missing")
class Plots(unittest.TestCase):
    def test_plot_values_and_intervals(self):
        inner, bands = example()
        fig = p.forest(bands)
        self.assertEqual(len(fig.axes), 2)
        for i, path in enumerate(("local", "second")):
            dots = [line for line in fig.axes[i].lines if line.get_marker() == "o"]
            self.assertEqual(len(dots), 12)
            self.assertAlmostEqual(dots[-1].get_xdata()[0], float(bands["C", path, "2-23"]["delta_rmse"]))
        p.plt.close(fig)
        fig = p.channels(bands)
        self.assertEqual(len({q.images[0].get_clim() for q in fig.axes}), 1)
        for i, m in enumerate(p.MODELS):
            self.assertAlmostEqual(
                fig.axes[i].images[0].get_array()[3, 2],
                float(bands[m, "local_learned", "13-23"]["delta_rmse"]),
            )
        p.plt.close(fig)
        bands["A", "local", "2-6"]["delta_rmse_bonferroni_hi"] = "0"
        with self.assertRaises(ValueError):
            p.forest(bands)
        p.plt.close("all")

    def test_no_replacement_or_missing_selection(self):
        inner, bands = example()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scores").mkdir()
            for path, table in ((root / "inner.csv", inner), (root / "scores/branch_effects.csv", bands)):
                with path.open("w", encoding="utf-8", newline="") as fd:
                    writer = csv.DictWriter(fd, fieldnames=list(next(iter(table.values()))))
                    writer.writeheader()
                    writer.writerows(table.values())
            out = root / "charts"
            p.run(root, out)
            self.assertEqual(len(list(out.iterdir())), 6)
            with self.assertRaises(FileExistsError):
                p.run(root, out)
        inner["C", "7-12", "1", "source"]["selected"] = "0"
        with self.assertRaises(ValueError):
            p.stopping(inner)
        p.plt.close("all")


if __name__ == "__main__":
    unittest.main()
