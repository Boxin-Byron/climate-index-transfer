"""Synthetic plot data, including intervals whose point estimate is outside the limits."""

import importlib.util
import tempfile
from pathlib import Path
import unittest

if importlib.util.find_spec("matplotlib") and importlib.util.find_spec("numpy"):
    from scripts import plot_shift_results as p
else:
    p = None


def synthetic():
    axis, cells, pairs, bands, member, change, period = ({} for _ in range(7))
    for i, m in enumerate(p.MODELS):
        for j, k in enumerate(p.ARMS):
            name = m + "_" + k
            for lead in p.LEADS:
                a = i * 0.1 + lead / 25
                axis[name, "lead", str(lead)] = {"r": str(1.0 - a * 0.7), "rmse": str(a + j / 100)}
                for s in range(1, 13):
                    cells[name, str(s), str(lead)] = {"rmse": str(0.6 + j * 0.04 * p.np.sin(s + lead + i))}
            pairs[name, m + "_R", p.LONG] = dict(
                delta_rmse=str(0.002 * j),
                delta_rmse_lo="-.03",
                delta_rmse_hi="0",
                family_lo="-.04",
                family_hi=".05",
            )
            bands[name, p.LONG] = dict(mse=str(0.55 - 0.002 * j), bias2=str(0.1 - 0.003 * j))
            for e in ("1", "4"):
                for subset, d in (("train", -0.04), ("held", 0.02)):
                    member[m, k, e, "0", subset] = dict(
                        rmse=str(0.67 + d + 0.008 * i - 0.007 * int(e) + 0.003 * j)
                    )
            shift = 0.20 + 0.015 * i - 0.025 * j
            change[m, k, "middle-late", p.LONG, "0"] = dict(
                forecast_change=str(shift),
                flank_shift=str(0.1 - 0.016 * j),
                outside_shift=str(0.02 - 0.008 * j),
                target_change="-.01",
            )
            for t, value in zip(p.PERIODS[1:], (0.0, shift)):
                period[m, k, t, p.LONG] = dict(forecast_mean=str(value))
    return dict(
        leads=p.comparison(axis),
        seasons=p.seasons(cells),
        members=p.generalization(member),
        paired=p.paired(pairs, bands),
        background=p.background(change, period),
    )


@unittest.skipIf(p is None, "Matplotlib required")
class Figures(unittest.TestCase):
    def test_numerical_signs_and_files(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            figs = synthetic()
            try:
                a = figs["seasons"].axes[8].images[0].get_array()
                self.assertAlmostEqual(a[11, 21], 0.12 * p.np.sin(12 + 23 + 2))
                self.assertAlmostEqual(figs["background"].axes[0].lines[4].get_xdata()[0], 0.125)
                self.assertAlmostEqual(figs["background"].axes[1].lines[4].get_xdata()[0], 0.052)
                self.assertAlmostEqual(figs["background"].axes[2].lines[4].get_xdata()[0], -0.004)
                self.assertEqual(figs["background"].axes[0].get_yticklabels()[3].get_text(), "A   SP")
                self.assertEqual(figs["paired"].axes[0].get_yticklabels()[7].get_text(), "C   P")
                self.assertAlmostEqual(figs["paired"].axes[1].lines[1].get_xdata()[0], -0.002)
                for n, f in figs.items():
                    p.save(f, out, n)
                self.assertEqual(len(list(out.iterdir())), 10)
                with self.assertRaises(FileExistsError):
                    p.save(figs["members"], out, "members")
            finally:
                for f in figs.values():
                    p.plt.close(f)
