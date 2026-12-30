"""Check the published plot semantics with synthetic, signed contrasts."""

import importlib.util
import unittest

if importlib.util.find_spec("matplotlib") and importlib.util.find_spec("numpy"):
    from scripts import plot_state_results as plot
else:
    plot = None


def figures():
    physical, terms = {}, {}
    axes, cells, weights, source, pairs, bands = {}, {}, {}, {}, {}, {}
    for j, m in enumerate("ABC"):
        for i, b in enumerate(plot.BANDS):
            physical[m, "VG", b] = {"dynamic_abs": (i + j) * 0.05}
            terms[m, "VG", "1950-1972", b] = {"gate_sd": 0.01 * (i + j)}
            for ref in ("V", "VGcut"):
                v = 0.002 * i - 0.005 * (ref == "V")
                pairs[plot.key(m, "VG"), plot.key(m, ref), b] = dict(
                    delta_rmse=v, delta_rmse_lo=v - 0.01, delta_rmse_hi=v + 0.015
                )
        for t, a in enumerate(("R", "p", "U", "V", "VG", "W")):
            name = plot.key(m, a)
            bands[name, "13-23"] = dict(rmse=0.65 - t * 0.006, mse=0.5 - 0.005 * t, bias2=0.14 - t * 0.007)
            for i, b in enumerate(("train", "held", "future", "both")):
                source[m, a, "locked", b, "0"] = dict(
                    r=0.62 - 0.06 * i + 0.005 * t, rmse=0.5 + 0.04 * i - 0.008 * t
                )
            for l in range(2, 24):
                axes[name, "lead", str(l)] = dict(
                    r=0.9 - 0.03 * l + 0.004 * t, rmse=0.4 + 0.02 * l - 0.003 * t
                )
                for s in range(1, 13):
                    d = plot.np.cos((s + l) / 4)
                    cells[name, str(s), str(l)] = dict(
                        r=0.92 - 0.035 * l + 0.012 * d * t,
                        rmse=0.4 + 0.02 * l - 0.008 * d * t,
                        sd_ratio=0.85 - l * 0.022 + 0.01 * d,
                    )
                    for e in ("1", "4"):
                        w = 0.04 * l if e == "1" else 0
                        weights[m, e, str(s), str(l)] = dict(numerator=w, denominator=1, weight=w)
        for a, b in (("W", "R"), ("W", "p"), ("W", "VG"), ("VG", "V"), ("V", "U")):
            first, ref = plot.key(m, a), plot.key(m, b)
            delta = bands[first, "13-23"]["rmse"] - bands[ref, "13-23"]["rmse"]
            pairs[first, ref, "13-23"] = dict(
                delta_rmse=delta,
                family_lo=delta - 0.04,
                family_hi=delta + 0.04,
                delta_rmse_lo=delta - 0.02,
                delta_rmse_hi=delta + 0.02,
            )
    return dict(
        leads=plot.skill(axes),
        seasons=plot.seasons(cells),
        amplitude=plot.amplitude(cells),
        reliability=plot.reliability(weights),
        transfer=plot.transfer(source),
        paired=plot.paired(pairs, bands),
        coupling=plot.coupling(physical, terms, pairs),
    )


@unittest.skipIf(plot is None, "Plot dependencies required")
class Figures(unittest.TestCase):
    def test_signs_and_axes(self):
        f = figures()
        try:
            self.assertAlmostEqual(f["leads"].axes[4].lines[-1].get_ydata()[0], -0.015)
            self.assertAlmostEqual(f["coupling"].axes[0].patches[-1].get_width(), 0.20)
            self.assertAlmostEqual(f["coupling"].axes[1].patches[-1].get_width(), 0.04)
            self.assertAlmostEqual(f["coupling"].axes[2].lines[-1].get_xdata()[0], 0.004)
            self.assertAlmostEqual(
                f["amplitude"].axes[0].lines[-1].get_ydata()[0],
                0.85 - 0.044 + 0.01 * plot.np.cos((plot.np.arange(1, 13) + 2) / 4).mean(),
            )
            matrix = f["seasons"].axes[2].images[0].get_array()
            self.assertAlmostEqual(matrix[11, 21], -0.04 * plot.np.cos(35 / 4))
            self.assertEqual(f["reliability"].axes[1].images[0].get_array()[0, 4], 0)
            self.assertAlmostEqual(f["reliability"].axes[1].images[0].get_array()[0, 5], 0.28)
            self.assertAlmostEqual(f["transfer"].axes[1].lines[-1].get_ydata()[2], 0.5 + 0.08 - 0.04)
            self.assertAlmostEqual(f["paired"].axes[0].collections[0].get_segments()[0][0][0], -0.07)
            self.assertAlmostEqual(f["paired"].axes[1].patches[1].get_width(), -0.035)
        finally:
            for fig in f.values():
                plot.plt.close(fig)
