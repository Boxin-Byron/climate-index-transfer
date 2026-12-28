"""Public-summary figure checks, using synthetic rows."""

import importlib.util
import unittest

if all(importlib.util.find_spec(name) for name in ("matplotlib", "numpy")):
    from scripts import plot_cell_audit as p
else:
    p = None


@unittest.skipIf(p is None, "Plotting libraries missing")
class PlotTests(unittest.TestCase):
    def test_transfer_date_order_and_identity(self):
        keys = {
            ("C", str(i), str(t), str(l), str(s)): dict(
                r=0.95 - 0.02 * l,
                rmse=0.4 + 0.01 * s + 0.001 * t,
                bias2_cost=0.021,
                amplitude_cost=0.010,
                unexplained_cost=-0.007,
            )
            for (i, t), *_ in p.SCHEDULES
            for l in p.LEADS
            for s in range(1, 13)
        }
        fig = p.stopping(keys)
        try:
            for line in fig.axes[0].lines:
                if len(line.get_ydata()) == 22:
                    p.np.testing.assert_allclose(line.get_ydata(), [0.95 - 0.02 * l for l in p.LEADS])
            p.np.testing.assert_allclose(
                next(v for v in fig.axes[2].lines if v.get_label() == "Net change").get_ydata(), 0.024
            )
        finally:
            p.plt.close(fig)
        keys["C", "4", "24", "2", "1"]["bias2_cost"] = 0.02
        with self.assertRaises(ValueError):
            p.stopping(keys)
        p.plt.close("all")

    def test_correct_path_markers_and_no_zero_clipping(self):
        data = {
            (name, str(epoch), "2-23", key): {"forecast_change_rms": (j + 1) * 1e-3 * epoch}
            for name in "ABC"
            for j, key in enumerate(p.PATHS)
            for epoch in (1, 4)
        }
        fig = p.paths(data)
        try:
            p.np.testing.assert_allclose(
                fig.axes[1].collections[0].get_offsets()[:, 0], [0.004, 0.008, 0.012, 0.016]
            )
        finally:
            p.plt.close(fig)
        data["A", "1", "2-23", "patch_raw"]["forecast_change_rms"] = 0
        fig = p.paths(data)
        self.assertEqual(fig.axes[0].get_xscale(), "linear")
        self.assertEqual(fig.axes[0].collections[0].get_offsets()[0, 0], 0)
        p.plt.close(fig)
        data["A", "1", "2-23", "patch_raw"]["forecast_change_rms"] = -0.1
        with self.assertRaises(ValueError):
            p.paths(data)
        p.plt.close("all")


if __name__ == "__main__":
    unittest.main()
