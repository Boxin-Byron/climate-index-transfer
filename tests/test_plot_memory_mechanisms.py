import csv
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from scripts import plot_memory_mechanisms as p
except ImportError:
    p = None


@unittest.skipIf(p is None, "numpy and matplotlib required")
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "run"
        self.root.mkdir()
        self.out = Path(self.tmp.name) / "out"
        self.write(
            "previous_projection/differences.csv",
            [
                dict(band=b, quarter=q, contrast=c, metric=m, difference=0.1, lower_95=0.02, upper_95=0.2)
                for b, c in [("8-19", "B-Ham"), ("13-23", "C-B")]
                for q in ("ALL", "JAS")
                for m in ("r", "r_state", "r_residual")
            ],
        )
        keys = (
            "B_flatwrite - B_base",
            "B_nowrite - B_base",
            "B_static - B_base",
            "B0 - B",
            "BU - B",
            "C2 - C",
        )
        self.write(
            "contrasts/estimates.csv",
            [
                dict(contrast=k, group=b, metric="r", delta=0.1, ci_low=-0.1, ci_high=0.2)
                for k in keys
                for b in ("8-19", "13-23")
            ],
        )
        self.write(
            "member_scores/sizes.csv",
            [
                dict(model=m, band=b, k=k, metric="r", mean=0.1 + k / 100, n_groups=40 // k)
                for m in ("B", "C")
                for b in ("8-19", "13-23")
                for k in (1, 5, 10, 20, 40)
            ],
        )
        self.write(
            "member_scores/groups.csv",
            [
                dict(
                    pair=pair,
                    band=b,
                    group=i,
                    seed_start=42 + 5 * (i - 1),
                    seed_end=46 + 5 * (i - 1),
                    delta_r=i / 100,
                    delta_rmse=-i / 100,
                )
                for pair, b in [("B-Ham", "8-19"), ("C-B", "13-23")]
                for i in range(1, 9)
            ],
        )
        self.write(
            "member_scores/comparisons.csv",
            [
                dict(model=m, reference=r, band=b, delta_r=0.2, delta_rmse=-0.2)
                for m, r, b in [("B40", "Ham", "8-19"), ("C40", "B40", "13-23")]
            ],
        )
        self.write(
            "previous_scores/bands.csv", [dict(model="Ham", band=b, r=0.3) for b in ("8-19", "13-23")]
        )

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

    def test_mapping(self):
        fig = p.mechanisms(self.root)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(), [0.02, 0.2])
        p.plt.close(fig)
        fig = p.ensembles(self.root)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [0.11, 0.15, 0.2, 0.3, 0.5])
        np.testing.assert_allclose(fig.axes[2].collections[-1].get_offsets(), [[0.2, -0.2]])
        p.plt.close(fig)

    def test_missing_interval_keeps_point(self):
        fig, ax = p.plt.subplots()
        p.interval(ax, {"x": ".1", "lo": "", "hi": ""}, 0, ("x", "lo", "hi"), "black", "o")
        self.assertEqual(len(ax.lines), 1)
        self.assertEqual(ax.lines[0].get_xdata()[0], 0.1)
        p.plt.close(fig)

    def test_missing_scatter_is_not_annotated(self):
        path = self.root / "member_scores/groups.csv"
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        rows[0]["delta_r"] = ""
        self.write("member_scores/groups.csv", rows)
        fig = p.ensembles(self.root)
        self.assertNotIn("1", [x.get_text() for x in fig.axes[2].texts])
        self.assertEqual(len(fig.axes[2].collections), 8)
        p.plt.close(fig)

    def test_outputs(self):
        p.main(["--root", str(self.root), "--out", str(self.out)])
        again = self.out.parent / "again"
        p.main(["--root", str(self.root), "--out", str(again)])
        self.assertEqual(len(list(self.out.iterdir())), 4)
        for name in ("mechanisms", "ensembles"):
            a = (self.out / (name + ".svg")).read_bytes()
            self.assertEqual(a, (again / (name + ".svg")).read_bytes())
            self.assertNotIn(b"<dc:date>", a)
        with self.assertRaises(FileExistsError):
            p.main(["--root", str(self.root), "--out", str(self.out)])

    def test_missing_columns(self):
        self.write("member_scores/groups.csv", [dict(pair="B-Ham")])
        with self.assertRaisesRegex(ValueError, "missing columns"):
            p.main(["--root", str(self.root), "--out", str(self.out)])
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
