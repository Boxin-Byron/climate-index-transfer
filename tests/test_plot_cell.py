import csv
import tempfile
import unittest
from pathlib import Path
import importlib.util

if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("matplotlib") is None:
    p = None
else:
    import numpy as np
    import matplotlib
    from scripts import plot_cell as p


@unittest.skipIf(p is None, "NumPy or Matplotlib unavailable")
class PlotTests(unittest.TestCase):
    def test_synthetic_public_tables(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "input"
            root.mkdir()
            out = Path(d) / "figures"

            def write(name, rows):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

            summary = []
            pre = []
            for model in p.MODELS[:3]:
                for pp in (1, 2):
                    pre.append(dict(model=model, pre_epoch=pp, mean_cmip_mse=1 / pp))
                    for ft in (0, 1):
                        summary.append(
                            dict(
                                model=model,
                                pre_epoch=pp,
                                ft_epoch=ft,
                                selected=int(pp == 1 and ft == 0),
                                ensemble_rmse=0.5,
                                mean_fit_rmse=0.4,
                                mean_seed_val_rmse=0.6,
                            )
                        )
            write("dev_summary.csv", summary)
            write("dev_pretrain.csv", pre)
            cells = []
            leads = []
            seasons = []
            coverage = []
            evo = []
            for name in p.MODELS:
                for lead in range(2, 24):
                    leads.append(dict(model=name, lead=lead, r=0.5, rmse=0.6))
                    for s in range(1, 13):
                        cells.append(dict(model=name, lead=lead, season=s, r=0.5, rmse=0.6))
                for s in range(1, 13):
                    seasons.append(dict(model=name, season=s, r=0.5, rmse=0.6))
                for gap, band in ((6, "8-19"), (6, "13-23"), (12, "14-23")):
                    evo.append(
                        dict(
                            model=name,
                            gap_months=gap,
                            band=band,
                            change_r=0.5,
                            change_rmse=0.6,
                            change_sd_ratio=0.8,
                        )
                    )
                if name in p.MODELS[:3]:
                    coverage.append(
                        dict(model=name, reference="Ham", band="2-23", cell_wins=0, cell_total=264)
                    )
            for name, rows in [
                ("scores/cells.csv", cells),
                ("scores/leads.csv", leads),
                ("scores/seasons.csv", seasons),
                ("scores/coverage.csv", coverage),
                ("details/evolution.csv", evo),
                (
                    "details/skills.csv",
                    [
                        dict(model=m, scope="lead", group=l, sd_ratio=0.8)
                        for m in p.MODELS
                        for l in range(2, 24)
                    ],
                ),
            ]:
                write(name, rows)
            p.run(root, out)
            self.assertEqual(len(list(out.iterdir())), 8)
            for path in out.iterdir():
                self.assertLess(path.stat().st_size, 2 * 1024 * 1024)
                if path.suffix == ".svg":
                    self.assertNotIn(
                        "http://",
                        path.read_text(encoding="utf-8")
                        .split("<metadata>")[-1]
                        .split("</metadata>")[-1]
                        .replace("http://www.w3.org/2000/svg", "")
                        .replace("http://www.w3.org/1999/xlink", ""),
                    )
            with self.assertRaises(FileExistsError):
                p.run(root, out)
            again = Path(d) / "again"
            p.run(root, again)
            for path in out.glob("*.svg"):
                self.assertEqual(path.read_bytes(), (again / path.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
