from __future__ import annotations
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy  # noqa: F401
    import matplotlib  # noqa: F401
except ImportError:
    numpy = matplotlib = None


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fd:
        w = csv.DictWriter(fd, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fixture(root):
    score = root / "scores"
    score.mkdir()
    cells, axes, bands, comps = [], [], [], []
    for mi, m in enumerate("ABC"):
        for previous in (False, True):
            name = m + ("_previous" if previous else "")
            for s in range(1, 13):
                for lead in range(2, 24):
                    cells.append(
                        dict(
                            model=name,
                            season=s,
                            lead=lead,
                            r=0.8 - lead * 0.01 + mi * 0.01 - previous * 0.02,
                            rmse=0.5 + lead * 0.01 + previous * 0.03,
                        )
                    )
            for axis, values in [("lead", range(2, 24)), ("season", range(1, 13))]:
                for v in values:
                    axes.append(
                        dict(
                            model=name,
                            axis=axis,
                            value=v,
                            r=0.8 - v * 0.01 + mi * 0.01 - previous * 0.02,
                            rmse=0.5 + v * 0.01 + previous * 0.03,
                        )
                    )
            bands.append(dict(model=name, band="2-23", r=0.5, rmse=0.5))
        comps.append(
            dict(
                model=m,
                reference=m + "_previous",
                band="2-23",
                cell_total=264,
                cell_wins=264,
                r_cell_wins=264,
                rmse_cell_wins=264,
            )
        )
    # Production CSV encodes undefined correlation as an empty field.
    cells[0]["r"] = ""
    axes[0]["r"] = ""
    comps[0]["cell_wins"] = 263
    comps[0]["r_cell_wins"] = 263
    # A zero reference legitimately has undefined correlation.
    bands.append(dict(model="zero", band="2-23", r="nan", rmse=0.7))
    for name, rows in [("cells", cells), ("axes", axes), ("bands", bands), ("comparisons", comps)]:
        write(score / (name + ".csv"), rows)


@unittest.skipIf(matplotlib is None, "plotting dependencies unavailable")
class PlotTest(unittest.TestCase):
    def test_cli_reproducible_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root)
            outputs = [root / "figures", root / "figures2"]
            for out in outputs:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "scripts.plot_geo_skill",
                        "--root",
                        str(root),
                        "--out",
                        str(out),
                    ],
                    check=True,
                    capture_output=True,
                )
            for stem in ("skill", "gains"):
                for ext in ("png", "svg"):
                    a = outputs[0] / (stem + "." + ext)
                    self.assertLess(a.stat().st_size, 2 * 1024 * 1024)
                    self.assertEqual(a.read_bytes(), (outputs[1] / a.name).read_bytes())
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.plot_geo_skill",
                    "--root",
                    str(root),
                    "--out",
                    str(outputs[0]),
                ],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_disagreement_is_rejected(self):
        from scripts.plot_geo_skill import gains_figure
        import numpy as np

        cells = {
            (m + suffix, str(s), str(l)): {
                "r": str(0.5 + (0.1 if not suffix else 0)),
                "rmse": str(0.5 - (0.1 if not suffix else 0)),
            }
            for m in "ABC"
            for suffix in ("", "_previous")
            for s in range(1, 13)
            for l in range(2, 24)
        }
        comparisons = {
            (m, m + "_previous", "2-23"): {
                "cell_total": "264",
                "cell_wins": "0",
                "r_cell_wins": "264",
                "rmse_cell_wins": "264",
            }
            for m in "ABC"
        }
        with self.assertRaises(ValueError):
            gains_figure(cells, comparisons)


if __name__ == "__main__":
    unittest.main()
