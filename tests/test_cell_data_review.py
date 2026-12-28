import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

AVAILABLE = all(importlib.util.find_spec(k) is not None for k in ("numpy", "torch", "scipy"))
if AVAILABLE:
    import numpy as np
    from scipy.io import netcdf_file
    from ocean.data import Archive
    from validation.cell_data_review import date, indexes, review_split


@unittest.skipUnless(AVAILABLE, "NumPy, SciPy and Torch required")
class ReviewTest(unittest.TestCase):
    def test_calendar_edges_and_split_gap(self):
        t, x = indexes(2, 12, 23)
        self.assertEqual(date(1871, t), "1875-12")
        self.assertEqual([date(1871, int(i)) for i in x], ["1873-12", "1874-01", "1874-02"])
        self.assertEqual(date(1871, t + 2), "1876-02")
        self.assertEqual(indexes(77, 1, 23)[1][0] - (24 + 12 * 71 + 11 + 2) - 1, 34)

    def test_original_row_and_extraction(self):
        members, rows = 2, 4
        fields = np.zeros((members, 12 * rows + 24, 2, 24, 72), dtype=np.float32)
        for m in range(members):
            for t in range(fields.shape[1]):
                fields[m, t] = (m * 50 + t) / 10
        labels = np.zeros((members, rows, 12), dtype=np.float32)
        for m in range(members):
            for r in range(rows):
                for s in range(12):
                    start = 24 + 12 * r + s
                    labels[m, r, s] = (m * 50 + start + 1) / 10
        archive = Archive(
            "synthetic",
            fields,
            labels,
            np.ones((members, 2, 24, 72), dtype=bool),
            np.arange(-55, 65, 5, dtype=np.float32),
            np.arange(0, 360, 5, dtype=np.float32),
        )
        spec = SimpleNamespace(origin_year=1871, rows=rows, channels=("sst", "t300"), label_var="pr")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.nc"
            with netcdf_file(str(path), "w") as nc:
                for k, n in [("row", members * rows), ("time", 36), ("lat", 24), ("lon", 72)]:
                    nc.createDimension(k, n)
                for c, ch in enumerate(spec.channels):
                    var = nc.createVariable(ch, "f", ("row", "time", "lat", "lon"))
                    for m in range(members):
                        for r in range(rows):
                            var[m * rows + r] = fields[m, 12 * r : 12 * r + 36, c]
            label_path = Path(tmp) / "label.nc"
            with netcdf_file(str(label_path), "w") as nc:
                nc.createDimension("row", members * rows)
                nc.createDimension("season", 12)
                nc.createVariable("pr", "f", ("row", "season"))[:] = labels.reshape(members * rows, 12)
            cal, dist, align = review_split(archive, "synthetic", 2, 4, spec, path, label_path)
            self.assertEqual((len(cal), len(dist), len(align)), (264, 528, 84))
            self.assertTrue(all(r["passed"] == 1 and r["raw_boundary_checks"] == 4 for r in cal))
            self.assertAlmostEqual(
                next(r for r in align if r["season"] == 1 and r["shift_months"] == 0)["rmse"], 0, places=5
            )
            fields[1, 24, 0, 0, 0] += 1
            with self.assertRaises(ValueError):
                review_split(archive, "synthetic", 2, 4, spec, path, label_path)


if __name__ == "__main__":
    unittest.main()
