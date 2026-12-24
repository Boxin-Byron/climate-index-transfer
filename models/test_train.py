"""Local unit tests and optional archive checks. Never run full training."""
import csv
from copy import deepcopy
import io
from contextlib import redirect_stdout
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import netcdf_file
import torch

from train import Forecast, evaluate, fit, predict
from windows import INPUT_FILES, LEAD, ROWS, SEASONS, load_fields, load_labels, samples


def synthetic(n=5):
    rng = torch.Generator().manual_seed(32)
    x = torch.randn((n, 12, 3, 2, 24, 72), generator=rng)
    y = torch.randn((n, 12), generator=rng)
    y[-1, -2:] = float("nan")
    return x, y, y.isfinite().nonzero()


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(13)

    def test_time_order_and_equal_budget(self):
        x, y, valid = synthetic()
        for temporal in ("lstm", "mlp"):
            net = Forecast(temporal)
            matched = deepcopy(net)
            data = x, y, valid
            with redirect_stdout(io.StringIO()):
                a = fit(net, data, "A", 1, 0.001, 24, 9)
                b = fit(matched, data, "B", 1, 0.001, 24, 9)
            np.testing.assert_array_equal(a, b)
            p = predict(net, data, 17)
            self.assertEqual(len(p), 58)
            np.testing.assert_array_equal(p, predict(matched, data, 17))
            self.assertFalse(np.allclose(p, predict(net, (x.flip(2), y, valid), 17)))
            # Labels are unused in prediction except for the precomputed validity mask.
            np.testing.assert_array_equal(p, predict(net, (x, 3 * y, valid), 17))

    def test_csv_pairing_and_nan_filter(self):
        test = synthetic()
        models = {name: Forecast() for name in ("CMIP5", "SODA", "SODA_only")}
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp, redirect_stdout(io.StringIO()):
            evaluate(models, test, Path(tmp), 123, 30)
            with (Path(tmp) / "predictions.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            with (Path(tmp) / "summary.csv").open() as stream:
                stats = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 58)
        self.assertEqual(len(stats), 13)
        self.assertEqual(stats[-1]["n"], "58")
        for rec in rows:
            i, m = int(rec["year"]) - 1984, int(rec["month"]) - 1
            self.assertEqual(rec["season"], SEASONS[m])
            self.assertEqual(int(rec["lead"]), 7)
            self.assertEqual(int(rec["seed"]), 123)
            self.assertEqual(float(rec["truth"]), test[1][i, m].item())
        for k, rec in enumerate(stats[:-1]):
            self.assertEqual(rec["n"], "5" if k < 10 else "4")
        self.assertAlmostEqual(float(stats[-1]["post_r"]),
                               np.mean([float(v["post_r"]) for v in stats[:-1]]))

    def test_reject_test_data_in_smoke(self):
        with self.assertRaises(ValueError):
            samples("missing", "GODAS", smoke=True)

    def test_external_labels(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            for source, n in ROWS.items():
                p = Path(tmp) / f"{source}.npy"
                a = np.ones((n, 12))
                a[-1, -2:] = np.nan
                np.save(p, a)
                np.testing.assert_array_equal(load_labels("missing", source, tmp), a)
                np.save(p, a.T)
                with self.assertRaises(ValueError):
                    load_labels("missing", source, tmp)


@unittest.skipUnless(os.environ.get("ENSO_DATA"), "Set ENSO_DATA to check archived NetCDF files")
class Archive(unittest.TestCase):
    def test_window_matches_original_template(self):
        root = Path(os.environ["ENSO_DATA"])
        self.assertEqual(LEAD, 7)
        for source, filename in INPUT_FILES.items():
            first = 2 if source == "GODAS" else 0
            x = load_fields(root, source, slice(first, first + 2)).numpy()
            self.assertEqual(x.shape, (2, 12, 3, 2, 24, 72))
            y = load_labels(root, source)
            self.assertEqual(y.shape, (ROWS[source], 12))
            with netcdf_file(root / filename, mmap=True) as ds:
                for channel, var in enumerate(("sst1" if source == "CMIP5" else "sst", "t300")):
                    for k in range(12):
                        # Independent calendar construction. Row index 24 = January of target year.
                        middle = 24 + k + 1
                        end = middle - LEAD
                        months = slice(end - 2, end + 1)
                        raw = ds.variables[var].data[first:first+2, months].astype("f4")
                        np.testing.assert_array_equal(x[:, k, :, channel], raw)

    def test_archive_label_alignment(self):
        root = Path(os.environ["ENSO_DATA"])
        for source, filename in INPUT_FILES.items():
            with netcdf_file(root / filename, mmap=True) as ds:
                key = "sst1" if source == "CMIP5" else "sst"
                approx = ds.variables[key].data[:, 22:, 10:13, 38:49].astype(float).mean((2, 3))
            y = load_labels(root, source)[:, :8].ravel()
            coeffs = []
            for shift in (-2, -1, 0, 1, 2):
                forecast = np.stack([approx[:, start:start + 3].mean(1)
                                     for start in range(2 + shift, 10 + shift)], axis=1)
                coeffs.append(np.corrcoef(y, forecast.ravel())[0, 1])
            self.assertEqual(int(np.argmax(coeffs)), 2, (source, coeffs))
            self.assertGreater(coeffs[2], 0.98)


if __name__ == "__main__":
    unittest.main()
