"""Synthetic same-cell, H-normalized and independent-block bootstrap checks."""

import csv
from itertools import combinations
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    from scipy import sparse
except ImportError:
    np = None
else:
    from scripts import memory_asymmetry as m


@unittest.skipIf(np is None, "NumPy or SciPy unavailable")
class AsymmetryTests(unittest.TestCase):
    @staticmethod
    def archive(years):
        return tuple(np.zeros((years, 12, 22)) for _ in range(3))

    @staticmethod
    def put(archive, cell, s0, h, truth):
        for cube, values in zip(archive, (s0, h, truth)):
            cube[: len(values), cell[0], cell[1]] = values

    def examples(self):
        godas, soda = self.archive(8), self.archive(10)
        s0 = [-0.8, -0.75, -0.7, 0.65, 0.75, 0.8]
        self.put(godas, (0, 11), s0, [1, 0, 0.25, 0, 1, 0.1], [3, 0, 2, 0, 1, 0])
        self.put(soda, (0, 11), s0, [0, 0.5, 0, 0, 0.25, 0], [0, 0.5, 0, 0, 1, 0])
        # Each archive additionally has a different fully paired cell at L14 or L15.
        self.put(godas, (0, 12), [-1, -1, 1, 1], [1, 0, 1, 0], [50, 0, 2, 0])
        self.put(soda, (0, 13), [-1, -1, 1, 1], [1, 0, 1, 0], [-50, 0, 2, 0])
        # L12 is outside the target band even when common.
        for archive in (godas, soda):
            self.put(archive, (0, 10), [-1, -1, 1, 1], [1, 0, 1, 0], [100, 0, 0, 0])
        forecasts = {
            "Ham": 0.0 * godas[2],
            "B": 2.0 * godas[2],
            "C": -godas[2],
            "D2": 3.0 * godas[2] + 2.0 * godas[1],
        }
        return godas, soda, forecasts

    @staticmethod
    def lookup(rows):
        return {(r["quantity"], r["scale"], r["state"]): r for r in rows}

    def test_hand_calculation(self):
        godas, soda, forecasts = self.examples()
        rows = self.lookup(m.calculate(godas, soda, forecasts, draws=20, batch_size=7))
        self.assertEqual(len(rows), 66)
        self.assertTrue(all(r["point_common_cells"] == 1 for r in rows.values()))

        def value(q, scale, state):
            return rows[q, scale, state]["point"]

        self.assertAlmostEqual(value("GODAS", "raw", "cold"), 2)
        self.assertAlmostEqual(value("GODAS", "raw", "warm"), 1)
        self.assertAlmostEqual(value("GODAS", "per_h", "cold"), 3)
        self.assertNotAlmostEqual(value("GODAS", "per_h", "cold"), (3 + 1 / 0.75 + 2 / 0.25) / 3)
        self.assertAlmostEqual(value("GODAS.H", "raw", "cold"), (1 + 0.75 + 0.25) / 3)
        self.assertAlmostEqual(value("GODAS.S0", "raw", "cold"), (-0.05 - 0.1 + 0.05) / 3)
        self.assertAlmostEqual(value("GODAS", "per_h", "warm"), 1 / 0.95)
        self.assertAlmostEqual(value("SODA", "per_h", "cold"), 1)
        self.assertAlmostEqual(value("SODA", "per_h", "warm"), 4)
        self.assertAlmostEqual(value("GODAS-SODA", "per_h", "cold_minus_warm"), 6 - 1 / 0.95)
        self.assertAlmostEqual(value("D2-GODAS", "per_h", "cold_minus_warm"), 2 * (3 - 1 / 0.95))

    @staticmethod
    def brute_cells(archive, predictions, weights):
        fields = np.stack((*archive, *predictions.values()), axis=-1)
        result = {}
        for month in range(12):
            for lead in range(11, 22):
                accum = [([], []), ([], [])]
                for i, j in combinations(range(len(weights)), 2):
                    x, y = fields[i, month, lead], fields[j, month, lead]
                    w = int(weights[i] * weights[j])
                    if w == 0 or abs(x[0] - y[0]) > 0.25 or abs(x[1] - y[1]) < 0.2:
                        continue
                    if max(x[0], y[0]) <= -0.5:
                        state = 0
                    elif min(x[0], y[0]) >= 0.5:
                        state = 1
                    else:
                        continue
                    d = x - y if x[1] > y[1] else y - x
                    accum[state][0].append(d)
                    accum[state][1].append(w)
                if all(a[1] for a in accum):
                    raw = np.stack([np.average(d, axis=0, weights=w) for d, w in accum])
                    result[month, lead] = (raw, raw[:, 2:] / raw[:, 1:2])
        return result

    @staticmethod
    def independent_weights(years, n_draws, seed):
        starts = np.random.default_rng(seed).integers(0, years, size=(n_draws, (years + 2) // 3))
        counts = [np.ones(years, dtype=int)]
        for draw in starts:
            idx = [(start + offset) % years for start in draw for offset in range(3)][:years]
            counts.append(np.bincount(idx, minlength=years))
        return counts

    def test_bootstrap_matches_weighted_pairs_and_rebuilds_intersection(self):
        godas, soda, forecasts = self.examples()
        # A second common cell has different support, H spread and response.
        self.put(
            godas,
            (11, 21),
            [-0.65, -0.75, 0, 0, 0, 0, 0.75, 0.65],
            [0.5, 0, 0, 0, 0, 0, 0, 1],
            [2, 0, 0, 0, 0, 0, 2, 0],
        )
        self.put(
            soda,
            (11, 21),
            [-0.65, 0, 0, 0.75, 0.65, 0, 0, -0.75],
            [0, 0, 0, 0, 0.25, 0, 0, 1],
            [1, 0, 0, 0, 0.5, 0, 0, 3],
        )
        forecasts = {name: godas[2] * i + godas[1] / 2 for i, name in enumerate(m.MODELS)}
        n = 40
        wg = self.independent_weights(8, n, 20261226)
        ws = self.independent_weights(10, n, 20261227)
        np.testing.assert_array_equal(m.year_weights(8, n, m.GODAS_SEED), wg)
        np.testing.assert_array_equal(m.year_weights(10, n, m.SODA_SEED), ws)
        reference, sizes = {}, []
        for gd, sd in zip(wg, ws):
            g = self.brute_cells(godas, forecasts, gd)
            s = self.brute_cells(soda, {}, sd)
            common = sorted(g.keys() & s.keys())
            sizes.append(len(common))
            if not common:
                continue
            ga = [np.mean([g[c][k] for c in common], axis=0) for k in range(2)]
            sa = [np.mean([s[c][k] for c in common], axis=0) for k in range(2)]
            values = {}
            for i, field in enumerate(("S0", "H")):
                values[f"GODAS.{field}", "raw"] = ga[0][:, i]
                values[f"SODA.{field}", "raw"] = sa[0][:, i]
            for level, scale, offset in ((0, "raw", 2), (1, "per_h", 0)):
                gobs, sobs = ga[level][:, offset], sa[level][:, offset]
                values["GODAS", scale], values["SODA", scale] = gobs, sobs
                values["GODAS-SODA", scale] = gobs - sobs
                for i, name in enumerate(m.MODELS, offset + 1):
                    pred = ga[level][:, i]
                    values[name, scale] = pred
                    if name in ("B", "D2"):
                        values[f"{name}-GODAS", scale] = pred - gobs
            for (quantity, scale), x in values.items():
                for state, value in zip(m.STATES, (*x, x[0] - x[1])):
                    reference.setdefault((quantity, scale, state), []).append(value)

        self.assertEqual(sizes[0], 2)
        self.assertGreater(sizes[1:].count(0), 0)
        self.assertGreater(sizes[1:].count(1), 0)
        actual = self.lookup(m.calculate(godas, soda, forecasts, draws=n, batch_size=7))
        actual_all = self.lookup(m.calculate(godas, soda, forecasts, draws=n, batch_size=n + 1))
        self.assertEqual(set(actual), set(reference))
        for key, expected in reference.items():
            row = actual[key]
            self.assertAlmostEqual(row["point"], expected[0])
            self.assertAlmostEqual(row["boot_p025"], np.percentile(expected[1:], 2.5))
            self.assertAlmostEqual(row["boot_p975"], np.percentile(expected[1:], 97.5))
            self.assertEqual(row["boot_n_valid"], len(expected) - 1)
            self.assertEqual(row["boot_no_common_cells"], sizes[1:].count(0))
            self.assertEqual(row["boot_common_cells_min"], min(sizes[1:]))
            self.assertEqual(row["boot_common_cells_max"], max(sizes[1:]))
            self.assertEqual(row["boot_common_cells_p50"], np.median(sizes[1:]))
            for field in ("point", "boot_p025", "boot_p975"):
                self.assertAlmostEqual(row[field], actual_all[key][field])

    def test_empty_and_nonfinite(self):
        godas, soda = self.archive(4), self.archive(5)
        forecasts = {name: godas[2] for name in m.MODELS}
        rows = m.calculate(godas, soda, forecasts, draws=4)
        for row in rows:
            self.assertIsNone(row["point"])
            self.assertIsNone(row["boot_p025"])
            self.assertIsNone(row["boot_p975"])
            self.assertEqual(row["boot_no_common_cells"], 4)
        godas[2][0, 0, 0] = np.nan  # reject even outside the lead band
        with self.assertRaises(ValueError):
            m.calculate(godas, soda, forecasts, draws=4)

    def test_output_exclusive_and_outside_old_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, previous, data_dir = (Path(tmp) / p for p in ("run", "old", "data"))
            for directory in (root, previous, data_dir):
                directory.mkdir()
            out = root / "asymmetry.csv"
            godas, soda = self.archive(34), self.archive(98)
            predictions = {name: godas[2] for name in m.MODELS}
            receipt = (predictions, godas[2], "D2", 5, godas[0], godas[1], {"sha256": "test"}, {})
            with (
                patch("ocean.train.configure_cpu"),
                patch("scripts.memory_directions.read_predictions", return_value=receipt) as read,
                patch.object(m, "load_soda", return_value=soda) as load,
                patch.object(m, "calculate", return_value=m.calculate(godas, soda, predictions, draws=2)),
            ):
                for directory in (previous, data_dir):
                    with self.assertRaises(ValueError):
                        m.run(root, previous, data_dir, directory / "asymmetry.csv")
                read.assert_not_called()
                m.run(root, previous, data_dir, out)
                read.assert_called_once_with(root, previous, False)
                load.assert_called_once_with(data_dir, receipt[-2])
                with out.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(rows[0]["point"], "")
                self.assertEqual(rows[0]["boot_no_common_cells"], "2")
                original = out.read_bytes()
                with self.assertRaises(ValueError):
                    m.run(root, previous, data_dir, out)
                self.assertEqual(out.read_bytes(), original)
                self.assertEqual(list(root.iterdir()), [out])

    def test_soda_verification_precedes_historical_proxy_extraction(self):
        from ocean import data, perturb, train

        data_dir = Path("mock-data")
        expected = {"receipt": "expected"}
        archive = SimpleNamespace(lat=object(), lon=object(), wet=object())
        issues = SimpleNamespace(origin=np.arange(1197), y=object())
        proxies = self.archive(98)
        masks = {"s0_weights": object(), "h_weights": object()}
        with (
            patch("scripts.memory_retention.verify_soda_files") as verify,
            patch.object(data, "load_archive", return_value=archive) as load,
            patch.object(train, "archive_digest", return_value={"receipt": "wrong"}) as digest,
            patch.object(data, "make_issues", return_value=issues) as make,
            patch.object(perturb, "build_spatial_masks", return_value=masks),
            patch.object(perturb, "compute_hydrographic_proxies", return_value=proxies[:2]) as prox,
            patch.object(data, "cube", return_value=proxies[2]),
        ):
            verify.side_effect = ValueError("raw receipt mismatch")
            with self.assertRaisesRegex(ValueError, "raw receipt mismatch"):
                m.load_soda(data_dir, expected)
            load.assert_not_called()
            verify.side_effect = None
            with self.assertRaisesRegex(ValueError, "SODA archive fingerprint differs"):
                m.load_soda(data_dir, expected)
            make.assert_not_called()
            digest.return_value = expected
            result = m.load_soda(data_dir, expected)
            verify.assert_called_with(data_dir, data)
            load.assert_called_with(data_dir, "SODA")
            make.assert_called_once_with(archive, 2, 100, 3)
            prox.assert_called_once_with(
                archive,
                issues,
                data.batch,
                data.cube,
                masks["s0_weights"],
                masks["h_weights"],
                batch_size=64,
            )
            self.assertTrue(all(a is b for a, b in zip(result, proxies)))


if __name__ == "__main__":
    unittest.main()
