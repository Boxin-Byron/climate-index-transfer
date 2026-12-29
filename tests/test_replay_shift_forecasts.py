import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation import replay_shift_forecasts as replay

try:
    import numpy as np
except ImportError:
    np = None


class PartitionTests(unittest.TestCase):
    def test_four_disjoint_partitions_cover_every_cell(self):
        seen = set()
        counts = {"main": 0, "members": 0}
        for part in range(4):
            cells = {
                group + "/" + replay.raw.identity(task)
                for job in replay.old.jobs_for(part, 4)
                for group, task in replay.job_cells(job)
            }
            self.assertFalse(seen & cells)
            for group in counts:
                counts[group] += sum(k.startswith(group + "/") for k in cells)
            seen.update(cells)
        self.assertEqual(seen, replay.fit.index_keys())
        self.assertEqual(counts, {"main": 3960, "members": 1080})
        self.assertEqual(
            [replay.frozen_epoch((m, l, 1, 42)) for m, l in (("A", 2), ("B", 2), ("C", 6), ("C", 7))],
            [1, 4, 4, 1],
        )


@unittest.skipIf(np is None, "NumPy required")
class ForecastTests(unittest.TestCase):
    def setUp(self):
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        wet[0, :, 11, 25] = False
        self.source = SimpleNamespace(lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5), wet=wet)

    def test_native_decomposition_and_exchange(self):
        x = np.random.default_rng(1).normal(size=(88, 3, 2, 24, 72)).astype(np.float32)
        x[..., ~self.source.wet[0]] = 0
        m, d = replay.split(x, self.source)
        np.testing.assert_allclose(m + d, x, atol=3e-7)
        lat = self.source.lat[:, None]
        lon = self.source.lon[None, :]
        support = self.source.wet[0] & (abs(lat) <= 5) & (lon >= 120) & (lon <= 280)
        self.assertFalse(m[..., ~support].any())
        weighted = (d.astype(float) * np.cos(np.deg2rad(lat)) * support).sum((-2, -1))
        np.testing.assert_allclose(weighted, 0.0, atol=2e-5)

        changed = replay.exchange(x, self.source)
        self.assertEqual(changed.shape, (3, 38, 3, 2, 24, 72))
        pacific = (lon >= 120) & (lon <= 280)
        protect = (abs(lat) <= 5) & pacific
        flanks = (abs(lat) > 5) & (abs(lat) <= 20) & pacific
        outside = ~(protect | flanks)
        for values, mask in zip(changed, (~protect, flanks, outside)):
            np.testing.assert_array_equal(values[..., ~mask], x[50:, ..., ~mask])
            np.testing.assert_array_equal(
                values[..., ~self.source.wet[0]], x[50:, ..., ~self.source.wet[0]]
            )
            np.testing.assert_allclose(values[0] - x[50], -(values[15] - x[65]), atol=3e-7)
            self.assertTrue(np.any(values != x[50:]))
        np.testing.assert_array_equal(changed[0, ..., flanks], changed[1, ..., flanks])
        np.testing.assert_array_equal(changed[0, ..., outside], changed[2, ..., outside])

        x.fill(0)
        x[65:] = self.source.wet[0]
        combined, _, _ = replay.exchange(x, self.source)
        equiv_lat = self.source.lat.tolist()
        equiv_lon = self.source.lon.tolist()
        for a, b, expected in [(5, 200, 0), (10, 200, 0.5), (15, 200, 1), (0, 115, 0.5), (0, 110, 1)]:
            self.assertEqual(combined[0, 0, 0, equiv_lat.index(a), equiv_lon.index(b)], expected)

    def test_all_permutation_directions_with_nonlinear_base(self):
        x = np.random.default_rng(2).normal(size=(88, 3, 2, 24, 72)).astype(np.float32)
        x[..., ~self.source.wet[0]] = 0
        m, d = replay.split(x, self.source)
        weight = np.random.default_rng(3).normal(size=x.shape[1:])

        def base(values):
            return np.sum(values.astype(float) ** 2 * weight, axis=(1, 2, 3, 4)) + 1.5

        def forecast(_net, values, _geom, separate, members=None):
            if not separate:
                return base(values)
            mean, rest = replay.split(values, self.source)
            return base(mean) + base(rest) - 1.5

        with patch.object(replay, "predict", forecast):
            proxies = replay.old.geographic_proxies(self.source)
            for arm in ("R", "SP"):
                pred = replay.diagnostics(None, arm, x, None, self.source, proxies)
                self.assertEqual(pred["null"], 1.5)
                self.assertEqual(pred["exchange"].shape, (3, 38))
                expected_exchange = np.stack(
                    [
                        forecast(None, values, None, arm == "SP")
                        for values in replay.exchange(x, self.source)
                    ]
                )
                np.testing.assert_array_equal(pred["exchange"], expected_exchange)
                for j, shift in enumerate((5, -5, 11, -11)):
                    if arm == "R":
                        expected = (
                            base(np.roll(m[65:], shift, axis=0) + d[65:]),
                            base(m[65:] + np.roll(d[65:], shift, axis=0)),
                        )
                    else:
                        expected = (
                            np.roll(base(m[65:]), shift) + base(d[65:]) - 1.5,
                            base(m[65:]) + np.roll(base(d[65:]), shift) - 1.5,
                        )
                    np.testing.assert_allclose(pred["permutation"][:, j], expected, atol=1e-7)

    def test_forecast_archive_and_frozen_receipt_authentication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            task = ("B", 2, 1, 42)
            tag = replay.raw.identity(task)
            ident = "main/" + tag
            folder = root / "outputs" / ident
            folder.mkdir(parents=True)
            payload = {
                name: np.zeros(shape, dtype=np.float64) for name, shape in replay.SHAPES["main"].items()
            }
            np.savez(folder / "pred.npz", **payload)
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            receipt = dict(
                id=tag,
                group="main",
                control={"design": "test"},
                fit="a" * 64,
                pred=digest(folder / "pred.npz"),
            )
            sha = replay.old.write_seal(folder, "done", receipt)
            (folder / "done.sha256").unlink()
            context = SimpleNamespace(
                index={ident: sha}, selection={"index": {ident: "a" * 64}}, control=receipt["control"]
            )
            saved, found = replay.read_forecast(root, "main", task, context)
            self.assertEqual(saved, receipt)
            self.assertEqual(replay.compare(found, payload), 0.0)
            with (folder / "pred.npz").open("ab") as handle:
                handle.write(b"bad")
            with self.assertRaises(ValueError):
                replay.read_forecast(root, "main", task, context)

    def test_old_r4_controls_check_each_field(self):
        saved = {name: np.zeros(shape, dtype=np.float64) for name, shape in replay.SHAPES["main"].items()}
        prior_inner = dict(truth=np.zeros(65), forecast=np.zeros((2, 65)))
        prior_outer = dict(
            truth=np.zeros(23),
            forecast=np.zeros((3, 23)),
            thermal=np.zeros((3, 6, 23)),
            persistence=np.zeros(23),
        )
        records = prior_inner, prior_outer
        self.assertEqual(replay.compare_reference(saved, records, 4), 0.0)
        for key, ix in (
            ("truth", (87,)),
            ("inner", (0, 0, 0)),
            ("thermal", (0, 3, 0)),
            ("forecast", (0, 87)),
            ("forecast", (0, 0)),
            ("persistence", (0,)),
        ):
            with self.subTest(key=key, ix=ix):
                saved[key][ix] = 2e-5
                with self.assertRaises(ValueError):
                    replay.compare_reference(saved, records, 4)
                saved[key][ix] = 0.0


if __name__ == "__main__":
    unittest.main()
