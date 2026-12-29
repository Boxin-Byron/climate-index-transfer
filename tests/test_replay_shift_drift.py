"""Synthetic verification of the independent five-factor frozen R4 drift replay."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation import replay_shift_drift as review


NUMERIC = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch"))
if NUMERIC:
    import numpy as np
    import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return digest(path)


class Contract(unittest.TestCase):
    def test_registered_grid_and_transitions(self):
        self.assertEqual(review.ROWS, 2 * 3 * 7 * 13)
        self.assertEqual(review.SHAPES["pred"], (3, 5, 16, 103, 12, 22))
        self.assertEqual(review.SHAPES["truth"], (88, 12, 22))
        self.assertEqual(len(review.old.IDENTITIES), 3960)


@unittest.skipUnless(NUMERIC, "NumPy and Torch required")
class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        review.old.configure_environment()
        review.raw.configure_threads()

    def setUp(self):
        rng = np.random.RandomState(2026)
        lat = np.arange(-57.5, 60, 5)
        lon = np.arange(2.5, 360, 5)
        # Distinct channel supports are deliberate; the native dry cells remain zero.
        wet = rng.rand(1, 2, 24, 72) > 0.2
        self.source = SimpleNamespace(lat=lat, lon=lon, wet=wet)
        self.x = rng.normal(size=(88, 3, 2, 24, 72)).astype(np.float32)
        self.x[50:65] += 0.5
        self.x[65:] -= 0.25
        self.x *= wet[0]
        self.truth = np.arange(88, dtype=np.float64) / 16

    def test_area_weighted_maps_and_counterfactual_calendar(self):
        source = self.source
        maps = review.displacement(self.x[:50], self.x[50:65], source.wet, source.lat, source.lon)
        delta = self.x[50:65].astype(np.float64).mean(0) - self.x[:50].astype(np.float64).mean(0)
        np.testing.assert_allclose(maps.sum(0), delta, rtol=0, atol=1e-12)
        lat, lon = source.lat[:, None], source.lon[None, :]
        equator = (abs(lat) <= 5) & (lon >= 120) & (lon <= 280)
        flank = (abs(lat) > 5) & (abs(lat) <= 20) & (lon >= 120) & (lon <= 280)
        for frame in range(3):
            for ch in range(2):
                region = equator & source.wet[0, ch]
                w = np.broadcast_to(np.cos(np.deg2rad(lat)), region.shape)[region]
                expected = np.average(delta[frame, ch][region], weights=w)
                np.testing.assert_allclose(maps[0, frame, ch][region], expected)
                self.assertAlmostEqual(np.average(maps[1, frame, ch][region], weights=w), 0, places=12)
        self.assertFalse(np.any(maps[:2, ..., ~equator]))
        self.assertFalse(np.any(maps[2, ..., ~flank]))
        self.assertFalse(np.any(maps[3, ..., equator | flank]))

        worlds = review.scenarios(self.x, source)
        for actual, nominal in zip(
            review.endpoints(worlds), (self.x[:50], self.x[50:65], self.x[50:65], self.x[65:])
        ):
            np.testing.assert_array_equal(actual, nominal)
        for _, before, after, left, right in review.TRANSITIONS:
            early, late = self.x[before], self.x[after]
            for code in (0, 3, 6, 11, 15):
                first, second = worlds[code, left], worlds[code, right]
                np.testing.assert_allclose(
                    first.astype(float).mean(0), second.astype(float).mean(0), rtol=0, atol=1e-7
                )
                np.testing.assert_allclose(first[1] - first[0], early[1] - early[0], atol=1e-6)
                np.testing.assert_allclose(second[-1] - second[0], late[-1] - late[0], atol=1e-6)
                self.assertFalse(np.any(first[:, :, ~source.wet[0]] != 0))
                self.assertFalse(np.any(second[:, :, ~source.wet[0]] != 0))
        self.x[0, 0, 0, 0, 0] = 1
        source.wet[0, 0, 0, 0] = False
        masked_worlds = review.scenarios(self.x, source)
        self.assertFalse(np.any(masked_worlds[..., 0, 0, 0]))

    def test_permutation_allocation_with_interactions(self):
        values = []
        for mask in range(32):
            bits = [(mask >> i) & 1 for i in range(5)]
            values.append(
                9
                + np.dot(bits, [1, -2, 3, 4, -5])
                + 6 * bits[0] * bits[4]
                - 9 * bits[1] * bits[2] * bits[3]
            )
        expected = np.array([4, -5, 0, 1, -2])
        np.testing.assert_allclose(review.allocation(np.array(values)), expected, rtol=0, atol=1e-12)

    def test_table_means_and_absolute_seed_averaged_contributions(self):
        months = (np.arange(1, 13)[:, None] - np.arange(2, 24)) % 12 + 1
        pred = np.empty(review.SHAPES["pred"], np.float64)
        truth = np.broadcast_to(np.arange(88, dtype=np.float64)[:, None, None], review.SHAPES["truth"])
        for m in range(3):
            for j in range(5):
                swing = (j - 2) * 20
                for k in range(16):
                    bits = np.array([(k >> i) & 1 for i in range(4)])
                    a = np.dot(bits, [swing + 1, -2, 3, 4]) + m
                    pred[m, j, k, :50] = a
                    pred[m, j, k, 50:65] = a - 7
                    pred[m, j, k, 65:80] = 2 * a - 3
                    pred[m, j, k, 80:] = 2 * a + 2
        rows = review.tables(dict(pred=pred, truth=truth), months)
        self.assertEqual(len(rows), 546)
        first = rows[0]
        self.assertEqual(
            list(first),
            [
                "transition",
                "model",
                "band",
                "month",
                "n_cells",
                "before",
                "after",
                "forecast_change",
                "target_change",
                "bias_change",
                *review.FACTORS,
                *(name + "_abs" for name in review.FACTORS),
            ],
        )
        self.assertEqual(
            (first["transition"], first["model"], first["band"], first["month"], first["n_cells"]),
            ("early-middle", "A", "2-6", 0, 60),
        )
        self.assertEqual((rows[1]["month"], rows[1]["n_cells"]), (1, 5))
        self.assertEqual(
            (rows[-1]["transition"], rows[-1]["model"], rows[-1]["band"], rows[-1]["month"]),
            ("middle-late", "C", "19-23", 12),
        )
        for row in rows:
            coeff = [1, -2, 3, 4, -7] if row["transition"] == "early-middle" else [2, -4, 6, 8, 5]
            self.assertAlmostEqual(
                row["target_change"], 32.5 if row["transition"] == "early-middle" else 19
            )
            self.assertAlmostEqual(row["forecast_change"], sum(coeff))
            self.assertAlmostEqual(row["bias_change"], row["forecast_change"] - row["target_change"])
            for name, expected in zip(review.FACTORS, coeff):
                self.assertAlmostEqual(row[name], expected)
                self.assertAlmostEqual(row[name + "_abs"], abs(expected))

    def test_worker_uses_selected_r4_checkpoint_and_both_middle_endpoints(self):
        from ocean_geo.grid import compile_grid

        task = ("B", 6, 12, 42)
        tag = review.raw.identity(task)
        geom = compile_grid(torch.from_numpy(self.source.wet.copy()))
        inputs = review.scenarios(self.x, self.source)
        net = review.rank_inner.initial_networks(task)[4]
        initial = review.rank_inner.initial_digest(net)
        with torch.no_grad():
            net.readout.weight.normal_(0, 0.1)
            normal = []
            for batch in (self.x[:32], self.x[32:50], self.x[50:65], self.x[65:]):
                g = geom.take(torch.zeros(len(batch), dtype=torch.long))
                normal.extend(net(torch.from_numpy(batch), g).double().numpy())
        normal = np.array(normal)
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp)
            ph = "a" * 64
            context = SimpleNamespace(
                control={"protocol": ph},
                forecasts={},
                selection={"chosen": review.rank_inner.schedule(), "development": {}},
                previous=SimpleNamespace(frozen={tag: dict(pre_epoch=4, pre_sha256="b" * 64)}),
            )
            trained = reference / "r4" / "dev" / tag
            trained.mkdir(parents=True)
            torch.save(net.state_dict(), trained / "pre04.pt")
            (trained / "pre01.pt").write_bytes(b"unused checkpoint")
            forecast = np.zeros((2, 65), dtype=np.float32)
            forecast[1] = normal[:65]
            np.savez(
                trained / "inner.npz",
                truth=self.truth[:65].astype(np.float32),
                forecast=forecast,
                epoch_mse=np.zeros(4, dtype=np.float64),
            )
            artifacts = {name: digest(trained / name) for name in review.inner.FILES}
            fit = dict(
                id=tag,
                rank=4,
                protocol=ph,
                updates=368,
                params=review.inner.PARAMS["B"] + 64,
                initial=initial,
                initial_error=0.0,
                artifacts=artifacts,
            )
            context.selection["development"][f"r4/{tag}"] = record(trained / "done.json", fit)
            folder = reference / "outer" / tag
            folder.mkdir(parents=True)
            archive = {name: np.zeros(shape, np.float64) for name, shape in review.outer.ARRAYS.items()}
            archive["truth"] = self.truth[65:]
            archive["forecast"][1] = normal[65:]
            np.savez(folder / "predictions.npz", **archive)
            outer_doc = dict(
                id=tag,
                control=context.control,
                epoch=4,
                weights=["b" * 64, artifacts["pre04.pt"], "d" * 64],
                predictions=digest(folder / "predictions.npz"),
            )
            context.forecasts[tag] = record(folder / "done.json", outer_doc)
            ctx = SimpleNamespace(reference=reference, context=context, geometry=geom)
            token, measured, signed, weight, state, _, error = review.replay_task(
                ctx, task, inputs, self.truth
            )
            self.assertEqual(token, tag)
            self.assertEqual(weight, artifacts["pre04.pt"])
            self.assertTrue(review.raw.digest_ok(state))
            self.assertLessEqual(error, review.TOL)
            np.testing.assert_array_equal(signed, normal)
            self.assertGreater(np.std(measured), 0)
            measured[0, 65] += 0.1
            with patch.object(review, "predictions", return_value=measured):
                with self.assertRaisesRegex(ValueError, "normal R4 forecast differs"):
                    review.replay_task(ctx, task, inputs, self.truth)


if __name__ == "__main__":
    unittest.main()
