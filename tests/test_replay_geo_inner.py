"""Synthetic independent replay checks; no experiment sources or results are opened."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from validation import replay_geo_inner as replay


NUMPY = importlib.util.find_spec("numpy") is not None
TORCH = importlib.util.find_spec("torch") is not None
SCIPY = importlib.util.find_spec("scipy") is not None
if NUMPY:
    import numpy as np


class Ordering(unittest.TestCase):
    def test_receipt_seal_authenticates_deserialized_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"version": 1}'
            sha = hashlib.sha256(payload).hexdigest()
            (root / "selection.json").write_bytes(payload)
            (root / "selection.sha256").write_text(sha + "\n", encoding="ascii")
            self.assertEqual(replay.seal(root, "selection"), ({"version": 1}, sha))
            (root / "selection.json").write_bytes(b'{"version": 2}')
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                replay.seal(root, "selection")

    def test_experiment_universe(self):
        self.assertEqual(len(replay.TASKS), 3960)
        self.assertEqual(len(set(map(replay.raw_audit.identity, replay.TASKS))), 3960)
        self.assertEqual(tuple(l for a, b in replay.BANDS for l in range(a, b + 1)), replay.LEADS)

    def test_review_is_sealed_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = dict(
                version=1,
                protocol_sha256="a" * 64,
                selection_sha256="b" * 64,
                checker_sha256="c" * 64,
                states=7920,
                rows=36,
                learning=12,
                max_abs=1e-6,
            )
            sha = replay.publish_review(root, doc)
            self.assertEqual(replay.seal(root, "inner_review"), (doc, sha))
            (root / "inner_review.sha256").unlink()
            self.assertEqual(replay.publish_review(root, doc), sha)
            with self.assertRaisesRegex(ValueError, "conflicting existing review"):
                replay.publish_review(root, dict(doc, max_abs=2e-6))
            self.assertEqual(replay.seal(root, "inner_review"), (doc, sha))
            self.assertEqual({p.name for p in root.iterdir()}, {"inner_review.json", "inner_review.sha256"})


@unittest.skipUnless(NUMPY, "NumPy required")
class Numeric(unittest.TestCase):
    def test_calendar_and_raw_inner_boundary(self):
        fit, val = set(), set()
        for l in replay.LEADS:
            for s in replay.SEASONS:
                rows, months = replay.calendar(l, s)
                np.testing.assert_array_equal(rows, np.r_[2:52, 57:72])
                fit.update(months[:50].ravel())
                val.update(months[50:].ravel())
        self.assertEqual(fit, set(range(24, 647)))
        self.assertEqual(val, set(range(684, 887)))
        self.assertLess(24 + 12 * 51 + 11 + 2, min(val))
        fields = np.broadcast_to(
            np.arange(888, dtype=np.float32)[None, :, None, None, None], (1, 888, 2, 24, 72)
        )
        labels = np.arange(72 * 12, dtype=np.float32).reshape(1, 72, 12)
        x, y = replay.cell_inputs(SimpleNamespace(fields=fields, labels=labels), 23, 1)
        np.testing.assert_equal(x[0, :, 0, 0, 0], [24, 25, 26])
        np.testing.assert_equal(x[50, :, 0, 0, 0], [684, 685, 686])
        np.testing.assert_equal(y, labels[0, np.r_[2:52, 57:72], 0])
        with self.assertRaisesRegex(ValueError, "inner prefix"):
            replay.cell_inputs(SimpleNamespace(fields=fields, labels=np.zeros((1, 100, 12))), 23, 1)

    def test_augmented_ridge_and_no_validation_leakage(self):
        rng = np.random.default_rng(1)
        features = rng.normal(size=(65, 16))
        features[:, 15] = 7.0
        features[:50, 14] = np.arange(50) * 1e-9
        features[50:, 14] = 500
        base = rng.normal(size=65)
        truth = base + 2
        center, scale, coefficient, adjusted = replay.ridge(features, base, truth)
        np.testing.assert_allclose(coefficient, np.r_[np.zeros(16), 1], atol=1e-12)
        np.testing.assert_allclose(adjusted, base + 1, atol=1e-12)
        self.assertLess(scale[14], 1e-6)
        self.assertEqual(center[15], 7)
        truth[50:] = -900
        other = features.copy()
        other[50:] = 1e6
        updated = replay.ridge(other, base, truth)
        for i, first in enumerate((center, scale, coefficient)):
            np.testing.assert_array_equal(first, updated[i])

    def test_bootstrap_and_cell_first_rmse(self):
        counts = replay.bootstrap_counts(140)
        starts = np.random.default_rng(20261228).integers(0, 15, (140, 5))
        indexes = ((starts[..., None] + np.arange(3)) % 15).reshape(140, 15)
        np.testing.assert_equal(counts.sum(axis=1), 15)
        for i, draw in enumerate(indexes):
            np.testing.assert_equal(counts[i], np.bincount(draw, minlength=15))
        truth = np.broadcast_to(np.arange(65)[:, None], (65, 12)).astype(float)
        base = np.broadcast_to(truth.T[None, None, None, :, None, :], (2, 2, 5, 12, 22, 65)).copy()
        base[0, 0] += np.arange(-2, 3)[:, None, None, None]
        base[0, 1, ..., 50:] += np.arange(15) / 15
        base[1, 0, ..., 50:] += 2
        base[1, 1, ..., 50:] += 3
        rows, chosen = replay.band_candidates(base, truth, (2, 6), counts)
        self.assertEqual(chosen, {"pre_epoch": 1, "mode": "source"})
        self.assertEqual(rows[1, "source"]["rmse"], 0)
        self.assertAlmostEqual(rows[1, "source"]["mean_seed_rmse"], 1.2)
        self.assertAlmostEqual(rows[1, "source"]["r"], 1)
        self.assertAlmostEqual(
            rows[1, "ridge"]["paired_se"],
            np.std(np.sqrt(((np.arange(15) / 15)[indexes] ** 2).mean(1)), ddof=1),
        )
        self.assertEqual(rows[1, "ridge"]["n_cells"], 60)

    def test_tolerance_and_undefined_metrics(self):
        truth = np.full((65, 12), 0.1)
        archived = np.full((2, 2, 5, 12, 22, 65), 3.1)
        archived[0, 0] = 1.1 + 5e-13
        archived[1, 1] = 1.1
        rows, chosen = replay.band_candidates(archived, truth, (13, 23), replay.bootstrap_counts(140))
        source = rows[1, "source"]
        self.assertEqual(source["r"], "")
        self.assertEqual(source["sd_ratio"], "")
        self.assertEqual(source["eligible"], 1)
        self.assertEqual(rows[4, "ridge"]["minimum"], 1)
        self.assertEqual(chosen, {"pre_epoch": 1, "mode": "source"})
        changing = np.broadcast_to(np.arange(65)[:, None], (65, 12)).astype(float)
        rows, _ = replay.band_candidates(archived, changing, (13, 23), replay.bootstrap_counts(140))
        self.assertEqual(rows[1, "source"]["r"], "")
        self.assertEqual(rows[1, "source"]["sd_ratio"], 0)

    def test_signed_cell_exact_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = "A", 2, 1, 42
            identity = replay.raw_audit.identity(task)
            folder = root / "dev" / identity
            folder.mkdir(parents=True)
            arrays = {key: np.zeros(shape, np.float64) for key, shape in replay.SHAPES.items()}
            np.savez(folder / "inner.npz", **arrays)
            for name in ("pre01.pt", "pre04.pt"):
                (folder / name).write_bytes(name.encode())
            artifacts = {
                name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in replay.FILES
            }
            ph = "a" * 64
            done = dict(
                id=identity,
                stage="develop",
                protocol=ph,
                params=3057,
                n_pre=2919,
                n_fit=50,
                n_val=15,
                updates=368,
                elapsed=0.1,
                artifacts=artifacts,
            )
            payload = json.dumps(done).encode()
            sha = hashlib.sha256(payload).hexdigest()
            (folder / "done.json").write_bytes(payload)
            _, _, actual = replay.receipt(root, task, ph, sha)
            self.assertEqual(set(actual), set(arrays))
            (folder / "inner.npz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                replay.receipt(root, task, ph, sha)


@unittest.skipUnless(NUMPY and TORCH, "NumPy and Torch required")
class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replay.raw_audit.configure_threads()

    def test_replay_all_architectures_and_tampering(self):
        import torch
        from ocean_geo.grid import compile_grid
        from ocean_geo.models import build

        rng = np.random.default_rng(13)
        x = rng.normal(size=(65, 3, 2, 24, 72)).astype(np.float32)
        y = rng.normal(size=65)
        geometry = compile_grid(torch.ones((1, 2, 24, 72), dtype=torch.bool))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in replay.MODELS:
                net = build(name)
                path = tmp / f"{name}.pt"
                torch.save(net.state_dict(), path)
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                network, digest = replay.load_network(path, sha, name)
                other = tmp / f"{name}_duplicate.pt"
                torch.save(net.state_dict(), other, _use_new_zipfile_serialization=False)
                _, duplicate = replay.load_network(
                    other, hashlib.sha256(other.read_bytes()).hexdigest(), name
                )
                self.assertEqual(digest, duplicate)
                pred, features = replay.predict(network, x, geometry)
                center, scale, theta, adjusted = replay.ridge(features, pred, y)
                arrays = {k: np.zeros(shape, dtype=np.float64) for k, shape in replay.SHAPES.items()}
                arrays["base"][0], arrays["features"][0] = pred, features
                arrays["theta"][0], arrays["center"][0], arrays["scale"][0] = theta, center, scale
                arrays["fit_pred"][0] = np.stack((pred[:50], adjusted[:50]))
                arrays["pred"][0] = np.stack((pred[50:], adjusted[50:]))
                self.assertLess(replay.check_candidate(arrays, 0, pred, features, y), 1e-10)
                with self.assertRaisesRegex(ValueError, "source forecast differs"):
                    replay.check_candidate(arrays, 0, pred + 0.001, features, y)
                arrays["theta"][0, -1] += 0.1
                with self.assertRaisesRegex(ValueError, "ridge theta differs"):
                    replay.check_candidate(arrays, 0, pred, features, y)


@unittest.skipUnless(NUMPY and SCIPY, "NumPy and SciPy required")
class Source(unittest.TestCase):
    def test_raw_netcdf_member_reconstruction(self):
        from scipy.io import netcdf_file

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            input_file, label_file = replay.raw_audit.RAW["SODA"]
            with netcdf_file(str(tmp / input_file), "w") as nc:
                for name, values in (
                    ("lev", np.arange(1, 37)),
                    ("lat", np.arange(-55, 65, 5)),
                    ("lon", np.arange(0, 360, 5)),
                ):
                    nc.createDimension(name, len(values))
                    nc.createVariable(name, "f", (name,))[:] = values
                nc.createDimension("row", 100)
                timeline = (np.arange(100)[:, None] * 12 + np.arange(36)[None, :]).astype(np.float32) / 100
                sample = np.broadcast_to(timeline[..., None, None], (100, 36, 24, 72)).copy()
                sample[..., 0, 0] = 0
                for name, sign in (("sst", 1), ("t300", -1)):
                    nc.createVariable(name, "f", ("row", "lev", "lat", "lon"))[:] = sign * sample
            with netcdf_file(str(tmp / label_file), "w") as nc:
                nc.createDimension("row", 100)
                nc.createDimension("lev", 12)
                nc.createVariable("lev", "f", ("lev",))[:] = np.arange(1, 13)
                nc.createVariable("pr", "f", ("row", "lev"))[:] = np.arange(1200).reshape(100, 12) / 100
            a = replay.load_source(tmp, "SODA")
            np.testing.assert_array_equal(a.fields[0, :, 0, 1, 1], np.arange(1224, dtype=np.float32) / 100)
            np.testing.assert_array_equal(a.fields[0, :, 1, 1, 1], -np.arange(1224, dtype=np.float32) / 100)
            self.assertEqual(a.wet[0, 0, 0, 0], False)
            self.assertEqual(a.wet[0, 1, 1, 1], True)
            self.assertAlmostEqual(a.labels[0, 71, 11], 8.63, places=5)


if __name__ == "__main__":
    unittest.main()
