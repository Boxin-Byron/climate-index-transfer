"""Synthetic audit of the 132-cell uncertainty statistics and fixed-map decomposition."""

import importlib.util
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from validation import check_shift_uncertainty as review


NUMERIC = importlib.util.find_spec("numpy") is not None
if NUMERIC:
    import numpy as np
    from validation import check_shift_scores as scores


class Manifest(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(review.ROWS, 3 * 3 * (4 * 5 + 5))
        self.assertEqual(review.BLOCKS, (2, 3, 5))
        self.assertEqual(len(review.DRIFT_TICKET), 64)

    def test_uncertainty_manifest_and_csv_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "uncertainty.csv"
            path.write_bytes(b"test\n1\n")
            fake_scores = SimpleNamespace(
                SOURCE_FILES=(),
                replay=SimpleNamespace(hashes=lambda names: {name: "a" * 64 for name in names}),
            )
            digest = review.audit.hash_file(path)
            doc = dict(
                version=1,
                drift_review=review.DRIFT_TICKET,
                score_review="b" * 64,
                code=fake_scores.replay.hashes(review.sources(fake_scores)),
                files={path.name: digest},
                rows=225,
                draws=10000,
            )
            ticket = review.drift.old.write_seal(root, "uncertainty", doc)
            self.assertEqual(
                review.read_uncertainty(root, fake_scores, review.DRIFT_TICKET, "b" * 64),
                (doc, ticket, path.read_bytes()),
            )
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                review.read_uncertainty(root, fake_scores, review.DRIFT_TICKET, "c" * 64)
            path.write_bytes(b"test\n2\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                review.read_uncertainty(root, fake_scores, review.DRIFT_TICKET, "b" * 64)


@unittest.skipUnless(NUMERIC, "NumPy required")
class Resampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(283)
        truth = np.broadcast_to(rng.normal(size=(88, 12, 1)), (88, 12, 22)).copy()
        forecast = rng.normal(size=(3, 4, 5, 88, 12, 22)) + truth
        forecast[:, :, :, 65:, :, 11:] += np.arange(4)[None, :, None, None, None, None]
        pred = rng.normal(size=review.drift.SHAPES["pred"])
        pred[:, :, 0, 65:80] = forecast[:, 0, :, 50:65]
        pred[:, :, 15, 80:] = forecast[:, 0, :, 65:]
        cls.arrays = dict(truth=truth, forecast=forecast)
        cls.worlds = dict(truth=truth.copy(), pred=pred)
        cls.draws = 13
        cls.rows = review.tables(cls.arrays, cls.worlds, cls.draws)

    def brute(self, middle, late):
        """Direct averaging and closed combinatorial Shapley weights for one draw."""
        forecast = self.arrays["forecast"][..., 11:]
        truth = self.arrays["truth"][..., 11:]
        f = forecast[:, :, :, 65 + late].mean(axis=(2, 3)) - forecast[:, :, :, 50 + middle].mean(
            axis=(2, 3)
        )
        t = truth[65 + late].mean(axis=0) - truth[50 + middle].mean(axis=0)
        e = f - t
        bias = e.mean(axis=(2, 3))
        result = np.stack(
            (
                f.mean(axis=(2, 3)),
                np.full((3, 4), t.mean()),
                bias,
                np.sqrt((e**2).mean(axis=(2, 3))),
                bias - bias[:, :1],
            ),
            axis=2,
        ).reshape(3, 20)
        pred = self.worlds["pred"][..., 11:]
        game = np.concatenate(
            (
                pred[:, :, :, 65 + middle].mean(axis=(1, 3, 4, 5)),
                pred[:, :, :, 80 + late].mean(axis=(1, 3, 4, 5)),
            ),
            axis=1,
        )
        phi = np.zeros((3, 5))
        for i in range(5):
            for subset in range(32):
                if subset & (1 << i):
                    continue
                n = subset.bit_count()
                weight = math.factorial(n) * math.factorial(4 - n) / math.factorial(5)
                phi[:, i] += weight * (game[:, subset | (1 << i)] - game[:, subset])
        np.testing.assert_allclose(phi.sum(axis=1), result[:, 0], rtol=0, atol=1e-13)
        return np.concatenate((result, phi), axis=1)

    def test_rows_and_all_metrics_against_scalar_resampling(self):
        self.assertEqual(len(self.rows), 225)
        point = self.brute(np.arange(15), np.arange(23))
        limits = {}
        for block in review.BLOCKS:
            m = scores.block_indices(self.draws, block, 15, 20261230)
            l = scores.block_indices(self.draws, block, 23, 20261228)
            limits[block] = np.quantile([self.brute(a, b) for a, b in zip(m, l)], (0.025, 0.975), axis=0)
        keys = []
        for model in scores.MODELS:
            for arm in scores.ARMS:
                for block in review.BLOCKS:
                    metrics = review.METRICS + (review.DRIFT_METRICS if arm == "R" else ())
                    keys.extend((model, arm, block, metric) for metric in metrics)
        self.assertEqual(
            [tuple(row[k] for k in ("model", "arm", "block", "metric")) for row in self.rows], keys
        )
        for row in self.rows:
            m, a = scores.MODELS.index(row["model"]), scores.ARMS.index(row["arm"])
            name = row["metric"]
            i = (
                (a * 5 + review.METRICS.index(name))
                if name in review.METRICS
                else (20 + review.DRIFT_METRICS.index(name))
            )
            self.assertAlmostEqual(row["value"], point[m, i])
            lo, hi = limits[row["block"]][:, m, i]
            self.assertAlmostEqual(row["lo"], lo)
            self.assertAlmostEqual(row["hi"], hi)

    def test_tampered_drift_endpoint_rejected(self):
        fields = review.annual_fields(self.arrays, self.worlds)
        corrupted = fields[2].copy()
        corrupted[15:, :, -1] += 0.01
        with self.assertRaisesRegex(ValueError, "allocation does not close"):
            review.measure((*fields[:2], corrupted), np.arange(15)[None], np.arange(23)[None])


if __name__ == "__main__":
    unittest.main()
