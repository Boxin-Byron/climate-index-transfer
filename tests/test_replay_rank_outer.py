"""Synthetic-only independent outer replay tests for all three ranks."""

import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from validation import replay_rank_outer as review


NUMERIC = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch"))
if NUMERIC:
    import numpy as np
    import torch


class Contract(unittest.TestCase):
    def test_coverage_and_shapes(self):
        self.assertEqual(len(review.old.TASKS), 3960)
        self.assertEqual(len(review.old.TASKS) * len(review.RANKS), 11880)
        self.assertEqual(review.ARRAYS["interventions"], (3, 8, 4, 23))
        self.assertEqual(review.ARRAYS["thermal_cut"], (3, 6, 23))

    def test_matched_receipt_schedule_and_reference_digest(self):
        task = ("B", 6, 12, 42)
        tag = review.raw.identity(task)
        control = {"protocol": "b" * 64}
        weights = ["1" * 64, "2" * 64, "3" * 64]
        prior = SimpleNamespace(frozen={tag: dict(pre_epoch=4, pre_sha256=weights[0])})
        context = SimpleNamespace(
            forecasts={},
            previous=prior,
            control=control,
            selection={"chosen": review.rank_inner.schedule()},
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "outer" / tag
            folder.mkdir(parents=True)
            (folder / "predictions.npz").write_bytes(b"archive")
            rec = dict(id=tag, epoch=4, control=control, weights=weights.copy(), predictions="a" * 64)

            def save():
                payload = json.dumps(rec).encode()
                (folder / "done.json").write_bytes(payload)
                context.forecasts[tag] = hashlib.sha256(payload).hexdigest()

            save()
            self.assertEqual(review.receipt(root, context, task)[2], rec)
            rec["epoch"] = 1
            save()
            with self.assertRaisesRegex(ValueError, "receipt binding"):
                review.receipt(root, context, task)
            rec["epoch"] = 4
            rec["weights"][0] = "4" * 64
            save()
            with self.assertRaisesRegex(ValueError, "rank-two checkpoint"):
                review.receipt(root, context, task)


@unittest.skipUnless(NUMERIC, "NumPy and Torch required")
class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        review.raw.configure_threads()

    def setUp(self):
        from ocean_geo.grid import compile_grid

        rng = np.random.RandomState(31)
        mask = rng.rand(1, 2, 24, 72) > 0.2
        self.source = SimpleNamespace(wet=mask, lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5))
        self.geometry = compile_grid(torch.from_numpy(mask))
        self.inputs = [rng.normal(size=(n, 3, 2, 24, 72)).astype(np.float32) for n in (70, 23)]
        self.truth = np.arange(23, dtype=np.float64) / 23
        self.weight, self.thermal = review.proxies(self.source)
        self.spatial = review.spatial_operator(self.geometry, self.thermal[-1])

    def test_replay_rank_probes_and_detect_tampering(self):
        from ocean_cell.training import CellKey
        from ocean_rank.model import expanded
        from ocean_rank.probes import measure, patterns

        xfit, xval = self.inputs
        prod_patterns = patterns(self.source)

        def samples(x):
            return SimpleNamespace(
                x=torch.from_numpy(x),
                member=np.zeros(len(x), dtype=np.int64),
                wet=self.geometry.wet.expand(len(x), -1, -1, -1),
            )

        # Production measure expects len() on its sample objects.
        class Samples(SimpleNamespace):
            def __len__(self):
                return len(self.x)

        outputs, saved = [], []
        for rank in review.RANKS:
            model = expanded(CellKey("B", 13, 12, 42), rank).eval()
            with torch.no_grad():
                model.readout.weight.normal_(0, 0.1)
            archived = measure(
                model,
                Samples(**vars(samples(xfit))),
                Samples(**vars(samples(xval))),
                self.geometry,
                prod_patterns,
            )
            replay = review.replay_net(model, rank, xfit, xval, self.geometry, self.thermal, self.spatial)
            outputs.append(replay)
            saved.append(archived)
            if rank > 2:
                self.assertGreater(replay["singular"][2], 1e-4)
        persistence = np.sum(xval[:, -1, 0] * self.weight, axis=(1, 2))
        archive = dict(
            truth=self.truth.copy(),
            persistence=persistence.copy(),
            **{k: np.stack([v[k] for v in saved]) for k in review.SHAPES},
        )
        errors, relative = review.compare(archive, outputs, self.truth, persistence)
        self.assertLessEqual(max(errors.values()), review.old.TOL)
        self.assertLessEqual(relative, review.old.PROJECTION_REL_TOL)
        for field, offset in (
            ("forecast", (1, 0)),
            ("interventions", (0, 7, 3, 22)),
            ("thermal_cut", (2, 5, 22)),
            ("projection_ss", (2, 1, 1)),
            ("checks", (2, 1)),
            ("singular", (2, 0)),
        ):
            with self.subTest(field=field):
                bad = dict(archive)
                bad[field] = archive[field].copy()
                bad[field][offset] += 1e-6 if field == "singular" else 1.0
                with self.assertRaises(ValueError):
                    review.compare(bad, outputs, self.truth, persistence)

    def test_spatial_contrast_cannot_be_zero_or_leak(self):
        self.assertGreater(np.linalg.norm(self.spatial[1]), 1.0)
        self.assertLess(np.max(np.abs(self.spatial[2])), 1e-6)
        with self.assertRaisesRegex(ValueError, "vanished"):
            review.spatial_operator(self.geometry, np.zeros_like(self.thermal[-1]))
        invalid = self.thermal[-1].copy()
        invalid[~self.source.wet[0].all(0)] = 1.0
        with self.assertRaisesRegex(ValueError, "outside common wet"):
            review.spatial_operator(self.geometry, invalid)

    def test_published_rank_two_replay_and_calendar(self):
        from ocean_geo.models import build

        review.check_calendar()
        net = build("A").eval()
        xfit, xval = self.inputs
        fit_truth = np.arange(70, dtype=np.float64)
        fit, val = review.old.replay_cell(
            net, xfit, fit_truth, xval, self.truth, self.geometry, (self.weight, self.thermal[:2]), "source"
        )
        errors, relative = review.old.compare(fit, val, fit, val, "source")
        self.assertEqual(max(errors.values()), 0.0)
        self.assertEqual(relative, 0.0)
        result = review.replay_net(net, 2, xfit, xval, self.geometry, self.thermal, self.spatial, prior=val)
        for key in ("forecast", "interventions", "projection_ss"):
            np.testing.assert_allclose(result[key], val[key], rtol=0, atol=review.old.TOL)
        np.testing.assert_allclose(result["thermal"][:4], val["thermal"], rtol=0, atol=review.old.TOL)


if __name__ == "__main__":
    unittest.main()
