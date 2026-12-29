"""Synthetic four-response replay and independently computed mean-bias accounting."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation import check_rank_offsets as review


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
    def test_registered_counts(self):
        self.assertEqual(review.ROWS, 3 * 3 * 3 * 4 * 13)
        self.assertEqual(review.SHAPES["pred"], (3, 3, 5, 4, 88, 12, 22))


@unittest.skipUnless(NUMERIC, "NumPy and Torch required")
class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        review.raw.configure_threads()

    def setUp(self):
        from ocean_geo.grid import compile_grid

        rng = np.random.RandomState(42)
        self.mask = rng.rand(1, 2, 24, 72) > 0.25
        self.geometry = compile_grid(torch.from_numpy(self.mask))
        self.x = rng.normal(size=(88, 3, 2, 24, 72)).astype(np.float32)
        self.truth = np.arange(88, dtype=np.float64) / 8

    def test_replay_four_responses_same_wet_mask(self):
        from ocean_rank.offsets import response

        for model, rank in zip(review.MODELS, review.WIDTHS):
            net = review.rank_inner.initial_networks((model, 13, 12, 42))[rank]
            with torch.no_grad():
                net.readout.weight.normal_(0, 0.1)
            actual, bias = review.predictions(net, self.x, self.geometry)
            expected = response(net, torch.from_numpy(self.x), self.geometry)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
            self.assertEqual(bias, net.readout.bias.item())
            self.assertLessEqual(np.ptp(actual[0]), review.TOL)
            self.assertGreater(np.std(actual[3]), 0)

    def test_table_order_period_cells_and_exact_cost_identity(self):
        from ocean_rank.offsets import tables as production_tables
        from ocean_geo.report import csv_bytes
        from validation.check_geo_scores import check_table

        rng = np.random.RandomState(84)
        pred = rng.normal(size=review.SHAPES["pred"])
        pred[:, :, :, 0] = pred[:, :, :, 0, :1]
        arrays = dict(
            pred=pred,
            intercept=rng.normal(size=review.SHAPES["intercept"]),
            truth=np.broadcast_to(rng.normal(size=(88, 12, 1)), review.SHAPES["truth"]),
        )
        months = (np.arange(1, 13)[:, None] - np.arange(2, 24)) % 12 + 1
        rows = review.tables(arrays, months)
        check_table(csv_bytes(production_tables(arrays)), rows, "synthetic offsets")
        self.assertEqual(len(rows), 1404)
        self.assertEqual(rows[0]["n_cells"], 264)
        self.assertEqual(rows[1]["n_cells"], 22)
        self.assertEqual(rows[-1]["period"], "1950-1972")
        self.assertTrue(
            all(
                row["delta_bias2"] == row["null_cost"] == row["sst_cost"] == row["t300_cost"] == 0
                for row in rows
                if row["width"] == 2
            )
        )
        for row in rows:
            self.assertAlmostEqual(
                row["delta_bias2"], row["null_cost"] + row["sst_cost"] + row["t300_cost"], places=12
            )
        pred[0, 0, 0, 0, -1, 0, 0] += 1.0
        with self.assertRaisesRegex(ValueError, "invalid targets or null offsets"):
            review.tables(arrays, months)

    def test_worker_authenticates_locked_inner_and_outer_forecasts(self):
        task = ("C", 6, 12, 42)
        tag = review.raw.identity(task)
        with tempfile.TemporaryDirectory() as tmp:
            root, previous = (Path(tmp) / name for name in ("new", "old"))
            ph = "a" * 64
            context = SimpleNamespace(
                control={"protocol": ph},
                forecasts={},
                selection={"chosen": review.rank_inner.schedule(), "development": {}},
                previous=SimpleNamespace(frozen={}),
            )
            networks = review.rank_inner.initial_networks(task)
            weights, expected, bias = [], [], []
            for rank in review.WIDTHS:
                net = networks[rank]
                initial = review.rank_inner.initial_digest(net)
                with torch.no_grad():
                    net.readout.weight.normal_(0, 0.2)
                value, intercept = review.predictions(net, self.x, self.geometry)
                expected.append(value)
                bias.append(intercept)
                home = previous if rank == 2 else root / f"r{rank}"
                folder = home / "dev" / tag
                folder.mkdir(parents=True)
                torch.save(net.state_dict(), folder / "pre04.pt")
                (folder / "pre01.pt").write_bytes(b"unused")
                if rank == 2:
                    arrays = {
                        name: np.zeros(shape, np.float64) for name, shape in review.inner.SHAPES.items()
                    }
                    arrays["truth"] = self.truth[:65]
                    arrays["base"][1] = value[3, :65]
                    rec = dict(
                        id=tag,
                        stage="develop",
                        protocol=review.rank_inner.BASELINE["protocol"],
                        params=review.inner.PARAMS[task[0]],
                        n_pre=2919,
                        n_fit=50,
                        n_val=15,
                        updates=368,
                        elapsed=1.0,
                    )
                else:
                    arrays = dict(
                        truth=self.truth[:65].astype(np.float32),
                        forecast=np.zeros((2, 65), np.float32),
                        epoch_mse=np.zeros(4, np.float64),
                    )
                    arrays["forecast"][1] = value[3, :65]
                    rec = dict(
                        id=tag,
                        rank=rank,
                        protocol=ph,
                        updates=368,
                        initial=initial,
                        initial_error=0.0,
                        params=review.inner.PARAMS[task[0]] + 32 * (rank - 2),
                    )
                np.savez(folder / "inner.npz", **arrays)
                rec["artifacts"] = {name: digest(folder / name) for name in review.inner.FILES}
                sha = record(folder / "done.json", rec)
                weights.append(rec["artifacts"]["pre04.pt"])
                if rank == 2:
                    context.previous.frozen[tag] = dict(origin=sha, pre_epoch=4, pre_sha256=weights[0])
                else:
                    context.selection["development"][f"r{rank}/{tag}"] = sha
            folder = root / "outer" / tag
            folder.mkdir(parents=True)
            archive = {name: np.zeros(shape, np.float64) for name, shape in review.outer.ARRAYS.items()}
            archive.update(truth=self.truth[65:], forecast=np.stack(expected)[:, 3, 65:])

            def save():
                np.savez(folder / "predictions.npz", **archive)
                outer_rec = dict(
                    id=tag,
                    control=context.control,
                    epoch=4,
                    weights=weights,
                    predictions=digest(folder / "predictions.npz"),
                )
                context.forecasts[tag] = record(folder / "done.json", outer_rec)

            save()
            ctx = SimpleNamespace(root=root, previous=previous, context=context, geometry=self.geometry)
            _, measured, intercept, reference, _, states, _, error = review.replay_task(
                ctx, task, self.x, self.truth
            )
            np.testing.assert_array_equal(measured, np.stack(expected))
            np.testing.assert_array_equal(intercept, bias)
            np.testing.assert_array_equal(reference, np.stack(expected)[:, 3])
            self.assertEqual(error, 0)
            self.assertEqual(len(set(states)), 3)
            archive["forecast"][1, 0] += 0.1
            save()
            with self.assertRaisesRegex(ValueError, "normal forecast differs"):
                review.replay_task(ctx, task, self.x, self.truth)

    def test_consumer_layout_and_full_value_binding(self):
        job = (45, 12, 23)
        tasks = review.old.job_tasks(job)
        tags = {review.raw.identity(t) for t in tasks}
        arrays = {k: np.zeros(shape) for k, shape in review.SHAPES.items()}
        truth = np.arange(88, dtype=np.float64)
        arrays["truth"][:, -1, -1] = truth
        rows = []
        for i, task in enumerate(tasks):
            pred = np.arange(3 * 4 * 88, dtype=np.float64).reshape(3, 4, 88) + i
            pred[:, 0] = pred[:, 0, :1]
            bias = np.arange(3, dtype=np.float64) + i
            arrays["pred"][:, i, 3, :, :, -1, -1] = pred
            arrays["intercept"][:, i, 3, -1, -1] = bias
            weights = [hashlib.sha256(f"weight{i}/{r}".encode()).hexdigest() for r in range(3)]
            states = [hashlib.sha256(f"state{i}/{r}".encode()).hexdigest() for r in range(3)]
            rows.append((review.raw.identity(task), pred, bias, pred[:, 3], weights, states, {}, 0.0))
        with (
            patch.object(review, "initialize"),
            patch.object(review.old, "JOBS", (job,)),
            patch.object(review.old, "IDENTITIES", tags),
            patch.object(review, "replay_job", return_value=(job, truth, rows)),
        ):
            self.assertEqual(review.replay(None, None, None, None, arrays, 1), (0.0, 9))
            arrays["pred"][2, 1, 3, 3, 1, -1, -1] += 1e-7
            with self.assertRaisesRegex(ValueError, "archived full forecasts differ"):
                review.replay(None, None, None, None, arrays, 1)


if __name__ == "__main__":
    unittest.main()
