"""Synthetic state measurements, matched receipts and period separation."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation import replay_rank_west as review


NUMERIC = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch"))
if NUMERIC:
    import numpy as np
    import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return digest(path)


@unittest.skipUnless(NUMERIC, "NumPy and Torch required")
class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        review.raw.configure_threads()

    def setUp(self):
        from ocean_geo.grid import compile_grid

        rng = np.random.RandomState(42)
        mask = rng.rand(1, 2, 24, 72) > 0.25
        self.source = SimpleNamespace(wet=mask, lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5))
        self.geometry = compile_grid(torch.from_numpy(mask))
        self.spatial = review.spatial_weights(self.source, self.geometry)
        self.inputs = [rng.normal(size=(n, 3, 2, 24, 72)).astype(np.float32) for n in (70, 23)]

    def test_native_western_weights_and_three_measurements(self):
        from ocean_geo.models import build

        g, q = self.spatial
        area = np.repeat(np.cos(np.deg2rad(self.source.lat)), 72).reshape(24, 72)
        common = self.source.wet[0].all(0)
        west = (
            common
            & (abs(self.source.lat[:, None]) <= 5)
            & (self.source.lon >= 120)
            & (self.source.lon < 200)
        )
        west1 = west & (self.source.lon <= 150)
        west2 = west & (self.source.lon >= 155) & (self.source.lon <= 185)
        aw, ae = area[west1].sum(), area[west2].sum()
        p, n = np.sqrt(ae / aw), -np.sqrt(aw / ae)
        expected_g, expected_q = np.zeros(302), np.zeros(302)
        index = self.geometry.block_index.numpy().reshape(24, 72)
        for i, j in zip(*np.where(west)):
            mass = area[i, j] / area[west].sum()
            expected_g[index[i, j]] += mass
            expected_q[index[i, j]] += mass * (p if west1[i, j] else n if west2[i, j] else 0)
        np.testing.assert_allclose(g[0], expected_g, rtol=0, atol=1e-14)
        np.testing.assert_allclose(q, expected_q, rtol=0, atol=1e-14)
        self.assertAlmostEqual(q.sum(), 0.0)

        net = build("A").eval()
        x = self.inputs[1]
        geometry = review.old.masks_for(self.geometry, len(x), {})
        with torch.no_grad():
            tensor = torch.from_numpy(x)
            tokens = net.attention(
                net.temporal(*net.branches(tensor, geometry)) * geometry.block_valid.unsqueeze(-1), geometry
            )
            m = net.readout.weight.view(8, 2)[0].double() @ net.location_projection.weight.double()
            projection = tokens.double().numpy() @ m.numpy()
            expected = np.column_stack(
                (net(tensor, geometry).double().numpy(), projection @ expected_g, projection @ expected_q)
            )
        got = review.representations(net, 2, x, self.geometry, self.spatial, "val")
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
        self.assertGreater(np.std(got[:, 2]), 0.0)

    def test_array_contract_and_mask_failure(self):
        arrays = {"x": np.broadcast_to(0.0, (3, 3, 5, 70, 3, 12, 22)), "truth": np.zeros((70, 12, 22))}
        review.verify_arrays(arrays, "fit")
        with self.assertRaisesRegex(ValueError, "invalid representation array"):
            review.verify_arrays(arrays, "val")
        broken = SimpleNamespace(**vars(self.source))
        broken.wet = self.source.wet.copy()
        broken.wet[..., self.source.lon > 154] = False
        from ocean_geo.grid import compile_grid

        with self.assertRaisesRegex(ValueError, "empty western contrast"):
            review.spatial_weights(broken, compile_grid(torch.from_numpy(broken.wet)))

    def test_worker_authenticates_checkpoints_and_val_reference(self):
        task = ("B", 13, 12, 42)
        tag = review.raw.identity(task)
        xfit, xval = self.inputs
        truth = np.arange(23, dtype=np.float64)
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
            weights, expected = [], []
            for rank in review.outer.RANKS:
                net = networks[rank]
                initial = review.rank_inner.initial_digest(net)
                with torch.no_grad():
                    net.readout.weight.normal_(0, 0.2)
                home = previous if rank == 2 else root / f"r{rank}"
                folder = home / "dev" / tag
                folder.mkdir(parents=True)
                torch.save(net.state_dict(), folder / "pre01.pt")
                (folder / "pre04.pt").write_bytes(b"unused")
                if rank == 2:
                    arrays = {
                        name: np.zeros(shape, np.float64) for name, shape in review.inner.SHAPES.items()
                    }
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
                        truth=np.zeros(65, np.float32),
                        forecast=np.zeros((2, 65), np.float32),
                        epoch_mse=np.zeros(4, np.float64),
                    )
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
                weights.append(rec["artifacts"]["pre01.pt"])
                if rank == 2:
                    context.previous.frozen[tag] = dict(origin=sha, pre_epoch=1, pre_sha256=weights[0])
                else:
                    context.selection["development"][f"r{rank}/{tag}"] = sha
                expected.append(review.representations(net, rank, xval, self.geometry, self.spatial, "val"))
            folder = root / "outer" / tag
            folder.mkdir(parents=True)
            archive = {name: np.zeros(shape, np.float64) for name, shape in review.outer.ARRAYS.items()}
            archive.update(truth=truth, forecast=np.stack(expected)[:, :, 0])
            outer_rec = dict(id=tag, control=context.control, epoch=1, weights=weights)

            def save_archive():
                np.savez(folder / "predictions.npz", **archive)
                outer_rec["predictions"] = digest(folder / "predictions.npz")
                context.forecasts[tag] = record(folder / "done.json", outer_rec)

            save_archive()
            ctx = SimpleNamespace(
                root=root,
                previous=previous,
                context=context,
                geometry=self.geometry,
                spatial=self.spatial,
                split="val",
            )
            _, measured, _, states, paths, error = review.replay_task(ctx, task, xval, truth)
            np.testing.assert_array_equal(measured, np.stack(expected))
            self.assertEqual(error, 0)
            self.assertEqual(len(set(states)), 3)
            self.assertIn(folder / "predictions.npz", paths)
            archive["forecast"][2, 0] += 0.1
            save_archive()
            with self.assertRaisesRegex(ValueError, "main outer forecast differs"):
                review.replay_task(ctx, task, xval, truth)
            ctx.split = "fit"
            (folder / "predictions.npz").write_bytes(b"bad archive")
            _, measured, _, _, paths, _ = review.replay_task(ctx, task, xfit, np.zeros(70))
            self.assertEqual(measured.shape, (3, 70, 3))
            self.assertNotIn(folder / "predictions.npz", paths)

    def test_replay_public_layout_and_coverage(self):
        job = (45, 12, 23)
        tasks = review.old.job_tasks(job)
        tags = {review.raw.identity(task) for task in tasks}
        arrays = {"x": np.zeros((3, 3, 5, 23, 3, 12, 22)), "truth": np.zeros((23, 12, 22))}
        truth = np.arange(23, dtype=np.float64)
        arrays["truth"][:, -1, -1] = truth
        rows = []
        for i, task in enumerate(tasks):
            measured = np.arange(3 * 23 * 3, dtype=np.float64).reshape(3, 23, 3) + i
            arrays["x"][:, i, 3, :, :, -1, -1] = measured
            weights = [hashlib.sha256(f"weight{i}/{r}".encode()).hexdigest() for r in range(3)]
            states = [hashlib.sha256(f"state{i}/{r}".encode()).hexdigest() for r in range(3)]
            rows.append((review.raw.identity(task), measured, weights, states, {}, 0.0))
        context = SimpleNamespace(protocol={}, binding={})
        source = SimpleNamespace(**vars(self.source), val_fields=np.empty(0), val_labels=np.empty(0))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(review, "attest", return_value=(context, "h")),
            patch.object(review.old, "checked_source", return_value=source),
            patch.object(review, "initialize"),
            patch.object(review.old, "JOBS", (job,)),
            patch.object(review.old, "IDENTITIES", tags),
            patch.object(review, "replay_job", return_value=(job, truth, rows)),
        ):
            root, previous, data = (Path(tmp) / name for name in ("root", "previous", "data"))
            self.assertEqual(review.replay(root, previous, data, 1, "val", arrays), 0.0)
            arrays["x"][2, 1, 3, 1, 2, -1, -1] += 0.01
            with self.assertRaisesRegex(ValueError, "archived state measurements"):
                review.replay(root, previous, data, 1, "val", arrays)
            arrays["x"][2, 1, 3, 1, 2, -1, -1] -= 0.01
            rows.pop()
            with self.assertRaisesRegex(ValueError, "worker model coverage"):
                review.replay(root, previous, data, 1, "val", arrays)


if __name__ == "__main__":
    unittest.main()
