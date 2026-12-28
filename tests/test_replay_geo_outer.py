"""Synthetic outer-review coverage, independent numerical checks and seal checks."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from validation import replay_geo_outer as replay


NUMPY = importlib.util.find_spec("numpy") is not None
TORCH = importlib.util.find_spec("torch") is not None
if NUMPY:
    import numpy as np


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def receipt(path, doc):
    content = json.dumps(doc, sort_keys=True).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


class Coverage(unittest.TestCase):
    def test_all_partitioned_tasks_and_counts(self):
        parts = [replay.jobs_for(i, 4) for i in range(4)]
        self.assertTrue(all(len(part) == 330 for part in parts))
        self.assertEqual(parts[0][0], (42, 1, 2))
        self.assertEqual(parts[1][0], (42, 1, 3))
        self.assertEqual(set(job for part in parts for job in part), set(replay.JOBS))
        tasks = [task for part in parts for job in part for task in replay.job_tasks(job)]
        self.assertEqual(len(tasks), len(set(tasks)))
        self.assertEqual(set(tasks), set(replay.TASKS))
        self.assertEqual(len(tasks), 3960)
        with self.assertRaisesRegex(ValueError, "partition"):
            replay.jobs_for(4, 4)
        with self.assertRaisesRegex(ValueError, "partition"):
            replay.jobs_for(0, 5)
        cells = {replay.raw.identity(task): self.sample_cell(replay.raw.identity(task)) for task in tasks}
        result = replay.summarize(cells)
        self.assertEqual(result["fit_predictions"], 277200)
        self.assertEqual(result["forecasts"], 91080)
        self.assertEqual(result["source_predictions"], 91080)
        self.assertEqual(result["persistence"], 91080)
        self.assertEqual(result["intervention_predictions"], 2914560)
        self.assertEqual(result["thermal_predictions"], 364320)
        self.assertEqual(result["projection_ss"], 15840)
        first, second = list(cells)[:2]
        cells[second]["state"] = cells[first]["state"]
        with self.assertRaisesRegex(ValueError, "duplicate replay state"):
            replay.summarize(cells)

    @staticmethod
    def sample_cell(token):
        return dict(
            **{k: digest(token + k) for k in replay.GROUP_HASHES},
            max_abs_by_field={k: 0.0 for k in replay.FIELDS},
            max_projection_rel=0.0,
        )

    def test_atomic_seal_is_readable_and_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            doc = {"version": 1, "proof": 2}
            sha = replay.write_seal(root, "outer_review", doc)
            self.assertEqual(replay.inner.seal(root, "outer_review"), (doc, sha))
            (root / "outer_review.sha256").unlink()
            self.assertEqual(replay.write_seal(root, "outer_review", doc), sha)
            with self.assertRaisesRegex(ValueError, "conflicting review output"):
                replay.write_seal(root, "outer_review", {"version": 2})
            (root / "outer_review.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                replay.inner.seal(root, "outer_review")

    def make_task(self, root, task, context):
        """Write hashed dummy bytes for receipt-chain validation without loading a model."""
        token = replay.raw.identity(task)
        model, _, _, _ = task
        control = context.control
        frozen = dict(id=token, pre_epoch=1, mode="source")
        dev = root / "dev" / token
        dev.mkdir(parents=True)
        artifacts = {}
        for name in replay.inner.FILES:
            (dev / name).write_text(token + name, encoding="ascii")
            artifacts[name] = digest(token + name)
        frozen["pre_sha256"] = artifacts["pre01.pt"]
        frozen["origin"] = receipt(
            dev / "done.json",
            dict(
                id=token,
                stage="develop",
                protocol=context.binding["protocol_sha256"],
                params=replay.inner.PARAMS[model],
                n_pre=2919,
                n_fit=50,
                n_val=15,
                updates=368,
                elapsed=1.0,
                artifacts=artifacts,
            ),
        )
        parent = root / "refit" / token
        parent.mkdir(parents=True)
        (parent / "head.npz").write_text(token + "head", encoding="ascii")
        frozen["head"] = digest(token + "head")
        selected = {k: frozen[k] for k in ("id", "origin", "pre_sha256", "pre_epoch", "mode")}
        frozen["done"] = receipt(
            parent / "done.json",
            dict(
                id=token,
                stage="refit",
                protocol=context.binding["protocol_sha256"],
                params=replay.inner.PARAMS[model],
                input=selected,
                control=control,
                artifacts={"head.npz": frozen["head"]},
            ),
        )
        target = root / "outer" / token
        target.mkdir(parents=True)
        (target / "predictions.npz").write_text(token + "predictions", encoding="ascii")
        context.forecast_index[token] = receipt(
            target / "done.json",
            dict(
                freeze=context.binding["freeze_sha256"],
                id=token,
                head=frozen,
                predictions=digest(token + "predictions"),
            ),
        )
        context.frozen[token] = frozen
        evidence = replay.receipts(root, context, task, replay=False)
        return dict(
            evidence,
            state=digest(token + "state"),
            max_abs_by_field={k: 0.0 for k in replay.FIELDS},
            max_projection_rel=0.0,
        )

    def test_partition_close_rechecks_every_receipt_and_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = {
                name: digest(name)
                for name in (
                    "protocol_sha256",
                    "selection_sha256",
                    "inner_review_sha256",
                    "freeze_sha256",
                    "forecasts_sha256",
                    "checker_sha256",
                )
            }
            context = SimpleNamespace(
                binding=binding,
                control={"protocol": binding["protocol_sha256"]},
                frozen={},
                forecast_index={},
                protocol={
                    "raw": {name: {} for name in replay.raw.RAW["SODA"]},
                    "archives": {"SODA": {}},
                },
            )
            jobs = replay.JOBS[:4]
            tasks = [task for job in jobs for task in replay.job_tasks(job)]
            identities = {replay.raw.identity(task) for task in tasks}
            directory = root / "review"
            directory.mkdir()
            with (
                mock.patch.multiple(replay, JOBS=jobs, IDENTITIES=identities),
                mock.patch.object(replay, "attest", return_value=context),
            ):
                for i, job in enumerate(jobs):
                    group_dir = directory / f"p{i}"
                    group_dir.mkdir()
                    cells = {
                        replay.raw.identity(task): self.make_task(root, task, context)
                        for task in replay.job_tasks(job)
                    }
                    replay.write_seal(
                        group_dir,
                        replay.job_name(job),
                        dict(
                            version=1,
                            binding=binding,
                            job=list(job),
                            cells=cells,
                        ),
                    )
                    # An orphaned temporary write is not a completed review group.
                    (group_dir / ".geo-outer-stale").write_bytes(b"partial")
                    summary, _ = replay.collect_part(root, context, i, 4, verify_artifacts=True)
                    replay.write_seal(directory, f"p{i}", summary)
                result = replay.close(root, 4)
                self.assertEqual(result["cells"], 12)
                self.assertEqual(result["intervention_predictions"], 12 * 32 * 23)
                self.assertEqual(result["max_abs"], 0.0)
                self.assertEqual(replay.close(root, 4), result)
                # The stored review cannot pass after a single forecast payload changes.
                token = replay.raw.identity(tasks[-1])
                (root / "outer" / token / "predictions.npz").write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "digest mismatch predictions.npz"):
                    replay.close(root, 4)


@unittest.skipUnless(NUMPY, "NumPy required")
class NumericChecks(unittest.TestCase):
    def test_calendar_uses_only_registered_months(self):
        for split, length, start, rows in (
            ("fit", 863, 24, np.arange(2, 72)),
            ("val", 299, 924, np.arange(77, 100)),
        ):
            months = np.arange(start, start + length, dtype=np.float32)
            labels = (rows[:, None] * 12 + np.arange(12)).astype(np.float32)
            source = SimpleNamespace(
                **{
                    f"{split}_fields": np.broadcast_to(months[:, None, None, None], (length, 2, 24, 72)),
                    f"{split}_labels": labels,
                }
            )
            coverage = set()
            for lead in replay.LEADS:
                for season in replay.SEASONS:
                    indexes = replay.calendar(lead, season, split)
                    np.testing.assert_equal(indexes[:, -1] + start + lead, 24 + 12 * rows + season)
                    np.testing.assert_equal(indexes[:, 1:] - indexes[:, :-1], 1)
                    coverage.update(indexes.ravel())
            self.assertEqual(coverage, set(range(length)))
            x, y = replay.cell_inputs(source, 23, 1, split)
            np.testing.assert_equal(x[0, :, 0, 0, 0], np.arange(start, start + 3))
            np.testing.assert_equal(y, labels[:, 0])

    def test_penalized_intercept_and_floor(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(70, 16))
        x[:, -2] = 6
        x[:, -1] = np.arange(70) * 1e-10
        f = rng.normal(size=70)
        y = f + 2.0
        adj = replay.correction(x, f, y, "ridge")
        np.testing.assert_allclose(adj[2], np.r_[np.zeros(16), 1.0], atol=1e-13)
        np.testing.assert_allclose(replay.corrected(f, x, adj), f + 1.0, atol=1e-13)
        holdout = x[:23].copy()
        holdout[:, -2:] = 1e8
        np.testing.assert_allclose(replay.corrected(f[:23], holdout, adj), f[:23] + 1.0, atol=1e-13)
        no_adj = replay.correction(x, f, y, "source")
        np.testing.assert_equal(replay.corrected(f, x, no_adj), f)

    def test_block_projection_matches_direct_independent_equations(self):
        rng = np.random.default_rng(17)
        n = 5
        shapes = ((70, 3, n, 4), (70, 3, n, 4), (23, 3, n, 4), (23, 3, n, 4))
        fit, outcome, val, target = [rng.normal(size=shape) for shape in shapes]
        fit[:, :, 0] = 0
        outcome[:, :, 1] = 7
        fit[:, 0, 2, 0] = np.arange(70) * 1e-11
        residual, ss = replay.projected_residual(fit, outcome, val, target)
        expected = np.empty_like(residual)
        raw = np.empty_like(residual)
        for block in range(n):
            a, b, c, d = [
                array[:, :, block].reshape(len(array), 12) for array in (fit, outcome, val, target)
            ]
            center = a.mean(axis=0)
            scale = a.std(axis=0)
            active = scale > 1e-6
            z = (a[:, active] - center[active]) / scale[active]
            v = (c[:, active] - center[active]) / scale[active]
            y = b - b.mean(axis=0)
            if active.any():
                coefficient = np.linalg.solve(z.T @ z + 7 * np.eye(z.shape[1]), z.T @ y)
                prediction = v @ coefficient + b.mean(axis=0)
            else:
                prediction = b.mean(axis=0)
            expected[:, :, block] = (d - prediction).reshape(23, 3, 4)
            raw[:, :, block] = (d - b.mean(axis=0)).reshape(23, 3, 4)
        np.testing.assert_allclose(residual, expected, atol=3e-14)
        np.testing.assert_allclose(ss, [np.sum(expected**2), np.sum(raw**2)], rtol=1e-14)
        perturbed = target + 123
        other, _ = replay.projected_residual(fit, outcome, val, perturbed)
        np.testing.assert_allclose(other, residual + 123, atol=1e-13)

    def test_thermal_support_area_balance(self):
        source = SimpleNamespace(
            lat=np.arange(-55, 65, 5, dtype=np.float32),
            lon=np.arange(0, 360, 5, dtype=np.float32),
            wet=np.ones((1, 2, 24, 72), dtype=bool),
        )
        source.wet[0, 0, 11, 40] = False
        source.wet[0, 1, 10:12, 25:28] = False
        weights, (heat, tilt) = replay.geographic_proxies(source)
        self.assertEqual(weights[11, 40], 0)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertTrue(np.all(heat[~source.wet[0, 1]] == 0))
        self.assertTrue(np.all(tilt[~heat.astype(bool)] == 0))
        self.assertTrue(np.all(tilt[:, :40][heat[:, :40] > 0] > 0))
        self.assertTrue(np.all(tilt[:, 40:][heat[:, 40:] > 0] < 0))
        hweight = np.cos(np.deg2rad(source.lat.astype(float)))[:, None] * heat
        hweight /= hweight.sum()
        self.assertAlmostEqual(np.sum(tilt * hweight), 0.0)
        self.assertAlmostEqual(np.sum(tilt**2 * hweight), 1.0)


@unittest.skipUnless(NUMPY and TORCH, "NumPy and PyTorch required")
class NetworkReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        replay.raw.configure_threads()
        torch.manual_seed(21)

    def test_all_channel_and_year_shift_interventions(self):
        import torch

        values = np.arange(23 * 3 * 4 * 4, dtype=np.float32).reshape(23, 3, 4, 4)
        pair = (torch.from_numpy(values), torch.from_numpy(-values))
        residuals = (values.astype(np.float64) / 10, values.astype(np.float64) / -20)
        for i in range(len(replay.PATHS)):
            j = 0 if replay.PATHS[i].startswith("local") else 1
            for shift in replay.SHIFTS:
                changed = replay.changed_pair(pair, residuals, i, shift)
                np.testing.assert_array_equal(changed[1 - j].numpy(), pair[1 - j].numpy())
                actual = pair[j].numpy()
                expected = actual.copy()
                if i >= 6:
                    expected = (actual - residuals[j] + np.roll(residuals[j], shift, axis=0)).astype(
                        np.float32
                    )
                elif i < 2:
                    expected = np.roll(expected, shift, axis=0)
                else:
                    sl = slice(0, 2) if replay.PATHS[i].endswith("physical") else slice(2, 4)
                    expected[..., sl] = np.roll(expected[..., sl], shift, axis=0)
                np.testing.assert_array_equal(changed[j].numpy(), expected)

    def test_replay_three_models_and_error_detection(self):
        import torch
        from ocean_geo import grid, models

        rng = np.random.default_rng(11)
        wet = rng.random((1, 2, 24, 72)) > 0.23
        geo = grid.compile_grid(torch.from_numpy(wet))
        source = SimpleNamespace(lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5), wet=wet)
        proxies = replay.geographic_proxies(source)
        fit = rng.normal(size=(70, 3, 2, 24, 72)).astype(np.float32)
        val = rng.normal(size=(23, 3, 2, 24, 72)).astype(np.float32)
        yfit, yval = rng.normal(size=70), rng.normal(size=23)
        for model, mode in zip(replay.MODELS, ("ridge", "source", "ridge")):
            net = models.build(model).eval()
            head, predictions = replay.replay_cell(net, fit, yfit, val, yval, geo, proxies, mode)
            for k, shape in replay.HEAD.items():
                self.assertEqual(head[k].shape, shape)
            for k, shape in replay.FORECAST.items():
                self.assertEqual(predictions[k].shape, shape)
            with torch.no_grad():
                masks = geo.take(torch.zeros(23, dtype=torch.long))
                direct = net(torch.from_numpy(val), masks).numpy()
                warmed = val.copy()
                warmed[:, :, 1] += (0.2 * proxies[1][0]).astype(np.float32)
                pair = net.branches(torch.from_numpy(warmed), masks)
                z = net.features(*pair, masks)
                f = net.readout(z).squeeze(-1).numpy()
            np.testing.assert_allclose(predictions["source"], direct, atol=1e-7)
            expected = replay.corrected(f, z.numpy(), (head["center"], head["scale"], head["theta"]))
            np.testing.assert_allclose(predictions["thermal"][0], expected, atol=1e-6)
            errors, relative = replay.compare(head, predictions, head, predictions, mode)
            self.assertTrue(all(v == 0 for v in errors.values()))
            self.assertEqual(relative, 0.0)
            altered = dict(predictions, interventions=predictions["interventions"].copy())
            altered["interventions"][-1, -1, -1] += 1e-3
            with self.assertRaisesRegex(ValueError, "interventions differs"):
                replay.compare(head, predictions, head, altered, mode)


if __name__ == "__main__":
    unittest.main()
