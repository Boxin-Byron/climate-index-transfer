"""Synthetic checks for the fixed-hindcast physical-direction decomposition."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from scripts import memory_directions as m

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(np is None, "NumPy unavailable")
class DirectionTests(unittest.TestCase):
    def test_hand_calculation_and_joint_overlap(self):
        s = np.array([-1, -1, -1, -1, 1, 1, 1, 1.0], dtype=float)
        h = np.array([-1, -1, 1, 1, -1, -1, 1, 1.0], dtype=float)
        q = np.array([-1, 1, -1, 1, -1, 1, -1, 1.0], dtype=float)
        r = s * q
        final = h * q
        cols = (s, 2 * s + h, q + 3 * s, r, q + r, 4 * s, np.ones(8))
        features = {name: c[None, :] for name, c in zip(m.FEATURES, cols)}
        y = (s + 2 * h + 3 * q + 4 * r + 5 * final)[None, :]
        f = (2 * s - h + 4 * q + 3 * r + final)[None, :]
        b = (h + 2 * q - 2 * r + final)[None, :]
        ref, available = m.soda_reference(features, -y)
        result = m.decompose(features, y, dict(B=f, Ham=b), [("B", "Ham")], ref, available)["B", "Ham"]
        d = np.array([2, -1, 4, 3, 1]) / np.sqrt(31.0) - np.array([0, 1, 2, -2, 1]) / np.sqrt(10.0)
        obs = np.arange(1, 6) / np.sqrt(55.0)
        expected = obs * d
        get = lambda direction, metric: result[direction, metric].item()
        self.assertAlmostEqual(get("state", "r_diff"), expected.sum())
        self.assertAlmostEqual(get("state", "r_state"), expected[:2].sum())
        self.assertAlmostEqual(get("state", "r_residual"), expected[2:].sum())
        self.assertAlmostEqual(get("state", "rank"), 2)
        self.assertAlmostEqual(get("joint", "r_contribution"), expected[2:4].sum())
        self.assertAlmostEqual(get("joint", "r_remaining"), expected[4])
        self.assertAlmostEqual(get("joint", "rank"), 2)
        first = m.DIRECTIONS[0]
        self.assertAlmostEqual(get(first, "godas_obs_loading"), obs[2])
        self.assertAlmostEqual(get(first, "godas_forecast_loading_diff"), d[2])
        self.assertAlmostEqual(get(first, "godas_contribution"), expected[2])
        self.assertAlmostEqual(get(first, "godas_residual_after_direction"), expected[3:].sum())
        self.assertAlmostEqual(get(first, "soda_obs_loading"), -obs[2])
        self.assertAlmostEqual(get(first, "soda_reference_contribution"), -expected[2])
        third = m.DIRECTIONS[2]
        overlap = (obs[2] + obs[3]) * (d[2] + d[3]) / 2
        self.assertAlmostEqual(get(third, "godas_contribution"), overlap)
        for direction in m.DIRECTIONS[-2:]:
            self.assertFalse(get(direction, "godas_direction_active"))
            self.assertTrue(np.isnan(get(direction, "godas_contribution")))

    def test_rank_deficient_state_and_constant_forecast(self):
        z = np.arange(8.0)
        feature = np.stack((z, 3 * z + 1e-14 * z**2, z**2, z**2, z, z, z))
        columns = {k: v[None, :] for k, v in zip(m.FEATURES, feature)}
        y = z[None, :]
        values, active = m.soda_reference(columns, y)
        out = m.decompose(columns, y, dict(B=y, Ham=np.ones_like(y)), [("B", "Ham")], values, active)[
            "B", "Ham"
        ]
        self.assertEqual(out["state", "rank"].item(), 1)
        self.assertEqual(out["joint", "rank"].item(), 1)
        self.assertTrue(np.isnan(out["state", "r_diff"]).all())
        self.assertTrue(np.isnan(out[m.DIRECTIONS[0], "godas_forecast_loading_diff"]).all())
        self.assertTrue(np.isfinite(out[m.DIRECTIONS[0], "godas_obs_loading"]).all())

    def test_nearly_collinear_residual_directions(self):
        rng = np.random.default_rng(16)
        s, h, q, v, y, a, b = rng.normal(size=(7, 60, 34))
        for eps in (1e-9, 1e-10, 1e-11, 1e-12, 1e-15):
            with self.subTest(eps=eps):
                cols = dict(zip(m.FEATURES, (s, h, q, q + eps * v, 2 * q, 3 * q, s)))
                state, _, _, _, joint, rank = m.geometry(cols)
                np.testing.assert_allclose(np.einsum("cyk,cyl->ckl", state, joint), 0.0, atol=1e-12)
                if eps >= 1e-11:
                    np.testing.assert_array_equal(rank, 2)
                if eps <= 1e-15:
                    np.testing.assert_array_equal(rank, 1)
                ref, valid = m.soda_reference(cols, y)
                results = m.decompose(cols, y, {"B": a, "Ham": b}, [("B", "Ham")], ref, valid)["B", "Ham"]
                np.testing.assert_allclose(
                    results["state", "r_residual"],
                    results["joint", "r_contribution"] + results["joint", "r_remaining"],
                    atol=1e-12,
                )

    def test_masks_and_non_circular_target_year_deletions(self):
        masks = {(band, q): mask.reshape(12, 22) for band, q, mask in m.groups()}
        self.assertEqual(
            {k: int(v.sum()) for k, v in masks.items()},
            {("8-19", "ALL"): 144, ("8-19", "JAS"): 36, ("13-23", "ALL"): 132, ("13-23", "JAS"): 33},
        )
        self.assertTrue(masks["8-19", "JAS"][0, 15])  # January + lead 17 -> preceding September
        self.assertFalse(masks["8-19", "JAS"][0, 14])
        self.assertTrue(masks["13-23", "JAS"][11, 15])  # December + lead 17 -> August
        uses = list(m.deletions(34))
        self.assertEqual(len(uses), 32)
        for i, use in enumerate(uses):
            np.testing.assert_array_equal(np.flatnonzero(~use), np.arange(i, i + 3))

    @staticmethod
    def repeated(v):
        return np.broadcast_to(v[:, None, None], (len(v), 12, 22)).copy()

    def test_deletion_reestimation_and_soda_independence(self):
        rng = np.random.default_rng(18)
        godas = rng.normal(size=(10, 11))
        soda = rng.normal(size=(8, 17))
        g = {k: self.repeated(v) for k, v in zip(m.FEATURES, godas[:7])}
        sd = {k: self.repeated(v) for k, v in zip(m.FEATURES, soda[:7])}
        y, b, ham = map(self.repeated, godas[7:])
        sy = self.repeated(soda[7])
        rows = m.calculate(g, y, dict(B=b, C=b, Ham=ham), sd, sy)
        point = {(r["contrast"], r["band"], r["quarter"], r["direction"], r["metric"]): r for r in rows}
        self.assertEqual(
            {(r["band"], r["quarter"]) for r in rows},
            {("8-19", "ALL"), ("8-19", "JAS"), ("13-23", "ALL"), ("13-23", "JAS")},
        )

        def direct(sample, extra):
            x = sample - sample.mean(axis=1, keepdims=True)
            # QR on the independent synthetic state and all five residual columns.
            q, _ = np.linalg.qr(x[:2].T)
            u = x[2] - q @ (q.T @ x[2])
            u /= np.linalg.norm(u)
            unit = lambda v: v / np.linalg.norm(v)
            observed = unit(x[7]) @ u
            forecast = (unit(x[8]) - unit(x[9])) @ u
            full, _ = np.linalg.qr(x[:7].T)
            obs_rem = unit(x[7]) - full @ (full.T @ unit(x[7]))
            d = unit(x[8]) - unit(x[9])
            d_rem = d - full @ (full.T @ d)
            return observed, forecast, observed * forecast, extra * forecast, obs_rem @ d_rem

        sx = soda - soda.mean(axis=1, keepdims=True)
        q, _ = np.linalg.qr(sx[:2].T)
        u = sx[2] - q @ (q.T @ sx[2])
        soda_loading = (sx[7] @ u) / (np.linalg.norm(sx[7]) * np.linalg.norm(u))
        actual = direct(godas, soda_loading)
        draws = np.asarray([direct(godas[:, use], soda_loading) for use in m.deletions(godas.shape[1])])
        for i, (direction, metric) in enumerate(
            (
                (m.DIRECTIONS[0], "godas_obs_loading"),
                (m.DIRECTIONS[0], "godas_forecast_loading_diff"),
                (m.DIRECTIONS[0], "godas_contribution"),
                (m.DIRECTIONS[0], "soda_reference_contribution"),
                ("joint", "r_remaining"),
            )
        ):
            row = point["B-Ham", "8-19", "ALL", direction, metric]
            self.assertAlmostEqual(row["value"], actual[i])
            self.assertAlmostEqual(row["delete3_min"], draws[:, i].min())
            self.assertAlmostEqual(row["delete3_max"], draws[:, i].max())
            self.assertEqual(row["delete3_draws"], 9)
        row = point["B-Ham", "8-19", "ALL", m.DIRECTIONS[0], "soda_obs_loading"]
        np.testing.assert_allclose([row["value"], row["delete3_min"], row["delete3_max"]], soda_loading)
        changed = m.calculate(g, -y, dict(B=b, C=b, Ham=ham), sd, sy)
        changed = next(
            r
            for r in changed
            if r["contrast"] == "B-Ham"
            and r["quarter"] == "ALL"
            and r["band"] == "8-19"
            and r["direction"] == m.DIRECTIONS[0]
            and r["metric"] == "soda_reference_contribution"
        )
        old = point["B-Ham", "8-19", "ALL", m.DIRECTIONS[0], "soda_reference_contribution"]
        self.assertEqual(changed, old)
        g["H"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "complete"):
            m.calculate(g, y, dict(B=b, C=b, Ham=ham), sd, sy)

    def test_locked_and_member_prediction_receipts(self):
        from ocean import analogs
        from ocean_memory import select
        from scripts.score_memory_members import SEEDS as member_seeds

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, previous = base / "run", base / "old"
            (previous / "metadata").mkdir(parents=True)
            (previous / "eval").mkdir()
            (root / "eval").mkdir(parents=True)
            (root / "members" / "eval").mkdir(parents=True)
            truth = np.zeros(m.CUBE)
            old_models = {k: np.stack([truth + i for i in range(5)]) for k in ("A", "B", "C", "Hu")}
            old_path = previous / "eval" / "predictions.npz"
            np.savez(old_path, truth=truth, Ham=truth, **old_models)
            old_sha = select.digest(old_path)
            old_freeze = previous / "freeze.json"
            old_freeze.write_text("{}", encoding="utf-8")
            audit = {
                "models": list(old_models),
                "artifact_digests": {
                    "predictions_sha256": old_sha,
                    "freeze_sha256": select.digest(old_freeze),
                },
            }
            (previous / "metadata" / "audit.json").write_bytes(select.json_bytes(audit))
            context = {
                "audit_sha256": select.digest(previous / "metadata" / "audit.json"),
                "selection_sha256": "a" * 64,
                "data": {"archives": {"SODA": {}}},
            }

            def write(path, value):
                path.write_bytes(select.json_bytes(value))

            def receipt(run, frozen, arrays, extra):
                write(run / "freeze.json", frozen)
                pred = run / "eval" / "predictions.npz"
                np.savez(pred, **arrays)
                summary = dict(
                    extra,
                    previous_predictions_sha256=old_sha,
                    freeze_sha256=select.digest(run / "freeze.json"),
                    predictions_sha256=select.digest(pred),
                    shapes={k: list(v.shape) for k, v in arrays.items()},
                )
                write(run / "eval" / "summary.json", summary)
                return summary

            selection = dict(primary="D2", seeds=list(select.SEEDS), runs={}, data_digest=context["data"])
            write(root / "selection.json", selection)
            frozen = dict(
                primary="D2",
                seeds=selection["seeds"],
                runs={},
                selection_sha256=select.digest(root / "selection.json"),
                previous_audit_sha256=context["audit_sha256"],
                previous_selection_sha256=context["selection_sha256"],
                code_sha256={
                    "ocean_memory/models.py": select.digest(select.REPO / "ocean_memory/models.py")
                },
            )
            arrays = {k: old_models[k] for k in ("B", "C", "Hu")}
            arrays.update({k: np.ones((5,) + m.CUBE) for k in select.EVAL_LABELS})
            arrays.update(truth=truth, Ham=truth)
            summary = receipt(
                root,
                frozen,
                arrays,
                dict(primary="D2", seeds=selection["seeds"], predictions_path="eval/predictions.npz"),
            )
            with (
                patch.object(select, "previous_context", return_value=context),
                patch.object(analogs, "_validate_and_load_physical", return_value=(truth, truth)),
            ):
                forecasts, _, primary, count, *_ = m.read_predictions(root, previous, False)
                self.assertEqual((primary, count), ("D2", 5))
                np.testing.assert_array_equal(forecasts["B"], 2.0)
                np.testing.assert_array_equal(forecasts["D2"], 1.0)
                write(root / "eval" / "summary.json", dict(summary, primary="D1"))
                with self.assertRaisesRegex(ValueError, "evaluation identity"):
                    m.read_predictions(root, previous, False)

                weights = {k: {str(i): f"{i:064x}" for i in member_seeds} for k in ("B", "C")}
                frozen = dict(
                    models=["B", "C"],
                    seeds=list(member_seeds),
                    weights=weights,
                    previous={
                        "selection_sha256": context["selection_sha256"],
                        "freeze_sha256": select.digest(old_freeze),
                    },
                    data_digest={"develop": context["data"]},
                )
                members = {k: np.concatenate([old_models[k], np.ones((35,) + m.CUBE)]) for k in ("B", "C")}
                members.update(truth=truth, Ham=truth)
                extra = dict(
                    models=frozen["models"],
                    seeds=frozen["seeds"],
                    weights=weights,
                    previous_audit_sha256=context["audit_sha256"],
                )
                receipt(root / "members", frozen, members, extra)
                forecasts, _, primary, count, *_ = m.read_predictions(root, previous, True)
                self.assertEqual((primary, count), (None, 40))
                np.testing.assert_array_equal(forecasts["B"], 45 / 40)
                members["B"][0, 0, 0, 0] = 0.1
                receipt(root / "members", frozen, members, extra)
                with self.assertRaisesRegex(ValueError, "Historical ensemble mismatch"):
                    m.read_predictions(root, previous, True)


@unittest.skipIf(np is None or torch is None, "NumPy or PyTorch unavailable")
class ArchiveTests(unittest.TestCase):
    def test_extract_three_month_inputs_and_calendar(self):
        from ocean import data, train

        train.configure_cpu(1)
        rows = 5
        month = np.arange(rows * 12 + 24, dtype=np.float32)
        lon = np.arange(0, 360, 5, dtype=np.float32)
        fields = np.empty((1, len(month), 2, 24, 72), dtype=np.float32)
        fields[0, :, 0] = month[:, None, None] / 10
        fields[0, :, 1] = month[:, None, None] / 5 + lon[None, None, :] / 100
        labels = np.arange(rows * 12, dtype=np.float32).reshape(1, rows, 12)
        archive = data.Archive(
            "synthetic", fields, labels, np.ones((1, 2, 24, 72), bool), np.arange(-55, 65, 5), lon
        )
        features, actual, issues = m.extract(archive, 2, rows)
        self.assertEqual(issues.months, 3)
        origin = (
            24
            + 12 * np.arange(2, rows)[:, None, None]
            + np.arange(12)[None, :, None]
            - (np.arange(2, 24)[None, None, :] - 1)
        )
        np.testing.assert_allclose(features["S0"], origin / 10, atol=2e-6)
        np.testing.assert_allclose(features["H"], origin / 5 + 2, atol=5e-6)
        np.testing.assert_allclose(features["west_minus_east"], -0.825, atol=4e-6)
        np.testing.assert_allclose(features["t300_central_minus_H"], 0.025, atol=5e-6)
        np.testing.assert_allclose(features["S0_trend"], 0.1, atol=2e-6)
        np.testing.assert_allclose(features["H_trend"], 0.2, atol=3e-6)
        np.testing.assert_allclose(features["H_by_S0"], (origin / 5 + 2) * np.tanh(origin / 10), atol=5e-6)
        np.testing.assert_array_equal(actual, np.broadcast_to(labels[0, 2:, :, None], actual.shape))


if __name__ == "__main__":
    unittest.main()
