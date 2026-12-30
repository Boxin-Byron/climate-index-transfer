"""Synthetic checks for the independent physical-state score calculations."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "torch")):
    from validation import check_state_scores as check
    import numpy as np
else:
    check = None


def fixture():
    rng = np.random.default_rng(9179)
    a = {key: np.broadcast_to(np.float64(0), shape) for key, shape in check.SHAPES.items()}
    a["truth"] = np.broadcast_to(rng.normal(size=(79, 12, 1)), (79, 12, 22))
    a["fit_truth"] = np.zeros((70, 12, 22))
    a["fit_truth"][np.r_[9:50, 55:70]] = a["truth"][:56]
    lead = np.arange(22)[None, None, :] / 50
    a["p"] = 0.55 * a["truth"] + lead + 0.1
    a["coords"] = np.zeros((79, 6, 12, 22))
    a["coords"][:, 0] = a["truth"]
    a["theta"] = np.zeros((7, 12, 22))
    a["theta"][0], a["theta"][1] = lead[0] + 0.1, 0.55
    a["reference"] = np.ones((2, 12, 22))
    a["persistence"] = a["truth"][-23:] + rng.normal(size=(23, 12, 22))
    a["cal_y"] = np.broadcast_to(rng.normal(size=(6, 88, 12, 1)), check.SHAPES["cal_y"])
    factors = np.array([[0.5, 2.0], [-1.0, 4.0], [0.0, 1.0]])
    seeds = np.arange(-2, 3) / 7.0
    scale = factors[:, None, :, None, None, None, None] + seeds[None, :, None, None, None, None, None]
    a["cal"] = scale * a["cal_y"]
    a["cal"][2, :, 0, :, :, 0, 0] = 1e-8 * a["cal_y"][:, :, 0, 0]
    # Small arrays broadcast their nonconstant axes over the complete registry.
    seed = np.arange(5)[None, None, :, None, None, None, None] / 30
    epoch = np.array([0.0, 0.8])[None, None, None, :, None, None, None]
    arm = np.arange(5)[None, :, None, None, None, None, None] / 12
    model = np.arange(3)[:, None, None, None, None, None, None] / 10
    values = 0.2 * a["truth"] + seed + epoch + arm + model
    a["components"] = np.stack((values, 0.3 * values, -0.07 * values), axis=4)
    a["src_y"] = np.broadcast_to(rng.normal(size=(21, 115, 12, 1)), check.SHAPES["src_y"])
    a["src_p"] = 0.5 * a["src_y"] - 0.1
    src_model = model[..., None]
    src_arm = arm[..., None]
    src_seed = seed[..., None]
    src_epoch = epoch[..., None]
    a["src"] = a["src_p"] + (0.6 + src_model + src_arm) * (a["src_y"] - a["src_p"]) + src_seed + src_epoch
    return a, factors


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class StateScoresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.factors = fixture()
        cls.draws = 13
        cls.w, cls.allpred, cls.forecasts = check.build(cls.a)
        cls.rows = check.tables(cls.a, cls.draws, (cls.w, cls.allpred, cls.forecasts))

    def test_calibration_seed_mean_and_weight_applies_before_locked_ensemble(self):
        expected = np.array([[1.0, 0.5], [0.0, 0.25], [0.0, 1.0]])
        np.testing.assert_allclose(
            self.w, np.broadcast_to(expected[:, :, None, None], self.w.shape), atol=1e-14
        )
        row = self.rows["calibration"][2 * 12 * 22 + 12 * 22 + 1]
        self.assertEqual((row["model"], row["epoch"], row["season"], row["lead"]), ("B", 4, 1, 3))
        t = self.a["cal_y"][:, :, 0, 1]
        self.assertAlmostEqual(row["numerator"], np.sum(4 * t * t))
        self.assertAlmostEqual(row["denominator"], np.sum(16 * t * t))
        self.assertAlmostEqual(row["weighted_mse"], 0.0)
        fallback = next(
            r
            for r in self.rows["calibration"]
            if (r["model"], r["epoch"], r["season"], r["lead"]) == ("C", 1, 1, 2)
        )
        self.assertTrue(0 < fallback["denominator"] <= 1e-12)
        self.assertEqual(fallback["weight"], 0.0)
        self.assertEqual(fallback["weighted_mse"], fallback["p_mse"])
        self.assertGreater(fallback["p_mse"] - fallback["unscaled_mse"], 1e-10)
        for mi, model in enumerate(check.MODELS):
            for li, lead in enumerate(check.LEADS):
                ep = int(model != "A" and lead <= 6)
                p = self.a["p"][:, :, li]
                vg = self.a["components"][mi, 4, :, ep, :, :, :, li]
                w = self.w[mi, ep, :, li]
                np.testing.assert_allclose(
                    self.allpred[model, "W"][:, ep, :, :, li], p + w * vg.sum(axis=1)
                )
                np.testing.assert_allclose(
                    self.forecasts[model + "_W"][:, :, li], p + w * vg.sum(axis=1).mean(axis=0)
                )
                np.testing.assert_allclose(
                    self.forecasts[model + "_Wcut"][:, :, li], p + w * vg[:, 0].mean(axis=0)
                )
            selected = check.locked(self.w[mi], model, check.LEADS)
            for arm, original in (("W", "VG"), ("Wcut", "VGcut")):
                value = self.forecasts[model + "_" + arm]
                np.testing.assert_array_equal(value[:, selected == 0], self.a["p"][:, selected == 0])
                np.testing.assert_array_equal(
                    value[:, selected == 1], self.forecasts[model + "_" + original][:, selected == 1]
                )

    def test_registry_and_synchronized_bootstrap(self):
        self.assertEqual({name: len(rows) for name, rows in self.rows.items()}, check.CORE_ROWS)
        self.assertEqual([r["model"] for r in self.rows["cells"][::264]], list(self.forecasts))
        primary = next(
            r
            for r in self.rows["comparisons"]
            if (r["model"], r["reference"], r["band"]) == ("B_W", "B_R", "13-23")
        )
        ae, be = ((self.forecasts[k] - self.a["truth"])[-23:, :, 11:] for k in ("B_W", "B_R"))
        draws = check.geo.bootstrap_indices(self.draws)
        delta = [
            np.sqrt((ae[ids] ** 2).mean(axis=0)).mean() - np.sqrt((be[ids] ** 2).mean(axis=0)).mean()
            for ids in draws
        ]
        lo, hi = np.quantile(delta, [0.025 / 3, 1 - 0.025 / 3])
        self.assertAlmostEqual(primary["family_lo"], lo)
        self.assertAlmostEqual(primary["family_hi"], hi)
        self.assertEqual(sum(np.isfinite(r["family_lo"]) for r in self.rows["comparisons"]), 3)
        self.assertTrue(
            all(
                r["n_undefined_r_draws"] == self.draws
                for r in self.rows["comparisons"]
                if r["reference"] == "zero"
            )
        )
        robust = next(r for r in self.rows["robustness"] if r["model"] == "B" and r["block"] == 3)
        self.assertAlmostEqual(robust["family_lo"], lo)
        self.assertAlmostEqual(robust["family_hi"], hi)
        middle_a, middle_b = ((self.forecasts[k] - self.a["truth"])[41:56, :, 11:] for k in ("B_W", "B_R"))
        gap = (
            (ae.mean(axis=0) - middle_a.mean(axis=0)) ** 2 - (be.mean(axis=0) - middle_b.mean(axis=0)) ** 2
        ).mean()
        self.assertAlmostEqual(robust["delta_gap_ms"], gap)

    def test_member_scoring_is_per_member_and_locked_source_weights(self):
        p = self.a["src_p"]
        source = self.a["src"][1, 4]
        x = p.copy()
        for li, lead in enumerate(check.PROBE):
            ep = int(lead <= 6)
            x[..., li] += self.w[1, ep, :, lead - 2] * (source[:, ep, ..., li].mean(axis=0) - p[..., li])
        y = self.a["src_y"]
        subset = list(check.HELD)
        expected = np.sqrt(((x[subset, 88:] - y[subset, 88:]) ** 2).mean(axis=1)).mean(axis=(1, 2))
        rows = [
            r for r in self.rows["individual"] if (r["model"], r["arm"], r["sample"]) == ("B", "W", "both")
        ]
        self.assertEqual([r["member"] for r in rows], [7, 14, 21])
        np.testing.assert_allclose([r["rmse"] for r in rows], expected)
        row = next(
            r
            for r in self.rows["members"]
            if (r["model"], r["arm"], r["epoch"], r["sample"], r["lead"]) == ("B", "W", "locked", "both", 0)
        )
        self.assertEqual((row["n_members"], row["n_cells"]), (3, 72))
        self.assertAlmostEqual(row["rmse"], expected.mean())
        for name in ("transfer", "members", "individual"):
            for r in self.rows[name]:
                self.assertAlmostEqual(r["mse"], r["bias2"] + r["centered"])
                self.assertAlmostEqual(r["centered"], r["amplitude"] + r["unexplained"])

    def test_shape_truth_and_anchor_checks(self):
        check.validate_arrays(self.a)
        changed = dict(self.a, p=self.a["p"].copy())
        changed["p"][0, 0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "theta differ"):
            check.validate_arrays(changed)
        changed = dict(self.a, src_y=self.a["src_y"].copy())
        changed["src_y"][0, 0, 0, 1] += 1
        with self.assertRaisesRegex(ValueError, "src_y differs"):
            check.validate_arrays(changed)

    def test_report_rejects_tampered_digests_and_registry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "scores"
            directory.mkdir()
            payload = b"test\n1\n"
            digest = hashlib.sha256(payload).hexdigest()
            names = [name + ".csv" for name in check.ROWS]
            for name in names:
                (directory / name).write_bytes(payload)
            code = {name: digest for name in check.SOURCE_FILES}
            doc = dict(
                version=1,
                forecasts=digest,
                forecast_review=digest,
                code=code,
                rows=check.ROWS,
                files={name: digest for name in names},
                draws=10000,
            )

            def seal():
                blob = json.dumps(doc).encode("utf-8")
                (root / "report.json").write_bytes(blob)
                (root / "report.sha256").write_text(
                    hashlib.sha256(blob).hexdigest() + "\n", encoding="ascii"
                )

            with patch.object(check.fit, "hashes", return_value=code.copy()):
                seal()
                self.assertEqual(check.read_report(root)[0], doc)
                target = directory / "calibration.csv"
                target.write_bytes(payload + b"2\n")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    check.read_report(root)
                target.write_bytes(payload)
                del doc["code"]["ocean_state/predict.py"]
                seal()
                with self.assertRaisesRegex(ValueError, "source digests differ"):
                    check.read_report(root)


if __name__ == "__main__":
    unittest.main()
