import unittest
import json
import tempfile
import hashlib
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from ocean_routing import score


@unittest.skipIf(np is None, "NumPy unavailable")
class ScoreTests(unittest.TestCase):
    def test_metrics_and_masks(self):
        y = np.arange(23.0, dtype=float)[:, None, None] * np.ones((1, 12, 22))
        m = score.metrics(2 * y + 3, y)
        np.testing.assert_allclose(m["r"], 1)
        np.testing.assert_allclose(m["bias"], np.mean(y) + 3)
        np.testing.assert_allclose(m["sd_ratio"], 2)
        self.assertEqual([int(score.mask_for(b).sum()) for b in score.BANDS], [264, 144, 132, 36])
        for season, li in zip(*np.where(score.mask_for("JAS_8-19"))):
            self.assertIn(((season + 1) - (li + 2)) % 12 + 1, (7, 8, 9))

    def test_bootstrap_against_direct_resampling_and_undefined(self):
        rng = np.random.default_rng(7)
        y = rng.normal(size=(23, 12, 22))
        a, b = y + rng.normal(size=y.shape), y + 0.3 * rng.normal(size=y.shape)
        idx = score.indices(13)
        starts = np.random.default_rng(20261226).integers(0, 23, size=(13, 8))
        np.testing.assert_array_equal(
            idx, ((starts[:, :, None] + np.arange(3)) % 23).reshape(13, 24)[:, :23]
        )
        mask = score.mask_for("JAS_8-19")
        result = score.bootstrap(a, b, y, mask, idx, batch=4)
        for metric in ("r", "rmse"):
            direct = [
                score.band_stats(a[i], y[i], mask)[metric] - score.band_stats(b[i], y[i], mask)[metric]
                for i in idx
            ]
            np.testing.assert_allclose(result[metric][:2], np.percentile(direct, [2.5, 97.5]), atol=1e-12)
            self.assertEqual(result[metric][2], 0)
        fixed = np.full_like(a, 0.1)
        self.assertTrue(np.isnan(score.metrics(fixed, y)["r"]).all())
        self.assertTrue(np.isnan(score.metrics(y, fixed)["sd_ratio"]).all())
        undef = score.bootstrap(fixed, b, y, mask, idx, batch=5)
        self.assertEqual(undef["r"], (None, None, 13))
        self.assertEqual(undef["rmse"][2], 0)

    def test_ensemble_rows_and_previous_step_counts(self):
        y = np.arange(23.0)[:, None, None] * np.ones((1, 12, 22))
        records = {}
        for model in score.MODELS:
            for seed in score.tr.SEEDS:
                shift = (seed - 42) * 0.1
                pred = np.stack([np.stack([y + shift + step * 0.001 for step in score.tr.STEPS])] * 2)
                records[(model, seed)] = {
                    "pred": pred,
                    "neutral": pred[:, 2] + 0.2,
                    "fit_rmse": np.tile(np.arange(5.0, 0.0, -1.0), (2, 1)),
                    "val_rmse": np.tile(np.arange(5.0), (2, 1)),
                }
        bands, cells, contrasts = score.calculate(records, y, score.indices(2))
        self.assertEqual((len(bands), len(cells), len(contrasts)), (184, 1056, 64))
        r = next(
            x
            for x in bands
            if x["model"] == "E2"
            and x["mode"] == "full"
            and x["step"] == 72
            and not x["neutral"]
            and x["band"] == "2-23"
        )
        self.assertAlmostEqual(r["rmse"], 0.272)
        self.assertEqual(r["n_fit_down_val_up_prev"], 5)
        self.assertEqual(r["mean_fit_rmse"], 3)
        self.assertTrue(
            all(
                x["mean_fit_rmse"] == "" and x["n_fit_down_val_up_prev"] == ""
                for x in bands
                if x["neutral"] or x["band"] != "2-23"
            )
        )
        self.assertTrue(all(x["n_fit_down_val_up_prev"] == "" for x in bands if x["step"] == 0))
        self.assertTrue(
            all(abs(x["delta_rmse"] - 0.2) < 1e-12 for x in contrasts if "_off-" in x["contrast"])
        )

    def test_receipts_and_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root, ref = Path(temp) / "run", Path(temp) / "ref"
            root.mkdir()
            ref.mkdir()
            (ref / "selection.json").write_text("{}", encoding="utf-8")
            (ref / "freeze.json").write_text("{}", encoding="utf-8")
            sha = hashlib.sha256(b"{}").hexdigest()
            truth = np.broadcast_to(np.arange(23.0)[:, None, None], (23, 12, 22)).copy()
            digest = {"issue_counts": score.tr.ISSUE_COUNTS}
            run = {
                "config": score.tr.CONFIG.to_dict(),
                "epoch": 4,
                "modes": ["full", "head"],
                "steps": list(score.tr.STEPS),
                "code_sha256": {"synthetic": "x"},
                "threads": 1,
                "data_digest": digest,
                "reference_selection_sha256": sha,
                "reference_freeze_sha256": sha,
            }
            (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
            selection = {"dev_artifacts": {"C": {}}}
            for seed in score.tr.SEEDS:
                d = ref / "dev" / "C" / str(seed)
                d.mkdir(parents=True)
                pred = np.broadcast_to(truth, (1, 2, 5) + truth.shape).copy()
                np.savez(
                    d / "dev.npz",
                    pred=pred,
                    truth=truth,
                    fit_rmse=np.ones((1, 2, 5)),
                    val_rmse=np.zeros((1, 2, 5)),
                )
                selection["dev_artifacts"]["C"][str(seed)] = {
                    "dev_sha256": hashlib.sha256((d / "dev.npz").read_bytes()).hexdigest()
                }
                for model in score.tr.MODELS:
                    d = root / "dev" / model / str(seed)
                    d.mkdir(parents=True)
                    np.savez(
                        d / "dev.npz",
                        pred=pred[0],
                        neutral=pred[0, :, 2],
                        truth=truth,
                        fit_rmse=np.ones((2, 5)),
                        val_rmse=np.zeros((2, 5)),
                    )
                    for name in score.tr.ARTIFACTS:
                        if name != "dev.npz":
                            (d / name).write_bytes(b"signed synthetic checkpoint")
                    artifacts = {
                        name: hashlib.sha256((d / name).read_bytes()).hexdigest()
                        for name in score.tr.ARTIFACTS
                    }
                    (d / "done.json").write_text(
                        json.dumps(
                            dict(
                                run,
                                model=model,
                                seed=seed,
                                artifacts=artifacts,
                                params=289245 + score.tr.EXTRA_PARAMS[model],
                                mode_trainable={
                                    "full": 289245 + score.tr.EXTRA_PARAMS[model],
                                    "head": 29201 + score.tr.EXTRA_PARAMS[model],
                                },
                            )
                        ),
                        encoding="utf-8",
                    )
            with (
                patch.object(score.tr, "_reference_json", return_value=(selection, sha)),
                patch.object(score.tr, "_code_digests", return_value={"synthetic": "x"}),
                patch.object(score.tr, "_reference", return_value=(digest, sha, sha, truth, 289245)),
                patch.object(score.legacy, "validate_data_digest", return_value=digest),
            ):
                records, y, selected, frozen = score.validate(root, ref)
                self.assertEqual((len(records), selected, frozen), (20, sha, sha))
                np.testing.assert_array_equal(y, truth)
                (root / "dev" / "E1" / "43" / "pre04.pt").write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    score.validate(root, ref)
                (root / "scores").mkdir()
                with self.assertRaises(ValueError):
                    score.run(root, ref, root / "scores")


if __name__ == "__main__":
    unittest.main()
