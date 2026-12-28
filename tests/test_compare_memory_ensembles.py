import unittest
import tempfile
import hashlib
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is unavailable")
class ComparisonTests(unittest.TestCase):
    def setUp(self):
        from scripts import compare_memory_ensembles as c

        self.c = c
        rng = np.random.default_rng(42)
        truth = rng.normal(size=(34, 12, 22))
        self.current = {
            "truth": truth,
            "Ham": truth + rng.normal(size=truth.shape),
            "B": truth[None] + rng.normal(scale=0.5, size=(40,) + truth.shape),
            "C": truth[None] + rng.normal(scale=0.7, size=(40,) + truth.shape),
        }
        self.old = {"Hu": truth[None] + rng.normal(scale=0.9, size=(5,) + truth.shape)}

    def test_cells_bands_and_paired_scores(self):
        cells, rows, stats = self.c.calculate(self.current, self.old, n_boot=20)
        self.assertEqual(len(cells), 528)
        self.assertEqual(len(rows), 32)
        row = next(r for r in rows if (r["model"], r["reference"], r["band"]) == ("B40", "Ham", "8-12"))
        self.assertEqual((row["lead_total"], row["season_total"], row["cell_total"]), (5, 12, 60))
        self.assertEqual((row["lead_wins"], row["season_wins"], row["cell_wins"]), (5, 12, 60))
        self.assertAlmostEqual(
            row["delta_rmse"], np.mean((stats["B40"]["rmse"] - stats["Ham"]["rmse"])[:, 6:11])
        )
        self.assertEqual(row["n_boot"], 20)

    def test_signed_payload_and_shape(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.npz"
            np.savez(path, x=np.ones((2, 3)))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.c.signed_arrays(path, digest, {"x": (2, 3)})
            with self.assertRaises(ValueError):
                self.c.signed_arrays(path, digest, {"x": (3, 2)})
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                self.c.signed_arrays(path, digest, {"x": (2, 3)})

    def test_input_order_and_pairing(self):
        from unittest.mock import patch

        c = self.c
        current = dict(self.current)
        old = {
            "B": current["B"][:5].copy(),
            "C": current["C"][:5].copy(),
            "Hu": self.old["Hu"],
            "Ham": current["Ham"],
            "truth": current["truth"],
        }
        summary = {
            "previous_audit_sha256": "",
            "predictions_sha256": "a",
            "shapes": {k: list(v.shape) for k, v in current.items()},
        }
        audit = {"models": ["B", "C", "Hu"], "artifact_digests": {"predictions_sha256": "b"}}
        with tempfile.TemporaryDirectory() as d:
            import json

            root, previous = Path(d) / "r", Path(d) / "p"
            (previous / "metadata").mkdir(parents=True)
            (previous / "metadata/audit.json").write_text(json.dumps(audit), encoding="utf-8")
            summary["previous_audit_sha256"] = hashlib.sha256(
                (previous / "metadata/audit.json").read_bytes()
            ).hexdigest()
            with (
                patch.object(c.replay, "verify_manifests", return_value=({}, summary)),
                patch.object(c, "signed_arrays", side_effect=[current, old]),
            ):
                c.inputs(root, previous)
            bad = dict(current, B=current["B"].copy())
            bad["B"][[0, 1]] = bad["B"][[1, 0]]
            with (
                patch.object(c.replay, "verify_manifests", return_value=({}, summary)),
                patch.object(c, "signed_arrays", side_effect=[bad, old]),
            ):
                with self.assertRaises(ValueError):
                    c.inputs(root, previous)
            bad = dict(old, truth=old["truth"][::-1])
            with (
                patch.object(c.replay, "verify_manifests", return_value=({}, summary)),
                patch.object(c, "signed_arrays", side_effect=[current, bad]),
            ):
                with self.assertRaises(ValueError):
                    c.inputs(root, previous)

    def test_constant_intermediate_does_not_invalidate_direct_comparison(self):
        import csv
        from unittest.mock import patch
        from ocean_memory import metrics

        c = self.c
        truth = self.current["truth"]
        current = dict(self.current, B=np.zeros_like(self.current["B"]))
        forecasts = {
            "B40": current["B"].mean(axis=0),
            "C40": current["C"].mean(axis=0),
            "Ham": current["Ham"],
        }
        stats = {name: metrics._cell_stats(pred, truth, np) for name, pred in forecasts.items()}
        masks = [(n, mask) for n, mask in c.score.masks() if n in {b[0] for b in metrics.BANDS}]
        intervals = {name: [((-0.1, 0.1), 0), ((-0.2, 0.2), 0)] for name, _ in masks}
        direct = []
        prior = []
        for band, mask in masks:
            direct.append(
                dict(
                    model="C40",
                    reference="Ham",
                    band=band,
                    delta_r=float(np.mean((stats["C40"]["r"] - stats["Ham"]["r"])[mask])),
                    delta_rmse=float(np.mean((stats["C40"]["rmse"] - stats["Ham"]["rmse"])[mask])),
                )
            )
            direct.append(
                dict(
                    model="B40",
                    reference="Ham",
                    band=band,
                    r_lo=-0.1,
                    r_hi=0.1,
                    rmse_lo=-0.2,
                    rmse_hi=0.2,
                    r_undefined_boot=0,
                    rmse_undefined_boot=0,
                )
            )
            for model, ref in (("B40", "Ham"), ("C40", "B40")):
                row = dict(
                    model=model,
                    reference=ref,
                    band=band,
                    n_boot=10000,
                    r_lo=-0.1,
                    r_hi=0.1,
                    rmse_lo=-0.2,
                    rmse_hi=0.2,
                    r_undefined_boot=0,
                    rmse_undefined_boot=0,
                )
                for metric in ("r", "rmse"):
                    v = float(np.mean((stats[model][metric] - stats[ref][metric])[mask]))
                    row["delta_" + metric] = "" if np.isnan(v) else v
                prior.append(row)
        self.assertTrue(np.isfinite(direct[0]["delta_r"]))
        self.assertEqual(prior[0]["delta_r"], "")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "member_scores").mkdir()
            with (root / "member_scores/comparisons.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(prior[0]))
                writer.writeheader()
                writer.writerows(prior)
            with (
                patch.object(c.score, "bootstrap_all", return_value=intervals),
                patch.object(c.replay, "bootstrap", return_value=intervals),
            ):
                c.check_prior(root, stats, direct, current)

    def test_dangling_output_symlink_is_rejected(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as d:
            root, old = Path(d) / "run", Path(d) / "old"
            with (
                patch.object(Path, "is_symlink", return_value=True),
                patch.object(self.c, "inputs") as inputs,
            ):
                with self.assertRaises(FileExistsError):
                    self.c.run(root, old, root / "member_context")
                inputs.assert_not_called()

    def test_circular_blocks(self):
        indices = self.c.block_indices(100)
        self.assertEqual(indices.shape, (100, 34))
        blocks = indices[:, :33].reshape(100, 11, 3)
        np.testing.assert_array_equal(blocks[:, :, 1], (blocks[:, :, 0] + 1) % 34)
        np.testing.assert_array_equal(blocks[:, :, 2], (blocks[:, :, 0] + 2) % 34)
        self.assertTrue(np.any((blocks[:, :, 0] == 33) & (blocks[:, :, 1] == 0)))


if __name__ == "__main__":
    unittest.main()
