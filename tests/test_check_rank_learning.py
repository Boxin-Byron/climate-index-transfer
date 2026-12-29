"""Synthetic checks of signed inner learning summaries; no real run data."""

import csv
import hashlib
import importlib.util
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from validation import check_rank_learning as check


NUMPY = importlib.util.find_spec("numpy") is not None
if NUMPY:
    import numpy as np


class Seals(unittest.TestCase):
    def test_review_and_learning_artifact_binding(self):
        from ocean_cell import contract as base

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            repo = Path(tmp) / "repo"
            for name in check.SOURCE_FILES | {"validation/replay_rank_inner.py"}:
                source = repo / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(name.encode())
            ph, sh = "a" * 64, "b" * 64
            ih = base.seal(
                root,
                "inner_review",
                dict(
                    version=1,
                    protocol=ph,
                    selection=sh,
                    checker=base.digest(repo / "validation/replay_rank_inner.py"),
                    models=7920,
                    states=15840,
                    predictions=1029600,
                    max_abs=1e-5,
                ),
            )
            self.assertEqual(check.review(root, ph, sh, repo), ih)
            with self.assertRaisesRegex(ValueError, "review fields"):
                check.review(root, sh, ph, repo)
            (root / "learning.csv").write_bytes(b"synthetic table\n")
            lh = base.seal(
                root,
                "learning",
                dict(
                    version=1,
                    inner_review=ih,
                    rows=check.ROWS,
                    code={name: base.digest(repo / name) for name in check.SOURCE_FILES},
                    csv=base.digest(root / "learning.csv"),
                ),
            )
            self.assertEqual(check.learning(root, ih, repo), (lh, b"synthetic table\n"))
            (root / "learning.csv").write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                check.learning(root, ih, repo)
            (root / "learning.csv").write_bytes(b"synthetic table\n")
            (repo / "ocean_geo/skill.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "learning seal differs"):
                check.learning(root, ih, repo)


@unittest.skipUnless(NUMPY, "NumPy required")
class Numeric(unittest.TestCase):
    def test_review_binds_score_checker_dependency_before_and_after(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, previous, repo = (Path(tmp) / name for name in ("run", "previous", "repo"))
            for width in (4, 8):
                (root / f"r{width}").mkdir(parents=True)
            previous.mkdir()
            dependency = "validation/check_geo_scores.py"
            source = repo / dependency
            source.parent.mkdir(parents=True)
            source.write_bytes(b"checker snapshot")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            selection = dict(chosen=check.rank.schedule())
            with (
                patch.object(check.rank, "attest", return_value=("p", "s", selection, {}, {})),
                patch.object(check, "review", return_value="i"),
                patch.object(check, "learning", return_value=("l", b"csv")),
                patch.object(check.raw, "check_tree"),
                patch.object(check, "collect", return_value=(None, None, None, 8e-7)),
                patch.object(check, "calculate", return_value=[{}] * 54),
                patch("validation.check_geo_scores.check_table") as table,
            ):
                doc = check.run(root, previous, repo)
                self.assertEqual(doc["dependencies"], {dependency: digest})
                table.side_effect = lambda *args: source.write_bytes(b"modified mid-review")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    check.run(root, previous, repo)

    def test_seed_first_cell_first_two_period_metrics_and_row_order(self):
        from validation.check_geo_scores import check_table

        truth = np.broadcast_to(np.arange(65, dtype=float)[:, None], (65, 12))
        pred = np.empty((3, 3, 2, 5, 65, 12, 22), float)
        lead_bias = np.arange(22) - 2
        member_bias = np.arange(5) - 2
        pred[..., :50, :, :] = (
            truth[:50, :, None] + lead_bias + member_bias[None, None, None, :, None, None, None]
        )
        pred[..., 50:, :, :] = (
            2 * truth[50:, :, None] + lead_bias + member_bias[None, None, None, :, None, None, None]
        )
        # One constant cell has undefined r regardless of the valid remaining cells.
        pred[2, 2, 1, :, :50, 0, 0] = 0.1
        losses = np.broadcast_to(
            np.arange(4)[None, None, None, :, None, None] + np.arange(22), (3, 3, 5, 4, 12, 22)
        )
        rows = check.calculate(pred, losses, truth, check.rank.schedule())
        expected_order = [
            (model, width, band, epoch)
            for model in "ABC"
            for width in (2, 4, 8)
            for band in ("2-6", "7-12", "13-23")
            for epoch in (1, 4)
        ]
        self.assertEqual(
            [tuple(r[k] for k in ("model", "width", "band", "epoch")) for r in rows], expected_order
        )
        first = rows[0]
        self.assertEqual(
            list(first),
            [
                "model",
                "width",
                "band",
                "epoch",
                "locked",
                "n_cells",
                "cmip_mse",
                "early_rmse",
                "early_r",
                "early_bias",
                "early_sd_ratio",
                "late_rmse",
                "late_r",
                "late_bias",
                "late_sd_ratio",
            ],
        )
        self.assertEqual(first["locked"], 1)
        self.assertEqual(first["n_cells"], 60)
        self.assertEqual(first["cmip_mse"], 2)
        self.assertEqual(first["early_rmse"], 6 / 5)
        self.assertAlmostEqual(first["early_bias"], 0)
        self.assertAlmostEqual(first["early_r"], 1)
        self.assertAlmostEqual(first["early_sd_ratio"], 1)
        observed = np.arange(50, 65)[:, None]
        self.assertAlmostEqual(
            first["late_rmse"], np.sqrt(((observed + lead_bias[:5]) ** 2).mean(axis=0)).mean()
        )
        self.assertAlmostEqual(first["late_bias"], 57)
        self.assertAlmostEqual(first["late_sd_ratio"], 2)
        self.assertAlmostEqual(first["late_r"], 1)
        self.assertEqual(rows[1]["cmip_mse"], 5)
        self.assertEqual(rows[1]["locked"], 0)
        self.assertEqual(rows[19]["locked"], 1)
        self.assertTrue(math.isnan(rows[-5]["early_r"]))

        def payload(items):
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            for row in items:
                writer.writerow(
                    {k: "" if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}
                )
            return stream.getvalue().encode()

        check_table(payload(rows), rows, "learning")
        altered = list(rows)
        altered[0] = dict(first, early_rmse=2.0)
        with self.assertRaisesRegex(ValueError, "early_rmse"):
            check_table(payload(altered), rows, "learning")
        with self.assertRaisesRegex(ValueError, "epoch"):
            check_table(payload([rows[1], rows[0]] + rows[2:]), rows, "learning")

    def test_collect_compares_signed_cell_truth_and_retains_max_initial_error(self):
        truth = np.arange(65, dtype=float)
        old = dict(truth=truth, base=np.zeros((2, 65)), epoch_mse=np.arange(4, dtype=float))
        ref = dict(
            development={"A/L02/S01/42": "a"},
            truth_sha256=hashlib.sha256(truth.astype("<f4").tobytes()).hexdigest(),
        )
        selection = dict(development={f"r{width}/A/L02/S01/42": str(width) for width in (4, 8)})
        with (
            patch.object(check.inner, "MODELS", ("A",)),
            patch.object(check.inner, "LEADS", (2,)),
            patch.object(check.inner, "SEASONS", (1,)),
            patch.object(check.inner, "SEEDS", (42,)),
            patch.object(check.inner, "receipt", return_value=(None, None, old)),
        ):

            def read_fit(root, ph, width, task, sha):
                arrays = dict(truth=truth, forecast=np.full((2, 65), width), epoch_mse=np.full(4, width))
                return None, dict(initial_error=width * 1e-7), arrays

            with patch.object(check.rank, "read_fit", side_effect=read_fit):
                forecasts, losses, y, maximum = check.collect(
                    Path("run"), Path("previous"), "p", selection, ref
                )
                np.testing.assert_array_equal(forecasts[0, :, 0, 0, 0, 0, 0], [0, 4, 8])
                np.testing.assert_array_equal(losses[0, :, 0, 0, 0, 0], [0, 4, 8])
                np.testing.assert_array_equal(y[:, 0], truth)
                self.assertEqual(maximum, 8e-7)
            corrupted = dict(truth=truth + 1, forecast=np.zeros((2, 65)), epoch_mse=np.ones(4))
            with patch.object(check.rank, "read_fit", return_value=(None, {"initial_error": 0}, corrupted)):
                with self.assertRaisesRegex(ValueError, "rank target differs"):
                    check.collect(Path("run"), Path("previous"), "p", selection, ref)


if __name__ == "__main__":
    unittest.main()
