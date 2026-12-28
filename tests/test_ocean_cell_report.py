import io
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from ocean_cell import report
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy or dependencies unavailable")
class ReportTests(unittest.TestCase):
    def test_calendar_and_constant(self):
        # Every target month has an absolute month index; a perfect forecast
        # gives exact 6/12 month changes even across the year boundary.
        t = np.empty((34, 12, 22), dtype="float64")
        for y in range(34):
            for s in range(12):
                t[y, s, :] = y * 12 + s
        pred = {k: t.copy() for k in report.NAMES}
        rows = report.evolution(pred, t)
        for row in rows:
            self.assertEqual(row["change_rmse"], 0)
            self.assertEqual(row["change_r_valid_cells"], 0)
        self.assertEqual(rows[0]["gap_months"], 6)
        self.assertEqual(rows[-1]["gap_months"], 12)

    def test_absolute_month_pairing(self):
        t = np.empty((34, 12, 22))
        for y in range(34):
            for s in range(12):
                t[y, s, :] = (12 * y + s) ** 2
        pred = {k: 2 * t for k in report.NAMES}
        rows = report.evolution(pred, t)
        row = next(r for r in rows if r["model"] == "A" and r["gap_months"] == 6 and r["band"] == "8-19")
        expected = []
        for s in range(12):
            months = np.arange(34) * 12 + s
            months = months[months >= 6]
            difference = months**2 - (months - 6) ** 2
            expected.append(np.sqrt(np.mean(difference**2)))
        self.assertAlmostEqual(row["change_rmse"], np.mean(expected), places=9)
        self.assertEqual(row["n_pairs"], (6 * 33 + 6 * 34) * 12)

    def test_strict_wins(self):
        a = {"r": np.ones((12, 22)), "rmse": np.ones((12, 22))}
        b = {"r": np.ones((12, 22)), "rmse": np.ones((12, 22))}
        a["r"][0, 0] = np.nan
        got = report.counts(a, b, report.masks()["2-6"])
        self.assertEqual(got["cell_wins"], 0)
        self.assertEqual(got["r_cell_wins"], 0)
        self.assertEqual(got["cell_total"], 60)
        a["r"][:] = 2
        a["rmse"][:] = 0
        got = report.counts(a, b, report.masks()["2-6"])
        self.assertEqual(got["cell_wins"], 60)
        self.assertEqual(got["lead_wins"], 5)
        self.assertEqual(got["season_wins"], 12)

    def test_payload_tamper(self):
        from ocean_cell import contract as c

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p"
            path.write_bytes(b"valid")
            sha = hashlib.sha256(b"valid").hexdigest()
            self.assertEqual(c.checked_bytes(path, sha), b"valid")
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.checked_bytes(path, sha)

    def test_synthetic_end_to_end_and_tamper(self):
        from unittest import mock
        from ocean_cell import contract as c

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            protocol = c.definition()
            protocol["code_sha256"] = {}
            ph = c.seal(root, "protocol", protocol)
            baseline = {"audit_sha256": "a" * 64, "artifact_digests": {"predictions_sha256": "b" * 64}}
            refit = {
                c.key(*t): {
                    "done_sha256": hashlib.sha256(("done" + c.key(*t)).encode()).hexdigest(),
                    "model_sha256": hashlib.sha256(c.key(*t).encode()).hexdigest(),
                }
                for t in c.tasks()
            }
            frozen = dict(
                protocol_sha256=ph,
                selection_sha256="c" * 64,
                primary="A",
                code_sha256={},
                baseline=baseline,
                models=list(c.MODELS),
                leads=list(c.LEADS),
                seasons=list(c.SEASONS),
                seeds=list(c.SEEDS),
                refit=refit,
            )
            fh = c.seal(root, "freeze", frozen)
            rng = np.random.default_rng(42)
            truth = np.broadcast_to(rng.normal(size=(34, 12, 1)).astype("float32"), (34, 12, 22)).copy()
            arrays = {"truth": truth, "Ham": (truth + rng.normal(size=truth.shape) * 0.3).astype("float32")}
            for name in ("A", "B", "C", "Hu"):
                arrays[name] = (truth[None] + rng.normal(size=(5, 34, 12, 22)) * 0.4).astype("float32")
            (root / "eval").mkdir()
            np.savez_compressed(root / "eval" / "predictions.npz", **arrays)
            digest = hashlib.sha256((root / "eval" / "predictions.npz").read_bytes()).hexdigest()
            summary = dict(
                protocol_sha256=ph,
                freeze_sha256=fh,
                selection_sha256="c" * 64,
                primary="A",
                code_sha256={},
                baseline_audit_sha256="a" * 64,
                baseline_predictions_sha256="b" * 64,
                predictions_sha256=digest,
                shapes={k: list(v.shape) for k, v in arrays.items()},
            )
            (root / "eval" / "summary.json").write_bytes(c.encode(summary))
            report.m.run_metrics(arrays, None, "A", root / "scores", n_boot=8, seed=20261226)
            original = report.comparisons
            with mock.patch.object(report, "comparisons", side_effect=lambda p, t, s: original(p, t, s, 8)):
                report.run(root, root / "details")
            self.assertEqual(
                {p.name for p in (root / "details").iterdir()},
                {"comparisons.csv", "skills.csv", "evolution.csv"},
            )
            with self.assertRaises(ValueError):
                report.run(root, root / "details")
            payload = root / "eval" / "predictions.npz"
            payload.write_bytes(payload.read_bytes() + b"tampered")
            with self.assertRaises(ValueError):
                report.load(root)

    def test_bootstrap_degenerate(self):
        t = np.zeros((34, 12, 22))
        pred = {k: t.copy() for k in report.NAMES}
        stats = {k: report.m._cell_stats(t, t, np) for k in report.NAMES}
        rows = report.comparisons(pred, t, stats, n_boot=4)
        self.assertTrue(all(math.isnan(r["r_lo"]) and r["r_n_undef_boot"] == 4 for r in rows))


import math

if __name__ == "__main__":
    unittest.main()
