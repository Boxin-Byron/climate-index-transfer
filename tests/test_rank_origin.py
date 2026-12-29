"""Synthetic checks of month assignment, paired differences and balanced coverage."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if all(importlib.util.find_spec(k) for k in ("torch", "numpy", "scipy")):
    import numpy as np
    from ocean_rank import origin
else:
    origin = None


@unittest.skipIf(origin is None, "Numeric dependencies required")
class InputCalendar(unittest.TestCase):
    def test_learning_evidence_matches_primary(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            base = origin.base
            base.publish(root / "learning.csv", b"example\n")
            sha = base.seal(
                root,
                "learning",
                dict(
                    version=1,
                    rows=54,
                    inner_review="fit",
                    code=origin.geo.hashes(origin.learning.CODE),
                    csv=base.digest(root / "learning.csv"),
                ),
            )
            base.seal(
                root,
                "learning_review",
                dict(
                    version=1,
                    learning=sha,
                    rows=54,
                    checker=base.digest(base.REPO / "validation/check_rank_learning.py"),
                    dependencies=origin.geo.hashes(("validation/check_geo_scores.py",)),
                ),
            )
            with self.assertRaisesRegex(ValueError, "Different learning"):
                origin.inputs(root, {"inner_review": "different"})

    def test_centers_include_cross_year(self):
        s, l = origin.season_lead(4, (2, 23))
        self.assertEqual((s[5] + 1, l[5] + 2), (10, 7))
        self.assertEqual((s[7] + 1, l[7] + 2), (12, 9))
        self.assertEqual(origin.season_lead(12, (2, 2))[0][0], 0)
        for band in origin.BANDS[1:3]:
            for month in range(1, 13):
                s, l = origin.season_lead(month, band)
                self.assertEqual(set(s), set(range(12)))
                self.assertEqual((min(l), max(l)), (band[0] - 2, band[1] - 2))

    def test_only_april_changes(self):
        y = np.broadcast_to(np.arange(15.0)[:, None, None], (15, 12, 22))
        forecasts = np.broadcast_to(y, (3, 3, *y.shape)).copy()
        for start in range(1, 13):
            for lead in range(2, 24):
                if (start + 1 - lead + 12 * 3) % 12 == 4:
                    forecasts[1:, :, :, start - 1, lead - 2] += 0.1
        rows = origin.tables(y, forecasts, "1930-1944", draws=10)
        self.assertEqual(len(rows), 288)
        for row in rows:
            change = 0.1 if row["month"] == 4 else 0.0
            for name in ("median_delta", "delta_rmse", "leave_lead_min", "leave_lead_max", "lo", "hi"):
                self.assertAlmostEqual(row[name], change)
            self.assertAlmostEqual(row["delta_centered"], 0)
            self.assertAlmostEqual(row["delta_bias2"], change**2)
            self.assertAlmostEqual(row["delta_r"], 0)
