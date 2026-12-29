"""Verify the mapping from cell receipts to the public score grid."""

import importlib.util
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

if all(importlib.util.find_spec(s) for s in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_shift import report as r
else:
    r = None


@unittest.skipIf(r is None, "Numeric dependencies required")
class Report(unittest.TestCase):
    def test_seed_and_epoch_positions(self):
        a = dict(
            truth=np.empty((88, 12, 22)),
            forecast=np.empty((3, 4, 5, 88, 12, 22)),
            member_pred=np.zeros((3, 4, 5, 2, 1, 1, 12, 6)),
        )
        q = r.cells.CellKey("A", 23, 12, 42)
        p = np.broadcast_to(np.arange(4.0)[:, None], (4, 88))
        r.record(a, "main", q, dict(truth=np.arange(88), forecast=p))
        np.testing.assert_array_equal(a["forecast"][0, :, 0, :, 11, 21], p)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            r.record(a, "main", r.cells.CellKey("B", 23, 12, 43), dict(truth=np.zeros(88)))
        r.record(
            a, "members", r.cells.CellKey("C", 13, 4, 46), dict(forecast=np.arange(8).reshape(4, 2, 1, 1))
        )
        self.assertEqual(a["member_pred"][2, 3, 4, 1, 0, 0, 3, 3], 7)
        self.assertEqual(np.count_nonzero(a["member_pred"]), 7)

    def test_unsigned_or_incomplete_forecasts_refused(self):
        with (
            TemporaryDirectory() as d,
            patch.object(r.predict, "frozen", return_value=({}, {}, None, None)),
        ):
            root = Path(d)
            r.base.seal(root, "forecasts", dict(version=1, control={}, index={}))
            with self.assertRaisesRegex(ValueError, "coverage"):
                r.verified(root, None, None)
