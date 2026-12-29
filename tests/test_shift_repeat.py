"""The trajectory replay checks actual training metadata, losses and tensors."""

import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path

if all(importlib.util.find_spec(k) for k in ("numpy", "torch", "scipy")):
    import numpy as np
    from ocean_shift import repeat as r
else:
    r = None


@unittest.skipIf(r is None, "Numeric dependencies required")
class Repeat(unittest.TestCase):
    def test_repeated_receipts(self):
        index = {
            g + "/" + r.base.key(m, 13, 12, 42): m + "-original" for g in r.ex.SETS for m in r.geo.MODELS
        }
        with patch.object(r, "compare", return_value="replayed") as check:
            result = r.evidence(Path("run"), "design", index, "selection")
        self.assertEqual(check.call_count, 6)
        self.assertEqual(result["receipts"], index)
        self.assertEqual(result["copies"], dict.fromkeys(index, "replayed"))

    def test_mismatch_fails(self):
        key = r.cells.CellKey("C", 13, 12, 42)
        args = Path("a"), Path("b"), "main", key, "f" * 64, "e" * 64
        rec = {"draws": "x", "files": {"P1.pt": "sha"}}
        a = rec, "a", dict(train_mse=np.ones(4))
        with patch.object(r.ex, "receipt", side_effect=(a, (dict(rec, draws="y"), "a", a[2]))):
            with self.assertRaisesRegex(ValueError, "metadata"):
                r.compare(*args)
        with patch.object(r.ex, "receipt", side_effect=(a, (rec, "b", dict(train_mse=np.zeros(4))))):
            with self.assertRaisesRegex(ValueError, "trace"):
                r.compare(*args)
        different = r.ex.instantiate(key)
        different.readout.bias.detach().add_(0.25)
        with (
            patch.object(r.ex, "receipt", return_value=a),
            patch.object(r.ex, "files", return_value=("P1.pt",)),
            patch.object(r.ex, "prediction_state", side_effect=(r.ex.instantiate(key), different)),
        ):
            with self.assertRaisesRegex(ValueError, "tensor"):
                r.compare(*args)
