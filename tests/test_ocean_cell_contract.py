"""Regression checks for task isolation and immutable training receipts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ocean_cell import contract as c

try:
    import numpy as np
except ImportError:
    np = None


class ContractTests(unittest.TestCase):
    def test_all_cells_and_namespace(self):
        keys = {c.key(*row) for row in c.tasks()}
        self.assertEqual(len(keys), 3 * 22 * 12 * 5)
        self.assertIn("A/L02/S01/42", keys)
        self.assertIn("C/L23/S12/46", keys)
        with TemporaryDirectory() as td:
            for t in [
                ("B", 1, 1, 42),
                ("A", 2, True, 42),
                ("A", 23, 13, 42),
                ("C", 23, 12, 47),
                ("../B", 3, 1, 42),
            ]:
                with self.assertRaises(ValueError):
                    c.cell_dir(td, "develop", *t)
            with self.assertRaises(ValueError):
                c.cell_dir(td, "dev", "A", 2, 1, 42)

    def test_seal_is_recoverable_but_conflicts_are_rejected(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            c.publish(root / "a.json", c.encode({"m": 5}))
            with self.assertRaises(ValueError):
                c.read_seal(root, "a")
            h = c.seal(root, "a", {"m": 5})
            self.assertEqual(c.read_seal(root, "a"), ({"m": 5}, h))
            self.assertEqual(c.seal(root, "a", {"m": 5}), h)
            with self.assertRaises(ValueError):
                c.seal(root, "a", {"m": 6})
            (root / "a.sha256").write_text("0" * 64)
            with self.assertRaises(ValueError):
                c.read_seal(root, "a")

    def test_invalid_json_receipts(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "done.json"
            for x in ('{"a":1,"a":1}', '{"b":1e999}', '{"c": NaN}', "[]"):
                p.write_text(x)
                with self.assertRaises(ValueError):
                    c.read_record(p)

    def test_frozen_configuration_and_selection(self):
        with (
            TemporaryDirectory() as td,
            patch.object(c, "runtime", return_value={"test": 1}),
            patch.object(c, "sources", return_value={"synthetic.py": "a" * 64}),
        ):
            root = Path(td)
            doc = c.definition()
            doc.update(
                runtime=c.runtime(),
                code_sha256=c.sources(),
                params=dict(A=1, B=2, C=3),
                archives={k: dict(name=k, sha256="c" * 64) for k in ("CMIP5", "SODA")},
            )
            h = c.seal(root, "protocol", doc)
            self.assertEqual(c.read_protocol(root), (doc, h))
            with patch.object(c, "sources", return_value={}):
                with self.assertRaisesRegex(ValueError, "Core source"):
                    c.read_protocol(root)
            with patch.object(c, "runtime", return_value={"test": 2}):
                with self.assertRaisesRegex(ValueError, "runtime"):
                    c.read_protocol(root)
            csv = root / "dev_summary.csv"
            csv.write_text("model,epoch\nA,1\n")
            sel = dict(
                protocol_sha256=h,
                primary="A",
                chosen={m: dict(pre_epoch=1, ft_epoch=0) for m in c.MODELS},
                dev_summary_sha256=c.digest(csv),
                development={c.key(*z): "d" * 64 for z in c.tasks()},
            )
            c.seal(root, "selection", sel)
            self.assertEqual(c.read_selection(root, h)[0], sel)
            with patch.object(c, "SEEDS", (42, 43)):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    c.read_selection(root, h)
            csv.write_text("substituted")
            with self.assertRaisesRegex(ValueError, "table changed"):
                c.read_selection(root, h)

    @unittest.skipIf(np is None, "NumPy unavailable")
    def test_finite_shapes_and_actual_score(self):
        config = dict(pre_epochs=[1, 2], ft_epochs=[0, 1, 2])
        expected = dict(
            pred=np.ones((2, 3, 23)),
            truth=np.zeros(23),
            fit_rmse=np.ones((2, 3)),
            val_rmse=np.ones((2, 3)),
            cmip_mse=np.zeros(2),
        )
        with TemporaryDirectory() as td:
            path = Path(td) / "dev.npz"
            np.savez(path, **expected)
            arrays = c.dev_arrays(path, c.digest(path), config)
            np.testing.assert_array_equal(arrays["pred"], expected["pred"])
            for bad in (
                dict(truth=np.zeros(22)),
                dict(truth=np.ones(23)),
                dict(cmip_mse=np.array([1.0, -1.0])),
                dict(fit_rmse=np.full((2, 3), np.nan)),
                dict(extra=np.ones(1)),
            ):
                np.savez(path, **dict(expected, **bad))
                with self.assertRaises(ValueError):
                    c.dev_arrays(path, c.digest(path), config)


if __name__ == "__main__":
    unittest.main()
