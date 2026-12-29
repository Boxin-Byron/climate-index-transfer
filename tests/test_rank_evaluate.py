"""Test a complete paired A/B/C assessment at one synthetic lead, season and seed."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(m) for m in ("numpy", "torch", "scipy")):
    import numpy as np
    import torch
    from ocean_rank import evaluate as e
else:
    e = None


@unittest.skipIf(e is None, "Numeric dependencies required")
class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e.train.original.configure()

    def test_gate(self):
        with TemporaryDirectory() as d, patch.object(e.train, "protocol", return_value="1" * 64):
            root = Path(d)
            selection = dict(chosen={}, protocol="1" * 64, development={})
            sh = e.base.seal(root, "selection", selection)
            with self.assertRaisesRegex(ValueError, "Invalid file inner_review"):
                e.verified(root, root)
            e.base.seal(
                root,
                "inner_review",
                dict(
                    version=1,
                    protocol="1" * 64,
                    selection=sh,
                    checker=e.base.digest(e.base.REPO / e.CODE[-1]),
                    models=7920,
                    states=15840,
                    predictions=1029600,
                    max_abs=1.1e-4,
                ),
            )
            with self.assertRaisesRegex(ValueError, "Independent inner"):
                e.verified(root, root)

    def test_cell_replay_and_integrity(self):
        rng = np.random.default_rng(9)
        soda = SimpleNamespace(
            wet=rng.random((1, 2, 24, 72)) > 0.2,
            lat=np.arange(-55, 65, 5),
            lon=np.arange(0, 360, 5),
            labels=rng.standard_normal((1, 100, 12)),
            fields=rng.standard_normal((1, 1224, 2, 24, 72), dtype=np.float32),
        )
        geom = e.grid.compile_grid(torch.from_numpy(soda.wet))
        proxies = e.attribution.thermal_patterns(soda)
        adj = e.train.original.Correction(np.zeros(16), np.ones(16), np.zeros(17))
        with TemporaryDirectory() as d:
            root, prior = Path(d) / "rank", Path(d) / "reference"
            lock = e.Frozen(dict(protocol="f" * 64), {}, {}, {}, {})
            recorded = {}
            for m in "ABC":
                key = e.cells.CellKey(m, 5, 7, 42)
                tag = e.geo.identifier(key)
                ep = e.train.target_epoch(key)
                fit, val = (
                    e.cells.extract_cell(soda, tuple(e.geo.SPLITS[s]), key)
                    for s in ("outer_fit", "outer_val")
                )
                for w in (2, 4, 8):
                    net = e.expanded(key, w).eval()
                    folder = e.geo.cell(prior, "develop", key) if w == 2 else e.train.folder(root, w, key)
                    folder.mkdir(parents=True)
                    name = f"pre{ep:02d}.pt"
                    if w > 2:
                        with torch.no_grad():
                            net.readout.weight[:, 2:].normal_(0, 0.05)
                    e.cells.save_state(folder / name, net)
                    h = e.base.digest(folder / name)
                    if w == 2:
                        head = e.assess.refit_arrays(net, fit, geom, "source")
                        raw = e.assess.measure(net, geom, fit, val, head, adj, proxies)
                        recorded[tag] = (raw, "d" * 64)
                        lock.heads[tag] = dict(mode="source", pre_epoch=ep, id=tag, pre_sha256=h)
                        lock.original[tag] = "d" * 64
                    else:
                        rec = dict(protocol=lock.control["protocol"], id=tag, rank=w, artifacts={name: h})
                        e.base.publish(folder / "done.json", e.base.encode(rec))
                        lock.index[f"r{w}/{tag}"] = e.base.digest(folder / "done.json")
            ctx = (root, prior, lock, soda, geom, e.probes.patterns(soda), proxies[1])

            def reference(prev, k, *_):
                return recorded[e.geo.identifier(k)]

            job = (42, 7, 5)
            with (
                patch.object(e.assess, "read_result", side_effect=reference),
                patch.object(e, "_CTX", ctx + (False,)),
            ):
                self.assertEqual(e.worker(job), job)
                with self.assertRaises(FileExistsError):
                    e.worker(job)
            with patch.object(e, "_CTX", ctx + (True,)):
                self.assertEqual(e.worker(job), job)
            expected = e.spec(root, lock, key)
            actual, rh = e.read(root, key, expected)
            self.assertEqual(expected["epoch"], 4)
            self.assertEqual(actual["thermal"].shape, (3, 6, 23))
            self.assertGreater(np.linalg.norm(actual["forecast"][2] - actual["truncated"][2]), 1e-6)
            with self.assertRaisesRegex(ValueError, "frozen model"):
                e.read(root, key, dict(expected, epoch=1), rh)
            path = e.assess.results_dir(root, key) / "predictions.npz"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                e.read(root, key, expected, rh)
            e.base.seal(root, "forecasts", {})
            with (
                patch.object(e, "_CTX", ctx + (True,)),
                self.assertRaisesRegex(ValueError, "already closed"),
            ):
                e.worker(job)
