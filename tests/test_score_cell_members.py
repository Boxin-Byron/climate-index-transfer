import unittest
import tempfile
import hashlib
from pathlib import Path
from unittest import mock
import importlib.util

if importlib.util.find_spec("numpy") is None:
    score = None
else:
    import numpy as np
    from scripts import score_cell_members as score


@unittest.skipIf(score is None, "NumPy unavailable")
class Tests(unittest.TestCase):
    def test_signed_end_to_end_and_tampering(self):
        from ocean_cell import contract as c, evaluate as e

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "root"
            root.mkdir()
            out = Path(d) / "supp"
            out.mkdir()
            (root / "eval").mkdir()
            code = c.sources()
            protocol = c.definition()
            protocol["code_sha256"] = code
            ph = c.seal(root, "protocol", protocol)
            choice = {"pre_epoch": 1, "ft_epoch": 0}
            selection = {
                "protocol_sha256": ph,
                "selector_sha256": c.digest(c.REPO / "ocean_cell/select.py"),
                "primary": "A",
                "chosen": {k: choice for k in c.MODELS},
            }
            sh = c.seal(root, "selection", selection)
            refs = {
                c.key(*t): {"done_sha256": "a" * 64, "model_sha256": "b" * 64, "pre_sha256": "c" * 64}
                for t in c.tasks()
            }
            main = {
                "protocol_sha256": ph,
                "selection_sha256": sh,
                "primary": "A",
                "code_sha256": e.code_digests(protocol),
                "refit": {k: {x: v[x] for x in ("done_sha256", "model_sha256")} for k, v in refs.items()},
                "baseline": {
                    "audit_sha256": "d" * 64,
                    "artifact_digests": {"predictions_sha256": "e" * 64},
                },
            }
            mh = c.seal(root, "freeze", main)
            paths = set(c.CORE) | {
                "ocean_cell/select.py",
                "ocean_cell/evaluate.py",
                "ocean/evaluate.py",
                "scripts/cell_members.py",
                "scripts/cell_batch.py",
            }
            lock = {
                "root": str(root),
                "protocol_sha256": ph,
                "selection_sha256": sh,
                "primary": "A",
                "chosen": choice,
                "seeds": list(range(42, 82)),
                "original_refits": refs,
                "code_sha256": {x: c.digest(c.REPO / x) for x in paths},
            }
            lh = c.seal(out, "lock", lock)
            entry = {
                k: "a" * 64
                for k in (
                    "done_sha256",
                    "pre_sha256",
                    "model_sha256",
                    "pre_state_sha256",
                    "model_state_sha256",
                )
            }
            frozen = {
                "version": 1,
                "lock_sha256": lh,
                "primary": "A",
                "chosen": choice,
                "seeds": list(range(42, 82)),
                "counts": {"extra_cells": 9240, "replay_cells": 36},
            }
            for family, leads, seeds in (("cells", c.LEADS, range(47, 82)), ("replay", (2, 13, 23), (42,))):
                frozen[family] = {
                    f"A/L{l:02d}/S{s:02d}/{seed}": entry for l in leads for s in c.SEASONS for seed in seeds
                }
            fh = c.seal(out, "freeze", frozen)
            rng = np.random.default_rng(10)
            truth = rng.normal(size=(34, 12, 22)).astype("float32")
            pred = np.repeat(truth[None], 5, axis=0)
            old = {"truth": truth, "Ham": truth, "Hu": pred, "A": pred, "B": pred, "C": pred}
            np.savez_compressed(root / "eval" / "predictions.npz", **old)
            osh = hashlib.sha256((root / "eval" / "predictions.npz").read_bytes()).hexdigest()
            original = {
                "freeze_sha256": mh,
                "protocol_sha256": ph,
                "selection_sha256": sh,
                "primary": "A",
                "code_sha256": main["code_sha256"],
                "baseline_audit_sha256": "d" * 64,
                "baseline_predictions_sha256": "e" * 64,
                "predictions_sha256": osh,
                "godas_data_sha256": "f" * 64,
                "godas_source_hashes": {},
            }
            (root / "eval" / "summary.json").write_bytes(c.encode(original))
            oh = c.digest(root / "eval" / "summary.json")
            new = {"pred": np.repeat(truth[None], 40, axis=0), "truth": truth, "Ham": truth, "Hu": pred}
            np.savez_compressed(out / "predictions.npz", **new)
            nsh = c.digest(out / "predictions.npz")
            receipt = {
                "version": 1,
                "lock_sha256": lh,
                "freeze_sha256": fh,
                "primary": "A",
                "seeds": list(range(42, 82)),
                "threads": 1,
                "batch_size": 32,
                "protocol_sha256": ph,
                "selection_sha256": sh,
                "original_freeze_sha256": mh,
                "original_summary_sha256": oh,
                "original_predictions_sha256": osh,
                "godas_data_sha256": "f" * 64,
                "godas_source_hashes": {},
                "shapes": {k: list(v.shape) for k, v in new.items()},
                "predictions_sha256": nsh,
            }
            (out / "predictions.json").write_bytes(c.encode(receipt))
            original_calculate = score.calculate
            with mock.patch.object(
                score, "calculate", side_effect=lambda p, a: original_calculate(p, a, n_boot=4)
            ):
                with mock.patch.object(score.csv, "DictWriter", side_effect=RuntimeError("write failed")):
                    with self.assertRaises(RuntimeError):
                        score.run(root, out)
                self.assertFalse((root / "members").exists())
                self.assertFalse(list(root.glob(".members-*")))
                score.run(root, out)
            self.assertEqual(
                {x.name for x in (root / "members").iterdir()},
                {"bands.csv", "cells.csv", "axes.csv", "comparisons.csv"},
            )
            with self.assertRaises(ValueError):
                score.run(root, out)
            path = out / "predictions.npz"
            path.write_bytes(path.read_bytes() + b"bad")
            with self.assertRaises(ValueError):
                score.load(root, out)

    def test_aggregates_and_strict_ties(self):
        rng = np.random.default_rng(1)
        truth = rng.normal(size=(34, 12, 22)).astype("float32")
        a = dict(
            truth=truth,
            Ham=truth.copy(),
            Hu=np.repeat(truth[None], 5, axis=0),
            pred=np.repeat(truth[None], 40, axis=0),
        )
        tables = score.calculate("B", a, n_boot=8)
        self.assertEqual(len(tables["bands"]), 12 * 8)
        self.assertEqual(len(tables["cells"]), 4 * 264)
        self.assertEqual(len(tables["axes"]), 4 * 34)
        self.assertEqual(len(tables["comparisons"]), 3 * 8)
        self.assertTrue(all(r["cell_wins"] == 0 and r["delta_rmse"] == 0 for r in tables["comparisons"]))
        self.assertTrue(all(r["model"] == "B40" for r in tables["comparisons"]))
        self.assertIn("B seeds 77-81", {r["model"] for r in tables["bands"]})


if __name__ == "__main__":
    unittest.main()
