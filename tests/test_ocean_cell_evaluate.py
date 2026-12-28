"""Synthetic custody, model identity and historical window checks."""

from contextlib import ExitStack
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    from scipy.io import netcdf_file
except ImportError:
    np = torch = None

from ocean_cell import contract as c
from ocean_cell import evaluate as e

if torch is not None:
    from ocean import data, train
    from ocean_cell import models, training


def torch_bytes(state):
    output = io.BytesIO()
    torch.save(state, output)
    return output.getvalue()


def synthetic_archive():
    time = np.arange(456, dtype=np.float32)[None, :, None, None, None]
    fields = np.broadcast_to(time, (1, 456, 2, 24, 72)).copy()
    fields[:, :, 1] += 1000
    labels = np.arange(36 * 12, dtype=np.float32).reshape(1, 36, 12)
    wet = np.ones((1, 2, 24, 72), dtype=np.bool_)
    wet[0, 1, 1, 1] = False
    return data.Archive("GODAS", fields, labels, wet, np.arange(24), np.arange(72))


@unittest.skipIf(torch is None, "Synthetic evaluation requires NumPy, SciPy and Torch")
class EvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train.configure_cpu(1)

    def small_fixture(self, base, stack, ft_epoch=1):
        stack.enter_context(patch.object(c, "MODELS", ("A",)))
        stack.enter_context(patch.object(c, "LEADS", (2, 3)))
        stack.enter_context(patch.object(c, "SEASONS", (1,)))
        stack.enter_context(patch.object(c, "SEEDS", (42, 43)))
        root, old = base / "new", base / "old"
        root.mkdir()
        (old / "metadata").mkdir(parents=True)
        anchor = base / "audit-anchor.json"
        stack.enter_context(patch.object(e, "ANCHOR", str(anchor)))
        # Evaluation methods are real; the reduced fixture simply replaces the
        # full development recomputation with its synthetic signed selection.
        stack.enter_context(patch.object(e, "code_digests", return_value={"synthetic": "1" * 64}))
        params = {"A": c.param_count(models.build("A"))}
        doc = {
            **c.definition(),
            "code_sha256": c.sources(),
            "runtime": c.runtime(),
            "params": params,
            "archives": {k: {"name": k, "sha256": "2" * 64} for k in ("CMIP5", "SODA")},
        }
        protocol_sha = c.seal(root, "protocol", doc)
        (root / "dev_summary.csv").write_bytes(b"synthetic development summary\n")
        selection = {
            "protocol_sha256": protocol_sha,
            "dev_summary_sha256": c.digest(root / "dev_summary.csv"),
            "primary": "A",
            "chosen": {"A": {"pre_epoch": 1, "ft_epoch": ft_epoch}},
            "development": {},
        }
        pre_payloads = {}
        for index, task in enumerate(c.tasks()):
            torch.manual_seed(index + 13)
            pre = torch_bytes(models.build("A").state_dict())
            directory = c.cell_dir(root, "develop", *task)
            directory.mkdir(parents=True)
            pre_path = directory / "pre01.pt"
            pre_path.write_bytes(pre)
            prior = {"artifacts": {"pre01.pt": c.digest(pre_path)}}
            (directory / "done.json").write_bytes(c.encode(prior))
            identity = c.key(*task)
            selection["development"][identity] = c.digest(directory / "done.json")
            pre_payloads[identity] = (pre, prior["artifacts"]["pre01.pt"])
        sel_sha = c.seal(root, "selection", selection)
        selector = SimpleNamespace(verify_selection=lambda *_: (selection, sel_sha))
        stack.enter_context(patch.dict(sys.modules, {"ocean_cell.select": selector}))
        for task in c.tasks():
            model, lead, season, seed = task
            identity = c.key(*task)
            directory = c.cell_dir(root, "refit", *task)
            directory.mkdir(parents=True)
            (directory.parent / f".{seed}.lock").touch()
            payload, pre_sha = pre_payloads[identity]
            if ft_epoch:
                net = models.build(model)
                net.load_state_dict(torch.load(io.BytesIO(payload), weights_only=True))
                with torch.no_grad():
                    next(net.parameters()).add_(0.1)
                payload = torch_bytes(net.state_dict())
            (directory / "model.pt").write_bytes(payload)
            done = {
                "model": model,
                "lead": lead,
                "season": season,
                "seed": seed,
                "stage": "refit",
                "params": params[model],
                "threads": 1,
                "protocol_sha256": protocol_sha,
                "elapsed_sec": 1.0,
                "artifacts": {"model.pt": c.digest(directory / "model.pt")},
                "selection_sha256": sel_sha,
                "dev_done_sha256": selection["development"][identity],
                "pre_sha256": pre_sha,
                "pre_epoch": 1,
                "ft_epoch": ft_epoch,
            }
            (directory / "done.json").write_bytes(c.encode(done))
        audit = {
            "schema_version": 1,
            "models": ["A", "B", "C", "Hu"],
            "models_scored": ["A", "B", "C", "Hu", "Ham"],
            "seeds": list(c.SEEDS),
            "reviews": {
                k: True for k in ("selection_passed", "final_passed", "scores_pass", "physics_pass")
            },
            "time_ranges": {"godas_eval_rows": [2, 36], "godas_eval_target_years": "1984-2017"},
            "fixed_method": {"input_months": 3, "lead_range": [2, 23]},
            "artifact_digests": {k: "3" * 64 for k in e.BASELINE_DIGESTS},
        }
        anchor.write_bytes(c.encode(audit))
        (old / "metadata" / "audit.json").write_bytes(c.encode(audit).replace(b"\n", b"\r\n"))
        return root, old, doc, selection

    def test_freeze_without_historical_input_and_exact_signatures(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root, old, doc, selection = self.small_fixture(Path(tmp), stack)
            for module, function in (
                (e, "_baseline_predictions"),
                (e, "verify_godas_sources"),
                (data, "load_archive"),
            ):
                stack.enter_context(
                    patch.object(module, function, side_effect=AssertionError("early hindcast"))
                )
            frozen, sha = e.freeze_run(root, old)
            self.assertEqual(frozen["counts"], {"refit_models": 4})
            self.assertEqual(e.verify_freeze(root, old), (frozen, sha))
            payloads = e._read_frozen_refits(root, frozen, doc, selection)
            self.assertEqual(set(payloads), set(frozen["refit"]))
            self.assertFalse((old / "eval").exists())
            with self.assertRaises(FileExistsError):
                e.freeze_run(root, old)
            # Interrupted publication of the companion checksum is recoverable
            # only if the recomputed freeze record is byte-for-byte identical.
            (root / "freeze.sha256").unlink()
            self.assertEqual(e.freeze_run(root, old), (frozen, sha))
            self.assertEqual(e.verify_freeze(root, old), (frozen, sha))
            audit_path = old / "metadata" / "audit.json"
            before_audit = audit_path.read_bytes()
            audit, _ = c.read_record(audit_path)
            audit["artifact_digests"]["predictions_sha256"] = "f" * 64
            audit_path.write_bytes(c.encode(audit))
            with self.assertRaisesRegex(ValueError, "published audit"):
                e.verify_freeze(root, old)
            audit_path.write_bytes(before_audit)
            # The freeze digest itself remains valid; changed on-disk weights
            # must still be rejected before any historical read.
            path = c.cell_dir(root, "refit", "A", 2, 1, 42) / "model.pt"
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                e._read_frozen_refits(root, frozen, doc, selection)
            with patch.object(e, "_baseline_predictions", side_effect=AssertionError("early baseline")):
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    e.predict_run(root, old, Path(tmp), Path(tmp))

    def test_refit_tree_and_cross_cell_replacement_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root, old, _, _ = self.small_fixture(Path(tmp), stack)
            first = c.cell_dir(root, "refit", "A", 2, 1, 42)
            second = c.cell_dir(root, "refit", "A", 3, 1, 42)
            extra = first.parent / "47"
            extra.mkdir()
            with self.assertRaisesRegex(ValueError, "Unexpected refit artifact"):
                e.freeze_run(root, old)
            extra.rmdir()
            for name in ("model.pt", "done.json"):
                (first / name).write_bytes((second / name).read_bytes())
            with self.assertRaisesRegex(ValueError, "Cell identity mismatch"):
                e.freeze_run(root, old)
            self.assertFalse((root / "freeze.json").exists())

    def test_duplicate_resigned_weight_and_zero_epoch_drift(self):
        for ft_epoch in (0, 1):
            with (
                self.subTest(ft_epoch=ft_epoch),
                tempfile.TemporaryDirectory() as tmp,
                ExitStack() as stack,
            ):
                root, old, _, _ = self.small_fixture(Path(tmp), stack, ft_epoch)
                first = c.cell_dir(root, "refit", "A", 2, 1, 42)
                second = c.cell_dir(root, "refit", "A", 3, 1, 42)
                (first / "model.pt").write_bytes((second / "model.pt").read_bytes())
                done, _ = c.read_record(first / "done.json")
                done["artifacts"]["model.pt"] = c.digest(first / "model.pt")
                (first / "done.json").write_bytes(c.encode(done))
                expected = "Zero-update" if ft_epoch == 0 else "Duplicate refit model"
                with self.assertRaisesRegex(ValueError, expected):
                    e.freeze_run(root, old)

    def test_model_signature_checks_dtype_buffer_and_complex_state(self):
        a = models.build("A")
        restored = e.checked_model(torch_bytes(a.state_dict()), "A", c.param_count(a))
        self.assertFalse(restored.training)
        self.assertTrue(any(v.is_complex() for v in restored.state_dict().values()))
        state = a.state_dict()
        key = next(k for k, v in state.items() if v.dtype == torch.float32)
        state[key] = state[key].double()
        with self.assertRaisesRegex(ValueError, "Invalid model tensor"):
            e.checked_model(torch_bytes(state), "A", c.param_count(a))
        b = models.build("B")
        state = b.state_dict()
        buffer = next(iter(dict(b.named_buffers())))
        state[buffer] = state[buffer] + 1
        with self.assertRaisesRegex(ValueError, "Fixed model buffer changed"):
            e.checked_model(torch_bytes(state), "B", c.param_count(b))

    def test_predictions_use_every_identity_and_causal_window(self):
        archive = synthetic_archive()
        issues = data.make_issues(archive, 2, 36, months=3)
        truth = np.broadcast_to(archive.labels[0, 2:36, :, None], e.CUBE)
        np.testing.assert_array_equal(e.check_truth(archive, issues, truth), truth)
        with self.assertRaisesRegex(ValueError, "truth differ"):
            e.check_truth(archive, issues, truth + 1)
        offsets = {
            c.key(model, lead, season, seed): index
            for index, (model, lead, season, seed) in enumerate(c.tasks())
        }
        fake_frozen = {"refit": {name: {} for name in offsets}}

        # The toy forecast deliberately reads both endpoints of the three-month
        # window and both wet flags, plus a coefficient unique to each cell.
        def toy_predict(offset, cell, batch_size):
            x, wet = cell.x.numpy(), cell.wet.numpy()
            values = x[:, 0, 0, 0, 0] + 2 * x[:, 2, 1, 0, 0] + wet[:, 0, 0, 0] + 7 * wet[:, 1, 1, 1]
            return values + offset, 0.0

        payloads = dict(offsets)
        with (
            patch.object(e, "checked_model", side_effect=lambda payload, *_: payload),
            patch.object(training, "predict", side_effect=toy_predict),
        ):
            got = e.predict_cells(archive, issues, fake_frozen, payloads, dict(A=1, B=1, C=1), truth)
        self.assertEqual(set(got), set(c.MODELS))
        self.assertFalse(payloads)
        for model, lead, season, seed in c.tasks():
            origin = 24 + 12 * np.arange(2, 36) + season - lead
            expected = origin - 2 + 2 * (origin + 1000) + 1 + offsets[c.key(model, lead, season, seed)]
            np.testing.assert_array_equal(got[model][seed - 42, :, season - 1, lead - 2], expected)

    def test_baseline_arrays_only_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp)
            (old / "eval").mkdir()
            array = np.zeros((5,) + e.CUBE, dtype=np.float32)
            truth = np.zeros(e.CUBE, dtype=np.float32)
            path = old / "eval" / "predictions.npz"
            np.savez(path, A=array + 1, B=array + 2, C=array + 3, Hu=array + 4, Ham=truth, truth=truth)
            receipt = {
                "models": ["A", "B", "C", "Hu"],
                "artifact_digests": {"predictions_sha256": c.digest(path)},
            }
            got = e._baseline_predictions(old, receipt)
            self.assertEqual(set(got), {"Hu", "Ham", "truth"})
            self.assertTrue((got["Hu"] == 4).all())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                e._baseline_predictions(old, receipt)

    def test_prediction_command_publishes_only_new_cells_and_authorized_baselines(self):
        from ocean import evaluate as legacy

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root, old = Path(tmp) / "new", Path(tmp) / "old"
            root.mkdir()
            (old / "eval").mkdir(parents=True)
            archive = synthetic_archive()
            truth = np.broadcast_to(archive.labels[0, 2:36, :, None], e.CUBE).copy()
            ham = truth + 0.25
            hu = np.stack([truth + seed for seed in c.SEEDS])
            original = old / "eval" / "predictions.npz"
            np.savez(original, A=hu + 100, B=hu + 200, C=hu + 300, Hu=hu, truth=truth, Ham=ham)
            baseline = {
                "models": ["A", "B", "C", "Hu"],
                "audit_sha256": "a" * 64,
                "artifact_digests": {"predictions_sha256": c.digest(original)},
            }
            frozen = {
                "primary": "A",
                "selection_sha256": "b" * 64,
                "protocol_sha256": "c" * 64,
                "baseline": baseline,
                "code_sha256": {"synthetic": "d" * 64},
                "counts": {"refit_models": 3960},
            }
            new = {model: hu + index for index, model in enumerate(c.MODELS)}
            freeze_sha = "e" * 64
            doc = {"params": {m: 1 for m in c.MODELS}}
            for module, name, value in (
                (e, "verify_freeze", (frozen, freeze_sha)),
                (e, "_read_frozen_refits", {}),
                (c, "read_protocol", (doc, frozen["protocol_sha256"])),
                (c, "read_selection", ({}, frozen["selection_sha256"])),
                (c, "read_seal", (frozen, freeze_sha)),
                (e, "code_digests", frozen["code_sha256"]),
                (e, "baseline_receipt", baseline),
                (e, "verify_godas_sources", {}),
                (data, "load_archive", archive),
                (legacy, "load_ham_forecasts", ham),
                (legacy, "verify_ham_scores", {"passed": True}),
                (e, "predict_cells", new),
            ):
                stack.enter_context(patch.object(module, name, return_value=value))
            summary = e.predict_run(root, old, Path(tmp), Path(tmp))
            output = root / "eval" / "predictions.npz"
            self.assertEqual(summary["predictions_sha256"], c.digest(output))
            self.assertEqual(
                summary["counts"],
                {"refit_models": 3960, "unique_windows": 429, "years": 34, "forecast_points": 134640},
            )
            with np.load(output, allow_pickle=False) as arrays:
                self.assertEqual(set(arrays.files), {"A", "B", "C", "Hu", "Ham", "truth"})
                for name in c.MODELS:
                    np.testing.assert_array_equal(arrays[name], new[name])
                for name, expected in (("Hu", hu), ("Ham", ham), ("truth", truth)):
                    np.testing.assert_array_equal(arrays[name], expected)

    def test_prediction_publication_partial_recovery_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = {"freeze_sha256": "a" * 64}
            arrays = {"truth": np.zeros(e.CUBE, dtype=np.float32)}
            publish = c.publish

            def fail_summary(path, payload):
                if path.name == "summary.json":
                    raise OSError("intentional interruption")
                return publish(path, payload)

            with patch.object(c, "publish", side_effect=fail_summary):
                with self.assertRaisesRegex(OSError, "interruption"):
                    e._publish_predictions(root, arrays, summary)
            archive = root / "eval" / "predictions.npz"
            before = archive.read_bytes()
            with self.assertRaisesRegex(ValueError, "Conflicting sealed artifact"):
                e._publish_predictions(root, {"truth": arrays["truth"] + 1}, summary)
            self.assertEqual(archive.read_bytes(), before)
            final = e._publish_predictions(root, arrays, summary)
            self.assertEqual(final["predictions_sha256"], hashlib.sha256(before).hexdigest())
            with self.assertRaisesRegex(ValueError, "already complete"):
                e._publish_predictions(root, arrays, summary)
            self.assertEqual(archive.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
