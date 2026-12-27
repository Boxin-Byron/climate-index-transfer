"""Synthetic tests for fixed-checkpoint development retention diagnostics."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
    from torch import nn
    from ocean import data as dmod
except ImportError:
    np = torch = nn = dmod = None

from ocean import train as ot
from ocean_memory import training as mt
from scripts import memory_retention as mr


if nn is not None:
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Dropout(0.4))
            self.readout = nn.Linear(5, 22)
            self.unused = nn.Parameter(torch.tensor([2.0]))

        def forward(self, x, month, wet):
            return self.readout(self.backbone(x.mean(dim=(-1, -2)).flatten(1)))


def build(name, months=3):
    return Toy()


def transfer(model, mode):
    model.requires_grad_(True)
    if mode == "head":
        model.backbone.requires_grad_(False)
        model.unused.requires_grad_(False)


@unittest.skipUnless(torch is not None and dmod is not None, "requires NumPy, SciPy and PyTorch")
class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ot.configure_cpu(1)

    def test_groups_relative_norm_and_anchor(self):
        torch.manual_seed(42)
        model = build("B")
        groups = mr.parameter_groups(model, transfer)
        self.assertEqual(set(groups["backbone"]), {"unused", "backbone.0.weight", "backbone.0.bias"})
        self.assertEqual(set(groups["readout"]), {"readout.weight", "readout.bias"})
        self.assertTrue(model.training and model.backbone[2].training)
        initial = {name: p.detach().clone() for name, p in model.named_parameters()}
        denominators = [sum(initial[name].double().square().sum().item() for name in groups[group]) ** .5
                        for group in mr.GROUPS]
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_(initial[name] * 3)
        np.testing.assert_allclose(mr.relative_norms(model, initial, groups, denominators), [2, 2], rtol=1e-7)
        mr.anchor_step(model, initial, groups["backbone"])
        np.testing.assert_allclose(mr.relative_norms(model, initial, groups, denominators),
                                   [2 * 2 ** (-1 / 72), 2], rtol=1e-7)
        transfer(model, "full")
        cfg = mt.default_config_for("B")
        optimizer = mr.make_optimizer(model, "slow", cfg, groups)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [cfg.ft_lr / 5, cfg.ft_lr])
        self.assertEqual({group["weight_decay"] for group in optimizer.param_groups}, {cfg.weight_decay})

    def test_trajectory_matches_production_rng_and_both_modes(self):
        rng = np.random.default_rng(10)
        archive = dmod.Archive(name="SODA", fields=rng.normal(size=(1, 120, 2, 24, 72)).astype(np.float32),
                               labels=rng.normal(size=(1, 8, 12)).astype(np.float32),
                               wet=np.ones((1, 2, 24, 72), dtype=bool),
                               lat=np.arange(24), lon=np.arange(72))
        cfg = replace(mt.default_config_for("B"), ft_steps=(0, 2, 4))
        fit, val = dmod.make_issues(archive, 1, 3), dmod.make_issues(archive, 4, 6)
        fit_truth, val_truth = dmod.cube(fit, fit.y), dmod.cube(val, val.y)
        torch.manual_seed(42)
        probe = build("B")
        state = ot._cpu_state_dict(probe)
        groups = mr.parameter_groups(probe, transfer)
        results = [mr.trajectory("B", 42, strategy, cfg, build, transfer, state, groups,
                                 dmod, archive, fit, val, fit_truth, val_truth)
                   for strategy in mr.STRATEGIES]
        for strategy, result in zip(mr.STRATEGIES, results):
            np.testing.assert_array_equal(result["pred"][0], results[0]["pred"][0])
            np.testing.assert_array_equal(result["drift"][0], [0, 0])
            self.assertTrue((result["drift"][1:, 1] > 0).all())
        np.testing.assert_array_equal(results[1]["drift"][:, 0], 0)
        for mode, result in zip(("full", "head"), results[:2]):
            # Reference loop follows the original development trainer directly.
            torch.manual_seed(42)
            model = build("B")
            model.load_state_dict(state)
            _, _, flags, frozen, buffers = mt._configure_transfer(model, "B", mode, transfer)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=cfg.ft_lr, weight_decay=cfg.weight_decay)
            expected = [mt._evaluate_fit_and_val(model, dmod, archive, fit, val, fit_truth,
                                                  val_truth, cfg.batch_size, flags)]
            torch.manual_seed(ot.derive_torch_seed(42, "soda_torch"))
            step = epoch = 0
            while step < 4:
                epoch += 1
                shuffle = np.random.default_rng(ot.derive_seed(42, "soda_shuffle", epoch))
                for idx in ot.iter_epoch_batches(len(fit.origin), cfg.batch_size, shuffle):
                    mt._checked_train_step(model, optimizer, *ot._batch_to_cpu_tensors(dmod, archive, fit, idx),
                                           cfg.grad_clip, frozen_snapshot=frozen, buffer_snapshot=buffers,
                                           expected_training_flags=flags)
                    step += 1
                    if step in cfg.ft_steps:
                        expected.append(mt._evaluate_fit_and_val(model, dmod, archive, fit, val, fit_truth,
                                                                 val_truth, cfg.batch_size, flags))
                    if step == 4:
                        break
            np.testing.assert_array_equal(result["pred"], np.stack([x[0] for x in expected]))
            np.testing.assert_array_equal(result["fit_rmse"], [x[1] for x in expected])
            np.testing.assert_array_equal(result["val_rmse"], [x[2] for x in expected])

    @staticmethod
    def fake_arrays(seed=42):
        truth = np.broadcast_to(np.arange(23, dtype=np.float64)[:, None, None], mr.CUBE).copy()
        offset = np.arange(22, dtype=np.float64) / 100 + (seed - 44) * .01
        pred = np.empty((4, 5) + mr.CUBE, dtype=np.float64)
        fit_cells = np.ones((4, 5, 12, 22))
        for i in range(4):
            for j in range(5):
                pred[i, j] = truth + offset + (1 + j / (i + 1))
                fit_cells[i, j] *= 1 - j * .1
        vals = mr.rmse_cells(pred, truth)
        arrays = {"pred": pred, "truth": truth, "fit_rmse_cells": fit_cells, "val_rmse_cells": vals,
                  "fit_rmse": fit_cells.mean(axis=(-2, -1)), "val_rmse": vals.mean(axis=(-2, -1)),
                  "drift": np.zeros((4, 241, 2)), "replay_max_abs": np.zeros((2, 5, 3))}
        reference = {key: arrays[key][:2].copy() for key in mr.REPLAY_FIELDS}
        reference["truth"] = truth.copy()
        return arrays, reference

    def test_replay_refuses_both_modes_and_fit_or_validation_errors(self):
        arrays, reference = self.fake_arrays()
        mr.validate_arrays(arrays, reference)
        for key in mr.REPLAY_FIELDS:
            for mode in range(2):
                with self.subTest(key=key, mode=mode):
                    modified = {k: a.copy() for k, a in reference.items()}
                    modified[key][mode, 1] += 0.001
                    with self.assertRaisesRegex(ValueError, "replay differs"):
                        mr.replay_errors(arrays, modified)
        arrays["pred"][3, 0, 0, 0, 0] += 0.001
        arrays["val_rmse_cells"] = mr.rmse_cells(arrays["pred"], arrays["truth"])
        arrays["val_rmse"] = arrays["val_rmse_cells"].mean(axis=(-2, -1))
        with self.assertRaisesRegex(ValueError, "Cold starts"):
            mr.validate_arrays(arrays, reference)

    def test_complete_summary_and_no_overwrite_or_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "retention_summary.csv"
            receipt = {"data_sha256": {"SODA": "synthetic"}, "data_digest_sha256": "synthetic",
                       "soda_files": {},
                       "parameter_groups": {}, "parameter_counts": {}}
            def signed_job(root, model, seed):
                return receipt, self.fake_arrays(seed)[0]

            for model in mr.MODELS:
                dest = root / "retention" / model
                dest.mkdir(parents=True)
                for seed in mr.SEEDS:
                    for suffix in ("npz", "json"):
                        (dest / f"{seed}.{suffix}").touch()

            with mock.patch.object(mr, "read_retention", side_effect=signed_job):
                (root / "retention" / "B" / "42.npz").unlink()
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    mr.summarize(root, output)
                self.assertFalse(output.exists())
                (root / "retention" / "B" / "42.npz").touch()
                with self.assertRaisesRegex(ValueError, "Unexpected summary path"):
                    mr.summarize(root, root / "selection.json")
                rows = mr.summarize(root, output)
                self.assertEqual(len(rows), 4 * 4 * 5)
                row = next(r for r in rows if r["model"] == "B" and r["strategy"] == "slow" and r["step"] == 24)
                self.assertEqual(row["fit_down_val_up_prev"], 5)
                self.assertEqual(row["val_better_than_full"], 5)
                self.assertAlmostEqual(row["ensemble_val_rmse_8_19"], 1 + 1/3 + .115)
                self.assertAlmostEqual(row["ensemble_val_rmse_13_23"], 1 + 1/3 + .16)
                self.assertAlmostEqual(row["ensemble_val_r_all"], 1.0)
                original = output.read_bytes()
                with self.assertRaises(FileExistsError):
                    mr.summarize(root, output)
                self.assertEqual(output.read_bytes(), original)

    def test_development_signed_fixed_files_and_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            pre = path / "pre04.pt"
            pre.write_bytes(b"synthetic checkpoint")
            arrays, ref = self.fake_arrays()
            np.savez(path / "dev.npz", **{key: ref[key][None] for key in mr.REPLAY_FIELDS}, truth=ref["truth"])
            code, combined = mt.training_code_digests("B")
            archives = [dmod.Archive(name=name, fields=np.zeros((1, 1, 2, 24, 72), dtype=np.float32),
                                     labels=np.zeros((1, 1, 12), dtype=np.float32),
                                     wet=np.ones((1, 2, 24, 72), dtype=bool), lat=np.arange(24), lon=np.arange(72))
                        for name in ("CMIP5", "SODA")]
            data = ot.build_data_digest(archives, {"cmip5_train": 3, "soda_dev_train": 2, "soda_dev_val": 1})
            done = {"stage": "develop", "model": "B", "seed": 42, "epochs": [4], "modes": ["full", "head"],
                    "steps": list(mr.STEPS), "config": mt.default_config_for("B").to_dict(), "params": 1,
                    "threads": 1, "elapsed_sec": 0., "code_sha256": code, "code_digest": combined,
                    "data_digest": data, "data_sha256": {a: b["sha256"] for a, b in data["archives"].items()},
                    "pre_sha256": {"4": ot.sha256_file(pre)}, "dev_sha256": ot.sha256_file(path / "dev.npz")}
            done_path = path / "done.json"
            done_path.write_text(json.dumps(done), encoding="utf-8")
            _, _, source, loaded = mr.read_development(path, "B", 42)
            self.assertEqual(source["pre04.pt"], hashlib.sha256(pre.read_bytes()).hexdigest())
            np.testing.assert_array_equal(loaded["pred"], ref["pred"])
            pre.write_bytes(b"modified checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                mr.read_development(path, "B", 42)
            pre.write_bytes(b"synthetic checkpoint")
            done["config"]["ft_lr"] *= 2
            done_path.write_text(json.dumps(done), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Config mismatch"):
                mr.read_development(path, "B", 42)


if __name__ == "__main__":
    unittest.main()
