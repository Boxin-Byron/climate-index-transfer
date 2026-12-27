"""Synthetic tests for the independent routing receipt and replay."""

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation import replay_routing as audit

try:
    import numpy as np
    import torch
    from ocean import data as od
    from ocean_routing import score
except ImportError:  # bare Python discovery
    np = torch = od = score = None


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def synthetic_records():
    rng = np.random.default_rng(32)
    y = np.broadcast_to(rng.normal(size=(23, 12, 1)), audit.CUBE).copy()
    records = {}
    for mid, model in enumerate(audit.ALL_MODELS):
        for seed in audit.SEEDS:
            pred = y + rng.normal(size=(2, 5) + audit.CUBE) * (0.15 + 0.1 * mid)
            pred[1, 0] = pred[0, 0]
            neutral = pred[:, 2] + 0.1
            if model == "E0":
                # A non-binary-representable constant must remain undefined.
                pred[:, 2, :, 0, 0] = 0.1
                neutral[:, :, 0, 0] = 0.1
            fit = np.tile(np.arange(5.0, 0.0, -1), (2, 1))
            val = np.sqrt(np.mean((pred - y) ** 2, axis=2)).mean(axis=(2, 3))
            records[model, seed] = dict(pred=pred, neutral=neutral, truth=y, fit_rmse=fit, val_rmse=val)
    return records, y


def synthetic_manifest():
    archives = {}
    for name, members, rows in (("CMIP5", 21, 141), ("SODA", 1, 100)):
        shapes = (
            (members, rows * 12 + 24, 2, 24, 72),
            (members, rows, 12),
            (members, 2, 24, 72),
            (24,),
            (72,),
        )
        fields = {}
        lines = [f"archive={name}\n"]
        for i, (key, shape, dtype) in enumerate(
            zip(audit.rm.ARRAY_NAMES, shapes, ("float32", "float32", "bool", "float32", "float32"))
        ):
            sha = hashlib.sha256(f"{name}{i}".encode()).hexdigest()
            fields[key] = dict(shape=list(shape), dtype=dtype, sha256=sha)
            lines.append(f"{key}:{list(shape)}:{dtype}:{sha}\n")
        archives[name] = dict(name=name, arrays=fields, sha256=audit.rm.hash_lines(lines))
    counts = audit.rm.DEV_COUNTS
    lines = [f"archive:{k}:{archives[k]['sha256']}\n" for k in sorted(archives)]
    lines.extend(f"issues:{k}:{counts[k]}\n" for k in sorted(counts))
    return dict(archives=archives, issue_counts=counts, sha256=audit.rm.hash_lines(lines))


def synthetic_receipts(base, records, truth):
    root, reference = base / "run", base / "reference"
    root.mkdir()
    reference.mkdir()
    manifest = synthetic_manifest()
    source_shas = {k: v["sha256"] for k, v in manifest["archives"].items()}
    code = {name: audit.rm.hash_file(audit.rm.REPO / name) for name in audit.CODE}
    c_paths = audit.rm.CORE | {
        "ocean_memory/__init__.py",
        "ocean_memory/training.py",
        "ocean_memory/controls.py",
    }
    c_code = {k: code[k] for k in c_paths}
    c_code_sha = audit.rm.hash_lines(f"{k}:{c_code[k]}\n" for k in sorted(c_code))
    config = audit.rm.config((4,))
    (reference / "dev_summary.csv").write_text("signed synthetic summary\n", encoding="utf-8")
    selection = dict(
        schema_version=1,
        seeds=list(audit.SEEDS),
        params={"C": audit.C_PARAMS},
        runs={
            label: dict(model="C", mode=mode, epoch=4, step=72)
            for label, mode in (("CR", "full"), ("CH", "head"))
        },
        data_digest=manifest,
        data_sha256=source_shas,
        dev_summary_sha256=audit.rm.hash_file(reference / "dev_summary.csv"),
        truth_sha256=hashlib.sha256(np.ascontiguousarray(truth, dtype="<f4").tobytes()).hexdigest(),
        files={},
        dev_artifacts={"C": {}},
    )
    for seed in audit.SEEDS:
        prefix = f"dev/C/{seed}"
        directory = reference / prefix
        directory.mkdir(parents=True)
        arrays = records["C", seed]
        np.savez(
            directory / "dev.npz",
            truth=truth,
            **{k: arrays[k][None] for k in ("pred", "fit_rmse", "val_rmse")},
        )
        (directory / "pre04.pt").write_bytes(b"signed synthetic reference weights")
        pre = audit.rm.hash_file(directory / "pre04.pt")
        dev = audit.rm.hash_file(directory / "dev.npz")
        done = dict(
            stage="develop",
            model="C",
            seed=seed,
            config=config,
            epochs=[4],
            modes=list(audit.MODES),
            steps=list(audit.STEPS),
            threads=1,
            data_digest=manifest,
            data_sha256=source_shas,
            dev_sha256=dev,
            pre_sha256={"4": pre},
            code_sha256=c_code,
            code_digest=c_code_sha,
            params=audit.C_PARAMS,
            trainable=audit.C_PARAMS,
            elapsed_sec=1.0,
            mode_trainable=dict(full=audit.C_PARAMS, head=audit.C_HEAD),
            pred_shape=list((1, 2, 5) + audit.CUBE),
            truth_shape=list(audit.CUBE),
        )
        write_json(directory / "done.json", done)
        done_sha = audit.rm.hash_file(directory / "done.json")
        selection["files"].update(
            {
                f"{prefix}/{name}": sha
                for name, sha in [("pre04.pt", pre), ("dev.npz", dev), ("done.json", done_sha)]
            }
        )
        selection["dev_artifacts"]["C"][str(seed)] = dict(
            done_sha256=done_sha, dev_sha256=dev, pre_sha256={"4": pre}
        )
    write_json(reference / "selection.json", selection)
    selection_sha = audit.rm.hash_file(reference / "selection.json")
    freeze = dict(
        schema_version=1,
        selection_sha256=selection_sha,
        seeds=list(audit.SEEDS),
        runs=selection["runs"],
        dev_summary_sha256=selection["dev_summary_sha256"],
    )
    write_json(reference / "freeze.json", freeze)
    freeze_sha = audit.rm.hash_file(reference / "freeze.json")
    run = dict(
        config=config,
        epoch=4,
        modes=list(audit.MODES),
        steps=list(audit.STEPS),
        data_digest=manifest,
        reference_selection_sha256=selection_sha,
        reference_freeze_sha256=freeze_sha,
        code_sha256=code,
        threads=1,
        runtime=dict(python="3.9", numpy="1.21", torch="2.6", machine="x86_64"),
    )
    write_json(root / "run.json", run)
    for model in audit.MODELS:
        for seed in audit.SEEDS:
            directory = root / "dev" / model / str(seed)
            directory.mkdir(parents=True)
            np.savez(directory / "dev.npz", **records[model, seed])
            for name in audit.ARTIFACTS[:-1]:
                (directory / name).write_bytes(b"signed synthetic routing weights")
            artifacts = {name: audit.rm.hash_file(directory / name) for name in audit.ARTIFACTS}
            extra = audit.EXTRA[model]
            done = dict(
                run,
                model=model,
                seed=seed,
                artifacts=artifacts,
                params=audit.C_PARAMS + extra,
                mode_trainable=dict(full=audit.C_PARAMS + extra, head=audit.C_HEAD + extra),
                elapsed_sec=1.0,
                cmip5_sec=0.5,
                resumed=False,
            )
            write_json(directory / "done.json", done)
    return root, reference, selection_sha, freeze_sha


@unittest.skipUnless(np is not None, "NumPy/PyTorch/SciPy not installed")
class ReplayRoutingTests(unittest.TestCase):
    def test_independent_calendar_windows(self):
        origins, slots = audit.calendar_indices()
        np.testing.assert_array_equal(origins, np.arange(926, 1223))
        fields = np.broadcast_to(
            np.arange(1224, dtype=np.float32)[None, :, None, None, None], (1, 1224, 2, 24, 72)
        )
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        labels = np.arange(1200, dtype=np.float32).reshape(1, 100, 12)
        archive = od.Archive("SODA", fields, labels, wet, od.EXPECTED_LAT, od.EXPECTED_LON)
        issues = od.make_issues(archive, 77, 100, months=3)
        self.assertTrue(np.array_equal(origins, issues.origin))
        self.assertEqual((origins[slots[0, 0, -1]], origins[slots[-1, -1, 0]]), (926, 1222))
        self.assertEqual(len(np.unique(slots)), 297)
        seen = []

        def network(x, month, mask, *, neutral=False):
            last = x[:, -1, 0, 0, 0]
            self.assertTrue(torch.equal(x[:, 0, 0, 0, 0], last - 2))
            self.assertTrue(torch.equal(x[:, 1, 0, 0, 0], last - 1))
            self.assertTrue(torch.equal(month, last.long() % 12))
            self.assertTrue(mask.all())
            seen.extend(last.tolist())
            return last[:, None] + torch.arange(2, 24) + (10 if neutral else 0)

        result = audit.forecast(network, archive, origins, slots, 32)
        direct = od.cube(issues, origins[:, None] + np.arange(2, 24))
        np.testing.assert_array_equal(result, direct)
        np.testing.assert_array_equal(seen, origins)
        np.testing.assert_array_equal(
            audit.forecast(network, archive, origins, slots, 51, neutral=True), direct + 10
        )
        np.testing.assert_array_equal(
            od.cube(issues, issues.y), np.repeat(labels[0, 77:100, :, None], 22, axis=2)
        )

    def test_receipts_and_tampering(self):
        records, truth = synthetic_records()
        with tempfile.TemporaryDirectory() as temp:
            root, ref, selection_sha, freeze_sha = synthetic_receipts(Path(temp), records, truth)
            got, y, members, receipt, _, signatures = audit.receive(root, ref)
            self.assertEqual((len(got), len(members)), (20, 15))
            np.testing.assert_array_equal(y, truth)
            self.assertEqual(
                receipt,
                dict(
                    reference_selection_sha256=selection_sha,
                    reference_freeze_sha256=freeze_sha,
                    members=15,
                    reference_members=5,
                ),
            )
            self.assertGreaterEqual(len(signatures), 120)
            weight = root / "dev/E2/46/full072.pt"
            original = weight.read_bytes()
            weight.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                audit.receive(root, ref)
            weight.write_bytes(original)
            c_weight = ref / "dev/C/42/pre04.pt"
            original = c_weight.read_bytes()
            c_weight.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                audit.receive(root, ref)
            c_weight.write_bytes(original)
            done = root / "dev/E0/42/done.json"
            payload = json.loads(done.read_text(encoding="utf-8"))
            payload["config"]["ft_lr"] = 0.0002
            write_json(done, payload)
            with self.assertRaises(ValueError):
                audit.receive(root, ref)

    def test_production_tables_and_degenerate_values(self):
        records, truth = synthetic_records()
        idx = audit.block_indices(19)
        sha = "b" * 64
        receipt = dict(
            reference_selection_sha256=sha, reference_freeze_sha256=sha, members=15, reference_members=5
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            root.mkdir()
            directory = root / "scores"
            # Link against the production table writer, using fewer draws only
            # here to keep this integration test small.
            with (
                patch.object(score, "validate", return_value=(records, truth, sha, sha)),
                patch.object(score, "indices", return_value=idx),
            ):
                score.run(root, Path(temp) / "ref", directory)
            got = audit.score_audit(directory, records, truth, receipt, idx)
            self.assertEqual(got[:3], (184, 1056, 64))
            bands, cells, contrasts = audit.calculate(records, truth, idx)
            cell = next(r for r in cells if r["model"] == "E0" and r["season"] == 1 and r["lead"] == 2)
            self.assertTrue(np.isnan(cell["r"]))
            self.assertEqual(cell["sd_ratio"], 0.0)
            contrast = next(
                r
                for r in contrasts
                if r["mode"] == "full" and r["contrast"] == "E0-C" and r["band"] == "2-23"
            )
            self.assertEqual(contrast["r_undefined_draws"], len(idx))
            self.assertEqual(contrast["r_low"], None)
            cell_file = directory / "cells.csv"
            payload = cell_file.read_text(encoding="utf-8")
            cell_file.write_text(payload.replace("E0,1,2,12,", "E0,1,2,11,", 1), encoding="utf-8")
            with self.assertRaises(ValueError):
                audit.score_audit(directory, records, truth, receipt, idx)

    def test_all_bootstrap_draws_against_direct_pairing(self):
        idx = audit.block_indices()
        self.assertEqual(idx.shape, (10000, 23))
        np.testing.assert_array_equal(idx, score.indices())
        y = np.arange(23.0, dtype=np.float64)[:, None, None]
        predictions = {
            name: y + np.sin(y * (i + 1))
            for i, name in enumerate(("C", "E0", "E1", "E2", "E0_off", "E1_off", "E2_off"))
        }
        predictions["E0_off"] = np.full_like(y, 0.1)
        mask = np.ones((1, 1), dtype=bool)
        result = audit.intervals(predictions, y, {"one": mask}, idx)
        direct = score.bootstrap(predictions["E2"], predictions["C"], y, mask, idx)
        for metric in ("r", "rmse"):
            np.testing.assert_allclose(
                result["E2", "C", "one", metric][:2], direct[metric][:2], rtol=0, atol=1e-12
            )
            self.assertEqual(result["E2", "C", "one", metric][2], direct[metric][2])
        self.assertEqual(result["E0_off", "E0", "one", "r"], (None, None, 10000))

    def test_hand_calculation_and_strict_gate_tie(self):
        y = np.array([1.0, 2.0, 3.0])[:, None, None]
        actual = audit.metrics(2 * y, y)
        # The three residuals are 1,2,3 and both centered sequences are
        # proportional, with population deviations sqrt(2/3) and twice that.
        self.assertAlmostEqual(float(actual["r"][0, 0]), 1.0)
        self.assertAlmostEqual(float(actual["rmse"][0, 0]), math.sqrt(14 / 3))
        self.assertEqual(float(actual["bias"][0, 0]), 2.0)
        self.assertEqual(float(actual["sd_ratio"][0, 0]), 2.0)
        fixed = np.full_like(y, 0.1)
        self.assertTrue(np.isnan(audit.metrics(y, fixed)["r"]).all())
        self.assertTrue(np.isnan(audit.metrics(y, fixed)["sd_ratio"]).all())
        self.assertTrue(np.isnan(audit.metrics(fixed, y)["r"]).all())
        self.assertEqual(float(audit.metrics(fixed, y)["sd_ratio"][0, 0]), 0.0)

        # A positive affine transformation preserves Pearson r exactly in real
        # arithmetic, but switching float64 reduction order can create a false
        # gain at the strictly positive gate while RMSE genuinely improves.
        rng = np.random.default_rng(66)
        truth = rng.normal(size=audit.CUBE)
        control = 2 * truth + rng.normal(size=audit.CUBE)
        candidate = 0.53 * control + 0.1
        independent, published = [], []
        for band in audit.BANDS[:3]:
            mask = audit.band_masks()[band]
            a = audit.band_values(audit.metrics(candidate, truth), mask)
            b = audit.band_values(audit.metrics(control, truth), mask)
            sa, sb = score.band_stats(candidate, truth, mask), score.band_stats(control, truth, mask)
            independent.append((a["r"] - b["r"], a["rmse"] - b["rmse"]))
            published.append((sa["r"] - sb["r"], sa["rmse"] - sb["rmse"]))
        np.testing.assert_array_equal(independent, published)
        self.assertTrue(all(abs(r) < 1e-15 and rmse < 0 for r, rmse in independent))
        self.assertEqual(
            all(r > 0 and rmse < 0 for r, rmse in independent),
            all(r > 0 and rmse < 0 for r, rmse in published),
        )

    def test_state_receipt_and_private_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / "weights.pt"
            model = torch.nn.Linear(2, 1)
            torch.save(model.state_dict(), state)
            sha = audit.rm.hash_file(state)
            audit.install_state(model, state, sha)
            with self.assertRaises(ValueError):
                audit.install_state(model, state, "a" * 64)
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                patch.object(audit, "audit", side_effect=ValueError(str(state))),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                self.assertEqual(audit.main(["--root", "RUN", "--reference", "R2", "--data", "data"]), 1)
            self.assertNotIn(str(state), stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")

    def test_all_signed_forward_states_and_neutral(self):
        from ocean_routing import models

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Parameter(torch.zeros(()))
                self.head = torch.nn.Parameter(torch.zeros(()))
                self.register_buffer("fixed", torch.ones(()))

            def forward(self, x, month, wet, *, neutral=False):
                last = x[:, -1, 0, 0, 0]
                raw = last + self.encoder + self.fixed
                if not neutral:
                    raw = raw + self.head
                return raw[:, None] + torch.arange(2, 24)

        fields = np.broadcast_to(
            np.arange(1224, dtype=np.float32)[None, :, None, None, None], (1, 1224, 2, 1, 1)
        )
        labels = np.arange(1200, dtype=np.float32).reshape(1, 100, 12)
        truth = np.repeat(labels[0, 77:100, :, None], 22, axis=2)
        archive = SimpleNamespace(fields=fields, labels=labels, wet=np.ones((1, 2, 1, 1), bool))
        origins, slots = audit.calendar_indices()
        expected = origins[slots] + np.arange(2, 24) + 1
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            members, records = {}, {}
            for model in audit.MODELS:
                for seed in audit.SEEDS:
                    directory = root / "dev" / model / str(seed)
                    directory.mkdir(parents=True)
                    net = Toy()
                    torch.save(net.state_dict(), directory / "pre04.pt")
                    pred, off = np.zeros((2, 5) + audit.CUBE), np.zeros((2,) + audit.CUBE)
                    for mi, mode in enumerate(audit.MODES):
                        for step in (72, 240):
                            e, h = (1.0 if mode == "full" else 0.0), float(step) / 8
                            net.encoder.data.fill_(e)
                            net.head.data.fill_(h)
                            torch.save(net.state_dict(), directory / f"{mode}{step:03d}.pt")
                            pred[mi, audit.STEPS.index(step)] = expected + e + h
                            if step == 72:
                                off[mi] = expected + e
                    artifacts = {
                        name: audit.rm.hash_file(directory / name) for name in audit.ARTIFACTS[:-1]
                    }
                    members[model, seed] = dict(
                        params=2, mode_trainable=dict(full=2, head=1), artifacts=artifacts
                    )
                    records[model, seed] = dict(pred=pred, neutral=off)
            with patch.object(models, "build", side_effect=lambda *args, **kwargs: Toy()):
                self.assertEqual(
                    audit.replay(root, archive, truth, records, members, 32), (60, 30, 297, 0.0, 0.0)
                )
                records["E2", 46]["neutral"][1, 0, 0, 0] += 0.001
                with self.assertRaisesRegex(ValueError, "neutral replay exceeds tolerance"):
                    audit.replay(root, archive, truth, records, members, 32)


if __name__ == "__main__":
    unittest.main()
