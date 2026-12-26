"""Unit tests for ocean.train (bare-Python safe, synthetic-only, CPU-only)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest

import ocean.train as train_mod

try:
    import numpy as np
except ImportError:  # pragma: no cover - bare Python CI stage
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - bare Python CI stage
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

HAS_NUMPY = np is not None
HAS_TORCH = torch is not None
HAS_ML = HAS_NUMPY and HAS_TORCH


if HAS_ML:

    @dataclass
    class FakeArchive:
        name: str
        fields: Any
        labels: Any
        wet: Any
        lat: Any
        lon: Any

    @dataclass
    class FakeIssues:
        member: Any
        origin: Any
        row: Any
        season: Any
        valid: Any
        y: Any
        first: int
        stop: int
        months: int

    class FakeDataModule:
        """In-memory implementation of the ocean.data contract for unit tests."""

        def __init__(
            self,
            cmip5_members: int = 2,
            cmip5_rows: int = 8,
            soda_rows: int = 16,
            seed: int = 1234,
            dry_fill: float = 0.0,
        ) -> None:
            rng = np.random.default_rng(seed)
            self.loaded: List[str] = []
            self.batch_history: Dict[str, List[Any]] = {}
            self.archives: Dict[str, FakeArchive] = {
                "CMIP5": self._make_archive("CMIP5", cmip5_members, cmip5_rows, rng, dry_fill),
                "SODA": self._make_archive("SODA", 1, soda_rows, rng, dry_fill),
            }

        @staticmethod
        def _make_archive(
            name: str,
            members: int,
            rows: int,
            rng: Any,
            dry_fill: float,
        ) -> FakeArchive:
            n_time = 12 * rows + 24
            fields = rng.normal(loc=0.15, scale=0.8, size=(members, n_time, 2, 24, 72)).astype(
                np.float32
            )
            labels = rng.normal(loc=0.05, scale=0.9, size=(members, rows, 12)).astype(np.float32)
            wet = np.ones((members, 2, 24, 72), dtype=np.bool_)
            # Distinct static masks per channel.
            wet[:, 0, 0, :12] = False
            wet[:, 1, -1, -12:] = False
            for m in range(members):
                for c in range(2):
                    fields[m, :, c, ~wet[m, c]] = np.float32(dry_fill)
            lat = np.linspace(-55.0, 60.0, 24, dtype=np.float32)
            lon = np.linspace(0.0, 355.0, 72, dtype=np.float32)
            return FakeArchive(
                name=name,
                fields=np.ascontiguousarray(fields),
                labels=np.ascontiguousarray(labels),
                wet=np.ascontiguousarray(wet),
                lat=lat,
                lon=lon,
            )

        def load_archive(self, data: Path, name: str) -> FakeArchive:
            self.loaded.append(str(name))
            if name not in self.archives:
                raise AssertionError(f"Unexpected archive load requested: {name!r}")
            return self.archives[name]

        def make_issues(
            self,
            archive: FakeArchive,
            first: int,
            stop: int,
            months: int = 3,
        ) -> FakeIssues:
            n_members = archive.fields.shape[0]
            # Group by (member, origin) in chronological order.
            slots: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
            for m in range(n_members):
                for r in range(first, stop):
                    for k in range(12):
                        t = 24 + 12 * r + k
                        for lead_idx in range(22):
                            lead = lead_idx + 2
                            origin = t + 1 - lead
                            if origin < months - 1:
                                continue
                            slots.setdefault((m, origin), []).append((lead_idx, r, k))
            keys = sorted(slots.keys())
            n = len(keys)
            member = np.empty((n,), dtype=np.int64)
            origin_arr = np.empty((n,), dtype=np.int64)
            row = np.full((n, 22), -1, dtype=np.int64)
            season = np.full((n, 22), -1, dtype=np.int64)
            valid = np.zeros((n, 22), dtype=np.bool_)
            y = np.zeros((n, 22), dtype=np.float32)
            for i, (m, orig) in enumerate(keys):
                member[i] = m
                origin_arr[i] = orig
                for lead_idx, r, k in slots[(m, orig)]:
                    row[i, lead_idx] = r
                    season[i, lead_idx] = k
                    valid[i, lead_idx] = True
                    y[i, lead_idx] = archive.labels[m, r, k]
            return FakeIssues(
                member=member,
                origin=origin_arr,
                row=row,
                season=season,
                valid=valid,
                y=y,
                first=int(first),
                stop=int(stop),
                months=int(months),
            )

        def batch(
            self,
            archive: FakeArchive,
            issues: FakeIssues,
            indices: Any,
        ) -> Tuple[Any, Any, Any, Any, Any]:
            idx = np.asarray(indices)
            if idx.ndim != 1 or idx.dtype != np.int64:
                raise AssertionError(f"Expected 1D int64 indices, got shape={idx.shape}, dtype={idx.dtype}")
            self.batch_history.setdefault(archive.name, []).append(idx.copy())
            b = len(idx)
            t_len = issues.months
            x = np.empty((b, t_len, 2, 24, 72), dtype=np.float32)
            month = np.empty((b,), dtype=np.int64)
            wet = np.empty((b, 2, 24, 72), dtype=np.bool_)
            for j, row_i in enumerate(idx):
                m = int(issues.member[row_i])
                orig = int(issues.origin[row_i])
                x[j] = archive.fields[m, orig - t_len + 1 : orig + 1]
                month[j] = orig % 12
                wet[j] = archive.wet[m]
            y = np.ascontiguousarray(issues.y[idx], dtype=np.float32)
            valid = np.ascontiguousarray(issues.valid[idx], dtype=np.bool_)
            return (
                np.ascontiguousarray(x, dtype=np.float32),
                np.ascontiguousarray(month, dtype=np.int64),
                np.ascontiguousarray(wet, dtype=np.bool_),
                y,
                valid,
            )

        def cube(self, issues: FakeIssues, values: Any) -> Any:
            vals = np.asarray(values, dtype=np.float32)
            n_years = issues.stop - issues.first
            out = np.zeros((n_years, 12, 22), dtype=np.float32)
            seen = np.zeros((n_years, 12, 22), dtype=np.int32)
            for i in range(len(issues.origin)):
                for lead_idx in range(22):
                    if issues.valid[i, lead_idx]:
                        yr = int(issues.row[i, lead_idx]) - issues.first
                        k = int(issues.season[i, lead_idx])
                        out[yr, k, lead_idx] = vals[i, lead_idx]
                        seen[yr, k, lead_idx] += 1
            if not bool(np.all(seen == 1)):
                raise AssertionError("Each target cell must appear exactly once in cube()")
            return np.ascontiguousarray(out, dtype=np.float32)

    class TinyOceanModel(nn.Module):
        """Lightweight CPU model with optional Dropout and call-recording hooks."""

        def __init__(
            self,
            months: int = 3,
            use_dropout: bool = False,
            record_inputs: bool = False,
            record_rng: bool = False,
            fail_on_call: Optional[int] = None,
            fail_message: str = "Injected failure",
        ) -> None:
            super().__init__()
            self.month_emb = nn.Embedding(12, 4)
            self.fc1 = nn.Linear(months * 2 + 4, 12)
            self.drop = nn.Dropout(p=0.5) if use_dropout else nn.Identity()
            self.fc2 = nn.Linear(12, 22)
            self.record_inputs = record_inputs
            self.record_rng = record_rng
            self.fail_on_call = fail_on_call
            self.fail_message = fail_message
            self.call_count = 0
            self.captured_inputs: List[Tuple[Any, Any, Any]] = []
            self.training_modes: List[bool] = []
            self.rng_probes: List[Any] = []

        def forward(self, x: Any, month: Any, wet: Any) -> Any:
            self.call_count += 1
            self.training_modes.append(bool(self.training))
            if self.fail_on_call is not None and self.call_count == self.fail_on_call:
                raise RuntimeError(self.fail_message)
            if self.record_inputs:
                self.captured_inputs.append(
                    (x.detach().clone(), month.detach().clone(), wet.detach().clone())
                )
            if self.record_rng and self.training:
                self.rng_probes.append(torch.rand(4).detach().clone())
            pooled = x.mean(dim=(-2, -1)).reshape(x.shape[0], -1)
            emb = self.month_emb(month)
            h = torch.tanh(self.fc1(torch.cat([pooled, emb], dim=-1)))
            h = self.drop(h)
            return self.fc2(h)

    def _small_config(
        pre_epochs: int = 12,
        pre_checkpoints: Tuple[int, ...] = (4, 8, 12),
        ft_steps: Tuple[int, ...] = (0, 2, 5),
        batch_size: int = 16,
    ) -> train_mod.TrainConfig:
        return train_mod.TrainConfig(
            months=3,
            pre_epochs=pre_epochs,
            pre_checkpoints=pre_checkpoints,
            ft_steps=ft_steps,
            batch_size=batch_size,
            pre_lr=0.0004,
            ft_lr=0.0001,
            weight_decay=0.001,
            grad_clip=1.0,
            cmip5_train_range=(2, 4),
            soda_dev_train_range=(2, 6),
            soda_dev_val_range=(10, 14),
            soda_refit_range=(2, 14),
            log_interval=2,
        )


class TestOceanTrainPurePython(unittest.TestCase):
    """Pure-Python tests that run in bare CI before numpy/torch installation."""

    def test_defaults_match_plan(self) -> None:
        cfg = train_mod.TrainConfig()
        cfg.validate()
        self.assertEqual(cfg.months, 3)
        self.assertEqual(cfg.pre_epochs, 12)
        self.assertEqual(cfg.pre_checkpoints, (4, 8, 12))
        self.assertEqual(cfg.ft_steps, (0, 24, 72, 144, 240))
        self.assertEqual(cfg.batch_size, 32)
        self.assertAlmostEqual(cfg.pre_lr, 0.0004)
        self.assertAlmostEqual(cfg.ft_lr, 0.0001)
        self.assertAlmostEqual(cfg.weight_decay, 0.001)
        self.assertAlmostEqual(cfg.grad_clip, 1.0)
        self.assertEqual(cfg.cmip5_train_range, (2, 141))
        self.assertEqual(cfg.soda_dev_train_range, (2, 72))
        self.assertEqual(cfg.soda_dev_val_range, (77, 100))
        self.assertEqual(cfg.soda_refit_range, (2, 100))

    def test_cli_parse_and_validation(self) -> None:
        args_dev = train_mod.parse_args(
            [
                "--stage",
                "develop",
                "--model",
                "A",
                "--seed",
                "42",
                "--data",
                "data",
                "--root",
                "runs/r1",
            ]
        )
        self.assertEqual(args_dev.stage, "develop")
        self.assertEqual(args_dev.model, "A")
        self.assertEqual(args_dev.seed, 42)
        self.assertEqual(args_dev.threads, 4)
        self.assertEqual(args_dev.bench_steps, 8)
        self.assertEqual(args_dev.months, 3)
        self.assertFalse(args_dev.resume)

        args_dev_resume = train_mod.parse_args(
            [
                "--stage",
                "develop",
                "--model",
                "Hu",
                "--seed",
                "46",
                "--data",
                "data",
                "--root",
                "runs/r1",
                "--resume",
            ]
        )
        self.assertTrue(args_dev_resume.resume)

        args_bench = train_mod.parse_args(["--stage", "bench", "--model", "B"])
        self.assertEqual(args_bench.seed, 42)
        self.assertEqual(args_bench.bench_steps, 8)
        self.assertIsNone(args_bench.data)
        self.assertIsNone(args_bench.root)

        # Invalid seeds for develop/refit
        for bad_args in (
            ["--stage", "develop", "--model", "A", "--data", "d", "--root", "r"],
            ["--stage", "develop", "--model", "A", "--seed", "41", "--data", "d", "--root", "r"],
            ["--stage", "develop", "--model", "A", "--seed", "47", "--data", "d", "--root", "r"],
            ["--stage", "refit", "--model", "A", "--seed", "41", "--data", "d", "--root", "r"],
            ["--stage", "refit", "--model", "A", "--seed", "42", "--data", "d", "--root", "r", "--resume"],
            ["--stage", "bench", "--model", "A", "--resume"],
            ["--stage", "develop", "--model", "A", "--seed", "42", "--root", "r"],
            ["--stage", "develop", "--model", "A", "--seed", "42", "--data", "d"],
            ["--stage", "bench", "--model", "A", "--threads", "0"],
            ["--stage", "bench", "--model", "A", "--bench-steps", "0"],
            ["--stage", "bench", "--model", "A", "--months", "0"],
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad_args}"):
                train_mod.parse_args(bad_args)

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                train_mod.parse_args(["--stage", "invalid", "--model", "A"])
            with self.assertRaises(SystemExit):
                train_mod.parse_args(["--stage", "bench", "--model", "Z"])

    def test_code_source_digests_relative_posix_only(self) -> None:
        digests, combined = train_mod.code_source_digests()
        self.assertIn("ocean/train.py", digests)
        self.assertRegex(combined, r"^[0-9a-f]{64}$")
        for rel, hex_val in digests.items():
            self.assertNotIn("\\", rel)
            self.assertNotIn(":", rel)
            self.assertFalse(rel.startswith("/"))
            self.assertNotIn("..", rel.split("/"))
            self.assertRegex(hex_val, r"^[0-9a-f]{64}$")

    def test_static_source_has_no_godas_or_sensitive_strings(self) -> None:
        train_path = Path(train_mod.__file__).resolve()
        test_path = Path(__file__).resolve()
        train_source = train_path.read_text(encoding="utf-8")
        self.assertNotIn("GODAS", train_source)
        self.assertNotIn("godas", train_source.lower())
        sensitive_re = re.compile(
            rb"(?i)(?:[A-Z]:[\\/]Users[\\/]|/home/[a-z0-9._-]+/|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"
            rb"|gh[pousr]_[a-z0-9]{30,}|github_pat_[a-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{28,}"
            rb"|(?:^|\s)ssh-(?:rsa|ed25519) AAAA|(?<![.\d])2[0-9]0{3}[0-9]{5}(?!\d))"
        )
        self.assertIsNone(sensitive_re.search(train_path.read_bytes()))
        self.assertIsNone(sensitive_re.search(test_path.read_bytes()))

    def test_atomic_write_and_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "dev" / "A" / "42"
            train_mod._ensure_empty_or_missing_dir(target_dir)

            json_path = target_dir / "sample.json"
            train_mod._atomic_write_json(json_path, {"ok": True, "val": 1.25})
            self.assertEqual(train_mod._load_json_strict(json_path), {"ok": True, "val": 1.25})
            self.assertEqual([p.name for p in target_dir.iterdir()], ["sample.json"])

            with self.assertRaises(ValueError):
                train_mod._atomic_write_json(target_dir / "bad.json", {"x": float("nan")})
            self.assertFalse((target_dir / "bad.json").exists())

            # Strict JSON loader rejects NaN/Infinity/-Infinity constants.
            for token in ("NaN", "Infinity", "-Infinity"):
                nan_path = root / f"const_{token}.json"
                nan_path.write_text(f'{{"x": {token}}}\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    train_mod._load_json_strict(nan_path)

            with self.assertRaises(FileExistsError):
                train_mod._ensure_empty_or_missing_dir(target_dir)

            # Dangling symlink must also be rejected by overwrite guard.
            dangling = root / "dangling_out"
            try:
                dangling.symlink_to(root / "nonexistent_target")
            except (OSError, NotImplementedError):
                dangling = None
            if dangling is not None:
                with self.assertRaises(FileExistsError):
                    train_mod._ensure_empty_or_missing_dir(dangling)

    def test_derive_seed_and_error_sanitization(self) -> None:
        s1 = train_mod.derive_seed(42, "cmip5_shuffle", 1)
        s2 = train_mod.derive_seed(42, "cmip5_shuffle", 1)
        s3 = train_mod.derive_seed(42, "cmip5_shuffle", 2)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertGreaterEqual(s1, 0)
        self.assertLess(s1, 1 << 64)
        tseed = train_mod.derive_torch_seed(42, "cmip5_torch", 1)
        self.assertGreaterEqual(tseed, 0)
        self.assertLess(tseed, 1 << 63)

        fake_unix = "/" + "home" + "/" + "alice" + "/secret/file.nc"
        fake_win = "C:" + "\\" + "Users" + "\\" + "bob" + "\\x"
        msg = train_mod._sanitize_error_message(f"Failed at {fake_unix} and {fake_win}")
        self.assertNotIn("alice", msg)
        self.assertNotIn("bob", msg)

        # Bare relative CLI args like --data data or --root . must not corrupt identifiers.
        preserved = train_mod._sanitize_error_message(
            "data_digest mismatch for data under .",
            sensitive_paths=(Path("data"), Path("."), Path("..")),
        )
        self.assertIn("data_digest", preserved)
        self.assertNotIn("<path>_digest", preserved)


@unittest.skipUnless(HAS_ML, "requires numpy and torch")
class TestOceanTrainCore(unittest.TestCase):
    """Core numerical, masking, RNG, end-to-end, resume, refit, and bench tests."""

    def _assert_no_path_leak(self, text: str, path: Path) -> None:
        resolved = path.resolve()
        for variant in (
            str(path),
            json.dumps(str(path))[1:-1],
            path.as_posix(),
            str(resolved),
            json.dumps(str(resolved))[1:-1],
            resolved.as_posix(),
        ):
            self.assertNotIn(variant, text)

    def test_wet_mask_channel_independent_and_preserves_celsius(self) -> None:
        model = TinyOceanModel(months=3, record_inputs=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)

        rng = np.random.default_rng(7)
        x_raw = torch.as_tensor(
            rng.normal(loc=1.75, scale=0.6, size=(2, 3, 2, 24, 72)).astype(np.float32)
        )
        wet = torch.ones((2, 2, 24, 72), dtype=torch.bool)
        wet[:, 0, 0, :10] = False
        wet[:, 1, 23, 60:] = False
        # Inject large finite values into dry cells independently per channel.
        x_raw[:, :, 0, 0, :10] = 999.0
        x_raw[:, :, 1, 23, 60:] = -888.0

        month = torch.tensor([0, 5], dtype=torch.int64)
        y = torch.zeros((2, 22), dtype=torch.float32)
        valid = torch.ones((2, 22), dtype=torch.bool)

        loss_val = train_mod._train_step(model, opt, x_raw, month, wet, y, valid, grad_clip=1.0)
        self.assertTrue(math.isfinite(loss_val))
        self.assertEqual(len(model.captured_inputs), 1)
        seen_x, _, seen_wet = model.captured_inputs[0]

        # Dry cells strictly zeroed per channel.
        self.assertTrue(bool(torch.all(seen_x[:, :, 0, 0, :10] == 0.0)))
        self.assertTrue(bool(torch.all(seen_x[:, :, 1, 23, 60:] == 0.0)))
        # Channel 0 wet cells at channel 1 dry positions remain intact (independent masks).
        self.assertTrue(torch.equal(seen_x[:, :, 0, 23, 60:], x_raw[:, :, 0, 23, 60:]))
        self.assertTrue(torch.equal(seen_x[:, :, 1, 0, :10], x_raw[:, :, 1, 0, :10]))
        # Wet cells retain exact raw Celsius anomalies without standardization.
        wet_mask_5d = seen_wet.unsqueeze(1).expand_as(seen_x)
        self.assertTrue(torch.equal(seen_x[wet_mask_5d], x_raw[wet_mask_5d]))

        # Non-finite input must be rejected.
        x_bad = x_raw.clone()
        x_bad[0, 0, 0, 5, 5] = float("nan")
        with self.assertRaises(ValueError):
            train_mod.apply_wet_mask(x_bad, wet)

    def test_masked_mse_ignores_invalid_targets_and_rejects_empty(self) -> None:
        torch.manual_seed(99)
        pred_a = torch.randn((4, 22), dtype=torch.float32, requires_grad=True)
        pred_b = pred_a.detach().clone().requires_grad_(True)
        valid = torch.zeros((4, 22), dtype=torch.bool)
        valid[:, :10] = True
        y_a = torch.randn((4, 22), dtype=torch.float32)
        y_b = y_a.clone()
        # Mutate invalid target entries wildly (including NaN).
        y_b[~valid] = float("nan")
        y_b[0, 10] = 1e7

        loss_a = train_mod.masked_mse_loss(pred_a, y_a, valid)
        loss_a.backward()
        loss_b = train_mod.masked_mse_loss(pred_b, y_b, valid)
        loss_b.backward()

        self.assertTrue(torch.equal(loss_a.detach(), loss_b.detach()))
        self.assertTrue(torch.equal(pred_a.grad, pred_b.grad))
        self.assertTrue(bool(torch.all(pred_a.grad[~valid] == 0.0)))

        with self.assertRaises(ValueError):
            train_mod.masked_mse_loss(pred_a.detach(), y_a, torch.zeros_like(valid))

        pred_nan = pred_a.detach().clone()
        pred_nan[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            train_mod.masked_mse_loss(pred_nan, y_a, valid)

    def test_iter_epoch_batches_retains_tail_batch(self) -> None:
        rng = np.random.default_rng(123)
        batches = list(train_mod.iter_epoch_batches(17, 5, rng))
        self.assertEqual([len(b) for b in batches], [5, 5, 5, 2])
        for b in batches:
            self.assertEqual(b.ndim, 1)
            self.assertEqual(b.dtype, np.int64)
            self.assertTrue(b.flags.c_contiguous)
        flat = np.concatenate(batches)
        self.assertEqual(sorted(flat.tolist()), list(range(17)))

    def test_rng_isolation_across_models_and_soda_restarts(self) -> None:
        cfg = _small_config(pre_epochs=4, pre_checkpoints=(2, 4), ft_steps=(0, 3), batch_size=16)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_a = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=11)
            data_hu = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=11)

            models_a: List[TinyOceanModel] = []
            models_hu: List[TinyOceanModel] = []

            def build_a(name: str, months: int = 3) -> TinyOceanModel:
                m = TinyOceanModel(months=months, use_dropout=False, record_rng=True)
                models_a.append(m)
                return m

            def build_hu(name: str, months: int = 3) -> TinyOceanModel:
                m = TinyOceanModel(months=months, use_dropout=True, record_rng=True)
                models_hu.append(m)
                return m

            with redirect_stdout(io.StringIO()):
                train_mod.run_develop(
                    "A", 42, root / "fake_data", root / "run_a", threads=1, config=cfg,
                    data_module=data_a, model_builder=build_a,
                )
                train_mod.run_develop(
                    "Hu", 42, root / "fake_data", root / "run_hu", threads=1, config=cfg,
                    data_module=data_hu, model_builder=build_hu,
                )

            # Same CMIP5 and SODA batch order despite Dropout in Hu.
            self.assertEqual(len(data_a.batch_history["CMIP5"]), len(data_hu.batch_history["CMIP5"]))
            for idx_a, idx_hu in zip(data_a.batch_history["CMIP5"], data_hu.batch_history["CMIP5"]):
                self.assertTrue(np.array_equal(idx_a, idx_hu))

            self.assertEqual(len(data_a.batch_history["SODA"]), len(data_hu.batch_history["SODA"]))
            for idx_a, idx_hu in zip(data_a.batch_history["SODA"], data_hu.batch_history["SODA"]):
                self.assertTrue(np.array_equal(idx_a, idx_hu))

            # SODA fine-tuning models (indices 1 and 2 correspond to pre02 and pre04)
            # must see identical PyTorch RNG streams.
            self.assertEqual(len(models_hu), 3)
            self.assertEqual(len(models_hu[1].rng_probes), 3)
            self.assertEqual(len(models_hu[2].rng_probes), 3)
            for p1, p2 in zip(models_hu[1].rng_probes, models_hu[2].rng_probes):
                self.assertTrue(torch.equal(p1, p2))

            # Identical (model, seed) produces identical initial weights.
            torch.manual_seed(42)
            init1 = TinyOceanModel(months=3, use_dropout=True)
            torch.manual_seed(42)
            init2 = TinyOceanModel(months=3, use_dropout=True)
            for k in init1.state_dict():
                self.assertTrue(torch.equal(init1.state_dict()[k], init2.state_dict()[k]))

    def test_develop_end_to_end_contract(self) -> None:
        cfg = _small_config(pre_epochs=12, pre_checkpoints=(4, 8, 12), ft_steps=(0, 2, 5), batch_size=16)
        data_mod = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=21, dry_fill=77.0)
        built_models: List[TinyOceanModel] = []

        def builder(name: str, months: int = 3) -> TinyOceanModel:
            m = TinyOceanModel(months=months, use_dropout=False, record_inputs=True)
            built_models.append(m)
            return m

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with redirect_stdout(io.StringIO()) as buf:
                done = train_mod.run_develop(
                    "A", 42, root / "fake_data", root / "run", threads=1, config=cfg,
                    data_module=data_mod, model_builder=builder,
                )
            logs = buf.getvalue()
            self.assertIn("stage=develop", logs)
            self.assertIn("phase=cmip5", logs)
            self.assertIn("phase=soda", logs)

            # Never loads GODAS.
            self.assertEqual(data_mod.loaded, ["CMIP5", "SODA"])

            dev_dir = root / "run" / "dev" / "A" / "42"
            # Resume temp files cleaned up after completion.
            self.assertFalse((dev_dir / "resume_cmip5.pt").exists())
            self.assertFalse((dev_dir / "resume_meta.json").exists())

            # Checkpoints load cleanly with weights_only=True and match done.json pre_sha256.
            for ep in (4, 8, 12):
                ckpt_path = dev_dir / f"pre{ep:02d}.pt"
                self.assertTrue(ckpt_path.is_file())
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                self.assertIsInstance(state, dict)
                self.assertEqual(done["pre_sha256"][str(ep)], train_mod.sha256_file(ckpt_path))

            # Validate dev.npz without pickle.
            dev_npz = dev_dir / "dev.npz"
            self.assertEqual(done["sha256"], train_mod.sha256_file(dev_npz))
            with np.load(dev_npz, allow_pickle=False) as z:
                pred = z["pred"]
                truth = z["truth"]
            self.assertEqual(pred.dtype, np.float32)
            self.assertEqual(truth.dtype, np.float32)
            self.assertEqual(pred.shape, (3, 3, 4, 12, 22))
            self.assertEqual(truth.shape, (4, 12, 22))
            self.assertTrue(bool(np.isfinite(pred).all()))
            self.assertTrue(bool(np.isfinite(truth).all()))

            # step=0 prediction matches zero-update evaluation of pre04.pt.
            check_model = TinyOceanModel(months=3)
            check_model.load_state_dict(
                torch.load(dev_dir / "pre04.pt", map_location="cpu", weights_only=True)
            )
            soda_val_issues = data_mod.make_issues(data_mod.archives["SODA"], 10, 14, months=3)
            expected_step0 = train_mod.evaluate_cube(
                check_model, data_mod, data_mod.archives["SODA"], soda_val_issues, cfg.batch_size
            )
            self.assertTrue(np.array_equal(pred[0, 0], expected_step0))

            # Cumulative step consistency: 5 straight updates from pre04.pt match pred[0, 2].
            soda_train_issues = data_mod.make_issues(data_mod.archives["SODA"], 2, 6, months=3)
            check_opt = torch.optim.AdamW(
                check_model.parameters(), lr=cfg.ft_lr, weight_decay=cfg.weight_decay
            )
            check_model.train()
            torch.manual_seed(train_mod.derive_torch_seed(42, "soda_torch"))
            soda_rng = np.random.default_rng(train_mod.derive_seed(42, "soda_shuffle", 1))
            steps_done = 0
            for idx in train_mod.iter_epoch_batches(len(soda_train_issues.origin), cfg.batch_size, soda_rng):
                bx, bm, bw, by, bv = train_mod._batch_to_cpu_tensors(
                    data_mod, data_mod.archives["SODA"], soda_train_issues, idx
                )
                train_mod._train_step(check_model, check_opt, bx, bm, bw, by, bv, cfg.grad_clip)
                steps_done += 1
                if steps_done == 5:
                    break
            self.assertEqual(steps_done, 5)
            expected_step5 = train_mod.evaluate_cube(
                check_model, data_mod, data_mod.archives["SODA"], soda_val_issues, cfg.batch_size
            )
            self.assertTrue(np.array_equal(pred[0, 2], expected_step5))

            # Check eval/train mode transitions occurred during SODA fine-tuning.
            ft_model_ep4 = built_models[1]
            self.assertIn(False, ft_model_ep4.training_modes)
            self.assertIn(True, ft_model_ep4.training_modes)
            # Dry cells passed to model were zeroed even though archive had dry_fill=77.0.
            seen_x, _, seen_wet = ft_model_ep4.captured_inputs[0]
            self.assertTrue(bool(torch.all(seen_x[~seen_wet.unsqueeze(1).expand_as(seen_x)] == 0.0)))

            # Verify done.json schema and absence of local paths.
            done_text = (dev_dir / "done.json").read_text(encoding="utf-8")
            done_disk = json.loads(done_text)
            for required_key in (
                "stage", "model", "seed", "sha256", "pre_sha256", "config",
                "code_sha256", "code_digest", "data_digest", "params_total",
                "params_trainable", "elapsed_sec", "cmip5_sec", "soda_sec",
                "pred_shape", "truth_shape", "dev_rmse",
            ):
                self.assertIn(required_key, done_disk)
            self.assertEqual(done_disk["stage"], "develop")
            self._assert_no_path_leak(done_text, root)

    def test_overwrite_protection_and_failure_retention(self) -> None:
        cfg = _small_config(pre_epochs=2, pre_checkpoints=(2,), ft_steps=(0, 1), batch_size=16)
        data_mod = FakeDataModule(cmip5_members=1, cmip5_rows=5, soda_rows=16, seed=31)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Completed job refuses overwrite (both resume=False and resume=True).
            with redirect_stdout(io.StringIO()):
                train_mod.run_develop(
                    "B", 43, root / "d", root / "r1", threads=1, config=cfg,
                    data_module=data_mod, model_builder=lambda n, months=3: TinyOceanModel(months=months),
                )
            done_path = root / "r1" / "dev" / "B" / "43" / "done.json"
            done_bytes = done_path.read_bytes()
            with self.assertRaises(FileExistsError):
                train_mod.run_develop(
                    "B", 43, root / "d", root / "r1", threads=1, config=cfg, resume=False,
                    data_module=data_mod, model_builder=lambda n, months=3: TinyOceanModel(months=months),
                )
            with self.assertRaises(FileExistsError):
                train_mod.run_develop(
                    "B", 43, root / "d", root / "r1", threads=1, config=cfg, resume=True,
                    data_module=data_mod, model_builder=lambda n, months=3: TinyOceanModel(months=months),
                )
            self.assertEqual(done_path.read_bytes(), done_bytes)

            # 2. Failure mid-run writes failed.json without done.json, and non-resume refuses overwrite.
            secret_msg = f"Boom at {root / 'private_data' / 'secret.nc'}"
            with self.assertRaises(RuntimeError):
                with redirect_stdout(io.StringIO()):
                    train_mod.run_develop(
                        "C", 44, root / "d", root / "r2", threads=1, config=cfg,
                        data_module=data_mod,
                        model_builder=lambda n, months=3: TinyOceanModel(
                            months=months, fail_on_call=2, fail_message=secret_msg
                        ),
                    )
            fail_dir = root / "r2" / "dev" / "C" / "44"
            failed_path = fail_dir / "failed.json"
            self.assertTrue(failed_path.is_file())
            self.assertFalse((fail_dir / "done.json").exists())
            failed_text = failed_path.read_text(encoding="utf-8")
            failed_data = json.loads(failed_text)
            self.assertEqual(len(failed_data["attempts"]), 1)
            self.assertEqual(failed_data["attempts"][0]["error_type"], "RuntimeError")
            self._assert_no_path_leak(failed_text, root)

            failed_bytes = failed_path.read_bytes()
            with self.assertRaises(FileExistsError):
                train_mod.run_develop(
                    "C", 44, root / "d", root / "r2", threads=1, config=cfg, resume=False,
                    data_module=data_mod, model_builder=lambda n, months=3: TinyOceanModel(months=months),
                )
            self.assertEqual(failed_path.read_bytes(), failed_bytes)

            # 3. Repeated failures append attempts and preserve prior failure history.
            with self.assertRaises(train_mod.ResumeStop):
                with redirect_stdout(io.StringIO()):
                    train_mod.run_develop(
                        "A", 42, root / "d", root / "r3", threads=1, config=cfg,
                        data_module=data_mod,
                        model_builder=lambda n, months=3: TinyOceanModel(months=months),
                        stop_after_epoch=1,
                    )
            with self.assertRaises(RuntimeError):
                with redirect_stdout(io.StringIO()):
                    train_mod.run_develop(
                        "A", 42, root / "d", root / "r3", threads=1, config=cfg, resume=True,
                        data_module=data_mod,
                        model_builder=lambda n, months=3: TinyOceanModel(
                            months=months, fail_on_call=1, fail_message=secret_msg
                        ),
                    )
            r3_dir = root / "r3" / "dev" / "A" / "42"
            self.assertFalse((r3_dir / "done.json").exists())
            r3_failed_text = (r3_dir / "failed.json").read_text(encoding="utf-8")
            self._assert_no_path_leak(r3_failed_text, root)
            r3_failed = json.loads(r3_failed_text)
            self.assertEqual(len(r3_failed["attempts"]), 2)
            self.assertEqual(r3_failed["attempts"][0]["attempt"], 1)
            self.assertEqual(r3_failed["attempts"][0]["error_type"], "ResumeStop")
            self.assertFalse(r3_failed["attempts"][0]["resumed"])
            self.assertEqual(r3_failed["attempts"][1]["attempt"], 2)
            self.assertEqual(r3_failed["attempts"][1]["error_type"], "RuntimeError")
            self.assertTrue(r3_failed["attempts"][1]["resumed"])

    def test_resume_bit_exact_and_rejections(self) -> None:
        cfg = _small_config(pre_epochs=6, pre_checkpoints=(2, 4, 6), ft_steps=(0, 2, 4), batch_size=16)

        def build_hu(name: str, months: int = 3) -> TinyOceanModel:
            return TinyOceanModel(months=months, use_dropout=True)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "repo"
            (fake_repo / "ocean").mkdir(parents=True)
            (fake_repo / "ocean" / "train.py").write_text("# v1\n", encoding="utf-8")

            # Full uninterrupted run.
            data_full = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=55)
            with redirect_stdout(io.StringIO()):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "full", threads=1, config=cfg,
                    data_module=data_full, model_builder=build_hu, repo_root=fake_repo,
                )

            # Interrupted after epoch 3, then resumed to completion.
            data_part1 = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=55)
            with self.assertRaises(train_mod.ResumeStop):
                with redirect_stdout(io.StringIO()):
                    train_mod.run_develop(
                        "Hu", 45, root / "d", root / "resumed", threads=1, config=cfg,
                        data_module=data_part1, model_builder=build_hu,
                        stop_after_epoch=3, repo_root=fake_repo,
                    )
            res_dir = root / "resumed" / "dev" / "Hu" / "45"
            self.assertTrue((res_dir / "resume_cmip5.pt").is_file())
            self.assertTrue((res_dir / "resume_meta.json").is_file())
            self.assertTrue((res_dir / "pre02.pt").is_file())
            self.assertFalse((res_dir / "done.json").exists())

            # Fast-fail when resume files are missing must not load archives.
            data_fastfail = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=55)
            with self.assertRaises(FileNotFoundError):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "missing_resume", threads=1, config=cfg, resume=True,
                    data_module=data_fastfail, model_builder=build_hu, repo_root=fake_repo,
                )
            self.assertEqual(data_fastfail.loaded, [])

            # Rejection checks before completing resume:
            # 1) Wrong config
            bad_cfg = _small_config(pre_epochs=6, pre_checkpoints=(2, 4, 6), ft_steps=(0, 2, 4), batch_size=8)
            with self.assertRaises(ValueError):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "resumed", threads=1, config=bad_cfg, resume=True,
                    data_module=data_part1, model_builder=build_hu, repo_root=fake_repo,
                )
            # 2) Changed data digest
            data_mutated = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=56)
            with self.assertRaises(ValueError):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "resumed", threads=1, config=cfg, resume=True,
                    data_module=data_mutated, model_builder=build_hu, repo_root=fake_repo,
                )
            # 3) Changed code digest
            (fake_repo / "ocean" / "train.py").write_text("# v2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "resumed", threads=1, config=cfg, resume=True,
                    data_module=data_part1, model_builder=build_hu, repo_root=fake_repo,
                )
            (fake_repo / "ocean" / "train.py").write_text("# v1\n", encoding="utf-8")
            # 4) Tampered pre02.pt
            pre02_bytes = (res_dir / "pre02.pt").read_bytes()
            (res_dir / "pre02.pt").write_bytes(pre02_bytes + b"tamper")
            with self.assertRaises(ValueError):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "resumed", threads=1, config=cfg, resume=True,
                    data_module=data_part1, model_builder=build_hu, repo_root=fake_repo,
                )
            (res_dir / "pre02.pt").write_bytes(pre02_bytes)
            # 5) Mismatched model in resume_meta.json
            meta_bytes = (res_dir / "resume_meta.json").read_bytes()
            meta_bad = json.loads(meta_bytes.decode("utf-8"))
            meta_bad["model"] = "A"
            (res_dir / "resume_meta.json").write_text(json.dumps(meta_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "resumed", threads=1, config=cfg, resume=True,
                    data_module=data_part1, model_builder=build_hu, repo_root=fake_repo,
                )
            # 6) Non-finite JSON constant (NaN) in resume_meta.json rejected.
            meta_nan_text = meta_bytes.decode("utf-8").replace('"cmip5_sec": ', '"cmip5_sec": NaN, "_orig": ')
            (res_dir / "resume_meta.json").write_text(meta_nan_text, encoding="utf-8")
            with self.assertRaises(ValueError):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "resumed", threads=1, config=cfg, resume=True,
                    data_module=data_part1, model_builder=build_hu, repo_root=fake_repo,
                )
            (res_dir / "resume_meta.json").write_bytes(meta_bytes)

            # Valid resume completes bit-for-bit identically to uninterrupted run.
            data_part2 = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=55)
            with redirect_stdout(io.StringIO()):
                done_res = train_mod.run_develop(
                    "Hu", 45, root / "d", root / "resumed", threads=1, config=cfg, resume=True,
                    data_module=data_part2, model_builder=build_hu, repo_root=fake_repo,
                )
            self.assertTrue(done_res["resumed"])
            self.assertFalse((res_dir / "resume_cmip5.pt").exists())
            self.assertFalse((res_dir / "resume_meta.json").exists())

            full_dir = root / "full" / "dev" / "Hu" / "45"
            for ep in (2, 4, 6):
                sd_full = torch.load(full_dir / f"pre{ep:02d}.pt", map_location="cpu", weights_only=True)
                sd_res = torch.load(res_dir / f"pre{ep:02d}.pt", map_location="cpu", weights_only=True)
                self.assertEqual(set(sd_full.keys()), set(sd_res.keys()))
                for k in sd_full:
                    self.assertTrue(torch.equal(sd_full[k], sd_res[k]), f"Mismatch in pre{ep:02d}.{k}")

            with np.load(full_dir / "dev.npz", allow_pickle=False) as zf, np.load(
                res_dir / "dev.npz", allow_pickle=False
            ) as zr:
                self.assertTrue(np.array_equal(zf["pred"], zr["pred"]))
                self.assertTrue(np.array_equal(zf["truth"], zr["truth"]))

            # Resuming after final CMIP5 epoch (epoch == pre_epochs) skips CMIP5 and matches bit-for-bit.
            data_end1 = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=55)
            with self.assertRaises(train_mod.ResumeStop):
                with redirect_stdout(io.StringIO()):
                    train_mod.run_develop(
                        "Hu", 45, root / "d", root / "res_end", threads=1, config=cfg,
                        data_module=data_end1, model_builder=build_hu,
                        stop_after_epoch=6, repo_root=fake_repo,
                    )
            data_end2 = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=55)
            with redirect_stdout(io.StringIO()):
                train_mod.run_develop(
                    "Hu", 45, root / "d", root / "res_end", threads=1, config=cfg, resume=True,
                    data_module=data_end2, model_builder=build_hu, repo_root=fake_repo,
                )
            self.assertNotIn("CMIP5", data_end2.batch_history)
            with np.load(full_dir / "dev.npz", allow_pickle=False) as zf, np.load(
                root / "res_end" / "dev" / "Hu" / "45" / "dev.npz", allow_pickle=False
            ) as ze:
                self.assertTrue(np.array_equal(zf["pred"], ze["pred"]))

    def test_refit_step_zero_and_nonzero_and_tamper_checks(self) -> None:
        cfg = _small_config(pre_epochs=4, pre_checkpoints=(2, 4), ft_steps=(0, 3), batch_size=16)

        def builder(name: str, months: int = 3) -> TinyOceanModel:
            return TinyOceanModel(months=months, use_dropout=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_zero = root / "run_zero"
            dev_data = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71)
            with redirect_stdout(io.StringIO()):
                dev_done = train_mod.run_develop(
                    "A", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=dev_data, model_builder=builder,
                )

            dev_dir = run_zero / "dev" / "A" / "42"
            dev_done_sha = train_mod.sha256_file(dev_dir / "done.json")
            dev_npz_sha = dev_done["sha256"]
            pre04_sha = dev_done["pre_sha256"]["4"]

            selection_payload = {
                "primary": "A",
                "static_required": False,
                "chosen": {
                    "A": {"epoch": 4, "step": 0, "rmse": 0.42},
                },
                "digests": {
                    "dev": {
                        "dev/A/42/done.json": dev_done_sha,
                        "dev/A/42/dev.npz": dev_npz_sha,
                        "dev/A/42/pre04.pt": pre04_sha,
                    },
                    "dev_summary_csv": "a" * 64,
                    "code": {"ocean/select.py": "b" * 64},
                },
            }
            sel_path = run_zero / "selection.json"
            sel_path.write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")

            # Model S rejected when static_required is False.
            with self.assertRaises(ValueError):
                train_mod.run_refit(
                    "S", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                    model_builder=builder,
                )

            # Non-finite JSON constant (NaN) in selection.json rejected.
            sel_path.write_text(
                '{"primary": "A", "static_required": false, "chosen": {"A": {"epoch": 4, "step": 0, "rmse": NaN}}}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                train_mod.run_refit(
                    "A", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                    model_builder=builder,
                )

            # Tampered digests["dev"] entries (done.json, dev.npz, pre04.pt) rejected.
            for tampered_key in ("dev/A/42/done.json", "dev/A/42/dev.npz", "dev/A/42/pre04.pt"):
                bad_nested = json.loads(json.dumps(selection_payload))
                bad_nested["digests"]["dev"][tampered_key] = "0" * 64
                sel_path.write_text(json.dumps(bad_nested), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Should reject tampered {tampered_key}"):
                    train_mod.run_refit(
                        "A", 42, root / "d", run_zero, threads=1, config=cfg,
                        data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                        model_builder=builder,
                    )

            # Tampered model->seed nested digest rejected.
            bad_model_seed = {
                "primary": "A",
                "static_required": False,
                "chosen": {"A": {"epoch": 4, "step": 0, "rmse": 0.42}},
                "digests": {"A": {"42": {"done.json": "1" * 64}}},
            }
            sel_path.write_text(json.dumps(bad_model_seed), encoding="utf-8")
            with self.assertRaises(ValueError):
                train_mod.run_refit(
                    "A", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                    model_builder=builder,
                )
            sel_path.write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")

            # Tampered pre04.pt rejected.
            pre04_bytes = (dev_dir / "pre04.pt").read_bytes()
            (dev_dir / "pre04.pt").write_bytes(pre04_bytes + b"x")
            with self.assertRaises(ValueError):
                train_mod.run_refit(
                    "A", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                    model_builder=builder,
                )
            (dev_dir / "pre04.pt").write_bytes(pre04_bytes)

            # Tampered dev.npz rejected.
            dev_npz_bytes = (dev_dir / "dev.npz").read_bytes()
            (dev_dir / "dev.npz").write_bytes(dev_npz_bytes + b"y")
            with self.assertRaises(ValueError):
                train_mod.run_refit(
                    "A", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                    model_builder=builder,
                )
            (dev_dir / "dev.npz").write_bytes(dev_npz_bytes)

            # Valid refit with step=0 loads ONLY SODA and preserves exact pre04 weights.
            refit_data_0 = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71)
            with redirect_stdout(io.StringIO()):
                refit_done_0 = train_mod.run_refit(
                    "A", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=refit_data_0, model_builder=builder,
                )
            self.assertEqual(refit_data_0.loaded, ["SODA"])
            model_pt_0 = run_zero / "refit" / "A" / "42" / "model.pt"
            self._assert_no_path_leak(
                (run_zero / "refit" / "A" / "42" / "done.json").read_text(encoding="utf-8"),
                root,
            )
            self.assertEqual(refit_done_0["stage"], "refit")
            self.assertEqual(refit_done_0["epoch"], 4)
            self.assertEqual(refit_done_0["step"], 0)
            self.assertEqual(refit_done_0["sha256"], train_mod.sha256_file(model_pt_0))
            self.assertEqual(refit_done_0["pre_sha256"], pre04_sha)
            sd_pre = torch.load(dev_dir / "pre04.pt", map_location="cpu", weights_only=True)
            sd_refit0 = torch.load(model_pt_0, map_location="cpu", weights_only=True)
            for k in sd_pre:
                self.assertTrue(torch.equal(sd_pre[k], sd_refit0[k]))
            # Refit overwrite protection.
            with self.assertRaises(FileExistsError):
                train_mod.run_refit(
                    "A", 42, root / "d", run_zero, threads=1, config=cfg,
                    data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                    model_builder=builder,
                )

            # Valid refit with step > 0 updates weights on full SODA [2, 14).
            run_pos = root / "run_pos"
            with redirect_stdout(io.StringIO()):
                dev_done_pos = train_mod.run_develop(
                    "A", 42, root / "d", run_pos, threads=1, config=cfg,
                    data_module=FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71),
                    model_builder=builder,
                )
            sel_pos = {
                "primary": "A",
                "static_required": False,
                "chosen": {"A": {"epoch": 4, "step": 3, "rmse": 0.40}},
                "digests": {"dev/A/42/dev.npz": dev_done_pos["sha256"]},
            }
            (run_pos / "selection.json").write_text(json.dumps(sel_pos), encoding="utf-8")
            refit_data_pos = FakeDataModule(cmip5_members=1, cmip5_rows=6, soda_rows=16, seed=71)
            with redirect_stdout(io.StringIO()):
                refit_done_pos = train_mod.run_refit(
                    "A", 42, root / "d", run_pos, threads=1, config=cfg,
                    data_module=refit_data_pos, model_builder=builder,
                )
            self.assertEqual(refit_data_pos.loaded, ["SODA"])
            self.assertEqual(len(refit_data_pos.batch_history["SODA"]), 3)
            model_pt_pos = run_pos / "refit" / "A" / "42" / "model.pt"
            self.assertEqual(refit_done_pos["sha256"], train_mod.sha256_file(model_pt_pos))
            sd_pre_pos = torch.load(
                run_pos / "dev" / "A" / "42" / "pre04.pt", map_location="cpu", weights_only=True
            )
            sd_refit_pos = torch.load(model_pt_pos, map_location="cpu", weights_only=True)
            any_changed = any(not torch.equal(sd_pre_pos[k], sd_refit_pos[k]) for k in sd_pre_pos)
            self.assertTrue(any_changed)

    def test_bench_runs_without_data_and_prints_finite_json(self) -> None:
        cfg = _small_config(batch_size=8)
        captured_models: List[TinyOceanModel] = []

        def builder(name: str, months: int = 3) -> TinyOceanModel:
            m = TinyOceanModel(months=months, record_inputs=True)
            captured_models.append(m)
            return m

        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            result = train_mod.run_bench(
                model_name="A",
                seed=42,
                threads=1,
                months=3,
                bench_steps=3,
                config=cfg,
                model_builder=builder,
            )

        parsed = json.loads(stdout_buf.getvalue())
        self.assertEqual(parsed, result)
        self.assertEqual(result["stage"], "bench")
        self.assertEqual(result["model"], "A")
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["bench_steps"], 3)
        self.assertEqual(result["batch_size"], 8)
        self.assertEqual(result["examples"], 24)
        self.assertGreater(result["params_total"], 0)
        self.assertEqual(result["params_total"], result["params_trainable"])
        for metric_key in ("wall_sec", "sec_per_step", "steps_per_sec", "examples_per_sec", "last_loss"):
            self.assertTrue(math.isfinite(float(result[metric_key])), f"Non-finite {metric_key}")
            self.assertGreater(float(result[metric_key]), 0.0)
        if result["peak_rss_mb"] is not None:
            self.assertTrue(math.isfinite(float(result["peak_rss_mb"])))
            self.assertGreaterEqual(float(result["peak_rss_mb"]), 0.0)

        # Verify wet mask was applied before model forward during bench.
        self.assertEqual(len(captured_models[0].captured_inputs), 3)
        seen_x, _, seen_wet = captured_models[0].captured_inputs[0]
        self.assertTrue(bool(torch.all(seen_x[~seen_wet.unsqueeze(1).expand_as(seen_x)] == 0.0)))


if __name__ == "__main__":
    unittest.main()
