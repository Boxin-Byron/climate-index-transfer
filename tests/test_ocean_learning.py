"""Unit tests for ocean.learning (bare-Python safe, synthetic-only, CPU-only)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import dataclass
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

from ocean import learning as learning_mod
from ocean import train as train_mod

try:
    import numpy as np
except ImportError:  # pragma: no cover - bare Python environment
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - bare Python environment
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

HAS_ML = np is not None and torch is not None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _compute_code_digest(code_sha256: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for rel_posix in sorted(code_sha256):
        hasher.update(f"{rel_posix}:{code_sha256[rel_posix]}\n".encode("utf-8"))
    return hasher.hexdigest()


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
        """Minimal in-memory ocean.data implementation for synthetic learning tests."""

        def __init__(
            self,
            cmip5_rows: int = 3,
            soda_rows: int = 10,
            seed: int = 101,
            mutate_soda: bool = False,
        ) -> None:
            rng = np.random.default_rng(seed)
            self.loaded: List[str] = []
            self.archives: Dict[str, FakeArchive] = {
                "CMIP5": self._make_archive("CMIP5", 1, cmip5_rows, rng),
                "SODA": self._make_archive("SODA", 1, soda_rows, rng),
            }
            if mutate_soda:
                self.archives["SODA"].fields[0, 0, 0, 5, 5] += np.float32(0.25)

        @staticmethod
        def _make_archive(name: str, members: int, rows: int, rng: Any) -> FakeArchive:
            n_time = 12 * rows + 24
            fields = rng.normal(loc=0.1, scale=0.8, size=(members, n_time, 2, 24, 72)).astype(
                np.float32
            )
            labels = rng.normal(loc=0.0, scale=0.9, size=(members, rows, 12)).astype(np.float32)
            wet = np.ones((members, 2, 24, 72), dtype=np.bool_)
            wet[:, 0, 0, :8] = False
            wet[:, 1, -1, -8:] = False
            for m in range(members):
                for c in range(2):
                    fields[m, :, c, ~wet[m, c]] = np.float32(0.0)
            return FakeArchive(
                name=name,
                fields=np.ascontiguousarray(fields),
                labels=np.ascontiguousarray(labels),
                wet=np.ascontiguousarray(wet),
                lat=np.linspace(-55.0, 60.0, 24, dtype=np.float32),
                lon=np.linspace(0.0, 355.0, 72, dtype=np.float32),
            )

        def load_archive(self, data: Path, name: str) -> FakeArchive:
            self.loaded.append(str(name))
            if name not in self.archives:
                raise AssertionError(f"Unexpected archive requested: {name!r}")
            return self.archives[name]

        def make_issues(
            self,
            archive: FakeArchive,
            first: int,
            stop: int,
            months: int = 3,
        ) -> FakeIssues:
            slots: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
            for m in range(archive.fields.shape[0]):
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
            idx = np.asarray(indices, dtype=np.int64)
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
            return (
                np.ascontiguousarray(x, dtype=np.float32),
                np.ascontiguousarray(month, dtype=np.int64),
                np.ascontiguousarray(wet, dtype=np.bool_),
                np.ascontiguousarray(issues.y[idx], dtype=np.float32),
                np.ascontiguousarray(issues.valid[idx], dtype=np.bool_),
            )

        def cube(self, issues: FakeIssues, values: Any) -> Any:
            vals = np.asarray(values, dtype=np.float32)
            n_years = issues.stop - issues.first
            out = np.zeros((n_years, 12, 22), dtype=np.float32)
            for i in range(len(issues.origin)):
                for lead_idx in range(22):
                    if issues.valid[i, lead_idx]:
                        yr = int(issues.row[i, lead_idx]) - issues.first
                        k = int(issues.season[i, lead_idx])
                        out[yr, k, lead_idx] = vals[i, lead_idx]
            return np.ascontiguousarray(out, dtype=np.float32)

    class TinyDropoutModel(nn.Module):
        """Small model with Dropout that optionally probes RNG in train/eval modes."""

        def __init__(
            self,
            months: int = 3,
            dropout_p: float = 0.5,
            touch_rng_in_eval: bool = False,
            record_modes: bool = False,
            record_rng: bool = False,
        ) -> None:
            super().__init__()
            self.month_emb = nn.Embedding(12, 4)
            self.fc1 = nn.Linear(months * 2 + 4, 8)
            self.drop = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
            self.fc2 = nn.Linear(8, 22)
            self.touch_rng_in_eval = touch_rng_in_eval
            self.record_modes = record_modes
            self.record_rng = record_rng
            self.modes: List[bool] = []
            self.rng_probes: List[Any] = []

        def forward(self, x: Any, month: Any, wet: Any) -> Any:
            del wet
            if self.record_modes:
                self.modes.append(bool(self.training))
            if self.record_rng and self.training:
                # Read RNG state without consuming random numbers.
                self.rng_probes.append(torch.get_rng_state().clone().numpy().tobytes())
            if self.touch_rng_in_eval and not self.training:
                # Deliberately perturb all three RNGs during eval to verify isolation.
                _ = random.random()
                _ = np.random.random()
                _ = torch.rand(5)
            pooled = x.mean(dim=(-2, -1)).reshape(x.shape[0], -1)
            emb = self.month_emb(month)
            h = torch.tanh(self.fc1(torch.cat([pooled, emb], dim=-1)))
            h = self.drop(h)
            return self.fc2(h)

    def _tiny_cfg(
        pre_epochs: int = 12,
        pre_checkpoints: Tuple[int, ...] = (4, 8, 12),
        ft_steps: Tuple[int, ...] = (0, 24, 72, 144, 240),
        batch_size: int = 32,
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
            cmip5_train_range=(2, 3),
            soda_dev_train_range=(2, 4),
            soda_dev_val_range=(8, 10),
            soda_refit_range=(2, 10),
            log_interval=100,
        )

    def _make_fake_repo(base: Path, suffix: str = "v1") -> Path:
        repo = base / f"repo_{suffix}"
        pkg = repo / "ocean"
        pkg.mkdir(parents=True, exist_ok=True)
        for rel in learning_mod.CORE_CODE_RELPATHS:
            fname = rel.split("/", 1)[1]
            (pkg / fname).write_text(f"# fake {fname} {suffix}\n", encoding="utf-8")
        return repo

    def _build_windows_for_test(cfg: train_mod.TrainConfig, n_tr: int, n_va: int, salt: str = "std") -> Dict[str, Any]:
        tr_first, tr_stop = cfg.soda_dev_train_range
        va_first, va_stop = cfg.soda_dev_val_range
        meta: Dict[str, Any] = {
            "isolated": True,
            "months": int(cfg.months),
            "soda_dev_train_range": [int(tr_first), int(tr_stop)],
            "soda_dev_val_range": [int(va_first), int(va_stop)],
            "soda_dev_train_issues": int(n_tr),
            "soda_dev_val_issues": int(n_va),
            "soda_dev_train_years": int(tr_stop - tr_first),
            "soda_dev_val_years": int(va_stop - va_first),
            "soda_dev_train_origin_min": int(12 * tr_first + 2),
            "soda_dev_train_origin_max": int(12 * tr_stop + 22),
            "soda_dev_val_origin_min": int(12 * va_first + 2),
            "soda_dev_val_origin_max": int(12 * va_stop + 22),
            "soda_dev_train_target_start_min": int(24 + 12 * tr_first),
            "soda_dev_train_target_end_max": int(24 + 12 * (tr_stop - 1) + 11 + 2),
            "soda_dev_val_target_start_min": int(24 + 12 * va_first),
            "soda_dev_val_target_end_max": int(24 + 12 * (va_stop - 1) + 11 + 2),
        }
        meta["sha256"] = _sha256_bytes(f"win:{salt}:{json.dumps(meta, sort_keys=True)}".encode("utf-8"))
        return meta

    def _build_dev_data_digest_for_test(salt: str = "std") -> Dict[str, Any]:
        def _arch(name: str, members: int, rows: int) -> Dict[str, Any]:
            specs = {
                "fields": ([members, 12 * rows + 24, 2, 24, 72], "float32"),
                "labels": ([members, rows, 12], "float32"),
                "wet": ([members, 2, 24, 72], "bool"),
                "lat": ([24], "float32"),
                "lon": ([72], "float32"),
            }
            arrays: Dict[str, Dict[str, Any]] = {}
            h = hashlib.sha256()
            h.update(f"archive={name}\n".encode("utf-8"))
            for attr in ("fields", "labels", "wet", "lat", "lon"):
                shape, dtype = specs[attr]
                dig = _sha256_bytes(f"{salt}:{name}:{attr}:{shape}:{dtype}".encode("utf-8"))
                arrays[attr] = {"shape": shape, "dtype": dtype, "sha256": dig}
                h.update(f"{attr}:{shape}:{dtype}:{dig}\n".encode("utf-8"))
            return {"name": name, "arrays": arrays, "sha256": h.hexdigest()}

        archives = {
            "CMIP5": _arch("CMIP5", 1, 3),
            "SODA": _arch("SODA", 1, 10),
        }
        issue_counts = {"cmip5_train": 33, "soda_dev_train": 45, "soda_dev_val": 45}
        comb = hashlib.sha256()
        for name in sorted(archives):
            comb.update(f"archive:{name}:{archives[name]['sha256']}\n".encode("utf-8"))
        for key in sorted(issue_counts):
            comb.update(f"issues:{key}:{issue_counts[key]}\n".encode("utf-8"))
        return {"archives": archives, "issue_counts": issue_counts, "sha256": comb.hexdigest()}


class TestOceanLearningPurePython(unittest.TestCase):
    """Pure-Python CLI, overwrite guard, statistics, and static source tests."""

    def test_cli_parse_and_reject_invalid_args(self) -> None:
        r_args = learning_mod.parse_args(
            ["replay", "--model", "Hu", "--seed", "42", "--data", "data", "--root", "RUN", "--threads", "4"]
        )
        self.assertEqual(r_args.command, "replay")
        self.assertEqual(r_args.model, "Hu")
        self.assertEqual(r_args.seed, 42)
        self.assertEqual(r_args.threads, 4)

        s_args = learning_mod.parse_args(
            ["summarize", "--root", "RUN", "--out", "RUN/learning_summary.csv"]
        )
        self.assertEqual(s_args.command, "summarize")
        self.assertEqual(s_args.root, Path("RUN"))
        self.assertEqual(s_args.out, Path("RUN/learning_summary.csv"))

        with self.assertRaises(ValueError):
            learning_mod.parse_args(
                ["replay", "--model", "A", "--seed", "42", "--data", "d", "--root", "r", "--threads", "0"]
            )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                learning_mod.parse_args(["replay", "--model", "Z", "--seed", "42", "--data", "d", "--root", "r"])
            with self.assertRaises(SystemExit):
                learning_mod.parse_args(["replay", "--model", "A", "--seed", "41", "--data", "d", "--root", "r"])
            with self.assertRaises(SystemExit):
                learning_mod.parse_args(["replay", "--model", "A", "--seed", "47", "--data", "d", "--root", "r"])

    def test_exclusive_write_protects_existing_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "out.json"
            learning_mod._exclusive_write_bytes(target, b"first\n", "out.json")
            self.assertEqual(target.read_bytes(), b"first\n")

            with self.assertRaises(FileExistsError):
                learning_mod._exclusive_write_bytes(target, b"second\n", "out.json")
            self.assertEqual(target.read_bytes(), b"first\n")
            self.assertEqual([p.name for p in root.iterdir()], ["out.json"])

            dangling = root / "dangling.csv"
            try:
                dangling.symlink_to(root / "missing.csv")
            except (OSError, NotImplementedError):
                dangling = None
            if dangling is not None:
                with self.assertRaises(FileExistsError):
                    learning_mod._exclusive_write_bytes(dangling, b"x\n", "dangling.csv")

    def test_exclusive_write_windows_link_fallback_and_posix_passthrough(self) -> None:
        class _OsProxy:
            def __init__(self, fake_name: str, fake_link: Any, fake_open: Any = None) -> None:
                self.name = fake_name
                self.link = fake_link
                if fake_open is not None:
                    self.open = fake_open

            def __getattr__(self, attr: str) -> Any:
                return getattr(os, attr)

        def _win_perm_error(src: str, dst: str) -> None:
            del src, dst
            err = PermissionError(errno.EACCES, "Access is denied")
            err.winerror = 5  # type: ignore[attr-defined]
            raise err

        def _posix_perm_error(src: str, dst: str) -> None:
            del src, dst
            raise PermissionError(errno.EACCES, "Permission denied")

        def _exists_error(src: str, dst: str) -> None:
            del src, dst
            raise FileExistsError(errno.EEXIST, "File exists")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"line1\nline2\n"
            win_target = root / "win_out.json"
            with mock.patch.object(learning_mod, "os", _OsProxy("nt", _win_perm_error)):
                learning_mod._exclusive_write_bytes(win_target, payload, "win_out.json")
                self.assertEqual(win_target.read_bytes(), payload)
                self.assertNotIn(b"\r\n", win_target.read_bytes())
                self.assertEqual([p.name for p in root.iterdir()], ["win_out.json"])

                with self.assertRaises(FileExistsError):
                    learning_mod._exclusive_write_bytes(win_target, b"overwrite\n", "win_out.json")
                self.assertEqual(win_target.read_bytes(), payload)

            race_target = root / "race_out.json"
            open_called = False

            def _forbidden_open(*args: Any, **kwargs: Any) -> int:
                nonlocal open_called
                open_called = True
                return os.open(*args, **kwargs)

            with mock.patch.object(learning_mod, "os", _OsProxy("nt", _exists_error, _forbidden_open)):
                with self.assertRaises(FileExistsError):
                    learning_mod._exclusive_write_bytes(race_target, payload, "race_out.json")
            self.assertFalse(open_called)
            self.assertFalse(race_target.exists())

            posix_target = root / "posix_out.json"
            with mock.patch.object(learning_mod, "os", _OsProxy("posix", _posix_perm_error)):
                with self.assertRaises(PermissionError):
                    learning_mod._exclusive_write_bytes(posix_target, payload, "posix_out.json")
            self.assertFalse(posix_target.exists())
            self.assertEqual([p.name for p in root.iterdir()], ["win_out.json"])

    def test_mean_std_pop_ddof0(self) -> None:
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        mean, std = learning_mod._mean_std_pop(vals)
        self.assertAlmostEqual(mean, 3.0, places=14)
        self.assertAlmostEqual(std, math.sqrt(2.0), places=14)
        with self.assertRaises(ValueError):
            learning_mod._mean_std_pop([1.0, float("nan")])

    def test_static_source_clean_of_hindcast_and_personal_paths(self) -> None:
        src_path = Path(learning_mod.__file__).resolve()
        test_path = Path(__file__).resolve()
        src_text = src_path.read_text(encoding="utf-8")
        self.assertNotIn("godas", src_text.lower())
        sensitive_re = re.compile(
            rb"(?i)(?:[A-Z]:[\\/]Users[\\/]|/home/[a-z0-9._-]+/|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----)"
        )
        self.assertIsNone(sensitive_re.search(src_path.read_bytes()))
        self.assertIsNone(sensitive_re.search(test_path.read_bytes()))


@unittest.skipUnless(HAS_ML, "requires numpy and torch")
class TestLearningReplay(unittest.TestCase):
    """Trajectory/RNG isolation, provenance completeness, rejection, and overwrite tests."""

    def _assert_no_path_leak(self, text: str, path: Path) -> None:
        resolved = path.resolve()
        for variant in (str(path), path.as_posix(), str(resolved), resolved.as_posix()):
            self.assertNotIn(variant, text)

    def _run_develop_hu(
        self,
        root: Path,
        cfg: train_mod.TrainConfig,
        data_mod: FakeDataModule,
        repo_root: Optional[Path] = None,
        seed: int = 42,
        threads: int = 1,
        dropout_p: float = 0.5,
    ) -> Dict[str, Any]:
        with redirect_stdout(io.StringIO()):
            return train_mod.run_develop(
                "Hu",
                seed,
                root / "fake_data",
                root / "run",
                threads=threads,
                config=cfg,
                data_module=data_mod,
                model_builder=lambda n, months=3: TinyDropoutModel(
                    months=months, dropout_p=dropout_p
                ),
                repo_root=repo_root,
            )

    def test_replay_trajectory_rng_isolation_and_eval_fit_rmse(self) -> None:
        cfg = _tiny_cfg(
            pre_epochs=12,
            pre_checkpoints=(4, 8, 12),
            ft_steps=(0, 24, 72, 144, 240),
            batch_size=32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_data = FakeDataModule(cmip5_rows=3, soda_rows=10, seed=77)
            done = self._run_develop_hu(root, cfg, dev_data, seed=42, threads=1, dropout_p=0.5)

            # Capture RNG state isolation and eval-mode execution on replay.
            replay_data = FakeDataModule(cmip5_rows=3, soda_rows=10, seed=77)
            replay_models: List[TinyDropoutModel] = []

            def replay_builder(name: str, months: int = 3) -> TinyDropoutModel:
                m = TinyDropoutModel(
                    months=months,
                    dropout_p=0.5,
                    touch_rng_in_eval=True,
                    record_modes=True,
                    record_rng=True,
                )
                replay_models.append(m)
                return m

            # Check _score_fit_and_val preserves all three RNG streams and training mode.
            probe_model = TinyDropoutModel(months=3, dropout_p=0.5, touch_rng_in_eval=True)
            probe_model.train()
            random.seed(2026)
            np.random.seed(2026)
            torch.manual_seed(2026)
            py_before = random.getstate()
            np_before = np.random.get_state()
            th_before = torch.get_rng_state().clone()
            soda = replay_data.archives["SODA"]
            tr_issues = replay_data.make_issues(soda, 2, 4, months=3)
            va_issues = replay_data.make_issues(soda, 8, 10, months=3)
            tr_truth = replay_data.cube(tr_issues, tr_issues.y)
            va_truth = replay_data.cube(va_issues, va_issues.y)
            _ = learning_mod._score_fit_and_val(
                probe_model, replay_data, soda, tr_issues, tr_truth, va_issues, va_truth, 32
            )
            self.assertTrue(probe_model.training)
            self.assertEqual(random.getstate(), py_before)
            self.assertEqual(np.random.get_state()[0], np_before[0])
            self.assertTrue(np.array_equal(np.random.get_state()[1], np_before[1]))
            self.assertTrue(torch.equal(torch.get_rng_state(), th_before))

            # Run full read-only replay.
            replay_data.loaded.clear()
            out_payload = learning_mod.replay_soda_learning(
                "Hu",
                42,
                root / "fake_data",
                root / "run",
                threads=1,
                config=cfg,
                data_module=replay_data,
                model_builder=replay_builder,
            )

            # Read-only SODA only: never loads CMIP5 or GODAS.
            self.assertEqual(replay_data.loaded, ["SODA"])
            self.assertEqual(out_payload["max_abs_err"], 0.0)
            self.assertEqual(len(replay_models), 3)
            for m in replay_models:
                self.assertIn(False, m.modes)
                self.assertIn(True, m.modes)
                self.assertEqual(len(m.rng_probes), 240)

            # Check RNG state sequence across pre04, pre08, pre12 is identical without consuming RNG.
            for m_idx in (1, 2):
                self.assertEqual(replay_models[0].rng_probes, replay_models[m_idx].rng_probes)

            # Verify replay JSON provenance completeness, no arrays, and no local paths.
            out_json_path = root / "run" / "learning" / "Hu" / "42.json"
            self.assertTrue(out_json_path.is_file())
            raw_text = out_json_path.read_text(encoding="utf-8")
            self._assert_no_path_leak(raw_text, root)
            disk_payload = json.loads(raw_text)
            self.assertEqual(disk_payload, out_payload)
            self.assertEqual(set(disk_payload.keys()), set(learning_mod._REPLAY_KEYS))
            self.assertNotIn("pred", disk_payload)
            self.assertNotIn("truth", disk_payload)
            self.assertEqual(disk_payload["artifacts"]["dev_npz"], done["sha256"])
            self.assertEqual(
                disk_payload["artifacts"]["dev_done_json"],
                _sha256_file(root / "run" / "dev" / "Hu" / "42" / "done.json"),
            )
            self.assertEqual(disk_payload["artifacts"]["pre_sha256"], done["pre_sha256"])
            self.assertEqual(disk_payload["code_sha256"], done["code_sha256"])
            self.assertEqual(disk_payload["code_digest"], done["code_digest"])
            self.assertEqual(disk_payload["soda_digest"], done["data_digest"]["archives"]["SODA"])
            self.assertEqual(disk_payload["max_abs_err_tol"], 1e-4)

            # Confirm step=0 and step=240 fit_rmse equal manual fixed-weight eval scoring,
            # and confirm cumulative dropout training batch MSE differs from eval fit_rmse.
            check_model = TinyDropoutModel(months=3, dropout_p=0.5)
            check_model.load_state_dict(
                torch.load(
                    root / "run" / "dev" / "Hu" / "42" / "pre04.pt",
                    map_location="cpu",
                    weights_only=True,
                ),
                strict=True,
            )
            fit_cube0 = train_mod.evaluate_cube(check_model, replay_data, soda, tr_issues, 32)
            expected_fit0 = train_mod.equal_weight_cell_rmse(fit_cube0, tr_truth)
            self.assertAlmostEqual(
                disk_payload["metrics"]["4"]["0"]["fit_rmse"], expected_fit0, places=12
            )

            opt = torch.optim.AdamW(
                check_model.parameters(), lr=cfg.ft_lr, weight_decay=cfg.weight_decay
            )
            check_model.train()
            torch.manual_seed(train_mod.derive_torch_seed(42, "soda_torch"))
            cum = 0
            ep_idx = 0
            loss_sum = 0.0
            while cum < 240:
                ep_idx += 1
                srng = np.random.default_rng(train_mod.derive_seed(42, "soda_shuffle", ep_idx))
                for idx in train_mod.iter_epoch_batches(len(tr_issues.origin), 32, srng):
                    bx, bm, bw, by, bv = train_mod._batch_to_cpu_tensors(
                        replay_data, soda, tr_issues, idx
                    )
                    loss_sum += train_mod._train_step(
                        check_model, opt, bx, bm, bw, by, bv, cfg.grad_clip
                    )
                    cum += 1
                    if cum >= 240:
                        break
            fit_cube240 = train_mod.evaluate_cube(check_model, replay_data, soda, tr_issues, 32)
            expected_fit240 = train_mod.equal_weight_cell_rmse(fit_cube240, tr_truth)
            self.assertAlmostEqual(
                disk_payload["metrics"]["4"]["240"]["fit_rmse"], expected_fit240, places=12
            )
            # Dropout batch RMSE must NOT equal fixed-weight eval-mode fit RMSE.
            cum_batch_rmse = math.sqrt(loss_sum / 240.0)
            self.assertNotAlmostEqual(
                disk_payload["metrics"]["4"]["240"]["fit_rmse"], cum_batch_rmse, places=3
            )

            # Overwrite protection: existing replay JSON is never modified.
            orig_bytes = out_json_path.read_bytes()
            with self.assertRaises(FileExistsError):
                learning_mod.replay_soda_learning(
                    "Hu",
                    42,
                    root / "fake_data",
                    root / "run",
                    threads=1,
                    config=cfg,
                    data_module=replay_data,
                    model_builder=replay_builder,
                )
            self.assertEqual(out_json_path.read_bytes(), orig_bytes)

    def test_replay_rejects_tampered_artifacts_and_inconsistent_predictions(self) -> None:
        cfg = _tiny_cfg(pre_epochs=4, pre_checkpoints=(4,), ft_steps=(0, 2), batch_size=32)

        def _make_base_run(base: Path, repo: Optional[Path] = None) -> Tuple[Path, FakeDataModule]:
            data_mod = FakeDataModule(cmip5_rows=3, soda_rows=10, seed=88)
            self._run_develop_hu(base, cfg, data_mod, repo_root=repo, seed=42, threads=1, dropout_p=0.0)
            return base / "run", data_mod

        def _expect_fail(run_root: Path, data_mod: FakeDataModule, *, repo: Optional[Path] = None,
                         use_cfg: Optional[train_mod.TrainConfig] = None, threads: int = 1,
                         model: str = "Hu", seed: int = 42) -> None:
            with self.assertRaises((ValueError, FileNotFoundError)):
                learning_mod.replay_soda_learning(
                    model,
                    seed,
                    run_root.parent / "fake_data",
                    run_root,
                    threads=threads,
                    config=cfg if use_cfg is None else use_cfg,
                    data_module=data_mod,
                    model_builder=lambda n, months=3: TinyDropoutModel(months=months, dropout_p=0.0),
                    repo_root=repo,
                )
            self.assertFalse((run_root / "learning" / model / f"{seed}.json").exists())

        # 1. Tampered pre04.pt SHA
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root, dm = _make_base_run(root)
            pt_path = run_root / "dev" / "Hu" / "42" / "pre04.pt"
            pt_path.write_bytes(pt_path.read_bytes() + b"x")
            _expect_fail(run_root, dm)

        # 2. Tampered dev.npz SHA
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root, dm = _make_base_run(root)
            npz_path = run_root / "dev" / "Hu" / "42" / "dev.npz"
            npz_path.write_bytes(npz_path.read_bytes() + b"y")
            _expect_fail(run_root, dm)

        # 3. Mismatched threads, model, seed (including bool), config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root, dm = _make_base_run(root)
            _expect_fail(run_root, dm, threads=2)

            done_path = run_root / "dev" / "Hu" / "42" / "done.json"
            orig_doc = json.loads(done_path.read_text(encoding="utf-8"))

            for mutate in (
                lambda d: d.update({"model": "A"}),
                lambda d: d.update({"seed": 43}),
                lambda d: d.update({"seed": True}),
                lambda d: d["config"].update({"batch_size": 16}),
                lambda d: d["config"].update({"batch_size": True}),
                lambda d: d["config"].update({"soda_dev_train_range": [2, 5]}),
                lambda d: d.pop("threads"),
            ):
                bad_doc = json.loads(json.dumps(orig_doc))
                mutate(bad_doc)
                done_path.write_text(json.dumps(bad_doc), encoding="utf-8")
                _expect_fail(run_root, dm)

            done_path.write_text(json.dumps(orig_doc), encoding="utf-8")
            bad_cfg = _tiny_cfg(pre_epochs=4, pre_checkpoints=(4,), ft_steps=(0, 3), batch_size=32)
            _expect_fail(run_root, dm, use_cfg=bad_cfg)

        # 4. Mismatched code_digest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_fake_repo(root, "v1")
            run_root, dm = _make_base_run(root, repo=repo)
            (repo / "ocean" / "train.py").write_text("# modified\n", encoding="utf-8")
            _expect_fail(run_root, dm, repo=repo)

        # 5. Mismatched SODA archive digest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root, _ = _make_base_run(root)
            mutated_dm = FakeDataModule(cmip5_rows=3, soda_rows=10, seed=88, mutate_soda=True)
            _expect_fail(run_root, mutated_dm)

        # CLI main() non-zero exit verification on replay rejection paths.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_run = root / "missing_run"
            with redirect_stderr(io.StringIO()):
                rc_missing = learning_mod.main(
                    ["replay", "--model", "Hu", "--seed", "42", "--data", str(root / "d"), "--root", str(missing_run), "--threads", "4"]
                )
                rc_bad_thr = learning_mod.main(
                    ["replay", "--model", "Hu", "--seed", "42", "--data", str(root / "d"), "--root", str(missing_run), "--threads", "0"]
                )
            self.assertNotEqual(rc_missing, 0)
            self.assertNotEqual(rc_bad_thr, 0)
            self.assertFalse((missing_run / "learning" / "Hu" / "42.json").exists())

            run_root, _ = _make_base_run(root)
            with redirect_stderr(io.StringIO()):
                rc_bad_cfg = learning_mod.main(
                    ["replay", "--model", "Hu", "--seed", "42", "--data", str(root / "fake_data"), "--root", str(run_root), "--threads", "1"]
                )
            self.assertNotEqual(rc_bad_cfg, 0)
            self.assertFalse((run_root / "learning" / "Hu" / "42.json").exists())

        # 6. Mismatched truth (1 ULP shift), non-finite prediction, and max_abs_err > 1e-4
        for mode in ("truth_ulp", "pred_nan", "pred_drift"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_root, dm = _make_base_run(root)
                dev_dir = run_root / "dev" / "Hu" / "42"
                npz_path = dev_dir / "dev.npz"
                done_path = dev_dir / "done.json"
                with np.load(npz_path, allow_pickle=False) as z:
                    pred = z["pred"].copy()
                    truth = z["truth"].copy()
                if mode == "truth_ulp":
                    truth[0, 0, 0] = np.nextafter(truth[0, 0, 0], np.float32(np.inf))
                elif mode == "pred_nan":
                    pred[0, 0, 0, 0, 0] = np.float32(np.nan)
                else:
                    pred[0, 1, 0, 0, 0] += np.float32(2e-4)
                np.savez(npz_path, pred=pred, truth=truth)
                doc = json.loads(done_path.read_text(encoding="utf-8"))
                doc["sha256"] = _sha256_file(npz_path)
                if mode != "pred_nan":
                    doc["dev_rmse"]["4"]["0"] = train_mod.equal_weight_cell_rmse(pred[0, 0], truth)
                    doc["dev_rmse"]["4"]["2"] = train_mod.equal_weight_cell_rmse(pred[0, 1], truth)
                done_path.write_text(json.dumps(doc), encoding="utf-8")
                _expect_fail(run_root, dm)


@unittest.skipUnless(HAS_ML, "requires numpy and torch")
class TestLearningSummarize(unittest.TestCase):
    """Completeness, S-gate handling, exact aggregation math, and overwrite tests."""

    def _build_full_run(
        self,
        root: Path,
        cfg: train_mod.TrainConfig,
        *,
        static_required: bool,
        repo_root: Path,
        add_stray_s_learning: bool = False,
        custom_errors: Optional[Mapping[Tuple[str, int, int, int], float]] = None,
        custom_fits: Optional[Mapping[Tuple[str, int, int, int], float]] = None,
        custom_vals: Optional[Mapping[Tuple[str, int, int, int], float]] = None,
    ) -> Tuple[List[str], Dict[str, Any]]:
        models = ["A", "B", "C", "Hu"] + (["S"] if static_required else [])
        code_map, code_digest = learning_mod._expected_core_code_digests(repo_root=repo_root)
        script_sha = _sha256_file(Path(learning_mod.__file__).resolve())
        data_digest = _build_dev_data_digest_for_test()
        windows = _build_windows_for_test(cfg, 45, 45)

        rng = np.random.default_rng(314)
        n_val_years = cfg.soda_dev_val_range[1] - cfg.soda_dev_val_range[0]
        truth = rng.normal(loc=0.0, scale=1.0, size=(n_val_years, 12, 22)).astype(np.float32)
        truth_sha = _sha256_bytes(np.ascontiguousarray(truth, dtype="<f4").tobytes())

        dev_digests: Dict[str, str] = {}
        csv_rows: List[List[Any]] = []
        chosen: Dict[str, Dict[str, Any]] = {}
        expected_stats: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

        params_by_model = {
            "A": (1000, 1000),
            "B": (1200, 1200),
            "C": (1100, 1100),
            "Hu": (2000, 2000),
            "S": (1150, 1150),
        }

        for m_idx, model in enumerate(models):
            p_total, p_train = params_by_model[model]
            seed_val_rmses: Dict[Tuple[int, int, int], float] = {}
            seed_fit_rmses: Dict[Tuple[int, int, int], float] = {}
            seed_errs: Dict[Tuple[int, int, int], float] = {}

            for s_idx, seed in enumerate(learning_mod.VALID_SEEDS):
                pred = np.empty(
                    (len(cfg.pre_checkpoints), len(cfg.ft_steps), n_val_years, 12, 22),
                    dtype=np.float32,
                )
                dev_rmse_map: Dict[str, Dict[str, float]] = {}
                metrics_map: Dict[str, Dict[str, Dict[str, float]]] = {}
                overall_err = 0.0

                for e_idx, ep in enumerate(cfg.pre_checkpoints):
                    ep_key = str(ep)
                    dev_rmse_map[ep_key] = {}
                    metrics_map[ep_key] = {}
                    for st_idx, st in enumerate(cfg.ft_steps):
                        st_key = str(st)
                        default_val = 0.70 + 0.02 * m_idx + 0.01 * s_idx + 0.005 * e_idx + 0.004 * st_idx
                        default_fit = 0.65 + 0.01 * m_idx + 0.005 * s_idx + 0.002 * e_idx - 0.01 * st_idx
                        target_val = (
                            custom_vals[(model, seed, ep, st)]
                            if custom_vals and (model, seed, ep, st) in custom_vals
                            else default_val
                        )
                        fit_val = (
                            custom_fits[(model, seed, ep, st)]
                            if custom_fits and (model, seed, ep, st) in custom_fits
                            else default_fit
                        )
                        err_val = (
                            custom_errors[(model, seed, ep, st)]
                            if custom_errors and (model, seed, ep, st) in custom_errors
                            else 0.0
                        )
                        pred[e_idx, st_idx] = truth + np.float32(target_val)
                        exact_val = train_mod.equal_weight_cell_rmse(pred[e_idx, st_idx], truth)
                        dev_rmse_map[ep_key][st_key] = exact_val
                        metrics_map[ep_key][st_key] = {
                            "fit_rmse": float(fit_val),
                            "val_rmse": float(exact_val),
                            "val_minus_fit": float(exact_val - fit_val),
                            "max_abs_err": float(err_val),
                        }
                        overall_err = max(overall_err, float(err_val))
                        seed_val_rmses[(seed, ep, st)] = float(exact_val)
                        seed_fit_rmses[(seed, ep, st)] = float(fit_val)
                        seed_errs[(seed, ep, st)] = float(err_val)

                dev_dir = root / "dev" / model / str(seed)
                dev_dir.mkdir(parents=True, exist_ok=True)
                pre_sha: Dict[str, str] = {}
                for ep in cfg.pre_checkpoints:
                    pt_path = dev_dir / f"pre{ep:02d}.pt"
                    pt_bytes = f"fake-ckpt:{model}:{seed}:{ep}".encode("utf-8")
                    pt_path.write_bytes(pt_bytes)
                    pre_sha[str(ep)] = _sha256_bytes(pt_bytes)
                    dev_digests[f"dev/{model}/{seed}/pre{ep:02d}.pt"] = pre_sha[str(ep)]

                npz_path = dev_dir / "dev.npz"
                np.savez(npz_path, pred=pred, truth=truth)
                npz_sha = _sha256_file(npz_path)
                dev_digests[f"dev/{model}/{seed}/dev.npz"] = npz_sha

                done_doc = {
                    "stage": "develop",
                    "model": model,
                    "seed": int(seed),
                    "sha256": npz_sha,
                    "pre_sha256": pre_sha,
                    "config": cfg.to_dict(),
                    "threads": 4,
                    "resumed": False,
                    "code_sha256": code_map,
                    "code_digest": code_digest,
                    "data_digest": data_digest,
                    "params_total": p_total,
                    "params_trainable": p_train,
                    "elapsed_sec": 1.0,
                    "cmip5_sec": 0.5,
                    "soda_sec": 0.5,
                    "pred_shape": [int(d) for d in pred.shape],
                    "truth_shape": [int(d) for d in truth.shape],
                    "dev_rmse": dev_rmse_map,
                }
                done_path = dev_dir / "done.json"
                done_bytes = (json.dumps(done_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
                done_path.write_bytes(done_bytes)
                done_sha = _sha256_bytes(done_bytes)
                dev_digests[f"dev/{model}/{seed}/done.json"] = done_sha

                learn_dir = root / "learning" / model
                learn_dir.mkdir(parents=True, exist_ok=True)
                learn_doc = {
                    "schema_version": 1,
                    "stage": "soda_learning_replay",
                    "model": model,
                    "seed": int(seed),
                    "threads": 4,
                    "config": cfg.to_dict(),
                    "pre_checkpoints": [int(e) for e in cfg.pre_checkpoints],
                    "ft_steps": [int(s) for s in cfg.ft_steps],
                    "code_sha256": code_map,
                    "code_digest": code_digest,
                    "learning_script_sha256": script_sha,
                    "data_digest_sha256": data_digest["sha256"],
                    "soda_digest": data_digest["archives"]["SODA"],
                    "issue_counts": {
                        "soda_dev_train": 45,
                        "soda_dev_val": 45,
                    },
                    "truth_sha256": truth_sha,
                    "windows": windows,
                    "artifacts": {
                        "dev_done_json": done_sha,
                        "dev_npz": npz_sha,
                        "pre_sha256": pre_sha,
                    },
                    "params_total": p_total,
                    "params_trainable": p_train,
                    "max_abs_err": float(overall_err),
                    "max_abs_err_tol": 1e-4,
                    "metrics": metrics_map,
                }
                (learn_dir / f"{seed}.json").write_text(
                    json.dumps(learn_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )

            best_tuple = None
            for ep in cfg.pre_checkpoints:
                pre_max = max(
                    seed_errs[(sd, ep, st)] for sd in learning_mod.VALID_SEEDS for st in cfg.ft_steps
                )
                for st_idx, st in enumerate(cfg.ft_steps):
                    vals = [seed_val_rmses[(sd, ep, st)] for sd in learning_mod.VALID_SEEDS]
                    fits = [seed_fit_rmses[(sd, ep, st)] for sd in learning_mod.VALID_SEEDS]
                    errs = [seed_errs[(sd, ep, st)] for sd in learning_mod.VALID_SEEDS]
                    mean_val = sum(vals) / 5.0
                    mean_fit = sum(fits) / 5.0
                    sd_val = math.sqrt(sum((v - mean_val) ** 2 for v in vals) / 5.0)
                    sd_fit = math.sqrt(sum((f - mean_fit) ** 2 for f in fits) / 5.0)
                    mean_gap = sum(v - f for v, f in zip(vals, fits)) / 5.0
                    cand = (mean_val, ep, st)
                    if best_tuple is None or cand < best_tuple:
                        best_tuple = cand
                    if st_idx == 0:
                        cnt: Optional[int] = None
                    else:
                        prev_st = cfg.ft_steps[st_idx - 1]
                        cnt = sum(
                            1
                            for sd in learning_mod.VALID_SEEDS
                            if seed_fit_rmses[(sd, ep, st)] < seed_fit_rmses[(sd, ep, prev_st)]
                            and seed_val_rmses[(sd, ep, st)] > seed_val_rmses[(sd, ep, prev_st)]
                        )
                    expected_stats[(model, ep, st)] = {
                        "fit_mean": mean_fit,
                        "fit_sd": sd_fit,
                        "val_mean": mean_val,
                        "val_sd": sd_val,
                        "gap_mean": mean_gap,
                        "max_err": max(errs),
                        "pre_max_err": pre_max,
                        "count": cnt,
                    }

            assert best_tuple is not None
            chosen[model] = {
                "epoch": best_tuple[1],
                "step": best_tuple[2],
                "rmse": best_tuple[0],
                "ensemble_r": 0.9,
                "ensemble_rmse": best_tuple[0],
                "long_r": 0.85,
                "long_rmse": best_tuple[0],
            }
            for ep in cfg.pre_checkpoints:
                for st in cfg.ft_steps:
                    mean_val = expected_stats[(model, ep, st)]["val_mean"]
                    is_sel = ep == best_tuple[1] and st == best_tuple[2]
                    csv_rows.append(
                        [
                            model,
                            ep,
                            st,
                            repr(mean_val),
                            repr(0.9) if is_sel else "",
                            repr(mean_val),
                            repr(0.85) if is_sel else "",
                            repr(mean_val),
                            "true" if is_sel else "false",
                        ]
                    )

        if add_stray_s_learning and not static_required:
            stray = root / "learning" / "S"
            stray.mkdir(parents=True, exist_ok=True)
            (stray / "42.json").write_text("{}\n", encoding="utf-8")

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(learning_mod.DEV_SUMMARY_COLUMNS)
        writer.writerows(csv_rows)
        csv_bytes = buf.getvalue().encode("utf-8")
        (root / "dev_summary.csv").write_bytes(csv_bytes)

        sel_code = dict(code_map)
        sel_code["ocean/select.py"] = _sha256_bytes(b"fake-select")
        selection_doc = {
            "primary": "A",
            "static_required": bool(static_required),
            "models": models,
            "seeds": list(learning_mod.VALID_SEEDS),
            "epochs": [int(e) for e in cfg.pre_checkpoints],
            "steps": [int(s) for s in cfg.ft_steps],
            "chosen": chosen,
            "static_gate": {
                "A": {"long_r": 0.8, "long_rmse": 0.5},
                "B": {"long_r": 0.9 if static_required else 0.7, "long_rmse": 0.4 if static_required else 0.6},
                "C": {"long_r": 0.8, "long_rmse": 0.5},
                "triggered": bool(static_required),
            },
            "truth_sha256": truth_sha,
            "digests": {
                "dev": dev_digests,
                "dev_summary_csv": _sha256_bytes(csv_bytes),
                "code": sel_code,
                "code_digest": code_digest,
                "data": data_digest,
            },
        }
        (root / "selection.json").write_text(
            json.dumps(selection_doc, indent=2) + "\n", encoding="utf-8"
        )
        return models, expected_stats

    def test_summarize_exact_math_ties_and_static_false_excludes_s(self) -> None:
        cfg = _tiny_cfg(
            pre_epochs=12,
            pre_checkpoints=(4, 8, 12),
            ft_steps=(0, 24, 72, 144, 240),
            batch_size=32,
        )
        custom_fits: Dict[Tuple[str, int, int, int], float] = {}
        custom_vals: Dict[Tuple[str, int, int, int], float] = {}
        custom_errs: Dict[Tuple[str, int, int, int], float] = {}

        # Craft model A, pre_epoch 4 across seeds 42..46:
        # step 0 -> 24: seeds 42, 43, 44 have fit down & val up (count = 3);
        #               seed 45 has fit tie & val up (NOT counted);
        #               seed 46 has fit down & val tie (NOT counted).
        # step 24 -> 72: all 5 seeds have fit down & val up (count = 5).
        # step 72 -> 144: 0 seeds have fit down & val up (count = 0).
        plan_a4 = {
            42: ([0.80, 0.70, 0.60, 0.50, 0.45], [0.90, 0.95, 1.00, 0.98, 0.97], [1e-6, 2e-6, 5e-5, 3e-6, 4e-6]),
            43: ([0.82, 0.75, 0.65, 0.55, 0.50], [0.88, 0.91, 0.94, 0.92, 0.90], [2e-6, 1e-6, 4e-6, 7e-6, 2e-6]),
            44: ([0.79, 0.71, 0.62, 0.58, 0.54], [0.92, 0.93, 0.96, 0.96, 0.95], [3e-6, 8e-6, 1e-6, 2e-6, 1e-6]),
            45: ([0.85, 0.85, 0.70, 0.75, 0.60], [0.91, 0.99, 1.05, 1.10, 1.00], [1e-6, 2e-6, 3e-6, 4e-6, 9e-5]),
            46: ([0.84, 0.72, 0.68, 0.66, 0.65], [0.93, 0.93, 0.99, 0.97, 0.96], [5e-6, 4e-6, 3e-6, 2e-6, 1e-6]),
        }
        for seed, (fits, vals, errs) in plan_a4.items():
            for st, f, v, e in zip(cfg.ft_steps, fits, vals, errs):
                custom_fits[("A", seed, 4, st)] = f
                custom_vals[("A", seed, 4, st)] = v
                custom_errs[("A", seed, 4, st)] = e

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            repo = _make_fake_repo(Path(tmp), "v1")
            models, expected = self._build_full_run(
                root,
                cfg,
                static_required=False,
                repo_root=repo,
                add_stray_s_learning=True,
                custom_errors=custom_errs,
                custom_fits=custom_fits,
                custom_vals=custom_vals,
            )
            self.assertEqual(models, ["A", "B", "C", "Hu"])

            out_csv = root / "learning_summary.csv"
            learning_mod.summarize_learning(root, out_csv, config=cfg, repo_root=repo)
            self.assertTrue(out_csv.is_file())

            # Only one summary CSV created (no extra sidecars).
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["dev", "dev_summary.csv", "learning", "learning_summary.csv", "selection.json"])

            parsed = list(csv.reader(io.StringIO(out_csv.read_text(encoding="utf-8"))))
            self.assertEqual(parsed[0], list(learning_mod.SUMMARY_COLUMNS))
            self.assertEqual(len(parsed) - 1, 60)
            self.assertNotIn("S", {r[0] for r in parsed[1:]})

            for row in parsed[1:]:
                key = (row[0], int(row[1]), int(row[2]))
                exp = expected[key]
                self.assertAlmostEqual(float(row[3]), exp["fit_mean"], places=12)
                self.assertAlmostEqual(float(row[4]), exp["fit_sd"], places=12)
                self.assertAlmostEqual(float(row[5]), exp["val_mean"], places=12)
                self.assertAlmostEqual(float(row[6]), exp["val_sd"], places=12)
                self.assertAlmostEqual(float(row[7]), exp["gap_mean"], places=12)
                self.assertAlmostEqual(float(row[8]), exp["max_err"], places=12)
                self.assertAlmostEqual(float(row[9]), exp["pre_max_err"], places=12)
                if exp["count"] is None:
                    self.assertEqual(row[10], "")
                else:
                    self.assertEqual(int(row[10]), exp["count"])

            # Check crafted counts and pre_max_abs_err for (A, 4).
            a4_rows = {int(r[2]): r for r in parsed[1:] if r[0] == "A" and int(r[1]) == 4}
            self.assertEqual(a4_rows[0][10], "")
            self.assertEqual(int(a4_rows[24][10]), 3)
            self.assertEqual(int(a4_rows[72][10]), 5)
            self.assertEqual(int(a4_rows[144][10]), 0)
            self.assertAlmostEqual(float(a4_rows[72][8]), 5e-5, places=12)
            self.assertAlmostEqual(float(a4_rows[0][9]), 9e-5, places=12)

            # Overwrite protection for summarize CSV.
            orig_bytes = out_csv.read_bytes()
            with self.assertRaises(FileExistsError):
                learning_mod.summarize_learning(root, out_csv, config=cfg, repo_root=repo)
            self.assertEqual(out_csv.read_bytes(), orig_bytes)

    def test_summarize_static_true_includes_s_and_rejects_incomplete_or_mismatch(self) -> None:
        cfg = _tiny_cfg(pre_epochs=8, pre_checkpoints=(4, 8), ft_steps=(0, 24), batch_size=32)

        # static_required=True includes S (5 * 2 * 2 = 20 rows).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            repo = _make_fake_repo(Path(tmp), "v1")
            models, _ = self._build_full_run(root, cfg, static_required=True, repo_root=repo)
            self.assertEqual(models, ["A", "B", "C", "Hu", "S"])
            out_csv = root / "summary.csv"
            learning_mod.summarize_learning(root, out_csv, config=cfg, repo_root=repo)
            rows = list(csv.reader(io.StringIO(out_csv.read_text(encoding="utf-8"))))
            self.assertEqual(len(rows) - 1, 20)
            self.assertEqual(sorted({r[0] for r in rows[1:]}), ["A", "B", "C", "Hu", "S"])

            # Missing S seed fails when static_required=True.
            (root / "learning" / "S" / "46.json").unlink()
            out_csv2 = root / "summary2.csv"
            with self.assertRaises((ValueError, FileNotFoundError)):
                learning_mod.summarize_learning(root, out_csv2, config=cfg, repo_root=repo)
            self.assertFalse(out_csv2.exists())

        # Rejection cases on static_required=False fixture.
        cases = (
            "missing_seed",
            "missing_model",
            "missing_pre_epoch",
            "missing_step",
            "extra_step",
            "err_over_tol",
            "loosened_tol",
            "val_rmse_mismatch",
            "script_sha_mismatch",
            "code_digest_mismatch",
            "soda_digest_mismatch",
            "windows_mismatch",
            "sel_mixes_s",
            "static_gate_conflict",
            "dev_summary_tampered",
            "done_missing",
            "done_seed_bool",
            "done_sha_mismatch",
            "done_pre_sha_mismatch",
            "done_params_mismatch",
        )
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                repo = _make_fake_repo(Path(tmp), "v1")
                self._build_full_run(root, cfg, static_required=False, repo_root=repo)
                target_json = root / "learning" / "B" / "44.json"
                if case == "missing_seed":
                    target_json.unlink()
                elif case == "missing_model":
                    for s in learning_mod.VALID_SEEDS:
                        (root / "learning" / "C" / f"{s}.json").unlink()
                    (root / "learning" / "C").rmdir()
                elif case == "done_missing":
                    (root / "dev" / "A" / "42" / "done.json").unlink()
                elif case == "dev_summary_tampered":
                    csv_path = root / "dev_summary.csv"
                    csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
                elif case == "sel_mixes_s":
                    sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
                    sel["models"].append("S")
                    (root / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
                elif case == "static_gate_conflict":
                    sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
                    sel["static_gate"]["triggered"] = True
                    (root / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
                elif case in ("done_seed_bool", "done_sha_mismatch", "done_pre_sha_mismatch", "done_params_mismatch"):
                    done_path = root / "dev" / "A" / "42" / "done.json"
                    done_doc = json.loads(done_path.read_text(encoding="utf-8"))
                    if case == "done_seed_bool":
                        done_doc["seed"] = True
                    elif case == "done_sha_mismatch":
                        done_doc["sha256"] = "0" * 64
                    elif case == "done_pre_sha_mismatch":
                        done_doc["pre_sha256"]["4"] = "0" * 64
                    else:
                        done_doc["params_total"] = 99999
                    new_bytes = (json.dumps(done_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
                    done_path.write_bytes(new_bytes)
                    new_sha = _sha256_bytes(new_bytes)
                    sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
                    sel["digests"]["dev"]["dev/A/42/done.json"] = new_sha
                    (root / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
                    learn_a42 = root / "learning" / "A" / "42.json"
                    ldoc = json.loads(learn_a42.read_text(encoding="utf-8"))
                    ldoc["artifacts"]["dev_done_json"] = new_sha
                    learn_a42.write_text(json.dumps(ldoc), encoding="utf-8")
                else:
                    doc = json.loads(target_json.read_text(encoding="utf-8"))
                    if case == "missing_pre_epoch":
                        del doc["metrics"]["8"]
                    elif case == "missing_step":
                        del doc["metrics"]["4"]["24"]
                    elif case == "extra_step":
                        doc["metrics"]["4"]["99"] = dict(doc["metrics"]["4"]["24"])
                    elif case == "err_over_tol":
                        doc["metrics"]["4"]["24"]["max_abs_err"] = 2e-4
                        doc["max_abs_err"] = 2e-4
                    elif case == "loosened_tol":
                        doc["max_abs_err_tol"] = 1e-3
                    elif case == "val_rmse_mismatch":
                        doc["metrics"]["4"]["24"]["val_rmse"] += 1e-5
                        doc["metrics"]["4"]["24"]["val_minus_fit"] = (
                            doc["metrics"]["4"]["24"]["val_rmse"]
                            - doc["metrics"]["4"]["24"]["fit_rmse"]
                        )
                    elif case == "script_sha_mismatch":
                        doc["learning_script_sha256"] = "0" * 64
                    elif case == "code_digest_mismatch":
                        doc["code_digest"] = "f" * 64
                    elif case == "soda_digest_mismatch":
                        doc["soda_digest"]["sha256"] = "1" * 64
                    elif case == "windows_mismatch":
                        doc["windows"]["sha256"] = "2" * 64
                    target_json.write_text(json.dumps(doc), encoding="utf-8")

                out_csv = root / "bad_summary.csv"
                with self.assertRaises((ValueError, FileNotFoundError)):
                    learning_mod.summarize_learning(root, out_csv, config=cfg, repo_root=repo)
                self.assertFalse(out_csv.exists())

        # static_required=True with entire learning/S/ directory missing.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            repo = _make_fake_repo(Path(tmp), "v1")
            self._build_full_run(root, cfg, static_required=True, repo_root=repo)
            for s in learning_mod.VALID_SEEDS:
                (root / "learning" / "S" / f"{s}.json").unlink()
            (root / "learning" / "S").rmdir()
            out_csv = root / "missing_s_dir.csv"
            with self.assertRaises(FileNotFoundError):
                learning_mod.summarize_learning(root, out_csv, config=cfg, repo_root=repo)
            self.assertFalse(out_csv.exists())

        # CLI main() non-zero exit verification on summarize rejection paths.
        with tempfile.TemporaryDirectory() as tmp:
            bad_out = Path(tmp) / "cli_bad.csv"
            with redirect_stderr(io.StringIO()):
                rc_missing = learning_mod.main(["summarize", "--root", str(Path(tmp) / "no_run"), "--out", str(bad_out)])
            self.assertNotEqual(rc_missing, 0)
            self.assertFalse(bad_out.exists())

            root = Path(tmp) / "run"
            repo = _make_fake_repo(Path(tmp), "v1")
            self._build_full_run(root, cfg, static_required=False, repo_root=repo)
            with redirect_stderr(io.StringIO()):
                rc_bad = learning_mod.main(["summarize", "--root", str(root), "--out", str(bad_out)])
            self.assertNotEqual(rc_bad, 0)
            self.assertFalse(bad_out.exists())

    def test_top_level_root_symlink_allowed_internal_symlink_rejected(self) -> None:
        cfg = _tiny_cfg(pre_epochs=4, pre_checkpoints=(4,), ft_steps=(0, 2), batch_size=32)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            real_run = base / "real_run"
            link_run = base / "link_run"
            repo = _make_fake_repo(base, "v1")
            self._build_full_run(real_run, cfg, static_required=False, repo_root=repo)
            try:
                link_run.symlink_to(real_run, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("directory symlinks unavailable on this platform")

            # Top-level symlinked --root succeeds for summarize.
            out_csv = link_run / "via_symlink.csv"
            learning_mod.summarize_learning(link_run, out_csv, config=cfg, repo_root=repo)
            self.assertTrue(out_csv.is_file())

            # Internal file symlink inside learning/ must still be rejected.
            orig_json = real_run / "learning" / "A" / "42.json"
            moved_json = base / "moved_42.json"
            moved_json.write_bytes(orig_json.read_bytes())
            orig_json.unlink()
            orig_json.symlink_to(moved_json)
            bad_out = link_run / "via_internal_symlink.csv"
            with self.assertRaises(FileNotFoundError):
                learning_mod.summarize_learning(link_run, bad_out, config=cfg, repo_root=repo)
            self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main()
