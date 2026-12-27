"""Synthetic unit tests for ocean_memory.training (no real archives or D*.py required)."""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from ocean import data as ocean_data
except ImportError:  # pragma: no cover - optional dependency
    ocean_data = None  # type: ignore[assignment]
from ocean import train as ocean_train
from ocean_memory import training as mem_train


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Unexpected non-finite JSON token: {token!r}")


def _read_json_strict(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)


def _snapshot_tree(root: Path) -> dict:
    snap = {}
    for item in sorted(root.rglob("*")):
        rel = item.relative_to(root).as_posix()
        if item.is_dir():
            snap[rel] = ("dir", 0, "")
        else:
            raw = item.read_bytes()
            snap[rel] = ("file", len(raw), hashlib.sha256(raw).hexdigest())
    return snap


def _make_fake_repo(base: Path, include_controls: bool = True, include_models: bool = False) -> Path:
    repo = base / "repo"
    relpaths = [
        "ocean/__init__.py",
        "ocean/data.py",
        "ocean/models.py",
        "ocean/train.py",
        "ocean_memory/__init__.py",
        "ocean_memory/training.py",
    ]
    if include_controls:
        relpaths.append("ocean_memory/controls.py")
    if include_models:
        relpaths.append("ocean_memory/models.py")
    for rel in relpaths:
        target = repo.joinpath(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# synthetic {rel}\n", encoding="utf-8")
    return repo


def _make_archive(name: str, members: int, rows: int, seed: int) -> ocean_data.Archive:
    rng = np.random.default_rng(seed)
    n_months = 12 * rows + 24
    fields = rng.normal(0.0, 0.25, size=(members, n_months, 2, 24, 72)).astype(np.float32)
    wet = np.ones((members, 2, 24, 72), dtype=bool)
    wet[:, 0, 0, :6] = False
    wet[:, 1, -1, -6:] = False
    fields *= wet[:, None, :, :, :].astype(np.float32)
    labels = rng.normal(0.0, 0.5, size=(members, rows, 12)).astype(np.float32)
    lat = np.arange(-55.0, 65.0, 5.0, dtype=np.float32)
    lon = np.arange(0.0, 360.0, 5.0, dtype=np.float32)
    return ocean_data.Archive(
        name=name,
        fields=np.ascontiguousarray(fields),
        labels=np.ascontiguousarray(labels),
        wet=np.ascontiguousarray(wet),
        lat=lat,
        lon=lon,
    )


class _FakeDataModule:
    def __init__(self, cmip5: ocean_data.Archive, soda: ocean_data.Archive) -> None:
        self._archives = {"CMIP5": cmip5, "SODA": soda}
        self.loaded: list = []

    def load_archive(self, data: Path, name: str) -> ocean_data.Archive:
        del data
        if name == "GODAS":
            raise AssertionError("GODAS must never be loaded during develop or refit")
        self.loaded.append(name)
        return self._archives[name]

    def make_issues(
        self, archive: ocean_data.Archive, first: int, stop: int, months: int = 3
    ) -> ocean_data.Issues:
        return ocean_data.make_issues(archive, first, stop, months=months)

    def batch(self, archive: ocean_data.Archive, issues: ocean_data.Issues, indices: np.ndarray):
        return ocean_data.batch(archive, issues, indices)

    def cube(self, issues: ocean_data.Issues, values: np.ndarray) -> np.ndarray:
        return ocean_data.cube(issues, values)


class _BlockImportFinder:
    def __init__(self, blocked_name: str) -> None:
        self._blocked_name = blocked_name

    def find_spec(self, fullname: str, path=None, target=None):
        del path, target
        if fullname == self._blocked_name:
            raise AssertionError(f"Unexpected import of {self._blocked_name}")
        return None


if torch is not None and nn is not None:

    class _ToyOceanNet(nn.Module):
        def __init__(
            self,
            months: int = 3,
            dropout_p: float = 0.0,
            with_buffer: bool = False,
            mutate_buffer: bool = False,
            emit_nan: bool = False,
            emit_inf_grad: bool = False,
            head_eval_bug: bool = False,
            head_all_trainable_bug: bool = False,
            head_zero_trainable_bug: bool = False,
            default_frozen_bug: bool = False,
            train_eval_forward_bug: bool = False,
            eval_mutate_buffer_bug: bool = False,
            override_train_eval_bug: bool = False,
        ) -> None:
            super().__init__()
            self.months = int(months)
            self.mutate_buffer = bool(mutate_buffer)
            self.emit_nan = bool(emit_nan)
            self.emit_inf_grad = bool(emit_inf_grad)
            self.head_eval_bug = bool(head_eval_bug)
            self.head_all_trainable_bug = bool(head_all_trainable_bug)
            self.head_zero_trainable_bug = bool(head_zero_trainable_bug)
            self.train_eval_forward_bug = bool(train_eval_forward_bug)
            self.eval_mutate_buffer_bug = bool(eval_mutate_buffer_bug)
            self.override_train_eval_bug = bool(override_train_eval_bug)

            in_dim = self.months * 2
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, 8),
                nn.Tanh(),
                nn.Dropout(p=float(dropout_p)),
            )
            self.month_emb = nn.Embedding(12, 8)
            self.head = nn.Linear(8, 22)
            self.has_buffer = bool(with_buffer or mutate_buffer or eval_mutate_buffer_bug)
            if self.has_buffer:
                self.register_buffer("obs_count", torch.zeros(1, dtype=torch.float32))
            if default_frozen_bug:
                self.encoder[0].weight.requires_grad_(False)
            if self.emit_inf_grad:
                self.head.weight.register_hook(
                    lambda grad: torch.full_like(grad, float("inf"))
                )

        def train(self, mode: bool = True):
            super().train(mode)
            if self.override_train_eval_bug and mode:
                self.encoder.eval()
            return self

        def forward(self, x: torch.Tensor, month: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
            del wet
            if self.train_eval_forward_bug and self.training:
                self.encoder.eval()
            if self.has_buffer and self.mutate_buffer and self.training:
                self.obs_count.add_(1.0)
            if self.has_buffer and self.eval_mutate_buffer_bug and not self.training:
                self.obs_count.add_(1.0)
            pooled = x.mean(dim=(-1, -2)).reshape(x.shape[0], -1)
            feat = self.encoder(pooled) + self.month_emb(month)
            out = self.head(feat)
            if self.emit_nan:
                out = out + float("nan")
            return out

    class _ToyAdapter:
        def __init__(self, **model_kwargs) -> None:
            self.model_kwargs = dict(model_kwargs)
            self.events: list = []

        def build(self, name: str, months: int = 3) -> _ToyOceanNet:
            self.events.append(("build", name, months))
            return _ToyOceanNet(months=months, **self.model_kwargs)

        def set_transfer(self, model: _ToyOceanNet, mode: str) -> None:
            self.events.append(("set_transfer", mode))
            if mode == "full":
                for param in model.parameters():
                    param.requires_grad_(True)
                return
            if mode == "head":
                if model.head_all_trainable_bug:
                    for param in model.parameters():
                        param.requires_grad_(True)
                    return
                if model.head_zero_trainable_bug:
                    for param in model.parameters():
                        param.requires_grad_(False)
                    return
                for param in model.parameters():
                    param.requires_grad_(False)
                for param in model.head.parameters():
                    param.requires_grad_(True)
                if model.head_eval_bug:
                    model.encoder.eval()
                return
            raise ValueError(f"Unsupported mode: {mode!r}")

else:  # pragma: no cover - optional dependency
    _ToyOceanNet = object
    _ToyAdapter = object


class TestMemoryTrainingContract(unittest.TestCase):
    def test_constants_and_schedules(self) -> None:
        self.assertEqual(mem_train.CONTROL_MODELS, ("B", "C", "B0", "BU", "C2"))
        self.assertEqual(mem_train.MEMORY_MODELS, ("D0", "D1", "D2", "D3"))
        self.assertEqual(mem_train.VALID_SEEDS, (42, 43, 44, 45, 46))
        self.assertEqual(mem_train.expected_checkpoints_for("D0"), (2, 4, 8, 12))
        self.assertEqual(mem_train.expected_checkpoints_for("B0"), (4,))
        self.assertEqual(mem_train.expected_checkpoints_for("B"), (4,))
        self.assertEqual(mem_train.expected_modes_for("D2"), ("full", "head"))
        self.assertEqual(mem_train.expected_modes_for("C"), ("full", "head"))
        self.assertEqual(mem_train.expected_modes_for("BU"), ("full",))
        self.assertEqual(mem_train.model_family_relpath("B0"), "ocean_memory/controls.py")
        self.assertEqual(mem_train.model_family_relpath("D3"), "ocean_memory/models.py")

        cfg = mem_train.default_config_for("D1")
        self.assertEqual(cfg.months, 3)
        self.assertEqual(cfg.pre_epochs, 12)
        self.assertEqual(cfg.pre_checkpoints, (2, 4, 8, 12))
        self.assertEqual(cfg.ft_steps, (0, 24, 72, 144, 240))
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(cfg.pre_lr, 0.0004)
        self.assertEqual(cfg.ft_lr, 0.0001)
        self.assertEqual(cfg.weight_decay, 0.001)
        self.assertEqual(cfg.grad_clip, 1.0)
        self.assertEqual(cfg.log_interval, 200)
        self.assertEqual(cfg.cmip5_train_range, (2, 141))
        self.assertEqual(cfg.soda_dev_train_range, (2, 72))
        self.assertEqual(cfg.soda_dev_val_range, (77, 100))
        self.assertEqual(cfg.soda_refit_range, (2, 100))

    def test_cli_arg_validation(self) -> None:
        args = mem_train.parse_args(
            [
                "develop",
                "--root",
                "run1",
                "--data",
                "data1",
                "--model",
                "B",
                "--seed",
                "42",
                "--previous",
                "old1",
                "--threads",
                "4",
            ]
        )
        self.assertEqual(args.command, "develop")
        self.assertEqual(args.model, "B")

        with self.assertRaises(ValueError):
            mem_train.parse_args(
                ["develop", "--root", "r", "--data", "d", "--model", "B", "--seed", "42"]
            )
        with self.assertRaises(ValueError):
            mem_train.parse_args(
                [
                    "develop",
                    "--root",
                    "r",
                    "--data",
                    "d",
                    "--model",
                    "B0",
                    "--seed",
                    "42",
                    "--previous",
                    "old",
                ]
            )
        with self.assertRaises(ValueError):
            mem_train.parse_args(
                [
                    "develop",
                    "--root",
                    "r",
                    "--data",
                    "d",
                    "--model",
                    "C",
                    "--seed",
                    "42",
                    "--previous",
                    "old",
                    "--resume",
                ]
            )
        with self.assertRaises(ValueError):
            mem_train.parse_args(
                ["develop", "--root", "r", "--data", "d", "--model", "D0", "--seed", "99"]
            )
        with self.assertRaises(ValueError):
            mem_train.parse_args(
                ["develop", "--root", "r", "--data", "d", "--model", "D0", "--seed", "42", "--threads", "0"]
            )

        args_resume = mem_train.parse_args(
            ["develop", "--root", "r", "--data", "d", "--model", "D0", "--seed", "43", "--resume"]
        )
        self.assertTrue(args_resume.resume)

        args_refit = mem_train.parse_args(
            ["refit", "--root", "r", "--previous", "old", "--data", "d", "--label", "BR", "--seed", "46", "--threads", "4"]
        )
        self.assertEqual(args_refit.command, "refit")
        self.assertEqual(args_refit.label, "BR")
        self.assertEqual(args_refit.previous, Path("old"))


@unittest.skipIf(
    np is None or torch is None or ocean_data is None,
    "NumPy, SciPy (ocean.data), and PyTorch are required",
)
class TestMemoryTrainingExecution(unittest.TestCase):
    def test_production_refit_replays_selection_before_access_to_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "selection.json").write_text("{}", encoding="utf8")
            with mock.patch("ocean_memory.select.verify_selection",
                            side_effect=ValueError("invalid evidence")) as check:
                with self.assertRaisesRegex(ValueError, "requires --previous"):
                    mem_train.run_refit("BR", 42, root / "data", root, threads=1)
                check.assert_not_called()
                with self.assertRaisesRegex(ValueError, "invalid evidence"):
                    mem_train.run_refit("BR", 42, root / "data", root,
                                        threads=1, previous=root / "old")
                check.assert_called_once()
            self.assertFalse((root / "refit").exists())

    def setUp(self) -> None:
        self.cmip5 = _make_archive("CMIP5", members=2, rows=6, seed=101)
        self.soda = _make_archive("SODA", members=1, rows=18, seed=202)
        self.dmod = _FakeDataModule(self.cmip5, self.soda)

    def _small_config(
        self,
        pre_epochs: int = 4,
        pre_checkpoints=(2, 4),
        ft_steps=(0, 2, 5),
        log_interval: int = 2,
    ) -> ocean_train.TrainConfig:
        return ocean_train.TrainConfig(
            months=3,
            pre_epochs=pre_epochs,
            pre_checkpoints=tuple(pre_checkpoints),
            ft_steps=tuple(ft_steps),
            batch_size=32,
            pre_lr=0.0004,
            ft_lr=0.0001,
            weight_decay=0.001,
            grad_clip=1.0,
            cmip5_train_range=(2, 6),
            soda_dev_train_range=(2, 6),
            soda_dev_val_range=(9, 12),
            soda_refit_range=(2, 12),
            log_interval=log_interval,
        )

    def _write_selection(
        self,
        root: Path,
        primary: str,
        runs: dict,
        summary_text: str = "model,epoch,mode,step,val_rmse\n",
    ) -> str:
        summary_path = root / "dev_summary.csv"
        summary_path.write_text(summary_text, encoding="utf-8")
        summary_sha = ocean_train.sha256_file(summary_path)
        payload = {
            "primary": primary,
            "seeds": [42, 43, 44, 45, 46],
            "runs": runs,
            "dev_summary_sha256": summary_sha,
        }
        sel_path = root / "selection.json"
        sel_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return ocean_train.sha256_file(sel_path)

    def _prepare_old_bc_run(
        self,
        base: Path,
        repo: Path,
        model_name: str = "B",
        seed: int = 42,
        ft_steps=(0, 2, 72),
    ) -> tuple:
        old_root = base / "old_run"
        cfg = self._small_config(pre_epochs=4, pre_checkpoints=(4,), ft_steps=ft_steps, log_interval=200)
        adapter = _ToyAdapter(dropout_p=0.0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            done_old = ocean_train.run_develop(
                model_name=model_name,
                seed=seed,
                data=base / "unused_data",
                root=old_root,
                threads=1,
                config=cfg,
                data_module=self.dmod,
                model_builder=adapter.build,
                repo_root=repo,
            )
        return old_root, cfg, done_old

    def test_lazy_import_controls_without_models_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=False)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=4, pre_checkpoints=(4,), ft_steps=(0, 2, 5))

            fake_controls = types.ModuleType("ocean_memory.controls")
            adapter = _ToyAdapter(dropout_p=0.0)
            fake_controls.build = adapter.build
            fake_controls.set_transfer = adapter.set_transfer

            finder = _BlockImportFinder("ocean_memory.models")
            saved_models = sys.modules.pop("ocean_memory.models", None)
            sys.meta_path.insert(0, finder)
            try:
                with mock.patch.dict(sys.modules, {"ocean_memory.controls": fake_controls}):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        done = mem_train.run_develop(
                            model_name="B0",
                            seed=42,
                            data=base / "unused_data",
                            root=run_root,
                            threads=1,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=None,
                            repo_root=repo,
                        )
            finally:
                sys.meta_path.remove(finder)
                if saved_models is not None:
                    sys.modules["ocean_memory.models"] = saved_models

            self.assertEqual(done["model"], "B0")
            self.assertEqual(done["modes"], ["full"])
            self.assertEqual(done["epochs"], [4])
            self.assertIn("ocean_memory/controls.py", done["code_sha256"])
            self.assertNotIn("ocean_memory/models.py", done["code_sha256"])
            self.assertIn("stage=develop phase=cmip5", buf.getvalue())
            self.assertIn("stage=develop phase=soda", buf.getvalue())
            self.assertIn("fit_rmse=", buf.getvalue())
            self.assertIn("val_rmse=", buf.getvalue())
            self.assertEqual(set(self.dmod.loaded), {"CMIP5", "SODA"})

    def test_lazy_import_models_without_controls_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=False, include_models=True)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=2, pre_checkpoints=(2,), ft_steps=(0, 2))

            fake_models = types.ModuleType("ocean_memory.models")
            adapter = _ToyAdapter(dropout_p=0.0)
            fake_models.build = adapter.build
            fake_models.set_transfer = adapter.set_transfer

            finder = _BlockImportFinder("ocean_memory.controls")
            saved_controls = sys.modules.pop("ocean_memory.controls", None)
            sys.meta_path.insert(0, finder)
            try:
                with mock.patch.dict(sys.modules, {"ocean_memory.models": fake_models}):
                    with contextlib.redirect_stdout(io.StringIO()):
                        done = mem_train.run_develop(
                            model_name="D0",
                            seed=42,
                            data=base / "unused_data",
                            root=run_root,
                            threads=1,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=None,
                            repo_root=repo,
                        )
            finally:
                sys.meta_path.remove(finder)
                if saved_controls is not None:
                    sys.modules["ocean_memory.controls"] = saved_controls

            self.assertEqual(done["model"], "D0")
            self.assertEqual(done["modes"], ["full", "head"])
            self.assertIn("ocean_memory/models.py", done["code_sha256"])
            self.assertNotIn("ocean_memory/controls.py", done["code_sha256"])

    def test_missing_code_source_refused_and_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=False, include_models=False)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=4, pre_checkpoints=(4,), ft_steps=(0, 2))
            adapter = _ToyAdapter()
            with self.assertRaises(FileNotFoundError):
                mem_train.run_develop(
                    model_name="B0",
                    seed=42,
                    data=base / "unused_data",
                    root=run_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            failed_path = run_root / "dev" / "B0" / "42" / "failed.json"
            self.assertTrue(failed_path.is_file())
            self.assertFalse((run_root / "dev" / "B0" / "42" / "done.json").exists())
            failed_text = failed_path.read_text(encoding="utf-8")
            self.assertNotIn(str(base), failed_text)

    def test_parity_with_ocean_train_develop_and_refit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=False)
            old_root, cfg, _ = self._prepare_old_bc_run(base, repo, model_name="B", seed=42)

            # Also produce Phase 1.1 refit for B (epoch 4, step 72).
            old_sel = {
                "primary": "B",
                "static_required": False,
                "chosen": {"B": {"epoch": 4, "step": 72, "rmse": 0.5}},
            }
            (old_root / "selection.json").write_text(json.dumps(old_sel), encoding="utf-8")
            adapter = _ToyAdapter(dropout_p=0.0)
            with contextlib.redirect_stdout(io.StringIO()):
                ocean_train.run_refit(
                    model_name="B",
                    seed=42,
                    data=base / "unused_data",
                    root=old_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    model_builder=adapter.build,
                    repo_root=repo,
                )

            # Remove OLD dev.npz before reuse and verify Phase 1.2 never reads it.
            with np.load(old_root / "dev" / "B" / "42" / "dev.npz", allow_pickle=False) as old_npz:
                old_pred = np.array(old_npz["pred"], copy=True)
            (old_root / "dev" / "B" / "42" / "dev.npz").unlink()
            old_snap = _snapshot_tree(old_root)

            new_root = base / "new_run"
            real_open = builtins.open
            real_path_open = Path.open

            def _guarded_open(file, *args, **kwargs):
                text = str(file)
                if "old_run" in text and "dev.npz" in text:
                    raise AssertionError("Trainer must never open old dev.npz")
                return real_open(file, *args, **kwargs)

            def _guarded_path_open(self_path, *args, **kwargs):
                text = str(self_path)
                if "old_run" in text and "dev.npz" in text:
                    raise AssertionError("Trainer must never open old dev.npz")
                return real_path_open(self_path, *args, **kwargs)

            with mock.patch("builtins.open", side_effect=_guarded_open):
                with mock.patch.object(Path, "open", _guarded_path_open):
                    with contextlib.redirect_stdout(io.StringIO()):
                        done_new = mem_train.run_develop(
                            model_name="B",
                            seed=42,
                            data=base / "unused_data",
                            root=new_root,
                            threads=1,
                            previous=old_root,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=adapter,
                            repo_root=repo,
                        )

            self.assertEqual(_snapshot_tree(old_root), old_snap)
            self.assertTrue(done_new["reused_previous"])
            self.assertEqual(done_new["epochs"], [4])
            self.assertEqual(done_new["modes"], ["full", "head"])
            self.assertEqual(done_new["steps"], [0, 2, 72])
            self.assertEqual(set(done_new["data_sha256"].keys()), {"CMIP5", "SODA"})
            self.assertEqual(set(done_new["pre_sha256"].keys()), {"4"})

            old_pre = (old_root / "dev" / "B" / "42" / "pre04.pt").read_bytes()
            new_pre = (new_root / "dev" / "B" / "42" / "pre04.pt").read_bytes()
            self.assertEqual(old_pre, new_pre)

            dev_dir = new_root / "dev" / "B" / "42"
            dev_npz_path = dev_dir / "dev.npz"
            self.assertEqual(ocean_train.sha256_file(dev_npz_path), done_new["dev_sha256"])
            with np.load(dev_npz_path, allow_pickle=False) as new_npz:
                self.assertEqual(set(new_npz.files), {"pred", "truth", "fit_rmse", "val_rmse"})
                self.assertEqual(new_npz["pred"].shape, (1, 2, 3, 3, 12, 22))
                self.assertEqual(new_npz["truth"].shape, (3, 12, 22))
                self.assertEqual(new_npz["fit_rmse"].shape, (1, 2, 3))
                self.assertEqual(new_npz["val_rmse"].shape, (1, 2, 3))
                np.testing.assert_array_equal(new_npz["pred"][0, 0], old_pred[0])
                for s_idx in range(3):
                    recomp = ocean_train.equal_weight_cell_rmse(
                        new_npz["pred"][0, 0, s_idx], new_npz["truth"]
                    )
                    self.assertAlmostEqual(float(new_npz["val_rmse"][0, 0, s_idx]), recomp, places=12)

            # Verify Phase 1.2 refit for BR recovers Phase 1.1 refit for B bit-for-bit.
            runs = {
                "D0": {"model": "D0", "epoch": 4, "mode": "full", "step": 72},
                "BR": {"model": "B", "epoch": 4, "mode": "full", "step": 72},
                "BH": {"model": "B", "epoch": 4, "mode": "head", "step": 72},
            }
            sel_sha = self._write_selection(new_root, primary="D0", runs=runs)
            with contextlib.redirect_stdout(io.StringIO()):
                done_refit = mem_train.run_refit(
                    label="BR",
                    seed=42,
                    data=base / "unused_data",
                    root=new_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            old_model = torch.load(
                old_root / "refit" / "B" / "42" / "model.pt", map_location="cpu", weights_only=True
            )
            new_model = torch.load(
                new_root / "refit" / "BR" / "42" / "model.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(set(old_model.keys()), set(new_model.keys()))
            for key in old_model:
                self.assertTrue(torch.equal(old_model[key], new_model[key]), f"mismatch on {key}")
            self.assertEqual(done_refit["label"], "BR")
            self.assertEqual(done_refit["model"], "B")
            self.assertEqual(done_refit["mode"], "full")
            self.assertEqual(done_refit["epoch"], 4)
            self.assertEqual(done_refit["step"], 72)
            self.assertEqual(done_refit["selection_sha256"], sel_sha)
            self.assertEqual(set(done_refit["data_sha256"].keys()), {"SODA"})
            self.assertEqual(done_refit["params"], done_refit["trainable"])
            self.assertEqual(
                done_refit["model_sha256"],
                ocean_train.sha256_file(new_root / "refit" / "BR" / "42" / "model.pt"),
            )

    def test_previous_bc_validation_rejects_all_tampering(self) -> None:
        cases = [
            "missing_done",
            "nan_done",
            "wrong_model",
            "wrong_config",
            "missing_pre04",
            "tampered_pre04",
            "missing_pre_key",
            "tampered_code_sha",
            "missing_code_key",
            "missing_data_digest",
            "tampered_cmip5_digest",
            "tampered_soda_digest",
        ]
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                repo = _make_fake_repo(base, include_controls=True, include_models=False)
                old_root, cfg, done_old = self._prepare_old_bc_run(
                    base, repo, model_name="B", seed=42, ft_steps=(0, 2)
                )
                old_dir = old_root / "dev" / "B" / "42"
                done_path = old_dir / "done.json"
                pre_path = old_dir / "pre04.pt"

                # Leave a sentinel dev.npz file to ensure failures never open it either.
                dev_npz = old_dir / "dev.npz"
                dev_npz.write_bytes(b"do_not_read")

                if case == "missing_done":
                    done_path.unlink()
                elif case == "nan_done":
                    done_path.write_text('{"stage": "develop", "x": NaN}', encoding="utf-8")
                elif case == "wrong_model":
                    bad = dict(done_old, model="C")
                    done_path.write_text(json.dumps(bad), encoding="utf-8")
                elif case == "wrong_config":
                    bad = dict(done_old, config=dict(done_old["config"], pre_lr=0.001))
                    done_path.write_text(json.dumps(bad), encoding="utf-8")
                elif case == "missing_pre04":
                    pre_path.unlink()
                elif case == "tampered_pre04":
                    pre_path.write_bytes(pre_path.read_bytes() + b"x")
                elif case == "missing_pre_key":
                    bad = dict(done_old, pre_sha256={"04": done_old["pre_sha256"]["4"]})
                    done_path.write_text(json.dumps(bad), encoding="utf-8")
                elif case == "tampered_code_sha":
                    bad_code = dict(done_old["code_sha256"])
                    bad_code["ocean/train.py"] = "0" * 64
                    bad = dict(done_old, code_sha256=bad_code)
                    done_path.write_text(json.dumps(bad), encoding="utf-8")
                elif case == "missing_code_key":
                    bad_code = dict(done_old["code_sha256"])
                    del bad_code["ocean/models.py"]
                    bad = dict(done_old, code_sha256=bad_code)
                    done_path.write_text(json.dumps(bad), encoding="utf-8")
                elif case == "missing_data_digest":
                    bad = dict(done_old)
                    del bad["data_digest"]
                    done_path.write_text(json.dumps(bad), encoding="utf-8")
                elif case == "tampered_cmip5_digest":
                    bad = json.loads(json.dumps(done_old))
                    bad["data_digest"]["archives"]["CMIP5"]["sha256"] = "1" * 64
                    done_path.write_text(json.dumps(bad), encoding="utf-8")
                elif case == "tampered_soda_digest":
                    bad = json.loads(json.dumps(done_old))
                    bad["data_digest"]["archives"]["SODA"]["sha256"] = "2" * 64
                    done_path.write_text(json.dumps(bad), encoding="utf-8")

                old_snap = _snapshot_tree(old_root)
                new_root = base / "new_run"
                adapter = _ToyAdapter()
                real_open = builtins.open
                real_path_open = Path.open

                def _guarded_open(file, *args, **kwargs):
                    text = str(file)
                    if "old_run" in text and "dev.npz" in text:
                        raise AssertionError("Must not read old dev.npz")
                    return real_open(file, *args, **kwargs)

                def _guarded_path_open(self_path, *args, **kwargs):
                    text = str(self_path)
                    if "old_run" in text and "dev.npz" in text:
                        raise AssertionError("Must not read old dev.npz")
                    return real_path_open(self_path, *args, **kwargs)

                with mock.patch("builtins.open", side_effect=_guarded_open):
                    with mock.patch.object(Path, "open", _guarded_path_open):
                        with self.assertRaises((FileNotFoundError, ValueError)):
                            mem_train.run_develop(
                                model_name="B",
                                seed=42,
                                data=base / "unused_data",
                                root=new_root,
                                threads=1,
                                previous=old_root,
                                config=cfg,
                                data_module=self.dmod,
                                adapter=adapter,
                                repo_root=repo,
                            )

                self.assertEqual(_snapshot_tree(old_root), old_snap)
                failed = new_root / "dev" / "B" / "42" / "failed.json"
                self.assertTrue(failed.is_file())
                self.assertFalse((new_root / "dev" / "B" / "42" / "done.json").exists())

    def test_previous_path_overlap_refused_without_writing_old(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=False)
            old_root = base / "old_run"
            old_root.mkdir(parents=True, exist_ok=True)
            sentinel = old_root / "keep.txt"
            sentinel.write_text("readonly\n", encoding="utf-8")
            old_snap = _snapshot_tree(old_root)
            cfg = self._small_config(pre_epochs=4, pre_checkpoints=(4,), ft_steps=(0, 2))
            adapter = _ToyAdapter()

            for root_candidate in (old_root, old_root / "nested_run"):
                with self.subTest(root_candidate=root_candidate.name):
                    with self.assertRaises(ValueError):
                        mem_train.run_develop(
                            model_name="B",
                            seed=42,
                            data=base / "unused_data",
                            root=root_candidate,
                            threads=1,
                            previous=old_root,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=adapter,
                            repo_root=repo,
                        )
                    self.assertEqual(_snapshot_tree(old_root), old_snap)

    def test_set_transfer_order_dropout_and_rng_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=True)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=2, pre_checkpoints=(2,), ft_steps=(0, 3))
            adapter = _ToyAdapter(dropout_p=0.5, with_buffer=True)

            call_order: list = []
            real_adamw = torch.optim.AdamW
            adamw_param_counts: list = []

            def _wrapped_adamw(params, *args, **kwargs):
                param_list = list(params)
                adamw_param_counts.append(len(param_list))
                call_order.append(("AdamW", len(param_list)))
                return real_adamw(param_list, *args, **kwargs)

            orig_set_transfer = adapter.set_transfer

            def _wrapped_set_transfer(model, mode):
                call_order.append(("set_transfer", mode))
                return orig_set_transfer(model, mode)

            adapter.set_transfer = _wrapped_set_transfer

            orig_eval = mem_train._evaluate_fit_and_val
            eval_checks: list = []

            def _wrapped_eval(
                model, dmod, soda, soda_tr, soda_va, fit_truth, val_truth, batch_size, flags
            ):
                rng_before = torch.get_rng_state()
                dropout_before = [m.training for m in model.modules() if isinstance(m, nn.Dropout)]
                res = orig_eval(
                    model, dmod, soda, soda_tr, soda_va, fit_truth, val_truth, batch_size, flags
                )
                rng_after = torch.get_rng_state()
                dropout_after = [m.training for m in model.modules() if isinstance(m, nn.Dropout)]
                eval_checks.append(
                    (
                        bool(torch.equal(rng_before, rng_after)),
                        dropout_before,
                        dropout_after,
                    )
                )
                return res

            with mock.patch.object(torch.optim, "AdamW", side_effect=_wrapped_adamw):
                with mock.patch.object(mem_train, "_evaluate_fit_and_val", side_effect=_wrapped_eval):
                    with contextlib.redirect_stdout(io.StringIO()):
                        done = mem_train.run_develop(
                            model_name="D0",
                            seed=42,
                            data=base / "unused_data",
                            root=run_root,
                            threads=1,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=adapter,
                            repo_root=repo,
                        )

            # First AdamW is CMIP5 pretraining; then (set_transfer, AdamW) for full, then head.
            self.assertEqual(call_order[0][0], "AdamW")
            self.assertEqual(call_order[1], ("set_transfer", "full"))
            self.assertEqual(call_order[2][0], "AdamW")
            self.assertEqual(call_order[3], ("set_transfer", "head"))
            self.assertEqual(call_order[4][0], "AdamW")
            self.assertLess(adamw_param_counts[2], adamw_param_counts[1])
            self.assertLess(done["mode_trainable"]["head"], done["mode_trainable"]["full"])

            # Every eval preserved RNG state and restored Dropout.training=True.
            self.assertEqual(len(eval_checks), 4)  # 2 modes x 2 steps (0, 3)
            for rng_ok, before, after in eval_checks:
                self.assertTrue(rng_ok)
                self.assertEqual(before, [True])
                self.assertEqual(after, [True])

            # Step-0 eval must match across full and head because dropout is disabled at eval.
            with np.load(run_root / "dev" / "D0" / "42" / "dev.npz", allow_pickle=False) as npz:
                np.testing.assert_array_equal(npz["pred"][0, 0, 0], npz["pred"][0, 1, 0])
                self.assertEqual(npz["fit_rmse"][0, 0, 0], npz["fit_rmse"][0, 1, 0])
                self.assertEqual(npz["val_rmse"][0, 0, 0], npz["val_rmse"][0, 1, 0])

    def test_bad_transfer_and_nonfinite_rejected(self) -> None:
        bad_cases = [
            ("default_frozen", {"default_frozen_bug": True}),
            ("head_all_trainable", {"head_all_trainable_bug": True}),
            ("head_zero_trainable", {"head_zero_trainable_bug": True}),
            ("head_eval_bug", {"head_eval_bug": True}),
            ("mutating_buffer", {"mutate_buffer": True}),
            ("train_eval_forward", {"train_eval_forward_bug": True}),
            ("override_train_eval", {"override_train_eval_bug": True}),
            ("nan_pred", {"emit_nan": True}),
            ("inf_grad", {"emit_inf_grad": True}),
        ]
        for label, kwargs in bad_cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                repo = _make_fake_repo(base, include_controls=True, include_models=True)
                run_root = base / "run"
                cfg = self._small_config(pre_epochs=2, pre_checkpoints=(2,), ft_steps=(0, 2))
                adapter = _ToyAdapter(**kwargs)
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(ValueError):
                        mem_train.run_develop(
                            model_name="D0",
                            seed=42,
                            data=base / "unused_data",
                            root=run_root,
                            threads=1,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=adapter,
                            repo_root=repo,
                        )
                out_dir = run_root / "dev" / "D0" / "42"
                self.assertTrue((out_dir / "failed.json").is_file())
                self.assertFalse((out_dir / "done.json").exists())

        # Non-finite input tensor must also be rejected.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=True)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=2, pre_checkpoints=(2,), ft_steps=(0, 2))
            bad_cmip5 = _make_archive("CMIP5", members=2, rows=6, seed=101)
            bad_fields = bad_cmip5.fields.copy()
            bad_fields[0, 30, 0, 1, 1] = np.float32("nan")
            bad_cmip5 = ocean_data.Archive(
                name="CMIP5",
                fields=bad_fields,
                labels=bad_cmip5.labels,
                wet=bad_cmip5.wet,
                lat=bad_cmip5.lat,
                lon=bad_cmip5.lon,
            )
            bad_dmod = _FakeDataModule(bad_cmip5, self.soda)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    mem_train.run_develop(
                        model_name="D0",
                        seed=42,
                        data=base / "unused_data",
                        root=run_root,
                        threads=1,
                        config=cfg,
                        data_module=bad_dmod,
                        adapter=_ToyAdapter(),
                        repo_root=repo,
                    )
            self.assertTrue((run_root / "dev" / "D0" / "42" / "failed.json").is_file())
            self.assertFalse((run_root / "dev" / "D0" / "42" / "done.json").exists())

        # Non-finite tensor inside checkpoint must be rejected during resume and refit.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=True)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=2, pre_checkpoints=(2,), ft_steps=(0, 2))
            adapter = _ToyAdapter()
            with contextlib.redirect_stdout(io.StringIO()):
                mem_train.run_develop(
                    model_name="D0",
                    seed=42,
                    data=base / "unused_data",
                    root=run_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self._write_selection(
                run_root,
                primary="D0",
                runs={"D0": {"model": "D0", "epoch": 2, "mode": "full", "step": 2}},
            )
            pre02_path = run_root / "dev" / "D0" / "42" / "pre02.pt"
            state = torch.load(pre02_path, map_location="cpu", weights_only=True)
            state["head.weight"] = torch.full_like(state["head.weight"], float("nan"))
            torch.save(state, pre02_path)
            done_path = run_root / "dev" / "D0" / "42" / "done.json"
            dev_done = _read_json_strict(done_path)
            dev_done["pre_sha256"]["2"] = ocean_train.sha256_file(pre02_path)
            done_path.write_text(json.dumps(dev_done), encoding="utf-8")
            with self.assertRaises(ValueError):
                mem_train.run_refit(
                    label="D0",
                    seed=42,
                    data=base / "unused_data",
                    root=run_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertTrue((run_root / "refit" / "D0" / "42" / "failed.json").is_file())

        # Buffer mutation inside eval() must be rejected even when max_ft_step == 0.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=True)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=2, pre_checkpoints=(2,), ft_steps=(0,))
            adapter = _ToyAdapter(eval_mutate_buffer_bug=True)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    mem_train.run_develop(
                        model_name="D0",
                        seed=42,
                        data=base / "unused_data",
                        root=run_root,
                        threads=1,
                        config=cfg,
                        data_module=self.dmod,
                        adapter=adapter,
                        repo_root=repo,
                    )
            self.assertTrue((run_root / "dev" / "D0" / "42" / "failed.json").is_file())
            self.assertFalse((run_root / "dev" / "D0" / "42" / "done.json").exists())

    def test_resume_exact_parity_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=False, include_models=True)
            cfg = self._small_config(pre_epochs=4, pre_checkpoints=(2, 4), ft_steps=(0, 2, 5))
            adapter = _ToyAdapter(dropout_p=0.1)

            fresh_root = base / "fresh"
            with contextlib.redirect_stdout(io.StringIO()):
                done_fresh = mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=fresh_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )

            res_root = base / "resumed"
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ocean_train.ResumeStop):
                    mem_train.run_develop(
                        model_name="D0",
                        seed=44,
                        data=base / "unused_data",
                        root=res_root,
                        threads=1,
                        config=cfg,
                        data_module=self.dmod,
                        adapter=adapter,
                        stop_after_epoch=2,
                        repo_root=repo,
                    )

            res_dir = res_root / "dev" / "D0" / "44"
            self.assertTrue((res_dir / "resume_meta.json").is_file())
            self.assertTrue((res_dir / "resume_ep02.pt").is_file())
            self.assertTrue((res_dir / "pre02.pt").is_file())
            self.assertTrue((res_dir / "failed.json").is_file())
            self.assertFalse((res_dir / "done.json").exists())

            with contextlib.redirect_stdout(io.StringIO()):
                done_res = mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=res_root,
                    threads=1,
                    resume=True,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )

            self.assertTrue(done_res["resumed"])
            self.assertFalse((res_dir / "resume_meta.json").exists())
            self.assertFalse((res_dir / "resume_ep02.pt").exists())
            self.assertEqual(done_res["pre_sha256"], done_fresh["pre_sha256"])
            with np.load(fresh_root / "dev" / "D0" / "44" / "dev.npz", allow_pickle=False) as f_npz:
                with np.load(res_dir / "dev.npz", allow_pickle=False) as r_npz:
                    np.testing.assert_array_equal(r_npz["pred"], f_npz["pred"])
                    np.testing.assert_array_equal(r_npz["fit_rmse"], f_npz["fit_rmse"])
                    np.testing.assert_array_equal(r_npz["val_rmse"], f_npz["val_rmse"])

            # Refuse overwrite and refuse resume on completed run without adding failed.json.
            with self.assertRaises(FileExistsError):
                mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=fresh_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertFalse((fresh_root / "dev" / "D0" / "44" / "failed.json").exists())
            with self.assertRaises(FileExistsError):
                mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=fresh_root,
                    threads=1,
                    resume=True,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertFalse((fresh_root / "dev" / "D0" / "44" / "failed.json").exists())

            # Tampered resume checkpoint must be rejected.
            bad_root = base / "bad_resume"
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ocean_train.ResumeStop):
                    mem_train.run_develop(
                        model_name="D0",
                        seed=44,
                        data=base / "unused_data",
                        root=bad_root,
                        threads=1,
                        config=cfg,
                        data_module=self.dmod,
                        adapter=adapter,
                        stop_after_epoch=2,
                        repo_root=repo,
                    )
            bad_dir = bad_root / "dev" / "D0" / "44"
            ckpt = bad_dir / "resume_ep02.pt"
            ckpt.write_bytes(ckpt.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=bad_root,
                    threads=1,
                    resume=True,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertFalse((bad_dir / "done.json").exists())

            # Non-finite tensor inside signed resume_ep02.pt must be rejected.
            nan_res_root = base / "nan_resume"
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ocean_train.ResumeStop):
                    mem_train.run_develop(
                        model_name="D0",
                        seed=44,
                        data=base / "unused_data",
                        root=nan_res_root,
                        threads=1,
                        config=cfg,
                        data_module=self.dmod,
                        adapter=adapter,
                        stop_after_epoch=2,
                        repo_root=repo,
                    )
            nan_dir = nan_res_root / "dev" / "D0" / "44"
            nan_ckpt = nan_dir / "resume_ep02.pt"
            ckpt_obj = torch.load(nan_ckpt, map_location="cpu", weights_only=True)
            ckpt_obj["model"]["head.weight"] = torch.full_like(
                ckpt_obj["model"]["head.weight"], float("nan")
            )
            torch.save(ckpt_obj, nan_ckpt)
            nan_meta_path = nan_dir / "resume_meta.json"
            nan_meta = _read_json_strict(nan_meta_path)
            nan_meta["resume_ckpt_sha256"] = ocean_train.sha256_file(nan_ckpt)
            nan_meta_path.write_text(json.dumps(nan_meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=nan_res_root,
                    threads=1,
                    resume=True,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertFalse((nan_dir / "done.json").exists())

            # Resuming after final CMIP5 epoch (SODA crash) matches uninterrupted run bit-for-bit.
            soda_crash_root = base / "soda_crash_resume"
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ocean_train.ResumeStop):
                    mem_train.run_develop(
                        model_name="D0",
                        seed=44,
                        data=base / "unused_data",
                        root=soda_crash_root,
                        threads=1,
                        config=cfg,
                        data_module=self.dmod,
                        adapter=adapter,
                        stop_after_epoch=cfg.pre_epochs,
                        repo_root=repo,
                    )
            with contextlib.redirect_stdout(io.StringIO()):
                done_soda_res = mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=soda_crash_root,
                    threads=1,
                    resume=True,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertTrue(done_soda_res["resumed"])
            self.assertEqual(done_soda_res["pre_sha256"], done_fresh["pre_sha256"])
            with np.load(fresh_root / "dev" / "D0" / "44" / "dev.npz", allow_pickle=False) as f_npz:
                with np.load(soda_crash_root / "dev" / "D0" / "44" / "dev.npz", allow_pickle=False) as s_npz:
                    np.testing.assert_array_equal(s_npz["pred"], f_npz["pred"])
                    np.testing.assert_array_equal(s_npz["fit_rmse"], f_npz["fit_rmse"])
                    np.testing.assert_array_equal(s_npz["val_rmse"], f_npz["val_rmse"])

            # Tampered code_sha256, data_sha256, or config in resume_meta.json must be rejected.
            for meta_case in ("code_sha256", "data_sha256", "config"):
                with self.subTest(resume_meta_tamper=meta_case):
                    t_root = base / f"tamper_meta_{meta_case}"
                    with contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaises(ocean_train.ResumeStop):
                            mem_train.run_develop(
                                model_name="D0",
                                seed=44,
                                data=base / "unused_data",
                                root=t_root,
                                threads=1,
                                config=cfg,
                                data_module=self.dmod,
                                adapter=adapter,
                                stop_after_epoch=2,
                                repo_root=repo,
                            )
                    t_dir = t_root / "dev" / "D0" / "44"
                    t_meta_path = t_dir / "resume_meta.json"
                    t_meta = _read_json_strict(t_meta_path)
                    if meta_case == "code_sha256":
                        t_meta["code_sha256"]["ocean/train.py"] = "0" * 64
                    elif meta_case == "data_sha256":
                        t_meta["data_sha256"]["SODA"] = "1" * 64
                    elif meta_case == "config":
                        t_meta["config"]["pre_lr"] = 0.002
                    t_meta_path.write_text(json.dumps(t_meta), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        mem_train.run_develop(
                            model_name="D0",
                            seed=44,
                            data=base / "unused_data",
                            root=t_root,
                            threads=1,
                            resume=True,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=adapter,
                            repo_root=repo,
                        )
                    self.assertFalse((t_dir / "done.json").exists())

            # Missing resume_meta.json (crash in epoch 1) must be rejected.
            ep1_root = base / "ep1_crash"
            with self.assertRaises(FileNotFoundError):
                mem_train.run_develop(
                    model_name="D0",
                    seed=44,
                    data=base / "unused_data",
                    root=ep1_root,
                    threads=1,
                    resume=True,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )

    def test_refit_head_dalt_zero_step_and_selection_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _make_fake_repo(base, include_controls=True, include_models=True)
            run_root = base / "run"
            cfg = self._small_config(pre_epochs=4, pre_checkpoints=(2, 4), ft_steps=(0, 3))
            adapter = _ToyAdapter(dropout_p=0.2)

            with contextlib.redirect_stdout(io.StringIO()):
                done_dev = mem_train.run_develop(
                    model_name="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=run_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )

            runs = {
                "D1": {"model": "D1", "epoch": 2, "mode": "head", "step": 3},
                "Dalt": {"model": "D1", "epoch": 2, "mode": "full", "step": 3},
            }
            self._write_selection(run_root, primary="D1", runs=runs)
            with contextlib.redirect_stdout(io.StringIO()):
                done_head = mem_train.run_refit(
                    label="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=run_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            with contextlib.redirect_stdout(io.StringIO()):
                done_alt = mem_train.run_refit(
                    label="Dalt",
                    seed=42,
                    data=base / "unused_data",
                    root=run_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )

            self.assertEqual(done_head["mode"], "head")
            self.assertLess(done_head["trainable"], done_head["params"])
            self.assertEqual(done_alt["mode"], "full")
            self.assertEqual(done_alt["trainable"], done_alt["params"])

            pre02 = torch.load(
                run_root / "dev" / "D1" / "42" / "pre02.pt", map_location="cpu", weights_only=True
            )
            head_pt = torch.load(
                run_root / "refit" / "D1" / "42" / "model.pt", map_location="cpu", weights_only=True
            )
            # Encoder weights stay frozen in head mode; head weights update.
            self.assertTrue(torch.equal(pre02["encoder.0.weight"], head_pt["encoder.0.weight"]))
            self.assertFalse(torch.equal(pre02["head.weight"], head_pt["head.weight"]))
            self.assertEqual(done_head["pre_sha256"], done_dev["pre_sha256"]["2"])

            # Zero-step refit preserves pre02.pt exactly.
            zero_root = base / "zero_run"
            with contextlib.redirect_stdout(io.StringIO()):
                mem_train.run_develop(
                    model_name="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=zero_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self._write_selection(
                zero_root,
                primary="D1",
                runs={"D1": {"model": "D1", "epoch": 2, "mode": "head", "step": 0}},
            )
            with contextlib.redirect_stdout(io.StringIO()):
                done_zero = mem_train.run_refit(
                    label="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=zero_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            zero_pre02_path = zero_root / "dev" / "D1" / "42" / "pre02.pt"
            zero_model_path = zero_root / "refit" / "D1" / "42" / "model.pt"
            self.assertEqual(done_zero["pre_sha256"], ocean_train.sha256_file(zero_pre02_path))
            self.assertEqual(done_zero["model_sha256"], ocean_train.sha256_file(zero_model_path))
            zero_pre02 = torch.load(zero_pre02_path, map_location="cpu", weights_only=True)
            zero_model = torch.load(zero_model_path, map_location="cpu", weights_only=True)
            self.assertEqual(set(zero_pre02.keys()), set(zero_model.keys()))
            for key in zero_pre02:
                self.assertTrue(
                    torch.equal(zero_pre02[key], zero_model[key]),
                    f"zero-step mismatch on {key}",
                )

            # Tampered dev_summary.csv or invalid Dalt mode must fail and record failed.json.
            bad_root = base / "bad_sel"
            with contextlib.redirect_stdout(io.StringIO()):
                mem_train.run_develop(
                    model_name="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=bad_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self._write_selection(
                bad_root,
                primary="D1",
                runs={
                    "D1": {"model": "D1", "epoch": 2, "mode": "head", "step": 3},
                    "Dalt": {"model": "D1", "epoch": 2, "mode": "head", "step": 3},
                },
            )
            with self.assertRaises(ValueError):
                mem_train.run_refit(
                    label="Dalt",
                    seed=42,
                    data=base / "unused_data",
                    root=bad_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertTrue((bad_root / "refit" / "Dalt" / "42" / "failed.json").is_file())

            # Tampered dev_summary.csv must fail refit validation.
            sum_root = base / "bad_summary"
            with contextlib.redirect_stdout(io.StringIO()):
                mem_train.run_develop(
                    model_name="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=sum_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self._write_selection(
                sum_root,
                primary="D1",
                runs={"D1": {"model": "D1", "epoch": 2, "mode": "head", "step": 3}},
            )
            (sum_root / "dev_summary.csv").write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mem_train.run_refit(
                    label="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=sum_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertTrue((sum_root / "refit" / "D1" / "42" / "failed.json").is_file())
            self.assertNotIn(str(base), (run_root / "refit" / "D1" / "42" / "done.json").read_text(encoding="utf-8"))
            self.assertNotIn(str(base), (sum_root / "refit" / "D1" / "42" / "failed.json").read_text(encoding="utf-8"))

            # Cross-module selection.json and dev_done digest/completeness tampering must fail.
            sel_cases = [
                ("bad_primary_model", "Dalt"),
                ("bad_top_dev_sha256", "D1"),
                ("bad_top_digests_dev_sha256", "D1"),
                ("bad_top_pre_sha256_unpadded", "D1"),
                ("bad_top_pre_sha256_padded", "D1"),
                ("bad_run_dev_sha256", "D1"),
                ("bad_run_pre_sha256_unpadded", "D1"),
            ]
            for case_name, target_label in sel_cases:
                with self.subTest(selection_case=case_name):
                    c_root = base / f"sel_{case_name}"
                    with contextlib.redirect_stdout(io.StringIO()):
                        mem_train.run_develop(
                            model_name="D1",
                            seed=42,
                            data=base / "unused_data",
                            root=c_root,
                            threads=1,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=adapter,
                            repo_root=repo,
                        )
                    c_done = _read_json_strict(c_root / "dev" / "D1" / "42" / "done.json")
                    c_sum = c_root / "dev_summary.csv"
                    c_sum.write_text("model,epoch,mode,step,val_rmse\n", encoding="utf-8")
                    c_sum_sha = ocean_train.sha256_file(c_sum)
                    pre2 = c_done["pre_sha256"]["2"]
                    pre4 = c_done["pre_sha256"]["4"]
                    base_run = {"model": "D1", "epoch": 2, "mode": "head", "step": 3}

                    if case_name == "bad_primary_model":
                        bad_payload = {
                            "primary": "D1",
                            "seeds": [42, 43, 44, 45, 46],
                            "dev_summary_sha256": c_sum_sha,
                            "runs": {
                                "D1": {"model": "D0", "epoch": 2, "mode": "head", "step": 3},
                                "Dalt": {"model": "D1", "epoch": 2, "mode": "full", "step": 3},
                            },
                        }
                    elif case_name == "bad_top_dev_sha256":
                        bad_payload = {
                            "primary": "D1",
                            "seeds": [42, 43, 44, 45, 46],
                            "dev_summary_sha256": c_sum_sha,
                            "dev_sha256": {"D1": {"42": "0" * 64}},
                            "runs": {"D1": base_run},
                        }
                    elif case_name == "bad_top_digests_dev_sha256":
                        bad_payload = {
                            "primary": "D1",
                            "seeds": [42, 43, 44, 45, 46],
                            "dev_summary_sha256": c_sum_sha,
                            "digests": {"D1": {"42": {"dev_sha256": "1" * 64}}},
                            "runs": {"D1": base_run},
                        }
                    elif case_name == "bad_top_pre_sha256_unpadded":
                        bad_payload = {
                            "primary": "D1",
                            "seeds": [42, 43, 44, 45, 46],
                            "dev_summary_sha256": c_sum_sha,
                            "pre_sha256": {"D1": {"42": {"2": pre2, "4": "2" * 64}}},
                            "runs": {"D1": base_run},
                        }
                    elif case_name == "bad_top_pre_sha256_padded":
                        bad_payload = {
                            "primary": "D1",
                            "seeds": [42, 43, 44, 45, 46],
                            "dev_summary_sha256": c_sum_sha,
                            "pre_sha256": {"D1": {"42": {"02": pre2, "4": pre4}}},
                            "runs": {"D1": base_run},
                        }
                    elif case_name == "bad_run_dev_sha256":
                        bad_payload = {
                            "primary": "D1",
                            "seeds": [42, 43, 44, 45, 46],
                            "dev_summary_sha256": c_sum_sha,
                            "runs": {"D1": dict(base_run, dev_sha256={"42": "3" * 64})},
                        }
                    else:
                        bad_payload = {
                            "primary": "D1",
                            "seeds": [42, 43, 44, 45, 46],
                            "dev_summary_sha256": c_sum_sha,
                            "runs": {
                                "D1": dict(base_run, pre_sha256={"42": {"2": pre2, "4": "4" * 64}})
                            },
                        }

                    (c_root / "selection.json").write_text(
                        json.dumps(bad_payload), encoding="utf-8"
                    )
                    with self.assertRaises(ValueError):
                        mem_train.run_refit(
                            label=target_label,
                            seed=42,
                            data=base / "unused_data",
                            root=c_root,
                            threads=1,
                            config=cfg,
                            data_module=self.dmod,
                            adapter=adapter,
                            repo_root=repo,
                        )
                    self.assertTrue(
                        (c_root / "refit" / target_label / "42" / "failed.json").is_file()
                    )

            # Missing non-selected checkpoint key in dev_done["pre_sha256"] must fail refit.
            miss_ckpt_root = base / "miss_pre_key_refit"
            with contextlib.redirect_stdout(io.StringIO()):
                mem_train.run_develop(
                    model_name="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=miss_ckpt_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            miss_done_path = miss_ckpt_root / "dev" / "D1" / "42" / "done.json"
            miss_done = _read_json_strict(miss_done_path)
            del miss_done["pre_sha256"]["4"]
            miss_done_path.write_text(json.dumps(miss_done), encoding="utf-8")
            self._write_selection(
                miss_ckpt_root,
                primary="D1",
                runs={"D1": {"model": "D1", "epoch": 2, "mode": "head", "step": 3}},
            )
            with self.assertRaises(ValueError):
                mem_train.run_refit(
                    label="D1",
                    seed=42,
                    data=base / "unused_data",
                    root=miss_ckpt_root,
                    threads=1,
                    config=cfg,
                    data_module=self.dmod,
                    adapter=adapter,
                    repo_root=repo,
                )
            self.assertTrue((miss_ckpt_root / "refit" / "D1" / "42" / "failed.json").is_file())


if __name__ == "__main__":
    unittest.main()
