"""Offline unit tests for scripts/multimodal_train.py."""

from __future__ import annotations

import calendar
import contextlib
import csv
import getpass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.multimodal_train as mm_train

try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


_UNSET = object()


def _build_mock_workspace(
    root: Path,
    ocean_seed: int = 42,
    pooled_status: str = "completed",
    pooled_smoke: bool = False,
    pooled_seed: Optional[int] = None,
    include_post_file: bool = True,
    empty_post_file: bool = False,
    include_decoy_model_pt: bool = False,
    tamper_post_after_manifest: bool = False,
    include_pooled_failed_json: bool = False,
    weights_sha256_override: Any = _UNSET,
    post_sha_override: Optional[str] = None,
    pre_sha_override: Optional[str] = None,
    omit_post_sha_key: bool = False,
    omit_pre_sha_key: bool = False,
    include_physical: bool = False,
    omit_physical_code_files: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    fields_path = root / "fields.npz"
    fields_path.write_bytes(b"synthetic-fields-payload")
    physical_fields_path: Optional[Path] = None
    if include_physical:
        physical_fields_path = root / "physical_fields.npz"
        physical_fields_path.write_bytes(b"synthetic-physical-fields-payload")

    pooled_dir = root / "pooled"
    seed_dir = pooled_dir / f"S{ocean_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    pre_path = seed_dir / "pre.pt"
    pre_path.write_bytes(b"synthetic-pre-weights")
    pre_sha = _sha256_file(pre_path)

    post_bytes = b"synthetic-post-weights"
    post_path = seed_dir / "post.pt"
    if include_post_file:
        post_path.write_bytes(b"" if empty_post_file else post_bytes)
        post_sha = _sha256_file(post_path)
    else:
        post_sha = hashlib.sha256(post_bytes).hexdigest()
    if include_decoy_model_pt:
        (seed_dir / "model.pt").write_bytes(b"decoy-model-weights")

    if weights_sha256_override is _UNSET:
        weights_sha_dict: Dict[str, str] = {}
        if not omit_pre_sha_key:
            weights_sha_dict["pre"] = pre_sha if pre_sha_override is None else pre_sha_override
        if not omit_post_sha_key:
            weights_sha_dict["post"] = post_sha if post_sha_override is None else post_sha_override
        weights_sha_value: Any = weights_sha_dict
    else:
        weights_sha_value = weights_sha256_override

    run_meta: Dict[str, Any] = {
        "status": pooled_status,
        "smoke": pooled_smoke,
        "seed": ocean_seed if pooled_seed is None else pooled_seed,
        "weights": {"pre": "pre.pt", "post": "post.pt"},
        "weights_sha256": weights_sha_value,
    }
    (seed_dir / "run.json").write_text(
        json.dumps(run_meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if tamper_post_after_manifest and include_post_file:
        post_path.write_bytes(post_bytes + b"-tampered")
    if include_pooled_failed_json:
        (seed_dir / "failed.json").write_text('{"status": "failed"}\n', encoding="utf-8")

    code_dir = root / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    code_files: Dict[str, Path] = {}
    for basename in mm_train.EXPECTED_CODE_BASENAMES:
        file_path = code_dir / basename
        file_path.write_text(f"# dummy {basename}\n", encoding="utf-8")
        code_files[basename] = file_path
    if include_physical:
        for basename in mm_train.PHYSICAL_CODE_BASENAMES:
            if basename in omit_physical_code_files:
                continue
            file_path = code_dir / basename
            file_path.write_text(f"# dummy {basename}\n", encoding="utf-8")
            code_files[basename] = file_path

    result: Dict[str, Any] = {
        "fields_path": fields_path,
        "pooled_dir": pooled_dir,
        "pre_path": pre_path,
        "pre_sha": pre_sha,
        "post_path": post_path,
        "post_sha": post_sha,
        "out_root": root / "out",
        "code_files": code_files,
    }
    if physical_fields_path is not None:
        result["physical_fields_path"] = physical_fields_path
    return result


def _make_synthetic_data(seed: int = 7) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    ocean = rng.normal(0.0, 0.25, size=(408, 3, 2, 24, 72)).astype(np.float32)
    for row in range(408):
        ocean[row, 0, 0, 0, 0] = np.float32(row)

    year = np.repeat(np.arange(1984, 2018, dtype=np.int64), 12)
    month = np.tile(np.arange(1, 13, dtype=np.int64), 34)
    truth = (
        0.5 * np.sin(np.arange(408, dtype=np.float32) * 0.25)
        + 0.1 * rng.normal(size=(408,)).astype(np.float32)
    ).astype(np.float32)

    fields = {"ocean": ocean, "truth": truth, "year": year, "month": month}
    t = np.arange(408, dtype=np.float32)
    aux = {
        "slp": (np.sin(t * 0.11)[:, None, None, None] + rng.normal(0.0, 0.05, (408, 3, 9, 39))).astype(np.float32),
        "olr": (np.cos(t * 0.13)[:, None, None, None] + rng.normal(0.0, 0.05, (408, 3, 17, 77))).astype(np.float32),
        "olr5": (np.sin(t * 0.17 + 0.5)[:, None, None, None] + rng.normal(0.0, 0.05, (408, 3, 9, 39))).astype(np.float32),
        "soi": (np.cos(t * 0.19 - 0.3)[:, None, None] + rng.normal(0.0, 0.05, (408, 3, 1))).astype(np.float32),
    }
    return fields, aux


def _make_mock_modules(
    fields_data: Dict[str, Any],
    aux_data: Dict[str, Any],
    backbone_seed: int = 42,
    tokens_hook: Optional[Callable[[Any, Any], None]] = None,
    decode_hook: Optional[Callable[[Any, int], Optional[Any]]] = None,
    adapter_hook: Optional[Callable[[str, Any, Any, Any, Any, Any, Any, bool], None]] = None,
    adapter_z_jitter: float = 0.0,
    bad_variants: Optional[Tuple[str, ...]] = None,
    bad_scale_shape: Optional[Tuple[int, ...]] = None,
    bad_tokens_shape: bool = False,
    bad_decode_shape: bool = False,
    mutate_backbone_on_decode_call: Optional[int] = None,
    inject_backbone_grad_on_decode_call: Optional[int] = None,
    nan_loss_on_decode_call: Optional[int] = None,
    nan_grad_hook: bool = False,
    return_train_mode_backbone: bool = False,
    return_trainable_backbone: bool = False,
    share_param_with_backbone: bool = False,
    error_message_in_load_fields: Optional[str] = None,
    consume_rng_draws: int = 0,
    use_global_rng_adapter: bool = False,
    expected_seed_log: Optional[List[Optional[int]]] = None,
) -> Tuple[Any, Any, Any]:
    backbone_holder: List[Any] = []

    class MockFieldsModule:
        def load_fields(self, _path: Path) -> Dict[str, Any]:
            if error_message_in_load_fields is not None:
                raise RuntimeError(error_message_in_load_fields)
            return {k: v.copy() for k, v in fields_data.items()}

        def make_fold(self, _fields: Mapping[str, Any], test_year: int) -> Dict[str, Any]:
            train_idx = np.arange(0, (test_year - 1985) * 12, dtype=np.int64)
            test_idx = np.arange((test_year - 1984) * 12, (test_year - 1983) * 12, dtype=np.int64)
            return {
                "train": train_idx,
                "test": test_idx,
                "slp": aux_data["slp"].copy(),
                "olr": aux_data["olr"].copy(),
                "olr5": aux_data["olr5"].copy(),
                "soi": aux_data["soi"].copy(),
            }

    class MockPooledOcean(torch.nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(seed)
            self.proj = torch.nn.Linear(2, 32)
            self.head = torch.nn.Linear(32, 1)
            with torch.no_grad():
                self.proj.weight.copy_(torch.randn(32, 2, generator=gen) * 0.2)
                self.proj.bias.copy_(torch.randn(32, generator=gen) * 0.05)
                self.head.weight.copy_(torch.randn(1, 32, generator=gen) * 0.2)
                self.head.bias.copy_(torch.randn(1, generator=gen) * 0.05)
            self._decode_calls = 0

        def tokens(self, x: Any, m: Any) -> Any:
            if tokens_hook is not None:
                tokens_hook(x, m)
            out = torch.tanh(self.proj(x.mean(dim=(-2, -1))))
            return out[:, :2, :] if bad_tokens_shape else out.to(dtype=torch.float32)

        def decode(self, z: Any) -> Any:
            self._decode_calls += 1
            if mutate_backbone_on_decode_call == self._decode_calls:
                with torch.no_grad():
                    self.head.bias.add_(1e-3)
            if inject_backbone_grad_on_decode_call == self._decode_calls:
                self.head.bias.grad = torch.ones_like(self.head.bias)
            out = self.head(z.mean(dim=1)).squeeze(-1)
            if nan_loss_on_decode_call == self._decode_calls:
                return torch.full_like(out, float("nan"))
            if bad_decode_shape:
                return out.unsqueeze(-1)
            if decode_hook is not None:
                modified = decode_hook(out, self._decode_calls)
                if modified is not None:
                    return modified
            return out

    backbone_state = MockPooledOcean(backbone_seed).state_dict()
    backbone_state_clone = {k: v.detach().cpu().clone() for k, v in backbone_state.items()}

    class MockPooledModule:
        def load_frozen(
            self,
            run_dir: Path,
            *,
            expected_seed: Optional[int] = None,
            repo_root: Optional[Path] = None,
        ) -> Any:
            if expected_seed_log is not None:
                expected_seed_log.append(expected_seed)
            if consume_rng_draws > 0:
                for _ in range(consume_rng_draws):
                    torch.randn(16)
                    random.random()
                    np.random.random()
            model = MockPooledOcean(backbone_seed)
            model.load_state_dict(backbone_state_clone, strict=True)
            if return_train_mode_backbone:
                model.train()
            else:
                model.eval()
            for param in model.parameters():
                param.requires_grad_(return_trainable_backbone)
            backbone_holder.append(model)
            return model

    class MockFusionAdapter(torch.nn.Module):
        def __init__(self, variant: str, init_seed: int = 101) -> None:
            super().__init__()
            self.variant = variant
            self.aux_proj = torch.nn.Linear(4, 32)
            self.out_proj = torch.nn.Linear(32, 32)
            with torch.no_grad():
                if use_global_rng_adapter:
                    self.aux_proj.weight.copy_(torch.randn(32, 4) * 0.25)
                    self.aux_proj.bias.copy_(torch.randn(32) * 0.1)
                else:
                    gen = torch.Generator().manual_seed(init_seed + mm_train.VARIANTS.index(variant))
                    self.aux_proj.weight.copy_(torch.randn(32, 4, generator=gen) * 0.25)
                    self.aux_proj.bias.copy_(torch.randn(32, generator=gen) * 0.1)
                self.out_proj.weight.zero_()
                self.out_proj.bias.zero_()
            if nan_grad_hook:
                self.out_proj.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
            if share_param_with_backbone and backbone_holder:
                self.shared_param = backbone_holder[0].head.bias

        def forward(
            self, z: Any, slp: Any, olr: Any, olr5: Any, soi: Any, scale: Any
        ) -> Any:
            if adapter_hook is not None:
                adapter_hook(self.variant, z, slp, olr, olr5, soi, scale, self.training)
            if self.variant == "ocean":
                feats = torch.zeros(z.shape[0], 4, dtype=z.dtype, device=z.device)
            else:
                feats = torch.stack((
                    slp.mean(dim=(1, 2, 3)),
                    olr.mean(dim=(1, 2, 3)),
                    olr5.mean(dim=(1, 2, 3)),
                    soi.mean(dim=(1, 2)),
                ), dim=-1)
            hidden = torch.tanh(self.aux_proj(feats) + 0.1 * z.mean(dim=1))
            out = z + self.out_proj(hidden).unsqueeze(1) * scale.view(1, 1, 32)
            if adapter_z_jitter != 0.0 and not self.training:
                out = out + adapter_z_jitter
            return out

    class MockMultimodalModule:
        VARIANTS = mm_train.VARIANTS if bad_variants is None else bad_variants
        FusionAdapter = MockFusionAdapter

        def train_scale(self, z_train: Any) -> Any:
            if bad_scale_shape is not None:
                return torch.ones(bad_scale_shape, dtype=torch.float32)
            return z_train.std(dim=(0, 1)).clamp_min(1e-3).to(dtype=torch.float32)

    return MockFieldsModule(), MockPooledModule(), MockMultimodalModule()


def _make_synthetic_physical_data(seed: int = 101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    days = np.empty((408, 3), dtype=np.int64)
    wind = np.zeros((408, 3, 31, 8), dtype=np.float32)
    base_stamp = 1983 * 12 + 3  # 1983-04
    for row_i in range(408):
        for slot_j in range(3):
            cal_key = row_i + slot_j
            cal_y, cal_m0 = divmod(base_stamp + cal_key, 12)
            n_valid = calendar.monthrange(cal_y, cal_m0 + 1)[1]
            days[row_i, slot_j] = n_valid
            day_idx = np.arange(n_valid, dtype=np.float32)[:, None]
            band_idx = np.arange(8, dtype=np.float32)[None, :]
            # Exact binary float32 encoding keyed by (cal_key, day, band).
            wind[row_i, slot_j, :n_valid, :] = (
                (1.0 + cal_key * 64.0 + day_idx + band_idx * 0.125) / 1024.0
            ).astype(np.float32)

    salt = (
        np.arange(408, dtype=np.float32)[:, None, None, None, None] * 0.01
        + rng.normal(0.0, 0.02, (408, 3, 2, 11, 31)).astype(np.float32)
    ).astype(np.float32)
    return {"wind": wind, "days": days, "salt": salt}


def _make_mock_physical_modules(
    phys_data: Dict[str, Any],
    phys_adapter_hook: Optional[Callable[..., None]] = None,
    bad_physical_variants: Optional[Tuple[str, ...]] = None,
) -> Tuple[Any, Any]:
    class MockPhysicalFieldsModule:
        def load_physical(self, _path: Path) -> Dict[str, Any]:
            return {k: v.copy() for k, v in phys_data.items()}

        def make_physical_fold(self, pf: Mapping[str, Any], test_year: int) -> Dict[str, Any]:
            return {
                "train": np.arange(0, (test_year - 1985) * 12, dtype=np.int64),
                "test": np.arange((test_year - 1984) * 12, (test_year - 1983) * 12, dtype=np.int64),
                "wind": pf["wind"].copy(),
                "days": pf["days"].copy(),
                "salt": pf["salt"].copy(),
            }

    class MockPhysicalAdapter(torch.nn.Module):
        def __init__(self, variant: str, init_seed: int = 101) -> None:
            super().__init__()
            self.variant = variant
            self.proj = torch.nn.Linear(6, 32)
            self.out_proj = torch.nn.Linear(32, 32)
            gen = torch.Generator().manual_seed(
                init_seed + 100 + mm_train.PHYSICAL_VARIANTS.index(variant)
            )
            with torch.no_grad():
                self.proj.weight.copy_(torch.randn(32, 6, generator=gen) * 0.2)
                self.proj.bias.copy_(torch.randn(32, generator=gen) * 0.05)
                self.out_proj.weight.zero_()
                self.out_proj.bias.zero_()

        def forward(
            self,
            z: Any,
            slp: Any,
            olr: Any,
            olr5: Any,
            soi: Any,
            scale: Any,
            wind: Any,
            days: Any,
            salt: Any,
        ) -> Any:
            if phys_adapter_hook is not None:
                phys_adapter_hook(
                    self.variant, z, slp, olr, olr5, soi, scale, wind, days, salt, self.training
                )
            feats = torch.stack((
                slp.mean(dim=(1, 2, 3)),
                olr.mean(dim=(1, 2, 3)),
                olr5.mean(dim=(1, 2, 3)),
                soi.mean(dim=(1, 2)),
                wind.mean(dim=(1, 2, 3)),
                salt.mean(dim=(1, 2, 3, 4)),
            ), dim=-1)
            hidden = torch.tanh(self.proj(feats) + 0.1 * z.mean(dim=1))
            return z + self.out_proj(hidden).unsqueeze(1) * scale.view(1, 1, 32)

    class MockPhysicalModule:
        PHYSICAL_VARIANTS = (
            mm_train.PHYSICAL_VARIANTS if bad_physical_variants is None else bad_physical_variants
        )
        PhysicalAdapter = MockPhysicalAdapter

    return MockPhysicalFieldsModule(), MockPhysicalModule()


class TestMultimodalTrainPurePython(unittest.TestCase):
    def test_task_id_mapping_bijective_and_bounds(self) -> None:
        seen_names = set()
        for task_id in range(mm_train.NUM_TASKS):
            year, ocean_seed, adapter_seed = mm_train.decode_task_id(task_id)
            self.assertEqual(mm_train.encode_task_id(year, ocean_seed, adapter_seed), task_id)
            name = mm_train.format_task_name(year, ocean_seed, adapter_seed)
            self.assertNotIn(name, seen_names)
            seen_names.add(name)

        self.assertEqual(mm_train.decode_task_id(0), (2000, 42, 101))
        self.assertEqual(mm_train.format_task_name(2000, 42, 101), "Y2000-S42-A101")
        self.assertEqual(mm_train.decode_task_id(161), (2017, 44, 103))
        self.assertEqual(mm_train.format_task_name(2017, 44, 103), "Y2017-S44-A103")

        for bad_id in (-1, 162, True, False, 1.5, "0"):
            with self.assertRaises(ValueError):
                mm_train.decode_task_id(bad_id)  # type: ignore[arg-type]

        for bad_args in (
            (1999, 42, 101), (2018, 42, 101), (2000, 41, 101),
            (2000, 42, 104), (True, 42, 101), (2000, False, 101),
        ):
            with self.assertRaises(ValueError):
                mm_train.encode_task_id(*bad_args)  # type: ignore[arg-type]

    def test_sanitize_and_out_root_protection(self) -> None:
        home_dir = os.path.expanduser("~")
        raw = (
            f"err at {home_dir}\\secret "
            r'quoted="C:\Program Files\My App\data.npz" '
            r"unc=\\server\share\dir\file.pt "
            r"win=X:\fixtures\forecast\work\file.pt "
            "win2=D:/data/run.json "
            "posix=/srv/fixtures/forecast/project/out.csv"
        )
        sanitized = mm_train._sanitize_text(raw, single_line=True)
        for leak in (
            "Program Files",
            r"\\server\share",
            r"X:\fixtures\forecast",
            "D:/data/run.json",
            "/srv/fixtures/forecast/project/out.csv",
        ):
            self.assertNotIn(leak, sanitized)
        if home_dir and home_dir != "~" and len(home_dir) >= 2:
            self.assertNotIn(home_dir, sanitized)
        self.assertIn("<PATH>", sanitized)

        for protected in (
            REPO_ROOT,
            REPO_ROOT / "scripts",
            REPO_ROOT / "scripts" / "sub",
            REPO_ROOT / "models",
            REPO_ROOT / "tests",
        ):
            with self.assertRaises(ValueError):
                mm_train._validate_out_root(protected)

        with tempfile.TemporaryDirectory() as tmp:
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = mm_train.main([
                    "--task-id", "0",
                    "--fields", str(Path(tmp) / "fields.npz"),
                    "--pooled", str(Path(tmp) / "pooled"),
                    "--out-root", str(REPO_ROOT / "scripts"),
                ])
            self.assertEqual(rc, 1)
            stderr_text = err_buf.getvalue()
            self.assertEqual(len(stderr_text.splitlines()), 1)
            self.assertNotIn(str(Path(tmp)), stderr_text)

    def test_overwrite_refusal_preserves_existing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = _build_mock_workspace(root)
            for smoke, rel in (
                (False, Path("Y2000-S42-A101")),
                (True, Path("smoke") / "Y2000-S42-A101"),
            ):
                with self.subTest(smoke=smoke):
                    existing = ws["out_root"] / rel
                    existing.mkdir(parents=True, exist_ok=True)
                    sentinel = existing / "sentinel.txt"
                    sentinel.write_text("do-not-touch", encoding="utf-8")
                    with self.assertRaises(FileExistsError):
                        mm_train.run_task(
                            task_id=0,
                            fields_path=ws["fields_path"],
                            pooled_dir=ws["pooled_dir"],
                            out_root=ws["out_root"],
                            smoke=smoke,
                            code_files=ws["code_files"],
                        )
                    self.assertEqual(sentinel.read_text(encoding="utf-8"), "do-not-touch")
                    self.assertFalse((existing / "failed.json").exists())
                    self.assertFalse((existing / "run.json").exists())


@unittest.skipIf(np is None or torch is None, "requires numpy and torch")
class TestMultimodalTrainTorch(unittest.TestCase):
    def test_full_run_516_rows_checkpoints_replay_and_hashes(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=11)
        seed_log: List[Optional[int]] = []
        fields_mod, pooled_mod, multimodal_mod = _make_mock_modules(
            fields_data, aux_data, backbone_seed=42, expected_seed_log=seed_log
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = _build_mock_workspace(root, ocean_seed=42)
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                run_meta = mm_train.run_task(
                    task_id=0,
                    fields_path=ws["fields_path"],
                    pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"],
                    threads=1,
                    smoke=False,
                    micro_batch_size=0,
                    fields_mod=fields_mod,
                    pooled_mod=pooled_mod,
                    multimodal_mod=multimodal_mod,
                    code_files=ws["code_files"],
                )

            task_dir = ws["out_root"] / "Y2000-S42-A101"
            adapters_path = task_dir / "adapters.pt"
            preds_path = task_dir / "predictions.csv"
            run_path = task_dir / "run.json"
            self.assertTrue(adapters_path.is_file())
            self.assertTrue(preds_path.is_file())
            self.assertTrue(run_path.is_file())
            self.assertFalse((task_dir / "failed.json").exists())

            if os.name == "posix":
                self.assertEqual(task_dir.stat().st_mode & 0o777, 0o700)
                for fpath in (adapters_path, preds_path, run_path):
                    self.assertLessEqual(fpath.stat().st_mode & 0o777, 0o640)

            payload = torch.load(str(adapters_path), map_location="cpu", weights_only=True)
            self.assertEqual(payload["schema_version"], "mm-adapters-v1")
            self.assertEqual(payload["steps"], [20, 60, 120])
            self.assertEqual(payload["primary_step"], 60)
            self.assertEqual(tuple(payload["variants"]), mm_train.VARIANTS)

            for variant in mm_train.VARIANTS:
                s20, s60, s120 = (payload["adapters"][variant][s] for s in (20, 60, 120))
                self.assertFalse(torch.equal(s20["out_proj.weight"], s60["out_proj.weight"]))
                self.assertFalse(torch.equal(s60["out_proj.weight"], s120["out_proj.weight"]))
                for sd in (s20, s60, s120):
                    for tensor in sd.values():
                        self.assertEqual(tensor.device.type, "cpu")
                        self.assertFalse(tensor.requires_grad)

            with preds_path.open("r", encoding="utf-8", newline="") as handle:
                reader = list(csv.reader(handle))
            self.assertEqual(tuple(reader[0]), mm_train.PRED_COLUMNS)
            rows = reader[1:]
            self.assertEqual(len(rows), 516)

            self.assertEqual(seed_log, [42])
            model = pooled_mod.load_frozen(ws["pooled_dir"] / "S42", expected_seed=42)
            test_idx = np.arange((2000 - 1984) * 12, (2000 - 1983) * 12, dtype=np.int64)
            z_test = model.tokens(
                torch.from_numpy(fields_data["ocean"][test_idx]),
                torch.from_numpy(fields_data["month"][test_idx]),
            )
            with torch.no_grad():
                raw_expected = model.decode(z_test)
                joint_adapter = multimodal_mod.FusionAdapter("joint", init_seed=101)
                joint_adapter.load_state_dict(payload["adapters"]["joint"][60], strict=True)
                joint_adapter.eval()
                joint_expected = model.decode(
                    joint_adapter(
                        z_test,
                        torch.from_numpy(aux_data["slp"][test_idx]),
                        torch.from_numpy(aux_data["olr"][test_idx]),
                        torch.from_numpy(aux_data["olr5"][test_idx]),
                        torch.from_numpy(aux_data["soi"][test_idx]),
                        payload["scale"],
                    )
                )

            # Verify >= 9 significant figures preserved for both truth and pred.
            raw_truth_csv = [float(r[6]) for r in rows if r[4] == "raw" and r[5] == "0"]
            raw_pred_csv = [float(r[7]) for r in rows if r[4] == "raw" and r[5] == "0"]
            joint_pred_csv = [float(r[7]) for r in rows if r[4] == "joint" and r[5] == "60"]
            truth_expected = [float(v) for v in fields_data["truth"][test_idx]]
            np.testing.assert_allclose(raw_truth_csv, truth_expected, rtol=2e-9, atol=1e-12)
            np.testing.assert_allclose(raw_pred_csv, raw_expected.tolist(), rtol=2e-9, atol=1e-12)
            np.testing.assert_allclose(joint_pred_csv, joint_expected.tolist(), rtol=2e-9, atol=1e-12)

            run_text = run_path.read_text(encoding="utf-8")
            run_loaded = json.loads(run_text)
            self.assertEqual(run_loaded, run_meta)
            self.assertEqual(run_loaded["schema_version"], "mm-run-v1")
            self.assertEqual(run_loaded["status"], "completed")
            self.assertFalse(run_loaded["smoke"])
            self.assertEqual(run_loaded["n_train"], 180)
            self.assertEqual(run_loaded["n_test"], 12)
            self.assertEqual(run_loaded["train_end_year"], 1998)
            self.assertEqual(run_loaded["prediction_rows"], 516)
            self.assertEqual(
                set(run_loaded["code_sha256"].keys()), set(mm_train.EXPECTED_CODE_BASENAMES)
            )
            for basename, fpath in ws["code_files"].items():
                self.assertEqual(run_loaded["code_sha256"][basename], _sha256_file(fpath))
            self.assertEqual(run_loaded["fields_sha256"], _sha256_file(ws["fields_path"]))
            self.assertEqual(run_loaded["post_sha256"], ws["post_sha"])
            self.assertEqual(run_loaded["post_sha256"], _sha256_file(ws["post_path"]))
            self.assertEqual(run_loaded["adapters_sha256"], _sha256_file(adapters_path))
            self.assertEqual(run_loaded["predictions_sha256"], _sha256_file(preds_path))

            self.assertNotIn(str(root), run_text)
            self.assertNotIn("test_loss", run_text)
            user = getpass.getuser()
            if len(user) >= 3 and user.lower() not in {
                "test", "train", "user", "admin", "runner", "root",
                "seed", "step", "lead", "year", "rows", "loss",
            }:
                self.assertIsNone(
                    re.search(r"(?<![A-Za-z0-9])" + re.escape(user) + r"(?![A-Za-z0-9])", run_text)
                )
            stdout_text = out_buf.getvalue()
            self.assertNotIn(str(root), stdout_text)
            self.assertNotIn("test_loss", stdout_text)

    def test_smoke_mode_180_rows_and_estimates(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=13)
        fields_mod, pooled_mod, multimodal_mod = _make_mock_modules(
            fields_data, aux_data, backbone_seed=42
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = _build_mock_workspace(root, ocean_seed=42)
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                run_meta = mm_train.run_task(
                    task_id=0,
                    fields_path=ws["fields_path"],
                    pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"],
                    smoke=True,
                    fields_mod=fields_mod,
                    pooled_mod=pooled_mod,
                    multimodal_mod=multimodal_mod,
                    code_files=ws["code_files"],
                )
            smoke_dir = ws["out_root"] / "smoke"
            task_dir = smoke_dir / "Y2000-S42-A101"
            self.assertTrue(task_dir.is_dir())
            if os.name == "posix":
                self.assertEqual(smoke_dir.stat().st_mode & 0o777, 0o700)
                self.assertEqual(task_dir.stat().st_mode & 0o777, 0o700)
            self.assertTrue(run_meta["smoke"])
            self.assertEqual(run_meta["steps"], [2])
            self.assertEqual(run_meta["primary_step"], 2)
            self.assertEqual(run_meta["prediction_rows"], 180)
            self.assertTrue(math.isfinite(run_meta["estimated_120steps_sec"]))
            self.assertGreaterEqual(run_meta["estimated_120steps_sec"], run_meta["elapsed_sec"])

            with (task_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows) - 1, 180)

            variant_lines = [l for l in out_buf.getvalue().splitlines() if l.startswith("variant=")]
            self.assertEqual(len(variant_lines), len(mm_train.VARIANTS))
            for line in variant_lines:
                self.assertIn("est_120steps_s=", line)
                self.assertIn("state_kb_1ckpt=", line)
                self.assertIn("est_state_kb_3ckpt=", line)
                self.assertIn("rss_mb=", line)
                self.assertNotIn(str(root), line)
                self.assertNotIn("test_loss", line)
                self.assertNotIn("pred=", line)

    def test_boundary_task_161_y2017(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=37)
        fields_mod, pooled_mod, multimodal_mod = _make_mock_modules(
            fields_data, aux_data, backbone_seed=44
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = _build_mock_workspace(Path(tmp), ocean_seed=44)
            with contextlib.redirect_stdout(io.StringIO()):
                meta = mm_train.run_task(
                    task_id=161,
                    fields_path=ws["fields_path"],
                    pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"],
                    smoke=True,
                    fields_mod=fields_mod,
                    pooled_mod=pooled_mod,
                    multimodal_mod=multimodal_mod,
                    code_files=ws["code_files"],
                )
            self.assertEqual(meta["task_name"], "Y2017-S44-A103")
            self.assertEqual(meta["year"], 2017)
            self.assertEqual(meta["ocean_seed"], 44)
            self.assertEqual(meta["adapter_seed"], 103)
            self.assertEqual(meta["n_train"], 384)
            self.assertEqual(meta["train_end_year"], 2015)
            self.assertEqual(meta["n_test"], 12)
            self.assertEqual(meta["prediction_rows"], 180)
            self.assertTrue((ws["out_root"] / "smoke" / "Y2017-S44-A103" / "run.json").is_file())

    def test_temporal_isolation_and_test_perturbation(self) -> None:
        fields_a, aux_a = _make_synthetic_data(seed=17)
        pre_save_rows: List[int] = []
        post_save_rows: List[int] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_a = _build_mock_workspace(root / "run_a", ocean_seed=42)
            adapters_path_a = ws_a["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"

            def spy_tokens(x: Any, _m: Any) -> None:
                row_ids = [int(round(float(v))) for v in x[:, 0, 0, 0, 0].tolist()]
                (post_save_rows if adapters_path_a.exists() else pre_save_rows).extend(row_ids)

            f_a, p_a, m_a = _make_mock_modules(
                fields_a, aux_a, backbone_seed=42, tokens_hook=spy_tokens
            )
            with contextlib.redirect_stdout(io.StringIO()):
                meta_a = mm_train.run_task(
                    task_id=0, fields_path=ws_a["fields_path"], pooled_dir=ws_a["pooled_dir"],
                    out_root=ws_a["out_root"], smoke=True, fields_mod=f_a, pooled_mod=p_a,
                    multimodal_mod=m_a, code_files=ws_a["code_files"],
                )
            self.assertEqual(sorted(pre_save_rows), list(range(0, 180)))
            self.assertEqual(sorted(post_save_rows), list(range(192, 204)))

            fields_b = {k: v.copy() for k, v in fields_a.items()}
            aux_b = {k: v.copy() for k, v in aux_a.items()}
            test_slice = slice(192, 204)
            fields_b["ocean"][test_slice] += np.float32(1000.0)
            fields_b["truth"][test_slice] += np.float32(500.0)
            for key in aux_b:
                aux_b[key][test_slice] += np.float32(250.0)

            ws_b = _build_mock_workspace(root / "run_b", ocean_seed=42)
            f_b, p_b, m_b = _make_mock_modules(fields_b, aux_b, backbone_seed=42)
            with contextlib.redirect_stdout(io.StringIO()):
                meta_b = mm_train.run_task(
                    task_id=0, fields_path=ws_b["fields_path"], pooled_dir=ws_b["pooled_dir"],
                    out_root=ws_b["out_root"], smoke=True, fields_mod=f_b, pooled_mod=p_b,
                    multimodal_mod=m_b, code_files=ws_b["code_files"],
                )

            pay_a = torch.load(str(adapters_path_a), map_location="cpu", weights_only=True)
            pay_b = torch.load(
                str(ws_b["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            self.assertTrue(torch.equal(pay_a["scale"], pay_b["scale"]))
            self.assertEqual(meta_a["train_losses"], meta_b["train_losses"])
            for variant in mm_train.VARIANTS:
                for key in pay_a["adapters"][variant][2]:
                    self.assertTrue(
                        torch.equal(pay_a["adapters"][variant][2][key], pay_b["adapters"][variant][2][key])
                    )

    def test_shift_only_rolls_training_auxiliaries(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=19)
        recorded_train: Dict[str, Tuple[Any, ...]] = {}
        recorded_eval: Dict[str, Tuple[Any, ...]] = {}
        with tempfile.TemporaryDirectory() as tmp:
            ws = _build_mock_workspace(Path(tmp), ocean_seed=42)
            adapters_path = ws["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"

            def spy_adapter(
                variant: str, z: Any, slp: Any, olr: Any, olr5: Any, soi: Any,
                _scale: Any, training: bool,
            ) -> None:
                snap = tuple(t.detach().cpu().clone() for t in (z, slp, olr, olr5, soi))
                if not adapters_path.exists() and training and variant not in recorded_train:
                    recorded_train[variant] = snap
                elif adapters_path.exists() and not training and variant not in recorded_eval:
                    recorded_eval[variant] = snap

            f_mod, p_mod, m_mod = _make_mock_modules(
                fields_data, aux_data, backbone_seed=42, adapter_hook=spy_adapter
            )
            with contextlib.redirect_stdout(io.StringIO()):
                mm_train.run_task(
                    task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"], smoke=True, fields_mod=f_mod, pooled_mod=p_mod,
                    multimodal_mod=m_mod, code_files=ws["code_files"],
                )

            tr_idx = np.arange(0, 180, dtype=np.int64)
            te_idx = np.arange(192, 204, dtype=np.int64)
            unshifted_tr = tuple(torch.from_numpy(aux_data[k][tr_idx]) for k in ("slp", "olr", "olr5", "soi"))
            rolled_tr = tuple(torch.roll(t, shifts=12, dims=0) for t in unshifted_tr)
            unshifted_te = tuple(torch.from_numpy(aux_data[k][te_idx]) for k in ("slp", "olr", "olr5", "soi"))
            base_z = recorded_train["ocean"][0]
            for variant in mm_train.VARIANTS:
                self.assertTrue(torch.equal(recorded_train[variant][0], base_z))
                exp_tr = rolled_tr if variant == "shift" else unshifted_tr
                for got, exp in zip(recorded_train[variant][1:], exp_tr):
                    self.assertTrue(torch.equal(got, exp))
                for got, exp in zip(recorded_eval[variant][1:], unshifted_te):
                    self.assertTrue(torch.equal(got, exp))
            for raw_t, rolled_t in zip(unshifted_tr, rolled_tr):
                self.assertFalse(torch.equal(raw_t, rolled_t))

    def test_zero_init_equivalence_and_fastpath_tolerance(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=23)

        def make_jitter(delta: float) -> Callable[[Any, int], Optional[Any]]:
            return lambda out, call_num: out + delta if call_num == 2 else None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_ok = _build_mock_workspace(root / "ok", ocean_seed=42)
            f_mod, p_mod, m_mod = _make_mock_modules(
                fields_data, aux_data, backbone_seed=42, decode_hook=make_jitter(1e-6)
            )
            with contextlib.redirect_stdout(io.StringIO()):
                meta = mm_train.run_task(
                    task_id=0, fields_path=ws_ok["fields_path"], pooled_dir=ws_ok["pooled_dir"],
                    out_root=ws_ok["out_root"], smoke=True, fields_mod=f_mod, pooled_mod=p_mod,
                    multimodal_mod=m_mod, code_files=ws_ok["code_files"],
                )
            self.assertEqual(meta["zero_init_checks"]["ocean"]["max_z_abs_diff"], 0.0)
            self.assertGreater(meta["zero_init_checks"]["ocean"]["max_pred_abs_diff"], 0.0)
            self.assertLessEqual(meta["zero_init_checks"]["ocean"]["max_pred_abs_diff"], 1e-5)

            for name, kwargs in (
                ("bad_z", {"adapter_z_jitter": 1e-7}),
                ("bad_pred", {"decode_hook": make_jitter(2e-5)}),
            ):
                with self.subTest(case=name):
                    ws = _build_mock_workspace(root / name, ocean_seed=42)
                    f_m, p_m, m_m = _make_mock_modules(fields_data, aux_data, backbone_seed=42, **kwargs)
                    with self.assertRaises(RuntimeError):
                        mm_train.run_task(
                            task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                            out_root=ws["out_root"], smoke=True, fields_mod=f_m, pooled_mod=p_m,
                            multimodal_mod=m_m, code_files=ws["code_files"],
                        )
                    task_dir = ws["out_root"] / "smoke" / "Y2000-S42-A101"
                    self.assertTrue((task_dir / "failed.json").is_file())
                    self.assertFalse((task_dir / "run.json").exists())

    def test_gradient_flow_frozen_backbone_and_micro_batch_equivalence(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=29)
        seen_inference: List[bool] = []

        def check_not_inf(_v: str, z: Any, *_rest: Any) -> None:
            seen_inference.append(bool(z.is_inference()))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_full = _build_mock_workspace(root / "full", ocean_seed=42)
            f0, p0, m0 = _make_mock_modules(
                fields_data, aux_data, backbone_seed=42, adapter_hook=check_not_inf
            )
            with contextlib.redirect_stdout(io.StringIO()):
                meta_full = mm_train.run_task(
                    task_id=0, fields_path=ws_full["fields_path"], pooled_dir=ws_full["pooled_dir"],
                    out_root=ws_full["out_root"], smoke=False, micro_batch_size=0,
                    fields_mod=f0, pooled_mod=p0, multimodal_mod=m0, code_files=ws_full["code_files"],
                )
            self.assertTrue(seen_inference)
            self.assertFalse(any(seen_inference))

            ws_mb = _build_mock_workspace(root / "mb", ocean_seed=42)
            f1, p1, m1 = _make_mock_modules(fields_data, aux_data, backbone_seed=42)
            with contextlib.redirect_stdout(io.StringIO()):
                meta_mb = mm_train.run_task(
                    task_id=0, fields_path=ws_mb["fields_path"], pooled_dir=ws_mb["pooled_dir"],
                    out_root=ws_mb["out_root"], smoke=False, micro_batch_size=16,
                    fields_mod=f1, pooled_mod=p1, multimodal_mod=m1, code_files=ws_mb["code_files"],
                )

            pay_full = torch.load(
                str(ws_full["out_root"] / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            pay_mb = torch.load(
                str(ws_mb["out_root"] / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            for variant in mm_train.VARIANTS:
                self.assertAlmostEqual(
                    meta_full["train_losses"][variant]["120"],
                    meta_mb["train_losses"][variant]["120"],
                    delta=1e-5,
                )
                for key in pay_full["adapters"][variant][120]:
                    torch.testing.assert_close(
                        pay_full["adapters"][variant][120][key],
                        pay_mb["adapters"][variant][120][key],
                        atol=1e-5, rtol=1e-4,
                    )

            for name, kwargs in (
                ("backbone_mutation", {"mutate_backbone_on_decode_call": 3}),
                ("backbone_grad_injection", {"inject_backbone_grad_on_decode_call": 3}),
                ("param_sharing", {"share_param_with_backbone": True}),
                ("nonfinite_loss", {"nan_loss_on_decode_call": 3}),
                ("nonfinite_grad", {"nan_grad_hook": True}),
            ):
                with self.subTest(case=name):
                    ws_err = _build_mock_workspace(root / name, ocean_seed=42)
                    f_e, p_e, m_e = _make_mock_modules(
                        fields_data, aux_data, backbone_seed=42, **kwargs
                    )
                    with self.assertRaises(RuntimeError):
                        with contextlib.redirect_stdout(io.StringIO()):
                            mm_train.run_task(
                                task_id=0, fields_path=ws_err["fields_path"],
                                pooled_dir=ws_err["pooled_dir"], out_root=ws_err["out_root"],
                                smoke=True, fields_mod=f_e, pooled_mod=p_e,
                                multimodal_mod=m_e, code_files=ws_err["code_files"],
                            )
                    err_dir = ws_err["out_root"] / "smoke" / "Y2000-S42-A101"
                    self.assertTrue((err_dir / "failed.json").is_file())
                    self.assertFalse((err_dir / "run.json").exists())

    def test_backbone_load_rng_does_not_affect_adapter_weights(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=43)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_a = _build_mock_workspace(root / "rng_a", ocean_seed=42)
            f_a, p_a, m_a = _make_mock_modules(
                fields_data, aux_data, backbone_seed=42,
                consume_rng_draws=0, use_global_rng_adapter=True,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                meta_a = mm_train.run_task(
                    task_id=0, fields_path=ws_a["fields_path"], pooled_dir=ws_a["pooled_dir"],
                    out_root=ws_a["out_root"], smoke=True, fields_mod=f_a, pooled_mod=p_a,
                    multimodal_mod=m_a, code_files=ws_a["code_files"],
                )

            ws_b = _build_mock_workspace(root / "rng_b", ocean_seed=42)
            f_b, p_b, m_b = _make_mock_modules(
                fields_data, aux_data, backbone_seed=42,
                consume_rng_draws=500, use_global_rng_adapter=True,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                meta_b = mm_train.run_task(
                    task_id=0, fields_path=ws_b["fields_path"], pooled_dir=ws_b["pooled_dir"],
                    out_root=ws_b["out_root"], smoke=True, fields_mod=f_b, pooled_mod=p_b,
                    multimodal_mod=m_b, code_files=ws_b["code_files"],
                )

            pay_a = torch.load(
                str(ws_a["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            pay_b = torch.load(
                str(ws_b["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            self.assertEqual(meta_a["train_losses"], meta_b["train_losses"])
            self.assertTrue(torch.equal(pay_a["scale"], pay_b["scale"]))
            for variant in mm_train.VARIANTS:
                for key in pay_a["adapters"][variant][2]:
                    self.assertTrue(
                        torch.equal(pay_a["adapters"][variant][2][key], pay_b["adapters"][variant][2][key])
                    )

    def test_real_multimodal_module_smoke_compatibility(self) -> None:
        import models.multimodal as real_multimodal

        fields_data, aux_data = _make_synthetic_data(seed=47)
        seed_log: List[Optional[int]] = []
        f_mod, p_mod, _ = _make_mock_modules(
            fields_data, aux_data, backbone_seed=42, expected_seed_log=seed_log
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = _build_mock_workspace(Path(tmp), ocean_seed=42)
            with contextlib.redirect_stdout(io.StringIO()):
                meta = mm_train.run_task(
                    task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"], smoke=True, fields_mod=f_mod, pooled_mod=p_mod,
                    multimodal_mod=real_multimodal, code_files=ws["code_files"],
                )
            self.assertEqual(seed_log, [42])
            for variant in mm_train.VARIANTS:
                self.assertEqual(meta["zero_init_checks"][variant]["max_z_abs_diff"], 0.0)
                self.assertLessEqual(meta["param_counts"][variant]["total"], 640)

            task_dir = ws["out_root"] / "smoke" / "Y2000-S42-A101"
            with (task_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as handle:
                reader = list(csv.reader(handle))
            self.assertEqual(tuple(reader[0]), mm_train.PRED_COLUMNS)
            rows = reader[1:]
            self.assertEqual(len(rows), 180)

            payload = torch.load(str(task_dir / "adapters.pt"), map_location="cpu", weights_only=True)
            model = p_mod.load_frozen(ws["pooled_dir"] / "S42", expected_seed=42)
            te_idx = np.arange(192, 204, dtype=np.int64)
            z_te = model.tokens(
                torch.from_numpy(fields_data["ocean"][te_idx]),
                torch.from_numpy(fields_data["month"][te_idx]),
            )
            with torch.no_grad():
                raw_exp = model.decode(z_te).tolist()
                raw_csv = [float(r[7]) for r in rows if r[4] == "raw" and r[5] == "0"]
                np.testing.assert_allclose(raw_csv, raw_exp, rtol=2e-9, atol=1e-12)
                for variant in ("joint", "shared5", "shift", "uniform"):
                    ad = real_multimodal.FusionAdapter(variant, init_seed=101)
                    ad.load_state_dict(payload["adapters"][variant][2], strict=True)
                    ad.eval()
                    pred_exp = model.decode(
                        ad(
                            z_te,
                            torch.from_numpy(aux_data["slp"][te_idx]),
                            torch.from_numpy(aux_data["olr"][te_idx]),
                            torch.from_numpy(aux_data["olr5"][te_idx]),
                            torch.from_numpy(aux_data["soi"][te_idx]),
                            payload["scale"],
                        )
                    ).tolist()
                    pred_csv = [float(r[7]) for r in rows if r[4] == variant and r[5] == "2"]
                    np.testing.assert_allclose(pred_csv, pred_exp, rtol=2e-9, atol=1e-12)

    def test_failed_json_sanitizes_paths_and_user(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=41)
        home_dir = os.path.expanduser("~")
        leaked_msg = (
            f"boom home={home_dir}\\sub "
            r'quoted="C:\Program Files\My App\secret.pt" '
            r"unc=\\server\share\dir\file.npz "
            "posix=/srv/fixtures/forecast/secret/run.json"
        )
        f_mod, p_mod, m_mod = _make_mock_modules(
            fields_data, aux_data, backbone_seed=42, error_message_in_load_fields=leaked_msg
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = _build_mock_workspace(Path(tmp), ocean_seed=42)
            with self.assertRaises(RuntimeError):
                mm_train.run_task(
                    task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"], smoke=True, fields_mod=f_mod, pooled_mod=p_mod,
                    multimodal_mod=m_mod, code_files=ws["code_files"],
                )
            failed_path = ws["out_root"] / "smoke" / "Y2000-S42-A101" / "failed.json"
            failed = json.loads(failed_path.read_text(encoding="utf-8"))
            err_msg = failed["error_message"]
            self.assertEqual(failed["status"], "failed")
            self.assertIn("<PATH>", err_msg)
            for forbidden in ("Program Files", r"\\server\share", "/srv/fixtures/forecast/secret/run.json"):
                self.assertNotIn(forbidden, err_msg)
            if home_dir and home_dir != "~" and len(home_dir) >= 2:
                self.assertNotIn(home_dir, err_msg)

    def test_invalid_interfaces_write_failed_json(self) -> None:
        base_fields, base_aux = _make_synthetic_data(seed=31)

        def run_case(
            name: str,
            fields_override: Optional[Dict[str, Any]] = None,
            fold_mutator: Optional[Callable[[Dict[str, Any]], None]] = None,
            pooled_kwargs: Optional[Dict[str, Any]] = None,
            mm_kwargs: Optional[Dict[str, Any]] = None,
        ) -> None:
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmp:
                    ws = _build_mock_workspace(Path(tmp), **(pooled_kwargs or {}))
                    fields_use = {k: v.copy() for k, v in (fields_override or base_fields).items()}
                    f_mod, p_mod, m_mod = _make_mock_modules(
                        fields_use, base_aux, backbone_seed=42, **(mm_kwargs or {})
                    )
                    if fold_mutator is not None:
                        orig_make_fold = f_mod.make_fold

                        def wrapped_make_fold(fields_in: Any, test_year: int) -> Dict[str, Any]:
                            fold = orig_make_fold(fields_in, test_year)
                            fold_mutator(fold)
                            return fold

                        f_mod.make_fold = wrapped_make_fold

                    with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
                        mm_train.run_task(
                            task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                            out_root=ws["out_root"], smoke=True, fields_mod=f_mod, pooled_mod=p_mod,
                            multimodal_mod=m_mod, code_files=ws["code_files"],
                        )
                    task_dir = ws["out_root"] / "smoke" / "Y2000-S42-A101"
                    failed_path = task_dir / "failed.json"
                    self.assertTrue(failed_path.is_file())
                    self.assertFalse((task_dir / "run.json").exists())
                    self.assertEqual(json.loads(failed_path.read_text(encoding="utf-8"))["status"], "failed")

        bad_ocean_shape = {k: v.copy() for k, v in base_fields.items()}
        bad_ocean_shape["ocean"] = bad_ocean_shape["ocean"][:, :2]
        run_case("fields_bad_shape", fields_override=bad_ocean_shape)

        bad_truth_dtype = {k: v.copy() for k, v in base_fields.items()}
        bad_truth_dtype["truth"] = bad_truth_dtype["truth"].astype(np.float64)
        run_case("fields_bad_dtype", fields_override=bad_truth_dtype)

        bad_calendar = {k: v.copy() for k, v in base_fields.items()}
        bad_calendar["month"][0], bad_calendar["month"][1] = (
            bad_calendar["month"][1], bad_calendar["month"][0]
        )
        run_case("fields_bad_calendar", fields_override=bad_calendar)

        nan_ocean = {k: v.copy() for k, v in base_fields.items()}
        nan_ocean["ocean"][0, 0, 0, 0, 0] = np.nan
        run_case("fields_nan_ocean", fields_override=nan_ocean)

        run_case("fold_gap_leaked", fold_mutator=lambda f: f.__setitem__("train", np.arange(0, 192, dtype=np.int64)))
        run_case("fold_overlap", fold_mutator=lambda f: f.__setitem__("train", np.concatenate([f["train"], f["test"][:1]])))
        run_case("fold_bad_aux_shape", fold_mutator=lambda f: f.__setitem__("soi", f["soi"][:, :2, :]))

        run_case("pooled_status_failed", pooled_kwargs={"pooled_status": "failed"})
        run_case("pooled_smoke_true", pooled_kwargs={"pooled_smoke": True})
        run_case("pooled_wrong_seed", pooled_kwargs={"pooled_seed": 43})
        run_case("pooled_weights_sha_flat_string", pooled_kwargs={"weights_sha256_override": "0" * 64})
        run_case("pooled_weights_sha_missing_post", pooled_kwargs={"omit_post_sha_key": True})
        run_case("pooled_weights_sha_post_malformed", pooled_kwargs={"post_sha_override": "NOT-HEX"})
        run_case("pooled_weights_sha_post_mismatch", pooled_kwargs={"post_sha_override": "0" * 64})
        run_case("pooled_weights_sha_pre_malformed", pooled_kwargs={"pre_sha_override": "XYZ"})
        run_case("pooled_post_tampered_after_manifest", pooled_kwargs={"tamper_post_after_manifest": True})
        run_case(
            "pooled_missing_post_with_decoy_model_pt",
            pooled_kwargs={"include_post_file": False, "include_decoy_model_pt": True},
        )
        run_case("pooled_empty_post_file", pooled_kwargs={"empty_post_file": True})
        run_case("pooled_failed_json_present", pooled_kwargs={"include_pooled_failed_json": True})

        run_case("backbone_train_mode", mm_kwargs={"return_train_mode_backbone": True})
        run_case("backbone_trainable_param", mm_kwargs={"return_trainable_backbone": True})
        run_case("bad_multimodal_variants", mm_kwargs={"bad_variants": ("ocean", "joint")})
        run_case("bad_scale_shape", mm_kwargs={"bad_scale_shape": (16,)})
        run_case("bad_tokens_shape", mm_kwargs={"bad_tokens_shape": True})
        run_case("bad_decode_shape", mm_kwargs={"bad_decode_shape": True})

    def test_physical_extended_modes_912_full_312_smoke_and_base_unchanged(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=53)
        phys_data = _make_synthetic_physical_data(seed=101)
        all_variants = mm_train.VARIANTS + mm_train.PHYSICAL_VARIANTS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_base = _build_mock_workspace(root / "base", ocean_seed=42, include_physical=False)
            f_b, p_b, m_b = _make_mock_modules(fields_data, aux_data, backbone_seed=42)
            with contextlib.redirect_stdout(io.StringIO()):
                meta_base = mm_train.run_task(
                    task_id=0, fields_path=ws_base["fields_path"], pooled_dir=ws_base["pooled_dir"],
                    out_root=ws_base["out_root"], smoke=True, fields_mod=f_b, pooled_mod=p_b,
                    multimodal_mod=m_b, code_files=ws_base["code_files"],
                )

            ws_ext = _build_mock_workspace(root / "ext_smoke", ocean_seed=42, include_physical=True)
            f_e, p_e, m_e = _make_mock_modules(fields_data, aux_data, backbone_seed=42)
            pf_e, pm_e = _make_mock_physical_modules(phys_data)
            ext_buf = io.StringIO()
            with contextlib.redirect_stdout(ext_buf):
                meta_ext = mm_train.run_task(
                    task_id=0, fields_path=ws_ext["fields_path"], pooled_dir=ws_ext["pooled_dir"],
                    out_root=ws_ext["out_root"], smoke=True, fields_mod=f_e, pooled_mod=p_e,
                    multimodal_mod=m_e, code_files=ws_ext["code_files"],
                    physical_fields_path=ws_ext["physical_fields_path"],
                    physical_fields_mod=pf_e, physical_mod=pm_e,
                )

            self.assertEqual(meta_base["prediction_rows"], 180)
            self.assertEqual(meta_ext["prediction_rows"], 312)
            self.assertEqual(tuple(meta_base["variants"]), mm_train.VARIANTS)
            self.assertEqual(tuple(meta_ext["variants"]), all_variants)
            self.assertEqual(
                set(meta_base["code_sha256"].keys()), set(mm_train.EXPECTED_CODE_BASENAMES)
            )
            self.assertEqual(
                set(meta_ext["code_sha256"].keys()),
                set(mm_train.EXPECTED_CODE_BASENAMES + mm_train.PHYSICAL_CODE_BASENAMES),
            )
            self.assertNotIn("physical_fields_sha256", meta_base)
            self.assertEqual(
                meta_ext["physical_fields_sha256"], _sha256_file(ws_ext["physical_fields_path"])
            )

            variant_lines = [l for l in ext_buf.getvalue().splitlines() if l.startswith("variant=")]
            self.assertEqual(len(variant_lines), 25)
            for line in variant_lines:
                self.assertIn("elapsed_s=", line)

            pay_base = torch.load(
                str(ws_base["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            ext_dir = ws_ext["out_root"] / "smoke" / "Y2000-S42-A101"
            pay_ext = torch.load(str(ext_dir / "adapters.pt"), map_location="cpu", weights_only=True)
            for variant in all_variants:
                keys = list(pay_ext["adapters"][variant].keys())
                self.assertTrue(all(isinstance(k, int) and not isinstance(k, bool) for k in keys))
                self.assertEqual(set(keys), {2})
            for variant in mm_train.VARIANTS:
                self.assertEqual(
                    meta_base["train_losses"][variant], meta_ext["train_losses"][variant]
                )
                for key in pay_base["adapters"][variant][2]:
                    self.assertTrue(
                        torch.equal(
                            pay_base["adapters"][variant][2][key],
                            pay_ext["adapters"][variant][2][key],
                        )
                    )

            with (ext_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as handle:
                smoke_rows = list(csv.reader(handle))[1:]
            self.assertEqual(len(smoke_rows), 312)

            # Full 120-step extended run -> 912 rows and exact int keys {20, 60, 120}.
            ws_full = _build_mock_workspace(root / "ext_full", ocean_seed=42, include_physical=True)
            f_f, p_f, m_f = _make_mock_modules(fields_data, aux_data, backbone_seed=42)
            pf_f, pm_f = _make_mock_physical_modules(phys_data)
            with contextlib.redirect_stdout(io.StringIO()):
                meta_full = mm_train.run_task(
                    task_id=0, fields_path=ws_full["fields_path"], pooled_dir=ws_full["pooled_dir"],
                    out_root=ws_full["out_root"], smoke=False, fields_mod=f_f, pooled_mod=p_f,
                    multimodal_mod=m_f, code_files=ws_full["code_files"],
                    physical_fields_path=ws_full["physical_fields_path"],
                    physical_fields_mod=pf_f, physical_mod=pm_f,
                )
            self.assertEqual(meta_full["prediction_rows"], 912)
            full_dir = ws_full["out_root"] / "Y2000-S42-A101"
            pay_full = torch.load(str(full_dir / "adapters.pt"), map_location="cpu", weights_only=True)
            for variant in all_variants:
                keys = list(pay_full["adapters"][variant].keys())
                self.assertTrue(all(isinstance(k, int) and not isinstance(k, bool) for k in keys))
                self.assertEqual(set(keys), {20, 60, 120})
                s20, s60, s120 = (pay_full["adapters"][variant][s] for s in (20, 60, 120))
                self.assertFalse(torch.equal(s20["out_proj.weight"], s60["out_proj.weight"]))
                self.assertFalse(torch.equal(s60["out_proj.weight"], s120["out_proj.weight"]))

            with (full_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as handle:
                full_rows = list(csv.reader(handle))[1:]
            self.assertEqual(len(full_rows), 912)

            # Independent replay verification at primary step 60.
            model = p_f.load_frozen(ws_full["pooled_dir"] / "S42", expected_seed=42)
            te_idx = np.arange(192, 204, dtype=np.int64)
            z_te = model.tokens(
                torch.from_numpy(fields_data["ocean"][te_idx]),
                torch.from_numpy(fields_data["month"][te_idx]),
            )
            with torch.no_grad():
                for variant in ("both", "wind_shift"):
                    ad = pm_f.PhysicalAdapter(variant, init_seed=101)
                    ad.load_state_dict(pay_full["adapters"][variant][60], strict=True)
                    ad.eval()
                    pred_exp = model.decode(
                        ad(
                            z_te,
                            torch.from_numpy(aux_data["slp"][te_idx]),
                            torch.from_numpy(aux_data["olr"][te_idx]),
                            torch.from_numpy(aux_data["olr5"][te_idx]),
                            torch.from_numpy(aux_data["soi"][te_idx]),
                            pay_full["scale"],
                            torch.from_numpy(phys_data["wind"][te_idx]),
                            torch.from_numpy(phys_data["days"][te_idx]),
                            torch.from_numpy(phys_data["salt"][te_idx]),
                        )
                    ).tolist()
                    pred_csv = [float(r[7]) for r in full_rows if r[4] == variant and r[5] == "60"]
                    np.testing.assert_allclose(pred_csv, pred_exp, rtol=2e-9, atol=1e-12)

    def test_physical_shifts_and_calendar_preservation(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=59)
        phys_data = _make_synthetic_physical_data(seed=103)
        base_tr: Dict[str, Tuple[Any, ...]] = {}
        base_ev: Dict[str, Tuple[Any, ...]] = {}
        phys_tr: Dict[str, Tuple[Any, ...]] = {}
        phys_ev: Dict[str, Tuple[Any, ...]] = {}

        with tempfile.TemporaryDirectory() as tmp:
            ws = _build_mock_workspace(Path(tmp), ocean_seed=42, include_physical=True)
            adapters_path = ws["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"

            def spy_base(
                variant: str, z: Any, slp: Any, olr: Any, olr5: Any, soi: Any,
                _scale: Any, training: bool,
            ) -> None:
                snap = tuple(t.detach().cpu().clone() for t in (z, slp, olr, olr5, soi))
                if not adapters_path.exists() and training and variant not in base_tr:
                    base_tr[variant] = snap
                elif adapters_path.exists() and not training and variant not in base_ev:
                    base_ev[variant] = snap

            def spy_phys(
                variant: str, z: Any, slp: Any, olr: Any, olr5: Any, soi: Any,
                _scale: Any, wind: Any, days: Any, salt: Any, training: bool,
            ) -> None:
                snap = tuple(
                    t.detach().cpu().clone() for t in (z, slp, olr, olr5, soi, wind, days, salt)
                )
                if not adapters_path.exists() and training and variant not in phys_tr:
                    phys_tr[variant] = snap
                elif adapters_path.exists() and not training and variant not in phys_ev:
                    phys_ev[variant] = snap

            f_m, p_m, m_m = _make_mock_modules(
                fields_data, aux_data, backbone_seed=42, adapter_hook=spy_base
            )
            pf_m, pm_m = _make_mock_physical_modules(phys_data, phys_adapter_hook=spy_phys)
            with contextlib.redirect_stdout(io.StringIO()):
                mm_train.run_task(
                    task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"], smoke=True, fields_mod=f_m, pooled_mod=p_m,
                    multimodal_mod=m_m, code_files=ws["code_files"],
                    physical_fields_path=ws["physical_fields_path"],
                    physical_fields_mod=pf_m, physical_mod=pm_m,
                )

            tr_idx = np.arange(0, 180, dtype=np.int64)
            te_idx = np.arange(192, 204, dtype=np.int64)
            aux_tr = tuple(torch.from_numpy(aux_data[k][tr_idx]) for k in ("slp", "olr", "olr5", "soi"))
            aux_tr_roll = tuple(torch.roll(t, shifts=12, dims=0) for t in aux_tr)
            aux_te = tuple(torch.from_numpy(aux_data[k][te_idx]) for k in ("slp", "olr", "olr5", "soi"))
            w_tr = torch.from_numpy(phys_data["wind"][tr_idx])
            d_tr = torch.from_numpy(phys_data["days"][tr_idx])
            s_tr = torch.from_numpy(phys_data["salt"][tr_idx])
            w_tr_r = torch.roll(w_tr, shifts=12, dims=0)
            d_tr_r = torch.roll(d_tr, shifts=12, dims=0)
            s_tr_r = torch.roll(s_tr, shifts=12, dims=0)
            w_te = torch.from_numpy(phys_data["wind"][te_idx])
            d_te = torch.from_numpy(phys_data["days"][te_idx])
            s_te = torch.from_numpy(phys_data["salt"][te_idx])

            base_z = base_tr["ocean"][0]
            # Base shift rolls ONLY base aux.
            for got, exp in zip(base_tr["shift"][1:], aux_tr_roll):
                self.assertTrue(torch.equal(got, exp))
            self.assertTrue(torch.equal(base_tr["shift"][0], base_z))
            for got, exp in zip(base_ev["shift"][1:], aux_te):
                self.assertTrue(torch.equal(got, exp))

            expected_phys = {
                "wind_shift": (w_tr_r, d_tr_r, s_tr),
                "salt_shift": (w_tr, d_tr, s_tr_r),
                "both_shift": (w_tr_r, d_tr_r, s_tr_r),
                "both": (w_tr, d_tr, s_tr),
            }
            for variant, (ew, ed, es) in expected_phys.items():
                self.assertTrue(torch.equal(phys_tr[variant][0], base_z))
                for got, exp in zip(phys_tr[variant][1:5], aux_tr):
                    self.assertTrue(torch.equal(got, exp))
                self.assertTrue(torch.equal(phys_tr[variant][5], ew))
                self.assertTrue(torch.equal(phys_tr[variant][6], ed))
                self.assertTrue(torch.equal(phys_tr[variant][7], es))
                # At test time, NO variant is shifted.
                for got, exp in zip(phys_ev[variant][1:5], aux_te):
                    self.assertTrue(torch.equal(got, exp))
                self.assertTrue(torch.equal(phys_ev[variant][5], w_te))
                self.assertTrue(torch.equal(phys_ev[variant][6], d_te))
                self.assertTrue(torch.equal(phys_ev[variant][7], s_te))

            # Verify leap-year padding follows rolled days.
            self.assertFalse(torch.equal(d_tr, d_tr_r))
            pad_mask_r = np.arange(31, dtype=np.int64)[None, None, :] >= d_tr_r.numpy()[:, :, None]
            self.assertTrue(bool(np.all(w_tr_r.numpy()[pad_mask_r] == 0.0)))

    def test_wind_shuffled_cross_row_alignment_padding_and_precomputed(self) -> None:
        fields_data, aux_data = _make_synthetic_data(seed=61)
        phys_data = _make_synthetic_physical_data(seed=107)
        shuf_tr_steps: List[Any] = []
        daily_tr: List[Any] = []
        shuf_ev: List[Any] = []
        daily_ev: List[Any] = []

        with tempfile.TemporaryDirectory() as tmp:
            ws = _build_mock_workspace(Path(tmp), ocean_seed=42, include_physical=True)
            adapters_path = ws["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"

            def spy_phys(
                variant: str, _z: Any, _slp: Any, _olr: Any, _olr5: Any, _soi: Any,
                _scale: Any, wind: Any, _days: Any, _salt: Any, training: bool,
            ) -> None:
                snap = wind.detach().cpu().clone()
                if variant == "wind_shuffled":
                    if training and not adapters_path.exists():
                        shuf_tr_steps.append(snap)
                    elif not training and adapters_path.exists():
                        shuf_ev.append(snap)
                elif variant == "wind_daily":
                    if training and not adapters_path.exists():
                        daily_tr.append(snap)
                    elif not training and adapters_path.exists():
                        daily_ev.append(snap)

            f_m, p_m, m_m = _make_mock_modules(fields_data, aux_data, backbone_seed=42)
            pf_m, pm_m = _make_mock_physical_modules(phys_data, phys_adapter_hook=spy_phys)
            with contextlib.redirect_stdout(io.StringIO()):
                mm_train.run_task(
                    task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                    out_root=ws["out_root"], smoke=True, fields_mod=f_m, pooled_mod=p_m,
                    multimodal_mod=m_m, code_files=ws["code_files"],
                    physical_fields_path=ws["physical_fields_path"],
                    physical_fields_mod=pf_m, physical_mod=pm_m,
                )

            self.assertEqual(len(shuf_tr_steps), 2)
            self.assertTrue(torch.equal(shuf_tr_steps[0], shuf_tr_steps[1]))
            self.assertFalse(torch.equal(shuf_tr_steps[0], daily_tr[0]))
            self.assertFalse(torch.equal(shuf_ev[0], daily_ev[0]))

            tr_idx = np.arange(0, 180, dtype=np.int64)
            te_idx = np.arange(192, 204, dtype=np.int64)
            for label, got_t, indices in (
                ("train", shuf_tr_steps[0], tr_idx),
                ("test", shuf_ev[0], te_idx),
            ):
                got = got_t.numpy()
                raw_w = phys_data["wind"][indices]
                raw_d = phys_data["days"][indices]
                # Cross-row overlap equality for same calendar month: (0, 2) == (1, 1) == (2, 0).
                np.testing.assert_array_equal(got[0, 2], got[1, 1])
                np.testing.assert_array_equal(got[1, 1], got[2, 0])
                # Verify exact permutation shared across all 8 bands and strict 0.0 tail padding.
                for local_i, global_i in enumerate(indices[:5]):
                    for slot_j in range(3):
                        n_valid = int(raw_d[local_i, slot_j])
                        perm = np.random.RandomState(
                            mm_train.WIND_SHUFFLE_SEED_BASE + int(global_i) + slot_j
                        ).permutation(n_valid)
                        np.testing.assert_array_equal(
                            got[local_i, slot_j, :n_valid, :],
                            raw_w[local_i, slot_j, perm, :],
                        )
                        if n_valid < 31:
                            self.assertTrue(
                                bool(np.all(got[local_i, slot_j, n_valid:, :] == 0.0)),
                                msg=f"{label} non-zero tail at ({local_i}, {slot_j})",
                            )

    def test_physical_temporal_isolation_and_micro_batch(self) -> None:
        fields_a, aux_a = _make_synthetic_data(seed=67)
        phys_a = _make_synthetic_physical_data(seed=109)
        pre_save_rows: List[int] = []
        post_save_rows: List[int] = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_a = _build_mock_workspace(root / "iso_a", ocean_seed=42, include_physical=True)
            adapters_path_a = ws_a["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"

            def spy_tokens(x: Any, _m: Any) -> None:
                row_ids = [int(round(float(v))) for v in x[:, 0, 0, 0, 0].tolist()]
                (post_save_rows if adapters_path_a.exists() else pre_save_rows).extend(row_ids)

            f_a, p_a, m_a = _make_mock_modules(
                fields_a, aux_a, backbone_seed=42, tokens_hook=spy_tokens
            )
            pf_a, pm_a = _make_mock_physical_modules(phys_a)
            with contextlib.redirect_stdout(io.StringIO()):
                meta_a = mm_train.run_task(
                    task_id=0, fields_path=ws_a["fields_path"], pooled_dir=ws_a["pooled_dir"],
                    out_root=ws_a["out_root"], smoke=True, micro_batch_size=0,
                    fields_mod=f_a, pooled_mod=p_a, multimodal_mod=m_a,
                    code_files=ws_a["code_files"],
                    physical_fields_path=ws_a["physical_fields_path"],
                    physical_fields_mod=pf_a, physical_mod=pm_a,
                )
            self.assertEqual(sorted(pre_save_rows), list(range(0, 180)))
            self.assertEqual(sorted(post_save_rows), list(range(192, 204)))

            # Perturb all test values (preserving valid zero-padding on wind tail).
            fields_b = {k: v.copy() for k, v in fields_a.items()}
            aux_b = {k: v.copy() for k, v in aux_a.items()}
            phys_b = {k: v.copy() for k, v in phys_a.items()}
            te_slice = slice(192, 204)
            fields_b["ocean"][te_slice] += np.float32(1000.0)
            fields_b["truth"][te_slice] += np.float32(500.0)
            for key in aux_b:
                aux_b[key][te_slice] += np.float32(250.0)
            valid_mask = (
                np.arange(31, dtype=np.int64)[None, None, :]
                < phys_b["days"][te_slice, :, None]
            )
            phys_b["wind"][te_slice][valid_mask] += np.float32(50.0)
            phys_b["salt"][te_slice] += np.float32(75.0)

            ws_b = _build_mock_workspace(root / "iso_b", ocean_seed=42, include_physical=True)
            f_b, p_b, m_b = _make_mock_modules(fields_b, aux_b, backbone_seed=42)
            pf_b, pm_b = _make_mock_physical_modules(phys_b)
            with contextlib.redirect_stdout(io.StringIO()):
                meta_b = mm_train.run_task(
                    task_id=0, fields_path=ws_b["fields_path"], pooled_dir=ws_b["pooled_dir"],
                    out_root=ws_b["out_root"], smoke=True, micro_batch_size=0,
                    fields_mod=f_b, pooled_mod=p_b, multimodal_mod=m_b,
                    code_files=ws_b["code_files"],
                    physical_fields_path=ws_b["physical_fields_path"],
                    physical_fields_mod=pf_b, physical_mod=pm_b,
                )

            pay_a = torch.load(str(adapters_path_a), map_location="cpu", weights_only=True)
            pay_b = torch.load(
                str(ws_b["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            all_variants = mm_train.VARIANTS + mm_train.PHYSICAL_VARIANTS
            self.assertEqual(meta_a["train_losses"], meta_b["train_losses"])
            self.assertTrue(torch.equal(pay_a["scale"], pay_b["scale"]))
            for variant in all_variants:
                for key in pay_a["adapters"][variant][2]:
                    self.assertTrue(
                        torch.equal(
                            pay_a["adapters"][variant][2][key],
                            pay_b["adapters"][variant][2][key],
                        )
                    )

            # Micro-batch equivalence across all 25 variants.
            ws_mb = _build_mock_workspace(root / "mb", ocean_seed=42, include_physical=True)
            f_mb, p_mb, m_mb = _make_mock_modules(fields_a, aux_a, backbone_seed=42)
            pf_mb, pm_mb = _make_mock_physical_modules(phys_a)
            with contextlib.redirect_stdout(io.StringIO()):
                meta_mb = mm_train.run_task(
                    task_id=0, fields_path=ws_mb["fields_path"], pooled_dir=ws_mb["pooled_dir"],
                    out_root=ws_mb["out_root"], smoke=True, micro_batch_size=16,
                    fields_mod=f_mb, pooled_mod=p_mb, multimodal_mod=m_mb,
                    code_files=ws_mb["code_files"],
                    physical_fields_path=ws_mb["physical_fields_path"],
                    physical_fields_mod=pf_mb, physical_mod=pm_mb,
                )
            pay_mb = torch.load(
                str(ws_mb["out_root"] / "smoke" / "Y2000-S42-A101" / "adapters.pt"),
                map_location="cpu", weights_only=True,
            )
            for variant in all_variants:
                self.assertAlmostEqual(
                    meta_a["train_losses"][variant]["2"],
                    meta_mb["train_losses"][variant]["2"],
                    delta=1e-5,
                )
                for key in pay_a["adapters"][variant][2]:
                    torch.testing.assert_close(
                        pay_a["adapters"][variant][2][key],
                        pay_mb["adapters"][variant][2][key],
                        atol=1e-5, rtol=1e-4,
                    )

    def test_physical_invalid_interfaces_write_failed_json(self) -> None:
        base_fields, base_aux = _make_synthetic_data(seed=71)
        base_phys = _make_synthetic_physical_data(seed=113)

        def run_phys_case(
            name: str,
            fold_mutator: Optional[Callable[[Dict[str, Any]], None]] = None,
            bad_physical_variants: Optional[Tuple[str, ...]] = None,
            omit_physical_code_files: Tuple[str, ...] = (),
        ) -> None:
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmp:
                    ws = _build_mock_workspace(
                        Path(tmp), include_physical=True,
                        omit_physical_code_files=omit_physical_code_files,
                    )
                    phys_use = {k: v.copy() for k, v in base_phys.items()}
                    f_m, p_m, m_m = _make_mock_modules(base_fields, base_aux, backbone_seed=42)
                    pf_m, pm_m = _make_mock_physical_modules(
                        phys_use, bad_physical_variants=bad_physical_variants
                    )
                    if fold_mutator is not None:
                        orig_make = pf_m.make_physical_fold

                        def wrapped(pf_in: Any, test_year: int) -> Dict[str, Any]:
                            fold = orig_make(pf_in, test_year)
                            fold_mutator(fold)
                            return fold

                        pf_m.make_physical_fold = wrapped

                    with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
                        mm_train.run_task(
                            task_id=0, fields_path=ws["fields_path"], pooled_dir=ws["pooled_dir"],
                            out_root=ws["out_root"], smoke=True, fields_mod=f_m, pooled_mod=p_m,
                            multimodal_mod=m_m, code_files=ws["code_files"],
                            physical_fields_path=ws["physical_fields_path"],
                            physical_fields_mod=pf_m, physical_mod=pm_m,
                        )
                    task_dir = ws["out_root"] / "smoke" / "Y2000-S42-A101"
                    failed_path = task_dir / "failed.json"
                    self.assertTrue(failed_path.is_file())
                    self.assertFalse((task_dir / "run.json").exists())
                    self.assertEqual(
                        json.loads(failed_path.read_text(encoding="utf-8"))["status"], "failed"
                    )

        run_phys_case("bad_physical_variants", bad_physical_variants=("wind_month", "wind_daily"))
        run_phys_case(
            "phys_train_idx_mismatch",
            fold_mutator=lambda f: f.__setitem__("train", np.arange(0, 179, dtype=np.int64)),
        )
        run_phys_case(
            "phys_test_idx_mismatch",
            fold_mutator=lambda f: f.__setitem__("test", np.arange(191, 203, dtype=np.int64)),
        )
        run_phys_case(
            "phys_wind_bad_shape",
            fold_mutator=lambda f: f.__setitem__("wind", f["wind"][:, :, :30, :]),
        )
        run_phys_case(
            "phys_wind_bad_dtype",
            fold_mutator=lambda f: f.__setitem__("wind", f["wind"].astype(np.float64)),
        )

        def _nan_wind(f: Dict[str, Any]) -> None:
            f["wind"][0, 0, 0, 0] = np.nan

        run_phys_case("phys_wind_nan", fold_mutator=_nan_wind)
        run_phys_case(
            "phys_days_bad_shape",
            fold_mutator=lambda f: f.__setitem__("days", f["days"][:, :2]),
        )

        def _bad_leap_day(f: Dict[str, Any]) -> None:
            f["days"][10, 0] = 28  # 1984-02 is a leap month (29 days)

        run_phys_case("phys_days_wrong_leap_year", fold_mutator=_bad_leap_day)

        def _nonzero_tail(f: Dict[str, Any]) -> None:
            f["wind"][0, 0, 30, 0] = np.float32(1.0)  # 1983-04 has 30 days

        run_phys_case("phys_wind_nonzero_tail_padding", fold_mutator=_nonzero_tail)
        run_phys_case(
            "phys_salt_bad_shape",
            fold_mutator=lambda f: f.__setitem__("salt", f["salt"][:, :, :1, :, :]),
        )
        run_phys_case(
            "phys_salt_bad_dtype",
            fold_mutator=lambda f: f.__setitem__("salt", f["salt"].astype(np.float64)),
        )

        def _nan_salt(f: Dict[str, Any]) -> None:
            f["salt"][0, 0, 0, 0, 0] = np.nan

        run_phys_case("phys_salt_nan", fold_mutator=_nan_salt)
        run_phys_case("phys_missing_code_file", omit_physical_code_files=("physical.py",))


if __name__ == "__main__":
    unittest.main()
