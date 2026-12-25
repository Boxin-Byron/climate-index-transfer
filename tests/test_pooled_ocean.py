"""Unit and integration tests for scripts.pooled_ocean.

CI safety:
- ``scripts/pooled_ocean.py`` is always parsed with ``ast.parse`` at import time
  so syntax errors can never be masked by skips.
- Missing ``numpy`` or ``torch`` skips the module cleanly (catching only exact
  ``ModuleNotFoundError.name`` matches).
- Missing ``scipy`` skips only tests that synthesize NetCDF3 fixtures.
"""

import ast
import builtins
import contextlib
import getpass
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
POOLED_SCRIPT = REPO_ROOT / "scripts" / "pooled_ocean.py"

# Always verify syntax before any optional dependency checks.
ast.parse(POOLED_SCRIPT.read_text(encoding="utf-8"), filename=str(POOLED_SCRIPT))

for _mod_name in ("numpy", "torch"):
    try:
        __import__(_mod_name)
    except ModuleNotFoundError as _exc:
        if _exc.name == _mod_name:
            raise unittest.SkipTest(f"{_mod_name} is required for test_pooled_ocean")
        raise

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.factorial import SeasonalForecaster, count_parameters  # noqa: E402
from scripts import pooled_ocean as po  # noqa: E402
from scripts import train_grid as grid  # noqa: E402
from scripts.pooled_ocean import PooledOcean, load_frozen  # noqa: E402

try:
    from scipy.io import netcdf_file as _netcdf_file

    HAS_SCIPY = True
except ModuleNotFoundError as _exc:
    if _exc.name == "scipy" or (_exc.name and _exc.name.startswith("scipy.")):
        _netcdf_file = None
        HAS_SCIPY = False
    else:
        raise


def _write_netcdf_source(
    data_dir: Path,
    source: str,
    n_rows: int,
    inputs: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Create tiny valid NetCDF3 input and label files matching train_grid layout."""
    lay = grid.SOURCES[source]
    input_path = data_dir / lay["input"]
    label_path = data_dir / lay["label"]

    with _netcdf_file(str(input_path), "w") as ds:
        ds.createDimension("time", n_rows)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)

        lev_var = ds.createVariable("lev", "i", ("lev",))
        lev_var[:] = np.arange(1, 37, dtype=np.int32)
        lat_var = ds.createVariable("lat", "i", ("lat",))
        lat_var[:] = np.arange(-55, 61, 5, dtype=np.int32)
        lon_var = ds.createVariable("lon", "i", ("lon",))
        lon_var[:] = np.arange(0, 360, 5, dtype=np.int32)

        for c_idx, ch_name in enumerate(lay["channels"]):
            var = ds.createVariable(ch_name, "f", ("time", "lev", "lat", "lon"))
            var[:] = inputs[:, :, c_idx, :, :].astype(np.float32)

    with _netcdf_file(str(label_path), "w") as ds:
        ds.createDimension("time", n_rows)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)

        lev_var = ds.createVariable("lev", "i", ("lev",))
        lev_var[:] = np.arange(1, 13, dtype=np.int32)
        pr_var = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
        pr_var[:] = labels.astype(np.float32).reshape(n_rows, 12, 1, 1)


def _populate_synthetic_pair(
    data_dir: Path,
    cmip_rows: int = 12,
    cmip_segment: int = 6,
    soda_rows: int = 10,
    soda_segment: int = 10,
    seed: int = 123,
):
    """Populate CMIP5 + SODA NetCDF3 fixtures and return patched SOURCES dict."""
    rng = np.random.default_rng(seed)
    cmip_x = rng.normal(0.0, 0.5, size=(cmip_rows, 36, 2, 24, 72)).astype(np.float32)
    cmip_y = rng.normal(0.0, 0.5, size=(cmip_rows, 12)).astype(np.float32)
    soda_x = rng.normal(0.0, 0.5, size=(soda_rows, 36, 2, 24, 72)).astype(np.float32)
    soda_y = rng.normal(0.0, 0.5, size=(soda_rows, 12)).astype(np.float32)

    _write_netcdf_source(data_dir, "CMIP5", cmip_rows, cmip_x, cmip_y)
    _write_netcdf_source(data_dir, "SODA", soda_rows, soda_x, soda_y)

    patched = {
        "CMIP5": {**grid.SOURCES["CMIP5"], "rows": cmip_rows, "segment": cmip_segment},
        "SODA": {**grid.SOURCES["SODA"], "rows": soda_rows, "segment": soda_segment},
        "GODAS": dict(grid.SOURCES["GODAS"]),
    }
    return patched


def _norm_path(path_obj) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path_obj)))


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iter_json_strings(obj):
    """Yield every string value recursively from parsed JSON."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str):
                yield key
            yield from _iter_json_strings(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_json_strings(item)


def _safe_getuser() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return ""


class TestCalendarAndValidation(unittest.TestCase):
    """Calendar encoding, dual-mode import, sanitization, and input checks."""

    def test_shared_module_identity_and_dual_mode_execution(self) -> None:
        self.assertIs(po.grid, grid)
        self.assertIs(po.grid, sys.modules["scripts.train_grid"])
        self.assertIs(po.djf, grid.djf)
        self.assertIs(PooledOcean, po.PooledOcean)
        self.assertIs(load_frozen, po.load_frozen)

        # Load script by file path to simulate direct script invocation.
        spec = importlib.util.spec_from_file_location(
            "pooled_ocean_script_alias", str(POOLED_SCRIPT)
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        alias_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(alias_mod)
        self.assertIs(alias_mod.grid, sys.modules["scripts.train_grid"])
        self.assertIs(alias_mod.djf, po.grid.djf)

        # Run as __main__ with --help in-process.
        buf = io.StringIO()
        with patch.object(sys, "argv", [str(POOLED_SCRIPT), "--help"]):
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(str(POOLED_SCRIPT), run_name="__main__")
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        for flag in ("--seed", "--data", "--out", "--threads", "--smoke"):
            self.assertIn(flag, help_text)

    def test_calendar_exact_values_and_circular_wrap(self) -> None:
        months = torch.arange(1, 13, dtype=torch.long)
        feats = po.calendar_features(months)
        self.assertEqual(tuple(feats.shape), (12, 2))
        self.assertEqual(feats.dtype, torch.float32)

        for idx in range(12):
            expected_angle = idx * (2.0 * math.pi / 12.0)
            self.assertAlmostEqual(
                float(feats[idx, 0]), math.sin(expected_angle), places=6
            )
            self.assertAlmostEqual(
                float(feats[idx, 1]), math.cos(expected_angle), places=6
            )

        dist_12_1 = torch.linalg.norm(feats[11] - feats[0]).item()
        dist_1_2 = torch.linalg.norm(feats[0] - feats[1]).item()
        dist_1_7 = torch.linalg.norm(feats[0] - feats[6]).item()
        self.assertAlmostEqual(dist_12_1, dist_1_2, places=6)
        self.assertLess(dist_12_1, dist_1_7)

    def test_calendar_broadcasts_identically_across_three_steps(self) -> None:
        torch.manual_seed(42)
        model = PooledOcean()
        x = torch.randn(3, 3, 2, 24, 72)
        m1 = torch.tensor([1, 6, 12], dtype=torch.long)
        m2 = torch.tensor([4, 9, 1], dtype=torch.long)

        diff = model.tokens(x, m1) - model.tokens(x, m2)
        expected = model.calendar(
            po.calendar_features(m1) - po.calendar_features(m2)
        )
        for t in range(3):
            self.assertTrue(torch.allclose(diff[:, t, :], expected, atol=1e-6))

    def test_invalid_months_shapes_and_helpers_rejected(self) -> None:
        model = PooledOcean()
        x = torch.randn(2, 3, 2, 24, 72)

        for bad_month in (
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([1, 13], dtype=torch.long),
            torch.tensor([-1, 5], dtype=torch.long),
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor(1, dtype=torch.long),
            torch.tensor([[1, 2]], dtype=torch.long),
            torch.tensor([1], dtype=torch.long),
        ):
            with self.subTest(bad_month=bad_month):
                with self.assertRaises(ValueError):
                    model.tokens(x, bad_month)

        with self.assertRaises(ValueError):
            model.tokens(
                torch.randn(2, 6, 2, 24, 72),
                torch.tensor([1, 2], dtype=torch.long),
            )
        with self.assertRaises(ValueError):
            model.tokens(x.to(torch.long), torch.tensor([1, 2], dtype=torch.long))
        with self.assertRaises(ValueError):
            model.decode(torch.randn(2, 4, 32))
        with self.assertRaises(ValueError):
            model.decode(torch.randn(2, 3, 16))
        with self.assertRaises(ValueError):
            model.decode(torch.randn(0, 3, 32))

        # Direct rejection of invalid source, seed, threads, and trailing newline SHA.
        with self.assertRaises(ValueError):
            po.load_pooled_source(Path("data"), source="GODAS", seed=42, smoke=False)
        for bad_seed in (True, 99):
            with self.assertRaises(ValueError):
                po.train_pooled(bad_seed, Path("data"), Path("out"), threads=1)
        for bad_threads in (0, -1, True):
            with self.assertRaises(ValueError):
                po.train_pooled(42, Path("data"), Path("out"), threads=bad_threads)
        self.assertFalse(po._is_valid_sha256_hex("a" * 64 + "\n"))
        self.assertTrue(po._is_valid_sha256_hex("a" * 64))

    def test_sanitize_error_message_edge_cases(self) -> None:
        exc = RuntimeError(
            "metadata check failed at //srv/share/f, {/tmp/secret}, ;/var/tmp/x"
        )
        sanitized = po._sanitize_error_message(exc, forbidden_paths=(Path("data"),))
        self.assertIn("metadata", sanitized)
        self.assertNotIn("//srv/share/f", sanitized)
        self.assertNotIn("/tmp/secret", sanitized)
        self.assertNotIn("/var/tmp/x", sanitized)


class TestPooledOceanModel(unittest.TestCase):
    """Core backbone structure, shapes, forward parity, and gradient flow."""

    def test_architecture_structure(self) -> None:
        model = PooledOcean()
        self.assertIsInstance(model.core, SeasonalForecaster)
        self.assertEqual(model.core.spatial, "fno")
        self.assertEqual(model.core.temporal, "transformer")
        self.assertEqual(model.core.months, 3)
        self.assertIsInstance(model.calendar, nn.Linear)
        self.assertIsNone(model.calendar.bias)
        self.assertEqual(model.calendar.in_features, 2)
        self.assertEqual(model.calendar.out_features, 32)
        self.assertEqual(
            count_parameters(model, real_equivalent=True),
            count_parameters(model.core, real_equivalent=True) + 64,
        )

    def test_shapes_and_forward_equals_decode_tokens(self) -> None:
        torch.manual_seed(42)
        model = PooledOcean()
        model.eval()
        for batch_size in (1, 4):
            x = torch.randn(batch_size, 3, 2, 24, 72)
            month = torch.randint(1, 13, (batch_size,), dtype=torch.long)
            z = model.tokens(x, month)
            out_decode = model.decode(z)
            out_fwd = model(x, month)
            self.assertEqual(tuple(z.shape), (batch_size, 3, 32))
            self.assertEqual(tuple(out_decode.shape), (batch_size,))
            self.assertEqual(tuple(out_fwd.shape), (batch_size,))
            self.assertTrue(torch.allclose(out_fwd, out_decode, atol=1e-6))

    def test_train_mode_gradients_reach_all_submodules_and_input(self) -> None:
        torch.manual_seed(42)
        model = PooledOcean()
        model.train()
        x = torch.randn(2, 3, 2, 24, 72, requires_grad=True)
        month = torch.tensor([3, 10], dtype=torch.long)
        loss = model(x, month).pow(2).mean()
        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, module in (
            ("encoder", model.core.encoder),
            ("calendar", model.calendar),
            ("temporal", model.core.temporal_module),
            ("head", model.core.head),
        ):
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(any(g is not None for g in grads), f"No grad in {name}")
            for g in grads:
                if g is not None:
                    view = torch.view_as_real(g) if g.is_complex() else g
                    self.assertTrue(
                        torch.isfinite(view).all(), f"Non-finite grad in {name}"
                    )

    def test_frozen_decode_backprops_to_adapter_only(self) -> None:
        torch.manual_seed(42)
        model = PooledOcean()
        model.eval()
        model.requires_grad_(False)

        base_z = torch.randn(3, 3, 32)
        adapter = nn.Linear(32, 32)
        z_in = base_z + adapter(base_z)
        loss = model.decode(z_in).pow(2).mean()
        loss.backward()

        self.assertIsNotNone(adapter.weight.grad)
        self.assertTrue(torch.isfinite(adapter.weight.grad).all())
        self.assertGreater(float(adapter.weight.grad.abs().sum().item()), 0.0)
        for param in model.parameters():
            self.assertFalse(param.requires_grad)
            self.assertIsNone(param.grad)

        z_leaf = base_z.clone().requires_grad_(True)
        loss_leaf = model.decode(z_leaf).sum()
        loss_leaf.backward()
        self.assertIsNotNone(z_leaf.grad)
        self.assertTrue(torch.isfinite(z_leaf.grad).all())


class TestCausalityAndGenerators(unittest.TestCase):
    """Lead-7 task/window causality, epoch generator shuffling, and log format."""

    def test_all_twelve_months_lead7_roundtrip_and_causal(self) -> None:
        for seed in po.SEEDS:
            for month in po.START_MONTHS:
                task_id = grid.encode_task(po.LEAD, month, seed)
                task = grid.decode_task(task_id)
                self.assertIsInstance(task, grid.GridTask)
                self.assertEqual((task.lead, task.month, task.seed), (7, month, seed))
                spec = grid.window_spec(po.LEAD, month)
                self.assertFalse(spec["cross_year"])
                self.assertGreater(spec["target_first_index"], spec["last_input_index"])
                self.assertEqual(
                    (spec["target_first_index"] + 1) - spec["last_input_index"], 7
                )

    def test_fit_stage_single_generator_independent_seeds_and_stdout(self) -> None:
        torch.manual_seed(42)
        model = PooledOcean()
        x = torch.randn(16, 3, 2, 24, 72)
        y = torch.randn(16)
        month = torch.tensor([(i % 12) + 1 for i in range(16)], dtype=torch.long)

        real_randperm = torch.randperm

        def capture_orders(order_seed: int, epochs: int):
            recorded = []
            stdout_buf = io.StringIO()

            def spy(n, *args, **kwargs):
                out = real_randperm(n, *args, **kwargs)
                recorded.append(out.clone())
                return out

            with patch.object(torch, "randperm", side_effect=spy):
                with contextlib.redirect_stdout(stdout_buf):
                    po.fit_stage(
                        model=model,
                        x=x,
                        y=y,
                        month=month,
                        stage_name="pre",
                        epochs=epochs,
                        lr=1e-4,
                        batch_size=8,
                        order_seed=order_seed,
                    )
            return recorded, stdout_buf.getvalue().strip().splitlines()

        orders_pre, lines_pre = capture_orders(42, 3)
        self.assertEqual(len(orders_pre), 3)
        self.assertEqual(len(lines_pre), 3)
        for ep, line in enumerate(lines_pre, start=1):
            self.assertRegex(
                line,
                rf"^pre {ep}/3 n=16 mse=\d+\.\d{{6}} seconds=\d+\.\d{{2}}$",
            )

        self.assertFalse(torch.equal(orders_pre[0], orders_pre[1]))
        self.assertFalse(torch.equal(orders_pre[1], orders_pre[2]))

        ref_gen = torch.Generator().manual_seed(42)
        for epoch_order in orders_pre:
            self.assertTrue(
                torch.equal(epoch_order, real_randperm(16, generator=ref_gen))
            )

        orders_post, _ = capture_orders(43, 3)
        self.assertEqual(len(orders_post), 3)
        self.assertFalse(torch.equal(orders_pre[0], orders_post[0]))


@unittest.skipIf(not HAS_SCIPY, "scipy required for NetCDF fixture tests")
class TestNetCDFIntegration(unittest.TestCase):
    """Cross-member isolation, strict two-source I/O, determinism, and load_frozen."""

    def test_cross_member_sentinel_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            n_rows = 4
            segment = 2
            inputs = np.zeros((n_rows, 36, 2, 24, 72), dtype=np.float32)
            labels = np.zeros((n_rows, 12), dtype=np.float32)
            for row in range(n_rows):
                member = row // segment
                local_row = row % segment
                for t in range(36):
                    for ch in range(2):
                        inputs[row, t, ch, :, :] = (
                            member * 10.0 + local_row * 1.0 + t * 0.01 + ch * 0.001
                        )
                for col in range(12):
                    labels[row, col] = -(member * 10.0 + local_row * 1.0 + col * 0.05)

            _write_netcdf_source(data_dir, "CMIP5", n_rows, inputs, labels)
            patched = {
                "CMIP5": {**grid.SOURCES["CMIP5"], "rows": n_rows, "segment": segment},
                "SODA": dict(grid.SOURCES["SODA"]),
                "GODAS": dict(grid.SOURCES["GODAS"]),
            }
            with patch.dict(grid.SOURCES, patched):
                x_all, y_all, m_all, total_n, per_month = po.load_pooled_source(
                    data_dir, "CMIP5", seed=42, smoke=False
                )

            self.assertEqual(total_n, 48)
            self.assertEqual(per_month, 4)
            counts = torch.bincount(m_all, minlength=13)
            self.assertEqual(int(counts[0]), 0)
            for m in range(1, 13):
                self.assertEqual(int(counts[m]), 4)

            for idx in range(total_n):
                month = int(m_all[idx].item())
                spec = grid.window_spec(po.LEAD, month)
                t_start, t_end = spec["input_slice"]
                col = spec["label_column"]
                row = idx % n_rows
                member = row // segment
                local_row = row % segment
                expected_y = -(member * 10.0 + local_row * 1.0 + col * 0.05)
                self.assertAlmostEqual(float(y_all[idx].item()), expected_y, places=5)
                for step, rec_t in enumerate(range(t_start, t_end)):
                    for ch in range(2):
                        expected_x = (
                            member * 10.0 + local_row * 1.0 + rec_t * 0.01 + ch * 0.001
                        )
                        actual_slice = x_all[idx, step, ch]
                        self.assertTrue(
                            torch.allclose(
                                actual_slice,
                                torch.full((24, 72), expected_x, dtype=torch.float32),
                                atol=1e-5,
                            )
                        )

    def test_load_fit_sequence_orders_cmip5_before_soda(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "seq_out"
            data_dir.mkdir()
            patched = _populate_synthetic_pair(data_dir)
            events = []
            real_load = po.load_pooled_source
            real_fit = po.fit_stage

            def spy_load(d_dir, source, seed, smoke):
                events.append(("load", source))
                return real_load(d_dir, source, seed, smoke)

            def spy_fit(*args, **kwargs):
                stage = kwargs.get("stage_name") if "stage_name" in kwargs else args[4]
                events.append(("fit", stage))
                return real_fit(*args, **kwargs)

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(grid.SOURCES, patched))
                stack.enter_context(patch.object(po, "DEFAULT_PRE_EPOCHS", 1))
                stack.enter_context(patch.object(po, "DEFAULT_FT_EPOCHS", 1))
                stack.enter_context(
                    patch.object(po, "load_pooled_source", side_effect=spy_load)
                )
                stack.enter_context(
                    patch.object(po, "fit_stage", side_effect=spy_fit)
                )
                po.train_pooled(seed=42, data_dir=data_dir, out_dir=out_dir, threads=1)

            self.assertEqual(
                events,
                [("load", "CMIP5"), ("fit", "pre"), ("load", "SODA"), ("fit", "post")],
            )

    def test_strict_two_source_access_no_data_traversal_or_godas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "out"
            data_dir.mkdir()
            patched = _populate_synthetic_pair(data_dir)

            decoys = (
                grid.SOURCES["GODAS"]["input"],
                grid.SOURCES["GODAS"]["label"],
                grid.GODAS_LABEL_2MV,
                po.djf.ALTERNATE_GODAS_LABEL,
                "soi.nc",
                "olr_satellite.nc",
            )
            for decoy in decoys:
                (data_dir / decoy).write_bytes(b"CORRUPTED_DECOY_MUST_NOT_BE_READ")

            data_norm = _norm_path(data_dir)
            real_listdir = os.listdir
            real_scandir = os.scandir
            real_iterdir = Path.iterdir
            real_glob = Path.glob
            real_rglob = Path.rglob
            real_walk = os.walk
            real_open = builtins.open
            real_path_open = Path.open
            real_os_stat = os.stat
            real_path_stat = Path.stat
            real_open_nc = grid._open_nc
            real_sha = po._sha256_file
            hashed_paths = []

            def _reject_data_dir(target, label):
                if isinstance(target, (str, bytes, os.PathLike)):
                    decoded = os.fsdecode(target)
                    if _norm_path(decoded) == data_norm:
                        raise AssertionError(f"Forbidden {label} on data_dir")

            def _reject_decoy(target, label):
                if isinstance(target, (str, bytes, os.PathLike)):
                    name = os.path.basename(os.fsdecode(target))
                    if name in decoys:
                        raise AssertionError(f"Forbidden {label} on decoy {name}")

            def spy_listdir(path="."):
                _reject_data_dir(path, "os.listdir")
                return real_listdir(path)

            def spy_scandir(path="."):
                _reject_data_dir(path, "os.scandir")
                return real_scandir(path)

            def spy_iterdir(self):
                _reject_data_dir(self, "Path.iterdir")
                return real_iterdir(self)

            def spy_glob(self, pattern):
                _reject_data_dir(self, "Path.glob")
                return real_glob(self, pattern)

            def spy_rglob(self, pattern):
                _reject_data_dir(self, "Path.rglob")
                return real_rglob(self, pattern)

            def spy_walk(top, *args, **kwargs):
                _reject_data_dir(top, "os.walk")
                return real_walk(top, *args, **kwargs)

            def spy_open(file, *args, **kwargs):
                _reject_decoy(file, "builtins.open")
                return real_open(file, *args, **kwargs)

            def spy_path_open(self, *args, **kwargs):
                _reject_decoy(self, "Path.open")
                return real_path_open(self, *args, **kwargs)

            def spy_os_stat(path, *args, **kwargs):
                _reject_decoy(path, "os.stat")
                return real_os_stat(path, *args, **kwargs)

            def spy_path_stat(self, *args, **kwargs):
                _reject_decoy(self, "Path.stat")
                return real_path_stat(self, *args, **kwargs)

            def spy_open_nc(path):
                _reject_decoy(path, "grid._open_nc")
                return real_open_nc(path)

            def spy_sha(path: Path) -> str:
                _reject_decoy(path, "_sha256_file")
                hashed_paths.append(Path(path).name)
                return real_sha(path)

            def forbid_godas(*args, **kwargs):
                raise AssertionError("grid.load_godas must never be called")

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(grid.SOURCES, patched))
                stack.enter_context(patch.object(po, "DEFAULT_PRE_EPOCHS", 1))
                stack.enter_context(patch.object(po, "DEFAULT_FT_EPOCHS", 1))
                stack.enter_context(patch("os.listdir", side_effect=spy_listdir))
                stack.enter_context(patch("os.scandir", side_effect=spy_scandir))
                stack.enter_context(
                    patch.object(Path, "iterdir", autospec=True, side_effect=spy_iterdir)
                )
                stack.enter_context(
                    patch.object(Path, "glob", autospec=True, side_effect=spy_glob)
                )
                stack.enter_context(
                    patch.object(Path, "rglob", autospec=True, side_effect=spy_rglob)
                )
                stack.enter_context(patch("os.walk", side_effect=spy_walk))
                stack.enter_context(patch("builtins.open", side_effect=spy_open))
                stack.enter_context(
                    patch.object(Path, "open", autospec=True, side_effect=spy_path_open)
                )
                stack.enter_context(patch("os.stat", side_effect=spy_os_stat))
                stack.enter_context(
                    patch.object(Path, "stat", autospec=True, side_effect=spy_path_stat)
                )
                stack.enter_context(
                    patch.object(grid, "_open_nc", side_effect=spy_open_nc)
                )
                stack.enter_context(
                    patch.object(grid, "load_godas", side_effect=forbid_godas)
                )
                stack.enter_context(
                    patch.object(po, "_sha256_file", side_effect=spy_sha)
                )
                record = po.train_pooled(
                    seed=42, data_dir=data_dir, out_dir=out_dir, threads=1
                )

            expected_data_keys = {
                grid.SOURCES["CMIP5"]["input"],
                grid.SOURCES["CMIP5"]["label"],
                grid.SOURCES["SODA"]["input"],
                grid.SOURCES["SODA"]["label"],
            }
            self.assertEqual(set(record["data_sha256"].keys()), expected_data_keys)
            for name in hashed_paths:
                self.assertNotIn("GODAS", name)
                self.assertNotIn("soi", name)
                self.assertNotIn("olr", name)

    def test_seed_reproducibility_distinct_seeds_and_no_pre_post_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            patched = _populate_synthetic_pair(data_dir)
            out_a = root / "s42_a"
            out_b = root / "s42_b"
            out_c = root / "s43"

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(grid.SOURCES, patched))
                stack.enter_context(patch.object(po, "DEFAULT_PRE_EPOCHS", 2))
                stack.enter_context(patch.object(po, "DEFAULT_FT_EPOCHS", 2))
                rec_a = po.train_pooled(42, data_dir, out_a, threads=1)
                rec_b = po.train_pooled(42, data_dir, out_b, threads=1)
                rec_c = po.train_pooled(43, data_dir, out_c, threads=1)

            self.assertEqual(rec_a["train_mse"], rec_b["train_mse"])
            self.assertNotEqual(rec_a["train_mse"], rec_c["train_mse"])
            pre_a = torch.load(str(out_a / "pre.pt"), map_location="cpu", weights_only=True)
            post_a = torch.load(str(out_a / "post.pt"), map_location="cpu", weights_only=True)
            self.assertTrue(any(not torch.equal(pre_a[k], post_a[k]) for k in pre_a))
            for fname in ("pre.pt", "post.pt"):
                sa = torch.load(str(out_a / fname), map_location="cpu", weights_only=True)
                sb = torch.load(str(out_b / fname), map_location="cpu", weights_only=True)
                sc = torch.load(str(out_c / fname), map_location="cpu", weights_only=True)
                for key in sa:
                    self.assertTrue(torch.equal(sa[key], sb[key]))
                self.assertTrue(any(not torch.equal(sa[k], sc[k]) for k in sa))

    def test_directory_policy_and_smoke_isolation_and_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            patched = _populate_synthetic_pair(data_dir)

            # Non-empty directory refused.
            non_empty = root / "non_empty"
            non_empty.mkdir()
            (non_empty / "marker.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                po.prepare_run_dir(non_empty, smoke=False)

            # Existing regular file refused.
            existing_file = root / "as_file"
            existing_file.write_text("nope", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                po.prepare_run_dir(existing_file, smoke=False)

            # Existing empty directory accepted for smoke run under <out>/smoke/.
            smoke_root = root / "empty_smoke_out"
            smoke_root.mkdir()
            with patch.dict(grid.SOURCES, patched):
                rec = po.train_pooled(42, data_dir, smoke_root, threads=1, smoke=True)

            smoke_dir = smoke_root / "smoke"
            self.assertTrue((smoke_dir / "run.json").is_file())
            self.assertEqual(rec["status"], "smoke_completed")
            self.assertTrue(rec["smoke"])
            self.assertEqual(rec["n_train_per_month"], {"CMIP5": 8, "SODA": 8})

            with patch.dict(grid.SOURCES, patched):
                with self.assertRaises(ValueError):
                    load_frozen(smoke_root)
                with self.assertRaises(ValueError):
                    load_frozen(smoke_dir)

                # Tampering status/smoke must still fail n_train and epoch checks.
                manifest = json.loads(
                    (smoke_dir / "run.json").read_text(encoding="utf-8")
                )
                manifest["status"] = "completed"
                manifest["smoke"] = False
                (smoke_dir / "run.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    load_frozen(smoke_dir)

    def test_failure_writes_sanitized_failed_json_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "fail_out"
            data_dir.mkdir()
            patched = _populate_synthetic_pair(data_dir)
            fake_user = "audituser_zz"
            secret_msg = (
                f"NaN loss at {data_dir / 'secret.nc'} and "
                f"C:\\Users\\{fake_user}\\project\\x.pt and /home/{fake_user}/run"
            )

            def fail_fit(*args, **kwargs):
                tmp_leftover = out_dir / ".pre.pt.tmp"
                tmp_leftover.write_bytes(b"partial")
                raise FloatingPointError(secret_msg)

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(grid.SOURCES, patched))
                stack.enter_context(patch.dict(os.environ, {"USERNAME": fake_user}))
                stack.enter_context(
                    patch.object(po, "fit_stage", side_effect=fail_fit)
                )
                with self.assertRaises(FloatingPointError):
                    po.train_pooled(42, data_dir, out_dir, threads=1)

            self.assertFalse((out_dir / "run.json").exists())
            self.assertFalse((out_dir / ".pre.pt.tmp").exists())
            failed_path = out_dir / "failed.json"
            self.assertTrue(failed_path.is_file())
            payload = json.loads(failed_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "failed")
            all_strings = list(_iter_json_strings(payload))
            for text in all_strings:
                self.assertNotIn(str(data_dir), text)
                self.assertNotIn(str(out_dir), text)
                self.assertNotIn(str(Path.home()), text)
                self.assertNotIn(fake_user, text)
                self.assertNotRegex(text, re.compile(r"[A-Za-z]:[\\/]"))
                self.assertNotIn("/home/", text)

            with patch.dict(grid.SOURCES, patched):
                with self.assertRaises(ValueError):
                    load_frozen(out_dir)

    def test_formal_end_to_end_and_expanded_tampering_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "formal_s42"
            data_dir.mkdir()
            patched = _populate_synthetic_pair(data_dir)

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(grid.SOURCES, patched))
                stack.enter_context(patch.object(po, "DEFAULT_PRE_EPOCHS", 1))
                stack.enter_context(patch.object(po, "DEFAULT_FT_EPOCHS", 1))

                exit_code = po.main(
                    [
                        "--seed", "42",
                        "--data", str(data_dir),
                        "--out", str(out_dir),
                        "--threads", "1",
                    ]
                )
                self.assertEqual(exit_code, 0)

                self.assertTrue((out_dir / "pre.pt").is_file())
                self.assertTrue((out_dir / "post.pt").is_file())
                self.assertTrue((out_dir / "run.json").is_file())
                self.assertFalse((out_dir / "scratch.pt").exists())
                self.assertFalse((out_dir / "predictions.csv").exists())
                self.assertFalse((out_dir / "failed.json").exists())

                info = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(info["schema_version"], po.SCHEMA_VERSION)
                self.assertEqual(info["status"], "completed")
                self.assertIs(info["smoke"], False)
                self.assertEqual(info["lead"], 7)
                self.assertEqual(info["seed"], 42)
                self.assertEqual(info["start_months"], list(range(1, 13)))
                self.assertEqual(
                    set(info["code_sha256"].keys()), set(po.CODE_HASH_FILES.keys())
                )
                self.assertEqual(set(info["weights_sha256"].keys()), {"pre", "post"})
                self.assertEqual(
                    set(info["data_sha256"].keys()),
                    {
                        grid.SOURCES["CMIP5"]["input"],
                        grid.SOURCES["CMIP5"]["label"],
                        grid.SOURCES["SODA"]["input"],
                        grid.SOURCES["SODA"]["label"],
                    },
                )
                self.assertIsNone(info["error"])

                current_user = _safe_getuser()
                for text in _iter_json_strings(info):
                    for forbidden in (
                        str(data_dir),
                        str(out_dir),
                        str(REPO_ROOT),
                        str(Path.home()),
                    ):
                        self.assertNotIn(forbidden, text)
                    if len(current_user) >= 3 and not current_user.isdigit():
                        self.assertNotIn(current_user.lower(), text.lower())

                frozen = load_frozen(out_dir, expected_seed=42)
                self.assertFalse(frozen.training)
                post_state = torch.load(
                    str(out_dir / "post.pt"), map_location="cpu", weights_only=True
                )
                for key, val in frozen.state_dict().items():
                    self.assertTrue(torch.equal(val, post_state[key]))
                for param in frozen.parameters():
                    self.assertFalse(param.requires_grad)

                z = torch.randn(2, 3, 32, requires_grad=True)
                frozen.decode(z).sum().backward()
                self.assertIsNotNone(z.grad)
                self.assertTrue(torch.isfinite(z.grad).all())

                frozen_any = load_frozen(out_dir)
                self.assertFalse(frozen_any.training)

                with self.assertRaises(ValueError):
                    load_frozen(out_dir, expected_seed=43)
                with self.assertRaises(ValueError):
                    load_frozen(out_dir, expected_seed=99)

                def save_and_rehash(clone: Path, manifest: dict, state: dict) -> None:
                    post_p = clone / "post.pt"
                    torch.save(state, str(post_p))
                    manifest["weights_sha256"]["post"] = _sha256_bytes(post_p)

                cases = (
                    "flip_post",
                    "flip_pre",
                    "missing_pre",
                    "missing_post",
                    "bad_code_sha",
                    "bad_weights_sha",
                    "weights_sha_newline",
                    "bad_pre_epochs",
                    "bad_ft_epochs",
                    "bad_pre_batch_size",
                    "bad_ft_batch_size",
                    "bad_pre_lr",
                    "bad_ft_lr",
                    "bad_weight_decay",
                    "bad_grad_clip",
                    "bad_versions_empty",
                    "bad_versions_missing",
                    "bad_final_train_mse",
                    "bad_parameters",
                    "train_mse_nan",
                    "train_mse_wrong_len",
                    "train_mse_negative",
                    "post_complex_nan",
                    "post_complex_inf",
                    "post_extra_key",
                    "post_missing_key",
                    "post_wrong_shape",
                    "post_wrong_dtype",
                    "bool_seed",
                    "bad_n_train",
                    "extra_godas_data_key",
                    "has_failed_json",
                )
                for case in cases:
                    clone = root / f"tamper_{case}"
                    shutil.copytree(out_dir, clone)
                    rj_path = clone / "run.json"
                    manifest = json.loads(rj_path.read_text(encoding="utf-8"))

                    if case == "flip_post":
                        buf = bytearray((clone / "post.pt").read_bytes())
                        buf[0] ^= 0xFF
                        (clone / "post.pt").write_bytes(bytes(buf))
                    elif case == "flip_pre":
                        buf = bytearray((clone / "pre.pt").read_bytes())
                        buf[0] ^= 0xFF
                        (clone / "pre.pt").write_bytes(bytes(buf))
                    elif case == "missing_pre":
                        (clone / "pre.pt").unlink()
                    elif case == "missing_post":
                        (clone / "post.pt").unlink()
                    elif case == "bad_code_sha":
                        manifest["code_sha256"]["factorial.py"] = "0" * 64
                    elif case == "bad_weights_sha":
                        manifest["weights_sha256"]["pre"] = "0" * 64
                    elif case == "weights_sha_newline":
                        manifest["weights_sha256"]["pre"] += "\n"
                    elif case == "bad_pre_epochs":
                        manifest["pre_epochs"] = 2
                    elif case == "bad_ft_epochs":
                        manifest["ft_epochs"] = 2
                    elif case == "bad_pre_batch_size":
                        manifest["pre_batch_size"] = 64
                    elif case == "bad_ft_batch_size":
                        manifest["ft_batch_size"] = 10
                    elif case == "bad_pre_lr":
                        manifest["pre_lr"] = 0.01
                    elif case == "bad_ft_lr":
                        manifest["ft_lr"] = 0.01
                    elif case == "bad_weight_decay":
                        manifest["weight_decay"] = 0.0
                    elif case == "bad_grad_clip":
                        manifest["grad_clip"] = 5.0
                    elif case == "bad_versions_empty":
                        manifest["versions"]["torch"] = " "
                    elif case == "bad_versions_missing":
                        del manifest["versions"]["scipy"]
                    elif case == "bad_final_train_mse":
                        manifest["final_train_mse"]["post"] += 0.5
                    elif case == "bad_parameters":
                        manifest["parameters"] += 1
                    elif case == "train_mse_nan":
                        manifest["train_mse"]["pre"][0] = float("nan")
                    elif case == "train_mse_wrong_len":
                        manifest["train_mse"]["pre"].append(0.1)
                    elif case == "train_mse_negative":
                        manifest["train_mse"]["pre"][0] = -0.1
                    elif case in ("post_complex_nan", "post_complex_inf"):
                        st = dict(post_state)
                        c_key = next(k for k, v in st.items() if v.is_complex())
                        bad = st[c_key].clone()
                        bad_val = (
                            float("nan")
                            if case == "post_complex_nan"
                            else float("inf")
                        )
                        bad_real = torch.view_as_real(bad)
                        bad_real[(0,) * bad_real.ndim] = bad_val
                        st[c_key] = bad
                        save_and_rehash(clone, manifest, st)
                    elif case == "post_extra_key":
                        st = dict(post_state)
                        st["extra"] = torch.zeros(1)
                        save_and_rehash(clone, manifest, st)
                    elif case == "post_missing_key":
                        st = dict(post_state)
                        st.pop("calendar.weight")
                        save_and_rehash(clone, manifest, st)
                    elif case == "post_wrong_shape":
                        st = dict(post_state)
                        st["calendar.weight"] = torch.zeros(32, 3)
                        save_and_rehash(clone, manifest, st)
                    elif case == "post_wrong_dtype":
                        st = dict(post_state)
                        st["calendar.weight"] = st["calendar.weight"].to(torch.float64)
                        save_and_rehash(clone, manifest, st)
                    elif case == "bool_seed":
                        manifest["seed"] = True
                    elif case == "bad_n_train":
                        manifest["n_train"]["CMIP5"] = 96
                    elif case == "extra_godas_data_key":
                        manifest["data_sha256"][grid.SOURCES["GODAS"]["input"]] = "a" * 64
                    elif case == "has_failed_json":
                        (clone / "failed.json").write_text(
                            json.dumps({"status": "failed"}), encoding="utf-8"
                        )

                    rj_path.write_text(json.dumps(manifest), encoding="utf-8")
                    with self.subTest(tamper=case):
                        with self.assertRaises(ValueError):
                            load_frozen(clone)


if __name__ == "__main__":
    unittest.main()
