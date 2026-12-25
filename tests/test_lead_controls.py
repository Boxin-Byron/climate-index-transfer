"""Unit and integration tests for Work Package C (models/lead_controls.py & scripts/lead_controls.py).

Pure-stdlib tests run even without torch/numpy/scipy installed. PyTorch and
synthetic NetCDF integration tests run on CPU with synthetic data only.
"""

from copy import deepcopy
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import lead_controls as lc  # noqa: E402
from scripts import train_grid  # noqa: E402

djf = train_grid.djf

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class _FakeModel:
    """Minimal pure-Python stateful model for stdlib-only pipeline tests."""

    def __init__(self, variant: str, seed: int) -> None:
        self.variant = variant
        self.seed = seed
        self.weight = 0.25 + 0.01 * (seed - 42)
        self.bias = 0.05
        self.frozen = False

    def state_dict(self) -> Dict[str, Any]:
        return {"variant": self.variant, "weight": self.weight, "bias": self.bias}


class _FakeBackend:
    """Pure-Python backend verifying workflow ordering, isolation, and file contracts."""

    def __init__(
        self,
        *,
        fail_stage: Optional[str] = None,
        constant_monitor_pred: bool = False,
    ) -> None:
        self.fail_stage = fail_stage
        self.constant_monitor_pred = constant_monitor_pred
        self.events: List[str] = []
        self.godas_opened = False
        self.saved_weights_before_godas = False
        self.curves_saved_before_godas = False
        self.last_run_dir: Optional[Path] = None

    def get_versions(self) -> Dict[str, Optional[str]]:
        return {"python": "3.9.0", "torch": "fake", "numpy": "fake", "scipy": "fake"}

    def configure_runtime(self, threads: int, seed: int) -> None:
        self.events.append(f"configure:{threads}:{seed}")

    def build_model(self, variant: str, seed: int) -> Tuple[_FakeModel, int]:
        self.events.append(f"build:{variant}:{seed}")
        return _FakeModel(variant, seed), 12345

    def clone_model(self, model: _FakeModel) -> _FakeModel:
        return deepcopy(model)

    def load_training_source(
        self,
        data_dir: Path,
        source: str,
        task: train_grid.GridTask,
        smoke: bool,
    ) -> Tuple[List[float], List[float], int]:
        self.events.append(f"load:{source}:smoke={smoke}")
        n_rows = len(train_grid._rows_for(source, task, smoke))
        xs = [float((i % 7) - 3) * 0.2 for i in range(n_rows)]
        ys = [float((i % 5) - 2) * 0.3 + 0.1 for i in range(n_rows)]
        return xs, ys, n_rows

    def load_godas(
        self,
        data_dir: Path,
        task: train_grid.GridTask,
    ) -> Tuple[List[float], List[float], int]:
        self.godas_opened = True
        self.events.append("load:GODAS")
        if self.last_run_dir is not None:
            pre_ok = (self.last_run_dir / "pre.pt").is_file() and (self.last_run_dir / "pre.pt").stat().st_size > 0
            post_ok = (self.last_run_dir / "post.pt").is_file() and (self.last_run_dir / "post.pt").stat().st_size > 0
            curves_ok = (
                (self.last_run_dir / lc.CURVES_FILENAME).is_file()
                and (self.last_run_dir / lc.CURVES_FILENAME).stat().st_size > 0
            )
            self.saved_weights_before_godas = pre_ok and post_ok
            self.curves_saved_before_godas = curves_ok
        n = djf.GODAS_EVAL_ROWS
        xs = [float((i % 9) - 4) * 0.15 for i in range(n)]
        ys = [float((i % 6) - 2.5) * 0.25 for i in range(n)]
        return xs, ys, n

    def subset_dataset(
        self,
        dataset: Tuple[List[float], List[float], int],
        rows: Sequence[int],
    ) -> Tuple[List[float], List[float], int]:
        xs, ys, _ = dataset
        return [xs[r] for r in rows], [ys[r] for r in rows], len(rows)

    def fit_stage(
        self,
        model: _FakeModel,
        dataset: Tuple[List[float], List[float], int],
        stage_name: str,
        epochs: int,
        lr: float,
        batch_size: int,
        weight_decay: float,
        grad_clip: float,
        order_seed: int,
        checkpoint_epochs: Sequence[int] = (),
        on_checkpoint: Optional[Callable[[int, _FakeModel], None]] = None,
    ) -> List[float]:
        self.events.append(f"fit:{stage_name}:epochs={epochs}:seed={order_seed}")
        if self.fail_stage == stage_name:
            raise RuntimeError(f"Injected failure at {stage_name}")
        ckpt_set = set(checkpoint_epochs)
        losses: List[float] = []
        for ep in range(1, epochs + 1):
            model.weight += 0.01 * ep
            model.bias -= 0.002
            losses.append(1.0 / float(ep + 1))
            if on_checkpoint is not None and ep in ckpt_set:
                on_checkpoint(ep, model)
        return losses

    def save_pretrain_curves(self, path: Path, curves_data: Mapping[str, Any]) -> None:
        self.last_run_dir = path.parent
        self.events.append("save:pretrain_curves")
        if self.fail_stage == "curves":
            tmp = path.parent / f".{path.name}.tmp"
            tmp.write_bytes(b"partial")
            raise RuntimeError("Injected curves save failure")
        path.write_bytes(json.dumps({"epochs": curves_data["epochs"]}).encode("utf-8"))

    def freeze_and_save_weights(
        self,
        models: Mapping[str, _FakeModel],
        run_dir: Path,
    ) -> Dict[str, str]:
        self.last_run_dir = run_dir
        self.events.append("save:weights")
        if self.fail_stage == "weights":
            (run_dir / ".pre.pt.tmp").write_bytes(b"partial")
            raise RuntimeError("Injected weights save failure")
        saved: Dict[str, str] = {}
        for stage in lc.STAGES:
            models[stage].frozen = True
            fname = lc.WEIGHT_FILENAMES[stage]
            (run_dir / fname).write_text(json.dumps(models[stage].state_dict()), encoding="utf-8")
            saved[stage] = fname
        return saved

    def extract_truth(self, dataset: Tuple[List[float], List[float], int]) -> List[float]:
        return [float(v) for v in dataset[1]]

    def predict(
        self,
        model: _FakeModel,
        dataset: Tuple[List[float], List[float], int],
        batch_size: int,
    ) -> List[float]:
        if self.constant_monitor_pred and not model.frozen:
            return [0.5 for _ in dataset[0]]
        return [float(model.weight * x + model.bias) for x in dataset[0]]


def _write_synthetic_nc_dataset(
    data_dir: Path,
    *,
    cmip_rows: int = 16,
    soda_rows: int = 10,
    godas_rows: int = 36,
    include_godas: bool = True,
    seed: int = 123,
) -> None:
    """Create tiny valid NetCDF3 files matching CMIP5/SODA/GODAS schemas."""
    import numpy as np
    from scipy.io import netcdf_file

    rng = np.random.default_rng(seed)

    def write_source(name: str, n_rows: int) -> None:
        lay = train_grid.SOURCES[name]
        inp_path = data_dir / lay["input"]
        lbl_path = data_dir / lay["label"]

        with netcdf_file(str(inp_path), "w") as ds:
            ds.createDimension("time", n_rows)
            ds.createDimension("lev", 36)
            ds.createDimension("lat", 24)
            ds.createDimension("lon", 72)

            v_lev = ds.createVariable("lev", "i", ("lev",))
            v_lev[:] = np.arange(1, 37, dtype=np.int32)
            v_lat = ds.createVariable("lat", "i", ("lat",))
            v_lat[:] = np.arange(-55, 61, 5, dtype=np.int32)
            v_lon = ds.createVariable("lon", "i", ("lon",))
            v_lon[:] = np.arange(0, 360, 5, dtype=np.int32)

            for ch in lay["channels"]:
                var = ds.createVariable(ch, "f", ("time", "lev", "lat", "lon"))
                var[:] = rng.normal(0.0, 0.5, size=(n_rows, 36, 24, 72)).astype(np.float32)

        with netcdf_file(str(lbl_path), "w") as ds:
            ds.createDimension("time", n_rows)
            ds.createDimension("lev", 12)
            ds.createDimension("lat", 1)
            ds.createDimension("lon", 1)

            v_lev = ds.createVariable("lev", "i", ("lev",))
            v_lev[:] = np.arange(1, 13, dtype=np.int32)
            v_pr = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
            v_pr[:] = rng.normal(0.0, 0.8, size=(n_rows, 12, 1, 1)).astype(np.float32)

    write_source("CMIP5", cmip_rows)
    write_source("SODA", soda_rows)
    if include_godas:
        write_source("GODAS", godas_rows)


def _load_state_dict(path: Path) -> Dict[str, Any]:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


class TestLeadControlsContractNoTorch(unittest.TestCase):
    """Pure-stdlib tests covering CLI, task decoding, monitoring indices, and fake-backend runs."""

    def test_cli_parsing_and_task_bounds(self) -> None:
        parser = lc.build_arg_parser()
        args = parser.parse_args(["--variant", "fno_tf", "--task-id", "36"])
        self.assertEqual(args.variant, "fno_tf")
        self.assertEqual(args.task_id, 36)
        self.assertEqual(args.data, Path("data"))
        self.assertEqual(args.out_root, Path("runs/controls-new"))
        self.assertEqual(args.threads, 1)
        self.assertFalse(args.smoke)

        args_max = parser.parse_args(
            [
                "--variant",
                "ham30",
                "--task-id",
                "827",
                "--data",
                "custom_data",
                "--out-root",
                "custom_out",
                "--threads",
                "4",
                "--smoke",
            ]
        )
        self.assertEqual(args_max.variant, "ham30")
        self.assertEqual(args_max.task_id, 827)
        self.assertEqual(args_max.data, Path("custom_data"))
        self.assertEqual(args_max.out_root, Path("custom_out"))
        self.assertEqual(args_max.threads, 4)
        self.assertTrue(args_max.smoke)

        # Reject L=1 (0..35) and out-of-range task IDs.
        for bad_id in ("-1", "0", "17", "35", "828", "999", "abc"):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--variant", "fno_tf", "--task-id", bad_id])

        # Reject invalid variants and non-positive threads.
        with self.assertRaises(SystemExit):
            parser.parse_args(["--variant", "invalid_model", "--task-id", "36"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["--variant", "fno_tf", "--task-id", "36", "--threads", "0"])

    def test_decode_accepts_all_leads_2_to_23_without_filtering(self) -> None:
        for bad in (-1, 0, 1, 35, 828, True):
            with self.assertRaises(ValueError):
                lc.decode_control_task(bad)  # type: ignore[arg-type]

        seen_leads = set()
        for tid in range(lc.MIN_TASK_ID, lc.MAX_TASK_ID + 1):
            task = lc.decode_control_task(tid)
            seen_leads.add(task.lead)
            self.assertEqual(task.task_id, tid)
            self.assertGreaterEqual(task.lead, 2)
            self.assertLessEqual(task.lead, 23)
        self.assertEqual(seen_leads, set(range(2, 24)))

    def test_cmip5_monitor_rows_exact_indices(self) -> None:
        full_rows = lc.cmip5_monitor_rows(2961, segment=141, per_member=20, smoke=False)
        self.assertEqual(len(full_rows), 420)
        self.assertEqual(full_rows[:20], list(range(0, 20)))
        self.assertEqual(full_rows[20:40], list(range(141, 161)))
        self.assertEqual(full_rows[-20:], list(range(2820, 2840)))

        # Small patched segment
        small_rows = lc.cmip5_monitor_rows(16, segment=8, per_member=20, smoke=False)
        self.assertEqual(small_rows, list(range(16)))
        partial_seg = lc.cmip5_monitor_rows(24, segment=12, per_member=4, smoke=False)
        self.assertEqual(partial_seg, [0, 1, 2, 3, 12, 13, 14, 15])

        # Smoke mode
        smoke_rows = lc.cmip5_monitor_rows(8, segment=141, per_member=20, smoke=True)
        self.assertEqual(smoke_rows, list(range(8)))

        with self.assertRaises(ValueError):
            lc.cmip5_monitor_rows(150, segment=141, per_member=20, smoke=False)
        with self.assertRaises(ValueError):
            lc.cmip5_monitor_rows(50, segment=141, per_member=20, smoke=False)

    def test_curve_metrics_handles_constant_prediction_without_nan(self) -> None:
        m = lc._curve_metrics([1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0])
        self.assertIsNone(m["r"])
        self.assertAlmostEqual(float(m["mse"]), 1.5, places=12)
        self.assertAlmostEqual(float(m["rmse"]), math.sqrt(1.5), places=12)
        # Ensure JSON serialization with allow_nan=False succeeds.
        serialized = json.dumps(m, allow_nan=False)
        self.assertIn('"r": null', serialized)

    def test_fake_backend_formal_and_smoke_contracts(self) -> None:
        task_id = train_grid.encode_task(lead=7, month=12, seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "controls-out"
            data_dir = Path(tmpdir) / "nonexistent-data"

            # 1. Smoke run: lives under <out-root>/smoke/<variant>/L07-M12-S42, never opens GODAS.
            smoke_be = _FakeBackend()
            smoke_rec = lc.run_task(
                variant="drop_tf",
                task_id=task_id,
                out_root=out_root,
                data_dir=data_dir,
                threads=1,
                smoke=True,
                backend=smoke_be,
            )
            smoke_dir = out_root / "smoke" / "drop_tf" / "L07-M12-S42"
            self.assertTrue(smoke_dir.is_dir())
            self.assertFalse(smoke_be.godas_opened)
            self.assertFalse((smoke_dir / "predictions.csv").exists())
            self.assertFalse((smoke_dir / "failed.json").exists())
            self.assertFalse((smoke_dir / "scratch.pt").exists())
            self.assertTrue((smoke_dir / "run.json").is_file())
            self.assertTrue((smoke_dir / "pre.pt").is_file())
            self.assertTrue((smoke_dir / "post.pt").is_file())
            self.assertTrue((smoke_dir / lc.CURVES_FILENAME).is_file())
            self.assertEqual(smoke_rec["pretrain_curves"]["epochs"], [1])
            self.assertIsNone(smoke_rec["predictions_file"])
            self.assertIsNone(smoke_rec["n_eval"])
            self.assertNotIn("scratch", json.dumps(smoke_rec))
            loaded_smoke = lc.load_completed(smoke_dir, smoke=True)
            self.assertEqual(loaded_smoke["status"], "completed")
            with self.assertRaises(ValueError):
                lc.load_completed(smoke_dir, smoke=False)

            # 2. Formal run: lives under <out-root>/<variant>/L07-M12-S42, saves weights before GODAS.
            formal_be = _FakeBackend(constant_monitor_pred=True)
            formal_rec = lc.run_task(
                variant="early_fno",
                task_id=task_id,
                out_root=out_root,
                data_dir=data_dir,
                threads=2,
                smoke=False,
                backend=formal_be,
            )
            formal_dir = out_root / "early_fno" / "L07-M12-S42"
            self.assertTrue(formal_dir.is_dir())
            self.assertTrue(formal_be.godas_opened)
            self.assertTrue(formal_be.saved_weights_before_godas)
            self.assertTrue(formal_be.curves_saved_before_godas)
            self.assertFalse((formal_dir / "failed.json").exists())
            self.assertFalse((formal_dir / "scratch.pt").exists())
            self.assertTrue((formal_dir / "run.json").is_file())
            self.assertTrue((formal_dir / "predictions.csv").is_file())

            # Verify required run.json keys and absence of scratch.
            required_keys = {
                "schema_version",
                "status",
                "variant",
                "task_id",
                "lead",
                "month",
                "seed",
                "months",
                "target_months",
                "input_slice",
                "label_kind",
                "train_label_source",
                "godas_label_file",
                "input_files",
                "label_files",
                "n_train",
                "n_eval",
                "parameters",
                "pre_epochs",
                "ft_epochs",
                "pre_lr",
                "ft_lr",
                "pre_batch_size",
                "ft_batch_size",
                "weight_decay",
                "grad_clip",
                "train_mse",
                "final_train_mse",
                "pretrain_curves",
                "weights",
                "weights_saved_before_eval",
                "predictions_file",
                "smoke",
                "threads",
                "versions",
                "slurm_job_id",
                "slurm_array_task_id",
                "elapsed_seconds",
                "code_sha256",
            }
            self.assertTrue(required_keys.issubset(set(formal_rec.keys())))
            self.assertEqual(formal_rec["schema_version"], "lead_controls_v1")
            self.assertEqual(formal_rec["status"], "completed")
            self.assertEqual(formal_rec["weights"], {"pre": "pre.pt", "post": "post.pt"})
            self.assertEqual(set(formal_rec["train_mse"].keys()), {"pre", "post"})
            self.assertEqual(set(formal_rec["final_train_mse"].keys()), {"pre", "post"})
            self.assertEqual(set(formal_rec["elapsed_seconds"].keys()), {"pre", "post", "eval", "total"})
            self.assertEqual(
                set(formal_rec["code_sha256"].keys()),
                {
                    "models/lead_controls.py",
                    "scripts/lead_controls.py",
                    "models/factorial.py",
                    "scripts/train_djf.py",
                    "scripts/train_grid.py",
                },
            )
            self.assertEqual(formal_rec["pretrain_curves"]["epochs"], [4, 8, 12, 16, 20, 24])
            # Constant monitor predictions -> r is None (no NaN in JSON).
            self.assertEqual(formal_rec["pretrain_curves"]["soda_r"], [None] * 6)
            self.assertNotIn("scratch", json.dumps(formal_rec))

            # Verify predictions.csv exact header and 34 rows (1984..2017).
            with (formal_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(tuple(rows[0]), ("year", "truth", "pre", "post"))
            self.assertEqual(len(rows), 35)
            years = [int(r[0]) for r in rows[1:]]
            self.assertEqual(years, list(range(1984, 2018)))

            loaded_formal = lc.load_completed(formal_dir, smoke=False)
            self.assertEqual(loaded_formal["variant"], "early_fno")

            # 3. No-overwrite: running again on existing directory must raise FileExistsError.
            with self.assertRaises(FileExistsError):
                lc.run_task(
                    variant="early_fno",
                    task_id=task_id,
                    out_root=out_root,
                    data_dir=data_dir,
                    smoke=False,
                    backend=_FakeBackend(),
                )
            self.assertFalse((formal_dir / "failed.json").exists())
            self.assertTrue((formal_dir / "run.json").is_file())

    def test_failure_writes_failed_json_never_run_json_and_cleans_tmp(self) -> None:
        task_id = train_grid.encode_task(lead=5, month=6, seed=43)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "controls-out"
            be = _FakeBackend(fail_stage="weights")
            with self.assertRaises(RuntimeError):
                lc.run_task(
                    variant="cnn_tf",
                    task_id=task_id,
                    out_root=out_root,
                    data_dir=Path(tmpdir),
                    smoke=False,
                    backend=be,
                )
            run_dir = out_root / "cnn_tf" / "L05-M06-S43"
            self.assertTrue((run_dir / "failed.json").is_file())
            self.assertFalse((run_dir / "run.json").exists())
            self.assertFalse(any(p.name.endswith(".tmp") for p in run_dir.iterdir()))
            failed = json.loads((run_dir / "failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertIn("Injected weights save failure", failed["error"])


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for model unit tests")
class TestLeadControlModels(unittest.TestCase):
    """PyTorch unit tests for all five control model architectures."""

    def test_all_variants_shapes_counts_and_gradients(self) -> None:
        import torch
        from models.lead_controls import (
            EXPECTED_PARAMETERS,
            VARIANTS,
            count_parameters,
            make_model,
        )

        self.assertEqual(VARIANTS, ("ham30", "cnn_tf", "drop_tf", "fno_tf", "early_fno"))
        expected = {
            "ham30": 117511,
            "cnn_tf": 43165,
            "drop_tf": 75155,
            "fno_tf": 75155,
            "early_fno": 66491,
        }
        self.assertEqual(EXPECTED_PARAMETERS, expected)

        for variant in VARIANTS:
            torch.manual_seed(42)
            model = make_model(variant)
            self.assertEqual(count_parameters(model, real_equivalent=True), expected[variant])

            for batch_size in (1, 2):
                x = torch.randn(batch_size, 3, 2, 24, 72, dtype=torch.float32)
                model.eval()
                y = model(x)
                self.assertEqual(tuple(y.shape), (batch_size,))
                self.assertEqual(y.dtype, torch.float32)
                self.assertTrue(bool(torch.isfinite(y).all().item()))

            # Gradient flow across every parameter.
            model.train()
            model.zero_grad(set_to_none=True)
            x_grad = torch.randn(2, 3, 2, 24, 72, dtype=torch.float32)
            loss = model(x_grad).square().mean()
            loss.backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, f"{variant}: missing grad for {name}")
                if param.grad.is_complex():
                    grad_finite = bool(
                        torch.isfinite(param.grad.real).all().item()
                        and torch.isfinite(param.grad.imag).all().item()
                    )
                else:
                    grad_finite = bool(torch.isfinite(param.grad).all().item())
                self.assertTrue(grad_finite, f"{variant}: non-finite grad for {name}")
                self.assertGreater(
                    float(param.grad.abs().max().item()),
                    0.0,
                    f"{variant}: zero grad for {name}",
                )

    def test_invalid_variant_and_inputs_raise_value_error(self) -> None:
        import torch
        from models.lead_controls import VARIANTS, make_model

        for bad_variant in ("", "unknown", "fno", 123, None):
            with self.assertRaises(ValueError):
                make_model(bad_variant)  # type: ignore[arg-type]

        bad_inputs = [
            "not a tensor",
            torch.zeros((2, 3, 2, 24, 72), dtype=torch.int64),
            torch.randn(2, 6, 24, 72),
            torch.randn(0, 3, 2, 24, 72),
            torch.randn(2, 4, 2, 24, 72),
            torch.randn(2, 3, 3, 24, 72),
            torch.randn(2, 3, 2, 20, 72),
        ]
        for variant in VARIANTS:
            model = make_model(variant)
            for bad_x in bad_inputs:
                with self.assertRaises(ValueError):
                    model(bad_x)  # type: ignore[arg-type]

    def test_ham30_layout_kernels_and_default_init(self) -> None:
        import torch
        from torch import nn
        from models.lead_controls import Ham30Forecaster, make_model

        torch.manual_seed(42)
        model = make_model("ham30")
        self.assertIsInstance(model, Ham30Forecaster)

        # Verify channel order (SST x3 then T300 x3) and (lat, lon) -> (lon, lat) transpose.
        x = torch.arange(1 * 3 * 2 * 24 * 72, dtype=torch.float32).reshape(1, 3, 2, 24, 72)
        prepared = model._prepare_input(x)
        self.assertEqual(tuple(prepared.shape), (1, 6, 72, 24))
        self.assertTrue(prepared.is_contiguous())
        for m in range(3):
            # Channel m = SST of month m; channel m + 3 = T300 of month m; transposed to (lon, lat).
            self.assertTrue(torch.equal(prepared[0, m], x[0, m, 0].transpose(0, 1)))
            self.assertTrue(torch.equal(prepared[0, m + 3], x[0, m, 1].transpose(0, 1)))

        convs = [mod for mod in model.modules() if isinstance(mod, nn.Conv2d)]
        pools = [mod for mod in model.modules() if isinstance(mod, nn.MaxPool2d)]
        self.assertEqual(len(convs), 3)
        self.assertEqual([c.kernel_size for c in convs], [(8, 4), (4, 2), (4, 2)])
        self.assertEqual([c.in_channels for c in convs], [6, 30, 30])
        self.assertEqual([c.out_channels for c in convs], [30, 30, 30])
        self.assertEqual(len(pools), 2)

        # Verify PyTorch default kaiming uniform init rather than TF N(0, 1).
        # Conv2d(6, 30, (8, 4)) default uniform bound is 1 / sqrt(6 * 8 * 4) ~= 0.0722.
        w0 = convs[0].weight.detach()
        bound = 1.0 / math.sqrt(float(6 * 8 * 4))
        self.assertLessEqual(float(w0.abs().max().item()), bound + 1e-6)

    def test_drop_tf_matches_fno_tf_init_and_eval_and_activates_both_dropouts(self) -> None:
        import torch
        from models.lead_controls import DropFNOTransformer, make_model

        torch.manual_seed(42)
        fno = make_model("fno_tf")
        torch.manual_seed(42)
        drop = make_model("drop_tf")
        self.assertIsInstance(drop, DropFNOTransformer)

        fno_sd = fno.state_dict()
        drop_sd = drop.state_dict()
        self.assertEqual(list(fno_sd.keys()), list(drop_sd.keys()))
        for key in fno_sd:
            self.assertTrue(torch.equal(fno_sd[key], drop_sd[key]), f"Mismatch in {key}")

        x = torch.randn(4, 3, 2, 24, 72, dtype=torch.float32)
        fno.eval()
        drop.eval()
        with torch.inference_mode():
            y_fno = fno(x)
            y_drop = drop(x)
        self.assertTrue(torch.equal(y_fno, y_drop))

        # Verify both spatial_dropout and head_dropout have p=0.3 and are active in train().
        self.assertAlmostEqual(drop.spatial_dropout.p, 0.3, places=12)
        self.assertAlmostEqual(drop.head_dropout.p, 0.3, places=12)

        drop.train()
        # Only spatial_dropout active:
        drop.head_dropout.p = 0.0
        drop.spatial_dropout.p = 0.3
        torch.manual_seed(101)
        out_s1 = drop(x)
        torch.manual_seed(202)
        out_s2 = drop(x)
        self.assertFalse(torch.equal(out_s1, out_s2))

        # Only head_dropout active:
        drop.spatial_dropout.p = 0.0
        drop.head_dropout.p = 0.3
        torch.manual_seed(101)
        out_h1 = drop(x)
        torch.manual_seed(202)
        out_h2 = drop(x)
        self.assertFalse(torch.equal(out_h1, out_h2))

    def test_early_fno_structure_and_sensitivities(self) -> None:
        import torch
        from torch import nn
        from models.lead_controls import EarlyFNOForecaster, make_model

        torch.manual_seed(42)
        model = make_model("early_fno")
        self.assertIsInstance(model, EarlyFNOForecaster)
        self.assertEqual(model.lift.in_channels, 6)
        self.assertEqual(model.lift.out_channels, 10)
        self.assertEqual(model.head.in_features, 32)
        self.assertEqual(model.head.out_features, 1)
        self.assertFalse(
            any(
                isinstance(mod, (nn.TransformerEncoder, nn.TransformerEncoderLayer))
                for mod in model.modules()
            )
        )

        model.eval()
        x = torch.randn(2, 3, 2, 24, 72, dtype=torch.float32)
        x_swapped = x[:, [2, 1, 0], :, :, :].clone()
        with torch.inference_mode():
            y1 = model(x)
            y2 = model(x_swapped)
        self.assertFalse(torch.allclose(y1, y2))

        # Spatial position sensitivity (localized impulse at different grid cells).
        imp_a = torch.zeros(1, 3, 2, 24, 72, dtype=torch.float32)
        imp_b = torch.zeros(1, 3, 2, 24, 72, dtype=torch.float32)
        imp_a[0, 0, 0, 5, 10] = 5.0
        imp_b[0, 0, 0, 18, 55] = 5.0
        with torch.inference_mode():
            ya = model(imp_a)
            yb = model(imp_b)
        self.assertFalse(torch.allclose(ya, yb))

    def test_strict_rng_isolation_during_pretrain_monitoring(self) -> None:
        import torch

        be = lc.LeadControlsBackend(repo_root=REPO_ROOT)
        gen = torch.Generator().manual_seed(77)
        cmip_x = torch.randn(16, 3, 2, 24, 72, generator=gen, dtype=torch.float32)
        cmip_y = torch.randn(16, generator=gen, dtype=torch.float32)
        soda_x = torch.randn(10, 3, 2, 24, 72, generator=gen, dtype=torch.float32)
        soda_y = torch.randn(10, generator=gen, dtype=torch.float32)
        eval_x = torch.randn(6, 3, 2, 24, 72, generator=gen, dtype=torch.float32)
        eval_y = torch.zeros(6, dtype=torch.float32)

        cmip = (cmip_x, cmip_y, 16)
        soda = (soda_x, soda_y, 10)
        cmip_sub = be.subset_dataset(cmip, list(range(8)))
        eval_ds = (eval_x, eval_y, 6)

        for variant in ("fno_tf", "drop_tf"):
            be.configure_runtime(1, 42)
            m_no_mon, _ = be.build_model(variant, 42)
            losses_no_mon = be.fit_stage(
                model=m_no_mon,
                dataset=cmip,
                stage_name="pre",
                epochs=2,
                lr=0.002,
                batch_size=8,
                weight_decay=0.0001,
                grad_clip=1.0,
                order_seed=42,
                checkpoint_epochs=(),
                on_checkpoint=None,
            )

            seen_epochs: List[int] = []

            def callback(ep: int, net: Any) -> None:
                seen_epochs.append(ep)
                self.assertFalse(net.training)
                _ = be.predict(net, soda, 6)
                _ = be.predict(net, cmip_sub, 6)
                # Deliberately perturb global torch RNG inside callback to verify restoration.
                _ = torch.randn(5)

            be.configure_runtime(1, 42)
            m_mon, _ = be.build_model(variant, 42)
            losses_mon = be.fit_stage(
                model=m_mon,
                dataset=cmip,
                stage_name="pre",
                epochs=2,
                lr=0.002,
                batch_size=8,
                weight_decay=0.0001,
                grad_clip=1.0,
                order_seed=42,
                checkpoint_epochs=(1, 2),
                on_checkpoint=callback,
            )

            self.assertEqual(seen_epochs, [1, 2])
            self.assertEqual(losses_no_mon, losses_mon)
            sd_a = m_no_mon.state_dict()
            sd_b = m_mon.state_dict()
            self.assertEqual(list(sd_a.keys()), list(sd_b.keys()))
            for key in sd_a:
                self.assertTrue(
                    torch.equal(sd_a[key], sd_b[key]),
                    f"{variant}: parameter {key} differed with monitoring enabled",
                )
            pred_a = be.predict(m_no_mon, eval_ds, 4)
            pred_b = be.predict(m_mon, eval_ds, 4)
            self.assertEqual(pred_a, pred_b)


@unittest.skipUnless(
    HAS_TORCH and HAS_NUMPY and HAS_SCIPY,
    "PyTorch, NumPy, and SciPy are required for synthetic NetCDF integration tests",
)
class TestLeadControlsSyntheticNetCDF(unittest.TestCase):
    """End-to-end synthetic NetCDF tests including bit-for-bit parity with train_grid.py."""

    def test_exact_parity_with_train_grid_for_fno_tf(self) -> None:
        import torch

        task_id = train_grid.encode_task(lead=7, month=12, seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            data_dir.mkdir()
            _write_synthetic_nc_dataset(data_dir, cmip_rows=16, soda_rows=10, godas_rows=36)

            patched_sources = {
                "CMIP5": dict(train_grid.SOURCES["CMIP5"], rows=16, segment=8),
                "SODA": dict(train_grid.SOURCES["SODA"], rows=10, segment=10),
                "GODAS": dict(train_grid.SOURCES["GODAS"], rows=36, segment=36),
            }

            grid_out = root / "grid_out"
            ctrl_out = root / "ctrl_out"

            with mock.patch.dict(train_grid.SOURCES, patched_sources), \
                 mock.patch.object(djf, "DEFAULT_PRE_EPOCHS", 2), \
                 mock.patch.object(djf, "DEFAULT_FT_EPOCHS", 2), \
                 mock.patch.object(djf, "DEFAULT_PRE_BATCH_SIZE", 8), \
                 mock.patch.object(djf, "DEFAULT_FT_BATCH_SIZE", 6):
                grid_rec = train_grid.run_task(
                    task_id=task_id,
                    out_root=grid_out,
                    data_dir=data_dir,
                    threads=1,
                    smoke=False,
                )
                ctrl_rec = lc.run_task(
                    variant="fno_tf",
                    task_id=task_id,
                    out_root=ctrl_out,
                    data_dir=data_dir,
                    threads=1,
                    smoke=False,
                    checkpoint_epochs=(1, 2),
                )

            grid_dir = grid_out / "L07-M12-S42"
            ctrl_dir = ctrl_out / "fno_tf" / "L07-M12-S42"

            # Exact train_mse parity.
            self.assertEqual(ctrl_rec["train_mse"]["pre"], grid_rec["train_mse"]["pre"])
            self.assertEqual(ctrl_rec["train_mse"]["post"], grid_rec["train_mse"]["post"])

            # Bit-for-bit weight parity for pre.pt and post.pt.
            for fname in ("pre.pt", "post.pt"):
                sd_grid = _load_state_dict(grid_dir / fname)
                sd_ctrl = _load_state_dict(ctrl_dir / fname)
                self.assertEqual(list(sd_grid.keys()), list(sd_ctrl.keys()))
                for key in sd_grid:
                    self.assertTrue(
                        torch.equal(sd_grid[key], sd_ctrl[key]),
                        f"Parity mismatch in {fname} parameter {key}",
                    )

            # Bit-for-bit predictions.csv parity on year, truth, pre, post.
            with (grid_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                grid_rows = list(csv.reader(fh))
            with (ctrl_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                ctrl_rows = list(csv.reader(fh))
            self.assertEqual(grid_rows[0], ["year", "truth", "pre", "post", "scratch"])
            self.assertEqual(ctrl_rows[0], ["year", "truth", "pre", "post"])
            self.assertEqual(len(ctrl_rows), 35)
            for g_row, c_row in zip(grid_rows[1:], ctrl_rows[1:]):
                self.assertEqual(c_row, g_row[:4])

    def test_end_to_end_smoke_without_godas_and_formal_replay(self) -> None:
        import numpy as np
        import torch
        from models.lead_controls import make_model

        task_id = train_grid.encode_task(lead=3, month=4, seed=43)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            smoke_data = root / "smoke_data"
            smoke_data.mkdir()
            # Deliberately omit GODAS files to guarantee smoke never opens GODAS.
            _write_synthetic_nc_dataset(
                smoke_data,
                cmip_rows=16,
                soda_rows=10,
                include_godas=False,
                seed=201,
            )

            patched_sources = {
                "CMIP5": dict(train_grid.SOURCES["CMIP5"], rows=16, segment=8),
                "SODA": dict(train_grid.SOURCES["SODA"], rows=10, segment=10),
                "GODAS": dict(train_grid.SOURCES["GODAS"], rows=36, segment=36),
            }

            out_root = root / "runs"
            with mock.patch.dict(train_grid.SOURCES, patched_sources):
                smoke_rec = lc.run_task(
                    variant="ham30",
                    task_id=task_id,
                    out_root=out_root,
                    data_dir=smoke_data,
                    threads=1,
                    smoke=True,
                )

            smoke_dir = out_root / "smoke" / "ham30" / "L03-M04-S43"
            self.assertFalse((smoke_dir / "predictions.csv").exists())
            self.assertEqual(smoke_rec["pretrain_curves"]["epochs"], [1])
            self.assertEqual(smoke_rec["pretrain_curves"]["soda_n"], 8)
            self.assertEqual(smoke_rec["pretrain_curves"]["cmip5_subset_n"], 8)
            lc.load_completed(smoke_dir, smoke=True)

            # Now run formal with synthetic GODAS present and verify curves + weight replay.
            formal_data = root / "formal_data"
            formal_data.mkdir()
            _write_synthetic_nc_dataset(
                formal_data,
                cmip_rows=16,
                soda_rows=10,
                godas_rows=36,
                include_godas=True,
                seed=303,
            )

            with mock.patch.dict(train_grid.SOURCES, patched_sources), \
                 mock.patch.object(djf, "DEFAULT_PRE_EPOCHS", 2), \
                 mock.patch.object(djf, "DEFAULT_FT_EPOCHS", 2), \
                 mock.patch.object(djf, "DEFAULT_PRE_BATCH_SIZE", 8), \
                 mock.patch.object(djf, "DEFAULT_FT_BATCH_SIZE", 6):
                formal_rec = lc.run_task(
                    variant="early_fno",
                    task_id=task_id,
                    out_root=out_root,
                    data_dir=formal_data,
                    threads=1,
                    smoke=False,
                    checkpoint_epochs=(1, 2),
                )

            formal_dir = out_root / "early_fno" / "L03-M04-S43"
            lc.load_completed(formal_dir, smoke=False)

            # Inspect pretrain_curves.npz arrays, dtypes, shapes, and consistency with run.json.
            with np.load(str(formal_dir / lc.CURVES_FILENAME)) as npz:
                expected_keys = {
                    "epochs",
                    "soda_rows",
                    "soda_truth",
                    "soda_pred",
                    "cmip5_rows",
                    "cmip5_truth",
                    "cmip5_pred",
                }
                self.assertEqual(set(npz.files), expected_keys)
                self.assertEqual(npz["epochs"].dtype, np.int32)
                self.assertEqual(npz["soda_rows"].dtype, np.int32)
                self.assertEqual(npz["cmip5_rows"].dtype, np.int32)
                self.assertEqual(npz["soda_truth"].dtype, np.float32)
                self.assertEqual(npz["soda_pred"].dtype, np.float32)
                self.assertEqual(npz["cmip5_truth"].dtype, np.float32)
                self.assertEqual(npz["cmip5_pred"].dtype, np.float32)

                self.assertEqual(npz["epochs"].tolist(), [1, 2])
                self.assertEqual(npz["soda_rows"].shape, (10,))
                self.assertEqual(npz["soda_truth"].shape, (10,))
                self.assertEqual(npz["soda_pred"].shape, (2, 10))
                self.assertEqual(npz["cmip5_rows"].shape, (16,))
                self.assertEqual(npz["cmip5_truth"].shape, (16,))
                self.assertEqual(npz["cmip5_pred"].shape, (2, 16))

                curves_json = formal_rec["pretrain_curves"]
                for idx in range(2):
                    sm = lc._curve_metrics(
                        npz["soda_pred"][idx].astype(np.float64).tolist(),
                        npz["soda_truth"].astype(np.float64).tolist(),
                    )
                    cm = lc._curve_metrics(
                        npz["cmip5_pred"][idx].astype(np.float64).tolist(),
                        npz["cmip5_truth"].astype(np.float64).tolist(),
                    )
                    self.assertAlmostEqual(curves_json["soda_mse"][idx], float(sm["mse"]), places=12)
                    self.assertAlmostEqual(curves_json["soda_rmse"][idx], float(sm["rmse"]), places=12)
                    if sm["r"] is None:
                        self.assertIsNone(curves_json["soda_r"][idx])
                    else:
                        self.assertAlmostEqual(curves_json["soda_r"][idx], float(sm["r"]), places=12)

                    self.assertAlmostEqual(curves_json["cmip5_subset_mse"][idx], float(cm["mse"]), places=12)
                    self.assertAlmostEqual(curves_json["cmip5_subset_rmse"][idx], float(cm["rmse"]), places=12)
                    if cm["r"] is None:
                        self.assertIsNone(curves_json["cmip5_subset_r"][idx])
                    else:
                        self.assertAlmostEqual(curves_json["cmip5_subset_r"][idx], float(cm["r"]), places=12)

            # Replay pre.pt and post.pt via make_model("early_fno") and match predictions.csv.
            task = lc.decode_control_task(task_id)
            with mock.patch.dict(train_grid.SOURCES, patched_sources):
                godas_x, godas_y, n_godas = train_grid.load_godas(formal_data, task)
            self.assertEqual(n_godas, 34)

            with (formal_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                pred_rows = list(csv.reader(fh))
            csv_truth = [float(r[1]) for r in pred_rows[1:]]
            csv_pre = [float(r[2]) for r in pred_rows[1:]]
            csv_post = [float(r[3]) for r in pred_rows[1:]]
            self.assertEqual(csv_truth, [float(v) for v in godas_y.tolist()])

            for stage, expected_vals in (("pre", csv_pre), ("post", csv_post)):
                net = make_model("early_fno")
                net.load_state_dict(_load_state_dict(formal_dir / f"{stage}.pt"), strict=True)
                net.eval()
                outs: List[float] = []
                with torch.inference_mode():
                    for start in range(0, n_godas, 6):
                        outs.extend(float(v) for v in net(godas_x[start : start + 6]).tolist())
                max_diff = max(abs(a - b) for a, b in zip(outs, expected_vals))
                self.assertLessEqual(max_diff, 1e-6)


if __name__ == "__main__":
    unittest.main()
