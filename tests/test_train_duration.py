"""Unit and integration tests for scripts/train_duration.py.

Pure-stdlib tests run without numpy, scipy, or torch installed. Synthetic CPU
PyTorch/NumPy tests do not require scipy and skip cleanly via unittest.SkipTest
when torch or numpy is unavailable.
"""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_duration as td  # noqa: E402
from scripts import train_grid  # noqa: E402

djf = train_grid.djf

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class _FakeModel:
    """Pure-Python stateful model tracking train/eval mode, requires_grad, and updates."""

    def __init__(self, variant: str, seed: int) -> None:
        self.variant = variant
        self.seed = seed
        # Identical initial weights for fno_tf and drop_tf at the same seed.
        self.w = 0.25 + 0.01 * (seed - 42)
        self.b = 0.02
        self.training = True
        self.grad_enabled = True
        self.train_calls: List[bool] = []
        self.req_grad_calls: List[bool] = []

    def train(self, mode: bool = True) -> "_FakeModel":
        self.training = bool(mode)
        self.train_calls.append(bool(mode))
        return self

    def eval(self) -> "_FakeModel":
        return self.train(False)

    def requires_grad_(self, mode: bool = True) -> "_FakeModel":
        self.grad_enabled = bool(mode)
        self.req_grad_calls.append(bool(mode))
        return self

    def state_dict(self) -> Dict[str, Any]:
        return {"variant": self.variant, "w": self.w, "b": self.b}


class _FakeDurationBackend:
    """Pure-Python backend verifying ordering, mode/grad prep, cloning, and manifests."""

    def __init__(
        self,
        *,
        fail_stage: Optional[str] = None,
        bad_param_variant: Optional[str] = None,
        disable_grad_in_ckpt: bool = False,
    ) -> None:
        self.fail_stage = fail_stage
        self.bad_param_variant = bad_param_variant
        self.disable_grad_in_ckpt = disable_grad_in_ckpt
        self.events: List[str] = []
        self.fit_calls: List[Dict[str, Any]] = []
        self.build_calls: List[Tuple[str, int]] = []
        self.godas_opened = False
        self.weights_ready_before_godas = False
        self.last_run_dir: Optional[Path] = None
        self.expected_weight_files: Tuple[str, ...] = ()
        self.saved_models: Dict[str, _FakeModel] = {}
        self.pre_save_model_states: Dict[str, Tuple[bool, bool]] = {}

    def get_versions(self) -> Dict[str, Optional[str]]:
        return {"python": "3.9.0", "torch": "fake", "numpy": "fake", "scipy": None}

    def configure_runtime(self, threads: int, seed: int) -> None:
        self.events.append(f"configure:{threads}:{seed}")

    def build_model(self, variant: str, seed: int) -> Tuple[_FakeModel, int]:
        self.events.append(f"build:{variant}:{seed}")
        self.build_calls.append((variant, seed))
        n_params = 12345 if self.bad_param_variant == variant else td.EXPECTED_PARAMETERS
        return _FakeModel(variant, seed), n_params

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
        n = len(train_grid._rows_for(source, task, smoke))
        xs = [float((i % 7) - 3) * 0.2 for i in range(n)]
        ys = [float((i % 5) - 2) * 0.3 for i in range(n)]
        return xs, ys, n

    def load_godas(
        self,
        data_dir: Path,
        task: train_grid.GridTask,
    ) -> Tuple[List[float], List[float], int]:
        self.godas_opened = True
        self.events.append("load:GODAS")
        if self.last_run_dir is not None and self.expected_weight_files:
            self.weights_ready_before_godas = all(
                (self.last_run_dir / fn).is_file() and (self.last_run_dir / fn).stat().st_size > 0
                for fn in self.expected_weight_files
            )
        n = djf.GODAS_EVAL_ROWS
        xs = [float((i % 9) - 4) * 0.15 for i in range(n)]
        ys = [float((i % 6) - 2.5) * 0.25 for i in range(n)]
        return xs, ys, n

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
        self.events.append(f"fit:{stage_name}:ep={epochs}:seed={order_seed}")
        self.fit_calls.append(
            {
                "stage": stage_name,
                "variant": model.variant,
                "epochs": epochs,
                "lr": lr,
                "batch_size": batch_size,
                "weight_decay": weight_decay,
                "grad_clip": grad_clip,
                "order_seed": order_seed,
                "checkpoint_epochs": tuple(checkpoint_epochs),
                "start_w": model.w,
                "entry_training": model.training,
                "entry_grad_enabled": model.grad_enabled,
                "entry_train_calls": list(model.train_calls),
                "entry_req_grad_calls": list(model.req_grad_calls),
            }
        )
        if self.fail_stage == stage_name:
            raise RuntimeError(f"Injected failure at {stage_name}")

        # Differentiate drop_tf vs fno_tf updates deterministically.
        step_scale = 0.013 if model.variant == td.DROP_VARIANT else 0.01
        model.train(True)
        ckpt_set = set(int(e) for e in checkpoint_epochs)
        losses: List[float] = []
        for ep in range(1, int(epochs) + 1):
            model.w += step_scale * ep
            model.b -= 0.001
            losses.append(1.0 / float(ep + 1))
            if on_checkpoint is not None and ep in ckpt_set:
                # Mirror real LeadControlsBackend.fit_stage: callback runs in eval() mode.
                was_training = model.training
                was_grad = model.grad_enabled
                try:
                    model.eval()
                    if self.disable_grad_in_ckpt:
                        model.requires_grad_(False)
                    on_checkpoint(ep, model)
                finally:
                    model.requires_grad_(was_grad)
                    model.train(was_training)
        return losses

    def freeze_and_save_weights(
        self,
        models: Mapping[str, _FakeModel],
        run_dir: Path,
        keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, str]:
        self.last_run_dir = Path(run_dir)
        key_list = tuple(keys) if keys is not None else tuple(models.keys())
        self.expected_weight_files = tuple(f"{k}.pt" for k in key_list)
        self.events.append(f"save:weights:{len(key_list)}")
        if self.fail_stage == "weights":
            (self.last_run_dir / ".plain08_pre.pt.tmp").write_bytes(b"partial")
            raise RuntimeError("Injected weights save failure")
        saved: Dict[str, str] = {}
        for key in key_list:
            net = models[key]
            # Record state immediately BEFORE freeze_and_save_weights freezes the model.
            self.pre_save_model_states[key] = (net.training, net.grad_enabled)
            net.eval()
            net.requires_grad_(False)
            self.saved_models[key] = deepcopy(net)
            fname = f"{key}.pt"
            (self.last_run_dir / fname).write_text(
                json.dumps(net.state_dict(), sort_keys=True), encoding="utf-8"
            )
            saved[key] = fname
        return saved

    def extract_truth(self, dataset: Tuple[List[float], List[float], int]) -> List[float]:
        return [float(v) for v in dataset[1]]

    def predict(
        self,
        model: _FakeModel,
        dataset: Tuple[List[float], List[float], int],
        batch_size: int,
    ) -> List[float]:
        self.events.append(f"predict:{model.variant}")
        return [float(model.w * x + model.b) for x in dataset[0]]

    def save_predictions_npz(
        self,
        path: Path,
        years: Sequence[int],
        truth: Sequence[float],
        preds: Mapping[str, Sequence[float]],
        keys: Sequence[str],
    ) -> None:
        self.events.append(f"save:predictions:{len(keys)}")
        if self.fail_stage == "predictions":
            (Path(path).parent / f".{Path(path).name}.tmp").write_bytes(b"partial")
            raise RuntimeError("Injected predictions save failure")
        payload = {
            "years": [int(y) for y in years],
            "truth": [float(v) for v in truth],
            "keys": list(keys),
            "preds": {k: [float(v) for v in preds[k]] for k in keys},
        }
        Path(path).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _load_json_strict(path: Path) -> Any:
    def _reject(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant: {tok!r}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)


class TestTrainDurationStdlib(unittest.TestCase):
    """Pure-stdlib tests (no numpy, scipy, or torch required)."""

    def test_task_boundaries_all_396_and_validation(self) -> None:
        self.assertEqual(td.MIN_TASK_ID, 432)
        self.assertEqual(td.MAX_TASK_ID, 827)
        self.assertEqual(td.N_TASKS, 396)
        self.assertEqual(td.OLD_DROP24_LEADS, (15, 18, 21, 23))
        self.assertEqual(td.EXTRA_DROP24_LEADS, (13, 14, 16, 17, 19, 20, 22))
        self.assertEqual(set(td.OLD_DROP24_LEADS) & set(td.EXTRA_DROP24_LEADS), set())
        self.assertEqual(
            set(td.OLD_DROP24_LEADS) | set(td.EXTRA_DROP24_LEADS),
            set(range(13, 24)),
        )

        seen = set()
        for tid in range(td.MIN_TASK_ID, td.MAX_TASK_ID + 1):
            task = td.decode_duration_task(tid)
            self.assertEqual(task, train_grid.decode_task(tid))
            self.assertIn(task.lead, range(13, 24))
            self.assertIn(task.month, range(1, 13))
            self.assertIn(task.seed, (42, 43, 44))
            seen.add((task.lead, task.month, task.seed))
        self.assertEqual(len(seen), 396)

        self.assertEqual(train_grid.run_dir_name(td.decode_duration_task(432)), "L13-M01-S42")
        self.assertEqual(train_grid.run_dir_name(td.decode_duration_task(513)), "L15-M04-S42")
        self.assertEqual(train_grid.run_dir_name(td.decode_duration_task(827)), "L23-M12-S44")

        for bad_id in (-1, 0, 36, 431, 828, 999, True, False, 432.0, 500.5, "432", None):
            with self.assertRaises(ValueError):
                td.decode_duration_task(bad_id)  # type: ignore[arg-type]

        for bad_lead in (0, 1, 12, 24, True, False, "15", 15.0):
            with self.assertRaises(ValueError):
                td.needs_drop24(bad_lead)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                td.active_keys_for_lead(bad_lead)  # type: ignore[arg-type]

        for lead in td.OLD_DROP24_LEADS:
            self.assertFalse(td.needs_drop24(lead))
            self.assertEqual(td.active_keys_for_lead(lead), td.OLD_KEYS)
        for lead in td.EXTRA_DROP24_LEADS:
            self.assertTrue(td.needs_drop24(lead))
            self.assertEqual(td.active_keys_for_lead(lead), td.EXTRA_KEYS)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            data_dir = Path(tmpdir) / "data"
            for bad_threads in (0, -1, True, False, 1.5, "1"):
                with self.assertRaises(ValueError):
                    td.run_task(432, out_root, data_dir, threads=bad_threads, backend=_FakeDurationBackend())  # type: ignore[arg-type]
            for kwargs in (
                {"pre_short_epochs": 0},
                {"pre_long_epochs": 0},
                {"ft_epochs": 0},
                {"pre_short_epochs": 8, "pre_long_epochs": 8},
                {"pre_short_epochs": 10, "pre_long_epochs": 8},
                {"pre_short_epochs": True},
                {"ft_epochs": False},
            ):
                with self.assertRaises(ValueError):
                    td.run_task(432, out_root, data_dir, backend=_FakeDurationBackend(), **kwargs)  # type: ignore[arg-type]
            self.assertFalse(out_root.exists())

    def test_cli_parser_defaults_boundaries_and_main(self) -> None:
        parser = td.build_arg_parser()
        args_default = parser.parse_args(["--task-id", "432"])
        self.assertEqual(args_default.task_id, 432)
        self.assertEqual(args_default.out_root, Path("runs/duration-v1"))
        self.assertEqual(args_default.data, Path("data"))
        self.assertEqual(args_default.threads, 1)

        args_custom = parser.parse_args(
            ["--task-id", "827", "--out-root", "custom/out", "--data", "custom/data", "--threads", "4"]
        )
        self.assertEqual(args_custom.task_id, 827)
        self.assertEqual(args_custom.out_root, Path("custom/out"))
        self.assertEqual(args_custom.data, Path("custom/data"))
        self.assertEqual(args_custom.threads, 4)

        for bad_argv in (
            [],
            ["--task-id", "431"],
            ["--task-id", "828"],
            ["--task-id", "-1"],
            ["--task-id", "abc"],
            ["--task-id", "432.0"],
            ["--task-id", "432", "--threads", "0"],
            ["--task-id", "432", "--threads", "-2"],
            ["--task-id", "432", "--threads", "abc"],
        ):
            with self.assertRaises(SystemExit):
                parser.parse_args(bad_argv)

        with mock.patch.object(td, "run_task", return_value={"status": "completed"}) as mocked:
            rc = td.main(["--task-id", "513", "--out-root", "o", "--data", "d", "--threads", "2"])
            self.assertEqual(rc, 0)
            mocked.assert_called_once_with(
                task_id=513,
                out_root=Path("o"),
                data_dir=Path("d"),
                threads=2,
            )

    def _assert_manifest_contract(
        self,
        rec: Dict[str, Any],
        run_dir: Path,
        *,
        task_id: int,
        lead: int,
        month: int,
        season: str,
        seed: int,
        has_drop24: bool,
        threads: int,
    ) -> None:
        disk_rec = _load_json_strict(run_dir / "run.json")
        self.assertEqual(disk_rec, rec)

        active_keys = td.EXTRA_KEYS if has_drop24 else td.OLD_KEYS
        self.assertEqual(rec["schema_version"], "duration_v1")
        self.assertEqual(rec["status"], "completed")
        self.assertEqual(rec["task_id"], task_id)
        self.assertEqual(rec["lead"], lead)
        self.assertEqual(rec["month"], month)
        self.assertEqual(rec["season"], season)
        self.assertEqual(rec["seed"], seed)
        self.assertEqual(rec["parameters"], 75155)
        self.assertEqual(rec["months"], 3)
        self.assertEqual(rec["n_eval"], 34)
        self.assertEqual(rec["n_train"], {"CMIP5": 2961, "SODA": 100})
        self.assertEqual(rec["pre_epochs"], {"plain": 8, "drop": 24 if has_drop24 else 8})
        self.assertEqual(rec["ft_epochs"], 10)
        self.assertEqual(rec["pre_lr"], 0.002)
        self.assertEqual(rec["ft_lr"], 0.0005)
        self.assertEqual(rec["pre_batch_size"], 128)
        self.assertEqual(rec["ft_batch_size"], 20)
        self.assertEqual(rec["weight_decay"], 0.0001)
        self.assertEqual(rec["grad_clip"], 1.0)
        self.assertEqual(rec["threads"], threads)
        self.assertIs(rec["weights_saved_before_eval"], True)
        self.assertIs(rec["include_drop24"], has_drop24)
        self.assertEqual(rec["predictions_file"], "predictions.npz")
        self.assertEqual(rec["variants"], {"plain": "fno_tf", "drop": "drop_tf"})
        self.assertIn("versions", rec)
        self.assertIn("slurm_job_id", rec)
        self.assertIn("slurm_array_task_id", rec)

        exp_mse_keys = {"plain_pre", "drop_pre", "plain08_ft", "drop08_ft"}
        if has_drop24:
            exp_mse_keys.add("drop24_ft")
        self.assertEqual(set(rec["train_mse"].keys()), exp_mse_keys)
        self.assertEqual(len(rec["train_mse"]["plain_pre"]), 8)
        self.assertEqual(len(rec["train_mse"]["drop_pre"]), 24 if has_drop24 else 8)
        self.assertEqual(len(rec["train_mse"]["plain08_ft"]), 10)
        self.assertEqual(len(rec["train_mse"]["drop08_ft"]), 10)
        if has_drop24:
            self.assertEqual(len(rec["train_mse"]["drop24_ft"]), 10)
        else:
            self.assertNotIn("drop24_ft", rec["train_mse"])

        self.assertEqual(set(rec["elapsed_seconds"].keys()), exp_mse_keys | {"eval", "total"})

        expected_weights = {k: f"{k}.pt" for k in active_keys}
        self.assertEqual(rec["weights"], expected_weights)
        self.assertEqual(set(rec["weight_sha256"].keys()), set(active_keys))
        for k, fname in expected_weights.items():
            wp = run_dir / fname
            self.assertTrue(wp.is_file())
            self.assertEqual(rec["weight_sha256"][k], sha256(wp.read_bytes()).hexdigest())
            self.assertIsNotNone(_HEX64.match(rec["weight_sha256"][k]))

        pred_path = run_dir / "predictions.npz"
        self.assertTrue(pred_path.is_file())
        self.assertEqual(
            rec["output_sha256"],
            {"predictions.npz": sha256(pred_path.read_bytes()).hexdigest()},
        )

        expected_code_keys = {
            "scripts/train_duration.py",
            "scripts/train_djf.py",
            "scripts/train_grid.py",
            "scripts/lead_controls.py",
            "models/lead_controls.py",
            "models/factorial.py",
        }
        self.assertEqual(set(rec["code_sha256"].keys()), expected_code_keys)
        for rel, digest in rec["code_sha256"].items():
            self.assertEqual(digest, sha256((REPO_ROOT / rel).read_bytes()).hexdigest())

        # Verify exact set of files in run_dir (no stray .pt or .tmp files).
        expected_dir_files = set(expected_weights.values()) | {"predictions.npz", "run.json"}
        self.assertEqual({p.name for p in run_dir.iterdir()}, expected_dir_files)

    def test_old_lead_4_keys_ordering_and_isolation(self) -> None:
        # L15-M04-S42 -> task_id=513 (old lead: 4 active keys, no drop24).
        tid = train_grid.encode_task(15, 4, 42)
        self.assertEqual(tid, 513)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "duration-v1"
            be = _FakeDurationBackend()
            rec = td.run_task(tid, out_root, Path(tmpdir) / "data", threads=1, backend=be)
            run_dir = out_root / "L15-M04-S42"

            self._assert_manifest_contract(
                rec,
                run_dir,
                task_id=513,
                lead=15,
                month=4,
                season="AMJ",
                seed=42,
                has_drop24=False,
                threads=1,
            )
            self.assertTrue(be.godas_opened)
            self.assertTrue(be.weights_ready_before_godas)
            self.assertEqual(be.build_calls, [("fno_tf", 42), ("drop_tf", 42)])

            # Strict event ordering: CMIP5 -> plain_pre -> drop_pre -> SODA -> FTs -> save weights -> GODAS -> preds.
            self.assertEqual(
                be.events[:10],
                [
                    "configure:1:42",
                    "load:CMIP5:smoke=False",
                    "build:fno_tf:42",
                    "fit:plain_pre:ep=8:seed=42",
                    "build:drop_tf:42",
                    "fit:drop_pre:ep=8:seed=42",
                    "load:SODA:smoke=False",
                    "fit:plain08_ft:ep=10:seed=43",
                    "fit:drop08_ft:ep=10:seed=43",
                    "save:weights:4",
                ],
            )
            self.assertEqual(be.events[10], "load:GODAS")
            self.assertEqual(be.events[-1], "save:predictions:4")

            # Verify hyperparameters, batch order seeds, and snapshot isolation.
            self.assertEqual(len(be.fit_calls), 4)
            plain_pre, drop_pre, plain_ft, drop_ft = be.fit_calls
            self.assertEqual(plain_pre["checkpoint_epochs"], ())
            self.assertEqual(drop_pre["checkpoint_epochs"], ())
            self.assertEqual(plain_pre["lr"], 0.002)
            self.assertEqual(drop_pre["lr"], 0.002)
            self.assertEqual(plain_ft["lr"], 0.0005)
            self.assertEqual(drop_ft["lr"], 0.0005)
            self.assertEqual(plain_pre["batch_size"], 128)
            self.assertEqual(plain_ft["batch_size"], 20)
            self.assertEqual(plain_pre["weight_decay"], 0.0001)
            self.assertEqual(plain_pre["grad_clip"], 1.0)
            self.assertEqual(plain_pre["order_seed"], 42)
            self.assertEqual(drop_pre["order_seed"], 42)
            self.assertEqual(plain_ft["order_seed"], 43)
            self.assertEqual(drop_ft["order_seed"], 43)
            self.assertEqual(plain_pre["start_w"], drop_pre["start_w"])

            w0 = 0.25
            w_plain08 = w0 + 0.01 * sum(range(1, 9))
            w_drop08 = w0 + 0.013 * sum(range(1, 9))
            w_plain_ft = w_plain08 + 0.01 * sum(range(1, 11))
            w_drop_ft = w_drop08 + 0.013 * sum(range(1, 11))
            self.assertAlmostEqual(be.saved_models["plain08_pre"].w, w_plain08, places=12)
            self.assertAlmostEqual(be.saved_models["plain08_ft"].w, w_plain_ft, places=12)
            self.assertAlmostEqual(be.saved_models["drop08_pre"].w, w_drop08, places=12)
            self.assertAlmostEqual(be.saved_models["drop08_ft"].w, w_drop_ft, places=12)
            self.assertAlmostEqual(plain_ft["start_w"], w_plain08, places=12)
            self.assertAlmostEqual(drop_ft["start_w"], w_drop08, places=12)

            for call in (plain_ft, drop_ft):
                self.assertTrue(call["entry_training"])
                self.assertTrue(call["entry_grad_enabled"])
                self.assertEqual(call["entry_req_grad_calls"][-1], True)
                self.assertEqual(call["entry_train_calls"][-1], True)

            for key in td.OLD_KEYS:
                self.assertFalse(be.saved_models[key].training)
                self.assertFalse(be.saved_models[key].grad_enabled)

    def test_extra_lead_6_keys_callback_eval_prepare_and_isolation(self) -> None:
        # L13-M01-S44 -> task_id=434 (extra lead: 6 active keys, with drop24).
        tid = train_grid.encode_task(13, 1, 44)
        self.assertEqual(tid, 434)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "duration-v1"
            be = _FakeDurationBackend(disable_grad_in_ckpt=True)
            rec = td.run_task(tid, out_root, Path(tmpdir) / "data", threads=2, backend=be)
            run_dir = out_root / "L13-M01-S44"

            self._assert_manifest_contract(
                rec,
                run_dir,
                task_id=434,
                lead=13,
                month=1,
                season="JFM",
                seed=44,
                has_drop24=True,
                threads=2,
            )
            self.assertTrue(be.godas_opened)
            self.assertTrue(be.weights_ready_before_godas)

            self.assertEqual(
                be.events[:11],
                [
                    "configure:2:44",
                    "load:CMIP5:smoke=False",
                    "build:fno_tf:44",
                    "fit:plain_pre:ep=8:seed=44",
                    "build:drop_tf:44",
                    "fit:drop_pre:ep=24:seed=44",
                    "load:SODA:smoke=False",
                    "fit:plain08_ft:ep=10:seed=45",
                    "fit:drop08_ft:ep=10:seed=45",
                    "fit:drop24_ft:ep=10:seed=45",
                    "save:weights:6",
                ],
            )
            self.assertEqual(be.events[11], "load:GODAS")
            self.assertEqual(be.events[-1], "save:predictions:6")

            self.assertEqual(len(be.fit_calls), 5)
            plain_pre, drop_pre, plain_ft, drop08_ft, drop24_ft = be.fit_calls
            self.assertEqual(drop_pre["epochs"], 24)
            self.assertEqual(drop_pre["checkpoint_epochs"], (8,))
            self.assertEqual(drop24_ft["order_seed"], 45)

            # Verify snapshot isolation across all 6 models.
            w0 = 0.25 + 0.01 * (44 - 42)
            w_plain08 = w0 + 0.01 * sum(range(1, 9))
            w_drop08 = w0 + 0.013 * sum(range(1, 9))
            w_drop24 = w0 + 0.013 * sum(range(1, 25))
            w_plain_ft = w_plain08 + 0.01 * sum(range(1, 11))
            w_drop08_ft = w_drop08 + 0.013 * sum(range(1, 11))
            w_drop24_ft = w_drop24 + 0.013 * sum(range(1, 11))

            self.assertAlmostEqual(be.saved_models["plain08_pre"].w, w_plain08, places=12)
            self.assertAlmostEqual(be.saved_models["plain08_ft"].w, w_plain_ft, places=12)
            self.assertAlmostEqual(be.saved_models["drop08_pre"].w, w_drop08, places=12)
            self.assertAlmostEqual(be.saved_models["drop08_ft"].w, w_drop08_ft, places=12)
            self.assertAlmostEqual(be.saved_models["drop24_pre"].w, w_drop24, places=12)
            self.assertAlmostEqual(be.saved_models["drop24_ft"].w, w_drop24_ft, places=12)

            # drop24_ft must start from drop24_pre (NOT from drop08_ft).
            self.assertAlmostEqual(drop08_ft["start_w"], w_drop08, places=12)
            self.assertAlmostEqual(drop24_ft["start_w"], w_drop24, places=12)
            self.assertNotAlmostEqual(drop24_ft["start_w"], w_drop08_ft, places=6)

            # CRITICAL callback eval() -> _prepare_for_finetune contract:
            # 1. drop08_pre snapshot itself remained untouched (training=False, grad_enabled=False from ckpt).
            self.assertEqual(be.pre_save_model_states["drop08_pre"], (False, False))
            # 2. Before EVERY fine-tuning stage, cloned model had requires_grad_(True) and train(True) called.
            for call in (plain_ft, drop08_ft, drop24_ft):
                self.assertTrue(call["entry_training"])
                self.assertTrue(call["entry_grad_enabled"])
                self.assertEqual(call["entry_req_grad_calls"][-1], True)
                self.assertEqual(call["entry_train_calls"][-1], True)

            for key in td.EXTRA_KEYS:
                self.assertFalse(be.saved_models[key].training)
                self.assertFalse(be.saved_models[key].grad_enabled)

    def test_no_overwrite_failure_archiving_and_param_count_guard(self) -> None:
        tid_ok = train_grid.encode_task(18, 12, 42)
        tid_fail_w = train_grid.encode_task(14, 6, 43)
        tid_fail_p = train_grid.encode_task(21, 9, 44)
        tid_bad_param = train_grid.encode_task(13, 2, 42)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "duration-v1"
            data_dir = Path(tmpdir) / "data"

            # Completed run + no-overwrite check.
            td.run_task(tid_ok, out_root, data_dir, backend=_FakeDurationBackend())
            ok_dir = out_root / train_grid.run_dir_name(td.decode_duration_task(tid_ok))
            orig_json = (ok_dir / "run.json").read_text(encoding="utf-8")
            with self.assertRaises(FileExistsError):
                td.run_task(tid_ok, out_root, data_dir, backend=_FakeDurationBackend())
            self.assertFalse((ok_dir / "failed.json").exists())
            self.assertEqual((ok_dir / "run.json").read_text(encoding="utf-8"), orig_json)

            # Mid-run failure during weights save cleans *.tmp, writes failed.json, never run.json.
            with self.assertRaises(RuntimeError):
                td.run_task(
                    tid_fail_w,
                    out_root,
                    data_dir,
                    backend=_FakeDurationBackend(fail_stage="weights"),
                )
            fail_w_dir = out_root / train_grid.run_dir_name(td.decode_duration_task(tid_fail_w))
            self.assertTrue((fail_w_dir / "failed.json").is_file())
            self.assertFalse((fail_w_dir / "run.json").exists())
            self.assertFalse(any(p.name.endswith(".tmp") for p in fail_w_dir.iterdir()))
            failed_w = _load_json_strict(fail_w_dir / "failed.json")
            self.assertEqual(failed_w["status"], "failed")
            self.assertEqual(failed_w["task_id"], tid_fail_w)
            self.assertIn("Injected weights save failure", failed_w["error"])

            # Mid-run failure during predictions save cleans *.tmp, writes failed.json, never run.json.
            with self.assertRaises(RuntimeError):
                td.run_task(
                    tid_fail_p,
                    out_root,
                    data_dir,
                    backend=_FakeDurationBackend(fail_stage="predictions"),
                )
            fail_p_dir = out_root / train_grid.run_dir_name(td.decode_duration_task(tid_fail_p))
            self.assertTrue((fail_p_dir / "failed.json").is_file())
            self.assertFalse((fail_p_dir / "run.json").exists())
            self.assertFalse(any(p.name.endswith(".tmp") for p in fail_p_dir.iterdir()))

            # Wrong parameter count rejected and archived as failed.json.
            with self.assertRaises(ValueError):
                td.run_task(
                    tid_bad_param,
                    out_root,
                    data_dir,
                    backend=_FakeDurationBackend(bad_param_variant="drop_tf"),
                )
            bad_p_dir = out_root / train_grid.run_dir_name(td.decode_duration_task(tid_bad_param))
            self.assertTrue((bad_p_dir / "failed.json").is_file())
            self.assertFalse((bad_p_dir / "run.json").exists())


def _load_state_dict(path: Path) -> Dict[str, Any]:
    import torch

    try:
        sd = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(str(path), map_location="cpu")
    return sd


class _SyntheticDurationBackend(td.DurationBackend):
    """Lightweight DurationBackend subclass overriding only data loading (no scipy needed)."""

    def __init__(self, repo_root: Path = REPO_ROOT, cmip_rows: int = 16, soda_rows: int = 10) -> None:
        super().__init__(repo_root=repo_root)
        self.cmip_rows = int(cmip_rows)
        self.soda_rows = int(soda_rows)

    def _make_tensor_dataset(self, n_rows: int, seed_offset: int) -> Tuple[Any, Any, int]:
        import torch

        gen = torch.Generator().manual_seed(seed_offset)
        x = torch.randn((n_rows, train_grid.MONTHS, 2, 24, 72), generator=gen, dtype=torch.float32) * 0.5
        y = x.mean(dim=(1, 2, 3, 4)) + 0.25 * torch.randn((n_rows,), generator=gen, dtype=torch.float32)
        return x, y, int(n_rows)

    def load_training_source(
        self,
        data_dir: Path,
        source: str,
        task: train_grid.GridTask,
        smoke: bool,
    ) -> Tuple[Any, Any, int]:
        if source == "CMIP5":
            return self._make_tensor_dataset(self.cmip_rows, 10000 + task.lead * 100 + task.month)
        if source == "SODA":
            return self._make_tensor_dataset(self.soda_rows, 20000 + task.lead * 100 + task.month)
        raise ValueError(f"Unsupported training source: {source!r}")

    def load_godas(
        self,
        data_dir: Path,
        task: train_grid.GridTask,
    ) -> Tuple[Any, Any, int]:
        return self._make_tensor_dataset(djf.GODAS_EVAL_ROWS, 30000 + task.lead * 100 + task.month)


class TestTrainDurationTorchSynthetic(unittest.TestCase):
    """Real CPU PyTorch/NumPy tests using synthetic tensors (no scipy or real climate data)."""

    @classmethod
    def setUpClass(cls) -> None:
        if not (HAS_TORCH and HAS_NUMPY):
            raise unittest.SkipTest("PyTorch and NumPy are required for synthetic CPU torch tests")

    def _patched_sources(self, cmip_rows: int = 16, soda_rows: int = 10) -> Dict[str, Dict[str, Any]]:
        return {
            "CMIP5": dict(train_grid.SOURCES["CMIP5"], rows=cmip_rows, segment=8),
            "SODA": dict(train_grid.SOURCES["SODA"], rows=soda_rows, segment=soda_rows),
            "GODAS": dict(train_grid.SOURCES["GODAS"], rows=36, segment=36),
        }

    def test_initial_weight_parity_and_parameter_count(self) -> None:
        import torch

        be = _SyntheticDurationBackend(repo_root=REPO_ROOT)
        be.configure_runtime(1, 42)
        m_plain, n_plain = be.build_model(td.PLAIN_VARIANT, 42)
        m_drop, n_drop = be.build_model(td.DROP_VARIANT, 42)

        self.assertEqual(n_plain, 75155)
        self.assertEqual(n_drop, 75155)
        sd_plain = m_plain.state_dict()
        sd_drop = m_drop.state_dict()
        self.assertEqual(list(sd_plain.keys()), list(sd_drop.keys()))
        for key in sd_plain:
            self.assertTrue(
                torch.equal(sd_plain[key], sd_drop[key]),
                f"Initial weight mismatch between fno_tf and drop_tf in {key}",
            )

    def _assert_state_dicts_differ(self, sd_a: Mapping[str, Any], sd_b: Mapping[str, Any], msg: str) -> None:
        import torch

        self.assertTrue(any(not torch.equal(sd_a[k], sd_b[k]) for k in sd_a), msg)

    def _assert_state_dicts_equal(self, sd_a: Mapping[str, Any], sd_b: Mapping[str, Any], msg: str) -> None:
        import torch

        self.assertEqual(list(sd_a.keys()), list(sd_b.keys()), msg)
        for key in sd_a:
            self.assertTrue(torch.equal(sd_a[key], sd_b[key]), f"{msg} (mismatch in {key})")

    def test_end_to_end_old_and_extra_leads_replay_parity_and_determinism(self) -> None:
        import numpy as np

        old_tid = train_grid.encode_task(15, 4, 42)  # 513, L15-M04-S42 (4 keys)
        extra_tid = train_grid.encode_task(13, 1, 42)  # 432, L13-M01-S42 (6 keys)
        self.assertEqual(old_tid, 513)
        self.assertEqual(extra_tid, 432)

        patched = self._patched_sources(cmip_rows=16, soda_rows=10)
        want_years = np.arange(1984, 2018, dtype=np.int32)

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(train_grid.SOURCES, patched, clear=True):
            root = Path(tmpdir)
            data_dir = root / "data"
            be = _SyntheticDurationBackend(repo_root=REPO_ROOT, cmip_rows=16, soda_rows=10)

            # --- 1. Old lead (L15-M04-S42, 4 keys) ---
            out_old = root / "out_old"
            rec_old = td.run_task(
                old_tid,
                out_old,
                data_dir,
                threads=1,
                pre_short_epochs=2,
                pre_long_epochs=4,
                ft_epochs=2,
                backend=be,
            )
            old_dir = out_old / "L15-M04-S42"
            self.assertEqual(rec_old["status"], "completed")
            self.assertIs(rec_old["include_drop24"], False)
            self.assertEqual(rec_old["pre_epochs"], {"plain": 2, "drop": 2})
            self.assertEqual(
                {p.name for p in old_dir.glob("*.pt")},
                {f"{k}.pt" for k in td.OLD_KEYS},
            )

            with np.load(str(old_dir / "predictions.npz")) as z_old:
                self.assertEqual(set(z_old.files), {"years", "truth"} | set(td.OLD_KEYS))
                self.assertEqual(z_old["years"].dtype, np.int32)
                self.assertTrue(np.array_equal(z_old["years"], want_years))
                for col in ("truth",) + td.OLD_KEYS:
                    self.assertEqual(z_old[col].dtype, np.float64)
                    self.assertEqual(z_old[col].shape, (34,))
                    self.assertTrue(bool(np.isfinite(z_old[col]).all()))

                old_sds = {k: _load_state_dict(old_dir / f"{k}.pt") for k in td.OLD_KEYS}
                self._assert_state_dicts_differ(old_sds["plain08_ft"], old_sds["plain08_pre"], "plain08_ft == plain08_pre")
                self._assert_state_dicts_differ(old_sds["drop08_ft"], old_sds["drop08_pre"], "drop08_ft == drop08_pre")
                self._assert_state_dicts_differ(old_sds["drop08_pre"], old_sds["plain08_pre"], "drop08_pre == plain08_pre")

                old_task = td.decode_duration_task(old_tid)
                godas_old = be.load_godas(data_dir, old_task)
                for k in td.OLD_KEYS:
                    variant = td.PLAIN_VARIANT if k.startswith("plain") else td.DROP_VARIANT
                    m_rep, _ = be.build_model(variant, old_task.seed)
                    m_rep.load_state_dict(old_sds[k], strict=True)
                    rep_pred = np.asarray(be.predict(m_rep, godas_old, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                    self.assertTrue(np.array_equal(rep_pred, z_old[k]), f"Replay mismatch for old-lead {k}")

            # --- 2. Extra lead (L13-M01-S42, 6 keys) ---
            out_a = root / "out_extra_a"
            out_b = root / "out_extra_b"
            rec_a = td.run_task(
                extra_tid,
                out_a,
                data_dir,
                threads=1,
                pre_short_epochs=2,
                pre_long_epochs=4,
                ft_epochs=2,
                backend=be,
            )
            rec_b = td.run_task(
                extra_tid,
                out_b,
                data_dir,
                threads=1,
                pre_short_epochs=2,
                pre_long_epochs=4,
                ft_epochs=2,
                backend=be,
            )
            extra_dir_a = out_a / "L13-M01-S42"
            extra_dir_b = out_b / "L13-M01-S42"

            self.assertEqual(rec_a["status"], "completed")
            self.assertIs(rec_a["include_drop24"], True)
            self.assertEqual(rec_a["pre_epochs"], {"plain": 2, "drop": 4})
            self.assertEqual(rec_a["train_mse"], rec_b["train_mse"])
            self.assertEqual(
                {p.name for p in extra_dir_a.glob("*.pt")},
                {f"{k}.pt" for k in td.EXTRA_KEYS},
            )

            sds_a = {k: _load_state_dict(extra_dir_a / f"{k}.pt") for k in td.EXTRA_KEYS}
            sds_b = {k: _load_state_dict(extra_dir_b / f"{k}.pt") for k in td.EXTRA_KEYS}

            # Single-thread CPU determinism across repeated runs.
            for k in td.EXTRA_KEYS:
                self._assert_state_dicts_equal(sds_a[k], sds_b[k], f"Determinism drift in {k}")

            # Distinct across stages (explicitly including drop08_ft vs drop08_pre after eval() callback).
            for a, b in (
                ("plain08_ft", "plain08_pre"),
                ("drop08_ft", "drop08_pre"),
                ("drop24_pre", "drop08_pre"),
                ("drop24_ft", "drop24_pre"),
                ("drop24_ft", "drop08_ft"),
                ("drop08_pre", "plain08_pre"),
            ):
                self._assert_state_dicts_differ(sds_a[a], sds_a[b], f"Expected {a} != {b}")

            extra_task = td.decode_duration_task(extra_tid)
            cmip_ex = be.load_training_source(data_dir, "CMIP5", extra_task, False)
            soda_ex = be.load_training_source(data_dir, "SODA", extra_task, False)
            godas_ex = be.load_godas(data_dir, extra_task)

            with np.load(str(extra_dir_a / "predictions.npz")) as z_a, np.load(str(extra_dir_b / "predictions.npz")) as z_b:
                self.assertEqual(set(z_a.files), {"years", "truth"} | set(td.EXTRA_KEYS))
                self.assertEqual(z_a["years"].dtype, np.int32)
                self.assertTrue(np.array_equal(z_a["years"], want_years))
                for col in ("truth",) + td.EXTRA_KEYS:
                    self.assertEqual(z_a[col].dtype, np.float64)
                    self.assertEqual(z_a[col].shape, (34,))
                    self.assertTrue(bool(np.isfinite(z_a[col]).all()))
                    self.assertTrue(np.array_equal(z_a[col], z_b[col]), f"Determinism drift in npz[{col}]")

                # Weight replay matches predictions.npz.
                for k in td.EXTRA_KEYS:
                    variant = td.PLAIN_VARIANT if k.startswith("plain") else td.DROP_VARIANT
                    m_rep, _ = be.build_model(variant, extra_task.seed)
                    m_rep.load_state_dict(sds_a[k], strict=True)
                    rep_pred = np.asarray(be.predict(m_rep, godas_ex, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                    self.assertTrue(np.array_equal(rep_pred, z_a[k]), f"Replay mismatch for extra-lead {k}")

                # --- 3. RNG non-disturbance & standalone trajectory parity ---
                reg = {"weight_decay": djf.DEFAULT_WEIGHT_DECAY, "grad_clip": djf.DEFAULT_GRAD_CLIP}

                # 3a. Uncheckpointed drop_tf 4-epoch pretrain + 2-epoch FT == drop24_pre & drop24_ft.
                be.configure_runtime(1, extra_task.seed)
                m_d24, _ = be.build_model(td.DROP_VARIANT, extra_task.seed)
                be.fit_stage(
                    m_d24, cmip_ex, "ref_drop24_pre", 4, djf.DEFAULT_PRE_LR,
                    djf.DEFAULT_PRE_BATCH_SIZE, order_seed=extra_task.seed,
                    checkpoint_epochs=(), on_checkpoint=None, **reg,
                )
                self._assert_state_dicts_equal(sds_a["drop24_pre"], m_d24.state_dict(), "drop24_pre RNG drift")
                pred_d24_pre = np.asarray(be.predict(m_d24, godas_ex, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                self.assertTrue(np.array_equal(z_a["drop24_pre"], pred_d24_pre))

                be.fit_stage(
                    m_d24, soda_ex, "ref_drop24_ft", 2, djf.DEFAULT_FT_LR,
                    djf.DEFAULT_FT_BATCH_SIZE, order_seed=extra_task.seed + 1,
                    checkpoint_epochs=(), on_checkpoint=None, **reg,
                )
                self._assert_state_dicts_equal(sds_a["drop24_ft"], m_d24.state_dict(), "drop24_ft RNG drift")
                pred_d24_ft = np.asarray(be.predict(m_d24, godas_ex, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                self.assertTrue(np.array_equal(z_a["drop24_ft"], pred_d24_ft))

                # 3b. Standalone drop_tf 2-epoch pretrain + 2-epoch FT == drop08_pre & drop08_ft.
                be.configure_runtime(1, extra_task.seed)
                m_d08, _ = be.build_model(td.DROP_VARIANT, extra_task.seed)
                be.fit_stage(
                    m_d08, cmip_ex, "ref_drop08_pre", 2, djf.DEFAULT_PRE_LR,
                    djf.DEFAULT_PRE_BATCH_SIZE, order_seed=extra_task.seed,
                    checkpoint_epochs=(), on_checkpoint=None, **reg,
                )
                self._assert_state_dicts_equal(sds_a["drop08_pre"], m_d08.state_dict(), "drop08_pre parity drift")
                pred_d08_pre = np.asarray(be.predict(m_d08, godas_ex, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                self.assertTrue(np.array_equal(z_a["drop08_pre"], pred_d08_pre))

                be.fit_stage(
                    m_d08, soda_ex, "ref_drop08_ft", 2, djf.DEFAULT_FT_LR,
                    djf.DEFAULT_FT_BATCH_SIZE, order_seed=extra_task.seed + 1,
                    checkpoint_epochs=(), on_checkpoint=None, **reg,
                )
                self._assert_state_dicts_equal(sds_a["drop08_ft"], m_d08.state_dict(), "drop08_ft parity drift")
                pred_d08_ft = np.asarray(be.predict(m_d08, godas_ex, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                self.assertTrue(np.array_equal(z_a["drop08_ft"], pred_d08_ft))

                # 3c. Standalone fno_tf 2-epoch pretrain + 2-epoch FT == plain08_pre & plain08_ft.
                be.configure_runtime(1, extra_task.seed)
                m_p08, _ = be.build_model(td.PLAIN_VARIANT, extra_task.seed)
                be.fit_stage(
                    m_p08, cmip_ex, "ref_plain08_pre", 2, djf.DEFAULT_PRE_LR,
                    djf.DEFAULT_PRE_BATCH_SIZE, order_seed=extra_task.seed,
                    checkpoint_epochs=(), on_checkpoint=None, **reg,
                )
                self._assert_state_dicts_equal(sds_a["plain08_pre"], m_p08.state_dict(), "plain08_pre parity drift")
                pred_p08_pre = np.asarray(be.predict(m_p08, godas_ex, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                self.assertTrue(np.array_equal(z_a["plain08_pre"], pred_p08_pre))

                be.fit_stage(
                    m_p08, soda_ex, "ref_plain08_ft", 2, djf.DEFAULT_FT_LR,
                    djf.DEFAULT_FT_BATCH_SIZE, order_seed=extra_task.seed + 1,
                    checkpoint_epochs=(), on_checkpoint=None, **reg,
                )
                self._assert_state_dicts_equal(sds_a["plain08_ft"], m_p08.state_dict(), "plain08_ft parity drift")
                pred_p08_ft = np.asarray(be.predict(m_p08, godas_ex, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                self.assertTrue(np.array_equal(z_a["plain08_ft"], pred_p08_ft))


if __name__ == "__main__":
    unittest.main()
