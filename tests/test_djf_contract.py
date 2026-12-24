"""Pure Python 3.9 stdlib contract tests for scripts/train_djf.py and scripts/train_djf.sh.

Strictly avoids importing torch, numpy, scipy, or models.factorial so the suite
can run in any Python 3.9 standard-library environment.
"""

import ast
import copy
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_djf  # noqa: E402


EXPECTED_RUN_JSON_KEYS = {
    "schema_version",
    "status",
    "task_id",
    "spatial",
    "temporal",
    "seed",
    "season",
    "target_column",
    "input_slice",
    "months",
    "lead",
    "parameters",
    "pre_epochs",
    "ft_epochs",
    "pre_batch_size",
    "ft_batch_size",
    "pre_lr",
    "ft_lr",
    "weight_decay",
    "grad_clip",
    "smoke",
    "synthetic",
    "weights",
    "weights_saved_before_eval",
    "n_train",
    "train_mse",
    "elapsed_seconds",
    "code_sha256",
    "versions",
    "slurm_job_id",
    "slurm_array_task_id",
    "error",
}


class FakeModel:
    """Pure-stdlib stand-in for SeasonalForecaster."""

    def __init__(self, weights: Sequence[float]) -> None:
        self.weights: List[float] = [float(w) for w in weights]
        self.training: bool = True
        self.requires_grad: bool = True

    def eval(self) -> "FakeModel":
        self.training = False
        return self

    def requires_grad_(self, flag: bool) -> "FakeModel":
        self.requires_grad = bool(flag)
        return self


class FakeBackend:
    """Pure-stdlib training/data backend for verifying M2 orchestration contracts."""

    def __init__(
        self,
        expected_run_dir: Path,
        *,
        fail_at: Optional[str] = None,
        return_nan_mse_stage: Optional[str] = None,
        forbid_godas: bool = False,
    ) -> None:
        self.expected_run_dir = Path(expected_run_dir)
        self.fail_at = fail_at
        self.return_nan_mse_stage = return_nan_mse_stage
        self.forbid_godas = forbid_godas

        self.events: List[str] = []
        self.loaded_sources: List[Tuple[str, bool, bool, Optional[Path]]] = []
        self.initial_weights: Optional[Tuple[float, ...]] = None
        self.stage_start_weights: Dict[str, Tuple[float, ...]] = {}
        self.stage_end_weights: Dict[str, Tuple[float, ...]] = {}
        self.stage_batches: Dict[str, List[List[int]]] = {}
        self.stage_order_seeds: Dict[str, int] = {}
        self.stage_hparams: Dict[str, Dict[str, Any]] = {}
        self.frozen_models: Dict[str, FakeModel] = {}
        self.godas_saw_saved_weights: Optional[bool] = None
        self.predict_calls: List[str] = []

    def get_versions(self) -> Dict[str, Optional[str]]:
        self.events.append("get_versions")
        return {
            "python": "3.9.0-fake",
            "torch": "2.0.0-fake",
            "numpy": "1.24.0-fake",
            "scipy": "1.10.0-fake",
        }

    def configure_runtime(self, threads: int, seed: int) -> None:
        self.events.append(f"configure:{threads}:{seed}")

    def build_model(
        self, spatial: str, temporal: str, months: int, seed: int
    ) -> Tuple[FakeModel, int]:
        self.events.append(f"build:{spatial}:{temporal}:{months}:{seed}")
        rng = random.Random(seed)
        weights = [round(rng.uniform(-1.0, 1.0), 6) for _ in range(4)]
        self.initial_weights = tuple(weights)
        return FakeModel(weights), 12345

    def clone_model(self, model: FakeModel) -> FakeModel:
        self.events.append("clone")
        return copy.deepcopy(model)

    def load_source(
        self,
        data_dir: Optional[Path],
        source: str,
        smoke: bool,
        synthetic: bool,
        seed: int,
    ) -> Tuple[List[float], List[float], int]:
        self.events.append(f"load:{source}")
        self.loaded_sources.append((source, smoke, synthetic, data_dir))

        if source == "GODAS":
            if self.forbid_godas or smoke or synthetic:
                raise AssertionError("GODAS must never be opened in smoke/synthetic mode")
            weights_present = all(
                (self.expected_run_dir / fname).is_file()
                and (self.expected_run_dir / fname).stat().st_size > 0
                for fname in train_djf.WEIGHT_FILENAMES.values()
            )
            self.godas_saw_saved_weights = weights_present

        if self.fail_at == f"load:{source}":
            # Leave a stray .tmp file to verify cleanup on failure.
            (self.expected_run_dir / ".stray.tmp").write_text("partial", encoding="utf-8")
            raise RuntimeError(f"Injected failure at load:{source}")

        if source == "GODAS":
            n_rows = train_djf.GODAS_EVAL_ROWS
        elif smoke or synthetic:
            n_rows = train_djf.SMOKE_ROWS
        else:
            n_rows = train_djf.EXPECTED_ROWS[source]

        rng = random.Random(seed + len(source) * 100)
        xs = [round(rng.uniform(-2.0, 2.0), 6) for _ in range(n_rows)]
        ys = [round(0.5 * x + rng.uniform(-0.2, 0.2), 6) for x in xs]
        return xs, ys, n_rows

    def fit_stage(
        self,
        model: FakeModel,
        dataset: Tuple[List[float], List[float], int],
        stage_name: str,
        epochs: int,
        lr: float,
        batch_size: int,
        weight_decay: float,
        grad_clip: float,
        order_seed: int,
    ) -> List[float]:
        self.events.append(f"fit:{stage_name}")
        self.stage_start_weights[stage_name] = tuple(model.weights)
        self.stage_order_seeds[stage_name] = int(order_seed)
        self.stage_hparams[stage_name] = {
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
        }

        if self.fail_at == f"fit:{stage_name}":
            (self.expected_run_dir / ".fit_partial.tmp").write_text("tmp", encoding="utf-8")
            raise RuntimeError(f"Injected failure at fit:{stage_name}")

        xs, ys, n_rows = dataset
        rng = random.Random(order_seed)
        batches: List[List[int]] = []
        losses: List[float] = []

        for ep in range(epochs):
            perm = list(range(n_rows))
            rng.shuffle(perm)
            ep_batches = [perm[i:i + batch_size] for i in range(0, n_rows, batch_size)]
            batches.extend(ep_batches)
            sq_err = 0.0
            for b_idx in ep_batches:
                grad = 0.0
                for i in b_idx:
                    pred = model.weights[0] * xs[i] + model.weights[1]
                    err = pred - ys[i]
                    sq_err += err * err
                    grad += err * xs[i]
                step = (grad / max(1, len(b_idx)))
                if abs(step) > grad_clip:
                    step = math.copysign(grad_clip, step)
                model.weights[0] -= lr * (step + weight_decay * model.weights[0])
                model.weights[1] -= lr * 0.01 * (ep + 1)
            mse = sq_err / float(n_rows)
            if self.return_nan_mse_stage == stage_name and ep == 0:
                losses.append(float("nan"))
            else:
                losses.append(mse)

        self.stage_batches[stage_name] = batches
        self.stage_end_weights[stage_name] = tuple(model.weights)
        return losses

    def freeze_and_save_weights(
        self, models: Mapping[str, FakeModel], run_dir: Path
    ) -> Dict[str, str]:
        self.events.append("weights_saved")
        saved: Dict[str, str] = {}
        for stage in train_djf.STAGES:
            net = models[stage]
            net.eval()
            net.requires_grad_(False)
            self.frozen_models[stage] = net
            fname = train_djf.WEIGHT_FILENAMES[stage]
            target = run_dir / fname
            tmp = run_dir / f".{fname}.tmp"
            tmp.write_text(json.dumps({"stage": stage, "weights": net.weights}), encoding="utf-8")
            os.replace(str(tmp), str(target))
            saved[stage] = fname
        return saved

    def extract_truth(self, dataset: Tuple[List[float], List[float], int]) -> List[float]:
        _, ys, _ = dataset
        return [float(v) for v in ys]

    def predict(
        self,
        model: FakeModel,
        dataset: Tuple[List[float], List[float], int],
        batch_size: int,
    ) -> List[float]:
        self.events.append("predict")
        if self.fail_at == "predict":
            raise RuntimeError("Injected failure during predict")
        xs, _, _ = dataset
        return [float(model.weights[0] * x + model.weights[1]) for x in xs]


def _make_fake_repo(base: Path) -> Tuple[Path, Dict[str, str]]:
    """Create minimal fake repo files for deterministic code_sha256 verification."""
    (base / "scripts").mkdir(parents=True, exist_ok=True)
    (base / "models").mkdir(parents=True, exist_ok=True)
    train_bytes = b"# fake train_djf.py for sha256 test\n"
    fact_bytes = b"# fake factorial.py for sha256 test\n"
    (base / "scripts" / "train_djf.py").write_bytes(train_bytes)
    (base / "models" / "factorial.py").write_bytes(fact_bytes)
    expected = {
        "train_djf.py": sha256(train_bytes).hexdigest(),
        "factorial.py": sha256(fact_bytes).hexdigest(),
    }
    return base, expected


class TestStaticAndLazyImportContract(unittest.TestCase):
    def test_top_level_imports_are_stdlib_only(self) -> None:
        source_path = REPO_ROOT / "scripts" / "train_djf.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        forbidden = {"torch", "numpy", "scipy", "models"}
        top_level_roots: List[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_roots.append(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_roots.append(node.module.split(".")[0])
        for mod in top_level_roots:
            self.assertNotIn(
                mod,
                forbidden,
                f"Forbidden third-party top-level import found in scripts/train_djf.py: {mod}",
            )

    def test_contract_constants(self) -> None:
        self.assertEqual(train_djf.SCHEMA_VERSION, "djf_v1")
        self.assertEqual(train_djf.SPATIALS, ("cnn", "unet", "fno"))
        self.assertEqual(train_djf.TEMPORALS, ("lstm", "transformer"))
        self.assertEqual(train_djf.SEEDS, (42, 43, 44))
        self.assertEqual(train_djf.DEFAULT_PRE_EPOCHS, 24)
        self.assertEqual(train_djf.DEFAULT_FT_EPOCHS, 10)
        self.assertEqual(train_djf.DEFAULT_PRE_BATCH_SIZE, 128)
        self.assertEqual(train_djf.DEFAULT_FT_BATCH_SIZE, 20)
        self.assertAlmostEqual(train_djf.DEFAULT_PRE_LR, 0.002)
        self.assertAlmostEqual(train_djf.DEFAULT_FT_LR, 0.0005)
        self.assertAlmostEqual(train_djf.DEFAULT_WEIGHT_DECAY, 0.0001)
        self.assertAlmostEqual(train_djf.DEFAULT_GRAD_CLIP, 1.0)


class TestMatrixAndCLIContract(unittest.TestCase):
    def test_full_18_task_mapping_seed_fastest(self) -> None:
        expected = [
            (s, t, sd)
            for s in ("cnn", "unet", "fno")
            for t in ("lstm", "transformer")
            for sd in (42, 43, 44)
        ]
        self.assertEqual(len(expected), 18)
        seen_dirs = set()
        for tid, (exp_s, exp_t, exp_sd) in enumerate(expected):
            s, t, sd = train_djf.task_id_to_config(tid)
            self.assertEqual((s, t, sd), (exp_s, exp_t, exp_sd))
            self.assertEqual(train_djf.config_to_task_id(s, t, sd), tid)
            self.assertEqual(train_djf.resolve_task(task_id=tid), (tid, s, t, sd))
            self.assertEqual(
                train_djf.resolve_task(spatial=s, temporal=t, seed=sd),
                (tid, s, t, sd),
            )
            dname = train_djf.run_dir_name(s, t, sd)
            self.assertEqual(dname, f"{s}-{t}-{sd}")
            seen_dirs.add(dname)
        self.assertEqual(len(seen_dirs), 18)

    def test_invalid_task_and_seed_rejected(self) -> None:
        for bad_tid in (-1, 18, 99, True):
            with self.assertRaises(ValueError):
                train_djf.task_id_to_config(bad_tid)  # type: ignore[arg-type]
        for bad_seed in (0, 41, 45, True):
            with self.assertRaises(ValueError):
                train_djf.config_to_task_id("cnn", "lstm", bad_seed)  # type: ignore[arg-type]

    def _assert_parse_fails(self, argv: Sequence[str]) -> None:
        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            with self.assertRaises(SystemExit) as ctx:
                train_djf.parse_args(list(argv))
            self.assertNotEqual(ctx.exception.code, 0)
        finally:
            sys.stderr = old_stderr

    def test_cli_mutual_exclusivity_and_validation(self) -> None:
        # Valid --task-id
        args = train_djf.parse_args(["--data", "data", "--out-root", "runs", "--task-id", "7"])
        self.assertEqual(args.task_id, 7)
        self.assertEqual(args.pre_epochs, 24)
        self.assertEqual(args.ft_epochs, 10)
        self.assertEqual(args.pre_batch_size, 128)
        self.assertEqual(args.ft_batch_size, 20)

        # Valid triplet
        args2 = train_djf.parse_args(
            [
                "--data", "data", "--out-root", "runs",
                "--spatial", "fno", "--temporal", "transformer", "--seed", "44",
            ]
        )
        self.assertEqual(
            train_djf.resolve_task(
                task_id=args2.task_id,
                spatial=args2.spatial,
                temporal=args2.temporal,
                seed=args2.seed,
            ),
            (17, "fno", "transformer", 44),
        )

        # Valid --synthetic without --data
        args_syn = train_djf.parse_args(["--out-root", "runs", "--task-id", "0", "--synthetic"])
        self.assertTrue(args_syn.synthetic)
        self.assertIsNone(args_syn.data)

        # Invalid combinations
        self._assert_parse_fails(["--out-root", "runs", "--task-id", "0"])  # missing --data
        self._assert_parse_fails(["--out-root", "runs", "--task-id", "0", "--smoke"])  # smoke needs --data
        self._assert_parse_fails(
            ["--data", "data", "--out-root", "runs", "--task-id", "0", "--spatial", "cnn"]
        )
        self._assert_parse_fails(
            ["--data", "data", "--out-root", "runs", "--spatial", "cnn", "--temporal", "lstm"]
        )
        self._assert_parse_fails(["--data", "data", "--out-root", "runs"])
        self._assert_parse_fails(
            ["--data", "data", "--out-root", "runs", "--task-id", "18"]
        )
        self._assert_parse_fails(
            [
                "--data", "data", "--out-root", "runs",
                "--spatial", "cnn", "--temporal", "lstm", "--seed", "99",
            ]
        )
        self._assert_parse_fails(
            ["--data", "data", "--out-root", "runs", "--task-id", "0", "--pre-lr", "nan"]
        )
        self._assert_parse_fails(
            ["--data", "data", "--out-root", "runs", "--task-id", "0", "--weight-decay", "-0.1"]
        )
        self._assert_parse_fails(
            ["--data", "data", "--out-root", "runs", "--task-id", "0", "--grad-clip", "0"]
        )
        self._assert_parse_fails(
            ["--data", "data", "--out-root", "runs", "--task-id", "0", "--pre-epochs", "0"]
        )


class TestDJFWindowAndLeadContract(unittest.TestCase):
    def test_djf_window_and_lead_rederivation(self) -> None:
        spec = train_djf.derive_djf_window_spec()
        self.assertEqual(spec["season"], "DJF")
        self.assertEqual(spec["target_column"], 12)
        self.assertEqual(spec["target_index"], 11)
        self.assertEqual(spec["input_slice"], (27, 30))
        self.assertEqual(spec["input_months_in_year"], (4, 5, 6))
        self.assertEqual(spec["center_month_offset"], 13)
        self.assertEqual(spec["months"], 3)
        self.assertEqual(spec["lead"], 7)
        self.assertEqual(spec["godas_skip_rows"], 2)
        self.assertEqual(spec["godas_eval_years"], tuple(range(1984, 2018)))
        self.assertEqual(len(spec["godas_eval_years"]), 34)

        # Independent re-derivation from raw 36-month record indexing.
        # Record Year 0 = indices 0..11, Year 1 = 12..23, Year 2 (target start year) = 24..35.
        # Apr, May, Jun of Year 2 are indices 24+3=27, 24+4=28, 24+5=29 -> slice 27:30.
        raw_indices = list(range(27, 30))
        last_month_in_year2 = (raw_indices[-1] - 24) + 1  # June = 6
        djf_center_month = 13  # January of Year 3 = 13 relative to Jan of Year 2
        self.assertEqual(djf_center_month - last_month_in_year2, 7)

        # Source table checks.
        self.assertEqual(train_djf.EXPECTED_ROWS, {"CMIP5": 2961, "SODA": 100, "GODAS": 36})
        self.assertEqual(train_djf.SOURCE_CHANNELS["CMIP5"], ("sst1", "t300"))
        self.assertEqual(train_djf.SOURCE_CHANNELS["SODA"], ("sst", "t300"))
        self.assertEqual(train_djf.SOURCE_CHANNELS["GODAS"], ("sst", "t300"))
        self.assertEqual(train_djf.INPUT_FILES["CMIP5"], "CMIP5.input.36mon.1861_2001.nc")
        self.assertEqual(train_djf.LABEL_FILES["CMIP5"], "CMIP5.label.12mon.1863_2003.nc")
        self.assertEqual(train_djf.INPUT_FILES["SODA"], "SODA.input.36mon.1871_1970.nc")
        self.assertEqual(train_djf.LABEL_FILES["SODA"], "SODA.label.12mon.1873_1972.nc")
        self.assertEqual(train_djf.INPUT_FILES["GODAS"], "GODAS.input.36mon.1980_2015.nc")
        self.assertEqual(train_djf.LABEL_FILES["GODAS"], "GODAS.label.12mn_3mv.1982_2017.nc")


class TestFormalTrainingIsolationAndFreeze(unittest.TestCase):
    def test_formal_run_isolation_freeze_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, expected_sha = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            args = train_djf.parse_args(
                [
                    "--data", str(root / "data"),
                    "--out-root", str(out_root),
                    "--task-id", "10",  # unet, transformer, 43
                    "--threads", "4",
                ]
            )
            run_dir = out_root / "unet-transformer-43"
            backend = FakeBackend(expected_run_dir=run_dir)
            result = train_djf.run_experiment(args, backend=backend, repo_root=fake_repo)

            # 1. Verify strict branch isolation & initial weight sharing.
            self.assertIsNotNone(backend.initial_weights)
            self.assertEqual(backend.stage_start_weights["pre"], backend.initial_weights)
            self.assertEqual(backend.stage_start_weights["scratch"], backend.initial_weights)
            self.assertEqual(backend.stage_start_weights["post"], backend.stage_end_weights["pre"])
            self.assertNotEqual(
                backend.stage_start_weights["post"],
                backend.stage_start_weights["scratch"],
            )
            # Pre snapshot must NOT be mutated by SODA fine-tuning.
            self.assertEqual(
                tuple(backend.frozen_models["pre"].weights),
                backend.stage_end_weights["pre"],
            )
            self.assertEqual(
                tuple(backend.frozen_models["post"].weights),
                backend.stage_end_weights["post"],
            )
            self.assertEqual(
                tuple(backend.frozen_models["scratch"].weights),
                backend.stage_end_weights["scratch"],
            )

            # 2. Verify identical SODA batch ordering between post and scratch.
            self.assertEqual(backend.stage_order_seeds["pre"], 43)
            self.assertEqual(backend.stage_order_seeds["post"], 44)
            self.assertEqual(backend.stage_order_seeds["scratch"], 44)
            self.assertEqual(backend.stage_batches["post"], backend.stage_batches["scratch"])
            self.assertEqual(backend.stage_hparams["pre"]["epochs"], 24)
            self.assertEqual(backend.stage_hparams["pre"]["batch_size"], 128)
            self.assertEqual(backend.stage_hparams["post"]["epochs"], 10)
            self.assertEqual(backend.stage_hparams["post"]["batch_size"], 20)
            self.assertEqual(backend.stage_hparams["scratch"]["epochs"], 10)
            self.assertEqual(backend.stage_hparams["scratch"]["batch_size"], 20)

            # 3. Verify weights frozen and saved on disk BEFORE GODAS is opened.
            self.assertLess(
                backend.events.index("weights_saved"),
                backend.events.index("load:GODAS"),
            )
            self.assertTrue(backend.godas_saw_saved_weights)
            for stage in train_djf.STAGES:
                self.assertFalse(backend.frozen_models[stage].training)
                self.assertFalse(backend.frozen_models[stage].requires_grad)
                wpath = run_dir / f"{stage}.pt"
                self.assertTrue(wpath.is_file())
                self.assertGreater(wpath.stat().st_size, 0)

            # 4. Verify run.json contract.
            run_json_path = run_dir / "run.json"
            self.assertTrue(run_json_path.is_file())
            info = json.loads(run_json_path.read_text(encoding="utf-8"))
            self.assertEqual(set(info.keys()), EXPECTED_RUN_JSON_KEYS)
            self.assertEqual(info, result)
            self.assertEqual(info["schema_version"], "djf_v1")
            self.assertEqual(info["status"], "completed")
            self.assertEqual(info["task_id"], 10)
            self.assertEqual(info["spatial"], "unet")
            self.assertEqual(info["temporal"], "transformer")
            self.assertEqual(info["seed"], 43)
            self.assertEqual(info["season"], "DJF")
            self.assertEqual(info["target_column"], 12)
            self.assertEqual(info["input_slice"], [27, 30])
            self.assertEqual(info["months"], 3)
            self.assertEqual(info["lead"], 7)
            self.assertEqual(info["parameters"], 12345)
            self.assertEqual(info["pre_epochs"], 24)
            self.assertEqual(info["ft_epochs"], 10)
            self.assertFalse(info["smoke"])
            self.assertFalse(info["synthetic"])
            self.assertEqual(info["weights"], {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"})
            self.assertTrue(info["weights_saved_before_eval"])
            self.assertEqual(info["n_train"], {"CMIP5": 2961, "SODA": 100})
            self.assertEqual(len(info["train_mse"]["pre"]), 24)
            self.assertEqual(len(info["train_mse"]["post"]), 10)
            self.assertEqual(len(info["train_mse"]["scratch"]), 10)
            self.assertEqual(
                set(info["elapsed_seconds"].keys()),
                {"pre", "post", "scratch", "eval", "total"},
            )
            self.assertEqual(info["code_sha256"], expected_sha)
            self.assertEqual(
                set(info["versions"].keys()),
                {"python", "torch", "numpy", "scipy"},
            )
            self.assertIsNone(info["error"])

            # 5. Verify predictions.csv contract and LF endings.
            pred_path = run_dir / "predictions.csv"
            raw_bytes = pred_path.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)
            ok_csv, reason = train_djf.validate_predictions_csv(pred_path)
            self.assertTrue(ok_csv, reason)
            with pred_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ["year", "truth", "pre", "post", "scratch"])
            self.assertEqual(len(rows), 35)
            self.assertEqual([int(r[0]) for r in rows[1:]], list(range(1984, 2018)))

            # 6. No leftover .tmp files.
            tmp_files = [p.name for p in run_dir.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(tmp_files, [])


class TestSmokeAndSyntheticModes(unittest.TestCase):
    def test_smoke_mode_never_opens_godas_and_forces_1_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, _ = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            args = train_djf.parse_args(
                [
                    "--data", str(root / "data"),
                    "--out-root", str(out_root),
                    "--task-id", "0",
                    "--pre-epochs", "24",
                    "--ft-epochs", "10",
                    "--smoke",
                ]
            )
            run_dir = out_root / "cnn-lstm-42"
            backend = FakeBackend(expected_run_dir=run_dir, forbid_godas=True)
            info = train_djf.run_experiment(args, backend=backend, repo_root=fake_repo)

            self.assertNotIn("load:GODAS", backend.events)
            self.assertFalse((run_dir / "predictions.csv").exists())
            self.assertEqual(info["status"], "smoke_completed")
            self.assertTrue(info["smoke"])
            self.assertFalse(info["synthetic"])
            self.assertEqual(info["pre_epochs"], 1)
            self.assertEqual(info["ft_epochs"], 1)
            self.assertEqual(info["n_train"], {"CMIP5": 8, "SODA": 8})
            self.assertEqual(len(info["train_mse"]["pre"]), 1)
            self.assertEqual(len(info["train_mse"]["post"]), 1)
            self.assertEqual(len(info["train_mse"]["scratch"]), 1)
            self.assertEqual(info["elapsed_seconds"]["eval"], 0.0)
            self.assertTrue(info["weights_saved_before_eval"])
            self.assertIsNone(info["error"])

    def test_synthetic_mode_runs_without_data_and_never_opens_godas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, _ = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            args = train_djf.parse_args(
                [
                    "--out-root", str(out_root),
                    "--spatial", "fno",
                    "--temporal", "lstm",
                    "--seed", "42",
                    "--synthetic",
                ]
            )
            run_dir = out_root / "fno-lstm-42"
            backend = FakeBackend(expected_run_dir=run_dir, forbid_godas=True)
            info = train_djf.run_experiment(args, backend=backend, repo_root=fake_repo)

            self.assertNotIn("load:GODAS", backend.events)
            self.assertTrue(all(src_dir is None for _, _, _, src_dir in backend.loaded_sources))
            self.assertFalse((run_dir / "predictions.csv").exists())
            self.assertEqual(info["status"], "smoke_completed")
            self.assertFalse(info["smoke"])
            self.assertTrue(info["synthetic"])
            self.assertEqual(info["pre_epochs"], 1)
            self.assertEqual(info["ft_epochs"], 1)
            self.assertEqual(info["task_id"], 12)


class TestNoOverwriteFailureAndRecovery(unittest.TestCase):
    def test_no_overwrite_and_skip_completed_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, _ = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            run_dir = out_root / "cnn-lstm-42"

            # Initial completed formal run.
            args = train_djf.parse_args(
                ["--data", str(root / "data"), "--out-root", str(out_root), "--task-id", "0"]
            )
            train_djf.run_experiment(
                args, backend=FakeBackend(expected_run_dir=run_dir), repo_root=fake_repo
            )
            orig_run_json = (run_dir / "run.json").read_bytes()
            orig_pred_csv = (run_dir / "predictions.csv").read_bytes()

            # Re-running WITHOUT --skip-completed must refuse and not touch existing files.
            with self.assertRaises(FileExistsError):
                train_djf.run_experiment(
                    args, backend=FakeBackend(expected_run_dir=run_dir), repo_root=fake_repo
                )
            self.assertEqual((run_dir / "run.json").read_bytes(), orig_run_json)
            self.assertEqual((run_dir / "predictions.csv").read_bytes(), orig_pred_csv)

            # Re-running WITH --skip-completed skips cleanly without invoking backend.
            args_skip = train_djf.parse_args(
                [
                    "--data", str(root / "data"),
                    "--out-root", str(out_root),
                    "--task-id", "0",
                    "--skip-completed",
                ]
            )
            idle_backend = FakeBackend(expected_run_dir=run_dir)
            skip_res = train_djf.run_experiment(
                args_skip, backend=idle_backend, repo_root=fake_repo
            )
            self.assertTrue(skip_res.get("skipped"))
            self.assertEqual(idle_backend.events, [])
            self.assertEqual((run_dir / "run.json").read_bytes(), orig_run_json)

            # Corrupt predictions.csv -> --skip-completed must refuse (neither skip nor overwrite).
            (run_dir / "predictions.csv").write_text("year,truth,pre,post,scratch\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                train_djf.run_experiment(
                    args_skip, backend=FakeBackend(expected_run_dir=run_dir), repo_root=fake_repo
                )
            # Original run.json must remain untouched (not overwritten with status="failed").
            self.assertEqual((run_dir / "run.json").read_bytes(), orig_run_json)

            # Restore predictions.csv, remove scratch.pt -> --skip-completed must still refuse.
            (run_dir / "predictions.csv").write_bytes(orig_pred_csv)
            (run_dir / "scratch.pt").unlink()
            with self.assertRaises(FileExistsError):
                train_djf.run_experiment(
                    args_skip, backend=FakeBackend(expected_run_dir=run_dir), repo_root=fake_repo
                )
            self.assertEqual((run_dir / "run.json").read_bytes(), orig_run_json)

    def test_formal_skip_completed_refuses_smoke_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, _ = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            run_dir = out_root / "cnn-lstm-42"

            smoke_args = train_djf.parse_args(
                [
                    "--data", str(root / "data"),
                    "--out-root", str(out_root),
                    "--task-id", "0",
                    "--smoke",
                ]
            )
            train_djf.run_experiment(
                smoke_args,
                backend=FakeBackend(expected_run_dir=run_dir, forbid_godas=True),
                repo_root=fake_repo,
            )
            smoke_json = (run_dir / "run.json").read_bytes()

            # Same-mode smoke with --skip-completed succeeds.
            smoke_skip_args = train_djf.parse_args(
                [
                    "--data", str(root / "data"),
                    "--out-root", str(out_root),
                    "--task-id", "0",
                    "--smoke",
                    "--skip-completed",
                ]
            )
            res = train_djf.run_experiment(
                smoke_skip_args,
                backend=FakeBackend(expected_run_dir=run_dir, forbid_godas=True),
                repo_root=fake_repo,
            )
            self.assertTrue(res.get("skipped"))

            # Formal run with --skip-completed MUST refuse the smoke directory.
            formal_skip_args = train_djf.parse_args(
                [
                    "--data", str(root / "data"),
                    "--out-root", str(out_root),
                    "--task-id", "0",
                    "--skip-completed",
                ]
            )
            with self.assertRaises(FileExistsError):
                train_djf.run_experiment(
                    formal_skip_args,
                    backend=FakeBackend(expected_run_dir=run_dir),
                    repo_root=fake_repo,
                )
            self.assertEqual((run_dir / "run.json").read_bytes(), smoke_json)

    def test_mid_training_failure_recorded_and_preserved_against_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, _ = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            run_dir = out_root / "cnn-lstm-42"

            args = train_djf.parse_args(
                ["--data", str(root / "data"), "--out-root", str(out_root), "--task-id", "0"]
            )
            failing_backend = FakeBackend(expected_run_dir=run_dir, fail_at="fit:post")
            with self.assertRaises(RuntimeError):
                train_djf.run_experiment(args, backend=failing_backend, repo_root=fake_repo)

            info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(info["status"], "failed")
            self.assertFalse(info["weights_saved_before_eval"])
            self.assertEqual(info["weights"], {})
            self.assertIn("RuntimeError: Injected failure at fit:post", info["error"])
            self.assertEqual(len(info["train_mse"]["pre"]), 24)
            self.assertEqual(info["train_mse"]["post"], [])
            self.assertFalse((run_dir / "predictions.csv").exists())
            # Stray .tmp cleaned up.
            self.assertEqual([p.name for p in run_dir.iterdir() if p.name.endswith(".tmp")], [])

            # --skip-completed must refuse to skip or overwrite a failed run directory.
            failed_bytes = (run_dir / "run.json").read_bytes()
            args_skip = train_djf.parse_args(
                [
                    "--data", str(root / "data"),
                    "--out-root", str(out_root),
                    "--task-id", "0",
                    "--skip-completed",
                ]
            )
            with self.assertRaises(FileExistsError):
                train_djf.run_experiment(
                    args_skip, backend=FakeBackend(expected_run_dir=run_dir), repo_root=fake_repo
                )
            self.assertEqual((run_dir / "run.json").read_bytes(), failed_bytes)

    def test_failure_after_freeze_preserves_weights_and_records_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, _ = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            run_dir = out_root / "cnn-lstm-42"

            args = train_djf.parse_args(
                ["--data", str(root / "data"), "--out-root", str(out_root), "--task-id", "0"]
            )
            backend = FakeBackend(expected_run_dir=run_dir, fail_at="load:GODAS")
            with self.assertRaises(RuntimeError):
                train_djf.run_experiment(args, backend=backend, repo_root=fake_repo)

            info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(info["status"], "failed")
            self.assertTrue(info["weights_saved_before_eval"])
            self.assertEqual(info["weights"], train_djf.WEIGHT_FILENAMES)
            self.assertIn("RuntimeError: Injected failure at load:GODAS", info["error"])
            for fname in train_djf.WEIGHT_FILENAMES.values():
                self.assertTrue((run_dir / fname).is_file())
            self.assertFalse((run_dir / "predictions.csv").exists())
            self.assertEqual([p.name for p in run_dir.iterdir() if p.name.endswith(".tmp")], [])

    def test_nan_mse_rejected_and_failed_run_json_remains_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo, _ = _make_fake_repo(root / "repo")
            out_root = root / "runs"
            run_dir = out_root / "cnn-lstm-42"

            args = train_djf.parse_args(
                ["--data", str(root / "data"), "--out-root", str(out_root), "--task-id", "0"]
            )
            backend = FakeBackend(expected_run_dir=run_dir, return_nan_mse_stage="pre")
            with self.assertRaises(FloatingPointError):
                train_djf.run_experiment(args, backend=backend, repo_root=fake_repo)

            info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(info["status"], "failed")
            self.assertIn("FloatingPointError", info["error"])
            self.assertEqual(info["train_mse"]["pre"], [])


class TestAtomicWritersAndValidators(unittest.TestCase):
    def test_atomic_write_json_rejects_nan_and_inf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "run.json"
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    train_djf.atomic_write_json(target, {"x": bad_val})
                self.assertFalse(target.exists())
                self.assertEqual(list(Path(td).glob("*.tmp")), [])

    def test_atomic_write_predictions_csv_validations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "predictions.csv"
            years = list(range(1984, 2018))
            zeros = [0.0] * 34
            preds = {"pre": zeros, "post": zeros, "scratch": zeros}

            # Non-finite value rejected.
            bad_truth = list(zeros)
            bad_truth[5] = float("nan")
            with self.assertRaises(ValueError):
                train_djf.atomic_write_predictions_csv(target, years, bad_truth, preds)
            self.assertFalse(target.exists())

            # Unsorted years rejected.
            bad_years = list(reversed(years))
            with self.assertRaises(ValueError):
                train_djf.atomic_write_predictions_csv(target, bad_years, zeros, preds)
            self.assertFalse(target.exists())

            # Wrong row count rejected.
            with self.assertRaises(ValueError):
                train_djf.atomic_write_predictions_csv(target, years[:-1], zeros[:-1], preds)
            self.assertFalse(target.exists())

            # Valid write passes validator.
            train_djf.atomic_write_predictions_csv(target, years, zeros, preds)
            ok, reason = train_djf.validate_predictions_csv(target)
            self.assertTrue(ok, reason)


class TestSlurmScriptContract(unittest.TestCase):
    def test_train_djf_sh_static_contract(self) -> None:
        sh_path = REPO_ROOT / "scripts" / "train_djf.sh"
        self.assertTrue(sh_path.is_file())
        content = sh_path.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("#SBATCH --array=0-17%2", content)
        self.assertIn("#SBATCH --cpus-per-task=4", content)
        self.assertIn("#SBATCH --mem=8G", content)
        self.assertIn("SLURM_JOB_ID", content)
        self.assertIn("SLURM_ARRAY_TASK_ID", content)
        self.assertIn(".venv/bin/python", content)
        self.assertIn("scripts/train_djf.py", content)
        self.assertIn("models/factorial.py", content)
        self.assertIn("OMP_NUM_THREADS", content)
        self.assertIn("MKL_NUM_THREADS", content)
        self.assertIn("OPENBLAS_NUM_THREADS", content)
        self.assertIn("NUMEXPR_NUM_THREADS", content)
        self.assertIn("--task-id", content)
        self.assertIn("--threads", content)
        # Must not hardcode --skip-completed in the exec command.
        exec_idx = content.index("exec ")
        self.assertNotIn("--skip-completed", content[exec_idx:])


if __name__ == "__main__":
    unittest.main()
