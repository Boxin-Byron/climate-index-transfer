"""Unit and integration tests for Work Package Q (scripts/size_control.py).

Pure-stdlib tests run even without numpy/scipy/torch installed. PyTorch and
160-task --summarize integration tests use synthetic data only and skip cleanly
when optional third-party libraries are unavailable.
"""

from copy import deepcopy
import csv
from hashlib import sha256
import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import size_control as sc  # noqa: E402
from scripts import train_grid  # noqa: E402

djf = train_grid.djf

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class _FakeModel:
    """Pure-Python stateful model for stdlib-only pipeline tests."""

    def __init__(self, variant: str, seed: int) -> None:
        self.variant = variant
        self.seed = seed
        self.w = 0.2 + 0.005 * (seed - 42)
        self.b = 0.01
        self.frozen = False

    def state_dict(self) -> Dict[str, Any]:
        return {"variant": self.variant, "w": self.w, "b": self.b}


class _FakeRunBackend:
    """Pure-Python backend checking ordering, isolation, cloning, and manifests."""

    def __init__(self, *, fail_stage: Optional[str] = None) -> None:
        self.fail_stage = fail_stage
        self.events: List[str] = []
        self.fit_calls: List[Dict[str, Any]] = []
        self.godas_opened = False
        self.weights_ready_before_godas = False
        self.last_run_dir: Optional[Path] = None
        self.saved_models: Dict[str, _FakeModel] = {}

    def get_versions(self) -> Dict[str, Optional[str]]:
        return {"python": "3.9.0", "torch": "fake", "numpy": "fake", "scipy": "fake"}

    def configure_runtime(self, threads: int, seed: int) -> None:
        self.events.append(f"configure:{threads}:{seed}")

    def build_model(self, variant: str, seed: int) -> Tuple[_FakeModel, int]:
        self.events.append(f"build:{variant}:{seed}")
        return _FakeModel(variant, seed), 75155

    def clone_model(self, model: _FakeModel) -> _FakeModel:
        return deepcopy(model)

    def load_training_source(
        self, data_dir: Path, source: str, task: train_grid.GridTask, smoke: bool
    ) -> Tuple[List[float], List[float], int]:
        self.events.append(f"load:{source}:smoke={smoke}")
        n = len(train_grid._rows_for(source, task, smoke))
        return [float((i % 7) - 3) * 0.2 for i in range(n)], [float((i % 5) - 2) * 0.3 for i in range(n)], n

    def load_godas(self, data_dir: Path, task: train_grid.GridTask) -> Tuple[List[float], List[float], int]:
        self.godas_opened = True
        self.events.append("load:GODAS")
        if self.last_run_dir is not None:
            self.weights_ready_before_godas = all(
                (self.last_run_dir / fn).is_file() and (self.last_run_dir / fn).stat().st_size > 0
                for fn in sc.WEIGHT_FILENAMES.values()
            )
        n = djf.GODAS_EVAL_ROWS
        return [float((i % 9) - 4) * 0.15 for i in range(n)], [float((i % 6) - 2.5) * 0.25 for i in range(n)], n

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
        self.fit_calls.append({
            "stage": stage_name, "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "weight_decay": weight_decay, "grad_clip": grad_clip, "order_seed": order_seed,
            "checkpoint_epochs": tuple(checkpoint_epochs), "start_w": model.w,
        })
        if self.fail_stage == stage_name:
            raise RuntimeError(f"Injected failure at {stage_name}")
        ckpt_set = set(checkpoint_epochs)
        losses: List[float] = []
        for ep in range(1, epochs + 1):
            model.w += 0.01 * ep
            model.b -= 0.001
            losses.append(1.0 / float(ep + 1))
            if on_checkpoint is not None and ep in ckpt_set:
                on_checkpoint(ep, model)
        return losses

    def freeze_and_save_four(self, models: Mapping[str, _FakeModel], run_dir: Path) -> Dict[str, str]:
        self.last_run_dir = run_dir
        self.events.append("save:four")
        if self.fail_stage == "weights":
            (run_dir / ".pre08.pt.tmp").write_bytes(b"partial")
            raise RuntimeError("Injected weights save failure")
        saved: Dict[str, str] = {}
        for stage in sc.STAGES:
            models[stage].frozen = True
            self.saved_models[stage] = deepcopy(models[stage])
            fname = sc.WEIGHT_FILENAMES[stage]
            (run_dir / fname).write_text(json.dumps(models[stage].state_dict()), encoding="utf-8")
            saved[stage] = fname
        return saved

    def extract_truth(self, dataset: Tuple[List[float], List[float], int]) -> List[float]:
        return [float(v) for v in dataset[1]]

    def predict(self, model: _FakeModel, dataset: Tuple[List[float], List[float], int], batch_size: int) -> List[float]:
        return [float(model.w * x + model.b) for x in dataset[0]]

    def save_predictions_npz(
        self, path: Path, years: Sequence[int], truth: Sequence[float], preds: Mapping[str, Sequence[float]]
    ) -> None:
        self.events.append("save:predictions")
        if self.fail_stage == "predictions":
            (path.parent / f".{path.name}.tmp").write_bytes(b"partial")
            raise RuntimeError("Injected predictions save failure")
        payload = {"years": list(years), "truth": list(truth), "preds": {k: list(v) for k, v in preds.items()}}
        path.write_text(json.dumps(payload), encoding="utf-8")


class TestSizeControlStdlib(unittest.TestCase):
    """Pure-stdlib tests (no numpy, scipy, or torch required)."""

    def test_task_mapping_all_160_and_independent_of_train_grid_decode(self) -> None:
        self.assertEqual(sc.N_TASKS, 160)
        self.assertEqual(sc.CELLS, ((15, 4), (15, 12), (21, 4), (21, 12)))
        self.assertEqual(sc.SEEDS, tuple(range(42, 82)))
        self.assertEqual(sc.FIXED3_SEEDS, (42, 43, 44))

        with mock.patch.object(train_grid, "decode_task", side_effect=AssertionError("must not call train_grid.decode_task")), \
             mock.patch.object(train_grid, "encode_task", side_effect=AssertionError("must not call train_grid.encode_task")):
            tasks = sc.expected_tasks()
            self.assertEqual(len(tasks), 160)
            seen_coords = set()
            for i, task in enumerate(tasks):
                self.assertEqual(task.task_id, i)
                exp_seed = 42 + i // 4
                exp_lead, exp_month = sc.CELLS[i % 4]
                self.assertEqual(task.seed, exp_seed)
                self.assertEqual((task.lead, task.month), (exp_lead, exp_month))
                self.assertEqual(sc.encode_task(task.lead, task.month, task.seed), i)
                seen_coords.add((task.lead, task.month, task.seed))
            self.assertEqual(len(seen_coords), 160)

            # Explicitly check seed=81 (task_ids 156..159).
            for tid, (L, M) in zip(range(156, 160), sc.CELLS):
                t = sc.decode_task(tid)
                self.assertEqual(t, train_grid.GridTask(task_id=tid, lead=L, month=M, seed=81))
                self.assertEqual(train_grid.run_dir_name(t), f"L{L:02d}-M{M:02d}-S81")

        for bad_id in (-1, 160, 999, True, False, 1.5, "0"):
            with self.assertRaises(ValueError):
                sc.decode_task(bad_id)  # type: ignore[arg-type]
        for bad_coord in ((1, 12, 42), (15, 1, 42), (15, 4, 41), (15, 4, 82), (15, 4, True), (True, 4, 42)):
            with self.assertRaises(ValueError):
                sc.encode_task(*bad_coord)  # type: ignore[arg-type]

    def test_fake_backend_run_task_ordering_isolation_no_overwrite_and_failure(self) -> None:
        tid = sc.encode_task(21, 12, 81)  # task_id=159
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "size-v1"
            be = _FakeRunBackend()
            rec = sc.run_task(tid, out_root, Path(tmpdir) / "data", threads=2, backend=be)

            run_dir = out_root / "L21-M12-S81"
            self.assertTrue(run_dir.is_dir())
            self.assertTrue((run_dir / "run.json").is_file())
            self.assertFalse((run_dir / "failed.json").exists())
            self.assertTrue(be.godas_opened)
            self.assertTrue(be.weights_ready_before_godas)

            # Single CMIP5 pretraining with epoch-8 checkpoint, then independent ft08 & ft24 with seed+1.
            self.assertEqual(len(be.fit_calls), 3)
            pre_call, ft08_call, ft24_call = be.fit_calls
            self.assertEqual(pre_call["stage"], "pre")
            self.assertEqual(pre_call["epochs"], 24)
            self.assertEqual(pre_call["checkpoint_epochs"], (8,))
            self.assertEqual(pre_call["order_seed"], 81)
            self.assertEqual(ft08_call["stage"], "ft08")
            self.assertEqual(ft24_call["stage"], "ft24")
            self.assertEqual(ft08_call["epochs"], 10)
            self.assertEqual(ft24_call["epochs"], 10)
            self.assertEqual(ft08_call["order_seed"], 82)
            self.assertEqual(ft24_call["order_seed"], 82)

            # Verify pre08 snapshot was not mutated by epochs 9..24 or by ft08 fine-tuning.
            w_init = 0.2 + 0.005 * (81 - 42)
            w_ep8 = w_init + 0.01 * sum(range(1, 9))
            w_ep24 = w_init + 0.01 * sum(range(1, 25))
            w_ft = 0.01 * sum(range(1, 11))
            self.assertAlmostEqual(be.saved_models["pre08"].w, w_ep8, places=12)
            self.assertAlmostEqual(be.saved_models["pre24"].w, w_ep24, places=12)
            self.assertAlmostEqual(be.saved_models["ft08"].w, w_ep8 + w_ft, places=12)
            self.assertAlmostEqual(be.saved_models["ft24"].w, w_ep24 + w_ft, places=12)
            self.assertAlmostEqual(ft08_call["start_w"], w_ep8, places=12)
            self.assertAlmostEqual(ft24_call["start_w"], w_ep24, places=12)
            for st in sc.STAGES:
                self.assertTrue(be.saved_models[st].frozen)

            # Manifest contract checks.
            disk_rec = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_rec, rec)
            self.assertEqual(rec["schema_version"], "size_control_v1")
            self.assertEqual(rec["status"], "completed")
            self.assertEqual(rec["task_id"], 159)
            self.assertEqual((rec["lead"], rec["month"], rec["season"], rec["seed"]), (21, 12, "DJF", 81))
            self.assertIs(rec["smoke"], False)
            self.assertEqual(rec["months"], 3)
            self.assertEqual(rec["variant"], "fno_tf")
            self.assertEqual(rec["n_train"], {"CMIP5": 2961, "SODA": 100})
            self.assertEqual(rec["n_eval"], 34)
            self.assertEqual(set(rec["train_mse"].keys()), {"pre", "ft08", "ft24"})
            self.assertEqual(len(rec["train_mse"]["pre"]), 24)
            self.assertEqual(len(rec["train_mse"]["ft08"]), 10)
            self.assertEqual(len(rec["train_mse"]["ft24"]), 10)
            self.assertEqual(rec["weights"], sc.WEIGHT_FILENAMES)
            self.assertIs(rec["weights_saved_before_eval"], True)
            self.assertEqual(set(rec["code_sha256"].keys()), set(sc.CODE_FILES))
            self.assertEqual(set(rec["elapsed_seconds"].keys()), {"pre", "ft08", "ft24", "eval", "total"})
            for st, fn in sc.WEIGHT_FILENAMES.items():
                self.assertEqual(rec["weight_sha256"][st], sha256((run_dir / fn).read_bytes()).hexdigest())
            self.assertEqual(
                rec["output_sha256"]["predictions.npz"],
                sha256((run_dir / "predictions.npz").read_bytes()).hexdigest(),
            )

            # No-overwrite check: raises FileExistsError without touching existing directory.
            with self.assertRaises(FileExistsError):
                sc.run_task(tid, out_root, Path(tmpdir) / "data", backend=_FakeRunBackend())
            self.assertFalse((run_dir / "failed.json").exists())
            self.assertTrue((run_dir / "run.json").is_file())

            # Failure check: cleans *.tmp, writes failed.json, never writes run.json.
            tid_fail = sc.encode_task(15, 4, 42)
            with self.assertRaises(RuntimeError):
                sc.run_task(tid_fail, out_root, Path(tmpdir) / "data", backend=_FakeRunBackend(fail_stage="weights"))
            fail_dir = out_root / "L15-M04-S42"
            self.assertTrue((fail_dir / "failed.json").is_file())
            self.assertFalse((fail_dir / "run.json").exists())
            self.assertFalse(any(p.name.endswith(".tmp") for p in fail_dir.iterdir()))
            failed = json.loads((fail_dir / "failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["task_id"], tid_fail)

    def test_cli_parser_and_mutual_exclusion(self) -> None:
        parser = sc.build_arg_parser()
        a_train = parser.parse_args(["--task-id", "159", "--out-root", "r", "--data", "d", "--threads", "2"])
        self.assertEqual(a_train.task_id, 159)
        self.assertFalse(a_train.summarize)
        self.assertEqual(a_train.threads, 2)

        a_sum = parser.parse_args([
            "--summarize", "--out", "o", "--out-root", "r", "--grid", "g.npz", "--data", "d", "--draws", "500"
        ])
        self.assertTrue(a_sum.summarize)
        self.assertEqual(a_sum.out, Path("o"))
        self.assertEqual(a_sum.draws, 500)

        for bad_argv in (
            ["--task-id", "-1"],
            ["--task-id", "160"],
            ["--task-id", "0", "--threads", "0"],
            ["--summarize", "--out", "o", "--draws", "0"],
        ):
            with self.assertRaises(SystemExit):
                parser.parse_args(bad_argv)

        for bad_main in (
            [],
            ["--task-id", "0", "--summarize", "--out", "o"],
            ["--summarize", "--out-root", "r"],
        ):
            with self.assertRaises(SystemExit):
                sc.main(bad_main)


def _write_synthetic_nc(data_dir: Path, cmip_rows: int = 16, soda_rows: int = 10, godas_rows: int = 36, seed: int = 7) -> None:
    """Create tiny valid NetCDF3 files matching CMIP5/SODA/GODAS schemas."""
    import numpy as np
    from scipy.io import netcdf_file

    rng = np.random.default_rng(seed)
    for name, n_rows in (("CMIP5", cmip_rows), ("SODA", soda_rows), ("GODAS", godas_rows)):
        lay = train_grid.SOURCES[name]
        with netcdf_file(str(data_dir / lay["input"]), "w") as ds:
            ds.createDimension("time", n_rows)
            ds.createDimension("lev", 36)
            ds.createDimension("lat", 24)
            ds.createDimension("lon", 72)
            ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 37, dtype=np.int32)
            ds.createVariable("lat", "i", ("lat",))[:] = np.arange(-55, 61, 5, dtype=np.int32)
            ds.createVariable("lon", "i", ("lon",))[:] = np.arange(0, 360, 5, dtype=np.int32)
            for ch in lay["channels"]:
                ds.createVariable(ch, "f", ("time", "lev", "lat", "lon"))[:] = rng.normal(
                    0.0, 0.5, size=(n_rows, 36, 24, 72)
                ).astype(np.float32)
        with netcdf_file(str(data_dir / lay["label"]), "w") as ds:
            ds.createDimension("time", n_rows)
            ds.createDimension("lev", 12)
            ds.createDimension("lat", 1)
            ds.createDimension("lon", 1)
            ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 13, dtype=np.int32)
            ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))[:] = rng.normal(
                0.0, 0.8, size=(n_rows, 12, 1, 1)
            ).astype(np.float32)


def _load_sd(path: Path) -> Dict[str, Any]:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY and HAS_SCIPY, "PyTorch, NumPy, and SciPy required")
class TestSizeControlTorchNetCDF(unittest.TestCase):
    """Real PyTorch + synthetic NetCDF tests with seed=81 (task_id=159)."""

    def test_seed81_weights_rng_non_disturbance_and_replay(self) -> None:
        import numpy as np
        import torch

        tid = sc.encode_task(21, 12, 81)
        self.assertEqual(tid, 159)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir, out_root = root / "data", root / "size-v1"
            data_dir.mkdir()
            _write_synthetic_nc(data_dir, cmip_rows=16, soda_rows=10, godas_rows=36, seed=81)
            patched = {
                "CMIP5": dict(train_grid.SOURCES["CMIP5"], rows=16, segment=8),
                "SODA": dict(train_grid.SOURCES["SODA"], rows=10, segment=10),
                "GODAS": dict(train_grid.SOURCES["GODAS"], rows=36, segment=36),
            }
            with mock.patch.dict(train_grid.SOURCES, patched, clear=True):
                rec = sc.run_task(
                    tid, out_root, data_dir, threads=1, pre_epochs=10, pre_ckpt_epoch=8, ft_epochs=2
                )
                run_dir = out_root / "L21-M12-S81"
                self.assertEqual(rec["seed"], 81)
                self.assertEqual(rec["n_train"], {"CMIP5": 16, "SODA": 10})

                # 1. Pure state_dicts loadable with weights_only=True, distinct across stages.
                sds = {s: _load_sd(run_dir / sc.WEIGHT_FILENAMES[s]) for s in sc.STAGES}
                for a, b in (("pre08", "pre24"), ("ft08", "pre08"), ("ft24", "pre24"), ("ft08", "ft24")):
                    self.assertTrue(
                        any(not torch.equal(sds[a][k], sds[b][k]) for k in sds[a]),
                        f"Expected {a} and {b} state_dicts to differ",
                    )

                # 2. RNG non-disturbance: uncheckpointed pre24 -> ft24 is bit-for-bit identical.
                be = sc.SizeControlBackend(repo_root=REPO_ROOT)
                task = sc.decode_task(tid)
                be.configure_runtime(1, 81)
                m_ref, _ = be.build_model("fno_tf", 81)
                cmip = be.load_training_source(data_dir, "CMIP5", task, False)
                be.fit_stage(
                    m_ref, cmip, "pre", 10, djf.DEFAULT_PRE_LR, djf.DEFAULT_PRE_BATCH_SIZE,
                    djf.DEFAULT_WEIGHT_DECAY, djf.DEFAULT_GRAD_CLIP, order_seed=81,
                    checkpoint_epochs=(), on_checkpoint=None,
                )
                ref_pre24_sd = m_ref.state_dict()
                for k in sds["pre24"]:
                    self.assertTrue(torch.equal(sds["pre24"][k], ref_pre24_sd[k]), f"pre24 RNG drift in {k}")

                soda = be.load_training_source(data_dir, "SODA", task, False)
                be.fit_stage(
                    m_ref, soda, "ft24", 2, djf.DEFAULT_FT_LR, djf.DEFAULT_FT_BATCH_SIZE,
                    djf.DEFAULT_WEIGHT_DECAY, djf.DEFAULT_GRAD_CLIP, order_seed=82,
                )
                ref_ft24_sd = m_ref.state_dict()
                for k in sds["ft24"]:
                    self.assertTrue(torch.equal(sds["ft24"][k], ref_ft24_sd[k]), f"ft24 RNG drift in {k}")

                godas = be.load_godas(data_dir, task)
                ref_pred_ft24 = np.asarray(be.predict(m_ref, godas, djf.DEFAULT_FT_BATCH_SIZE), dtype=np.float64)
                with np.load(str(run_dir / "predictions.npz")) as z:
                    self.assertTrue(np.array_equal(z["years"], np.arange(1984, 2018, dtype=np.int32)))
                    self.assertTrue(np.array_equal(z["ft24"], ref_pred_ft24))

                    # 3. Real weight replay of ft08.pt and ft24.pt matches saved predictions <= 2e-5.
                    for st in ("ft08", "ft24"):
                        rep = np.asarray(
                            be.replay_weight(run_dir / sc.WEIGHT_FILENAMES[st], godas, 81, djf.DEFAULT_FT_BATCH_SIZE),
                            dtype=np.float64,
                        )
                        self.assertLessEqual(float(np.max(np.abs(rep - z[st]))), sc.REPLAY_TOL)


class _SyntheticSummarizeBackend:
    """Fast deterministic backend for full 160-task --summarize verification tests."""

    def __init__(self, truth_by_cell: Mapping[Tuple[int, int], Any], replay_bias: float = 0.0) -> None:
        self.truth_by_cell = truth_by_cell
        self.replay_bias = float(replay_bias)

    def configure_runtime(self, threads: int, seed: int) -> None:
        return None

    def load_godas(self, data_dir: Path, task: train_grid.GridTask) -> Tuple[Any, Any, int]:
        t = self.truth_by_cell[(task.lead, task.month)]
        return None, t, int(len(t))

    def extract_truth(self, dataset: Tuple[Any, Any, int]) -> List[float]:
        return [float(v) for v in dataset[1]]

    def replay_weight(
        self, weight_path: Path, godas_dataset: Tuple[Any, Any, int], seed: int, batch_size: int
    ) -> List[float]:
        arr = json.loads(Path(weight_path).read_text(encoding="utf-8"))
        return [float(v) + self.replay_bias for v in arr]


@unittest.skipUnless(HAS_NUMPY, "NumPy required for --summarize tests")
class TestSizeControlSummarize(unittest.TestCase):
    """Full 160-task --summarize integration, exactness, audit, and fault-injection tests."""

    def _build_synthetic_campaign(self, root: Path, drift_offset: float = 5e-4) -> Dict[str, Any]:
        import numpy as np

        rng = np.random.default_rng(20261225)
        runs_root = root / "runs"
        runs_root.mkdir()
        (runs_root / "logs").mkdir()  # tolerated extra directory

        grid_truth = rng.normal(0.0, 1.0, size=(23, 12, 34)).astype(np.float64)
        grid_ham = grid_truth * 0.55 + rng.normal(0.0, 0.7, size=(23, 12, 34))
        grid_post = np.zeros((23, 12, 34), dtype=np.float64)

        truth_by_cell = {(L, M): grid_truth[L - 1, M - 1].copy() for L, M in sc.CELLS}
        preds = {s: np.empty((4, 40, 34), dtype=np.float64) for s in sc.STAGES}
        code_sha = sc.compute_code_sha256(REPO_ROOT)
        years = np.arange(1984, 2018, dtype=np.int32)
        stage_skill = {"pre08": 0.45, "pre24": 0.50, "ft08": 0.65, "ft24": 0.60}

        for task in sc.expected_tasks():
            ci = sc.CELLS.index((task.lead, task.month))
            si = sc.SEEDS.index(task.seed)
            rdir = runs_root / train_grid.run_dir_name(task)
            rdir.mkdir()
            t_vec = truth_by_cell[(task.lead, task.month)]
            stage_arrays: Dict[str, Any] = {}
            w_sha: Dict[str, str] = {}
            for s in sc.STAGES:
                vec = (stage_skill[s] * t_vec + rng.normal(0.0, 0.55, size=34)).astype(np.float64)
                preds[s][ci, si] = vec
                stage_arrays[s] = vec
                wp = rdir / sc.WEIGHT_FILENAMES[s]
                wp.write_text(json.dumps([float(x) for x in vec]), encoding="utf-8")
                w_sha[s] = sha256(wp.read_bytes()).hexdigest()

            pp = rdir / "predictions.npz"
            np.savez(str(pp), years=years, truth=t_vec, **stage_arrays)
            manifest = {
                "schema_version": sc.SCHEMA_VERSION, "status": "completed", "task_id": task.task_id,
                "lead": task.lead, "month": task.month, "season": djf.SEASONS[task.month - 1],
                "seed": task.seed, "smoke": False, "months": 3, "variant": sc.VARIANT,
                "parameters": 75155, "pre_epochs": 24, "pre_ckpt_epoch": 8, "ft_epochs": 10,
                "n_train": {"CMIP5": 2961, "SODA": 100}, "n_eval": 34,
                "weights": sc.WEIGHT_FILENAMES, "weight_sha256": w_sha,
                "weights_saved_before_eval": True, "predictions_file": "predictions.npz",
                "output_sha256": {"predictions.npz": sha256(pp.read_bytes()).hexdigest()},
                "code_sha256": code_sha,
            }
            (rdir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

        # Populate grid_post for our 4 cells: inject cross-platform drift on cell 0 only.
        for ci, (L, M) in enumerate(sc.CELLS):
            ens3 = preds["ft24"][ci, :3].mean(axis=0)
            grid_post[L - 1, M - 1] = ens3 + (drift_offset if ci == 0 else 0.0)

        grid_path = root / "grid.npz"
        np.savez(str(grid_path), truth=grid_truth, post=grid_post, ham=grid_ham)
        return {
            "runs_root": runs_root, "grid_path": grid_path, "truth_by_cell": truth_by_cell,
            "preds": preds, "grid_truth": grid_truth, "grid_post": grid_post, "grid_ham": grid_ham,
        }

    def test_summarize_outputs_exactness_audit_and_fault_injection(self) -> None:
        import numpy as np
        from scripts import score_grid as sg

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            camp = self._build_synthetic_campaign(root, drift_offset=5e-4)
            runs_root, grid_path = camp["runs_root"], camp["grid_path"]
            grid_sha_before = sha256(grid_path.read_bytes()).hexdigest()
            be = _SyntheticSummarizeBackend(camp["truth_by_cell"])

            out1, out2 = root / "out1", root / "out2"
            sc.summarize(out1, runs_root, grid_path, root / "data", threads=1, draws=200, backend=be)
            sc.summarize(out2, runs_root, grid_path, root / "data", threads=1, draws=200, backend=be)

            # 1. grid.npz untouched & only 4 public CSVs written, deterministic across runs, no overwrite.
            self.assertEqual(sha256(grid_path.read_bytes()).hexdigest(), grid_sha_before)
            expected_files = {"summary.csv", "triplets.csv", "paired.csv", "audit.csv"}
            self.assertEqual({p.name for p in out1.iterdir()}, expected_files)
            for fname in expected_files:
                t1 = (out1 / fname).read_text(encoding="utf-8")
                t2 = (out2 / fname).read_text(encoding="utf-8")
                self.assertEqual(t1, t2)
                self.assertIsNone(sc._PATHLIKE.search(t1))
                header_cols = t1.splitlines()[0].split(",")
                self.assertFalse(any(str(yr) in header_cols for yr in djf.GODAS_YEARS))
            with self.assertRaises(FileExistsError):
                sc.summarize(out1, runs_root, grid_path, root / "data", draws=200, backend=be)

            # 2. summary.csv (45 rows) exactness.
            with (out1 / "summary.csv").open("r", encoding="utf-8", newline="") as fh:
                s_rows = list(csv.DictReader(fh))
            self.assertEqual(len(s_rows), 45)
            truth4 = np.stack([camp["truth_by_cell"][c] for c in sc.CELLS], axis=0)
            ham4 = np.stack([camp["grid_ham"][L - 1, M - 1] for L, M in sc.CELLS], axis=0)
            for ci, (L, M) in enumerate(sc.CELLS):
                for st in sc.STAGES:
                    for ens_lbl, arr in (("n3", camp["preds"][st][ci, :3].mean(axis=0)), ("n40", camp["preds"][st][ci].mean(axis=0))):
                        row = [r for r in s_rows if r["scope"] == "cell" and int(r["lead"]) == L and int(r["month"]) == M
                               and r["ensemble"] == ens_lbl and r["stage"] == st][0]
                        exp_m = sg.metrics(arr, truth4[ci])
                        for col in ("r", "rmse", "bias", "sd_ratio"):
                            self.assertAlmostEqual(float(row[col]), float(exp_m[col]), places=12)
                hrow = [r for r in s_rows if r["scope"] == "cell" and int(r["lead"]) == L and int(r["month"]) == M
                        and r["ensemble"] == "ham"][0]
                exp_h = sg.metrics(ham4[ci], truth4[ci])
                self.assertAlmostEqual(float(hrow["r"]), float(exp_h["r"]), places=12)
            # Check mean4 row for ft24 n40 equals arithmetic mean of 4 cell rows.
            ft24_cells = [r for r in s_rows if r["scope"] == "cell" and r["ensemble"] == "n40" and r["stage"] == "ft24"]
            ft24_m4 = [r for r in s_rows if r["scope"] == "mean4" and r["ensemble"] == "n40" and r["stage"] == "ft24"][0]
            self.assertAlmostEqual(float(ft24_m4["r"]), float(np.mean([float(r["r"]) for r in ft24_cells])), places=12)

            # 3. triplets.csv (10 rows, 9,880 triplets) exact brute-force verification.
            with (out1 / "triplets.csv").open("r", encoding="utf-8", newline="") as fh:
                t_rows = list(csv.DictReader(fh))
            self.assertEqual(len(t_rows), 10)
            for r in t_rows:
                self.assertEqual(int(r["n_triplets"]), 9880)
                self.assertEqual(r["distribution_kind"], "member_combination_quantiles_not_time_ci")
            combos = np.array(list(itertools.combinations(range(40), 3)), dtype=np.intp)
            c0_ens = (camp["preds"]["ft24"][0][combos[:, 0]] + camp["preds"]["ft24"][0][combos[:, 1]] + camp["preds"]["ft24"][0][combos[:, 2]]) / 3.0
            c0_m = sg.metrics(c0_ens, truth4[0])
            c0_row = [r for r in t_rows if r["scope"] == "cell" and int(r["lead"]) == 15 and int(r["month"]) == 4 and r["stage"] == "ft24"][0]
            self.assertAlmostEqual(float(c0_row["fixed3_r"]), float(c0_m["r"][0]), places=12)
            self.assertAlmostEqual(float(c0_row["r_mean"]), float(c0_m["r"].mean()), places=12)
            self.assertAlmostEqual(float(c0_row["r_sd"]), float(c0_m["r"].std(ddof=0)), places=12)
            self.assertAlmostEqual(float(c0_row["r_q025"]), float(np.percentile(c0_m["r"], 2.5)), places=12)
            self.assertAlmostEqual(float(c0_row["r_q50"]), float(np.percentile(c0_m["r"], 50.0)), places=12)
            self.assertAlmostEqual(float(c0_row["r_q975"]), float(np.percentile(c0_m["r"], 97.5)), places=12)
            self.assertAlmostEqual(float(c0_row["fixed3_rmse"]), float(c0_m["rmse"][0]), places=12)
            ft24_t_cells = [r for r in t_rows if r["scope"] == "cell" and r["stage"] == "ft24"]
            ft24_t_m4 = [r for r in t_rows if r["scope"] == "mean4" and r["stage"] == "ft24"][0]
            self.assertAlmostEqual(
                float(ft24_t_m4["fixed3_r"]),
                float(np.mean([float(r["fixed3_r"]) for r in ft24_t_cells])),
                places=12,
            )

            # 4. paired.csv (20 rows, 4 comparisons, synchronized circular block bootstrap).
            with (out1 / "paired.csv").open("r", encoding="utf-8", newline="") as fh:
                p_rows = list(csv.DictReader(fh))
            self.assertEqual(len(p_rows), 20)
            self.assertEqual({r["comparison"] for r in p_rows}, {c[0] for c in sc.COMPARISONS})
            for r in p_rows:
                self.assertEqual(int(r["block_years"]), 3)
                self.assertEqual(int(r["draws"]), 200)
                self.assertEqual(int(r["seed"]), 20261225)
                self.assertLessEqual(float(r["r_low"]), float(r["r_high"]))
                self.assertLessEqual(float(r["rmse_low"]), float(r["rmse_high"]))

            # Explicitly verify a - b sign convention against summary.csv on cell (15, 4) and mean4.
            s_lookup = {
                (r["scope"], r["lead"], r["month"], "ham" if r["ensemble"] == "ham" else f"{r['stage']}_{r['ensemble']}"): r
                for r in s_rows
            }
            for scope_key in (("cell", "15", "4"), ("mean4", "", "")):
                for comp, a_key, b_key in sc.COMPARISONS:
                    prow = [
                        r for r in p_rows
                        if (r["scope"], r["lead"], r["month"]) == scope_key and r["comparison"] == comp
                    ][0]
                    sa = s_lookup[scope_key + (a_key,)]
                    sb = s_lookup[scope_key + (b_key,)]
                    self.assertAlmostEqual(float(prow["delta_r"]), float(sa["r"]) - float(sb["r"]), places=12)
                    self.assertAlmostEqual(float(prow["delta_rmse"]), float(sa["rmse"]) - float(sb["rmse"]), places=12)

            # 5. audit.csv (5 rows) records drift note without failing.
            with (out1 / "audit.csv").open("r", encoding="utf-8", newline="") as fh:
                a_rows = list(csv.DictReader(fh))
            self.assertEqual(len(a_rows), 5)
            a_c0 = [r for r in a_rows if r["scope"] == "cell" and int(r["lead"]) == 15 and int(r["month"]) == 4][0]
            a_c1 = [r for r in a_rows if r["scope"] == "cell" and int(r["lead"]) == 15 and int(r["month"]) == 12][0]
            a_all = [r for r in a_rows if r["scope"] == "all4"][0]
            self.assertAlmostEqual(float(a_c0["ft24_n3_vs_grid_post_max_abs_diff"]), 5e-4, places=12)
            self.assertEqual(a_c0["grid_post_note"], "cross_platform_fp_drift_recorded_original_grid_unmodified")
            self.assertEqual(a_c1["grid_post_note"], "exact_within_2e-5")
            self.assertEqual(int(a_all["n_tasks"]), 160)
            self.assertEqual(int(a_all["n_replayed_weights"]), 320)
            self.assertEqual(int(a_all["code_sha256_variants"]), 1)
            self.assertEqual(a_all["grid_post_note"], "cross_platform_fp_drift_recorded_original_grid_unmodified")

            # 6. Hard-failure checks (restore after each fault).
            target_dir = runs_root / "L15-M04-S42"
            run_json = target_dir / "run.json"
            orig_manifest = run_json.read_text(encoding="utf-8")

            # 6a. Replay mismatch > 2e-5 fails hard.
            with self.assertRaises(ValueError):
                sc.summarize(root / "bad_rep", runs_root, grid_path, root / "data", draws=50,
                             backend=_SyntheticSummarizeBackend(camp["truth_by_cell"], replay_bias=5e-5))

            # 6b. smoke=True and non-default training budget/variant fail hard.
            for bad_field, bad_val in (("smoke", True), ("pre_epochs", 10), ("variant", "drop_tf")):
                m_bad = json.loads(orig_manifest)
                m_bad[bad_field] = bad_val
                run_json.write_text(json.dumps(m_bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    sc.summarize(root / f"bad_{bad_field}", runs_root, grid_path, root / "data", draws=50, backend=be)
            run_json.write_text(orig_manifest, encoding="utf-8")

            # 6c. failed.json present fails hard.
            (target_dir / "failed.json").write_text('{"status":"failed"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                sc.summarize(root / "bad_fail", runs_root, grid_path, root / "data", draws=50, backend=be)
            (target_dir / "failed.json").unlink()

            # 6d. Tampered weight file (sha256 mismatch) fails hard.
            ft24_pt = target_dir / "ft24.pt"
            orig_ft24 = ft24_pt.read_bytes()
            ft24_pt.write_bytes(orig_ft24 + b" ")
            with self.assertRaises(ValueError):
                sc.summarize(root / "bad_sha", runs_root, grid_path, root / "data", draws=50, backend=be)
            ft24_pt.write_bytes(orig_ft24)

            # 6e. Different code_sha256 fails hard.
            m_code = json.loads(orig_manifest)
            m_code["code_sha256"]["scripts/size_control.py"] = "0" * 64
            run_json.write_text(json.dumps(m_code), encoding="utf-8")
            with self.assertRaises(ValueError):
                sc.summarize(root / "bad_code", runs_root, grid_path, root / "data", draws=50, backend=be)
            run_json.write_text(orig_manifest, encoding="utf-8")

            # 6f. Unexpected extra directory fails hard.
            extra_dir = runs_root / "unexpected_dir"
            extra_dir.mkdir()
            with self.assertRaises(ValueError):
                sc.summarize(root / "bad_extra", runs_root, grid_path, root / "data", draws=50, backend=be)
            extra_dir.rmdir()

            # 6g. Missing 1 task directory fails hard.
            backup_dir = root / "backup_L15_M04_S42"
            shutil.move(str(target_dir), str(backup_dir))
            with self.assertRaises(ValueError):
                sc.summarize(root / "bad_missing", runs_root, grid_path, root / "data", draws=50, backend=be)
            shutil.move(str(backup_dir), str(target_dir))


if __name__ == "__main__":
    unittest.main()
